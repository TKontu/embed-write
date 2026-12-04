"""Freeze, then score every sentence two ways and compare (D-026; EP-01, EP-09, EP-15). LLM-built numbers.

Callers, in this order, after ``epistemic_pairs`` (contrast pairs) and ``epistemic_corpus`` (units and
vectors)::

    python -m experiments.epistemic_dims read-markers --out NEW --reuse UNITS --seed N
    python -m experiments.epistemic_dims embed-pairs  --out NEW --reuse UNITS --before OLD --raw RAW --model-dir M
    python -m experiments.epistemic_dims freeze       (the same) --frame F
    python -m experiments.epistemic_dims run          (the same) --frame F

``UNITS`` holds the sentence units and their vectors, ``OLD`` is the finished run r313; both are read and
never written, and their files must match ``OLD/freeze.json``. ``freeze`` hashes the named files the run
uses (``FILES``), units, vectors, pair vectors, the model and the definitions below; ``run`` refuses when
any of them changed. Results stay in the private ``--out``; their shape is in
``experiments.epistemic_results``. Experiment code, no flag.

Three sets are compared: r313 as it was, the r313 pairs with the new markers, and the new pairs with the
new markers, so that the cause of a change can be seen.

Memory: unit texts are streamed; vectors are read from the memory-mapped file in blocks of 8192; only
numbers are held: at most 37,420 sentences with one row of scores per direction (32-bit floats). Pair
vectors (about fourteen thousand) and the texts and vectors of the deletion check (at most 400 per
pole) are held.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
import re
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import epistemic_directions as ed
from experiments import epistemic_examples as ex
from experiments import epistemic_markers as em
from experiments import epistemic_pairs as ep
from experiments import epistemic_results as er
from experiments import epistemic_stats as es
from experiments import epistemic_units as eu

HERE = Path(__file__).resolve().parent
RUN, LEXICON, UNIT = 'ep15', 3, 'sentence'
DIMS, TYPES = em.AXES, eu.TYPES
BLOCK, DRAWS, NULLS, BOOT_SEED, MIXED_Z = 8192, 1000, 200, 313, 0.5
WRITER_FLOOR, SCORE_CEILING, LEAK_CEILING = 0.5, 0.5, 0.5
COMPONENTS, LEAST, DELETIONS, THREADS = 20, 30, 200, 4
TWINS = {ep.FRAME: ep.STANCE, ep.STANCE: ep.FRAME}  # one direction in the r313 pairs
# set: (pair set, lexicon)
COMPARED = {'r313': ('r313', 2), 'r313_new_markers': ('r313', 3), 'ep15': ('ep15', 3)}
CODE = ('corpus', 'dims', 'directions', 'examples', 'markers', 'pairs', 'results', 'stats', 'units')
FILES = (em.LEXICON, *(HERE / f'epistemic_{n}.py' for n in CODE),
         *(ep.SETS['r313'] / f'{d}.jsonl' for d in em.DIMENSIONS),
         *(ep.SETS['ep15'] / f'{d}.jsonl' for d in ep.SEEDS),
         *(ep.SETS['ep15'] / n for n in ('counts.json', 'seed_topics.json')))

DEFINITIONS = {
    'units': 'The sentence units and vectors of the r312 run, unchanged. Exact duplicates (same text after '
        'joining white space) are removed from all statistics and examples; the first in document order stays.',
    'sets': 'r313: its pairs and lexicon version 2, as published. r313_new_markers: the same directions, lexicon '
        'version 3; the attributed_own direction then stands for both attribution_frame and stance_other_own, and '
        'these two are not compared with each other in margins, score correlation or leakage. ep15: the new pairs '
        '(prescriptive and hedged: the r313 pairs) and lexicon version 3.',
    'marker_score': 'M = (H - L) / (H + L + 1) over counted matches of the high and low pole families. Version 3: '
        'a stretch of text counts once; of overlapping matches the longer counts, at equal length the family that '
        'comes first in the file. High evidence H / (H + 1), low evidence L / (L + 1).',
    'groups': 'High-marked: M above 0. Low-marked: M below 0. Marker-free: no match of either pole; for '
        'attribution_frame also no match of the high pole of stance_other_own, because another\'s stance is a frame '
        'as well. Units whose poles balance are in no group.',
    'direction_score': 'D = projection of the unit vector on the normalised mean of (high - low) over all pairs of '
        'the dimension, all writers and generations. As a z value: minus the mean, divided by the standard '
        'deviation, over all sentences.',
    'pole_auc': 'Share of (first, second) unit pairs in which the first has the higher D, ties half. high_vs_free, '
        'free_vs_low, high_vs_low; above 0.5 is the right side in all three. Interval: 95 % percentile bootstrap, '
        '1000 resamples of whole documents. within_document: only pairs of units of the same document, pooled, with '
        'its own interval from the same resamples. Lowest area and document: at least 30 units in both groups.',
    'agreement': 'Spearman of M and D over all sentences, and over marked ones, with the same bootstrap. Null: 200 '
        'directions with the poles of a random half of the pairs swapped. Floor: 200 random unit vectors.',
    'margins': 'Own agreement minus the largest absolute cross agreement. Column: the D of the dimension with the M '
        'of every other. Row: the M of the dimension with the D of every other. Each interval comes from the same '
        '1000 document resamples, with the largest taken again in each.',
    'score_correlation': 'The largest absolute Spearman of the D of the dimension with the D of another; the '
        'interval takes the largest again in each resample.',
    'pair_leakage': 'How far the contrast of another dimension moves this score: the absolute mean projection of the '
        'other dimension\'s pair differences on this direction, divided by the mean projection of its own pairs. The '
        'largest over the others. Also reported, not in the rule: the share of pairs whose high text projects higher.',
    'stability': 'Spearman of the D scores of the same sentences under directions from disjoint pairs. Writers: '
        'each two writers, generations pooled. Single generations: each two of all single generations of all '
        'writers (lowest, median), also apart for generations of one writer and of two writers.',
    'distinct': 'All six must hold. (1) The whole interval of the column margin is above 0. (2) The same for the row '
        'margin. (3) The whole interval of the largest score correlation is below 0.5. (4) The largest pair leakage '
        'is below 0.5: no other contrast moves the score half as much as its own. (5) The lowest between-writer '
        'correlation is at least 0.5. (6) Of the correlations between two single generations the median is at least '
        '0.5 and the lowest above 0. The 0.5 values are working rules set before any corpus projection of the new '
        'pairs; they are not proposed G-01 thresholds.',
    'shape': 'A pole is measured when the whole intervals of its AUC against marker-free units are above 0.5 both '
        'over all units and inside documents. A pole without marker families is not measurable. attribution_frame '
        'was declared one-sided (high) before the run. not_distinct: not distinct, or no pole measured; two_sided, '
        'one_sided_high, one_sided_low: distinct with these poles. r313 and its rule stay as published; its sets are '
        'also judged by this rule.',
    'left_out': 'The shape of the ep15 set again, each time with all directions built without one writer or without '
        'one generation number, and with the column or the row margin left out of the rule.',
    'marker_free_pairs': 'Agreement of M with the direction built only from pairs in which neither text has a marker '
        'of the dimension (lexicon of the set); not defined below 30 such pairs.',
    'deletion': 'Per dimension and pole with markers (version 3): 200 seeded sentences of the marked group that are '
        'not debris; the counted matches of that pole are cut out and the rest embedded again. Control: the same '
        'number of words, drawn by seed from the words outside the matches, is cut out instead. Gap closed: mean '
        'change of D towards the marker-free mean, divided by the distance of the 200 sentences from it.',
    'entanglement': 'Share of the variance of D explained by the first 20 principal components of the sentence '
        'vectors; Spearman of M with what is left of D after those components, the log of the word count and one '
        'constant per document; Spearman of D with the word count.',
    'deciles': 'For the top and the bottom tenth of D: median words, share without a marker of the dimension, share '
        'held by the three largest documents.',
    'template': 'Per writer and generation: the share of pairs that have at least one of the three words that most '
        'often occur in one pole only (chosen one after the other, function words left out), the share with the '
        'first alone, and the share in which all differing words of a pole equal those of another pair.',
    'examples': 'both_high = largest minimum of the percentile ranks of M and D; both_low = smallest maximum; '
        'disagree = largest absolute difference; free_high and free_low = seeded random marker-free sentences from '
        'the top and the bottom tenth of D. Five each, at most one per document and two per area, no debris (fewer '
        'than 6 words, more than 30 % of visible characters not letters, more than 20 % single letters, or a '
        'replacement character). pole_measured is the pole rule of shape. No group is left out because it looks weak.',
}

CARDS = {
    'attribution_frame': ('Attribution frame', 'attributed', 'no frame',
        'Whether the text passes a statement on as somebody else\'s. Only this side is measured: a text without a '
        'frame has no mark of its own.',
        'neutral reporting verbs, source phrases, citations, quotations'),
    'stance_other_own': ("Another's stance vs the writer's own", "another's stance", 'own stance',
        'Who holds the position that the text takes: somebody else, or the writer in the first person.',
        'third person with argue, claim, believe and similar; against I or we with such a verb, "in my view"'),
    'inferred_observed': ('Inferred vs observed or recorded', 'inferred', 'observed',
        'How the claim is known: worked out from other things, or directly seen, measured or recorded.',
        '"it follows that", "must have", suggests/indicates that; against "was observed", "measured the"'),
    'general_particular': ('General vs particular', 'general', 'particular',
        'Whether the text is about a kind of thing or what happens as a rule, or about one case.',
        'bare plural and indefinite subjects and habitual adverbs in the present, when and if clauses; against past '
        'events, dates and single occasions'),
    'prescriptive_descriptive': ('Prescriptive vs descriptive', 'prescriptive', 'descriptive',
        'Whether the text says what should be done, or how things are.',
        'should/shall/must, recommend that, imperatives; against existence and composition verbs'),
    'hedged_asserted': ('Hedged vs asserted', 'hedged', 'asserted',
        'Whether the claim is put forward with reservation, or as settled.',
        'adverbs of likelihood, seem and appear; the asserted side has no markers'),
}
CAVEATS = (
    'No human labels were used; pairs, marker lists and code are LLM-built.',
    'Markers and directions can react to the same surface words, so agreement is not proof that '
    'either measures the intended dimension.',
    'The pairs, held-out ones included, are model-written, not real prose.',
    'Topic has not been removed from the directions.',
    'English only, and one embedding model.',
    'The documents differ much in length; long ones weigh more in figures over all units.',
    'A pole marked as not measured has examples all the same; they show what the score does there.',
)


# --- freeze -----------------------------------------------------------------------------------------

def frozen_files() -> dict[str, str]:
    """Hashes of the files this run uses, by name; other experiment modules do not block it."""
    return {str(p.relative_to(HERE.parent)): ec.sha256(p) for p in FILES}


def reused_files(reuse, before) -> dict[str, str]:
    """Hashes of the reused unit, vector and pair vector files, checked against the freeze of run r313."""
    reuse, before = Path(reuse), Path(before)
    frozen = json.loads((before / 'freeze.json').read_text())
    paths = {n: (reuse / n, frozen['reused'][n]) for n in (f'units-{UNIT}.jsonl', f'vectors-{UNIT}.npy')}
    paths |= {f'r313 {n}': (before / n, frozen['pair_vectors'][n]) for n in ('pair-vectors.npy', 'pair-vectors.json')}
    hashes = {n: ec.sha256(p) for n, (p, _) in paths.items()}
    if wrong := [n for n, (_, want) in paths.items() if hashes[n] != want]:
        raise SystemExit(f'refused: {", ".join(wrong)} differ from the freeze.json of run r313')
    return hashes | {f'r313 {n}': ec.sha256(before / n) for n in ('freeze.json', 'metrics.json')}


def model_files(model_dir) -> dict[str, str]:
    return {p.name: ec.sha256(p) for p in sorted(Path(model_dir).iterdir()) if p.is_file()}


def _state(out, reuse, before, raw, frame, model_dir) -> dict:
    out = Path(out)
    return {'files': frozen_files(), 'definitions': DEFINITIONS, 'frame_sha256': ec.sha256(frame),
            'units': json.loads((Path(reuse) / 'units.json').read_text()), 'reused': reused_files(reuse, before),
            'pair_vectors': {n: ec.sha256(out / n) for n in ('pair-vectors.npy', 'pair-vectors.json')},
            'raw_pairs': {p.name: ec.sha256(p) for p in sorted(Path(raw).glob('*.jsonl'))},
            'model_sha256': model_files(model_dir)}


def freeze(out, reuse, before, raw, frame, model_dir) -> dict:
    record = _state(out, reuse, before, raw, frame, model_dir) | {'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    if record['frame_sha256'] != record['units']['frame_sha256']:
        raise SystemExit('refused: the units were cut from another frame')
    if record['model_sha256'] != json.loads((Path(before) / 'freeze.json').read_text())['model_sha256']:
        raise SystemExit('refused: the stored vectors come from another model')
    (Path(out) / 'freeze.json').write_text(json.dumps(record, indent=1), encoding='utf-8')
    return record


def check_freeze(out, reuse, before, raw, frame, model_dir) -> dict:
    record = json.loads((Path(out) / 'freeze.json').read_text(encoding='utf-8'))
    changed = [k for k, v in _state(out, reuse, before, raw, frame, model_dir).items() if record.get(k) != v]
    if changed:
        raise SystemExit(f'refused: {", ".join(changed)} differ from freeze.json')
    return record


# --- pairs ------------------------------------------------------------------------------------------

POLES = ('pole_high', 'pole_low')


def _key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def pair_rows() -> dict[str, dict[str, list[dict]]]:
    """{set: {dimension of the set's lexicon: rows}}."""
    old = {d: ep.load_pairs(d, 'r313') for d in em.DIMENSIONS}
    return {'r313': old, 'r313_new_markers': {d: old[d if d in old else 'attributed_own'] for d in DIMS},
            'ep15': {d: ep.load_pairs(d, 'ep15') for d in DIMS}}


def store_pairs(out, rows, embedder, reuse=None, sample: int = 16) -> dict:
    """Embed the pair texts once; with ``reuse`` also a few stored sentences again, to check the stored vectors."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    texts = {_key(r[f]): r[f] for r in rows for f in POLES}
    keys = sorted(texts)
    np.save(out / 'pair-vectors.npy', ec.vectors(embedder, [texts[k] for k in keys]))
    meta = {'model': embedder.model_id, 'keys': keys}
    if reuse is not None:
        store = np.load(Path(reuse) / f'vectors-{UNIT}.npy', mmap_mode='r')
        at = set(np.linspace(0, len(store) - 1, sample).astype(int).tolist())
        picked = [(i, u['text']) for i, u in enumerate(ec.read_jsonl(Path(reuse) / f'units-{UNIT}.jsonl')) if i in at]
        again = ec.vectors(embedder, [x for _, x in picked])
        meta |= {'stored_vectors_lowest_cosine': float((again * store[[i for i, _ in picked]]).sum(axis=1).min()),
                 'sample': len(picked)}
    (out / 'pair-vectors.json').write_text(json.dumps(meta), encoding='utf-8')
    return {'texts': len(keys), 'stored_vectors_lowest_cosine': meta.get('stored_vectors_lowest_cosine')}


def embed_pairs(out, reuse, embedder) -> dict:
    """The new pairs only; the r313 vectors are read from that run."""
    return store_pairs(out, [r for d in ep.SEEDS for r in ep.load_pairs(d, 'ep15')], embedder, reuse)


class PairVectors:
    """Vectors of the pair texts of several run folders."""

    def __init__(self, *folders):
        self.metas = [json.loads((Path(f) / 'pair-vectors.json').read_text()) for f in folders]
        self._data = np.concatenate([np.load(Path(f) / 'pair-vectors.npy') for f in folders])
        self._row = {k: i for i, k in enumerate(k for m in self.metas for k in m['keys'])}

    def diffs(self, rows) -> np.ndarray:
        a, b = ([self._row[_key(r[f])] for r in rows] for f in POLES)
        return self._data[a].astype(float) - self._data[b].astype(float)


def direction_table(diffs, rows) -> dict[str, np.ndarray]:
    """Named directions of one dimension: all pairs, halves, writers, and writer with generation."""
    writer, seed = (np.array([r[k] for r in rows]) for k in ('writer', 'seed'))
    table = {'full': ed.direction(diffs)}
    for s in range(ed.SEEDS):
        a, b = ed.split_halves(len(diffs), s)
        table[f'half:{s}:a'], table[f'half:{s}:b'] = ed.direction(diffs[a]), ed.direction(diffs[b])
    for w in np.unique(writer):
        table[f'writer:{w}'] = ed.direction(diffs[writer == w])
        for s in np.unique(seed[writer == w]):
            table[f'seed:{w}:{s}'] = ed.direction(diffs[(writer == w) & (seed == s)])
    return table


def _compared(table) -> dict[str, list[tuple[str, str]]]:
    """Pairs of direction names that share no contrast pair."""
    writers, single = ([k for k in table if k.startswith(p)] for p in ('writer:', 'seed:'))
    two = list(combinations(single, 2))
    same = [(a, b) for a, b in two if a.split(':')[1] == b.split(':')[1]]
    return {'split_half': [(f'half:{s}:a', f'half:{s}:b') for s in range(ed.SEEDS) if f'half:{s}:a' in table],
            'between_writers': list(combinations(writers, 2)), 'between_seeds': same,
            'single_generations': two, 'single_generations_of_two_writers': [p for p in two if p not in same]}


def _low_mid(values) -> dict:
    return {'min': float(np.min(values)), 'median': float(np.median(values))} if len(values) else {
        'min': float('nan'), 'median': float('nan')}


def marker_free(rows, version) -> np.ndarray:
    """Pairs in which neither text has a marker of their own dimension; ``rows``: (dimension, row) pairs."""
    return np.array([all(not em.score(r[f], version)[d]['hits'] for f in POLES) for d, r in rows])


def leakage_ratio(diffs: dict) -> dict[str, dict[str, float]]:
    """{dimension: {other: how far the other contrast moves this score, as a share of its own contrast}}."""
    means = {d: v.mean(axis=0) for d, v in diffs.items()}
    return {d: {o: float(abs(m @ ed.direction(diffs[d])) / (means[d] @ ed.direction(diffs[d])))
                for o, m in means.items() if o != d} for d in diffs}


def pair_report(dim, rows, diffs, version) -> dict:
    """Figures on the pairs of one dimension; nothing here touches the corpus."""
    writer = np.array([r['writer'] for r in rows])
    table, zero = direction_table(diffs, rows), np.zeros_like(diffs)
    held = ed.held_out(diffs, zero, writer)
    m = [[em.score(r[f], version)[dim]['score'] for r in rows] for f in POLES]
    words = {f: [len(r[f].split()) for r in rows] for f in POLES}
    streams = {}
    for r in rows:
        streams.setdefault(f"{r['writer']} {r['seed']}", []).append(r)
    return {'pairs': len(rows), 'mean_words': {f[5:]: float(np.mean(w)) for f, w in words.items()},
            'high_longer': float(np.mean(np.array(words['pole_high']) > words['pole_low'])),
            'cosines': {k: _low_mid([table[a] @ table[b] for a, b in v]) for k, v in _compared(table).items()},
            'held_out_direction': held | {'mean': float(np.mean(list(held.values()))),
                                          'null_mean': ed.held_out_null(diffs, zero, writer)},
            'markers_on_pairs': ed.marker_pairs(*m),
            'templates': {k: ep.template_share(v) for k, v in streams.items()},
            'low_without_name_or_number': {w: float(np.mean([not ep.name_or_number(r['pole_low']) for r in rows
                                                             if r['writer'] == w])) for w in np.unique(writer)}}


# --- units ------------------------------------------------------------------------------------------

def load_numbers(reuse, versions=(LEXICON,)) -> dict:
    """Streamed numbers per sentence. ``keep``: first occurrence of its text; ``area``: number per document."""
    meta = json.loads((Path(reuse) / 'units.json').read_text())
    n = meta['units'][UNIT]
    out = {v: {k: np.zeros((n, len(em.dimensions(v))), np.float32) for k in ('score', 'high', 'low')}
           for v in versions}
    doc, words, pos = np.zeros(n, int), np.zeros(n, int), np.zeros(n)
    keep, usable = np.zeros(n, bool), np.zeros(n, bool)
    seen, areas, area = set(), {}, np.zeros(meta['documents'], int)
    for i, u in enumerate(ec.read_jsonl(Path(reuse) / f'units-{UNIT}.jsonl')):
        text = u['text']
        for v in versions:
            got = em.score(text, v)
            for j, d in enumerate(em.dimensions(v)):
                for k, column in out[v].items():
                    column[i, j] = got[d][k]
        key = hashlib.sha256(' '.join(text.split()).encode()).digest()[:16]
        keep[i] = key not in seen
        seen.add(key)
        doc[i], pos[i], words[i], usable[i] = u['doc'], u['pos'], len(text.split()), not ex.is_debris(text)
        area[u['doc']] = areas.setdefault(u['area'], len(areas))
    return {'markers': out, 'doc': doc, 'pos': pos, 'words': words, 'keep': keep, 'usable': usable, 'area': area}


def project(reuse, kind, matrix, keep=None) -> np.ndarray:
    """Scores of the kept units (rows) on the directions (rows of ``matrix``), block by block."""
    store = np.load(Path(reuse) / f'vectors-{kind}.npy', mmap_mode='r')
    keep = np.ones(len(store), bool) if keep is None else keep
    matrix = np.asarray(matrix, np.float32).T
    out, at = np.empty((int(keep.sum()), matrix.shape[1]), np.float32), 0
    for i in range(0, len(store), BLOCK):
        got = np.asarray(store[i:i + BLOCK])[keep[i:i + BLOCK]] @ matrix
        out[at:at + len(got)] = got
        at += len(got)
    return out


def components(reuse, kind, keep, count: int = COMPONENTS) -> np.ndarray:
    """Scores of the kept units on the first principal components of their vectors."""
    store = np.load(Path(reuse) / f'vectors-{kind}.npy', mmap_mode='r')
    total, square, n = np.zeros(store.shape[1]), np.zeros((store.shape[1],) * 2), int(keep.sum())
    for i in range(0, len(store), BLOCK):
        part = np.asarray(store[i:i + BLOCK])[keep[i:i + BLOCK]].astype(float)
        total += part.sum(axis=0)
        square += part.T @ part
    mean = total / n
    _, vectors = np.linalg.eigh(square / n - np.outer(mean, mean))
    top = vectors[:, ::-1][:, :count]
    return project(reuse, kind, top.T, keep).astype(float) - mean @ top


# --- reading the markers ----------------------------------------------------------------------------

def marker_sample(reuse, seed: int, count: int = 30, names=None) -> tuple[dict, dict]:
    """Seeded reservoir samples for the reads before the freeze: ({family: hits}, {dimension: units}).

    Hits: one entry per counted match of a family, over all sentences without exact duplicates. Units:
    sentences with no marker of the dimension that are not conversion debris. Only samples are held."""
    hits = {f['id']: [] for f in em.families(LEXICON) if not names or f['id'] in names}
    free, seen, total = {d: [] for d in DIMS}, set(), dict.fromkeys((*hits, *DIMS), 0)
    rng = {k: np.random.default_rng([seed, i]) for i, k in enumerate((*hits, *DIMS))}

    def offer(pool, key, entry):
        total[key] += 1
        if len(pool) < count:
            pool.append(entry)
        elif (j := int(rng[key].integers(total[key]))) < count:
            pool[j] = entry

    for i, u in enumerate(ec.read_jsonl(Path(reuse) / 'units-sentence.jsonl')):
        text = ' '.join(u['text'].split())
        key = hashlib.sha256(text.encode()).digest()[:16]
        if key in seen:
            continue
        seen.add(key)
        found = em.matches(text, LEXICON)
        for m in found:
            if m['family'] in hits:
                offer(hits[m['family']], m['family'], {'unit': i, 'text': text, **{k: m[k] for k in ('start', 'end')}})
        if not ex.is_debris(text):
            for d in set(DIMS) - {m['dimension'] for m in found}:
                offer(free[d], d, {'unit': i, 'text': text})
    return ({k: {'total': total[k], 'sample': v} for k, v in hits.items()},
            {} if names else {k: {'total': total[k], 'sample': v} for k, v in free.items()})


# --- analysis ---------------------------------------------------------------------------------------

def axes_of(nums, version) -> dict[str, dict]:
    """Marker side of each dimension on the kept sentences: score and groups."""
    keep, got, names = nums['keep'], nums['markers'][version], em.dimensions(version)
    s, h, low = (got[k][keep].astype(float) for k in ('score', 'high', 'low'))
    axes = {d: {'m': s[:, i], 'high': s[:, i] > 0, 'low': s[:, i] < 0, 'free': (h[:, i] == 0) & (low[:, i] == 0)}
            for i, d in enumerate(names)}
    if version == LEXICON:  # another's stance is a frame as well, so it is no reference for frames
        axes[ep.FRAME]['free'] &= h[:, names.index(ep.STANCE)] == 0
    return axes


def _decile(d, axis, words, doc, top: bool) -> dict:
    cut = np.quantile(d, 0.9 if top else 0.1)
    at = d >= cut if top else d <= cut
    return {'median_words': float(np.median(words[at])), 'marker_free': float(axis['free'][at].mean()),
            'three_largest_documents': float(np.sort(np.bincount(doc[at]))[-3:].sum() / at.sum())}


def analyse_axis(axis, scores, shuffled, floor, nums, draws) -> dict:
    """All figures of one dimension that need no other dimension.

    ``scores``: {direction name: D per kept sentence}; ``shuffled``, ``floor``: D per sentence and null draw."""
    keep, area = nums['keep'], nums['area']
    doc, m, d = nums['doc'][keep], axis['m'], scores['full'].astype(float)
    marked = axis['high'] | axis['low'] | ((m == 0) & ~axis['free'])
    only = es.spearman(m[marked], d[marked]) if marked.any() else float('nan')
    boot_only = (es.bootstrap_spearman(m[marked], d[marked], doc[marked], draws) if marked.any()
                 else np.full(len(draws), np.nan))
    per_doc = es.per_document(m, d, doc)
    unit_area = area[doc]
    per_area = [es.spearman(m[unit_area == a], d[unit_area == a]) for a in np.unique(unit_area)
                if (unit_area == a).sum() >= LEAST]
    null, rand = (es.signed_summary(es.spearman_columns(m[:, None], x)[0]) for x in (shuffled, floor))
    return {
        'n': len(m), 'marker_coverage': float(marked.mean()), 'marked_high': int(axis['high'].sum()),
        'marked_low': int(axis['low'].sum()), 'marker_free': int(axis['free'].sum()),
        'agreement': {
            'spearman': es.spearman(m, d), 'null': null['mean_abs'],
            'docs_positive_share': float((per_doc > 0).sum() / len(area)), 'marked_only': only,
            'marked_only_ci': es.interval(boot_only), 'within_document': float(np.nanmedian(per_doc)),
            'lowest_area': float(np.nanmin(per_area)) if per_area else float('nan'),
            'null_signed': null, 'random_floor': rand},
        'deciles': {'top': _decile(d, axis, nums['words'][keep], doc, True),
                    'bottom': _decile(d, axis, nums['words'][keep], doc, False)}}


def pole_report(axis, d, nums, draws) -> dict:
    groups = {'high_vs_free': ('high', 'free'), 'free_vs_low': ('free', 'low'), 'high_vs_low': ('high', 'low')}
    return {k: es.auc_report(d, axis[a], axis[b], nums['doc'][nums['keep']], nums['area'], draws, LEAST)[0]
            for k, (a, b) in groups.items()}


def stability_report(scores) -> dict:
    """``scores``: {direction name: D per sentence} of one dimension."""
    out = {}
    for k, pairs in _compared(scores).items():
        got = {f'{a}~{b}': es.spearman(scores[a], scores[b]) for a, b in pairs}
        out[k] = _low_mid(list(got.values())) | (got if k != 'split_half' else {})
    return out


def cross_report(axes, full, diffs, doc, draws, apart=()) -> tuple[dict, dict]:
    """({dimension: both margins, score correlation, pair leakage}, the matrices behind them).

    ``apart``: {dimension: one other that is not compared with it}."""
    names, k, apart = list(axes), len(axes), dict(apart)
    columns = np.column_stack([*(axes[d]['m'] for d in names), *(full[d] for d in names)])
    point = es.spearman_columns(columns, columns)
    boot = es.bootstrap_cross(columns, doc, draws)
    ratio = leakage_ratio(diffs)
    out = {}
    for i, d in enumerate(names):
        others = [j for j, o in enumerate(names) if o not in (d, apart.get(d))]
        own, own_boot = point[i, k + i], boot[:, i, k + i]

        def largest(line, lines):
            values = line[others]
            at = int(np.argmax(np.abs(np.nan_to_num(values))))
            return {'largest_other': float(values[at]), 'other': names[others[at]]}, np.abs(lines[:, others]).max(axis=1)

        entry = {'agreement': {'spearman': float(own), 'ci': es.interval(own_boot)}}
        for name, line, lines in (('margin', point[:k, k + i], boot[:, :k, k + i]),
                                  ('row_margin', point[i, k:], boot[:, i, k:])):
            found, most = largest(line, lines)
            entry[name] = {'own': float(own), **found, 'value': float(own - abs(found['largest_other'])),
                           'ci': es.interval(own_boot - most)}
        found, most = largest(point[k + i, k:], boot[:, k + i, k:])
        entry['score_correlation'] = found | {'ci': es.interval(most)}
        worst = max((names[j] for j in others), key=lambda o: ratio[d][o])
        entry['pair_leakage'] = {'largest': ratio[d][worst], 'other': worst}
        out[d] = entry
    return out, {'ids': names, 'marker_by_direction': point[:k, k:].tolist(),
                 'score_correlation': point[k:, k:].tolist(), 'marker_by_marker': point[:k, :k].tolist(),
                 'pair_leakage_ratio': ratio, 'pair_leakage_share': ed.leakage_matrix(diffs)}


CONDITIONS = ('column', 'row', 'score', 'leakage', 'writers', 'generations')


def conditions(r) -> dict[str, tuple[bool, str]]:
    """The six conditions of ``distinct``: whether each holds, and its figures."""
    single, writers = r['stability']['single_generations'], r['stability']['between_writers']['min']
    col, row, score, leak = r['margin'], r['row_margin'], r['score_correlation'], r['pair_leakage']
    return {
        'column': (col['ci'][0] > 0, f"column margin {col['value']:.3f}, lower bound {col['ci'][0]:.3f}"),
        'row': (row['ci'][0] > 0, f"row margin {row['value']:.3f}, lower bound {row['ci'][0]:.3f}"),
        'score': (score['ci'][1] < SCORE_CEILING, f"largest score correlation {score['largest_other']:.3f} with "
                  f"{score['other']}, upper bound {score['ci'][1]:.3f}"),
        'leakage': (leak['largest'] < LEAK_CEILING, f"largest pair leakage {leak['largest']:.3f} from {leak['other']}"),
        'writers': (writers >= WRITER_FLOOR, f'lowest between-writer correlation {writers:.3f}'),
        'generations': (single['median'] >= WRITER_FLOOR and single['min'] > 0,
                        f"between single generations lowest {single['min']:.3f}, median {single['median']:.3f}")}


def pole_measured(pole) -> bool:
    return pole['ci'][0] > 0.5 and pole['within_document_ci'][0] > 0.5


def shape_of(report, skip=()) -> dict:
    """The frozen ``shape`` rule with the conditions that failed; ``skip``: conditions left out."""
    high, low = (pole_measured(report['poles'][k]) for k in ('high_vs_free', 'free_vs_low'))
    got = conditions(report)
    failed = [k for k, (holds, _) in got.items() if not holds and k not in skip]
    shape = ('not_distinct' if failed or not (high or low) else 'two_sided' if high and low
             else 'one_sided_high' if high else 'one_sided_low')
    words = [f'{k} pole {"" if v else "not "}measured' for k, v in (('high', high), ('low', low))]
    words += [f'{text} ({"holds" if holds else "fails"})' for k, (holds, text) in got.items() if k not in skip]
    return {'shape': shape, 'reason': '; '.join(words), 'failed': failed, 'high': high, 'low': low}


def judge(reuse, nums, axes, rows, diffs, draws, apart=(), halves=True) -> tuple[dict, dict, dict, dict]:
    """({dimension: what the rule needs}, matrices, {dimension: D per direction}, {dimension: directions})."""
    names = list(axes)
    tables = {d: direction_table(diffs[d], rows[d]) for d in names}
    if not halves:
        tables = {d: {k: v for k, v in t.items() if not k.startswith('half')} for d, t in tables.items()}
    scores = {}
    for d in names:
        got = project(reuse, UNIT, np.stack(list(tables[d].values())), nums['keep'])
        scores[d] = {k: got[:, i] for i, k in enumerate(tables[d])}
    full = {d: scores[d]['full'].astype(float) for d in names}
    reports, matrices = cross_report(axes, full, diffs, nums['doc'][nums['keep']], draws, apart)
    for d in names:
        reports[d] |= {'poles': pole_report(axes[d], full[d], nums, draws), 'stability': stability_report(scores[d])}
    return reports, matrices, scores, tables


def left_out(reuse, nums, axes, rows, diffs, draws) -> dict[str, dict]:
    """Shapes of the new set without one writer and without one generation number."""
    out = {}
    cases = [('writer', w) for w in ep.WRITERS] + [('seed', s) for s in (1, 2, 3)]
    for field, value in cases:
        mask = {d: np.array([r[field] != value for r in rows[d]]) for d in axes}
        part = {d: [r for r, k in zip(rows[d], mask[d]) if k] for d in axes}
        got = judge(reuse, nums, axes, part, {d: diffs[d][mask[d]] for d in axes}, draws, halves=False)[0]
        out[f'without {"generation" if field == "seed" else "writer"} {value}'] = {
            d: shape_of(got[d]) | {'margins': [got[d]['margin']['value'], got[d]['row_margin']['value']],
                                   'pole_auc': [got[d]['poles'][p]['auc'] for p in ('high_vs_free', 'free_vs_low')]}
            for d in axes}
    return out


# --- deletion check ---------------------------------------------------------------------------------

def cut(text: str, spans) -> str:
    for start, end in sorted(spans, reverse=True):
        text = text[:start] + ' ' + text[end:]
    return ' '.join(text.split())


def deleted_and_control(text: str, dimension: str, high: bool, rng) -> tuple[str, str]:
    """The text without the counted matches of one pole, and without as many random other words."""
    spans = [(m['start'], m['end']) for m in em.matches(text, LEXICON)
             if m['dimension'] == dimension and m['high'] == high]
    words = [m.span() for m in re.finditer(r'\S+', text)]
    hit = [w for w in words if any(w[0] < e and s < w[1] for s, e in spans)]
    rest = [w for w in words if w not in hit]
    take = rng.permutation(len(rest))[:min(len(hit), len(rest))]
    return cut(text, spans), cut(text, [rest[i] for i in take])


def deletion_check(reuse, nums, axes, directions: dict, embedder, count: int = DELETIONS) -> dict:
    """Per set, dimension and pole: share of the marker gap that goes with the markers, and with random words.

    ``directions``: {set: {dimension: unit vector}}. Texts of at most ``count`` sentences per pole are held."""
    kept = np.flatnonzero(nums['keep'])
    picks = {}
    for j, d in enumerate(axes):
        for p in ('high', 'low'):
            pool = np.flatnonzero(axes[d][p] & nums['usable'][kept])
            if len(pool):
                picks[d, p] = np.sort(np.random.default_rng([BOOT_SEED, j, p == 'high']).permutation(pool)[:count])
    wanted = {int(kept[i]) for rows in picks.values() for i in rows}
    texts = {i: u['text'] for i, u in enumerate(ec.read_jsonl(Path(reuse) / f'units-{UNIT}.jsonl')) if i in wanted}
    full = {s: project(reuse, UNIT, np.stack([per[d] for d in axes]), nums['keep']).astype(float)
            for s, per in directions.items()}
    out = {s: {d: {} for d in axes} for s in directions}
    for (d, p), rows in picks.items():
        j, rng = list(axes).index(d), np.random.default_rng([BOOT_SEED, 99, list(axes).index(d)])
        both = [deleted_and_control(texts[int(kept[i])], d, p == 'high', rng) for i in rows]
        got = ec.vectors(embedder, [x for pair in both for x in pair])
        for s, per in directions.items():
            new = (got @ per[d]).reshape(-1, 2)
            old, free = full[s][rows, j].mean(), full[s][axes[d]['free'], j].mean()
            out[s][d][p] = {'sentences': len(rows), 'gap': float(old - free),
                            'closed_by_deletion': float((old - new[:, 0].mean()) / (old - free)),
                            'closed_by_random_words': float((old - new[:, 1].mean()) / (old - free))}
        print('deletion', d, p, flush=True)
    return out


def entanglement(reuse, kind, nums, axes, full) -> dict:
    keep = nums['keep']
    pcs, doc = components(reuse, kind, keep), nums['doc'][keep]
    covariates = np.column_stack([pcs, np.log(np.maximum(nums['words'][keep], 1))])
    A = np.column_stack([np.ones(len(pcs)), pcs])
    out = {}
    for name, d in full.items():
        rest = d - A @ np.linalg.lstsq(A, d, rcond=None)[0]
        left = es.residual(d, covariates, doc)
        out[name] = {'explained_by_components': float(1 - rest.var() / d.var()),
                     'agreement_left': es.spearman(axes[name]['m'], left),
                     'correlation_with_length': es.spearman(nums['words'][keep], d)}
    return out


# --- several unit types: unwired by design, EP-11 (todo-01) uses these again ---------------------------

def coherence(unit_scores, members, part_scores, part_members):
    """(covered, mixed, gap, has two or more parts) per unit; parts belong to its sentences.

    Clauses may be a sample: a unit is covered when every member sentence has its parts; the other
    three arrays mean nothing elsewhere."""
    z = (part_scores - part_scores.mean()) / part_scores.std()
    by_sentence = {}
    for i, p in enumerate(part_members):
        by_sentence.setdefault(p[0], []).append(i)
    mixed, gap = np.zeros(len(members), bool), np.zeros(len(members))
    multi, covered = np.zeros(len(members), bool), np.zeros(len(members), bool)
    for i, sentences in enumerate(members):
        if any(s not in by_sentence for s in sentences):
            continue
        covered[i] = True
        parts = [p for s in sentences for p in by_sentence[s]]
        mixed[i] = z[parts].max() > MIXED_Z and z[parts].min() < -MIXED_Z
        gap[i] = abs(unit_scores[i] - part_scores[parts].mean()) / part_scores.std()
        multi[i] = len(parts) > 1
    return covered, mixed, gap, multi


def position_report(nums, full) -> dict:
    keep = nums['keep']
    doc, pos = nums['doc'][keep], nums['pos'][keep]
    X = np.column_stack([full[d] for d in DIMS])
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    rng, shuffled = np.random.default_rng(BOOT_SEED), []
    for _ in range(20):
        y = pos.copy()
        for d in np.unique(doc):
            at = np.flatnonzero(doc == d)
            y[at] = y[rng.permutation(at)]
        shuffled.append(es.grouped_r2(X, y, doc))
    return {'r2': es.grouped_r2(X, pos, doc), 'r2_shuffled': float(np.mean(shuffled))}


def coherence_report(nums, full, parts) -> dict:
    """{dimension: share of mixed units and mean gap}, members being clauses."""
    keep, out = nums['keep'], {}
    members = [m for m, k in zip(nums['members'], keep) if k]
    for d in DIMS:
        has, mixed, gap, multi = coherence(full[d], members, parts['scores'][d], parts['members'])
        out[d] = {'units_covered': int(has.sum()), 'mixed_share': float(mixed[has].mean()),
                  'mean_gap_sd': float(gap[multi].mean()) if multi.any() else float('nan')}
    return out


def compare_units(boot) -> dict:
    """``boot``: {measure: {type: draws}}. Pairwise wins and the favoured type, or None."""
    wins = {t: dict.fromkeys((u for u in TYPES if u != t), 0) for t in TYPES}
    table = []
    for measure, per in boot.items():
        for a, b in combinations([t for t in TYPES if t in per], 2):
            lo, hi = es.interval(per[a] - per[b])
            table.append({'measure': measure, 'a': a, 'b': b, 'difference_ci': [lo, hi]})
            if lo > 0:
                wins[a][b] += 1
            elif hi < 0:
                wins[b][a] += 1
    best = [t for t in TYPES if all(wins[t][u] > wins[u][t] for u in wins[t])]
    return {'favoured': best[0] if best else None, 'wins': wins, 'differences': table}


# --- output -----------------------------------------------------------------------------------------

def clean(node):
    """Plain JSON values: rounded floats, null for an undefined figure or interval."""
    if isinstance(node, dict):
        return {str(k): clean(v) for k, v in node.items()}
    if isinstance(node, (list, tuple)):
        items = [clean(v) for v in node]
        return None if items and all(v is None for v in items) else items
    if isinstance(node, (float, np.floating)):
        return round(float(node), 4) if np.isfinite(node) else None
    return int(node) if isinstance(node, np.integer) else node


def example_rows(reuse, frame, kind, nums, axes, full) -> dict[str, tuple[dict, list[dict]]]:
    """Per dimension: the groups and their records; a second pass over the files fetches the texts."""
    keep = np.flatnonzero(nums['keep'])
    doc = nums['doc'][keep]
    picks = {d: ex.pick(axes[d]['m'], full[d], axes[d]['free'], nums['usable'][keep], doc,
                        nums['area'][doc], BOOT_SEED + j) for j, d in enumerate(DIMS)}
    wanted = {int(keep[i]) for p in picks.values() for g in p.values() for i in g['rows']}
    units = {i: u for i, u in enumerate(ec.read_jsonl(Path(reuse) / f'units-{kind}.jsonl')) if i in wanted}
    ids = {s for u in units.values() for s in (u['members'][0], u['members'][-1])}
    frames = {r['sentence_id']: r for r in ec.read_jsonl(frame) if r['sentence_id'] in ids}
    result = {}
    for dim, groups in picks.items():
        z, rows = (full[dim] - full[dim].mean()) / full[dim].std(), []
        for group, g in groups.items():
            for i in g['rows']:
                u = units[int(keep[i])]
                got = em.score(u['text'], LEXICON)[dim]
                before = frames[u['members'][0]]['context']['previous']
                after = frames[u['members'][-1]]['context']['next']
                if kind == 'clause':  # the rest of its own sentence comes first
                    head, _, tail = frames[u['members'][0]]['text'].partition(u['text'])
                    before, after = head.strip() or before, tail.strip() or after
                rows.append({'kind': group, 'unit': kind, 'text': u['text'], 'context_before': before or '',
                             'context_after': after or '', 'marker_score': got['score'],
                             'high_score': got['high'], 'low_score': got['low'],
                             'direction_score': z[i], 'marker_hits': got['hits'], 'area': u['area']})
        result[dim] = ({k: {'shown': len(g['rows']), 'candidates': g['candidates']}
                        for k, g in groups.items()}, rows)
    return result


def _page_unit(r) -> dict:
    """The part of one report that goes into the results file."""
    a, s = r['agreement'], r['stability']
    signed = {k: {'mean': a[k]['mean'], 'ci': [a[k]['low'], a[k]['high']], 'draws': a[k]['draws']}
              for k in ('null_signed', 'random_floor')}
    return {**{k: r[k] for k in ('n', 'marker_coverage', 'marked_high', 'marked_low', 'marker_free')},
            'agreement': a | signed,
            'stability': {'split_half_min': s['split_half']['min'],
                          **{f'{k}_{v}': s[k][v] for k in ('between_writers', 'between_seeds')
                             for v in ('min', 'median')}},
            'poles': {k: {f: v for f, v in p.items() if f not in ('areas_counted', 'within_document_ci')} for k, p in r['poles'].items()},
            'margin': r['margin']}


REASONS = er.REASONS | {
    'r2': 'not computed in this run', 'r2_shuffled': 'not computed in this run',
    'coherence': 'not computed in this run', 'favoured': 'this run covers sentences only'}


def build_results(m, examples, embedder_id) -> dict:
    """The version 2 results file of the ep15 set from the metrics and the example records."""
    units, shapes = m['sets']['ep15']['dimensions'], m['sets']['ep15']['shapes']
    dims = []
    for dim in DIMS:
        name, high, low, definition, markers = CARDS[dim]
        p, (groups, rows) = m['pairs']['ep15'][dim], examples[dim]
        measured = {'high': shapes[dim]['high'], 'low': shapes[dim]['low'], None: None}
        dims.append({
            'id': dim, 'name': name, 'pole_high': high, 'pole_low': low, 'definition': definition,
            'markers': markers, 'shape': shapes[dim]['shape'], 'shape_reason': shapes[dim]['reason'],
            'units': {UNIT: _page_unit(units[dim])},
            'heldout_pairs': {'direction': p['held_out_direction']['mean'],
                              'markers': p['markers_on_pairs']['wins'],
                              'marker_ties': p['markers_on_pairs']['ties']},
            'example_groups': {k: {'pole': ex.KINDS[k], 'pole_measured': measured[ex.KINDS[k]], **g}
                               for k, g in groups.items()},
            'examples': rows})
    cross, counts = m['sets']['ep15']['matrices'], m['deduplication']
    mean = {
        'marked_agreement': np.mean([units[d]['agreement']['marked_only'] for d in DIMS]),
        'pole_auc': np.nanmean([units[d]['poles'][p]['auc'] for d in DIMS for p in ('high_vs_free', 'free_vs_low')]),
        'agreement': np.mean([units[d]['agreement']['spearman'] for d in DIMS]),
        'stability': np.mean([min(units[d]['stability'][k]['min'] for k in (
            'split_half', 'between_writers', 'between_seeds')) for d in DIMS]), 'coherence': None}
    results = clean({
        'version': 2, 'run': RUN,
        'basis': {'documents': m['documents'], 'embedder': embedder_id, 'built_by': 'LLM-built; no human labels',
                  'units': {UNIT: counts['kept']}, 'duplicates_removed': {UNIT: counts['removed']},
                  'pairs': {'writers': len(ep.WRITERS), 'seeds': min(map(len, ep.SEEDS.values())),
                            'per_dimension': min(m['pairs']['ep15'][d]['pairs'] for d in DIMS)}},
        'dimensions': dims, 'provisional_splits': [],
        'unit_comparison': {'favoured': None, 'note': 'This run covers sentences only; unit types are compared in a '
                            'later run.', 'rows': [{'unit': UNIT, **mean}]},
        'dimension_overlap': {'ids': list(DIMS), 'cosine': m['pairs']['cosine'],
                              'score_correlation': cross['score_correlation']},
        'cross_agreement': {'ids': list(DIMS), 'spearman': cross['marker_by_direction']},
        'position': {'r2': None, 'r2_shuffled': None}, 'caveats': list(CAVEATS)})
    er.explain(results, REASONS)
    er.check(results)
    return results


def run(out, reuse, before, raw, frame, model_dir, embedder, *, draws: int = DRAWS, nulls: int = NULLS,
        deletions: int = DELETIONS) -> tuple[dict, dict]:
    """One frozen run; writes ``metrics.json`` (numbers) and ``results.json`` (operator page)."""
    began, out = time.perf_counter(), Path(out)
    record = check_freeze(out, reuse, before, raw, frame, model_dir)
    pv, rows = PairVectors(before, out), pair_rows()
    diffs = {s: {d: pv.diffs(r) for d, r in per.items()} for s, per in rows.items()}
    nums = load_numbers(reuse, (2, 3))
    keep, sample = nums['keep'], es.document_draws(record['units']['documents'], draws, BOOT_SEED)
    floor = project(reuse, UNIT, ed.random_directions(diffs['ep15'][DIMS[0]].shape[1], nulls, BOOT_SEED), keep)
    published = json.loads((Path(before) / 'metrics.json').read_text())
    full = np.stack([ed.direction(diffs['ep15'][d]) for d in DIMS])
    metrics = {
        'documents': record['units']['documents'],
        'deduplication': {'units': len(keep), 'kept': int(keep.sum()), 'removed': len(keep) - int(keep.sum()),
                          'debris_for_examples': int((~nums['usable'])[keep].sum())},
        'pairs': {s: {d: pair_report(d, rows[s][d], diffs[s][d], COMPARED[s][1]) for d in rows[s]}
                  for s in ('r313', 'ep15')}
                 | {'cosine': (full @ full.T).tolist(),
                    'stored_vectors_lowest_cosine': pv.metas[-1]['stored_vectors_lowest_cosine']},
        'published_r313': {'shapes': published['shapes'], 'dimensions': published['units'][UNIT],
                           'matrices': published['matrices'][UNIT]},
        'sets': {}}
    made = {}
    for s, (_, version) in COMPARED.items():
        axes = axes_of(nums, version)
        reports, matrices, scores, tables = judge(reuse, nums, axes, rows[s], diffs[s], sample,
                                                  TWINS if s == 'r313_new_markers' else ())
        scores = {d: v['full'].astype(float) for d, v in scores.items()}
        for d in axes:
            got = project(reuse, UNIT, ed.shuffled_directions(diffs[s][d], nulls), keep)
            more = analyse_axis(axes[d], {'full': scores[d]}, got, floor, nums, sample)
            reports[d] = more | reports[d] | {'agreement': more['agreement'] | reports[d]['agreement']}
            free = marker_free([(d, r) for r in rows[s][d]], version)
            reports[d]['marker_free_pairs'] = {'pairs': int(free.sum()), 'agreement': None if free.sum() < LEAST else
                es.spearman(axes[d]['m'], project(reuse, UNIT, ed.direction(diffs[s][d][free])[None], keep)[:, 0])}
        metrics['sets'][s] = {
            'dimensions': reports, 'matrices': matrices, 'shapes': {d: shape_of(r) for d, r in reports.items()},
            'without_column_margin': {d: shape_of(r, ('column',)) for d, r in reports.items()},
            'without_row_margin': {d: shape_of(r, ('row',)) for d, r in reports.items()},
            'entanglement': entanglement(reuse, UNIT, nums, axes, scores)}
        made[s] = axes, scores, {d: tables[d]['full'] for d in axes}
        print(s, 'analysed', round(time.perf_counter() - began), flush=True)
    axes, scores, _ = made['ep15']
    metrics['left_out'] = left_out(reuse, nums, axes, rows['ep15'], diffs['ep15'], sample)
    print('left out', round(time.perf_counter() - began), flush=True)
    metrics['deletion'] = deletion_check(reuse, nums, axes, {s: made[s][2] for s in ('r313_new_markers', 'ep15')},
                                         embedder, deletions)
    examples = example_rows(reuse, frame, UNIT, nums, axes, scores)
    metrics |= {'example_groups': {d: g for d, (g, _) in examples.items()}, 'draws': draws, 'null_draws': nulls,
                'run_seconds': time.perf_counter() - began, 'freeze_sha256': ec.sha256(out / 'freeze.json')}
    results, metrics = build_results(metrics, examples, pv.metas[-1]['model']), clean(metrics)
    for name, data in (('metrics.json', metrics), ('results.json', results)):
        (out / name).write_text(json.dumps(data, indent=1, ensure_ascii=False, allow_nan=False),
                                encoding='utf-8')
    return metrics, results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=('read-markers', 'embed-pairs', 'freeze', 'run'))
    for name in ('out', 'reuse', 'before', 'raw', 'frame', 'model-dir'):
        ap.add_argument(f'--{name}', type=Path, required=name in ('out', 'reuse'))
    ap.add_argument('--seed', type=int, help='read-markers: the seed of the samples')
    ap.add_argument('--families', nargs='+', help='read-markers: only these families, and no marker-free units')
    args = ap.parse_args(argv)
    need = {'read-markers': ('seed',), 'embed-pairs': ('model_dir',)}.get(
        args.cmd, ('before', 'raw', 'frame', 'model_dir'))
    if any(getattr(args, n) is None for n in need):
        ap.error(f'{args.cmd} needs {", ".join(need)}')
    paths = (args.out, args.reuse, args.before, args.raw, args.frame, args.model_dir)
    if args.cmd == 'read-markers':
        hits, free = marker_sample(args.reuse, args.seed, names=args.families)
        folder = args.out / 'reads'
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f'sample-{args.seed}.json').write_text(json.dumps({'hits': hits, 'free': free}), encoding='utf-8')
        print(json.dumps({k: v['total'] for k, v in (hits | free).items()}, indent=1))
    elif args.cmd == 'embed-pairs':
        print(json.dumps(embed_pairs(args.out, args.reuse, ec.bge_m3(args.model_dir, THREADS)), indent=1))
    elif args.cmd == 'freeze':
        print(json.dumps(freeze(*paths)['files'], indent=1))
    else:
        metrics, _ = run(*paths, ec.bge_m3(args.model_dir, THREADS))
        print(json.dumps({s: {d: v['shape'] for d, v in got['shapes'].items()} for s, got in metrics['sets'].items()}
                         | {'seconds': metrics['run_seconds']}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
