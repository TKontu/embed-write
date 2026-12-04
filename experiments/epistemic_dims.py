"""Freeze, then score every unit two ways and compare (D-026; EP-01, EP-09). Numbers are LLM-built.

Callers, in this order, after ``epistemic_pairs`` (contrast pairs) and ``epistemic_corpus`` (units and
vectors)::

    python -m experiments.epistemic_dims embed-pairs --out NEW --reuse OLD --raw RAW --model-dir M
    python -m experiments.epistemic_dims freeze      --out NEW --reuse OLD --raw RAW --model-dir M --frame F
    python -m experiments.epistemic_dims run         --out NEW --reuse OLD --raw RAW --frame F

``OLD`` is a finished run folder whose unit files and vectors are read and never written; its own
``freeze.json`` must match its unit files. ``freeze`` hashes lexicon, pairs, code, units, vectors, pair
vectors and the definitions below; ``run`` refuses when any of them changed. Results stay in the
private ``--out``; their shape is in ``experiments.epistemic_results``. Experiment code, no flag.

Memory: unit texts are streamed; vectors are read from the memory-mapped files in blocks of 8192;
only numbers are held: for one unit type at a time (at most 37,420 units) one row of scores per
direction, about 1,700 directions as 32-bit floats. Pair vectors (about ten thousand) are held.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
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
RUN = 'r313'
DIMS, TYPES, SPLITS = em.DIMENSIONS, eu.TYPES, er.SPLITS
BLOCK, DRAWS, NULLS, BOOT_SEED, MIXED_Z = 8192, 1000, 200, 313, 0.5
RULE_UNIT, WRITER_FLOOR, COMPONENTS, LEAST = 'sentence', 0.5, 20, 30

DEFINITIONS = {
    'units': 'The unit files and vectors of the r312 run, unchanged. Exact duplicates (same text after '
        'joining white space) within a unit type are removed from all statistics and examples; the first '
        'in document order stays. Coherence uses all clauses and sentences as members.',
    'marker_score': 'M = (H - L) / (H + L + 1) over marker matches of the high and low pole families '
        '(lexicon version 2). High evidence H / (H + 1), low evidence L / (L + 1).',
    'groups': 'High-marked: M above 0. Low-marked: M below 0. Marker-free: no match of either pole. Units '
        'whose poles balance (M = 0 with matches) are in no group. Marked: a match of any pole.',
    'direction_score': 'D = projection of the unit vector on the normalised mean of (high - low) over all '
        'pairs of the dimension (three writers, two generations). Where shown as a z value: minus the '
        'mean, divided by the standard deviation, over all units of the same type.',
    'pole_auc': 'Share of (first, second) unit pairs in which the first has the higher D, ties half. '
        'high_vs_free: high-marked against marker-free; free_vs_low: marker-free against low-marked; '
        'high_vs_low. Above 0.5 is the right side in all three. Interval: 95 % percentile bootstrap, 1000 '
        'resamples of whole documents. Lowest area and lowest document: among those with at least 30 '
        'units in both groups. within_document: only pairs of units of the same document.',
    'agreement': 'Secondary. Spearman correlation between M and D over all units, and over marked units '
        'only, each with the same document bootstrap; median inside documents; lowest inside areas with '
        'at least 30 units.',
    'nulls': 'Shuffled poles: 200 directions, each with the poles of a random half of the pairs swapped; '
        'the signed agreement of M with each: mean, 2.5 and 97.5 percentiles. Random floor: the same '
        'for 200 random unit vectors. The mean absolute value is kept beside them; it is a floor and '
        'is not subtracted from anything.',
    'margin': 'Matrix: Spearman of the M of each dimension (row) with the D of each dimension (column). '
        'Discriminant margin of a dimension: its own agreement minus the largest absolute agreement of '
        'its D with the M of another dimension (the column). Interval from the same resamples, with the '
        'largest taken again in each. The same for the row (its M with other D) is reported beside it '
        'and is not used in the rule.',
    'stability': 'Spearman correlation between the D scores of the same units under two directions from '
        'disjoint pairs: 20 random halvings (lowest); the three pairs of writers, both generations '
        'pooled (lowest, median); the two generations of one writer, for each writer (lowest, median).',
    'shape': 'On sentence units. A pole is measured when the whole interval of its AUC against marker-free '
        'units is above 0.5. A dimension is distinct when the whole interval of its discriminant margin '
        'is above 0 and its lowest between-writer correlation is at least 0.5. not_distinct: it is not '
        'distinct, or no pole is measured. two_sided: distinct with both poles measured. '
        'one_sided_high / one_sided_low: distinct with that pole only. The 0.5 is a working rule of '
        'this run, set before it; it is not a proposed G-01 threshold.',
    'splits': 'Two candidate directions are computed with the same figures: reasoned_conclusion = mean of '
        '(inferred - plain), recorded_observation = mean of (observed - plain), over the pairs that '
        'have a plain version with no basis stated. Their markers are the high and the low families of '
        'inferred_observed, each alone; they have no low pole. The other markers in their margin are '
        'those of the other four dimensions and of the companion split. They go into the results file '
        'when inferred_observed is not_distinct.',
    'coherence': 'Reported, not used in the unit rule. Members are the clauses inside the unit. A member is '
        'on the high (low) pole when its D score is more than 0.5 standard deviations above (below) the '
        'mean of all clauses. A unit is mixed when it has members on both poles. Figure: 1 minus the '
        'share of mixed units, over all units whose member sentences all have their clauses in the clause '
        'sample, mean over the five dimensions. Not defined for clauses.',
    'favoured_unit': 'Two measures, each the mean over the five dimensions: marked_agreement (Spearman over '
        'marked units) and pole_auc (mean of high_vs_free and free_vs_low). The unit types are compared '
        'in pairs on the same 1000 document resamples. A type beats another on a measure when the 95 % '
        'interval of the difference is above 0. The favoured type wins more measures than it loses '
        'against every other type; if none does, the figures do not separate the types.',
    'entanglement': 'Sentence units. Share of the variance of D explained by the first 20 principal '
        'components of the unit vectors; and Spearman of M with what is left of D after least squares on '
        'those 20 components, the log of the word count and one constant per document. The Spearman '
        'correlation between the D scores of the five dimensions.',
    'deciles': 'Sentence units. For the top and the bottom tenth of D: median words, share without a marker '
        'of the dimension, share held by the three largest documents.',
    'leakage': 'Pair filter: a pair is dropped when the M of any other dimension differs between its poles. '
        'Matrix: share of the pairs of one dimension (row) whose high text has the higher D under the '
        'direction of another (column); 0.5 is none. Before: all pairs as written that pass the basic '
        'checks (not empty, poles differ, length ratio 0.5, no duplicate). After: the pairs used.',
    'position': 'Out-of-fold R2 (5 folds, whole documents) of a linear fit of the relative position '
        'from the five D scores; the baseline shuffles position inside each document, mean of 20.',
    'examples': 'For the favoured type (sentence if none). both_high = largest minimum of the percentile '
        'ranks of M and D; both_low = smallest maximum; disagree = largest absolute difference. '
        'free_high and free_low = seeded random marker-free units from the top and the bottom tenth of D. '
        'Five each, at most one per document and two per area. Debris is left out: fewer than 6 words, '
        'more than 30 % of visible characters not letters, more than 20 % of the words single letters, '
        'or a replacement character. pole_measured is the pole rule of shape, on the unit type shown. '
        'A group is never left out because it looks weak.',
    'comparison_with_iteration_1': 'The r312 pairs are scored again by this code on the same deduplicated '
        'sentences, with lexicon version 1 (iteration 1 as it was) and with version 2 (new markers only).',
}

CARDS = {
    'attributed_own': ('Attributed vs own', 'attributed', 'own',
        'Whether the text passes on what someone else said or holds, or puts it forward as the '
        "writer's own.",
        'reporting verbs, source phrases, citations, quotations; against first person'),
    'inferred_observed': ('Inferred vs observed or recorded', 'inferred', 'observed',
        'Whether the content was worked out from other things, or directly seen, measured or '
        'recorded.',
        'inferential connectives, "must have", suggests/implies; against perception and record '
        'verbs, measurements, dates'),
    'general_particular': ('General vs particular', 'general', 'particular',
        'Whether the text is about a kind of thing or what happens as a rule, or about one case.',
        'always/never/whenever, bare plural subjects, habitual adverbs; against proper names, '
        'numerals, past events'),
    'prescriptive_descriptive': ('Prescriptive vs descriptive', 'prescriptive', 'descriptive',
        'Whether the text says what should be done, or how things are.',
        'should/shall/must, recommend and similar, imperatives; against existence and '
        'composition verbs'),
    'hedged_asserted': ('Hedged vs asserted', 'hedged', 'asserted',
        'Whether the claim is put forward with reservation, or as settled.',
        'hedges; against "shows that", "the fact that", "is known to"'),
}
SPLIT_CARDS = {
    'reasoned_conclusion': ('Reasoned conclusion', 'high', 'plain',
        'How much the text presents its content as worked out from other things, against the same '
        'content with no basis stated.'),
    'recorded_observation': ('Recorded observation', 'low', 'plain',
        'How much the text presents its content as seen, measured or taken from a record, against the '
        'same content with no basis stated.'),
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
    paths = [em.LEXICON, *(p for p in sorted(ep.DATA.rglob('*')) if p.is_file()),
             *sorted(HERE.glob('epistemic_*.py'))]
    return {str(p.relative_to(HERE.parent)): ec.sha256(p) for p in paths}


def reused_files(reuse) -> dict[str, str]:
    """Hashes of the unit and vector files of a finished run, after checking them against its records."""
    reuse = Path(reuse)
    units = json.loads((reuse / 'units.json').read_text())
    frozen = json.loads((reuse / 'freeze.json').read_text())['units']
    hashes = {f'units-{t}.jsonl': ec.sha256(reuse / f'units-{t}.jsonl') for t in TYPES}
    if units != frozen or any(hashes[f'units-{t}.jsonl'] != frozen['units_sha256'][t] for t in TYPES):
        raise SystemExit('refused: unit files differ from the freeze.json of the run to reuse')
    for t in TYPES:
        mark = json.loads((reuse / f'vectors-{t}.json').read_text())
        if mark['units_sha256'] != frozen['units_sha256'][t] or mark['done'] != frozen['units'][t]:
            raise SystemExit(f'refused: vectors of {t} are incomplete or of other units')
        hashes[f'vectors-{t}.npy'] = ec.sha256(reuse / f'vectors-{t}.npy')
    return hashes


def _state(out, reuse, raw, frame) -> dict:
    out = Path(out)
    return {'files': frozen_files(), 'definitions': DEFINITIONS, 'frame_sha256': ec.sha256(frame),
            'units': json.loads((Path(reuse) / 'units.json').read_text()), 'reused': reused_files(reuse),
            'pair_vectors': {n: ec.sha256(out / n) for n in ('pair-vectors.npy', 'pair-vectors.json')},
            'raw_pairs': {p.name: ec.sha256(p) for p in sorted(Path(raw).glob('*.jsonl'))}}


def freeze(out, reuse, raw, frame, model_dir) -> dict:
    model = Path(model_dir)
    record = _state(out, reuse, raw, frame) | {
        'model_sha256': {p.name: ec.sha256(p) for p in sorted(model.iterdir()) if p.is_file()},
        'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    if record['frame_sha256'] != record['units']['frame_sha256']:
        raise SystemExit('refused: the units were cut from another frame')
    (Path(out) / 'freeze.json').write_text(json.dumps(record, indent=1), encoding='utf-8')
    return record


def check_freeze(out, reuse, raw, frame) -> dict:
    record = json.loads((Path(out) / 'freeze.json').read_text(encoding='utf-8'))
    changed = [k for k, v in _state(out, reuse, raw, frame).items() if record.get(k) != v]
    if changed:
        raise SystemExit(f'refused: {", ".join(changed)} differ from freeze.json')
    return record


# --- pairs ------------------------------------------------------------------------------------------

FIELDS = {'high': 'pole_high', 'low': 'pole_low', 'plain': 'plain'}


def _key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def pair_rows(raw) -> dict[str, dict[str, list[dict]]]:
    """{set: {dimension: rows}}: iteration 1, iteration 2, and iteration 2 as written."""
    written = {d: [] for d in DIMS}
    for r in ep.read_raw(Path(raw)):
        written[r['dimension']].append(r)
    basic = {d: ep.filter_pairs([{k: v for k, v in r.items() if k != 'set'} for r in rows])[0]
             for d, rows in written.items()}
    return {'r312': {d: ep.load_pairs(d) for d in DIMS}, 'r313': {d: ep.load_pairs(d, 'r313') for d in DIMS},
            'as_written': basic}


def embed_pairs(out, reuse, raw, embedder, sample: int = 16) -> dict:
    """Embed every pair text once; also embed a few stored units again to check the stored vectors."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    texts = {}
    for sets in pair_rows(raw).values():
        for rows in sets.values():
            texts |= {_key(r[f]): r[f] for r in rows for f in FIELDS.values() if f in r}
    keys = sorted(texts)
    np.save(out / 'pair-vectors.npy', ec.vectors(embedder, [texts[k] for k in keys]))
    check = {}
    for t in TYPES:
        store = np.load(Path(reuse) / f'vectors-{t}.npy', mmap_mode='r')
        at = set(np.linspace(0, len(store) - 1, sample).astype(int).tolist())
        rows = [(i, u['text']) for i, u in enumerate(ec.read_jsonl(Path(reuse) / f'units-{t}.jsonl'))
                if i in at]
        again = ec.vectors(embedder, [x for _, x in rows])
        check[t] = float((again * store[[i for i, _ in rows]]).sum(axis=1).min())
    meta = {'model': embedder.model_id, 'keys': keys, 'stored_vectors_lowest_cosine': check,
            'sample_per_type': sample}
    (out / 'pair-vectors.json').write_text(json.dumps(meta), encoding='utf-8')
    return {'texts': len(keys), 'stored_vectors_lowest_cosine': check}


class PairVectors:
    def __init__(self, out):
        self.meta = json.loads((Path(out) / 'pair-vectors.json').read_text())
        self._row = {k: i for i, k in enumerate(self.meta['keys'])}
        self._data = np.load(Path(out) / 'pair-vectors.npy')

    def diffs(self, rows, first='high', second='low') -> np.ndarray:
        a, b = ([self._row[_key(r[FIELDS[f]])] for r in rows] for f in (first, second))
        return self._data[a].astype(float) - self._data[b].astype(float)


def direction_table(diffs, rows) -> dict[str, np.ndarray]:
    """Named directions of one dimension: all pairs, halves, writers, and writer and generation."""
    writer = np.array([r['writer'] for r in rows])
    seed = np.array([r.get('seed', 0) for r in rows])
    table = {'full': ed.direction(diffs)}
    for s in range(ed.SEEDS):
        a, b = ed.split_halves(len(diffs), s)
        table[f'half:{s}:a'], table[f'half:{s}:b'] = ed.direction(diffs[a]), ed.direction(diffs[b])
    for w in np.unique(writer):
        table[f'writer:{w}'] = ed.direction(diffs[writer == w])
        if seed.any():
            for s in ep.SEEDS:
                table[f'seed:{w}:{s}'] = ed.direction(diffs[(writer == w) & (seed == s)])
    return table


def _compared(table) -> dict[str, list[tuple[str, str]]]:
    """Pairs of direction names that share no contrast pair."""
    writers = [k for k in table if k.startswith('writer:')]
    return {'split_half': [(f'half:{s}:a', f'half:{s}:b') for s in range(ed.SEEDS)],
            'between_writers': list(combinations(writers, 2)),
            'between_seeds': [(k, f'{k[:-1]}2') for k in table if k.startswith('seed:') and k.endswith(':1')]}


def _low_mid(values) -> dict:
    return {'min': float(np.min(values)), 'median': float(np.median(values))} if len(values) else {
        'min': float('nan'), 'median': float('nan')}


def pair_report(rows, diffs, version) -> dict:
    """Figures on the pairs of one dimension; nothing here touches the corpus."""
    writer = np.array([r['writer'] for r in rows])
    table = direction_table(diffs, rows)
    names = _compared(table)
    zero = np.zeros_like(diffs)
    held = ed.held_out(diffs, zero, writer)
    m = [[em.score(r[FIELDS[k]], version)[r['dimension']]['score'] for r in rows] for k in ('high', 'low')]
    marker = ed.marker_pairs(*m)
    cues = {}
    for r in rows:
        a, b = (set(ep._norm(r[FIELDS[k]]).split()) for k in ('high', 'low'))
        for w in ep.one_sided(r):
            cues.setdefault((w, w in a), []).append(1)
    return {'pairs': len(rows), 'with_plain': sum('plain' in r for r in rows),
            'mean_words': {k: float(np.mean([len(r[FIELDS[k]].split()) for r in rows])) for k in ('high', 'low')},
            'cosines': {k: _low_mid([table[a] @ table[b] for a, b in v]) for k, v in names.items()},
            'held_out_direction': held | {'mean': float(np.mean(list(held.values()))),
                                          'null_mean': ed.held_out_null(diffs, zero, writer)},
            'markers_on_pairs': marker,
            'largest_cue_word_share': max(map(len, cues.values())) / len(rows)}


# --- units ------------------------------------------------------------------------------------------

def load_numbers(reuse, kind, versions=(2,)) -> dict:
    """Streamed numbers per unit. ``keep``: first occurrence of its text; ``area``: number per document."""
    meta = json.loads((Path(reuse) / 'units.json').read_text())
    n, shape = meta['units'][kind], (meta['units'][kind], len(DIMS))
    out = {v: {k: np.zeros(shape, np.float32) for k in ('score', 'high', 'low')} for v in versions}
    doc, words, pos = np.zeros(n, int), np.zeros(n, int), np.zeros(n)
    keep, usable, members = np.zeros(n, bool), np.zeros(n, bool), []
    seen, areas, area = set(), {}, np.zeros(meta['documents'], int)
    for i, u in enumerate(ec.read_jsonl(Path(reuse) / f'units-{kind}.jsonl')):
        text = u['text']
        for v in versions:
            got = em.score(text, v)
            for j, d in enumerate(DIMS):
                for k, column in out[v].items():
                    column[i, j] = got[d][k]
        key = hashlib.sha256(' '.join(text.split()).encode()).digest()[:16]
        keep[i] = key not in seen
        seen.add(key)
        doc[i], pos[i], words[i], usable[i] = u['doc'], u['pos'], len(text.split()), not ex.is_debris(text)
        area[u['doc']] = areas.setdefault(u['area'], len(areas))
        members.append(tuple(hash(s) for s in u['members']))
    return {'markers': out, 'doc': doc, 'pos': pos, 'words': words, 'keep': keep, 'usable': usable,
            'members': members, 'area': area}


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


# --- analysis ---------------------------------------------------------------------------------------

def axes_of(nums, version, splits=False) -> dict[str, dict]:
    """Marker side of each axis on the kept units: score, groups, and the other axes it is compared to."""
    keep, got = nums['keep'], nums['markers'][version]
    s, h, low = (got[k][keep].astype(float) for k in ('score', 'high', 'low'))
    j = DIMS.index('inferred_observed')
    if not splits:
        return {d: {'m': s[:, i], 'high': s[:, i] > 0, 'low': s[:, i] < 0,
                    'free': (h[:, i] == 0) & (low[:, i] == 0),
                    'other': {o: s[:, k] for k, o in enumerate(DIMS) if o != d}} for i, d in enumerate(DIMS)}
    others = {o: s[:, k] for k, o in enumerate(DIMS) if k != j}
    one = dict(zip(SPLITS, (h[:, j], low[:, j])))
    return {name: {'m': one[name], 'high': one[name] > 0, 'low': np.zeros(len(s), bool),
                   'free': (h[:, j] == 0) & (low[:, j] == 0),
                   'other': others | {o: one[o] for o in SPLITS if o != name}} for name in SPLITS}


def _decile(d, axis, words, doc, top: bool) -> dict:
    cut = np.quantile(d, 0.9 if top else 0.1)
    at = d >= cut if top else d <= cut
    return {'median_words': float(np.median(words[at])), 'marker_free': float(axis['free'][at].mean()),
            'three_largest_documents': float(np.sort(np.bincount(doc[at]))[-3:].sum() / at.sum())}


def analyse_axis(axis, scores, shuffled, floor, nums, draws) -> tuple[dict, dict]:
    """All figures of one dimension (or split) on one unit type, and bootstrap draws for the unit rule.

    ``scores``: {direction name: D per kept unit}; ``shuffled``, ``floor``: D per unit and null draw."""
    keep, area = nums['keep'], nums['area']
    doc, m, d = nums['doc'][keep], axis['m'], scores['full'].astype(float)
    marked = ~axis['free']
    own, boot = es.spearman(m, d), es.bootstrap_spearman(m, d, doc, draws)
    only = es.spearman(m[marked], d[marked]) if marked.any() else float('nan')
    boot_only = (es.bootstrap_spearman(m[marked], d[marked], doc[marked], draws) if marked.any()
                 else np.full(len(draws), np.nan))
    per_doc = es.per_document(m, d, doc)
    unit_area = area[doc]
    per_area = [es.spearman(m[unit_area == a], d[unit_area == a]) for a in np.unique(unit_area)
                if (unit_area == a).sum() >= LEAST]
    poles, pole_boot = {}, {}
    for name, (a, b) in {'high_vs_free': ('high', 'free'), 'free_vs_low': ('free', 'low'),
                         'high_vs_low': ('high', 'low')}.items():
        poles[name], pole_boot[name] = es.auc_report(d, axis[a], axis[b], doc, area, draws, LEAST)
    other = {o: es.spearman(x, d) for o, x in axis['other'].items()}
    other_boot = np.abs([es.bootstrap_spearman(x, d, doc, draws) for x in axis['other'].values()])
    worst = max(other, key=lambda o: abs(np.nan_to_num(other[o])))
    pairs = {k: {f'{a}~{b}': es.spearman(scores[a], scores[b]) for a, b in v}
             for k, v in _compared(scores).items()}
    null, rand = (es.signed_summary(es.spearman_columns(m[:, None], x)[0]) for x in (shuffled, floor))
    report = {
        'n': len(m), 'marker_coverage': float(marked.mean()), 'marked_high': int(axis['high'].sum()),
        'marked_low': int(axis['low'].sum()), 'marker_free': int(axis['free'].sum()),
        'agreement': {
            'spearman': own, 'ci': es.interval(boot), 'null': null['mean_abs'],
            'docs_positive_share': float((per_doc > 0).sum() / len(area)), 'marked_only': only,
            'marked_only_ci': es.interval(boot_only), 'within_document': float(np.nanmedian(per_doc)),
            'lowest_area': float(np.nanmin(per_area)) if per_area else float('nan'),
            'null_signed': null, 'random_floor': rand},
        'stability': {'split_half': _low_mid(list(pairs['split_half'].values())),
                      'between_writers': _low_mid(list(pairs['between_writers'].values())) | pairs['between_writers'],
                      'between_seeds': _low_mid(list(pairs['between_seeds'].values())) | pairs['between_seeds']},
        'poles': poles,
        'margin': {'own': own, 'largest_other': other[worst], 'other': worst,
                   'value': own - abs(other[worst]), 'ci': es.interval(boot - other_boot.max(axis=0))},
        'deciles': {'top': _decile(d, axis, nums['words'][keep], doc, True),
                    'bottom': _decile(d, axis, nums['words'][keep], doc, False)}}
    rule = {'marked_agreement': boot_only,
            'pole_auc': np.mean([pole_boot['high_vs_free'], pole_boot['free_vs_low']], axis=0)}
    return report, rule


def shape_of(report) -> tuple[str, str]:
    """The frozen ``shape`` rule, and the figures behind the answer."""
    high, low = (report['poles'][k]['ci'][0] > 0.5 for k in ('high_vs_free', 'free_vs_low'))
    margin, writers = report['margin']['ci'][0], report['stability']['between_writers']['min']
    distinct = margin > 0 and writers >= WRITER_FLOOR
    shape = ('not_distinct' if not distinct or not (high or low) else 'two_sided' if high and low
             else 'one_sided_high' if high else 'one_sided_low')
    reason = (f'high pole {"measured" if high else "not measured"}, low pole '
              f'{"measured" if low else "not measured"}; margin {report["margin"]["value"]:.3f}, lower bound '
              f'{margin:.3f} {"above" if margin > 0 else "not above"} 0; lowest between-writer correlation '
              f'{writers:.3f} {"at or above" if writers >= WRITER_FLOOR else "below"} {WRITER_FLOOR}')
    return shape, reason


def analyse_set(reuse, kind, nums, axes, tables, diffs, draws, nulls=NULLS):
    """({axis: report}, {axis: rule draws}, {axis: full D scores}) of one set of directions."""
    keep = nums['keep']
    floor = project(reuse, kind, ed.random_directions(next(iter(diffs.values())).shape[1], nulls, BOOT_SEED), keep)
    reports, rules, full = {}, {}, {}
    for name, axis in axes.items():
        table = tables[name]
        got = project(reuse, kind, np.stack(list(table.values())), keep)
        scores = {k: got[:, i] for i, k in enumerate(table)}
        shuffled = project(reuse, kind, ed.shuffled_directions(diffs[name], nulls), keep)
        reports[name], rules[name] = analyse_axis(axis, scores, shuffled, floor, nums, draws)
        full[name] = scores['full'].astype(float)
    return reports, rules, full


def matrices(axes, full) -> dict:
    """Marker (row) by direction (column) agreement, D by D correlation, and the row margins."""
    m, d = (np.column_stack([x[k] for k in axes]) for x in ({k: a['m'] for k, a in axes.items()}, full))
    cross = es.spearman_columns(m, d)
    rows = {k: float(cross[i, i] - np.abs(np.delete(cross[i], i)).max()) for i, k in enumerate(axes)}
    return {'ids': list(axes), 'marker_by_direction': cross.tolist(), 'row_margin': rows,
            'score_correlation': es.spearman_columns(d, d).tolist()}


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
                got = em.score(u['text'])[dim]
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
            'poles': {k: {f: v for f, v in p.items() if f != 'areas_counted'} for k, p in r['poles'].items()},
            'margin': r['margin']}


def build_results(m, examples, shown, embedder_id) -> dict:
    """The version 2 results file from the metrics and the example records."""
    units, shapes, favoured = m['units'], m['shapes'], m['comparison']['favoured']
    dims = []
    for dim in DIMS:
        name, high, low, definition, markers = CARDS[dim]
        p, (groups, rows) = m['pairs']['r313'][dim], examples[dim]
        measured = {'high': units[shown][dim]['poles']['high_vs_free']['ci'][0] > 0.5,
                    'low': units[shown][dim]['poles']['free_vs_low']['ci'][0] > 0.5, None: None}
        dims.append({
            'id': dim, 'name': name, 'pole_high': high, 'pole_low': low, 'definition': definition,
            'markers': markers, 'shape': shapes[dim]['shape'], 'shape_reason': shapes[dim]['reason'],
            'units': {t: _page_unit(units[t][dim]) for t in TYPES},
            'heldout_pairs': {'direction': p['held_out_direction']['mean'],
                              'markers': p['markers_on_pairs']['wins'],
                              'marker_ties': p['markers_on_pairs']['ties']},
            'example_groups': {k: {'pole': ex.KINDS[k], 'pole_measured': measured[ex.KINDS[k]], **g}
                               for k, g in groups.items()},
            'examples': rows})
    splits = [] if shapes['inferred_observed']['shape'] != 'not_distinct' else [
        {'id': s, 'name': SPLIT_CARDS[s][0], 'definition': SPLIT_CARDS[s][3],
         'pairs': m['pairs']['splits'][s], 'shape': shapes[s]['shape'], 'shape_reason': shapes[s]['reason'],
         'units': {t: _page_unit(units[t][s]) for t in TYPES}} for s in SPLITS]
    note = (f'By the rule fixed before the run the figures favour {favoured}.' if favoured else
            'By the rule fixed before the run the figures do not separate the unit types.')
    counts = m['deduplication']
    cross = m['matrices'][RULE_UNIT]
    results = clean({
        'version': 2, 'run': RUN,
        'basis': {'documents': m['documents'], 'embedder': embedder_id, 'built_by': 'LLM-built; no human labels',
                  'units': {t: c['kept'] for t, c in counts.items()},
                  'duplicates_removed': {t: c['removed'] for t, c in counts.items()},
                  'pairs': {'writers': len(ep.WRITERS), 'seeds': len(ep.SEEDS),
                            'per_dimension': min(m['pairs']['r313'][d]['pairs'] for d in DIMS)}},
        'dimensions': dims, 'provisional_splits': splits,
        'unit_comparison': {'favoured': favoured, 'note': note,
                            'rows': [{'unit': t, **m['figures'][t]} for t in TYPES]},
        'dimension_overlap': {'ids': list(DIMS), 'cosine': m['pairs']['cosine']['r313'],
                              'score_correlation': cross['score_correlation']},
        'cross_agreement': {'ids': list(DIMS), 'spearman': cross['marker_by_direction']},
        'position': m['position'][shown], 'caveats': list(CAVEATS)})
    er.explain(results)
    er.check(results)
    return results


def run(out, reuse, raw, frame, *, draws: int = DRAWS, nulls: int = NULLS) -> tuple[dict, dict]:
    """One frozen run; writes ``metrics.json`` (numbers) and ``results.json`` (operator page)."""
    began, out = time.perf_counter(), Path(out)
    record = check_freeze(out, reuse, raw, frame)
    pv, sets = PairVectors(out), pair_rows(raw)
    diffs = {s: {d: pv.diffs(rows) for d, rows in per.items()} for s, per in sets.items()}
    tables = {s: {d: direction_table(diffs[s][d], sets[s][d]) for d in DIMS} for s in ('r312', 'r313')}
    triples = [r for r in sets['r313'][ep.TRIPLE] if 'plain' in r]
    split_diffs = {s: pv.diffs(triples, *SPLIT_CARDS[s][1:3]) for s in SPLITS}
    split_tables = {s: direction_table(split_diffs[s], triples) for s in SPLITS}
    full = {s: np.stack([tables[s][d]['full'] for d in DIMS]) for s in tables}
    metrics = {
        'documents': record['units']['documents'],
        'pairs': {'r312': {d: pair_report(sets['r312'][d], diffs['r312'][d], 1) for d in DIMS},
                  'r313': {d: pair_report(sets['r313'][d], diffs['r313'][d], 2) for d in DIMS},
                  'splits': {s: len(triples) for s in SPLITS},
                  'cosine': {s: f @ f.T for s, f in full.items()} | {
                      'splits': float(split_tables[SPLITS[0]]['full'] @ split_tables[SPLITS[1]]['full'])},
                  'leakage': {s: ed.leakage_matrix(d) for s, d in diffs.items()},
                  'stored_vectors_lowest_cosine': pv.meta['stored_vectors_lowest_cosine']},
        'units': {}, 'matrices': {}, 'position': {}, 'coherence': {}, 'figures': {}, 'deduplication': {}}
    metrics['pairs']['cosine'] = {k: v.tolist() if isinstance(v, np.ndarray) else v
                                  for k, v in metrics['pairs']['cosine'].items()}
    sample = es.document_draws(record['units']['documents'], draws, BOOT_SEED)
    boot, parts, kept = {}, None, {}
    for kind in TYPES:
        nums = load_numbers(reuse, kind, (2, 1) if kind == RULE_UNIT else (2,))
        axes = axes_of(nums, 2)
        reports, rules, scores = analyse_set(reuse, kind, nums, axes, tables['r313'], diffs['r313'], sample, nulls)
        more, _, _ = analyse_set(reuse, kind, nums, axes_of(nums, 2, True), split_tables, split_diffs, sample, nulls)
        metrics['units'][kind] = reports | more
        metrics['matrices'][kind] = matrices(axes, scores)
        metrics['position'][kind] = position_report(nums, scores)
        n = len(nums['keep'])
        metrics['deduplication'][kind] = {'units': n, 'kept': int(nums['keep'].sum()),
                                          'removed': n - int(nums['keep'].sum()),
                                          'debris_for_examples': int((~nums['usable'])[nums['keep']].sum())}
        if kind == 'clause':
            every = project(reuse, kind, full['r313'])
            parts = {'members': nums['members'], 'scores': {d: every[:, j] for j, d in enumerate(DIMS)}}
        else:
            metrics['coherence'][kind] = coherence_report(nums, scores, parts)
        for measure in ('marked_agreement', 'pole_auc'):
            boot.setdefault(measure, {})[kind] = np.mean([rules[d][measure] for d in DIMS], axis=0)
        metrics['figures'][kind] = {
            'marked_agreement': np.mean([reports[d]['agreement']['marked_only'] for d in DIMS]),
            'pole_auc': np.mean([reports[d]['poles'][p]['auc'] for d in DIMS for p in ('high_vs_free', 'free_vs_low')]),
            'agreement': np.mean([reports[d]['agreement']['spearman'] for d in DIMS]),
            'stability': np.mean([min(reports[d]['stability'][k]['min'] for k in (
                'split_half', 'between_writers', 'between_seeds')) for d in DIMS]),
            'coherence': None if kind == 'clause' else
                1 - np.mean([c['mixed_share'] for c in metrics['coherence'][kind].values()])}
        if kind == RULE_UNIT:
            metrics['entanglement'] = {'r313': entanglement(reuse, kind, nums, axes, scores)}
            metrics['before'] = {}
            for label, version in (('r312', 1), ('r312_new_markers', 2)):
                old_axes = axes_of(nums, version)
                old, _, old_scores = analyse_set(reuse, kind, nums, old_axes, tables['r312'], diffs['r312'], sample, nulls)
                metrics['before'][label] = {'units': old, 'matrices': matrices(old_axes, old_scores)}
                if version == 1:
                    metrics['entanglement']['r312'] = entanglement(reuse, kind, nums, old_axes, old_scores)
                    metrics['before'][label]['shapes'] = {d: dict(zip(('shape', 'reason'), shape_of(old[d]))) for d in DIMS}
        kept[kind] = ({k: nums[k] for k in ('keep', 'usable', 'doc', 'area')}, axes, scores)
        print(kind, 'analysed', round(time.perf_counter() - began), flush=True)
    metrics['comparison'] = compare_units(boot)
    metrics['figure_ci'] = {m: {t: es.interval(x) for t, x in per.items()} for m, per in boot.items()}
    metrics['shapes'] = {a: dict(zip(('shape', 'reason'), shape_of(metrics['units'][RULE_UNIT][a])))
                         for a in (*DIMS, *SPLITS)}
    shown = metrics['comparison']['favoured'] or RULE_UNIT
    examples = example_rows(reuse, frame, shown, *kept[shown])
    metrics |= {'shown': shown, 'example_groups': {d: g for d, (g, _) in examples.items()}, 'draws': draws,
                'null_draws': nulls, 'run_seconds': time.perf_counter() - began,
                'freeze_sha256': ec.sha256(out / 'freeze.json')}
    results = build_results(metrics, examples, shown, pv.meta['model'])
    metrics = clean(metrics)
    for name, data in (('metrics.json', metrics), ('results.json', results)):
        (out / name).write_text(json.dumps(data, indent=1, ensure_ascii=False, allow_nan=False),
                                encoding='utf-8')
    return metrics, results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=('embed-pairs', 'freeze', 'run'))
    for name in ('out', 'reuse', 'raw', 'frame', 'model-dir'):
        ap.add_argument(f'--{name}', type=Path, required=name in ('out', 'reuse', 'raw'))
    args = ap.parse_args(argv)
    need = {'embed-pairs': ('model_dir',), 'freeze': ('frame', 'model_dir'), 'run': ('frame',)}[args.cmd]
    if any(getattr(args, n) is None for n in need):
        ap.error(f'{args.cmd} needs {", ".join(need)}')
    if args.cmd == 'embed-pairs':
        print(json.dumps(embed_pairs(args.out, args.reuse, args.raw, ec.bge_m3(args.model_dir)), indent=1))
    elif args.cmd == 'freeze':
        print(json.dumps(freeze(args.out, args.reuse, args.raw, args.frame, args.model_dir)['files'], indent=1))
    else:
        metrics, _ = run(args.out, args.reuse, args.raw, args.frame)
        print(json.dumps({'shapes': metrics['shapes'], 'favoured': metrics['comparison']['favoured'],
                          'seconds': metrics['run_seconds']}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
