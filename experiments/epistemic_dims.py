"""EP-01 pilot: freeze, then score every unit two ways and compare (D-026). Numbers are LLM-built.

Caller: ``python -m experiments.epistemic_dims freeze|run --out DIR --frame FILE --model-dir DIR``
after ``epistemic_pairs`` (contrast pairs) and ``epistemic_corpus`` (units and vectors). ``freeze``
hashes the lexicon, the pairs, the code and the definitions below; ``run`` refuses when any of them
changed. Results stay in the private ``--out``; experiment code, not product code.

Memory: unit texts are streamed; vectors are read from the memory-mapped file in blocks of 8192;
only numbers are held (one score row per unit and direction of one unit type at a time).
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import epistemic_directions as ed
from experiments import epistemic_markers as em
from experiments import epistemic_pairs as ep
from experiments import epistemic_stats as es
from experiments import epistemic_units as eu

HERE = Path(__file__).resolve().parent
DIMS, TYPES = em.DIMENSIONS, eu.TYPES
BLOCK, DRAWS, BOOT_SEED, MIXED_Z = 8192, 1000, 312, 0.5

DEFINITIONS = {
    'marker_score': '(H - L) / (H + L + 1) over marker matches of the high and low pole families.',
    'direction_score': 'Projection of the unit vector on the normalised mean of (high - low) over all '
        'pairs of the dimension. Where shown as a z value: minus the mean, divided by the standard '
        'deviation, over all units of the same type.',
    'agreement': 'Per dimension and unit type: Spearman correlation between M and D over all units. '
        'Interval: 95 % percentile bootstrap, 1000 resamples of whole documents. Null: mean of the '
        'absolute correlation between M and 20 shuffled-pole directions. Unit-type figure: mean of '
        'the five correlations.',
    'stability': 'Per dimension and unit type: Spearman correlation between the D scores of the same '
        'units under two directions built from disjoint pairs. split_half_min: lowest over 20 random '
        'halvings of the pairs. between_writers_min: lowest over the three pairs of writers. '
        'Unit-type figure: mean over the five dimensions of the lower of the two. D only: M is '
        'deterministic.',
    'coherence': 'Members are the clauses inside the unit. A member is on the high (low) pole when '
        'its D score is more than 0.5 standard deviations above (below) the mean of all clauses. A '
        'unit is mixed when it has members on both poles. Unit-type figure: 1 minus the share of '
        'mixed units, over all units whose member '
        'sentences all have their clauses in the clause sample, mean over the five dimensions. Also reported: the mean absolute '
        'gap between the unit D score and the mean D score of its members, in clause standard '
        'deviations, over units with two or more members; and, for windows, both figures with '
        'sentences as members. A clause has no smaller member, so its coherence is not defined '
        '(null) and is not compared.',
    'favoured_unit': 'On each measure the unit types are compared in pairs on the same 1000 document '
        'resamples (for stability the pair of directions that gives the minimum in the full data is '
        'kept). A type beats another on a measure when the 95 % interval of the difference is '
        'above 0. The favoured type wins more measures than it loses against every other type; '
        'if none does, the figures do not separate the types.',
    'position': 'Out-of-fold R2 (5 folds, whole documents) of a linear fit of the relative position '
        'from the five D scores; the baseline shuffles position inside each document, mean of 20.',
    'examples': 'For the favoured type (sentence if none), by percentile rank: both_high = largest '
        'minimum of the two ranks; both_low = smallest maximum; disagree = largest absolute '
        'difference; five each, at most one per document, ties by order in the corpus.',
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
        'universal quantifiers, bare plural subjects, habitual adverbs; against proper names, '
        'numerals, past events'),
    'prescriptive_descriptive': ('Prescriptive vs descriptive', 'prescriptive', 'descriptive',
        'Whether the text says what should be done, or how things are.',
        'should/shall/must, recommend and similar, imperatives; against existence and '
        'composition verbs'),
    'hedged_asserted': ('Hedged vs asserted', 'hedged', 'asserted',
        'Whether the claim is put forward with reservation, or flatly or with confidence.',
        'hedges; against boosters'),
}
CAVEATS = (
    'No human labels were used; pairs, marker lists and code are LLM-built.',
    'Markers and directions can react to the same surface words, so agreement is not proof that '
    'either measures the intended dimension.',
    'The held-out pairs are model-written, not real prose.',
    'Topic has not been removed from the directions.',
    'English only.',
    'The documents differ much in length; long ones weigh more in figures over all units.',
)


def frozen_files() -> dict[str, str]:
    paths = [em.LEXICON, *sorted(ep.DATA.glob('*')), *sorted(HERE.glob('epistemic_*.py'))]
    return {str(p.relative_to(HERE.parent)): ec.sha256(p) for p in paths}


def freeze(out, frame, model_dir) -> dict:
    model = Path(model_dir)
    record = {'files': frozen_files(), 'definitions': DEFINITIONS, 'frame_sha256': ec.sha256(frame),
              'units': json.loads((Path(out) / 'units.json').read_text()),
              'model_sha256': {p.name: ec.sha256(p) for p in sorted(model.iterdir()) if p.is_file()},
              'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    (Path(out) / 'freeze.json').write_text(json.dumps(record, indent=1), encoding='utf-8')
    return record


def check_freeze(out, frame) -> dict:
    record = json.loads((Path(out) / 'freeze.json').read_text(encoding='utf-8'))
    units = json.loads((Path(out) / 'units.json').read_text())
    if (record['files'] != frozen_files() or record['definitions'] != DEFINITIONS
            or record['units'] != units or record['frame_sha256'] != units['frame_sha256']
            or ec.sha256(frame) != units['frame_sha256']
            or units['units_code_sha256'] != ec.sha256(eu.__file__)):
        raise SystemExit('refused: lexicon, pairs, code, definitions or units differ from freeze.json')
    return record


def _n(x, digits=4):
    """JSON number; null for an undefined figure."""
    x = float(x)
    return round(x, digits) if np.isfinite(x) else None


def pair_report(embedder):
    """(directions {dimension: {name: vector}}, report) from the tracked pairs."""
    directions, report, flat = {}, {}, {}
    for dim in DIMS:
        rows = ep.load_pairs(dim)
        writers = np.array([r['writer'] for r in rows])
        high = ec.vectors(embedder, [r['pole_high'] for r in rows]).astype(float)
        low = ec.vectors(embedder, [r['pole_low'] for r in rows]).astype(float)
        diffs = high - low
        table = {'full': ed.direction(diffs)}
        table |= {f'writer:{w}': ed.direction(diffs[writers == w]) for w in ep.WRITERS}
        for s in range(ed.SEEDS):
            a, b = ed.split_halves(len(diffs), s)
            table[f'half:{s}:a'], table[f'half:{s}:b'] = ed.direction(diffs[a]), ed.direction(diffs[b])
            table[f'null:{s}'] = ed.shuffled_direction(diffs, s)
        directions[dim], flat[dim] = table, diffs
        pairs_w = list(combinations(ep.WRITERS, 2))
        halves = ed.split_half_cosines(diffs)
        signs = [ed._flip(len(diffs), s) for s in range(ed.SEEDS)]
        null_half = [ed.split_half_cosines(diffs * g, seeds=1)[0] for g in signs]
        null_writer = [float(ed.direction((diffs * g)[writers == a]) @ ed.direction((diffs * g)[writers == b]))
                       for g in signs for a, b in pairs_w]
        m = [[em.score(r[k])[dim]['score'] for r in rows] for k in ('pole_high', 'pole_low')]
        held = ed.held_out(high, low, writers)
        marker = ed.marker_pairs(*m)
        words = [np.mean([len(r[k].split()) for r in rows]) for k in ('pole_high', 'pole_low')]
        report[dim] = {
            'pairs': {w: int((writers == w).sum()) for w in ep.WRITERS},
            'mean_words': {'high': _n(words[0], 1), 'low': _n(words[1], 1)},
            'split_half_cosine': {'min': _n(min(halves)), 'median': _n(np.median(halves)),
                                  'null_mean': _n(np.mean(null_half))},
            'writer_cosine': {f'{a}~{b}': _n(table[f'writer:{a}'] @ table[f'writer:{b}'])
                              for a, b in pairs_w} | {'null_mean': _n(np.mean(null_writer))},
            'held_out_direction': {w: _n(v) for w, v in held.items()} | {
                'mean': _n(np.mean(list(held.values()))),
                'null_mean': _n(ed.held_out_null(high, low, writers))},
            'markers_on_pairs': {k: _n(v) for k, v in marker.items()} | {
                # random pole labels: a win and a loss are equally likely, ties stay ties
                'null_wins': _n((marker['wins'] + marker['losses']) / 2)}}
    full = np.stack([directions[d]['full'] for d in DIMS])
    nulls = [np.stack([ed.direction(flat[d] * ed._flip(len(flat[d]), 1000 * i + s))
                       for i, d in enumerate(DIMS)]) for s in range(ed.SEEDS)]
    off = ~np.eye(len(DIMS), dtype=bool)
    overlap = {'ids': list(DIMS), 'cosine': [[_n(v) for v in row] for row in full @ full.T],
               'null_mean_abs': _n(np.mean([np.abs((n @ n.T)[off]).mean() for n in nulls]))}
    return directions, {'dimensions': report, 'overlap': overlap}


def load_numbers(out, kind):
    """Streamed per-unit numbers: M scores, marker counts, document, position, members."""
    n = json.loads((Path(out) / 'units.json').read_text())['units'][kind]
    m, fired = np.zeros((n, len(DIMS)), np.float32), np.zeros((n, len(DIMS)), bool)
    doc, pos, members = np.zeros(n, int), np.zeros(n), []
    for i, u in enumerate(ec.read_jsonl(Path(out) / f'units-{kind}.jsonl')):
        got = em.score(u['text'])
        for j, d in enumerate(DIMS):
            m[i, j], fired[i, j] = got[d]['score'], bool(got[d]['hits'])
        doc[i], pos[i] = u['doc'], u['pos']
        members.append(tuple(hash(s) for s in u['members']))
    return {'m': m, 'fired': fired, 'doc': doc, 'pos': pos, 'members': members}


def project(out, kind, directions) -> dict[str, dict[str, np.ndarray]]:
    names = [(d, k) for d in DIMS for k in directions[d]]
    matrix = np.stack([directions[d][k] for d, k in names]).astype(np.float32)
    store = np.load(Path(out) / f'vectors-{kind}.npy', mmap_mode='r')
    scores = np.empty((len(store), len(names)), np.float32)
    for i in range(0, len(store), BLOCK):
        scores[i:i + BLOCK] = np.asarray(store[i:i + BLOCK]) @ matrix.T
    result = {d: {} for d in DIMS}
    for j, (d, k) in enumerate(names):
        result[d][k] = scores[:, j]
    return result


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


def _pct(x):
    return (es.ranks(x) - 0.5) / len(x)


def pick_examples(m, d, doc, per_group: int = 5) -> dict[str, list[int]]:
    a, b = _pct(m), _pct(d)
    keys = {'both_high': -np.minimum(a, b), 'both_low': np.maximum(a, b), 'disagree': -np.abs(a - b)}
    picked = {}
    for kind, key in keys.items():
        rows, docs = [], set()
        for i in np.argsort(key, kind='stable'):
            if doc[i] not in docs:
                rows.append(int(i))
                docs.add(doc[i])
                if len(rows) == per_group:
                    break
        picked[kind] = rows
    return picked


def compare_units(boot) -> dict:
    """``boot``: {measure: {type: draws}}. Pairwise wins and the favoured type, or None."""
    wins = {t: dict.fromkeys((u for u in TYPES if u != t), 0) for t in TYPES}
    table = []
    for measure, per in boot.items():
        for a, b in combinations([t for t in TYPES if t in per], 2):
            lo, hi = es.interval(per[a] - per[b])
            table.append({'measure': measure, 'a': a, 'b': b, 'difference_ci': [_n(lo), _n(hi)]})
            if lo > 0:
                wins[a][b] += 1
            elif hi < 0:
                wins[b][a] += 1
    best = [t for t in TYPES if all(wins[t][u] > wins[u][t] for u in wins[t])]
    return {'favoured': best[0] if best else None, 'wins': wins, 'differences': table}


def analyse_type(kind, nums, scores, clause, sentence, draws, n_docs):
    """All step-6 figures of one unit type, and its bootstrap draws per measure."""
    doc, out = nums['doc'], {}
    boot = {'agreement': [], 'stability': [], 'coherence': []}
    for j, dim in enumerate(DIMS):
        m, table = nums['m'][:, j], scores[dim]
        d, fired = table['full'], nums['fired'][:, j]
        rho, sample = es.spearman(m, d), es.bootstrap_spearman(m, d, doc, draws)
        nulls = [es.spearman(m, table[f'null:{s}']) for s in range(ed.SEEDS)]
        per_doc = es.per_document(m, d, doc)
        pairs = {(f'half:{s}:a', f'half:{s}:b'): 0.0 for s in range(ed.SEEDS)}
        pairs |= {(f'writer:{a}', f'writer:{b}'): 0.0 for a, b in combinations(ep.WRITERS, 2)}
        pairs = {k: es.spearman(table[k[0]], table[k[1]]) for k in pairs}
        halves = [v for k, v in pairs.items() if k[0].startswith('half')]
        between = [v for k, v in pairs.items() if k[0].startswith('writer')]
        low = min(pairs, key=pairs.get)
        boot['agreement'].append(sample)
        boot['stability'].append(es.bootstrap_spearman(table[low[0]], table[low[1]], doc, draws))
        row = {'n': len(m), 'agreement': {
                   'spearman': _n(rho), 'ci': [_n(v) for v in es.interval(sample)],
                   'null': _n(np.mean(np.abs(nulls))), 'docs_positive_share': _n((per_doc > 0).sum() / n_docs)},
               'stability': {'split_half_min': _n(min(halves)), 'between_writers_min': _n(min(between))},
               'marker_coverage': _n(fired.mean())}
        extra = {'null_signed_mean': _n(np.mean(nulls)), 'null_abs_max': _n(np.max(np.abs(nulls))),
                 'median_per_document': _n(np.nanmedian(per_doc)),
                 'documents_undefined': int(np.isnan(per_doc).sum() + n_docs - len(per_doc)),
                 'not_measurable_by_m': int((~fired).sum()),
                 'spearman_where_markers_fired': _n(es.spearman(m[fired], d[fired]) if fired.any() else np.nan),
                 'split_half_median': _n(np.median(halves)),
                 'between_writers': {f'{a}~{b}': _n(pairs[f'writer:{a}', f'writer:{b}'])
                                     for a, b in combinations(ep.WRITERS, 2)}}
        if kind != 'clause':
            has, mixed, gap, multi = coherence(d, nums['members'], clause['scores'][dim], clause['members'])
            boot['coherence'].append(1 - es.bootstrap_mean(mixed[has].astype(float), doc[has], draws))
            extra['coherence_clauses'] = {'units_covered': int(has.sum()), 'mixed_share': _n(mixed[has].mean()), 'units_with_two_plus': int(multi.sum()),
                                          'mean_gap_sd': _n(gap[multi].mean() if multi.any() else np.nan)}
        if kind.startswith('window'):
            _, mixed, gap, _ = coherence(d, nums['members'], sentence['scores'][dim], sentence['members'])
            extra['coherence_sentences'] = {'mixed_share': _n(mixed.mean()), 'mean_gap_sd': _n(gap.mean())}
        out[dim] = {'result': row, 'extra': extra}
    boot = {k: np.mean(v, axis=0) for k, v in boot.items() if v}
    X = np.column_stack([scores[d]['full'] for d in DIMS]).astype(float)
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    rng, shuffled = np.random.default_rng(BOOT_SEED), []
    for _ in range(20):
        y = nums['pos'].copy()
        for d in np.unique(doc):
            at = np.flatnonzero(doc == d)
            y[at] = y[rng.permutation(at)]
        shuffled.append(es.grouped_r2(X, y, doc))
    decile = np.minimum((nums['pos'] * 10).astype(int), 9)
    position = {'r2': _n(es.grouped_r2(X, nums['pos'], doc)), 'r2_shuffled': _n(np.mean(shuffled)),
                'decile_mean_z': {d: [_n(X[decile == q, j].mean() if (decile == q).any() else np.nan, 3)
                                      for q in range(10)] for j, d in enumerate(DIMS)}}
    figures = {
        'agreement': _n(np.mean([out[d]['result']['agreement']['spearman'] for d in DIMS])),
        'stability': _n(np.mean([min(out[d]['result']['stability'].values()) for d in DIMS])),
        'coherence': None if kind == 'clause' else _n(
            1 - np.mean([out[d]['extra']['coherence_clauses']['mixed_share'] for d in DIMS]))}
    return out, boot, position, figures


def example_rows(out, frame, kind, nums, scores) -> dict[str, list[dict]]:
    """Example records per dimension; a second pass over the files fetches the few texts needed."""
    picks = {d: pick_examples(nums['m'][:, j], scores[d]['full'], nums['doc'])
             for j, d in enumerate(DIMS)}
    wanted = {i for p in picks.values() for rows in p.values() for i in rows}
    units = {i: u for i, u in enumerate(ec.read_jsonl(Path(out) / f'units-{kind}.jsonl')) if i in wanted}
    ids = {s for u in units.values() for s in (u['members'][0], u['members'][-1])}
    frames = {r['sentence_id']: r for r in ec.read_jsonl(frame) if r['sentence_id'] in ids}
    result = {}
    for dim, groups in picks.items():
        d = scores[dim]['full']
        result[dim] = []
        for group, rows in groups.items():
            for i in rows:
                u, got = units[i], em.score(units[i]['text'])[dim]
                before = frames[u['members'][0]]['context']['previous']
                after = frames[u['members'][-1]]['context']['next']
                if kind == 'clause':  # the rest of its own sentence comes first
                    head, _, tail = frames[u['members'][0]]['text'].partition(u['text'])
                    before, after = head.strip() or before, tail.strip() or after
                result[dim].append({
                    'kind': group, 'unit': kind, 'text': u['text'], 'context_before': before,
                    'context_after': after, 'marker_score': _n(got['score']),
                    'direction_score': _n((d[i] - d.mean()) / d.std()), 'marker_hits': got['hits'],
                    'area': u['area']})
    return result


def run(out, frame, embedder, *, draws: int = DRAWS) -> tuple[dict, dict]:
    """One frozen run; writes ``metrics.json`` (numbers) and ``results.json`` (operator page)."""
    began, out = time.perf_counter(), Path(out)
    record = check_freeze(out, frame)
    for kind in TYPES:
        mark = json.loads((out / f'vectors-{kind}.json').read_text())
        if (mark['units_sha256'] != record['units']['units_sha256'][kind]
                or mark['done'] != record['units']['units'][kind]):
            raise SystemExit(f'refused: vectors of {kind} are incomplete or of other units')
    directions, pairs = pair_report(embedder)
    n_docs = record['units']['documents']
    sample = es.document_draws(n_docs, draws, BOOT_SEED)
    parts, boot, per_type, position, figures = {}, {}, {}, {}, {}
    kept = {}
    for kind in TYPES:
        nums, scores = load_numbers(out, kind), project(out, kind, directions)
        kept[kind] = (nums, {d: {'full': scores[d]['full'].copy()} for d in DIMS})
        if kind in ('clause', 'sentence'):
            parts[kind] = {'members': nums['members'], 'scores': {d: scores[d]['full'].copy() for d in DIMS}}
        per_type[kind], got, position[kind], figures[kind] = analyse_type(
            kind, nums, scores, parts['clause'], parts.get('sentence'), sample, n_docs)
        for measure, values in got.items():
            boot.setdefault(measure, {})[kind] = values
        del scores
        print(kind, 'analysed', round(time.perf_counter() - began), flush=True)
    verdict = compare_units(boot)
    favoured = verdict['favoured']
    shown = favoured or 'sentence'
    examples = example_rows(out, frame, shown, *kept[shown])
    note = (f'By the rule fixed before the run the figures favour {favoured}.' if favoured else
            'By the rule fixed before the run the figures do not separate the unit types.')
    note += ' Coherence is not defined for clauses, which have no smaller member.'
    metrics = {'pairs': pairs, 'units': per_type, 'position': position, 'figures': figures,
               'figure_ci': {m: {t: [_n(v) for v in es.interval(x)] for t, x in per.items()}
                             for m, per in boot.items()},
               'comparison': verdict, 'draws': draws, 'run_seconds': _n(time.perf_counter() - began, 1),
               'freeze_sha256': ec.sha256(out / 'freeze.json')}
    counts = record['units']['units']
    dims = []
    for dim in DIMS:
        name, high, low, definition, markers = CARDS[dim]
        p = pairs['dimensions'][dim]
        dims.append({'id': dim, 'name': name, 'pole_high': high, 'pole_low': low,
                     'definition': definition, 'markers': markers,
                     'units': {t: per_type[t][dim]['result'] for t in TYPES},
                     'heldout_pairs': {'direction': p['held_out_direction']['mean'],
                                       'markers': p['markers_on_pairs']['wins'],
                                       'marker_ties': p['markers_on_pairs']['ties']},
                     'examples': examples[dim]})
    results = {
        'version': 1, 'run': 'r312',
        'basis': {'documents': n_docs, 'embedder': embedder.model_id, 'units': counts,
                  'built_by': 'LLM-built; no human labels',
                  'pairs': {'writers': len(ep.WRITERS),
                            'per_dimension': min(sum(pairs['dimensions'][d]['pairs'].values()) for d in DIMS)}},
        'dimensions': dims,
        'unit_comparison': {'favoured': favoured, 'rows': [{'unit': t, **figures[t]} for t in TYPES],
                            'note': note},
        'dimension_overlap': {k: pairs['overlap'][k] for k in ('ids', 'cosine')},
        'position': {k: position[shown][k] for k in ('r2', 'r2_shuffled')},
        'caveats': list(CAVEATS)}
    for name, data in (('metrics.json', metrics), ('results.json', results)):
        (out / name).write_text(json.dumps(data, indent=1, ensure_ascii=False, allow_nan=False),
                                encoding='utf-8')
    return metrics, results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('cmd', choices=('freeze', 'run'))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--frame', type=Path, required=True)
    ap.add_argument('--model-dir', type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == 'freeze':
        print(json.dumps(freeze(args.out, args.frame, args.model_dir)['files'], indent=1))
    else:
        metrics, _ = run(args.out, args.frame, ec.bge_m3(args.model_dir))
        print(json.dumps({'figures': metrics['figures'], 'favoured': metrics['comparison']['favoured'],
                          'seconds': metrics['run_seconds']}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
