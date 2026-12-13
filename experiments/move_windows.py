"""MV-24 step 1: do windows of sentence groups find where a move ends better than single sentences do?

Caller: its own command line; unwired by design (the row's step 2, frozen after the reading, uses it)::

    python -m experiments.move_windows read [--out OUT]

Stored labels and vectors only, no request to any model. The rule is frozen in row MV-24 of
``docs/todo-09-corpus.md``; labels are those of language models, no expert or operator judgment. ``read`` needs a
clean commit, refuses an existing ``OUT`` and writes ``results.json`` once, whole. The vectors are memory-mapped and
read one document at a time; only those of the 926 sentences stay in memory.

Points the row leaves open, settled here before any score is computed on real data. All but the first concern
figures that decide nothing:

- Percentiles interpolate linearly. The difference is AUC(w) minus AUC(1) in the same resample, and leaves out the
  same resamples. A sentence vector with no direction (zero or not finite) stops the read.
- A left-out gap has one cause, the first that holds: a sentence a reader left unanswered, a sentence the readers
  label differently, an agreed ``other`` (not one of the eight moves).
- Every window and the shape score go through the main procedure, and each window other than 1 is also set against 1.
- A paragraph break is a place between two neighbouring frame sentences of different paragraphs of one section, used
  by the same rule as a gap. The shares of changes at breaks and inside, and their difference, have an interval over
  the documents with at least one used place of either kind, sorted and drawn as the row draws, with a fresh generator
  of the same seed. A resample without a used place of both kinds is left out of all three and counted.
- A one-sentence run between two runs of one other move is a sentence whose neighbours on both sides carry one and the
  same other move. All three must be answered (for the agreed labels, agreed on) with one of the eight moves; nothing
  is joined across a sentence that is not. Counted in the whole section and, apart, with all three in one paragraph.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import time

import numpy as np

from experiments import move_order as mo
from experiments import move_paragraphs as mp
from experiments import moves_inventory as mi
from experiments import moves_targets as mt
from experiments import moves_zones as mz

OUT = mt.OUT.with_name('mv24-r313')
MOVES = tuple(m for m in mo.MOVES if m != mi.OTHER)
MAIN, RIVAL, WINDOWS = 3, 1, (1, 2, 3, 5)
SEED, DRAWS = 24001, 2000
FEWEST, BAR, CHANCE = 60, .60, .50
USED, LEFT_OUT = ('change', 'no change'), ('unanswered', 'readers differ', 'other')
# What the row states; a read of anything else would not be the row's.
COUNTS = dict(sentences=926, used=317, change=164, no_change=153, documents_used=39, documents_change=35,
              documents_no_change=35)
STEP_2 = ('step 2, a row of its own, frozen before any request and on fresh sections: readers label whole segments '
          'cut by the window (w = {}) beside single sentences and beside random cuts with the same segment lengths '
          'inside the same paragraphs')
READINGS = {
    1: ('cannot tell at this size', 'the planner decides'),
    2: ('windows see where moves change, better than neighbouring sentences', STEP_2.format(3)),
    3: ('windows see where moves change, no better than neighbouring sentences', STEP_2.format(1)),
    4: ('neighbouring sentences see where moves change; windows of three are not shown to', STEP_2.format(1)),
    5: ('these vectors do not see where moves change',
        'no window of these vectors is tried again; the row after it lets the readers mark the boundaries themselves'),
    6: ('cannot tell at this size', 'the planner decides'),
}
LIMITS = (
    "the reference is two LLM readers' sentence labels, so a boundary that single-sentence labelling places wrongly "
    'counts as true here',
    'only gaps both readers settle are used, which are the clearer ones',
    "the vectors are one model's (BGE-M3)",
    'the paragraphs are short, so w = 3 is mostly a cut-off window (by the row, 38 of the 317 gaps have three '
    'sentences on both sides, 31 have one on each, where w = 3 and w = 1 are the same)',
    'at this size a true AUC between about 0.53 and 0.62 mostly reads (6)',
    'step 1 cannot show that a person finds the windowed segments better',
)


def _kind(before, after):
    """``before`` and ``after``: the two readers' labels of the sentence on either side."""
    if None in before + after:
        return 'unanswered'
    if before[0] != before[1] or after[0] != after[1]:
        return 'readers differ'
    if mi.OTHER in before + after:
        return 'other'
    return 'change' if before[0] != after[0] else 'no change'


def places(sections):
    """Every place between two neighbouring frame sentences of one section: ``cut`` is the position of the sentence
    after it, ``start`` and ``end`` bound the paragraph of a place ``inside`` one; a paragraph break is not."""
    out = []
    for s, section in enumerate(sections):
        start = 0
        for size in section['sizes']:
            for cut in range(max(start, 1), start + size):
                before, after = ((section['L'][i], section['D'][i]) for i in (cut - 1, cut))
                out.append(dict(section=s, doc=section['doc'], cut=cut, start=start, end=start + size,
                                inside=cut > start, kind=_kind(before, after)))
            start += size
    return out


def used_gaps(sections):
    return [g for g in places(sections) if g['inside'] and g['kind'] in USED]


def counts(sections):
    gaps = [g for g in places(sections) if g['inside']]
    of = lambda *kinds: [g for g in gaps if g['kind'] in kinds]
    documents = lambda rows: len({g['doc'] for g in rows})
    return dict(sentences=sum(len(s['L']) for s in sections), gaps=len(gaps), used=len(of(*USED)),
                change=len(of('change')), no_change=len(of('no change')), documents_used=documents(of(*USED)),
                documents_change=documents(of('change')), documents_no_change=documents(of('no change')),
                left_out={kind: len(of(kind)) for kind in LEFT_OUT})


def check_counts(got):
    if {k: got[k] for k in COUNTS} != COUNTS:
        raise SystemExit('refused: the rebuilt counts differ from the row')


def unit(rows):
    rows = np.asarray(rows, dtype=float)
    length = np.linalg.norm(rows, axis=1, keepdims=True)
    if not (np.isfinite(length) & (length > 0)).all():
        raise SystemExit('refused: a sentence vector has no direction')
    return rows / length


def score(units, cut, w):
    """One minus the cosine of the mean unit vectors on either side of ``cut`` in one paragraph's ``units``."""
    a, b = units[max(0, cut - w):cut].mean(0), units[cut:cut + w].mean(0)
    with np.errstate(invalid='ignore'):  # opposite vectors can cancel; the score is then not a number
        return float(1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def scores(sections, vectors):
    """Per window, and for the paragraph's shape alone, the score of every used gap in ``used_gaps`` order."""
    out = {name: [] for name in (*WINDOWS, 'shape')}
    for g in used_gaps(sections):
        units = unit([vectors[sid] for sid in sections[g['section']]['sids'][g['start']:g['end']]])
        before, after = g['cut'] - g['start'], g['end'] - g['cut']
        for w in WINDOWS:
            out[w].append(score(units, before, w))
        out['shape'].append(-min(before, after, 3))
    return out


def draw_counts(n):
    """The row's resamples as one row of document counts per draw."""
    drawn = np.random.default_rng(SEED).integers(0, n, size=(DRAWS, n))
    return np.array([np.bincount(row, minlength=n) for row in drawn], dtype=float)


def aucs(values, change, doc, weights):
    """The AUC (ties half) under each row of document ``weights``; NaN where a class is absent."""
    won = (np.sign(values[change][:, None] - values[~change][None]) + 1) / 2
    up, down = weights[:, doc[change]], weights[:, doc[~change]]
    with np.errstate(invalid='ignore'):
        return ((up @ won) * down).sum(1) / (up.sum(1) * down.sum(1))


def _interval(samples):
    valid = samples[~np.isnan(samples)]
    ends = np.quantile(valid, [.025, .975]).tolist() if len(valid) else [float('nan')] * 2
    return dict(interval=ends, left_out=len(samples) - len(valid))


def _index(docs):
    names = sorted(set(docs))
    return np.array([names.index(d) for d in docs], dtype=int), len(names)


def figures(values, change, docs):
    """``values``: scores per window (and shape) of the same used gaps; ``docs`` their raw document ids."""
    change, (doc, n) = np.array(change, dtype=bool), _index(docs)
    weights, whole = draw_counts(n), np.ones((1, n))
    point, samples = {}, {}
    for name, v in values.items():
        v = np.asarray(v, dtype=float)
        point[name], samples[name] = float(aucs(v, change, doc, whole)[0]), aucs(v, change, doc, weights)
    return dict(
        gaps=len(change), change=int(change.sum()), no_change=int((~change).sum()), documents=n,
        auc={name: dict(auc=point[name]) | _interval(samples[name]) for name in values},
        difference={w: dict(auc_minus_auc_1=point[w] - point[RIVAL]) | _interval(samples[w] - samples[RIVAL])
                    for w in values if w in WINDOWS and w != RIVAL})


def reading(change, no_change, three, one, difference):
    """The row's readings in its order, on unrounded figures; a comparison with NaN is false, so it meets no bar."""
    sees = lambda f: f['auc'] >= BAR and f['interval'][0] > CHANCE
    if min(change, no_change) < FEWEST:
        number = 1
    elif sees(three):
        number = 2 if difference['interval'][0] > 0 else 3
    elif sees(one):
        number = 4
    elif three['interval'][1] < BAR and one['interval'][1] < BAR:
        number = 5
    else:
        number = 6
    text, leads_to = READINGS[number]
    return dict(number=number, reading=text, leads_to=leads_to, qualifier=mo.QUALIFIER,
                order='the D-023 audit comes before this reading is reported')


def break_shares(all_places):
    rows = [p for p in all_places if p['kind'] in USED]
    doc, n = _index([p['doc'] for p in rows])
    weights, whole = draw_counts(n) if n else np.empty((0, 0)), np.ones((1, n))
    inside, change = (np.array(x, dtype=bool) for x in ([p['inside'] for p in rows],
                                                        [p['kind'] == 'change' for p in rows]))

    def share(which, w):
        with np.errstate(invalid='ignore'):
            return w[:, doc[which & change]].sum(1) / w[:, doc[which]].sum(1)

    point, samples = ({k: share(which, w) for k, which in (('breaks', ~inside), ('inside', inside))}
                      for w in (whole, weights))
    missing = np.isnan(samples['breaks'] + samples['inside'])
    out = {k: dict(change=int((which & change).sum()), used=int(which.sum()), share=float(point[k][0]))
           | _interval(np.where(missing, np.nan, samples[k])) for k, which in (('breaks', ~inside), ('inside', inside))}
    return out | dict(documents=n, difference=dict(share=float((point['breaks'] - point['inside'])[0]))
                      | _interval(samples['breaks'] - samples['inside']))


def single_runs(labels, sizes):
    total = within = 0
    for seq, section in zip(labels, sizes, strict=True):
        paragraph = np.repeat(np.arange(len(section)), section)
        for i in range(1, len(seq) - 1):
            if seq[i - 1] == seq[i + 1] != seq[i] and seq[i] in MOVES and seq[i - 1] in MOVES:
                total += 1
                within += int(paragraph[i - 1] == paragraph[i + 1])
    return dict(in_the_section=total, inside_one_paragraph=within)


def beside_runs(sections):
    labels = {r: [s[r] for s in sections] for r in mo.DECIDING}
    labels['agreed'] = mp.agreed(labels['L'], labels['D'])
    return {name: single_runs(seqs, [s['sizes'] for s in sections]) for name, seqs in labels.items()}


def sides(sections):
    """How much of w = 3 is a cut-off window: the used gaps with three sentences, and with one, on either side."""
    pairs = [(g['cut'] - g['start'], g['end'] - g['cut']) for g in used_gaps(sections)]
    return dict(three_on_both=sum(min(p) >= 3 for p in pairs), one_on_each=sum(max(p) == 1 for p in pairs))


def assemble(plan, outcomes, sizes):
    """One record per drawn section: raw document id, both readers' labels, paragraph sizes and sentence ids."""
    out = []
    for key in map(tuple, plan.snapshot['main']):
        rows = sorted((r for r in plan.rows if r['section'] == key), key=lambda r: r['pos'])
        one = dict(doc=key[0])
        for reader in mo.DECIDING:
            labels = []
            for i, job in enumerate(plan.jobs[reader]):
                if job.section != key:
                    continue
                if (reader, i) not in outcomes:
                    raise SystemExit('refused: a job has no outcome')
                got = outcomes[reader, i]
                if tuple(job.chunk) != (len(labels), len(labels) + len(got)):
                    raise SystemExit('refused: labels are not in reading order')
                labels += got
            if len(labels) != len(rows):
                raise SystemExit('refused: a section has another number of labels than sentences')
            one[reader] = labels
        if sum(sizes[key]) != len(rows):
            raise SystemExit('refused: a sentence has no source paragraph')
        out.append(one | dict(sizes=sizes[key], sids=[r['sid'] for r in rows]))
    return out


def stored():
    """MV-20's checked plan and log with the source paragraphs of the views its prompts listed sentences from. No
    vector is opened here."""
    for name, digest in mo.SHA256.items():
        if mo.zs.sha256(mo.SOURCE / name) != digest:
            raise SystemExit(f'refused: {name} differs from the MV-20 record')
    plan = mt._build(mt.ROOT)
    if plan.snapshot != json.loads((mo.SOURCE / 'freeze.json').read_bytes()):
        raise SystemExit('refused: rebuilt plan differs from the freeze')
    if tuple(plan.names) != MOVES:
        raise SystemExit('refused: the inventory differs')
    outcomes = {(r['arm'], r['job']): r['labels'] for r in mt._events(mo.SOURCE, mo.SHA256['freeze.json'])
                if r['event'] == 'outcome'}
    record, _, sections, paths = mz._stage_setup(mt.ROOT, mt.ROOT / 'moves/zones2-r313', None, mz.GATE_2)
    order = [tuple(key) for key in plan.snapshot['main']]
    views = mz.section_views(mt.ROOT, record, sections, order)
    sizes = {key: [len(p['frame']) for p in views[key]['paragraphs'] if p['frame']] for key in order}
    reused = {Path(m.__file__).name: mo.zs.sha256(m.__file__) for m in (mt, mo, mp)}
    return dict(sections=assemble(plan, outcomes, sizes), paths=paths,
                inputs_sha256=plan.snapshot['inputs_sha256'] | {f'mv20/{k}': v for k, v in mo.SHA256.items()},
                reused_sha256=plan.snapshot['reused_sha256'] | reused)


def vectors_of(data):
    wanted = {sid for s in data['sections'] for sid in s['sids']}
    vectors = mz.centred_vectors(data['paths']['vectors'], data['paths']['frame.jsonl'], wanted)
    if set(vectors) != wanted:
        raise SystemExit('refused: a sentence has no vector')
    return vectors


def _plain(value):
    """JSON has no NaN: a figure that is not a number is stored as null."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return None if isinstance(value, float) and not np.isfinite(value) else value


def read(out=OUT):
    started = time.time()
    if out.exists():
        raise SystemExit('refused: output folder exists')
    commit, data = mo.clean_commit(), stored()
    sections = data['sections']
    counted = counts(sections)
    check_counts(counted)
    used = used_gaps(sections)
    found = figures(scores(sections, vectors_of(data)), [g['kind'] == 'change' for g in used], [g['doc'] for g in used])
    result = dict(
        row='MV-24 step 1', counts=counted,
        reading=reading(found['change'], found['no_change'], found['auc'][MAIN], found['auc'][RIVAL],
                        found['difference'][MAIN]),
        figures=found, sides=sides(sections),
        beside=dict(breaks=break_shares(places(sections)), one_sentence_runs=beside_runs(sections)),
        limits=LIMITS, inputs_sha256=data['inputs_sha256'], reused_sha256=data['reused_sha256'],
        module_sha256=mo.zs.sha256(__file__), commit=commit,
        settings=dict(seed=SEED, resamples=DRAWS, windows=WINDOWS, main=MAIN, rival=RIVAL, fewest_gaps=FEWEST, bar=BAR,
                      chance=CHANCE),
        thread_caps={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
        lease_id=os.environ.get('GQ_LEASE'), numpy=np.__version__, seconds=round(time.time() - started, 1),
        peak_memory_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    out.mkdir(mode=0o700, parents=True)
    path = out / 'results.json'
    mt._publish(path, _plain(result))
    return dict(results=str(path), results_sha256=mo.zs.sha256(path))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    stages = parser.add_subparsers(dest='stage', required=True)
    stages.add_parser('read').add_argument('--out', type=Path, default=OUT)
    print(json.dumps(read(parser.parse_args(argv).out), indent=2))


if __name__ == '__main__':
    main()
