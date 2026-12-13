"""MV-31: does a probe on the stored sentence vectors give the moves two language models agree on?

The rule is frozen in row MV-31 of ``docs/todo-09-corpus.md``. Caller: its own command line, unwired by design until
the row that reading (2) leads to::

    python -m experiments.move_probe read

Stored vectors and labels only, no request to any model; the labels are those of language models. ``read`` needs a
clean commit, refuses an existing output folder and writes ``results.json`` once, whole.

Memory: the vectors are memory-mapped and read one document at a time for its mean; only those of the 4,153 sentences
stay in memory, with the source paragraphs of their sections.

Points the row leaves open, settled here before any fit on the stored labels:

- A document without a labelled sentence is dealt to a fold last, by the same rule, and is not among the documents the
  interval resamples. Those are the ones holding a labelled sentence.
- The class floor is taken once, over all agreed sentences and before the folds. Classes stand in the inventory's
  order; equal scores go to the first.
- A place counts all frame sentences of the section, also where MV-28 asked only some of its paragraphs.
- A column counts as having a deviation of 0 when all its training values are equal, whatever rounding leaves.
- C minus A is taken inside each resample. It leaves out a resample in which either kappa is not a number, and each arm
  leaves out its own. A figure that is not a number is stored as null and meets no bar.
- Reading (1) looks at the 15 fits on the agreed labels. The 30 fits on one reader's labels only report their own
  convergence.
- Beside, every figure is a point figure. The fits on one reader's labels keep the main folds and the main kept moves.
  Where the readers differ, arm C's prediction comes from the main fit that held the sentence's document out.
"""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import resource
import time

import numpy as np

from experiments import move_groups
from experiments import move_line
from experiments import move_opening_names as names
from experiments import move_order as mo
from experiments import moves_inventory as mi
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import public_roles_fit as fit
from experiments.move_windows import MOVES, _plain

OUT = mt.OUT.with_name('mv31-r313')
SOURCES = {'MV-20': mt.OUT, 'MV-27': move_line.OUT, 'MV-28': move_groups.OUT}
HASHES = {'MV-20': dict(mo.SHA256), 'MV-27': names.HASHES['MV-27'], 'MV-28': names.HASHES['MV-28']}
# What the row states; a read of anything else would not be the row's.
EXPECTED = dict(sentences={'MV-20': 926, 'MV-27': 1531, 'MV-28': 1696}, documents=48)
READERS, ARMS = 'MD', 'ABC'
FOLDS, FEWEST_SENTENCES, FEWEST_DOCUMENTS, FEWEST_LABELLED = 5, 60, 10, 2000
SEED, DRAWS = 20261220, 2000
KAPPA_BAR, GAIN_BAR, RULED_OUT_BAR = .50, .10, .40
QUALIFIER = 'against labels two language models agree on, documents held out, no expert or operator judgment'
NOT_AGAIN = ('move notes offline need a language model as reader; this linear probe on these vectors is not tried again '
             "for sentence moves, and the planner proposes a local reader (MV-20's L) for the product in a decision")
READINGS = {
    1: ('not decided: a fit did not converge', 'the planner decides'),
    2: ('a probe on the stored vectors gives the moves two language models agree on, beyond place and length',
        'one row that tests the probe once on fresh sections, against heading, document and the epistemic scores as '
        'rivals, before anything offline uses it'),
    3: ('the probe does not give these moves', NOT_AGAIN),
    4: ('the vectors carry part of these moves, not enough to stand in for a reader', NOT_AGAIN),
    5: ('cannot tell at this size', 'the planner decides'),
}


# --- population ---------------------------------------------------------------------------------------------------

def load_freezes():
    for source, folder in SOURCES.items():
        names.check_digests(folder, HASHES[source])
    return {source: json.loads((folder / 'freeze.json').read_bytes()) for source, folder in SOURCES.items()}


def drawn(freezes):
    """{section: (source, its freeze row)}; MV-20's freeze lists its sections alone."""
    out = {}
    for source, freeze in freezes.items():
        for row in ([dict(section=key) for key in freeze['main']] if source == 'MV-20' else freeze['sections']):
            key = tuple(row['section'])
            if key in out:
                raise SystemExit('refused: a section is in two of the draws, or twice in one')
            out[key] = source, row
    return out


def section_rows(source, key, sids, paragraphs, asked=None):
    """One row per asked frame sentence with arm A's columns. ``asked``: MV-28's paragraphs, or None for all."""
    held = [p['frame'] for p in paragraphs if p['frame']]
    if sum(map(len, held)) != len(sids):
        raise SystemExit('refused: a section has another number of sentences than its paragraphs')
    wanted = range(len(sids)) if asked is None else {i for p in asked
                                                     for i in range(p['start'], p['start'] + p['sentences'])}
    share = lambda i, n: i / (n - 1) if n > 1 else 0.
    out, at = [], 0
    for number, texts in enumerate(held):
        for i, text in enumerate(texts):
            if at in wanted:
                place = [share(at, len(sids)), share(number, len(held)), float(i == 0), float(i == len(texts) - 1),
                         float(at == 0), float(at == len(sids) - 1), float(np.log(len(text.split()))),
                         float(np.log(len(sids)))]
                out.append(dict(source=source, section=key, doc=key[0], sid=sids[at], at=at, place=place))
            at += 1
    return out


def check_population(rows):
    got = dict(sentences=dict(Counter(r['source'] for r in rows)), documents=len({r['doc'] for r in rows}))
    if got != EXPECTED:
        raise SystemExit(f'refused: population counts {got} differ from {EXPECTED}')
    return got


def population(freezes):
    """The 4,153 sentences without their labels, each drawn section's number of sentences, and the input paths."""
    record = mz.load_record(gate=mz.GATE_2)
    paths = mz.check_inputs(record, mt.ROOT, ['membership', 'frame.jsonl', 'converted_sources', 'vectors'])
    chosen = drawn(freezes)
    sections = mz.sections_of(r for r in mz.read_membership(paths['membership'])
                              if (r['doc_id'], r['section_key']) in chosen)
    if sections.keys() != chosen.keys():
        raise SystemExit('refused: membership is missing a section')
    views, rows = mz.section_views(mt.ROOT, record, sections, list(chosen)), []
    for key, (source, row) in chosen.items():
        section, paragraphs = sections[key], views[key]['paragraphs']
        sizes = [section['frame_size'][p] for p in section['paragraphs']]
        if sizes != [len(p['frame']) for p in paragraphs if p['frame']]:
            raise SystemExit('refused: the paragraphs stand in another order than the sentences')
        if source == 'MV-27' and row['sentences'] != sum(sizes):
            raise SystemExit('refused: section length differs from the freeze')
        if source == 'MV-28' and move_groups.asked_paragraphs(views[key], sum(sizes)) != row['paragraphs']:
            raise SystemExit('refused: asked paragraphs differ from the freeze')
        rows += section_rows(source, key, section['sentences'], paragraphs, row.get('paragraphs'))
    check_population(rows)
    return rows, {key: len(s['sentences']) for key, s in sections.items()}, paths


def matrix(rows, vectors):
    """Arm B's columns: each sentence's stored vector less its document's mean."""
    if any(r['sid'] not in vectors for r in rows):
        raise SystemExit('refused: a sentence has no stored vector')
    X = np.array([vectors[r['sid']] for r in rows])
    if not np.isfinite(X).all():
        raise SystemExit('refused: a stored vector is not finite')
    return X


# --- labels -------------------------------------------------------------------------------------------------------

def mv20_as_mv27(freeze, sizes):
    """MV-20's main pass as a freeze of one arm, so that one replay reads the three journals."""
    return dict(sections=[dict(section=key, sentences=sizes[tuple(key)], order=['O']) for key in freeze['main']],
                chunks={r: freeze['chunks'][mt.PROVIDER[r]] for r in READERS}, jobs=freeze['jobs'])


def stored_labels(freezes, sizes):
    """{source: {reader: {section: {position: label}}}}"""
    out = {}
    for source, folder in SOURCES.items():
        outcomes = {(e['arm'], e['job']): e['labels'] for e in mt._events(folder, HASHES[source]['freeze.json'])
                    if e['event'] == 'outcome'}
        replay = mv20_as_mv27(freezes[source], sizes) if source == 'MV-20' else freezes[source]
        out[source] = {r: names.stored(replay, outcomes, 'MV-28' if source == 'MV-28' else 'MV-27', r)
                       for r in READERS}
    return out


def label_rows(rows, stored):
    """Sets both readers' labels on the rows; every stored position must be a row and the other way round."""
    positions = defaultdict(set)
    for r in rows:
        positions[r['source'], r['section']].add(r['at'])
    for reader in READERS:
        have = {(source, key): set(of) for source, by in stored.items() for key, of in by[reader].items()}
        if have != positions:
            raise SystemExit('refused: the labels stand at other positions than the sentences')
        for r in rows:
            r[reader] = stored[r['source']][reader][r['section']][r['at']]


def choose(rows):
    """Per row the agreed label of a kept class or None, the kept moves, and the counts of what falls out."""
    agreed, why = [], Counter()
    for r in rows:
        m, d = r['M'], r['D']
        reason = ('unanswered' if None in (m, d) else 'differ' if m != d else None if m in MOVES else 'other')
        agreed.append(m if reason is None else None)
        why[reason] += 1
    moves = {}
    for move in MOVES:
        docs = [r['doc'] for r, label in zip(rows, agreed) if label == move]
        moves[move] = dict(sentences=len(docs), documents=len(set(docs)),
                           kept=len(docs) >= FEWEST_SENTENCES and len(set(docs)) >= FEWEST_DOCUMENTS)
    kept = [m for m in MOVES if moves[m]['kept']]
    labels = [x if x in kept else None for x in agreed]
    labelled = sum(x is not None for x in labels)
    if labelled < FEWEST_LABELLED:
        raise SystemExit(f'stopped: {labelled} labelled sentences left, under {FEWEST_LABELLED}')
    return labels, kept, dict(sentences=len(rows), agreed=why[None], labelled=labelled,
                              documents=len({r['doc'] for r, x in zip(rows, labels) if x is not None}),
                              fell_out=why[None] - labelled, moves=moves,
                              not_agreed={k: why[k] for k in ('unanswered', 'differ', 'other')})


# --- fits ---------------------------------------------------------------------------------------------------------

def folds(docs, labels):
    """{document: fold}: most labelled sentences first, each into the fold with the fewest so far."""
    sizes = Counter({doc: 0 for doc in docs})
    sizes.update(doc for doc, label in zip(docs, labels, strict=True) if label is not None)
    out, load = {}, [0] * FOLDS
    for doc in sorted(sizes, key=lambda d: (-sizes[d], d)):
        out[doc] = load.index(min(load))
        load[out[doc]] += sizes[doc]
    return out


def standardised(train, other):
    mean, deviation = train.mean(0), train.std(0)
    deviation[np.ptp(train, axis=0) == 0] = 1
    return (train - mean) / deviation, (other - mean) / deviation


def held_out(X, labels, rows, fold, kept):
    """Every row's move as predicted by the fit on the labelled rows of the other folds, and one line per fit."""
    of = np.array([fold[r['doc']] for r in rows])
    y = np.array([-1 if x is None else kept.index(x) for x in labels])
    guesses, fits = np.empty(len(rows), dtype=int), []
    for k in range(FOLDS):
        train, test = (of != k) & (y >= 0), of == k
        a, b = standardised(X[train], X[test])
        W, bias, info = fit.minimise(a, y[train], len(kept))
        guesses[test] = (b @ W + bias).argmax(axis=1)
        fits.append(dict(fold=k, train=int(train.sum()), test=int((test & (y >= 0)).sum()), **info))
    return [kept[g] for g in guesses], fits


def fit_arms(arms, labels, rows, fold, kept):
    guesses, fits = {}, []
    for arm, X in arms.items():
        guesses[arm], lines = held_out(X, labels, rows, fold, kept)
        fits += [dict(arm=arm, **line) for line in lines]
    return guesses, fits


# --- figures ------------------------------------------------------------------------------------------------------

def _interval(samples):
    valid = samples[np.isfinite(samples)]
    ends = np.percentile(valid, [2.5, 97.5], method='linear').tolist() if len(valid) else [None, None]
    return dict(interval=ends, left_out=len(samples) - len(valid))


def figures(guesses, truth, docs):
    """kappa per arm and C minus A with the row's document bootstrap, one matrix for all."""
    ids = sorted(set(docs))
    column = np.array([ids.index(d) for d in docs])
    weights = mz.resample_counts(len(ids), DRAWS, SEED)[:, column]
    point = {arm: mi.kappa(g, truth) for arm, g in guesses.items()}
    samples = {arm: np.array([mi.kappa(g, truth, w) for w in weights]) for arm, g in guesses.items()}
    point['C-A'], samples['C-A'] = point['C'] - point['A'], samples['C'] - samples['A']
    return {name: dict(kappa=point[name] if np.isfinite(point[name]) else None, **_interval(samples[name]))
            for name in samples}


def decide(fits, figs):
    """The row's readings in its order, on unrounded figures."""
    above = lambda x, bar: x is not None and x > bar
    least = lambda x, bar: x is not None and x >= bar
    gained = above(figs['C-A']['interval'][0], 0)
    tops = [figs[arm]['interval'][1] for arm in 'BC']
    if not all(f['converged'] for f in fits):
        number = 1
    elif least(figs['B']['kappa'], KAPPA_BAR) and least(figs['C-A']['kappa'], GAIN_BAR) and gained:
        number = 2
    elif all(x is not None and x < RULED_OUT_BAR for x in tops):
        number = 3
    else:
        number = 4 if gained else 5
    text, leads_to = READINGS[number]
    return dict(number=number, text=text, qualifier=QUALIFIER, leads_to=leads_to,
                order='unaudited; the D-023 audit comes before this reading is reported')


def per_move(guess, truth, kept):
    """``confusion[agreed move][predicted move]`` with recall and precision."""
    seen = Counter(zip(truth, guess, strict=True))
    table = {t: {g: seen[t, g] for g in kept} for t in kept}
    share = lambda m, total: seen[m, m] / total if total else None
    return dict(confusion=table, recall={m: share(m, sum(table[m].values())) for m in kept},
                precision={m: share(m, sum(table[t][m] for t in kept)) for m in kept})


def evaluate(rows, vectors):
    """The reading and everything beside it. ``vectors``: arm B's columns in the order of ``rows``."""
    labels, kept, counts = choose(rows)
    place = np.array([r['place'] for r in rows])
    if not np.isfinite(place).all():
        raise SystemExit('refused: a place or length is not finite')
    arms = dict(A=place, B=vectors, C=np.hstack([place, vectors]))
    fold = folds([r['doc'] for r in rows], labels)
    guesses, fits = fit_arms(arms, labels, rows, fold, kept)

    def scored(predicted, truth):
        """The predictions, labels and rows where ``truth`` holds a label."""
        at = [i for i, x in enumerate(truth) if x is not None]
        return {arm: [g[i] for i in at] for arm, g in predicted.items()}, [truth[i] for i in at], [rows[i] for i in at]

    mine, truth, used = scored(guesses, labels)
    main = figures(mine, truth, [r['doc'] for r in used])

    by_source = {}
    for source in SOURCES:
        at = [i for i, r in enumerate(used) if r['source'] == source]
        by_source[source] = dict(sentences=len(at), **{
            arm: mi.kappa([mine[arm][i] for i in at], [truth[i] for i in at]) for arm in 'BC'})
    both = [i for i, r in enumerate(rows) if r['M'] in kept and r['D'] in kept]
    votes = dict(C=[guesses['C'][i] for i in both], **{r: [rows[i][r] for i in both] for r in READERS})
    one_reader = {}
    for reader in READERS:
        own = [r[reader] if r[reader] in kept else None for r in rows]
        predicted, lines = fit_arms(arms, own, rows, fold, kept)
        theirs, given, _ = scored(predicted, own)
        one_reader[reader] = dict(sentences=len(given), fits=lines,
                                  kappa={arm: mi.kappa(g, given) for arm, g in theirs.items()})
    move, most = Counter(truth).most_common(1)[0]
    load = Counter(fold[r['doc']] for r in used)
    return dict(
        reading=decide(fits, main), counts=counts | dict(kept=kept),
        folds=[dict(fold=k, documents=sum(f == k for f in fold.values()), labelled=load[k]) for k in range(FOLDS)],
        figures=main, fits=fits,
        beside_deciding_nothing=dict(
            per_move={arm: per_move(mine[arm], truth, kept) for arm in 'BC'}, one_reader=one_reader,
            both_readers={'sentences': len(both), 'C with M': mi.kappa(votes['C'], votes['M']),
                          'C with D': mi.kappa(votes['C'], votes['D']), 'M with D': mi.kappa(votes['M'], votes['D'])},
            by_source=by_source, most_frequent_move=dict(move=move, share=most / len(truth))))


# --- the one read -------------------------------------------------------------------------------------------------

def vectors_of(rows, paths):
    return matrix(rows, mz.centred_vectors(paths['vectors'], paths['frame.jsonl'], {r['sid'] for r in rows}))


def read():
    started = time.time()
    if OUT.exists():
        raise SystemExit('refused: output folder exists')
    commit, freezes = mo.clean_commit(), load_freezes()
    rows, sizes, paths = population(freezes)
    vectors = vectors_of(rows, paths)
    label_rows(rows, stored_labels(freezes, sizes))
    OUT.mkdir(mode=0o700)  # reserve the one read before the first fit
    found = evaluate(rows, vectors)
    result = dict(
        row='MV-31', **found, population=check_population(rows), inputs_sha256=HASHES | {
            name: mz.ec.sha256(paths[name]) for name in ('membership', 'frame.jsonl', 'vectors')},
        module_sha256=mz.ec.sha256(__file__), minimiser_sha256=mz.ec.sha256(fit.__file__), commit=commit,
        settings=dict(seed=SEED, resamples=DRAWS, folds=FOLDS, l2=.01, gradient_tolerance=fit.TOL,
                      max_iterations=fit.MAX_ITER, vector_columns=vectors.shape[1]),
        thread_caps={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
        lease=os.environ.get('GQ_LEASE'), numpy=np.__version__, seconds=round(time.time() - started, 1),
        peak_memory_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    path = OUT / 'results.json'
    mt._publish(path, _plain(result))
    reading = found['reading']
    print(f"reading ({reading['number']}): {reading['text']}\n{reading['qualifier']}\n{reading['order']}")
    print(f'results_sha256={mz.ec.sha256(path)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('stage', choices=['read'])
    parser.parse_args()
    read()
