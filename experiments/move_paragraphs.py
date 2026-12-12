"""SQ-04: do the sentence moves MV-20 labelled group by paragraph (D-039 step 2)?

Caller: its own command line; unwired by design (the row that follows the reading wires it)::

    python -m experiments.move_paragraphs --out OUT

Stored labels only, no request to any model. The rule is frozen in row SQ-04 of ``docs/todo-09-corpus.md``; labels
are those of language models, no expert or operator judgment. The run needs a clean commit, refuses an existing
``OUT`` and writes ``results.json`` once. 40 sections in memory.

Points the row leaves open, settled here before the run. All but the first concern figures that decide nothing:

- The shares of real and of shuffled breaks whose neighbours are the same both have the number of real breaks below
  the line, so G is the second minus the first. A break beside an unanswered sentence stays in that number.
- Every figure beside has the row's interval, with a fresh generator of the same seed.
- Chunk edges: a break is on an edge when the sentence after it opens one of the reader's own prompt chunks. Without
  them a shuffle no longer has as many breaks as the text, so a section's share of same neighbours over all breaks its
  1,000 shuffles have left is multiplied by the number of real breaks it has left; with no edge this is the row's
  figure. A section whose shuffles have no break left is left out.
- Where ``L`` and ``D`` agree: their common label, ``other`` included, read as one more reader on the main shuffles.
- First and last paragraph kept: a fresh ``default_rng(20261215)``, sections in the same order, 1,000 permutations of
  the sizes between the two. With one or no size between them a section is its own shuffle and adds 0 to the sum and
  its breaks to the count.
- Moves per paragraph: the number of different labels among a paragraph's answered sentences, averaged over the
  paragraphs of one size (its number of frame sentences), beside the same average over the main shuffles. No interval.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import time

import numpy as np

from experiments import move_order as mo
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import zone_sequences as zs

OUT = mo.SOURCE.with_name('sq04-r313')
SEED_SHUFFLE, SEED_INTERVAL = 20261215, 20261216
SHUFFLES, DRAWS = 1000, 2000
FLOOR, CEILING = .05, .10
PARAGRAPHS = dict(paragraphs=322, of_one_sentence=112, pairs_inside=604, breaks=282)
QUALIFIER = (mo.QUALIFIER + '; the readers saw the paragraph breaks, so a grouping may be their response to them '
             "and not the text's")


def shuffle_all(sizes, keep_ends=False):
    """Per section, 1,000 orders of its paragraph sizes."""
    rng, out = np.random.default_rng(SEED_SHUFFLE), []
    for section in sizes:
        rows = np.tile(np.array(section, dtype=int), (SHUFFLES, 1))
        free = slice(1, -1) if keep_ends else slice(None)
        for row in rows:
            row[free] = rng.permutation(section[free])
        out.append(rows)
    return out


def same(labels):
    """At position i, whether sentences i - 1 and i are both answered and carry the same label."""
    return np.array([False] + [a is not None and a == b for a, b in zip(labels, labels[1:])])


def section_counts(labels, sizes, shuffled, edges=None):
    """Per section: real breaks, those with the same neighbours, and the mean number of the latter in the shuffles."""
    out = {k: np.zeros(len(sizes)) for k in ('real', 'shuffled', 'breaks')}
    for d, (seq, section, rows) in enumerate(zip(labels, sizes, shuffled, strict=True)):
        hit, keep = same(seq), np.ones(len(seq), dtype=bool)
        if edges is not None:
            keep[edges[d]] = False
        cuts, drawn = np.cumsum(section)[:-1], np.cumsum(rows, axis=1)[:, :-1]
        left = keep[drawn].sum()
        if left:
            out['breaks'][d] = keep[cuts].sum()
            out['real'][d] = (hit & keep)[cuts].sum()
            out['shuffled'][d] = (hit & keep)[drawn].sum() / left * out['breaks'][d]
    return out


def bars(g, low, high):
    shown = bool(g >= FLOOR and low > 0)
    return dict(shown=shown, ruled_out=bool(not shown and high < CEILING))


def figure(counts):
    diff, breaks = counts['shuffled'] - counts['real'], counts['breaks']
    idx = np.random.default_rng(SEED_INTERVAL).integers(0, len(diff), size=(DRAWS, len(diff)))
    low, high = np.percentile(diff[idx].sum(axis=1) / breaks[idx].sum(axis=1), [2.5, 97.5]).tolist()
    g = float(diff.sum() / breaks.sum())
    return dict(G=g, interval=[low, high], breaks=int(breaks.sum()),
                share_same_real=float(counts['real'].sum() / breaks.sum()),
                share_same_shuffled=float(counts['shuffled'].sum() / breaks.sum())) | bars(g, low, high)


def reading(readers):
    shown = [r for r in mo.DECIDING if readers[r]['shown']]
    if len(shown) == 2:
        number, text = 1, 'sentence moves group by paragraph'
    elif all(readers[r]['ruled_out'] for r in mo.DECIDING):
        number, text = 2, 'no grouping of 0.10 or more'
    else:
        number, text = 3, 'cannot tell at this size'
    out = dict(number=number, reading=text, shown_alone=shown if number == 3 else [], qualifier=QUALIFIER,
               wholly_below_zero=[r for r in mo.DECIDING if readers[r]['interval'][1] < 0])
    if number == 1:
        out['shares'] = {r: {k: readers[r][k] for k in ('G', 'share_same_real', 'share_same_shuffled')}
                         for r in mo.DECIDING}
    return out


def agreed(first, second):
    return [[a if a == b else None for a, b in zip(x, y, strict=True)] for x, y in zip(first, second, strict=True)]


def moves_per_paragraph(labels, sizes, shuffled):
    real, drawn, number = {}, {}, {}
    for seq, section, rows in zip(labels, sizes, shuffled, strict=True):
        def add(total, order, weight):
            start = 0
            for size in order:
                moves = len({x for x in seq[start:start + size] if x is not None})
                total[size] = total.get(size, 0) + moves * weight
                start += size
        add(real, section, 1)
        for size in section:
            number[size] = number.get(size, 0) + 1
        for row in rows.tolist():
            add(drawn, row, 1 / len(rows))
    return [dict(sentences=s, paragraphs=n, real=real[s] / n, shuffled=drawn[s] / n)
            for s, n in sorted(number.items())]


def check_paragraphs(sizes, sentences):
    flat = [s for section in sizes for s in section]
    got = dict(paragraphs=len(flat), of_one_sentence=flat.count(1), pairs_inside=sum(flat) - len(flat),
               breaks=len(flat) - len(sizes))
    if got != PARAGRAPHS or [sum(s) for s in sizes] != sentences:
        raise SystemExit('refused: rebuilt paragraphs differ from the row')


def stored():
    """SQ-03's checked labels with the paragraph sizes of the same views the prompts listed the sentences from."""
    data = mo.stored()
    order = [tuple(key) for key in json.loads((mo.SOURCE / 'freeze.json').read_bytes())['main']]
    record, _, sections, _ = mz._stage_setup(mt.ROOT, mt.ROOT / 'moves/zones2-r313', None, mz.GATE_2)
    views = mz.section_views(mt.ROOT, record, sections, order)
    sizes = [[len(p['frame']) for p in views[key]['paragraphs'] if p['frame']] for key in order]
    for reader in mo.READERS:
        check_paragraphs(sizes, [len(s) for s in data['labels'][reader]])
    return data | dict(sizes=sizes)


def run(out=OUT):
    started = time.time()
    if out.exists():
        raise SystemExit('refused: output folder exists')
    commit, data = mo.clean_commit(), stored()
    labels, sizes = data['labels'], data['sizes']
    out.mkdir(mode=0o700, parents=True)
    shuffled, ends_kept = shuffle_all(sizes), shuffle_all(sizes, keep_ends=True)
    read = lambda seqs, rows, edges=None: figure(section_counts(seqs, sizes, rows, edges))
    readers = {r: read(labels[r], shuffled) for r in mo.READERS}
    beside = dict(
        off_chunk_edges={r: read(labels[r], shuffled, data['starts'][r]) for r in mo.READERS},
        where_L_and_D_agree=read(agreed(labels['L'], labels['D']), shuffled),
        first_and_last_paragraph_kept={r: read(labels[r], ends_kept) for r in mo.READERS},
        moves_per_paragraph={r: moves_per_paragraph(labels[r], sizes, shuffled) for r in mo.READERS})
    caps = {k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}
    mt._publish(out / 'results.json', dict(
        row='SQ-04', reading=reading(readers), readers=readers, beside=beside, sentences=data['sentences'],
        paragraphs=PARAGRAPHS, unanswered_share=data['unanswered'], inputs_sha256=mo.SHA256, commit=commit,
        module_sha256=zs.sha256(__file__), seeds=dict(shuffle=SEED_SHUFFLE, interval=SEED_INTERVAL),
        settings=dict(shuffles=SHUFFLES, resamples=DRAWS, floor=FLOOR, ceiling=CEILING),
        thread_caps=caps, lease_id=os.environ.get('GQ_LEASE'), numpy=np.__version__,
        seconds=round(time.time() - started, 1),
        peak_memory_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    return dict(reading=reading(readers), results_sha256=zs.sha256(out / 'results.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', type=Path, default=OUT)
    print(json.dumps(run(parser.parse_args().out), indent=2))


if __name__ == '__main__':
    main()
