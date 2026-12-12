"""SQ-05. Do sections open or close with moves of their own?

The CLI (python -m experiments.move_ends) is unwired by design until the row following
the reading. Use only MV-20's checked labels, in freeze order (40 sections in memory).

Choices fixed before the run:
* The two-sentence and agreement figures use the main percentile procedure. Agreement
  is one additional reader, including agreed 'other'. Only L and D's single ends decide.
* For exact inclusive naming thresholds, sum the rational within-section shares before
  converting to float for scores and reporting. Mark a name occurring for both deciding
  readers, retaining the direction for each. Names and tables are descriptive.
* Report an empty reader as uncomputable by stopping. With one retained section the
  half-counts give uniform training probabilities and zero gain.
* MV-20's freeze.main stores document and hashed heading keys, without an ordinal
  within the document. Omit the positional subgroup as the row specifies.
"""
from collections import Counter
from fractions import Fraction
import json
import os

import numpy as np

from experiments import move_order as mo
from experiments import moves_targets as mt
from experiments.move_paragraphs import agreed

OUT = mo.SOURCE.with_name('sq05-r313')
SEED, DRAWS = 20261217, 2000
QUALIFIER = (mo.QUALIFIER + "; the readers saw where the section starts and ends, "
             "so a pattern may be their expectation and not the text's")


def bars(e, low, high):
    shown = e >= .20 and low > 0
    return dict(shown=shown, ruled_out=not shown and high < .40)


def figure(gains):
    gains = np.asarray(gains)
    n = len(gains)
    idx = np.random.default_rng(SEED).integers(0, n, size=(DRAWS, n))
    low, high = np.percentile(gains[idx].mean(axis=1), [2.5, 97.5]).tolist()
    e = float(gains.mean())
    return dict(E=e, interval=[low, high]) | bars(e, low, high)


def direction(count, shares):
    if shares >= 5 and abs(count - shares) >= 4:
        if count >= shares * 2:
            return 'more'
        if count * 2 <= shares:
            return 'fewer'
    return None


def analyze(sections):
    seqs = [[mo.MOVES.index(m) for m in s if m is not None] for s in sections]
    seqs = [s for s in seqs if s]
    if not seqs:
        raise ValueError('no labelled section')
    shares = []
    for s in seqs:
        counts = Counter(s)
        shares.append([Fraction(counts[i], len(s)) for i in range(len(mo.MOVES))])
    totals = [sum(column) for column in zip(*shares, strict=True)]
    ends = {}
    for end, pos, pair in [('opening', 0, slice(0, 2)), ('close', -1, slice(-2, None))]:
        counts = np.bincount([s[pos] for s in seqs], minlength=len(mo.MOVES))
        moves = {m: dict(count=int(c), sum_shares=float(total), direction=direction(int(c), total))
                 for m, c, total in zip(mo.MOVES, counts, totals, strict=True)}
        gains, two = [], []
        for s, own in zip(seqs, shares, strict=True):
            held_end = counts.copy()
            held_end[s[pos]] -= 1
            held_all = np.array([float(t - x) for t, x in zip(totals, own, strict=True)])
            # The common probability denominator (n - 1 + 4.5) cancels.
            scores = np.log2((held_end + .5) / (held_all + .5))
            baseline = scores[s].mean()
            gains.append(float(scores[s[pos]] - baseline))
            two.append(float(scores[s[pair]].mean() - baseline))
        ends[end] = dict(one=figure(gains), two=figure(two), gains=gains, moves=moves)
    return dict(sections=len(seqs), omitted=len(sections) - len(seqs),
                sentences=sum(map(len, seqs)), ends=ends)


def reading(end, rows):
    shown = [r for r in mo.DECIDING if rows[r]['one']['shown']]
    named, both = {}, []
    if len(shown) == 2:
        number = 1
        verb = 'open' if end == 'opening' else 'close'
        text = f'sections {verb} with moves of their own'
        named = {r: {m: cell['direction'] for m, cell in row['moves'].items() if cell['direction']}
                 for r, row in rows.items()}
        both = [m for m in named['L'] if m in named['D']]
    elif all(rows[r]['one']['ruled_out'] for r in mo.DECIDING):
        number = 2
        text = (f'no {end} pattern of 0.40 bits or more '
                '(on invented data, about three in ten sections made to begin with one fixed move, '
                'beside chance); a weaker one is not excluded')
    else:
        number, text = 3, 'cannot tell at this size'
    return dict(number=number, reading=text, qualifier=QUALIFIER, named=named, both_deciding=both,
                shown_alone=shown if number == 3 else [],
                wholly_below_zero=[r for r, row in rows.items() if row['one']['interval'][1] < 0])


def summarize(labels):
    readers = {r: analyze(labels[r]) for r in mo.READERS}
    readings = {end: reading(end, {r: row['ends'][end] for r, row in readers.items()})
                for end in ('opening', 'close')}
    return dict(readers=readers, reading=readings, agreed=analyze(agreed(labels['L'], labels['D'])),
                by_first_section='omitted: the freeze does not record section position in its document')


def run(out=OUT):
    if out.exists():
        raise SystemExit('refused: output folder exists')
    commit = mo.clean_commit()
    data = mo.stored()
    out.mkdir(mode=0o700, parents=True)
    results = summarize(data['labels'])
    artifact = out / 'results.json'
    mt._publish(artifact, results | dict(
        row='SQ-05', commit=commit, inputs_sha256=mo.SHA256, module_sha256=mo.zs.sha256(__file__),
        sentences=data['sentences'], unanswered_share=data['unanswered'], seed=SEED, resamples=DRAWS,
        numpy=np.__version__, lease_id=os.environ.get('GQ_LEASE'),
        thread_caps={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}))
    return dict(results_sha256=mo.zs.sha256(artifact))


if __name__ == '__main__':
    print(json.dumps(run()))
