"""SQ-03: do the sentence moves MV-20 labelled follow an order inside a section (D-039 step 2)?

Caller: its own command line; unwired by design (the row that follows the reading wires it)::

    python -m experiments.move_order --out OUT

Stored labels only, no request to any model. The rule is frozen in row SQ-03 of ``docs/todo-09-corpus.md``; labels
are those of language models, no expert or operator judgment. The run needs a clean commit, refuses an existing
``OUT``, and writes ``power.json`` before the reading is formed and ``results.json`` last. 40 sections in memory.

Points the row leaves open, settled here before the run:

- Power: one ``default_rng(20261214)`` per reader serves everything in order: for each simulated data set the
  sections, then their shuffles, then one draw of documents used for both gains (in the main figures the two fresh
  generators of one seed also give the two gains the same draws). A next run is drawn by inverting the cumulative row
  of T. T is the row's smoothed T.
- A bar is read on unrounded figures. Percentiles interpolate linearly. A resample with no transition is left out
  and counted; an interval needs at least one that is not.
- Pairs of proposals are drawn as one array, i and j alternating; a test holds it to the same stream as single draws.
- "T's bits per transition on the shuffles" is minus T's mean log2 probability there; a gain is what the true order
  saves of it.
- Beside, ``M`` goes through the main procedure, without power. A model fitted on one reader scores the other reader's
  held-out section on the same shuffles as that reader's main figures. Without ``other``, runs are formed, fitted and
  shuffled afresh with the same seeds and the same 72 cells.
- Beside, a transition is into a chunk when the last sentence of one run and the first of the next lie in different
  chunks of the reader's own prompts. Since a shuffled run has no sentence position, the true order and the shuffles
  are compared at the same places of the run sequence; the two parts add up to (a).
- Found on invented data before the run, and no reason to change the rule: the fitted T carries the sampling noise of
  its counts as if it were order, so the simulated power is high even where the labels have none (ten data sets of
  this size with no order, 40 simulated sets each: 0.68 to 1.00 for (a), 0.45 to 0.90 for (b)). A power of 0.8 here
  is therefore weak support for "no order" or "no direction"; the record says so.
- Beside, a cell's mean over the shuffles is the sum over sections of its mean count in their 200 shuffles.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import time

import numpy as np

from experiments import moves_targets as mt
from experiments import zone_sequences as zs

MOVES = ('apparatus', 'orient', 'describe', 'explain', 'report', 'support', 'qualify', 'conclude', 'other')
DECIDING, READERS = 'LD', 'LDM'
SOURCE = mt.OUT
OUT = SOURCE.with_name('sq03-r313')
SHA256 = {'freeze.json': '5337840e007c52b1db9287726f12a4eb3d7b3363d87ac2df03be8ae714098b83',
          'requests.jsonl': '42fa5df01ae0d324daaaa38e047abc658c3fb182362b6d9490a0291210df6550',
          'results.json': '4fa49d881bf389af5e950d92ed1fdb2add3e70c82740c7095e8c8b97c11c2e5d'}
SEED_SHUFFLE, SEED_INTERVAL, SEED_POWER = 20261212, 20261213, 20261214
SHUFFLES, DRAWS, ALPHA = 200, 2000, .5
POWER_SETS, POWER_SHUFFLES, POWER_DRAWS = 200, 50, 500
FLOOR, POWER_BAR = .05, .8
QUALIFIER = ('on labels of language models, one section from each of 40 documents, '
             'no expert or operator judgment')
OFF = ~np.eye(len(MOVES), dtype=bool)


def runs(labels, drop=None):
    """(move, first position, last position) per run; unanswered sentences and ``drop`` leave before runs form."""
    out = []
    for pos, move in enumerate(labels):
        if move is None or move == drop:
            continue
        if out and out[-1][0] == move:
            out[-1] = (move, out[-1][1], pos)
        else:
            out.append((move, pos, pos))
    return out


def into_chunk(section_runs, starts):
    chunk = lambda pos: np.searchsorted(starts, pos, side='right')
    return np.array([chunk(a[2]) != chunk(b[1]) for a, b in zip(section_runs, section_runs[1:])], dtype=bool)


def count(seqs):
    c = np.zeros((len(MOVES), len(MOVES)))
    for s in seqs:
        np.add.at(c, (s[:-1], s[1:]), 1)
    return c


def fit(c):
    """log2 of T and of S; the diagonal is NaN, so a transition inside a move can never be scored."""
    out = []
    for m in (c, (c + c.T) / 2):
        p = np.where(OFF, m + ALPHA, np.nan)
        out.append(np.log2(p / np.nansum(p, axis=1, keepdims=True)))
    return np.array(out)


def fit_held_out(seqs):
    """One (T, S) per section, from the other sections; the draw holds one section per document."""
    each = [count([s]) for s in seqs]
    total = sum(each)
    return [fit(total - own) for own in each]


def shuffles(seq, n, rng):
    k = len(seq)
    if k < 4:
        return np.array([seq], dtype=int)
    cur, out = list(seq), np.empty((n, k), dtype=int)
    proposals = iter(rng.integers(1, k - 1, size=2 * 10 * k * n).tolist())
    for row in range(n):
        for _ in range(10 * k):
            i, j = next(proposals), next(proposals)
            x, y = cur[i], cur[j]
            if x == y:
                continue
            cur[i], cur[j] = y, x
            if cur[i - 1] == y or cur[i + 1] == y or cur[j - 1] == x or cur[j + 1] == x:
                cur[i], cur[j] = x, y
        out[row] = cur
    return out


def shuffle_all(seqs, rng, n=None):
    return [shuffles(s, SHUFFLES if n is None else n, rng) for s in seqs]


def section_sums(seqs, models, shuffled, slots=None):
    """Per section: both gains in bits, transitions, and T's bits on the shuffles; ``slots`` keeps some transitions."""
    out = {k: np.zeros(len(seqs)) for k in ('a', 'b', 'n', 'bits')}
    for d, (seq, (t, s), shuf) in enumerate(zip(seqs, models, shuffled, strict=True)):
        keep = np.ones(len(seq) - 1, dtype=bool) if slots is None else slots[d]
        seq = np.asarray(seq)
        for key, model in (('a', t), ('b', t - s)):
            true = model[seq[:-1], seq[1:]][keep].sum()
            mean = model[shuf[:, :-1], shuf[:, 1:]][:, keep].sum(axis=1).mean()
            out[key][d] = true - mean
            if key == 'a':
                out['bits'][d] = -mean
        out['n'][d] = keep.sum()
    return out


def is_shown(bits, low):
    return bits is not None and low is not None and bool(bits >= FLOOR and low > 0)


def gain(values, n, idx):
    total, below = n.sum(), n[idx].sum(axis=1)
    ok = below > 0
    ends = np.percentile(values[idx].sum(axis=1)[ok] / below[ok], [2.5, 97.5]).tolist() if ok.any() else [None, None]
    bits = float(values.sum() / total) if total else None
    return dict(bits=bits, interval=ends, shown=is_shown(bits, ends[0]), left_out=int((~ok).sum()))


def read_gains(seqs, models, shuffled, slots=None):
    sums = section_sums(seqs, models, shuffled, slots)
    out = {'transitions': int(sums['n'].sum())}
    for key in 'ab':
        idx = np.random.default_rng(SEED_INTERVAL).integers(0, len(seqs), size=(DRAWS, len(seqs)))
        out[key] = gain(sums[key], sums['n'], idx)
    out['t_bits_on_shuffles'] = float(sums['bits'].sum() / sums['n'].sum()) if sums['n'].sum() else None
    return out


def simulate(seqs, log_t, rng):
    cumulative = np.cumsum(np.nan_to_num(2 ** log_t), axis=1)
    # Rounding can leave the last sum just under 1; the last move a row allows takes the remainder.
    last = [max(j for j in range(len(MOVES)) if j != i) for i in range(len(MOVES))]
    out = []
    for seq in seqs:
        sim = [seq[0]]
        for u in rng.random(len(seq) - 1):
            sim.append(min(int(np.searchsorted(cumulative[sim[-1]], u, side='right')), last[sim[-1]]))
        out.append(sim)
    return out


def power(seqs):
    rng = np.random.default_rng(SEED_POWER)
    log_t = fit(count(seqs))[0]
    hits = dict(a=0, b=0, both=0)
    for _ in range(POWER_SETS):
        sim = simulate(seqs, log_t, rng)
        sums = section_sums(sim, fit_held_out(sim), shuffle_all(sim, rng, POWER_SHUFFLES))
        idx = rng.integers(0, len(sim), size=(POWER_DRAWS, len(sim)))
        a, b = (gain(sums[k], sums['n'], idx)['shown'] for k in 'ab')
        hits['a'] += a
        hits['b'] += b
        hits['both'] += a and b
    return {k: v / POWER_SETS for k, v in hits.items()}


def reading(gains, powers):
    shown = {g: [r for r in DECIDING if gains[r][g]['shown']] for g in 'ab'}
    powered = {g: all(powers[r][g] >= POWER_BAR for r in DECIDING) for g in 'ab'}
    alone = []
    if len(shown['a']) == 2 == len(shown['b']):
        number, text = 1, 'sentence moves follow an order'
    elif len(shown['a']) == 2:
        number, text = 2, 'some moves stand beside each other, ' + (
            'no direction shown' if not shown['b'] and powered['b'] else 'direction: cannot tell')
        alone = [f'{r} shows (b) alone' for r in shown['b']]
    elif not shown['a'] and powered['a']:
        number, text = 3, 'no order of sentence moves shown'
    else:
        number, text = 4, 'cannot tell at this size'
        alone = [f'{r} shows (a) alone' for r in shown['a']]
    below = [f'{r} ({g})' for r in DECIDING for g in 'ab'
             if gains[r][g]['interval'][1] is not None and gains[r][g]['interval'][1] < 0]
    return dict(number=number, reading=text, alone=alone, wholly_below_zero=below, qualifier=QUALIFIER,
                strength='shown is not strong: read each gain beside T\'s bits per transition on the shuffles'
                if number < 3 else '')


def marked_cells(counts, means):
    out = []
    for i, j in np.argwhere(OFF & (means >= 5)):
        side = ('at least twice' if counts[i, j] >= 2 * means[i, j] else
                'at most half' if counts[i, j] <= means[i, j] / 2 else None)
        if side:
            out.append({'from': MOVES[i], 'to': MOVES[j], 'count': int(counts[i, j]),
                        'shuffle_mean': float(means[i, j]), 'side': side})
    return out


def table(seqs, shuffled):
    counts, means = count(seqs), sum(count(s) / len(s) for s in shuffled)
    return dict(moves=list(MOVES), counts=counts.astype(int).tolist(), shuffle_means=means.tolist(),
                marked=marked_cells(counts, means))


def check_population(got, recorded):
    for key, want in dict(sentences=926, sections=40, documents=40, unanswered=recorded).items():
        if got[key] != want:
            raise SystemExit(f'refused: rebuilt {key} differ from the MV-20 record')


def stored():
    """MV-20's plan rebuilt and its log read: labels and prompt-chunk starts per reader and section."""
    for name, digest in SHA256.items():
        if zs.sha256(SOURCE / name) != digest:
            raise SystemExit(f'refused: {name} differs from the MV-20 record')
    plan = mt._build(mt.ROOT)
    if plan.snapshot != json.loads((SOURCE / 'freeze.json').read_bytes()):
        raise SystemExit('refused: rebuilt plan differs from the freeze')
    if (*plan.names, mt.mi.OTHER) != MOVES:
        raise SystemExit('refused: the inventory differs')
    outcomes = {(r['arm'], r['job']): r['labels'] for r in mt._events(SOURCE, SHA256['freeze.json'])
                if r['event'] == 'outcome'}
    order = [tuple(key) for key in plan.snapshot['main']]
    labels, starts = {}, {}
    for reader in READERS:
        by_section, chunks = {key: [] for key in order}, {key: [] for key in order}
        for i, job in enumerate(plan.jobs[reader]):
            got = outcomes[reader, i]
            if job.chunk != (len(by_section[job.section]), len(by_section[job.section]) + len(got)):
                raise SystemExit('refused: labels are not in reading order')
            chunks[job.section].append(job.chunk[0])
            by_section[job.section] += got
        labels[reader] = [by_section[key] for key in order]
        starts[reader] = [chunks[key] for key in order]
        if [len(s) for s in labels[reader]] != [sum(r['section'] == key for r in plan.rows) for key in order]:
            raise SystemExit('refused: a section has another number of labels than sentences')
    unanswered = {r: sum(x is None for s in labels[r] for x in s) / len(plan.rows) for r in READERS}
    check_population(dict(sentences=len(plan.rows), sections=len(order), documents=len({k[0] for k in order}),
                          unanswered=unanswered),
                     json.loads((SOURCE / 'results.json').read_bytes())['unanswered_share'])
    return dict(labels=labels, starts=starts, sentences=len(plan.rows), unanswered=unanswered)


def clean_commit():
    git = lambda *a: subprocess.run(['git', *a], cwd=Path(__file__).parent, check=True, capture_output=True,
                                    text=True).stdout.strip()
    if git('status', '--porcelain'):
        raise SystemExit('refused: the run needs a clean commit')
    return git('rev-parse', 'HEAD')


def run(out=OUT):
    started = time.time()
    if out.exists():
        raise SystemExit('refused: output folder exists')
    commit, data = clean_commit(), stored()
    coded = {r: [[None if x is None else MOVES.index(x) for x in s] for s in data['labels'][r]] for r in READERS}
    formed = {r: [runs(s) for s in coded[r]] for r in READERS}
    seqs = {r: [[m for m, *_ in s] for s in formed[r]] for r in READERS}
    out.mkdir(mode=0o700, parents=True)
    powers = {r: power(seqs[r]) for r in DECIDING}
    mt._publish(out / 'power.json', powers)

    models = {r: fit_held_out(seqs[r]) for r in READERS}
    shuffled = {r: shuffle_all(seqs[r], np.random.default_rng(SEED_SHUFFLE)) for r in READERS}
    readers = {}
    for r in READERS:
        fixed = sum(len(s) >= 4 and bool((x == s).all()) for s, x in zip(seqs[r], shuffled[r]))
        readers[r] = read_gains(seqs[r], models[r], shuffled[r]) | dict(
            sentences=sum(x is not None for s in coded[r] for x in s), runs=sum(map(len, seqs[r])),
            sections_under_4_runs=sum(len(s) < 4 for s in seqs[r]), longer_sections_never_moved=fixed)
    verdict = reading(readers, powers)

    beside = dict(fit_on_one_score_on_another={
        f'{a} on {b}': read_gains(seqs[b], models[a], shuffled[b]) for a in READERS for b in READERS if a != b},
        without_other={}, chunks={}, tables={r: table(seqs[r], shuffled[r]) for r in READERS})
    for r in READERS:
        less = [[m for m, *_ in runs(s, drop=MOVES.index('other'))] for s in coded[r]]
        less = [s for s in less if s]
        beside['without_other'][r] = read_gains(
            less, fit_held_out(less), shuffle_all(less, np.random.default_rng(SEED_SHUFFLE)))
        into = [into_chunk(s, starts) for s, starts in zip(formed[r], data['starts'][r], strict=True)]
        beside['chunks'][r] = {}
        for name, slots in (('into_a_chunk', into), ('rest', [~x for x in into])):
            got = read_gains(seqs[r], models[r], shuffled[r], slots)
            beside['chunks'][r][name] = {k: got[k] for k in ('transitions', 'a', 't_bits_on_shuffles')}
    caps = {k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}
    mt._publish(out / 'results.json', dict(
        row='SQ-03', reading=verdict, power=powers, readers=readers, beside=beside, sentences=data['sentences'],
        unanswered_share=data['unanswered'], inputs_sha256=SHA256, commit=commit, module_sha256=zs.sha256(__file__),
        seeds=dict(shuffle=SEED_SHUFFLE, interval=SEED_INTERVAL, power=SEED_POWER),
        settings=dict(shuffles=SHUFFLES, resamples=DRAWS, smoothing=ALPHA, floor=FLOOR, power_bar=POWER_BAR,
                      power_sets=POWER_SETS, power_shuffles=POWER_SHUFFLES, power_resamples=POWER_DRAWS),
        thread_caps=caps, lease_id=os.environ.get('GQ_LEASE'), numpy=np.__version__,
        seconds=round(time.time() - started, 1),
        peak_memory_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    return dict(reading=verdict, power_sha256=zs.sha256(out / 'power.json'),
                results_sha256=zs.sha256(out / 'results.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', type=Path, default=OUT)
    print(json.dumps(run(parser.parse_args().out), indent=2))


if __name__ == '__main__':
    main()
