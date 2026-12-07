"""SQ-01: sequence regularity of zones (D-043 item 4, re-scoped by D-046; no provider call, no network).

Caller: its own command line; unwired by design (row OP-01 reads its result)::

    OMP_NUM_THREADS=2 python -m experiments.zone_sequences --sequences SEQ --out OUT

``SEQ`` is MV-16's private hand-off ``sequences.jsonl`` (its sha256 is checked); ``OUT`` must not exist.
Criteria are frozen in row SQ-01 of ``docs/todo-09-corpus.md``. Points fixed by assignment R313/A107 before
the run: the shuffle and resampling generators are each created afresh from the seed for each reader (and
for each beside-figure), and a section's first paragraph is scored from the start state; gains over the
paragraphs after the first are reported beside the reading, deciding nothing.

The development overlap is found from ``freeze.json`` next to ``SEQ`` (field ``development``: document ids,
hashed with sha256 to compare with ``doc_key``); only counts are written. Zones are LLM-built; every figure is
machine-computed; no expert judgment.

The row's kill reads "the interval includes 0"; it is silent on an interval wholly below 0. Fixed here before
the run: the kill is applied as written, and if no kill applies but an interval lies wholly below 0 the label is
"ambiguous" (not "zone order is regular") and the case is returned to the planner. Standard library and numpy only; 40 lines, read whole.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

ZONES = ('frame', 'grounding', 'method', 'findings', 'reasoning', 'verdict', 'other')
READERS = ('minimax', 'deepseek')
SEED = 20261207
PERMS = 200
DRAWS = 2000
ALPHA = 0.5
EXPECTED_SHA256 = '989ec77b20b49d2b287faaa111001108acb48697ee36281abca0b756436b4834'
LABEL = 'on WEAK LLM-built zones (Kz 0.515), 40 sections, one draw'


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _idx(seq):
    return [ZONES.index(z) for z in seq]


def fit_transition(seqs) -> np.ndarray:
    """Rows: start (index 0) then the 7 zones; columns: next zone. Add-0.5 smoothing; no end state."""
    c = np.full((len(ZONES) + 1, len(ZONES)), ALPHA)
    for s in seqs:
        prev = 0
        for z in _idx(s):
            c[prev, z] += 1
            prev = z + 1
    return c / c.sum(axis=1, keepdims=True)


def fit_unigram(seqs) -> np.ndarray:
    c = np.full(len(ZONES), ALPHA)
    for s in seqs:
        for z in _idx(s):
            c[z] += 1
    return c / c.sum()


def score_transition(model, seq) -> np.ndarray:
    """One log2-probability per paragraph; the first from the start state."""
    ix = _idx(seq)
    prev = [0] + [z + 1 for z in ix[:-1]]
    return np.log2(model[prev, ix])


def score_unigram(model, seq) -> np.ndarray:
    return np.log2(model[_idx(seq)])


def permutations(seq, n, rng):
    """n uniform random permutations of the section's own sequence (may equal the true order)."""
    arr = list(seq)
    return [[arr[i] for i in rng.permutation(len(arr))] for _ in range(n)]


def folds(sections):
    """Leave one document out by doc_key, documents in sorted order: (held-out sections, training sections)."""
    for d in sorted({s['doc_key'] for s in sections}):
        yield ([s for s in sections if s['doc_key'] == d], [s for s in sections if s['doc_key'] != d])


def includes_zero(ci) -> bool:
    return ci[0] <= 0 <= ci[1]


def _doc_sums(sections, fit_reader, score_reader, perms=PERMS, seed=SEED):
    """Per held-out document: sums of log2-probabilities (all paragraphs and after-first) and counts."""
    rng = np.random.default_rng(seed)
    docs = []
    for held, train in folds(sections):
        tr = [s[fit_reader]['zones'] for s in train]
        trans, uni = fit_transition(tr), fit_unigram(tr)
        row = {'doc_key': held[0]['doc_key'], 't': 0.0, 'u': 0.0, 'p': 0.0, 'n': 0,
               't1': 0.0, 'u1': 0.0, 'p1': 0.0, 'n1': 0}
        for s in held:
            z = s[score_reader]['zones']
            t, u = score_transition(trans, z), score_unigram(uni, z)
            perm = np.array([score_transition(trans, p) for p in permutations(z, perms, rng)])
            row['t'] += float(t.sum()); row['u'] += float(u.sum())
            row['p'] += float(perm.sum(axis=1).mean()); row['n'] += len(z)
            row['t1'] += float(t[1:].sum()); row['u1'] += float(u[1:].sum())
            row['p1'] += float(perm[:, 1:].sum(axis=1).mean()); row['n1'] += len(z) - 1
        docs.append(row)
    return docs


def ci_key(level) -> str:
    return 'ci' + format(level, 'g')


def _ci(num, den, idx, level=95.0):
    vals = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    tail = (100.0 - level) / 2
    lo, hi = np.percentile(vals, [tail, 100.0 - tail])
    return [float(lo), float(hi)]


def figures(docs, after_first=False, draws=DRAWS, seed=SEED, levels=(95.0,)):
    """Keyword defaults give SQ-01's figures; SQ-02 adds a level (key ci_key(level)) and other counts."""
    sfx = '1' if after_first else ''
    a = lambda k: np.array([d[k + sfx] for d in docs], dtype=float)
    t, u, p, n = a('t'), a('u'), a('p'), a('n')
    idx = np.random.default_rng(SEED).integers(0, len(docs), size=(draws, len(docs)))
    N = n.sum()
    return {
        'documents': len(docs), 'paragraphs': int(N),
        'transition_log2_per_paragraph': float(t.sum() / N),
        'unigram_log2_per_paragraph': float(u.sum() / N),
        'permuted_transition_log2_per_paragraph': float(p.sum() / N),
        'gain_a': {'value': float((t - u).sum() / N), **{ci_key(v): _ci(t - u, n, idx, v) for v in levels}},
        'gain_b': {'value': float((t - p).sum() / N), **{ci_key(v): _ci(t - p, n, idx, v) for v in levels}},
    }


def reading(per_reader) -> dict:
    killed = {r: [g for g in ('gain_a', 'gain_b') if includes_zero(per_reader[r][g]['ci95'])]
              for r in per_reader}
    below = {r: [g for g in ('gain_a', 'gain_b') if per_reader[r][g]['ci95'][1] < 0] for r in per_reader}
    kill, amb = any(killed.values()), any(below.values())
    label = 'no zone order shown' if kill else (
        'ambiguous: an interval lies wholly below 0' if amb else 'zone order is regular')
    return {'kill': kill, 'ambiguous_below_zero': amb, 'label': label, 'qualifier': LABEL,
            'intervals_including_zero': killed, 'intervals_below_zero': below}


def analyse(sections, dev_doc_keys, readers=READERS) -> dict:
    out = {'readers': {}, 'after_first': {}, 'cross_reader': {}, 'development_split': {}}
    for r in readers:
        docs = _doc_sums(sections, r, r)
        out['readers'][r] = figures(docs)
        out['after_first'][r] = figures(docs, after_first=True)
        if dev_doc_keys is not None:
            ins = [d for d in docs if d['doc_key'] in dev_doc_keys]
            outs = [d for d in docs if d['doc_key'] not in dev_doc_keys]
            if ins and outs:
                out['development_split'][r] = {'development_documents': figures(ins),
                                               'other_documents': figures(outs)}
    for a in readers:
        for b in readers:
            if a != b:
                out['cross_reader'][f'fit_{a}_score_{b}'] = figures(_doc_sums(sections, a, b))
    out['reading'] = reading({r: out['readers'][r] for r in readers})
    return out


def population(sections, dev_doc_keys) -> dict:
    agreed = [z for s in sections for z in s['agreed']['zones']]
    pop = {'sections': len(sections), 'documents': len({s['doc_key'] for s in sections}),
           'areas': len({s.get('area') for s in sections}),
           'zoned_paragraphs': {r: sum(len(s[r]['zones']) for s in sections) for r in READERS},
           'sections_with_non_frame_paragraph_gaps': sum(
               1 for s in sections if s.get('gaps', {}).get('non_frame_paragraphs', 0) > 0),
           'agreed': {'paragraphs_agreed': sum(1 for z in agreed if z not in (None, 'disagree')),
                      'paragraphs_disagree': sum(1 for z in agreed if z == 'disagree'),
                      'paragraphs_null': sum(1 for z in agreed if z is None),
                      'sections_fully_agreed': sum(1 for s in sections if all(
                          z not in (None, 'disagree') for z in s['agreed']['zones']))}}
    if dev_doc_keys is not None:
        ov = [s for s in sections if s['doc_key'] in dev_doc_keys]
        pop['development_overlap'] = {'documents': len({s['doc_key'] for s in ov}), 'sections': len(ov),
                                      'paragraphs': sum(len(s['minimax']['zones']) for s in ov)}
    return pop


def _check(sections):
    for s in sections:
        for r in READERS:
            z = s[r]['zones']
            if any(x not in ZONES for x in z):
                raise SystemExit('a zone is null or unknown; the row reads complete sequences only')
            if len(z) < 1:
                raise SystemExit('empty section')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--sequences', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--expected-sha256', default=EXPECTED_SHA256)
    args = ap.parse_args(argv)
    started = time.time()
    if args.out.exists():
        raise SystemExit(f'refusing: output folder exists')
    digest = sha256(args.sequences)
    if digest != args.expected_sha256:
        raise SystemExit('refusing: sequences sha256 differs from the frozen value')
    lines = [json.loads(x) for x in args.sequences.read_text(encoding='utf-8').splitlines() if x.strip()]
    sections = [x for x in lines if 'header' not in x]
    _check(sections)
    freeze = args.sequences.parent / 'freeze.json'
    dev, freeze_sha = None, None
    if freeze.exists():
        freeze_sha = sha256(freeze)
        dev = {hashlib.sha256(d.encode('utf-8')).hexdigest()
               for d, _ in json.loads(freeze.read_text(encoding='utf-8'))['development']}
    res = analyse(sections, dev)
    results = {'row': 'SQ-01', 'population': population(sections, dev), **res,
               'inputs_sha256': {'sequences.jsonl': digest, 'freeze.json': freeze_sha},
               'seeds': {'permutation': SEED, 'resampling': SEED, 'fresh_per_reader': True},
               'settings': {'permutations': PERMS, 'resamples': DRAWS, 'smoothing': ALPHA, 'zones': list(ZONES)},
               'code_sha256': sha256(__file__), 'seconds': round(time.time() - started, 2)}
    args.out.mkdir(parents=True)
    path = args.out / 'results.json'
    path.write_text(json.dumps(results, indent=1) + '\n', encoding='utf-8')
    (args.out / 'results.json.sha256').write_text(f'{sha256(path)}  results.json\n', encoding='utf-8')
    print(json.dumps({'reading': res['reading'], 'results_sha256': sha256(path)}))


if __name__ == '__main__':
    main()
