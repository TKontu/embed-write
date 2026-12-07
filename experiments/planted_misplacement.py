"""PL-02: planted misplacement detection (D-049 item 3; no provider call).

Caller: its own command line; unwired by design (OP-01's marks are read against it, D-049 item 4)::

    OMP_NUM_THREADS=2 python -m experiments.planted_misplacement run --root ROOT --membership M --out OUT

``ROOT``, ``M`` as PL-01 (``experiments.placement_recovery``); ``OUT`` is private (``moves/pl02-r313``).

Criteria are frozen in row PL-02 of ``docs/todo-09-corpus.md`` (PR #983). Choices this file makes where the row is
silent, fixed before the run:

* Population, paragraphs, document mean (all frame sentences of the document), tokens and idf are PL-01's own
  functions; the run re-derives PL-01's counts and stops on a difference.
* Misfit of a sentence x of the altered destination q: the best neighbour score minus the score of q without x;
  the plant s is the last sentence of q. "Best other paragraph" for s is the neighbour of q with the highest score.
* Ties: s's misfit equal to the highest misfit of another sentence of q (exact float equality, as PL-01).
* Resamples: documents with at least one plant; per-document sums of hits, chances and plants; the figure of a
  resample is (hits - chances) / plants of the drawn documents; a subset (place in home, eligible hosts) uses the
  same resamples and its own per-document sums (a resample with no plant of the subset is dropped, counted).
* Eligibility: ``review_placement.eligible_flags`` over the converted source paragraphs (``_source_paragraphs``),
  indexed by MV-11's paragraph number, as ``review_placement.load_report`` does.

Memory: frame streamed per document, vectors memory-mapped, one document's rows at a time. Machine-computed; no
expert judgment.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import placement_recovery as pl
from experiments.moves_inventory import _paths

SEED = 20261208
DRAWS = 2000
RESAMPLE_SEED_STREAM = 'resample'   # resampling uses its own default_rng(SEED), never the plant generator
FLOOR = 0.10
ARMS = ('centred', 'tfidf', 'raw')
PLACES = ('first', 'interior', 'last')
EXPECT = {'population_sentences': 28379, 'population_paragraphs': 6138, 'documents': 65,
          'interior_sentences': 27707}
LABEL = 'machine-planted moves between neighbouring paragraphs; real misplacements not measured'
LIMITS = ['a move between neighbours is a synthetic misplacement and may be easier or harder than a real one',
          'the source is assumed well placed', 'one draw']


# --- plants --------------------------------------------------------------------------------------------------------

def hosts(n: int) -> list:
    """Population paragraphs with a population neighbour on both sides."""
    return list(range(1, n - 1))


def draw_doc(rng, sizes) -> list:
    """Per host in source order: s uniform over its sentences, then q (0 = previous, 1 = next)."""
    return [(int(rng.integers(m)), int(rng.integers(0, 2))) for m in sizes]


def draw_plants(sizes_per_doc, seed: int = SEED) -> list:
    rng = np.random.default_rng(seed)
    return [draw_doc(rng, sizes) for sizes in sizes_per_doc]


def plant(paras: list, h: int, s: int, d: int):
    """Remove sentence ``s`` from paragraph ``h`` and append it to the previous (d=0) or next (d=1) paragraph.
    Works on arrays (rows) or lists (token lists); other paragraphs are the same objects."""
    q = h - 1 if d == 0 else h + 1
    alt = list(paras)
    home = paras[h]
    if isinstance(home, np.ndarray):
        alt[h] = np.delete(home, s, axis=0)
        alt[q] = np.vstack([paras[q], home[s][None, :]])
    else:
        alt[h] = home[:s] + home[s + 1:]
        alt[q] = list(paras[q]) + [home[s]]
    return alt, q


def place(i: int, m: int) -> str:
    return 'first' if i == 0 else 'last' if i == m - 1 else 'interior'


# --- scoring -------------------------------------------------------------------------------------------------------

def _verdict(misfit, best_other, m):
    top_other = max(misfit[:-1])
    return {'hit': bool(misfit[-1] > top_other), 'tie': bool(misfit[-1] == top_other), 'chance': 1.0 / m,
            'best_other': best_other}


def score_vec(alt: list, q: int) -> dict:
    """Centroid misfit for every sentence of altered q (the plant is its last row)."""
    nb = pl.neighbours(q, len(alt))
    C = np.stack([alt[j].mean(axis=0) for j in nb])
    Q = alt[q]
    loo = pl.loo_centroids(Q)
    misfit, best = [], None
    for i, v in enumerate(Q):
        sn = pl.cosine_scorer(v, C)
        misfit.append(float(sn.max()) - float(pl.cosine_scorer(v, loo[i][None, :])[0]))
        if i == len(Q) - 1:
            best = nb[int(np.argmax(sn))]
    return _verdict(misfit, best, len(Q))


def score_tfidf(alt: list, q: int, idf: dict) -> dict:
    """PL-01's TF-IDF scoring in place of centroids; ``alt`` holds token lists per sentence per paragraph."""
    nb = pl.neighbours(q, len(alt))
    rivals = [pl._tfidf(Counter(t for s in alt[j] for t in s), idf) for j in nb]
    total = Counter(t for s in alt[q] for t in s)
    misfit, best = [], None
    for i, sent in enumerate(alt[q]):
        sc = Counter(sent)
        v = pl._tfidf(sc, idf)
        sn = [pl._cos(v, r) for r in rivals]
        misfit.append(max(sn) - pl._cos(v, pl._tfidf(total - sc, idf)))
        if i == len(alt[q]) - 1:
            best = nb[int(np.argmax(sn))]
    return _verdict(misfit, best, len(alt[q]))


# --- intervals and reading -----------------------------------------------------------------------------------------

def resample_index(n_docs: int, draws: int = DRAWS, seed: int = SEED) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n_docs, (draws, n_docs))


def boot_metric(hits, chances, n, draws: int = DRAWS, seed: int = SEED):
    """(point, ci95) of (sum hits - sum chances) / plants; whole documents resampled."""
    hits, chances, n = (np.asarray(x, float) for x in (hits, chances, n))
    idx = resample_index(len(n), draws, seed)
    den = n[idx].sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        figs = np.where(den > 0, (hits[idx].sum(1) - chances[idx].sum(1)) / den, np.nan)
    figs = figs[~np.isnan(figs)]
    return float((hits.sum() - chances.sum()) / n.sum()), (float(np.percentile(figs, 2.5)),
                                                          float(np.percentile(figs, 97.5)))


def boot_diff(a, b, n, draws: int = DRAWS, seed: int = SEED):
    """(point, ci95) of the difference of two arms' hit rates, paired on the same resamples."""
    return boot_metric(a, b, n, draws, seed)


def reading(centred, diff) -> str:
    (cp, (clo, chi)), (_dp, (dlo, _dhi)) = centred, diff
    killed = (clo <= 0 <= chi) or cp < FLOOR or dlo <= 0
    return 'not found' if killed else 'planted misplacements found'


# --- run -----------------------------------------------------------------------------------------------------------

def _eligible(doc_id):
    from service.review_placement import _source_paragraphs, eligible_flags
    return eligible_flags(_source_paragraphs(doc_id))


def _arm_block(per_doc):
    """per_doc: list of dicts with hits, chance, n for one arm and subset."""
    h = np.array([d['hits'] for d in per_doc], float)
    c = np.array([d['chance'] for d in per_doc], float)
    n = np.array([d['n'] for d in per_doc], float)
    if n.sum() == 0:
        return {'plants': 0}
    point, ci = boot_metric(h, c, n)
    return {'plants': int(n.sum()), 'hits': int(h.sum()), 'hit_rate': float(h.sum() / n.sum()),
            'mean_chance': float(c.sum() / n.sum()), 'hit_minus_chance': point, 'ci95': list(ci)}


def run(root, membership, out, eligible=_eligible) -> dict:
    t0 = time.time()
    p = _paths(root)
    member = pl._membership(membership)
    X = np.load(p['vectors'], mmap_mode='r')
    df, n_par = Counter(), 0
    for _, rows in pl._documents(p['frame']):
        _, groups = pl._paragraphs(rows, member)
        for g in groups:
            df.update({t for _, r in g for t in pl.tokens(r['text'])})
            n_par += 1
    idf = {t: math.log(n_par / c) + 1 for t, c in df.items()}
    rng = np.random.default_rng(SEED)
    pop = Counter()
    subsets = ('all', 'eligible') + PLACES
    per_doc = []               # one entry per document with plants: {subset: {arm: {hits, chance, n}}}
    ties, home_hits = Counter(), Counter()
    no_host_docs, host_count, eligible_hosts, ineligible_hosts = 0, 0, 0, 0
    for d, rows in pl._documents(p['frame']):
        keys, groups = pl._paragraphs(rows, member)
        if not groups:
            continue
        n = len(groups)
        pop['documents'] += n >= 2
        pop['population_paragraphs'] += n
        for h, g in enumerate(groups):
            pop['population_sentences'] += len(g)
            pop['interior_sentences'] += len(g) * (pl.edge_kind(h, n) == 'interior')
        hs = hosts(n)
        if not hs:
            no_host_docs += 1
            continue
        draws = draw_doc(rng, [len(groups[h]) for h in hs])
        flags = eligible(d)
        dX = np.asarray(X[rows[0][0]:rows[-1][0] + 1], dtype=np.float64)
        base, mean = rows[0][0], dX.mean(axis=0)
        vec = {'raw': [dX[[i - base for i, _ in g]] for g in groups]}
        vec['centred'] = [v - mean for v in vec['raw']]
        toks = [[pl.tokens(r['text']) for _, r in g] for g in groups]
        acc = {s: {a: {'hits': 0, 'chance': 0.0, 'n': 0} for a in ARMS} for s in subsets}
        for h, (s, qd) in zip(hs, draws):
            host_count += 1
            para_no = keys[h][1]
            if para_no >= len(flags):
                raise SystemExit(f'eligibility: paragraph {para_no} beyond the source ({len(flags)})')
            ok = bool(flags[para_no])
            eligible_hosts += ok
            ineligible_hosts += not ok
            res = {}
            for a in ('centred', 'raw'):
                alt, q = plant(vec[a], h, s, qd)
                res[a] = score_vec(alt, q)
            alt, q = plant(toks, h, s, qd)
            res['tfidf'] = score_tfidf(alt, q, idf)
            tags = ['all', place(s, len(groups[h]))] + (['eligible'] if ok else [])
            for a, r in res.items():
                ties[a] += r['tie']
                home_hits[a] += r['hit'] and r['best_other'] == h
                for t in tags:
                    acc[t][a]['hits'] += r['hit']
                    acc[t][a]['chance'] += r['chance']
                    acc[t][a]['n'] += 1
        per_doc.append(acc)
    got = {k: int(pop[k]) for k in EXPECT}
    if got != EXPECT:
        raise SystemExit(f'population differs from PL-01: {got} != {EXPECT}')
    figures = {}
    for sub in subsets:
        figures[sub] = {}
        for a in ARMS:
            figures[sub][a] = _arm_block([doc[sub][a] for doc in per_doc])
        diff_rows = [doc[sub] for doc in per_doc]
        nn = np.array([r['centred']['n'] for r in diff_rows], float)
        if nn.sum():
            pt, ci = boot_diff([r['centred']['hits'] for r in diff_rows], [r['tfidf']['hits'] for r in diff_rows], nn)
            figures[sub]['centred_minus_tfidf'] = {'point': pt, 'ci95': list(ci)}
    for a in ARMS:
        hits = figures['all'][a]['hits']
        figures['all'][a]['ties'] = int(ties[a])
        figures['all'][a]['hits_best_other_is_home'] = int(home_hits[a])
        figures['all'][a]['home_share_of_hits'] = home_hits[a] / hits if hits else None
    c, dd = figures['all']['centred'], figures['all']['centred_minus_tfidf']
    result = {
        'row': 'PL-02', 'decision': 'D-049 item 3', 'frozen': 'PR #983', 'built_by': 'machine-computed, no expert judgment',
        'inputs_sha256': {'membership.jsonl': ec.sha256(membership), 'frame.jsonl': ec.sha256(p['frame']),
                          'vectors-sentence.npy': ec.sha256(p['vectors'])},
        'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'population': dict(got, frame_documents_with_population=len(per_doc) + no_host_docs),
        'plants': {'hosts': host_count, 'plants': host_count, 'documents_with_plants': len(per_doc),
                   'documents_no_host': no_host_docs, 'eligible_hosts': eligible_hosts,
                   'ineligible_hosts': ineligible_hosts},
        'figures': figures,
        'kill': {'centred_hit_minus_chance': c['hit_minus_chance'], 'ci95': c['ci95'], 'floor': FLOOR,
                 'centred_minus_tfidf': dd},
        'reading': reading((c['hit_minus_chance'], tuple(c['ci95'])), (dd['point'], tuple(dd['ci95']))),
        'label': LABEL, 'limits': LIMITS,
        'settings': {'seed': SEED, 'draws': DRAWS, 'min_size': pl.MIN_SIZE},
        'seconds': round(time.time() - t0, 1),
    }
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'results.json'
    path.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    (out / 'results.json.sha256').write_text(f'{ec.sha256(path)}  results.json\n', encoding='utf-8')
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--root', required=True)
    r.add_argument('--membership', required=True)
    r.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    res = run(a.root, a.membership, a.out)
    print(json.dumps({'reading': res['reading'], 'kill': res['kill'], 'plants': res['plants'],
                      'population': res['population']}, indent=2))


if __name__ == '__main__':
    main()
