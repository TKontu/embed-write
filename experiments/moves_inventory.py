"""MV-09: cross-genre move inventory, discovery and kill test (D-039 item 1, D-040 item 2, D-035). LLM-built.

Part 1 (``clusters``): k-means on the version-3 sentence vectors with each document's mean removed, unit length.
Part 2 (``name``): the two D-019 trial models say in one phrase why each sentence of draw 1 exists; the lane (an LLM)
consolidates the phrases and the part 1 summary into ``inventory.json`` by hand; ``name --seal`` stores its hash.
Part 3 (``check``): both models assign one move per sentence of draw 2, MiniMax re-reads 150; kill, revision
condition and reading of row MV-09. ``check --revision`` reads draw 3 once with ``inventory-2.json``.
No expert judgment; not gate evidence.

Callers, its own command line (unwired by design; row MV-10 designs what follows)::

    python -m experiments.moves_inventory freeze   --root ROOT --out OUT --prior-calls 2
    OMP_NUM_THREADS=2 python -m experiments.moves_inventory clusters --root ROOT --out OUT
    python -m experiments.moves_inventory name     --root ROOT --out OUT [--seal]
    python -m experiments.moves_inventory check    --root ROOT --out OUT [--revision] [--seal]

``ROOT`` is the private output folder holding ``epistemic-corpus-v3`` and ``epistemic-dims``; ``OUT`` is private
(``moves/inventory-r313``). Memory: the frame is streamed keeping only per-sentence metadata; texts are kept for
drawn sentences only; the sentence vectors are loaded once (about 170 MB) and centred in place.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import re
import resource
import sys
import threading
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import epistemic_critic as critic
from experiments import epistemic_stats as es
from experiments import move_discovery as md

HERE = Path(__file__).resolve().parent
MODELS = ('minimax', 'deepseek')
SIZE, SHARE, REREAD = 600, 0.05, 150
DRAW_SEEDS, REREAD_SEEDS, ORDER_SEED = (9091, 9092, 9093), (9192, 9193), 9291
K_GRID, KM_SEEDS, KM_ITER, BINS = (6, 8, 10, 12), tuple(range(20)), 100, 10
BATCH, ATTEMPTS, BACKOFF, WORKERS = 10, 3, 2.0, 4
MAX_CALLS, PLAN_LIMIT = 1000, 800
DRAWS, BOOT_SEED = 2000, 9391
ARI_MIN, NMI_DOC_MAX = 0.40, 0.15
KAPPA_KILL, MOVE_KAPPA_REV, SHARE_REV, KAPPA_GOOD, MOVE_GOOD = 0.40, 0.30, 0.03, 0.60, 0.40
CLIP = 400  # characters kept of a heading or a neighbouring sentence in a prompt; the sentence itself up to 3 x CLIP
OTHER = 'other'

CRITERIA = {
    'part1': f'sentence vectors (version 3, BGE-M3) minus their document mean, unit length; k-means (k-means++ start, '
             f'Lloyd, at most {KM_ITER} iterations) for k in {list(K_GRID)}, {len(KM_SEEDS)} seeds each (0..19). Per k: '
             f'median adjusted Rand index over all seed pairs; NMI (arithmetic normalisation, move_discovery._nmi_table) '
             f'of cluster against document, subject area and position ({BINS} bins of pos), median over seeds; documents '
             f'per cluster (seed 0). Reference labels for later parts: seed 0 of the best k',
    'part1_kill': f'killed as a source when at no k the median index is {ARI_MIN} or more together with an NMI against '
                  f'document of {NMI_DOC_MAX} or less; then the inventory rests on the readers alone. Best k: the k with '
                  'the highest median index among those that pass the document bound, else the highest median index',
    'draws': f'three disjoint draws of {SIZE} sentence ids from all frame sentences (all 65 documents eligible), '
             f'epistemic_critic.draw with seeds {list(DRAW_SEEDS)} in order, each from the sentences not yet drawn, at '
             f'most {SHARE:.0%} of a draw from one document; {REREAD} re-read ids within draw 2 and within draw 3 '
             f'(seeds {list(REREAD_SEEDS)})',
    'part2': f'draw 1; each model answers in one short phrase why the sentence exists, seeing heading, previous and next '
             f'sentence; {BATCH} sentences to a call, order shuffled (seed {ORDER_SEED}); the lane consolidates into at most '
             'eight moves and other (name, one-sentence definition, what it is not, one decision procedure)',
    'part3': f'draw 2; both models assign exactly one move of the frozen inventory per sentence, same context; MiniMax '
             f'reads the {REREAD} re-read sentences a second time in separate calls (own shuffled order). A sentence not '
             f'answered after {ATTEMPTS} attempts is unanswered and leaves the kappa base. Cohen kappa between models '
             'overall and per move (one against the rest), each model\'s share per move (of its answered sentences), '
             'MiniMax re-read kappa and the cross-model kappa on the same sentences, NMI of the agreed move against '
             f'best-k cluster, document, subject area, position; 95 % intervals by resampling documents ({DRAWS} draws, '
             f'seed {BOOT_SEED})',
    'kill': f'inventory killed when overall kappa is under {KAPPA_KILL}',
    'revision': f'one revision (D-029) when a move (not other) has kappa under {MOVE_KAPPA_REV} or a share under '
                f'{SHARE_REV:.0%} with both models: merge or drop exactly those moves, change no other definition, '
                f'inventory-2.json hashed before any call, draw 3 read once with its own {REREAD} re-read, same kill '
                'and reading; that reading is final and replaces the first, which is reported beside it',
    'reading': f'overall kappa {KAPPA_GOOD} or more and every kept move {MOVE_GOOD} or more: "goes to MV-10"; otherwise '
               f'(not killed) "goes to MV-10, weak" with the moves under {MOVE_GOOD} named; beside either, "instrument '
               'unsteady" when the high end of the re-read kappa interval is below the cross-model kappa on the same '
               'sentences. Moves are the named moves; other is reported but is not a move for the revision or the '
               'reading',
    'budget': f'at most {MAX_CALLS} provider calls in all (smoke, part 2, part 3, a revision); freeze refuses a plan over '
              f'{PLAN_LIMIT}; at the cap the run stops and reports, no draw is shrunk',
}

_CONTEXT = '''You read numbered sentences taken from documents of many kinds. Each sentence comes with the heading it sits \
under and the sentence before and after it; these are context only.'''

PROMPT_NAME = _CONTEXT + '''

For each numbered sentence, say in one short phrase (at most 12 words) why the sentence exists: what it is there to do \
for the reader at that point of the text. Describe its role, not its topic, and not whether it is true or certain.

Reply with one line per sentence, in the form "<number>: <phrase>", and nothing else.

{items}'''

PROMPT_CHECK = _CONTEXT + '''

Assign each numbered sentence exactly one move from the inventory below: the role the sentence plays for the reader at \
that point of the text. Follow the decision procedure when more than one move seems to fit.

{inventory}

Reply with one line per sentence, in the form "<number>: <move name>", using only the move names above, and nothing \
else.

{items}'''


# --- tested pieces ----------------------------------------------------------------------------------

def three_draws(doc, size=SIZE, share=SHARE, seeds=DRAW_SEEDS) -> list[np.ndarray]:
    """Disjoint seeded draws of row positions, each from the rows not yet drawn, at most ``share`` from a document."""
    doc = np.asarray(doc)
    free = np.ones(len(doc), bool)
    out = []
    for s in seeds:
        pool = np.flatnonzero(free)
        got = critic.draw(pool, doc[pool], size, share, s)
        free[got] = False
        out.append(got)
    return out


def reread_ids(draw, n=REREAD, seed=REREAD_SEEDS[0]) -> np.ndarray:
    return np.sort(np.random.default_rng(seed).choice(np.asarray(draw), n, replace=False))


def centre(X, doc) -> np.ndarray:
    """In place: each row minus its document's mean, then unit length (a zero row stays zero)."""
    doc = np.asarray(doc)
    for d in np.unique(doc):
        rows = doc == d
        X[rows] -= X[rows].mean(0)
    norm = np.linalg.norm(X, axis=1, keepdims=True)
    np.divide(X, norm, out=X, where=norm > 0)
    return X


def kmeans(X, k, seed, iterations=KM_ITER) -> np.ndarray:
    """k-means++ start and Lloyd iterations on rows of ``X`` (float32); labels."""
    rng = np.random.default_rng(seed)
    n = len(X)
    sq = np.einsum('ij,ij->i', X, X)
    C = np.empty((k, X.shape[1]), X.dtype)
    C[0] = X[rng.integers(n)]
    best = sq - 2 * X @ C[0] + C[0] @ C[0]
    for j in range(1, k):
        p = np.clip(best, 0, None)
        C[j] = X[rng.choice(n, p=p / p.sum()) if p.sum() > 0 else rng.integers(n)]
        best = np.minimum(best, sq - 2 * X @ C[j] + C[j] @ C[j])
    labels = None
    for _ in range(iterations):
        dist = (C * C).sum(1)[None, :] - 2 * X @ C.T
        new = dist.argmin(1)
        if labels is not None and (new == labels).all():
            break
        labels = new
        for j in range(k):
            rows = labels == j
            if rows.any():
                C[j] = X[rows].mean(0)
            else:
                C[j] = X[int(dist.min(1).argmax())]
    return labels


def _comb2(x):
    x = np.asarray(x, float)
    return x * (x - 1) / 2


def ari(a, b) -> float:
    """Adjusted Rand index of two labelings."""
    _, ai = np.unique(np.asarray(a), return_inverse=True)
    _, bi = np.unique(np.asarray(b), return_inverse=True)
    table = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(table, (ai, bi), 1)
    s = _comb2(table).sum()
    sa, sb, total = _comb2(table.sum(1)).sum(), _comb2(table.sum(0)).sum(), _comb2(len(ai))
    expected = sa * sb / total
    top = (sa + sb) / 2
    return float((s - expected) / (top - expected)) if top != expected else 1.0


def nmi(a, b, w=None) -> float:
    """NMI with arithmetic normalisation (as move_discovery._nmi_table), optional integer weights; nan if undefined."""
    _, ai = np.unique(np.asarray(a), return_inverse=True)
    _, bi = np.unique(np.asarray(b), return_inverse=True)
    w = np.ones(len(ai)) if w is None else np.asarray(w, float)
    table = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(table, (ai, bi), w)
    total = table.sum()
    if total <= 0:
        return float('nan')
    p = table / total
    pr, pc = p.sum(1), p.sum(0)

    def h(q):
        q = q[q > 0]
        return float(-(q * np.log(q)).sum())

    hr, hc = h(pr), h(pc)
    if hr <= 0 or hc <= 0:
        return float('nan')
    nz = p > 0
    mutual = float((p[nz] * np.log(p[nz] / np.outer(pr, pc)[nz])).sum())
    return max(0.0, min(1.0, 2 * mutual / (hr + hc)))


def kappa(a, b, w=None) -> float:
    """Cohen kappa of two label lists, optional weights."""
    a, b = np.asarray(a, object), np.asarray(b, object)
    w = np.ones(len(a)) if w is None else np.asarray(w, float)
    total = w.sum()
    if total <= 0:
        return float('nan')
    po = w[a == b].sum() / total
    pe = sum((w[a == x].sum() / total) * (w[b == x].sum() / total) for x in set(a.tolist()) | set(b.tolist()))
    return float((po - pe) / (1 - pe)) if pe < 1 else float('nan')


def move_kappa(a, b, move, w=None) -> float:
    return kappa([x == move for x in a], [x == move for x in b], w)


def agreement(a, b, doc, labels, draws=DRAWS, seed=BOOT_SEED) -> dict:
    """Kappa overall and per label (one against the rest), shares per model; 95 % intervals resampling documents.

    ``a``, ``b``: labels of the sentences both models answered; ``doc``: their documents."""
    a, b = list(a), list(b)
    _, dense = np.unique(np.asarray(doc), return_inverse=True)
    D = es.document_draws(int(dense.max()) + 1, draws, seed)
    W = [np.bincount(d, minlength=D.shape[1]).astype(float)[dense] for d in D]
    A, B = np.asarray(a, object), np.asarray(b, object)

    def share(x, m, w):
        return float(w[x == m].sum() / w.sum()) if w.sum() else float('nan')

    out = {'n': len(a), 'kappa': kappa(a, b), 'kappa_ci': es.interval(np.array([kappa(a, b, w) for w in W])),
           'per_move': {}, 'share_a': {}, 'share_b': {}, 'share_a_ci': {}, 'share_b_ci': {}}
    one = np.ones(len(a))
    for m in labels:
        out['per_move'][m] = {'kappa': move_kappa(a, b, m),
                              'ci': es.interval(np.array([move_kappa(a, b, m, w) for w in W]))}
        out['share_a'][m], out['share_b'][m] = share(A, m, one), share(B, m, one)
        out['share_a_ci'][m] = es.interval(np.array([share(A, m, w) for w in W]))
        out['share_b_ci'][m] = es.interval(np.array([share(B, m, w) for w in W]))
    return out


def nmi_with_ci(x, y, doc, draws=DRAWS, seed=BOOT_SEED) -> dict:
    _, dense = np.unique(np.asarray(doc), return_inverse=True)
    D = es.document_draws(int(dense.max()) + 1, draws, seed)
    vals = np.array([nmi(x, y, np.bincount(d, minlength=D.shape[1])[dense]) for d in D])
    return {'nmi': nmi(x, y), 'ci': es.interval(vals), 'n': len(x)}


def _low(v, bound) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or v < bound


def verdict(overall, per_move_kappa, share_a, share_b, reread_hi, cross_kappa, moves, revised) -> dict:
    """The row's kill, the revision condition and the reading, in that order; then "instrument unsteady"."""
    killed = _low(overall, KAPPA_KILL)
    revision_moves = [m for m in moves if _low(per_move_kappa.get(m), MOVE_KAPPA_REV)
                      or (share_a.get(m, 0) < SHARE_REV and share_b.get(m, 0) < SHARE_REV)]
    weak = [m for m in moves if _low(per_move_kappa.get(m), MOVE_GOOD)]
    if killed:
        reading = 'killed'
    elif overall >= KAPPA_GOOD and not weak:
        reading = 'goes to MV-10'
    else:
        reading = 'goes to MV-10, weak'
    return {'killed': killed, 'revision_moves': revision_moves, 'revision_due': bool(revision_moves) and not revised,
            'reading': reading, 'weak_moves': weak if reading == 'goes to MV-10, weak' else [],
            'instrument_unsteady': bool(reread_hi < cross_kappa)}


def cluster_reading(rows: dict) -> tuple[bool, int]:
    """(killed, best k) from {k: {'median_ari', 'nmi_document'}}."""
    ok = [k for k, r in rows.items() if r['median_ari'] >= ARI_MIN and r['nmi_document'] <= NMI_DOC_MAX]
    killed = not ok
    pick = list(rows) if killed else ok
    return killed, max(pick, key=lambda k: (rows[k]['median_ari'], -k))


def planned_calls(prior, size=SIZE, reread=REREAD, batch=BATCH) -> int:
    """Smoke + part 2 (both models) + part 3 (both models + re-read) + a revision of the same size."""
    per = math.ceil(size / batch)
    check = 2 * per + math.ceil(reread / batch)
    return prior + 2 * per + 2 * check


def check_budget(planned, limit=PLAN_LIMIT):
    if planned > limit:
        raise SystemExit(f'refused: {planned} planned calls exceed {limit}')


# A numbered reply line: ``n: x``, ``n. x``, ``n) x``, ``n - x``, or (MV-15) one opening with ``[n]`` (``[n]: x``,
# ``[n] x``, ``[n]. x``). A bare number needs its mark; a bracketed one may stand alone. Callers parse live replies
# only (MV-09 run_calls; moves_zones.parse_labels/parse_phrases; the spent MV-13/MV-14 probes); stored labels are
# read from the logs' ``labels`` and never re-parsed.
_LINE = re.compile(r'^\s*(?:\[(\d+)\]\s*[:.)\-]?|(\d+)\s*[:.)\-])\s*(.+?)\s*$', re.M)


def _numbered(reply, n):
    found = {}
    for bracketed, bare, text in _LINE.findall(reply):
        found.setdefault(int(bracketed or bare), []).append(text.strip().strip('*').strip())
    return [found[i][0] if len(found.get(i, ())) == 1 and found[i][0] else None for i in range(1, n + 1)]


def parse_phrases(reply: str, n: int) -> list:
    return _numbered(reply, n)


def _norm(name: str) -> str:
    return re.sub(r'[^a-z]+', ' ', name.lower()).strip()


def parse_moves(reply: str, n: int, names) -> list:
    """Move names 1..n; ``other`` is always allowed; an unknown or doubled answer is None."""
    known = {_norm(m): m for m in list(names) + [OTHER]}
    return [known.get(_norm(t)) if t is not None else None for t in _numbered(reply, n)]


def render_inventory(inv: dict) -> str:
    lines = ['Inventory (move name: definition; what it is not):']
    for m in inv['moves']:
        lines.append(f'- {m["name"]}: {m["definition"]} Not: {m["not"]}')
    lines.append(f'- {OTHER}: {inv["other"]}')
    lines.append('Decision procedure (ask in order; take the first move whose question is answered yes):')
    lines += [f'{i}. {q}' for i, q in enumerate(inv['procedure'], 1)]
    return '\n'.join(lines)


def _item_text(k, it):
    c = it['context']
    clip = (lambda s, n=CLIP: ' '.join(str(s or '').split())[:n] or '(none)')
    return (f'{k}. Heading: {clip(c.get("heading"))}\n   Before: {clip(c.get("previous"))}\n'
            f'   SENTENCE: {clip(it["text"], 3 * CLIP)}\n   After: {clip(c.get("next"))}')


def prompt_for(template, batch, inventory_text=None) -> str:
    items = '\n'.join(_item_text(k, it) for k, it in enumerate(batch, 1))
    text = template if inventory_text is None else template.replace('{inventory}', inventory_text)
    return text.replace('{items}', items)


# --- data -------------------------------------------------------------------------------------------

def _paths(root):
    c, v = Path(root) / 'epistemic-corpus-v3', Path(root) / 'epistemic-dims' / 'v3-vectors'
    return {'frame': c / 'frame.jsonl', 'index': c / 'units' / 'units-sentence.jsonl',
            'vectors': v / 'vectors-sentence.npy', 'vectors_meta': v / 'vectors-sentence.json'}


def metadata(root) -> dict:
    """Streams the frame: ids, documents (dense), areas, position bins; no text kept."""
    ids, docs, areas, bins = [], [], [], []
    for r in ec.read_jsonl(_paths(root)['frame']):
        ids.append(r['sentence_id'])
        docs.append(r['doc_id'])
        areas.append(r['area'])
        bins.append(min(int(float(r['pos']) * BINS), BINS - 1))
    names, doc = np.unique(np.array(docs), return_inverse=True)
    return {'ids': ids, 'doc': doc, 'n_docs': len(names), 'area': np.array(areas), 'bin': np.array(bins)}


def texts_of(root, wanted: set) -> dict:
    return {r['sentence_id']: {'sentence_id': r['sentence_id'], 'text': r['text'], 'context': r['context'],
                               'doc_id': r['doc_id'], 'area': r['area'], 'pos': r['pos']}
            for r in ec.read_jsonl(_paths(root)['frame']) if r['sentence_id'] in wanted}


def _code_hashes() -> dict:
    mods = {Path(m.__file__).resolve() for m in list(sys.modules.values())
            if getattr(m, '__file__', None) and Path(m.__file__).resolve().parent in (HERE, HERE.parent / 'service')}
    mods.add(Path(__file__).resolve())
    import experiments.trial_provider  # noqa: F401  (hash the transport too)
    mods.add(HERE / 'trial_provider.py')
    return {str(p.relative_to(HERE.parent)): ec.sha256(p) for p in sorted(mods)}


def _now():
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def _load(out, name):
    return json.loads((Path(out) / name).read_text(encoding='utf-8'))


def _write(out, name, obj):
    (Path(out) / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float), encoding='utf-8')


# --- freeze -----------------------------------------------------------------------------------------

def freeze(root, out, prior_calls: int) -> dict:
    out = Path(out)
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: a freeze exists; one freeze only')
    planned = planned_calls(prior_calls)
    check_budget(planned)
    out.mkdir(parents=True, exist_ok=True)
    meta = metadata(root)
    draws = three_draws(meta['doc'])
    rereads = [reread_ids(draws[1], seed=REREAD_SEEDS[0]), reread_ids(draws[2], seed=REREAD_SEEDS[1])]
    ids = meta['ids']
    p = _paths(root)
    record = {
        'row': 'MV-09', 'assignment': 'R313/A87',
        'draws': {str(i + 1): [ids[j] for j in d] for i, d in enumerate(draws)},
        'reread': {'2': [ids[j] for j in rereads[0]], '3': [ids[j] for j in rereads[1]]},
        'draw_summary': {str(i + 1): {'size': int(len(d)), 'documents': int(len(np.unique(meta['doc'][d]))),
                                      'largest_per_document': int(np.bincount(meta['doc'][d]).max())}
                         for i, d in enumerate(draws)},
        'documents_eligible': int(meta['n_docs']), 'sentences': len(ids),
        'seeds': {'draws': list(DRAW_SEEDS), 'reread': list(REREAD_SEEDS), 'order': ORDER_SEED,
                  'kmeans': list(KM_SEEDS), 'bootstrap': BOOT_SEED},
        'k_grid': list(K_GRID), 'batch': BATCH, 'attempts': ATTEMPTS, 'workers': WORKERS, 'models': list(MODELS),
        'criteria': CRITERIA,
        'thresholds': {'ari_min': ARI_MIN, 'nmi_document_max': NMI_DOC_MAX, 'kappa_kill': KAPPA_KILL,
                       'move_kappa_revision': MOVE_KAPPA_REV, 'share_revision': SHARE_REV, 'kappa_good': KAPPA_GOOD,
                       'move_good': MOVE_GOOD},
        'prompts': {'name': PROMPT_NAME, 'check': PROMPT_CHECK}, 'clip_characters': CLIP,
        'prior_calls': prior_calls, 'planned_calls': planned, 'max_calls': MAX_CALLS, 'plan_limit': PLAN_LIMIT,
        'inputs_sha256': {'frame.jsonl': ec.sha256(p['frame']), 'units-sentence.jsonl': ec.sha256(p['index']),
                          'vectors-sentence.npy': ec.sha256(p['vectors'])},
        'code_sha256': _code_hashes(), 'frozen_at': _now()}
    _write(out, 'freeze.json', record)
    return record


DEVIATIONS = ('deviation-1.json', 'deviation-2.json')


def deviation(out):
    """D-041/D-042 (R313): the latest stored deviation (deviation-2.json over deviation-1.json), if any."""
    for name in reversed(DEVIATIONS):
        path = Path(out) / name
        if path.exists():
            return json.loads(path.read_text(encoding='utf-8'))
    return None


def _frozen(out):
    f = _load(out, 'freeze.json')
    mine = ec.sha256(Path(__file__).resolve())
    dev = deviation(out)
    if mine != f['code_sha256'].get('experiments/moves_inventory.py') and (dev is None or mine != dev['code_sha256']):
        raise SystemExit('refused: this script differs from the freeze and from the latest deviation')
    return f


def _settings(out, logname, p):
    """(cloud_model kwargs, earliest reply time counted) for provider p under the stored deviation."""
    dev = deviation(out)
    if dev and logname.startswith('check-') and p in dev['providers']:
        return {k: v for k, v in dev['providers'][p].items() if k != 'batch'}, dev['at']
    return {}, ''


def batch_size(out, logname, p) -> int:
    """D-042: a provider's part-3 batch from the latest deviation; BATCH otherwise."""
    dev = deviation(out)
    if dev and logname.startswith('check-') and p in dev['providers']:
        return int(dev['providers'][p].get('batch', BATCH))
    return BATCH


# --- part 1 -----------------------------------------------------------------------------------------

def clusters(root, out) -> dict:
    out = Path(out)
    f = _frozen(out)
    if (out / 'clusters.json').exists():
        raise SystemExit('refused: clusters exist')
    t0 = time.time()
    meta = metadata(root)
    X = np.load(_paths(root)['vectors']).astype(np.float32, copy=False)
    if len(X) != len(meta['ids']) or ec.sha256(_paths(root)['vectors']) != f['inputs_sha256']['vectors-sentence.npy']:
        raise SystemExit('refused: vectors differ from the freeze')
    centre(X, meta['doc'])
    rows, labels = {}, {}
    for k in K_GRID:
        runs = [kmeans(X, k, s) for s in KM_SEEDS]
        pairs = [ari(runs[i], runs[j]) for i in range(len(runs)) for j in range(i + 1, len(runs))]
        per_seed = {g: [nmi(r, meta[g] if g != 'document' else meta['doc']) for r in runs]
                    for g in ('document', 'area', 'bin')}
        ref = runs[0]
        docs_per = [int(len(np.unique(meta['doc'][ref == c]))) for c in range(k)]
        rows[k] = {'median_ari': float(np.median(pairs)), 'min_ari': float(np.min(pairs)),
                   'nmi_document': float(np.median(per_seed['document'])),
                   'nmi_area': float(np.median(per_seed['area'])), 'nmi_position': float(np.median(per_seed['bin'])),
                   'cluster_sizes': np.bincount(ref, minlength=k).tolist(), 'documents_per_cluster': docs_per}
        labels[k] = ref
        print(k, {a: round(b, 3) for a, b in rows[k].items() if isinstance(b, float)}, flush=True)
    killed, best = cluster_reading(rows)
    np.savez(out / 'cluster-labels.npz', **{f'k{k}': v for k, v in labels.items()})
    res = {'freeze_sha256': ec.sha256(out / 'freeze.json'), 'rows': {str(k): v for k, v in rows.items()},
           'killed': killed, 'best_k': best, 'seconds': time.time() - t0,
           'peak_rss_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
           'labels_sha256': ec.sha256(out / 'cluster-labels.npz'), 'at': _now()}
    _write(out, 'clusters.json', res)
    return res


# --- calls ------------------------------------------------------------------------------------------

def _log(path):
    if Path(path).exists():
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


LOGS = ('smoke.jsonl', 'names.jsonl', 'check-1.jsonl', 'check-2.jsonl', 'probe-2.jsonl')


def calls_so_far(out) -> int:
    n = 0
    for name in LOGS:
        for r in _log(Path(out) / name):
            n += r.get('event') in ('sent', 'smoke')
    return n


def _batches(items, seed, size=BATCH):
    order = np.random.default_rng(seed).permutation(len(items))
    items = [items[i] for i in order]
    return [items[i:i + size] for i in range(0, len(items), size)]


def run_calls(out, logname, jobs, make_prompt, parse) -> dict:
    """jobs: [(key, provider, batch)]; resumes jobs that have a reply; stops at the cap."""
    from experiments import trial_provider as tp
    path = Path(out) / logname
    sets = {p: _settings(out, logname, p) for p in MODELS}
    done = {(r['key'], r['provider']) for r in _replies(out, logname)}
    state = {'calls': calls_so_far(out), 'failed': 0, 'capped': False}
    models = {p: tp.cloud_model(p, **sets[p][0]) for p in MODELS}
    lock = threading.Lock()
    fh = path.open('a', encoding='utf-8')

    def write(rec):
        with lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fh.flush()

    def job(key, p, batch):
        for attempt in range(1, ATTEMPTS + 1):
            with lock:
                if state['calls'] >= MAX_CALLS:
                    state['capped'] = True
                    return
                state['calls'] += 1
            write({'event': 'sent', 'key': key, 'provider': p, 'attempt': attempt, 'at': _now()})
            try:
                reply = models[p](make_prompt(batch), temperature=0)
            except tp.TrialProviderError as exc:
                write({'event': 'error', 'key': key, 'provider': p, 'error': str(exc)})
                if not exc.retryable or attempt == ATTEMPTS:
                    with lock:
                        state['failed'] += 1
                    return
                time.sleep(BACKOFF * attempt)
                continue
            got = parse(reply, len(batch))
            if all(g is None for g in got) and attempt < ATTEMPTS:
                write({'event': 'unparsed', 'key': key, 'provider': p, 'reply': reply})
                continue
            write({'event': 'reply', 'key': key, 'provider': p, 'model': models[p].model_id, 'at': _now(),
                   'ids': [it['sentence_id'] for it in batch], 'reply': reply, 'labels': got})
            return

    todo = [j for j in jobs if (j[0], j[1]) not in done]
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(lambda a: job(*a), todo))
    fh.close()
    if state['capped']:
        print('stopped at the call cap', flush=True)
    return {'calls_total': calls_so_far(out), 'failed_jobs': state['failed'], 'capped': state['capped'],
            'jobs': len(jobs), 'replied': len({(r['key'], r['provider']) for r in _replies(out, logname)})}


def _replies(out, logname):
    """Replies that count: under a deviation, a provider's replies before its time are history, not used."""
    since = {}
    for r in _log(Path(out) / logname):
        if r.get('event') == 'reply':
            p = r['provider']
            if p not in since:
                since[p] = _settings(out, logname, p)[1]
            if r.get('at', '') >= since[p]:
                yield r


def read_labels(out, logname) -> dict:
    """{(key prefix, provider, sentence_id): label} from replies; key prefix 'main' or 'reread'."""
    got = {}
    for r in _replies(out, logname):
        if True:
            kind = r['key'].split(':')[0]
            for sid, lab in zip(r['ids'], r['labels']):
                got[(kind, r['provider'], sid)] = lab
    return got


def _jobs(items, seed, kinds, out=None, logname=''):
    """Same shuffled order for every provider; a provider with a D-042 batch gets keys '{kind}:b{size}-{n}'."""
    jobs = []
    for kind, providers, its, s in kinds:
        for p in providers:
            size = batch_size(out, logname, p) if out is not None else BATCH
            tag = '' if size == BATCH else f'b{size}-'
            for b, batch in enumerate(_batches(its, s, size)):
                jobs.append((f'{kind}:{tag}{b}', p, batch))
    return jobs


# --- part 2 -----------------------------------------------------------------------------------------

_STOP = set('a an the to of for and or in on at by with is are be this that it its as from into what which how why '
            'reader readers sentence text'.split())


def _phrase_norm(p):
    return ' '.join(re.sub(r'[^a-z ]+', ' ', p.lower()).split())


def name(root, out, seal=False) -> dict:
    out = Path(out)
    f = _frozen(out)
    if seal:
        if (out / 'inventory_freeze.json').exists():
            raise SystemExit('refused: inventory already sealed')
        inv = _load(out, 'inventory.json')
        if len(inv['moves']) > 8 or any(m['name'] == OTHER for m in inv['moves']):
            raise SystemExit('refused: at most eight moves besides other')
        rec = {'inventory_sha256': ec.sha256(out / 'inventory.json'), 'at': _now(),
               'rendered': render_inventory(inv)}
        _write(out, 'inventory_freeze.json', rec)
        return rec
    cl = _load(out, 'clusters.json')
    ids = f['draws']['1']
    texts = texts_of(root, set(ids))
    items = [texts[i] for i in ids]
    jobs = _jobs(items, ORDER_SEED, [('main', MODELS, items, ORDER_SEED)])
    calls = run_calls(out, 'names.jsonl', jobs, lambda b: prompt_for(PROMPT_NAME, b), parse_phrases)
    got = read_labels(out, 'names.jsonl')
    meta = metadata(root)
    pos = {s: i for i, s in enumerate(meta['ids'])}
    lab = np.load(out / 'cluster-labels.npz')[f'k{cl["best_k"]}']
    summary = {}
    for c in range(cl['best_k']):
        mine = [i for i in ids if lab[pos[i]] == c]
        phrases = [got.get(('main', p, i)) for i in mine for p in MODELS]
        phrases = [_phrase_norm(x) for x in phrases if x]
        words = Counter(w for x in phrases for w in set(x.split()) if w not in _STOP)
        summary[c] = {'size': int((lab == c).sum()), 'drawn': len(mine),
                      'documents': int(len(np.unique(meta['doc'][lab == c]))),
                      'areas': dict(Counter(meta['area'][lab == c].tolist())),
                      'top_phrases': Counter(phrases).most_common(15), 'top_words': words.most_common(25)}
    unanswered = {p: sum(got.get(('main', p, i)) is None for i in ids) for p in MODELS}
    res = {'calls': calls, 'unanswered': unanswered, 'best_k': cl['best_k'], 'clusters': summary, 'at': _now()}
    _write(out, 'phrases.json', res)
    return res


# --- part 3 -----------------------------------------------------------------------------------------

def _inventory(out, revision):
    inv_name, seal_name = ('inventory-2.json', 'inventory2_freeze.json') if revision else \
        ('inventory.json', 'inventory_freeze.json')
    if not (Path(out) / seal_name).exists():
        raise SystemExit(f'refused: {inv_name} is not sealed')
    if ec.sha256(Path(out) / inv_name) != _load(out, seal_name)['inventory_sha256']:
        raise SystemExit(f'refused: {inv_name} differs from its seal')
    return _load(out, inv_name)


def seal_revision(out) -> dict:
    out = Path(out)
    first = _load(out, 'results-1.json')
    if not first['verdict']['revision_due']:
        raise SystemExit('refused: the revision condition does not hold')
    if (out / 'inventory2_freeze.json').exists():
        raise SystemExit('refused: revision already sealed')
    old, new = _inventory(out, False), _load(out, 'inventory-2.json')
    cond = set(first['verdict']['revision_moves'])
    merged = new.get('revision', {}).get('merged_into', {})
    before = {m['name']: m for m in old['moves']}
    for m in new['moves']:
        if m['name'] not in before or (m['name'] not in merged.values() and m != before[m['name']]):
            raise SystemExit(f'refused: move {m["name"]} is new or changed outside a merge')
    if {m['name'] for m in old['moves']} - {m['name'] for m in new['moves']} != cond:
        raise SystemExit('refused: exactly the moves meeting the condition must be merged or dropped')
    rec = {'inventory_sha256': ec.sha256(out / 'inventory-2.json'), 'at': _now(), 'rendered': render_inventory(new)}
    _write(out, 'inventory2_freeze.json', rec)
    return rec


def _probe(out, logname, jobs, step, rendered, names, texts) -> dict:
    """D-042 probe: 'batch' = up to 2 calls on MiniMax's first batch-5 main job (replies kept in the check log);
    'single' = 1 diagnostic call on one sentence, logged to probe-2.jsonl and never used as a label."""
    global ATTEMPTS
    job = next(j for j in jobs if j[1] == 'minimax' and j[0].startswith('main:b'))
    if step == 'single':
        job, logname = ('probe:b1-0', 'minimax', job[2][:1]), 'probe-2.jsonl'
    keep, ATTEMPTS = ATTEMPTS, (2 if step == 'batch' else 1)
    try:
        res = run_calls(out, logname, [job], lambda b: prompt_for(PROMPT_CHECK, b, rendered),
                        lambda r, k: parse_moves(r, k, names))
    finally:
        ATTEMPTS = keep
    res['job'] = job[0]
    return res


def check(root, out, revision=False, probe=None) -> dict:
    out = Path(out)
    f = _frozen(out)
    n = '2' if revision else '1'
    if (out / f'results-{n}.json').exists():
        raise SystemExit(f'refused: results-{n}.json exists; one reading only')
    if revision and not _load(out, 'results-1.json')['verdict']['revision_due']:
        raise SystemExit('refused: no revision is due')
    inv = _inventory(out, revision)
    names = [m['name'] for m in inv['moves']]
    labels = names + [OTHER]
    rendered = render_inventory(inv)
    draw = '3' if revision else '2'
    ids, rr = f['draws'][draw], f['reread'][draw]
    texts = texts_of(root, set(ids))
    items = [texts[i] for i in ids]
    re_items = [texts[i] for i in rr]
    seed = ORDER_SEED + (20 if revision else 10)
    logname = f'check-{n}.jsonl'
    jobs = _jobs(items, seed, [('main', MODELS, items, seed), ('reread', ('minimax',), re_items, seed + 1)],
                 out, logname)
    if probe:
        return _probe(out, logname, jobs, probe, rendered, names, texts)
    calls = run_calls(out, logname, jobs, lambda b: prompt_for(PROMPT_CHECK, b, rendered),
                      lambda r, k: parse_moves(r, k, names))
    got = read_labels(out, logname)
    cl = _load(out, 'clusters.json')
    meta = metadata(root)
    pos = {s: i for i, s in enumerate(meta['ids'])}
    lab = np.load(out / 'cluster-labels.npz')[f'k{cl["best_k"]}']
    a = {i: got.get(('main', 'minimax', i)) for i in ids}
    b = {i: got.get(('main', 'deepseek', i)) for i in ids}
    r = {i: got.get(('reread', 'minimax', i)) for i in rr}
    both = [i for i in ids if a[i] is not None and b[i] is not None]
    doc = [meta['doc'][pos[i]] for i in both]
    main = agreement([a[i] for i in both], [b[i] for i in both], doc, labels)
    rboth = [i for i in rr if a[i] is not None and r[i] is not None]
    reread = agreement([a[i] for i in rboth], [r[i] for i in rboth], [meta['doc'][pos[i]] for i in rboth], labels)
    cboth = [i for i in rr if a[i] is not None and b[i] is not None]
    cross = agreement([a[i] for i in cboth], [b[i] for i in cboth], [meta['doc'][pos[i]] for i in cboth], labels)
    agreed = [i for i in both if a[i] == b[i]]
    ad = [meta['doc'][pos[i]] for i in agreed]
    mv = [a[i] for i in agreed]
    nmis = {'cluster_best_k': nmi_with_ci(mv, [int(lab[pos[i]]) for i in agreed], ad),
            'document': nmi_with_ci(mv, ad, ad),
            'area': nmi_with_ci(mv, [meta['area'][pos[i]] for i in agreed], ad),
            'position': nmi_with_ci(mv, [int(meta['bin'][pos[i]]) for i in agreed], ad)}
    v = verdict(main['kappa'], {m: main['per_move'][m]['kappa'] for m in names}, main['share_a'], main['share_b'],
                reread['kappa_ci'][1], cross['kappa'], names, revision)
    res = {'freeze_sha256': ec.sha256(out / 'freeze.json'), 'draw': draw, 'inventory_moves': names,
           'calls': calls, 'unanswered': {'minimax': sum(x is None for x in a.values()),
                                          'deepseek': sum(x is None for x in b.values()),
                                          'minimax_reread': sum(x is None for x in r.values())},
           'both_answered': len(both), 'agreed': len(agreed), 'raw_agreement': len(agreed) / len(both) if both else None,
           'between_models': main, 'reread_minimax': reread, 'cross_on_reread': cross, 'nmi_agreed_move': nmis,
           'verdict': v, 'peak_rss_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 'at': _now()}
    if calls['capped']:
        res['verdict']['note'] = 'call cap reached before every job replied'
    _write(out, f'results-{n}.json', res)
    return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    s = {c: sub.add_parser(c) for c in ('freeze', 'clusters', 'name', 'check')}
    s['freeze'].add_argument('--prior-calls', type=int, required=True, help='smoke calls made before the freeze')
    s['name'].add_argument('--seal', action='store_true', help='store inventory.json\'s hash; no call')
    s['check'].add_argument('--revision', action='store_true', help='the one revision, on draw 3')
    s['check'].add_argument('--seal', action='store_true', help='with --revision: store inventory-2.json\'s hash')
    s['check'].add_argument('--probe', choices=('batch', 'single'), help='D-042 probe; see _probe')
    for c in s.values():
        c.add_argument('--root', required=True)
        c.add_argument('--out', required=True)
    a = p.parse_args(argv)
    if a.cmd == 'freeze':
        got = freeze(a.root, a.out, a.prior_calls)
        print(json.dumps({'freeze_sha256': ec.sha256(Path(a.out) / 'freeze.json'), 'frozen_at': got['frozen_at'],
                          'planned_calls': got['planned_calls'], 'draws': got['draw_summary']}))
    elif a.cmd == 'clusters':
        got = clusters(a.root, a.out)
        print(json.dumps({'killed': got['killed'], 'best_k': got['best_k'], 'seconds': round(got['seconds'])}))
    elif a.cmd == 'name':
        got = name(a.root, a.out, a.seal)
        print(json.dumps({k: v for k, v in got.items() if k in ('calls', 'unanswered', 'inventory_sha256')}))
    else:
        if a.seal:
            if not a.revision:
                p.error('--seal goes with --revision')
            got = seal_revision(a.out)
            print(json.dumps({'inventory_sha256': got['inventory_sha256']}))
        else:
            got = check(a.root, a.out, a.revision, a.probe)
            if a.probe:
                print(json.dumps(got))
                return 0
            print(json.dumps({'calls': got['calls'], 'kappa': got['between_models']['kappa'],
                              'verdict': got['verdict']}, default=float))
    return 0


if __name__ == '__main__':
    sys.exit(main())
