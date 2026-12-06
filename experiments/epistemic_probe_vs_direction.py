"""EP-45: probe against direction on the stored version-3 vectors (D-035 item 3). One-shot; LLM-built labels, not expert.

Per dimension, about 600 version-3 sentences, drawn by a seeded rule that sees the word list but never a score or a vector,
are read by the two D-019 trial models (MiniMax-M3, deepseek-v4-flash) with one fixed plain-words question. On the
sentences both label alike, documents held out: AUC of (a) the word-list score M, (b) the stored direction score (ep17
headline direction, length-bounded pairs, the projection step the gate used), (c) a ridge probe on the full stored vectors
(``epistemic_support.full_probe``: grouped folds, penalty chosen in inner document folds), (d) the same probe with M added.
Kill rule (frozen in ``RULES``): gain_direction = AUC(b) - AUC(a) under 0.05 stops direction work for that dimension.

Callers, its own command line (unwired by design; experiment code, D-035 item 5: no hardening)::

    python -m experiments.epistemic_probe_vs_direction freeze --root ROOT --out OUT --prior-calls N
    OMP_NUM_THREADS=2 python -m experiments.epistemic_probe_vs_direction run --root ROOT --out OUT

``OUT`` is private (``epistemic-dims/probe-r313``): sample, prompts with sentences, replies and results stay there.
Memory: sentence texts are streamed; only the sampled rows' vectors are read from the memory-mapped store.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

from experiments import epistemic_anchor as ea
from experiments import epistemic_corpus as ec

HERE = Path(__file__).resolve().parent
FRAME, GENERAL, PRESCRIPTIVE, HEDGED = ('attribution_frame', 'general_particular', 'prescriptive_descriptive',
                                        'hedged_asserted')
DIMENSIONS = (GENERAL, FRAME, PRESCRIPTIVE, HEDGED)  # the two G-01 detectors first (D-030 item 1); then ep21's judged
MODELS = ('minimax', 'deepseek')
SEED, PER_STRATUM, SHARE, BATCH = 4513, 300, 0.05, 5
MAX_CALLS, ATTEMPTS, BACKOFF = 3000, 3, 2.0
KILL, LEAST_CLASS, DRAWS, BOOT_SEED = 0.05, 60, 2000, 4514
PROMPT_VERSION = 1
DEFINE = {
    GENERAL: ('Is the sentence general?',
              'yes: it states what holds for a kind of thing, or as a rule (for things of a kind, usually, whenever). '
              'no: it is about one particular occasion, one particular thing, person or event.'),
    FRAME: ('Does the sentence present its statement as coming from a source?',
            'yes: the statement is attributed to someone or something other than the writer speaking now (a person, a '
            'study, a document, an organisation, people in general). no: the writer states it in their own voice, or it '
            'is a title, a heading or a list entry.'),
    PRESCRIPTIVE: ('Does the sentence say what ought to be done?',
                   'yes: it prescribes, requires, recommends or forbids an action or a state (what must, should or '
                   'ought to happen). no: it describes what is, was or will be, without saying what ought to be.'),
    HEDGED: ('Is the statement of the sentence hedged?',
             'yes: the writer signals uncertainty or limits their commitment (perhaps, may, seems, likely, suggests). '
             'no: it is asserted plainly, without such a signal, or there is no statement.'),
}
_PROMPT = '''You read sentences from documents. For each numbered sentence, answer one question.

Question: {question}
{define}
unsure: you cannot tell.

Reply with one line per sentence, in the form "<number>: yes", "<number>: no" or "<number>: unsure", and nothing else.

{items}'''
RULES = {
    'sample': f'per dimension, kept version-3 sentences (first occurrence of the text) in two strata: word-list hit (a '
              f'lexicon-6 match of either pole family of the dimension) and no hit; {PER_STRATUM} per stratum, seeded '
              f'(seed {SEED} plus 10 x dimension number plus stratum), epistemic_critic.draw with no document above '
              f'{SHARE:.0%} of the stratum; if that cannot fill it, one seeded permutation without the cap. No score, '
              'direction or vector is read. Weight of a sentence = stratum population / stratum sample size',
    'labels': f'each sentence read by both models, one prompt per dimension, {BATCH} sentences of one dimension per call, '
              f'order shuffled with seed {SEED}; at most {MAX_CALLS} calls, {ATTEMPTS} attempts per call. Positive = both '
              'yes; negative = both no; others are dropped from the headline and counted. The headline is repeated with '
              'each model\'s yes/no alone. Agreement raw and Cohen kappa over sentences both answered',
    'scores': '(a) word-list score M = (H - L) / (H + L + 1) of lexicon 6 (epistemic_dims.axes_of); (b) stored direction '
              'score: projection of the stored version-3 sentence vector on the ep17 headline direction (length-bounded '
              'pairs), epistemic_projection.project_sentence_direction with the ep30 encoding hashes; (c) '
              'epistemic_support.full_probe on the full stored vectors, documents held out (10 grouped folds, penalty '
              'chosen in 5 inner document folds); (d) the same with (a) as a baseline column. Pair sentences found in '
              'the sample (exact text of a pole of an ep17 pair) are dropped and counted',
    'auc': 'weighted Mann-Whitney AUC (ties 0.5), sampling weights; unweighted beside it; and on the no-hit stratum alone',
    'reading': f'gain_direction = AUC(b) - AUC(a), gain_probe = AUC(c) - AUC(a), 95 % document bootstrap ({DRAWS} draws, '
               f'seed {BOOT_SEED}; held-out scores fixed). Fewer than {LEAST_CLASS} labelled sentences in either class: not '
               f'decided. Gain under {KILL}: stop direction work. Interval low end at least {KILL}: keep. Otherwise: under '
               f'{KILL} not excluded, with the side of the point',
}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


PROMPTS_SHA256 = _sha(json.dumps([_PROMPT, DEFINE], sort_keys=True))


# --- arithmetic (tested) ----------------------------------------------------------------------------

def auc(score, y, w=None) -> float:
    """Weighted Mann-Whitney AUC of ``score`` for ``y`` (ties count a half)."""
    score, y = np.asarray(score, float), np.asarray(y, bool)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    order = np.argsort(score, kind='stable')
    s, yy, ww = score[order], y[order], w[order]
    total, below_neg = 0.0, 0.0
    i = 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            j += 1
        pos, neg = ww[i:j][yy[i:j]].sum(), ww[i:j][~yy[i:j]].sum()
        total += pos * (below_neg + 0.5 * neg)
        below_neg += neg
        i = j
    return float(total / (w[y].sum() * w[~y].sum()))


def gains(scores: dict, y, w, doc, draws=DRAWS, seed=BOOT_SEED) -> dict:
    """{name: auc, gain over ``word_list``, 95 % document-bootstrap interval of the gain}; word_list itself: auc and ci."""
    y, w, doc = np.asarray(y, bool), np.asarray(w, float), np.asarray(doc)
    docs = np.unique(doc)
    idx = [np.flatnonzero(doc == d) for d in docs]
    rng = np.random.default_rng(seed)
    boot = {k: [] for k in scores}
    for _ in range(draws):
        rows = np.concatenate([idx[k] for k in rng.integers(0, len(docs), len(docs))])
        if y[rows].all() or not y[rows].any():
            continue
        for k, s in scores.items():
            boot[k].append(auc(np.asarray(s)[rows], y[rows], w[rows]))
    base = np.array(boot['word_list'])
    out = {'word_list': {'auc': auc(scores['word_list'], y, w),
                         'ci': [float(x) for x in np.percentile(base, [2.5, 97.5])]}}
    for k, s in scores.items():
        if k == 'word_list':
            continue
        a = auc(s, y, w)
        diff = np.array(boot[k]) - base
        out[k] = {'auc': a, 'ci_auc': [float(x) for x in np.percentile(boot[k], [2.5, 97.5])],
                  'gain': a - out['word_list']['auc'], 'ci': [float(x) for x in np.percentile(diff, [2.5, 97.5])]}
    return out


def reading(gain, ci, positives, negatives) -> str:
    if min(positives, negatives) < LEAST_CLASS:
        return 'not decided'
    if gain < KILL:
        return 'stop direction work'
    if ci[0] >= KILL:
        return 'keep'
    return f'under {KILL} not excluded (point {"above" if gain >= KILL else "below"} {KILL})'


def document_folds(doc):
    """The outer split of the probe: ``epistemic_anchor.folds``, whole documents held out."""
    return ea.folds(np.asarray(doc), ea.FOLDS, ea.SEED)


def draw(doc, hit, per_stratum=PER_STRATUM, share=SHARE, seed=SEED):
    """(rows, stratum (True = hit), weight, how) from the word-list hit and the document only."""
    from experiments import epistemic_critic as critic
    doc, hit = np.asarray(doc), np.asarray(hit, bool)
    rows, strata, weights, how = [], [], [], {}
    for k, s in enumerate((True, False)):
        pool = np.flatnonzero(hit == s)
        name = 'hit' if s else 'no hit'
        if len(pool) <= per_stratum:
            got, how[name] = pool, 'all'
        else:
            try:
                got, how[name] = critic.draw(pool, doc[pool], per_stratum, share, seed + k), 'capped'
            except SystemExit:
                got = np.sort(pool[np.random.default_rng(seed + k).permutation(len(pool))[:per_stratum]])
                how[name] = 'uncapped'
        rows.append(got)
        strata.append(np.full(len(got), s))
        weights.append(np.full(len(got), len(pool) / max(len(got), 1)))
    return np.concatenate(rows), np.concatenate(strata), np.concatenate(weights), how


_LINE = re.compile(r'^\s*(\d+)\s*[:.)\-]\s*\**\s*(yes|no|unsure)\b', re.I | re.M)


def parse_batch(reply: str, n: int) -> list:
    """Answers 1..n; a number answered twice, or not at all, is None."""
    found = {}
    for num, ans in _LINE.findall(reply):
        found.setdefault(int(num), []).append(ans.lower())
    return [found[i][0] if len(found.get(i, ())) == 1 else None for i in range(1, n + 1)]


def kappa(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    po = float((a == b).mean())
    pe = sum(float((a == x).mean() * (b == x).mean()) for x in ('yes', 'no', 'unsure'))
    return (po - pe) / (1 - pe) if pe < 1 else float('nan')


# --- freeze -----------------------------------------------------------------------------------------

def _numbers(root):
    from experiments import epistemic_dims as dims
    units = Path(root) / 'epistemic-corpus-v3' / 'units'
    nums = dims.load_numbers(units, (dims.LEXICON,))
    axes = dims.axes_of(nums, dims.LEXICON)
    keep = nums['keep']
    return {'kept_rows': np.flatnonzero(keep), 'doc': nums['doc'][keep],
            'm': {d: axes[d]['m'] for d in DIMENSIONS}, 'hit': {d: axes[d]['marked'] for d in DIMENSIONS},
            'units_file': units / f'units-{dims.UNIT}.jsonl', 'dims': dims}


def _inputs(root) -> dict:
    e, c = Path(root) / 'epistemic-dims', Path(root) / 'epistemic-corpus-v3'
    return {n: ec.sha256(p) for n, p in {
        'frame.jsonl': c / 'frame.jsonl', 'units-sentence.jsonl': c / 'units' / 'units-sentence.jsonl',
        'vectors-sentence.npy': e / 'v3-vectors' / 'vectors-sentence.npy', 'ep17 pair-vectors.npy': e / 'ep17' / 'pair-vectors.npy',
        'ep30 freeze.json': e / 'ep30' / 'freeze.json'}.items()}


def _code() -> dict:
    return {p.name: ec.sha256(p) for p in (Path(__file__).resolve(), HERE / 'epistemic_support.py', HERE / 'epistemic_dims.py',
                                           HERE / 'epistemic_markers.py', HERE / 'epistemic_run_v3.py',
                                           HERE / 'epistemic_projection.py', HERE / 'data' / 'epistemic_lexicons.json')}


def freeze(root, out, prior_calls: int) -> dict:
    out = Path(out)
    if (out / 'freeze.json').exists() or (out / 'labels.jsonl').exists():
        raise SystemExit('refused: a freeze or labels exist; one freeze only')
    out.mkdir(parents=True, exist_ok=True)
    n = _numbers(root)
    items, sample = [], {}
    for k, d in enumerate(DIMENSIONS):
        rows, stratum, weight, how = draw(n['doc'], n['hit'][d], seed=SEED + 10 * k)
        sample[d] = {'population': {'hit': int(n['hit'][d].sum()), 'no hit': int((~n['hit'][d]).sum())},
                     'drawn': {'hit': int(stratum.sum()), 'no hit': int((~stratum).sum())}, 'how': how,
                     'weights': {'hit': float(weight[stratum][0]), 'no hit': float(weight[~stratum][0])},
                     'documents': int(len(np.unique(n['doc'][rows]))),
                     'largest_per_document': int(np.bincount(n['doc'][rows]).max())}
        items += [{'dimension': d, 'pos': int(p), 'row': int(n['kept_rows'][p]), 'doc': int(n['doc'][p]),
                   'hit': bool(s), 'weight': float(w)} for p, s, w in zip(rows, stratum, weight)]
    want = {it['row'] for it in items}
    texts = {i: u['text'] for i, u in enumerate(ec.read_jsonl(n['units_file'])) if i in want}
    for it in items:
        it['sentence'] = texts[it['row']]
    order = np.random.default_rng(SEED).permutation(len(items))
    items = [{'item': f'i{k:04d}', **items[j]} for k, j in enumerate(order)]
    with (out / 'sample.jsonl').open('w', encoding='utf-8') as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + '\n')
    batches = make_batches(items)
    record = {'sample_sha256': ec.sha256(out / 'sample.jsonl'), 'sample': sample, 'kept': int(len(n['kept_rows'])),
              'dimensions': list(DIMENSIONS), 'prompt': _PROMPT, 'define': DEFINE, 'prompt_version': PROMPT_VERSION,
              'prompts_sha256': PROMPTS_SHA256, 'models': MODELS, 'temperature': 0, 'batch': BATCH,
              'batches': len(batches), 'planned_calls': len(batches) * len(MODELS), 'max_calls': MAX_CALLS,
              'attempts': ATTEMPTS, 'prior_calls': prior_calls, 'rules': RULES, 'seed': SEED, 'inputs': _inputs(root),
              'code_sha256': _code(), 'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    (out / 'freeze.json').write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding='utf-8')
    return record


def make_batches(items) -> list[list[dict]]:
    """Items in sample order, grouped per dimension into calls of ``BATCH``."""
    out = []
    for d in DIMENSIONS:
        mine = [it for it in items if it['dimension'] == d]
        out += [mine[i:i + BATCH] for i in range(0, len(mine), BATCH)]
    return out


def prompt(batch) -> str:
    q, define = DEFINE[batch[0]['dimension']]
    return _PROMPT.format(question=q, define=define,
                          items='\n'.join(f'{k}. {it["sentence"]}' for k, it in enumerate(batch, 1)))


# --- run --------------------------------------------------------------------------------------------

def _log(path):
    if Path(path).exists():
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def label(out, frozen, items) -> dict:
    from experiments import trial_provider as tp
    path = Path(out) / 'labels.jsonl'
    done = {(r['batch'], r['provider']) for r in _log(path) if r.get('event') == 'reply'}
    calls = frozen['prior_calls'] + sum(r.get('event') == 'sent' for r in _log(path))
    models = {p: tp.cloud_model(p) for p in MODELS}
    failed = 0
    with path.open('a', encoding='utf-8') as fh:
        for b, batch in enumerate(make_batches(items)):
            for p, model in models.items():
                if (b, p) in done:
                    continue
                for attempt in range(1, ATTEMPTS + 1):
                    if calls >= MAX_CALLS:
                        raise SystemExit('stopped at the call cap')
                    calls += 1
                    fh.write(json.dumps({'event': 'sent', 'batch': b, 'provider': p, 'attempt': attempt}) + '\n')
                    try:
                        reply = model(prompt(batch), temperature=0)
                    except tp.TrialProviderError as exc:
                        fh.write(json.dumps({'event': 'error', 'batch': b, 'provider': p, 'error': str(exc)}) + '\n')
                        fh.flush()
                        if not exc.retryable or attempt == ATTEMPTS:
                            failed += 1
                            break
                        time.sleep(BACKOFF * attempt)
                        continue
                    fh.write(json.dumps({'event': 'reply', 'batch': b, 'provider': p, 'model': model.model_id,
                                         'items': [it['item'] for it in batch], 'reply': reply,
                                         'labels': parse_batch(reply, len(batch))}, ensure_ascii=False) + '\n')
                    fh.flush()
                    break
    return {'calls': calls, 'failed_batches': failed}


def read_labels(out) -> dict:
    got = {}
    for r in _log(Path(out) / 'labels.jsonl'):
        if r.get('event') == 'reply':
            for item, lab in zip(r['items'], r['labels']):
                got[(item, r['provider'])] = lab
    return got


def stored_scores(root, rows) -> dict:
    """Direction scores of the given sentence rows, read from the memory-mapped store (only those rows)."""
    from experiments import epistemic_dims as dims
    from experiments import epistemic_projection as pj
    from experiments import epistemic_run_v3 as rv
    e = Path(root) / 'epistemic-dims'
    f30 = json.loads((e / 'ep30' / 'freeze.json').read_text())
    store = np.load(e / 'v3-vectors' / f'vectors-{dims.UNIT}.npy', mmap_mode='r')
    X = np.asarray(store[np.asarray(rows)])
    enc = rv.encoding(f30['vector_marks'][dims.UNIT]['model_sha256'], store.shape[1], str(store.dtype))
    denc = rv.encoding(f30['pair_vectors_model'], store.shape[1], str(store.dtype))
    dirs = rv.directions(e / 'ep17', {'length': True}, list(DIMENSIONS))
    return X, {d: pj.project_sentence_direction(X, v, unit_kind=dims.UNIT, encoding=enc, direction_encoding=denc)
               .astype(float) for d, v in dirs.items()}


def pair_texts(dimension) -> set:
    from experiments import epistemic_dims as dims
    norm = lambda t: ' '.join(t.split())  # noqa: E731
    return {norm(r[k]) for r in dims.pair_rows('ep17', length=True)[dimension] for k in ('pole_high', 'pole_low')}


def evaluate(items, y, X, direction, m, doc, w, hit) -> dict:
    """Figures on one label set: AUCs, gains with intervals, the reading, no-hit AUCs."""
    from experiments import epistemic_support as su
    probe, chosen = su.full_probe(X, y, doc)
    probe_m, chosen_m = su.full_probe(X, y, doc, base=m)
    scores = {'word_list': m, 'direction': direction, 'probe': probe, 'probe_plus_word_list': probe_m}
    g = gains(scores, y, w, doc)
    pos, neg = int(y.sum()), int((~y).sum())
    free = ~hit
    no_hit = {k: (auc(s[free], y[free]) if y[free].any() and not y[free].all() else None) for k, s in scores.items()}
    return {'positives': pos, 'negatives': neg, 'documents': int(len(np.unique(doc))), 'weighted': g,
            'unweighted': {k: auc(s, y) for k, s in scores.items()},
            'no_hit': no_hit | {'positives': int(y[free].sum()), 'negatives': int((~y[free]).sum())},
            'penalties': {'probe': chosen, 'probe_plus_word_list': chosen_m},
            'reading': reading(g['direction']['gain'], g['direction']['ci'], pos, neg)}


def run(root, out) -> dict:
    out = Path(out)
    frozen = json.loads((out / 'freeze.json').read_text())
    if ec.sha256(out / 'sample.jsonl') != frozen['sample_sha256'] or frozen['prompts_sha256'] != PROMPTS_SHA256:
        raise SystemExit('refused: sample or prompts differ from the freeze')
    items = list(ec.read_jsonl(out / 'sample.jsonl'))
    calls = label(out, frozen, items)
    got = read_labels(out)
    n = _numbers(root)
    result = {'freeze_sha256': ec.sha256(out / 'freeze.json'), 'calls': calls, 'dimensions': {}}
    for d in DIMENSIONS:
        mine = sorted((it for it in items if it['dimension'] == d), key=lambda it: it['row'])
        pairs = pair_texts(d)
        in_pairs = [' '.join(it['sentence'].split()) in pairs for it in mine]
        mine = [it for it, p in zip(mine, in_pairs) if not p]
        a = [got.get((it['item'], MODELS[0])) for it in mine]
        b = [got.get((it['item'], MODELS[1])) for it in mine]
        both = [i for i in range(len(mine)) if a[i] in ('yes', 'no', 'unsure') and b[i] in ('yes', 'no', 'unsure')]
        row = {'sampled': len(in_pairs), 'pair_sentences_dropped': int(sum(in_pairs)),
               'answers': {p: {x: [a, b][k].count(x) for x in ('yes', 'no', 'unsure', None)}
                           for k, p in enumerate(MODELS)},
               'both_answered': len(both),
               'raw_agreement': float(np.mean([a[i] == b[i] for i in both])) if both else None,
               'kappa': kappa([a[i] for i in both], [b[i] for i in both]) if both else None}
        X, direction = stored_scores(root, [it['row'] for it in mine])
        pos = np.array([it['pos'] for it in mine])
        m = n['m'][d][pos]
        doc, w = np.array([it['doc'] for it in mine]), np.array([it['weight'] for it in mine])
        hit = np.array([it['hit'] for it in mine])
        sets = {'agreed': [i for i in range(len(mine)) if a[i] in ('yes', 'no') and a[i] == b[i]],
                MODELS[0]: [i for i in range(len(mine)) if a[i] in ('yes', 'no')],
                MODELS[1]: [i for i in range(len(mine)) if b[i] in ('yes', 'no')]}
        row['disagreements_dropped'] = len(both) - len(sets['agreed']) if both else None
        lab = {'agreed': a, MODELS[0]: a, MODELS[1]: b}
        for name, idx in sets.items():
            idx = np.array(idx)
            y = np.array([lab[name][i] == 'yes' for i in idx])
            row[name] = evaluate(None, y, X[idx], direction[d][idx], m[idx], doc[idx], w[idx], hit[idx]) \
                if y.any() and not y.all() else {'positives': int(y.sum()), 'negatives': int((~y).sum()),
                                                 'reading': 'not decided'}
            print(d, name, row[name].get('reading'), flush=True)
        result['dimensions'][d] = row
    result = json.loads(json.dumps(result, default=float))
    (out / 'results.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('freeze')
    f.add_argument('--prior-calls', type=int, required=True, help='smoke calls made before the freeze')
    r = sub.add_parser('run')
    for s in (f, r):
        s.add_argument('--root', required=True)
        s.add_argument('--out', required=True)
    a = p.parse_args(argv)
    if a.cmd == 'freeze':
        got = freeze(a.root, a.out, a.prior_calls)
        print(json.dumps({'freeze_sha256': ec.sha256(Path(a.out) / 'freeze.json'), 'sample': got['sample'],
                          'planned_calls': got['planned_calls']}))
    else:
        got = run(a.root, a.out)
        print(json.dumps({d: {k: v.get('reading') for k, v in r.items() if isinstance(v, dict) and 'reading' in v}
                          for d, r in got['dimensions'].items()}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
