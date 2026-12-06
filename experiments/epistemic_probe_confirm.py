"""EP-48: probe confirmation on fresh sentences without a word-list hit (D-036 item 1). One-shot; LLM-built labels.

Per dimension (general, frame, prescriptive, hedged), a seeded draw of version-3 sentences with no lexicon-6 hit for the
dimension, outside EP-45's sample for it and not a contrast-pair sentence (600 for general, 1,200 for each other, at most
5 % per document; the draw reads the word list and the document only, never a vector or a score). The two D-019 trial
models read them with EP-45's frozen prompt version 1. The probe of EP-45 (``epistemic_support`` ridge, penalty chosen in
inner document folds) is trained on EP-45's stored agreed labels only, the test sentence's document held out (EP-45's
document folds), and read on the fresh sentences only. The rule of the row is ``RULE`` (``reading``).

Callers, its own command line (unwired by design, row EP-48; D-035 item 5: no hardening)::

    python -m experiments.epistemic_probe_confirm freeze --root ROOT --out OUT --prior-calls N
    OMP_NUM_THREADS=2 python -m experiments.epistemic_probe_confirm run --root ROOT --out OUT

``OUT`` is private (``epistemic-dims/probe-confirm-r313``). Memory: unit texts are streamed; only the vectors of EP-45's
labelled sentences and of the fresh draw are read from the memory-mapped store.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import resource
import sys
import threading
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import epistemic_probe_vs_direction as pv

HERE = Path(__file__).resolve().parent
DIMENSIONS, MODELS = pv.DIMENSIONS, pv.MODELS
SIZE = {pv.GENERAL: 600, pv.FRAME: 1200, pv.PRESCRIPTIVE: 1200, pv.HEDGED: 1200}
SEED, SHARE, WORKERS, MAX_CALLS = 4813, 0.05, 4, 3000
LEAST_POS, AUC_MIN, AUC_LOW, GAIN_MIN, RIVAL_MIN, FAIL_AUC = 60, 0.80, 0.70, 0.05, 0.65, 0.70
RIVALS = ('document', 'length', 'past tense', 'negation', 'first person', 'quotation marks', 'determiner share',
          'modal word')
EP45 = 'epistemic-dims/probe-r313'
RULE = {
    'draw': f'per dimension: kept version-3 sentences with no lexicon-6 hit for the dimension, not in EP-45\'s sample for '
            f'that dimension, not a pole text of an ep17 length-bounded headline pair of it; epistemic_critic.draw of '
            f'{SIZE[pv.GENERAL]} (general) or {SIZE[pv.FRAME]} (others), seed {SEED} + 10 x dimension number, at most '
            f'{SHARE:.0%} of the draw from one document. No vector, direction or probe score is read',
    'labels': f'EP-45 prompt version 1 per dimension, {pv.BATCH} sentences of one dimension per call, both models, '
              f'temperature 0, {pv.ATTEMPTS} attempts, {WORKERS} call workers, at most {MAX_CALLS} calls including smoke '
              'calls. Positive = both yes, negative = both no, others dropped and counted; kappa over both answered',
    'probe': 'epistemic_support._fit with the penalty from epistemic_support.choose_penalty (5 inner document folds), '
             'unweighted, on EP-45\'s agreed labels of the dimension (pair sentences none). Hold-out: EP-45\'s document '
             'folds (epistemic_anchor.folds, 10, seed 16) over EP-45\'s labelled documents; a fresh sentence whose '
             'document is in fold f is scored by the model trained without fold f; a fresh sentence whose document '
             'EP-45 did not label is scored by one model trained on all EP-45 agreed labels (its document is not in '
             'training either). Read on the fresh sentences only',
    'figures': 'unweighted Mann-Whitney AUC (ties 0.5) of probe and direction (stored version-3 vector projected as in '
               'EP-45) on the fresh agreed labels; 95 % intervals by resampling documents (epistemic_probe_vs_direction.'
               'gains, 2,000 draws, seed 4514) for the probe AUC and the gain probe minus direction; removed form per '
               'rival: the probe score residualised on the rival within the fresh agreed sentences (epistemic_stats.'
               'residual: document = one constant per document; any other rival = least squares on the rival and one '
               'constant; length = log words; binary cues 0/1; determiner share as is; cues by epistemic_rivals.cues) '
               'and its AUC',
    'rule': f'CONFIRMED if at least {LEAST_POS} positives, probe AUC at least {AUC_MIN} with the 95 % low end (documents '
            f'resampled) at least {AUC_LOW}, probe minus direction at least {GAIN_MIN} with the low end above 0, and the '
            f'probe AUC at least {RIVAL_MIN} with each rival of EP-32\'s fixed list removed (document, length, past tense, '
            'negation, first person, quotation marks, determiner share, modal word; removed means the score residualised '
            'on the rival within the fresh sentences; the matched form is not used); NOT CONFIRMED if the probe AUC is '
            f'under {FAIL_AUC} or the gain over the direction is 0 or less; otherwise NOT DECIDED, said with the reason',
    'beside': 'deciding nothing: the headline on each model\'s fresh labels alone (probe on EP-45 agreed labels); the probe '
              'trained on one model\'s EP-45 labels and read on the other model\'s fresh labels',
}


# --- tested pieces ----------------------------------------------------------------------------------

def pool_of(hit, doc_rows_excluded, pair_mask):
    """Positions eligible for the draw: no hit, not excluded (EP-45 sample), not a pair sentence."""
    hit = np.asarray(hit, bool)
    ok = ~hit & ~np.asarray(pair_mask, bool)
    ok[np.asarray(sorted(doc_rows_excluded), int)] = False
    return np.flatnonzero(ok)


def draw(pool, doc, size, share=SHARE, seed=SEED):
    """``size`` positions of ``pool`` (seeded), no document above ``share`` of ``size``: epistemic_critic.draw."""
    from experiments import epistemic_critic as critic
    pool = np.asarray(pool)
    return critic.draw(pool, np.asarray(doc)[pool], size, share, seed)


def holdout_plan(train_doc, test_doc):
    """(fold masks over training rows, model index per test row): index f = trained without fold f; -1 = all rows."""
    train_doc, test_doc = np.asarray(train_doc), np.asarray(test_doc)
    folds = [train for train, _ in pv.document_folds(train_doc)]
    which = np.full(len(test_doc), -1)
    for f, train in enumerate(folds):
        held = np.unique(train_doc[~train])
        which[np.isin(test_doc, held)] = f
    return folds, which


def probe_scores(X_train, y_train, doc_train, X_test, doc_test):
    """Probe scores of the test rows, each from a model whose training holds no row of its document; penalties."""
    from experiments import epistemic_support as su
    folds, which = holdout_plan(doc_train, doc_test)
    out, chosen = np.full(len(doc_test), np.nan), {}
    for f in sorted(set(which.tolist())):
        train = np.ones(len(y_train), bool) if f == -1 else folds[f]
        rows = which == f
        assert not np.isin(doc_test[rows], doc_train[train]).any()
        pen = su.choose_penalty(X_train[train], y_train[train], doc_train[train])
        chosen[int(f)] = pen
        out[rows] = su._fit(X_train[train], y_train[train], None, pen)(X_test[rows], None)
    return out, chosen


def reading(positives, auc, auc_ci, gain, gain_ci, rival_aucs) -> tuple[str, str]:
    """The row's rule, word for word: (verdict, reason)."""
    if auc < FAIL_AUC or gain <= 0:
        return 'NOT CONFIRMED', f'probe AUC {auc:.3f}' + (' under 0.70' if auc < FAIL_AUC else '') + \
            f', gain over direction {gain:+.3f}' + (' at or under 0' if gain <= 0 else '')
    short = []
    if positives < LEAST_POS:
        short.append(f'{positives} positives (under {LEAST_POS})')
    if auc < AUC_MIN:
        short.append(f'probe AUC {auc:.3f} under {AUC_MIN}')
    if auc_ci[0] < AUC_LOW:
        short.append(f'AUC low end {auc_ci[0]:.3f} under {AUC_LOW}')
    if gain < GAIN_MIN:
        short.append(f'gain {gain:+.3f} under {GAIN_MIN}')
    if not gain_ci[0] > 0:
        short.append(f'gain low end {gain_ci[0]:+.3f} not above 0')
    for k in RIVALS:
        v = rival_aucs.get(k)
        if v is None or not v >= RIVAL_MIN:
            short.append(f'{k} removed: AUC {"none" if v is None else f"{v:.3f}"} under {RIVAL_MIN}')
    return ('CONFIRMED', 'every condition met') if not short else ('NOT DECIDED', '; '.join(short))


def removed(score, rival_values, doc):
    """{rival: the score residualised on it within these sentences}."""
    from experiments import epistemic_stats as es
    score, doc = np.asarray(score, float), np.asarray(doc)
    _, dense = np.unique(doc, return_inverse=True)
    one = np.zeros(len(score), int)
    out = {'document': es.residual(score, np.zeros((len(score), 1)), dense)}
    for k in RIVALS[1:]:
        out[k] = es.residual(score, np.asarray(rival_values[k], float)[:, None], one)
    return out


# --- freeze -----------------------------------------------------------------------------------------

def _ep45(root):
    return Path(root) / EP45


def freeze(root, out, prior_calls: int) -> dict:
    from experiments import epistemic_rivals as er
    out = Path(out)
    if (out / 'freeze.json').exists() or (out / 'labels.jsonl').exists():
        raise SystemExit('refused: a freeze or labels exist; one freeze only')
    out.mkdir(parents=True, exist_ok=True)
    n = pv._numbers(root)
    old = list(ec.read_jsonl(_ep45(root) / 'sample.jsonl'))
    pairs = {d: pv.pair_texts(d) for d in DIMENSIONS}
    in_pair = {d: np.zeros(len(n['kept_rows']), bool) for d in DIMENSIONS}
    keep_pos = {int(r): p for p, r in enumerate(n['kept_rows'])}
    for i, u in enumerate(ec.read_jsonl(n['units_file'])):
        p = keep_pos.get(i)
        if p is not None:
            t = ' '.join(u['text'].split())
            for d in DIMENSIONS:
                if t in pairs[d]:
                    in_pair[d][p] = True
    items, sample = [], {}
    for k, d in enumerate(DIMENSIONS):
        excluded = {it['pos'] for it in old if it['dimension'] == d}
        pool = pool_of(n['hit'][d], excluded, in_pair[d])
        got = draw(pool, n['doc'], SIZE[d], seed=SEED + 10 * k)
        sample[d] = {'no_hit_population': int((~n['hit'][d]).sum()), 'ep45_excluded': len(excluded),
                     'pair_sentences_excluded': int((in_pair[d] & ~n['hit'][d]).sum()), 'pool': int(len(pool)),
                     'drawn': int(len(got)), 'documents': int(len(np.unique(n['doc'][got]))),
                     'largest_per_document': int(np.bincount(n['doc'][got]).max())}
        items += [{'dimension': d, 'pos': int(p), 'row': int(n['kept_rows'][p]), 'doc': int(n['doc'][p])} for p in got]
    want = {it['row'] for it in items}
    texts = {i: u['text'] for i, u in enumerate(ec.read_jsonl(n['units_file'])) if i in want}
    for it in items:
        it['sentence'] = texts[it['row']]
        it['cues'] = er.cues(it['sentence']) | {'words': len(it['sentence'].split())}
    order = np.random.default_rng(SEED).permutation(len(items))
    items = [{'item': f'f{k:04d}', **items[j]} for k, j in enumerate(order)]
    with (out / 'sample.jsonl').open('w', encoding='utf-8') as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + '\n')
    batches = pv.make_batches(items)
    record = {'sample_sha256': ec.sha256(out / 'sample.jsonl'), 'sample': sample, 'rules': RULE, 'seed': SEED,
              'prompt_version': pv.PROMPT_VERSION, 'prompts_sha256': pv.PROMPTS_SHA256, 'models': MODELS,
              'batches': len(batches), 'planned_calls': 2 * len(batches), 'max_calls': MAX_CALLS,
              'prior_calls': prior_calls, 'ep45_freeze_sha256': ec.sha256(_ep45(root) / 'freeze.json'),
              'ep45_labels_sha256': ec.sha256(_ep45(root) / 'labels.jsonl'),
              'ep45_sample_sha256': ec.sha256(_ep45(root) / 'sample.jsonl'), 'inputs': pv._inputs(root),
              'code_sha256': {p.name: ec.sha256(p) for p in (Path(__file__).resolve(), HERE / 'epistemic_probe_vs_direction.py',
                                                              HERE / 'epistemic_support.py', HERE / 'epistemic_rivals.py',
                                                              HERE / 'epistemic_stats.py')},
              'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    (out / 'freeze.json').write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding='utf-8')
    return record


# --- run --------------------------------------------------------------------------------------------

def label(out, frozen, items) -> dict:
    from experiments import trial_provider as tp
    path = Path(out) / 'labels.jsonl'
    log = list(pv._log(path))
    done = {(r['batch'], r['provider']) for r in log if r.get('event') == 'reply'}
    state = {'calls': frozen['prior_calls'] + sum(r.get('event') == 'sent' for r in log), 'failed': 0}
    models = {p: tp.cloud_model(p) for p in MODELS}
    lock = threading.Lock()
    batches = pv.make_batches(items)
    fh = path.open('a', encoding='utf-8')

    def write(rec):
        with lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fh.flush()

    def job(b, p):
        batch = batches[b]
        for attempt in range(1, pv.ATTEMPTS + 1):
            with lock:
                if state['calls'] >= MAX_CALLS:
                    return
                state['calls'] += 1
            write({'event': 'sent', 'batch': b, 'provider': p, 'attempt': attempt})
            try:
                reply = models[p](pv.prompt(batch), temperature=0)
            except tp.TrialProviderError as exc:
                write({'event': 'error', 'batch': b, 'provider': p, 'error': str(exc)})
                if not exc.retryable or attempt == pv.ATTEMPTS:
                    with lock:
                        state['failed'] += 1
                    return
                time.sleep(pv.BACKOFF * attempt)
                continue
            write({'event': 'reply', 'batch': b, 'provider': p, 'model': models[p].model_id,
                   'items': [it['item'] for it in batch], 'reply': reply, 'labels': pv.parse_batch(reply, len(batch))})
            return

    jobs = [(b, p) for b in range(len(batches)) for p in MODELS if (b, p) not in done]
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(lambda a: job(*a), jobs))
    fh.close()
    log = list(pv._log(path))
    return {'calls_including_prior': state['calls'], 'sent': sum(r.get('event') == 'sent' for r in log),
            'errors': sum(r.get('event') == 'error' for r in log), 'failed_batches': state['failed'],
            'replies': sum(r.get('event') == 'reply' for r in log)}


def _labels_of(items, got, model_names=MODELS):
    a = [got.get((it['item'], model_names[0])) for it in items]
    b = [got.get((it['item'], model_names[1])) for it in items]
    return a, b


def figures(probe, direction, y, doc, cue) -> dict:
    y, doc = np.asarray(y, bool), np.asarray(doc)
    pos, neg = int(y.sum()), int((~y).sum())
    if pos == 0 or neg == 0:
        return {'positives': pos, 'negatives': neg, 'verdict': 'NOT DECIDED', 'reason': 'one class empty'}
    g = pv.gains({'word_list': direction, 'probe': probe}, y, np.ones(len(y)), doc)
    rv = {k: pv.auc(s, y) for k, s in removed(probe, cue, doc).items()}
    p = g['probe']
    verdict, reason = reading(pos, p['auc'], p['ci_auc'], p['gain'], p['ci'], rv)
    return {'positives': pos, 'negatives': neg, 'documents': int(len(np.unique(doc))), 'auc_probe': p['auc'],
            'ci_probe': p['ci_auc'], 'auc_direction': g['word_list']['auc'], 'ci_direction': g['word_list']['ci'],
            'gain': p['gain'], 'ci_gain': p['ci'], 'removed': rv, 'verdict': verdict, 'reason': reason}


def run(root, out) -> dict:
    out = Path(out)
    frozen = json.loads((out / 'freeze.json').read_text())
    if ec.sha256(out / 'sample.jsonl') != frozen['sample_sha256'] or frozen['prompts_sha256'] != pv.PROMPTS_SHA256:
        raise SystemExit('refused: sample or prompts differ from the freeze')
    if (out / 'results.json').exists():
        raise SystemExit('refused: results exist; no second run')
    items = list(ec.read_jsonl(out / 'sample.jsonl'))
    calls = label(out, frozen, items)
    got = pv.read_labels(out)
    old_items = list(ec.read_jsonl(_ep45(root) / 'sample.jsonl'))
    old_got = pv.read_labels(_ep45(root))
    result = {'freeze_sha256': ec.sha256(out / 'freeze.json'), 'calls': calls, 'dimensions': {}}
    for d in DIMENSIONS:
        old = sorted((it for it in old_items if it['dimension'] == d), key=lambda it: it['row'])
        oa, ob = _labels_of(old, old_got)
        new = sorted((it for it in items if it['dimension'] == d), key=lambda it: it['row'])
        a, b = _labels_of(new, got)
        both = [i for i in range(len(new)) if a[i] is not None and b[i] is not None]
        row = {'drawn': len(new), 'answers': {p: {str(x): l.count(x) for x in ('yes', 'no', 'unsure', None)}
                                               for p, l in zip(MODELS, (a, b))},
               'both_answered': len(both),
               'raw_agreement': float(np.mean([a[i] == b[i] for i in both])) if both else None,
               'kappa': pv.kappa([a[i] for i in both], [b[i] for i in both]) if both else None}
        X_old, _ = pv.stored_scores(root, [it['row'] for it in old])
        X_new, dirs = pv.stored_scores(root, [it['row'] for it in new])
        direction = dirs[d]
        doc_old, doc_new = np.array([it['doc'] for it in old]), np.array([it['doc'] for it in new])
        cue_all = {k: np.array([np.log(max(it['cues']['words'], 1)) if k == 'length' else float(it['cues'][k])
                                for it in new]) for k in RIVALS[1:]}
        train_sets = {'agreed': [i for i in range(len(old)) if oa[i] in ('yes', 'no') and oa[i] == ob[i]],
                      MODELS[0]: [i for i in range(len(old)) if oa[i] in ('yes', 'no')],
                      MODELS[1]: [i for i in range(len(old)) if ob[i] in ('yes', 'no')]}
        old_lab = {'agreed': oa, MODELS[0]: oa, MODELS[1]: ob}
        test_sets = {'agreed': [i for i in range(len(new)) if a[i] in ('yes', 'no') and a[i] == b[i]],
                     MODELS[0]: [i for i in range(len(new)) if a[i] in ('yes', 'no')],
                     MODELS[1]: [i for i in range(len(new)) if b[i] in ('yes', 'no')]}
        new_lab = {'agreed': a, MODELS[0]: a, MODELS[1]: b}
        row['disagreements_dropped'] = len(both) - len(test_sets['agreed'])
        probes = {}
        for t, idx in train_sets.items():
            idx = np.array(idx)
            yt = np.array([old_lab[t][i] == 'yes' for i in idx])
            probes[t] = probe_scores(X_old[idx], yt, doc_old[idx], X_new, doc_new)
            row[f'train_{t}'] = {'labels': int(len(idx)), 'positives': int(yt.sum()), 'penalties': probes[t][1]}
        for name, (t, s) in {'headline': ('agreed', 'agreed'), f'{MODELS[0]}_alone': ('agreed', MODELS[0]),
                             f'{MODELS[1]}_alone': ('agreed', MODELS[1]),
                             f'cross_{MODELS[0]}_to_{MODELS[1]}': (MODELS[0], MODELS[1]),
                             f'cross_{MODELS[1]}_to_{MODELS[0]}': (MODELS[1], MODELS[0])}.items():
            idx = np.array(test_sets[s])
            y = np.array([new_lab[s][i] == 'yes' for i in idx])
            row[name] = figures(probes[t][0][idx], direction[idx], y, doc_new[idx],
                                {k: v[idx] for k, v in cue_all.items()})
            print(d, name, row[name]['verdict'], flush=True)
        result['dimensions'][d] = row
    result['peak_rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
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
        print(json.dumps({d: {k: v['verdict'] for k, v in r.items() if isinstance(v, dict) and 'verdict' in v}
                          for d, r in got['dimensions'].items()}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
