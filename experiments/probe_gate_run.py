"""EP-52: the probe's one run on fresh data, by the confirmed record ``probe_epistemic`` (D-034, D-038). LLM-built labels.

This script implements ``experiments/preregistration/probe_epistemic.json`` and nothing else. Per dimension (general,
attribution frame, prescriptive, hedged; numbered 0 to 3): a seeded draw of kept version-3 sentences with no lexicon-6
hit, outside EP-45's and EP-48's samples for the dimension and not an ep17 length-bounded pair text (600 general, 1,500
others; seed 5021 + 10 x number; at most 5 % per document); beside it a hit stratum of 300 for general and frame (seed +5),
reported only. Both D-019 trial models label them with EP-45's prompt version 1. The probe (``epistemic_support._fit``,
penalty by ``choose_penalty`` on the record's grid) is trained on EP-45's and EP-48's agreed labels; 10 folds of whole
documents over all 65 documents (``epistemic_anchor.folds``, 10, seed 16); a fresh sentence is scored by the probe
trained without its document's fold. ``reading`` is the record's rule, in its order.

Callers, its own command line (unwired by design, row EP-52; D-035 item 5: no hardening)::

    python -m experiments.probe_gate_run freeze --root ROOT --out OUT --prior-calls N
    OMP_NUM_THREADS=2 python -m experiments.probe_gate_run run --root ROOT --out OUT

``OUT`` is private (``epistemic-dims/probe-gate-run``). Memory: unit texts are streamed; only the vectors of the training
rows and the drawn sentences are read from the memory-mapped store.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import resource
import sys
import time

import numpy as np

from experiments import epistemic_anchor as ea
from experiments import epistemic_corpus as ec
from experiments import epistemic_critic as critic  # noqa: F401  (draw; hashed in the freeze)
from experiments import epistemic_dims  # noqa: F401  (hashed in the freeze)
from experiments import epistemic_probe_confirm as pc
from experiments import epistemic_probe_vs_direction as pv
from experiments import epistemic_projection  # noqa: F401  (hashed in the freeze)
from experiments import epistemic_rivals as er
from experiments import epistemic_run_v3  # noqa: F401  (hashed in the freeze)
from experiments import epistemic_stats as es
from experiments import epistemic_support as su
from experiments import preregistration as prereg
from experiments import trial_provider  # noqa: F401  (hashed in the freeze)

HERE = Path(__file__).resolve().parent
GATE = 'probe_epistemic'
RECORD_PATH = prereg.DEFAULT_ROOT / f'{GATE}.json'
DIMENSIONS, MODELS, RIVALS = pv.DIMENSIONS, pv.MODELS, pc.RIVALS
SIZE = {DIMENSIONS[0]: 600, DIMENSIONS[1]: 1500, DIMENSIONS[2]: 1500, DIMENSIONS[3]: 1500}
HIT_SIZE = {DIMENSIONS[0]: 300, DIMENSIONS[1]: 300}
SEED, SHARE = 5021, 0.05
GRID = (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0)
FOLDS, FOLD_SEED = 10, 16
EP45, EP48 = 'epistemic-dims/probe-r313', 'epistemic-dims/probe-confirm-r313'


def load_record() -> dict:
    return prereg.load(GATE)


def record_grid(record) -> tuple:
    text = record['rules']['probe']['rule']
    part = re.search(r'from ([\d, ]+?) \(the function', text).group(1)
    return tuple(float(x.replace(',', '')) for x in re.split(r', (?=\d)', part))


R = load_record()['rules']
T1, LG, CROSS_MIN, T2_MIN, RIVAL_MIN = R['t1'], R['labels_guard'], R['stability']['cross_min'], R['t2']['min'], \
    R['rivals']['rival_min']
FAIL_AUC, FAIL_ALONE, MAX_CALLS = 0.70, 0.65, R['calls']['max']
assert tuple(R['dimensions']['value']) == DIMENSIONS and tuple(R['rivals']['rivals']) == RIVALS
assert MAX_CALLS == pc.MAX_CALLS == 3000 and pc.WORKERS == 4 and pv.ATTEMPTS == 3 and pv.BATCH == 5
assert pv.PROMPT_VERSION == 1 and pv.DRAWS == 2000 and pv.BOOT_SEED == 4514
assert ea.FOLDS == FOLDS and ea.SEED == FOLD_SEED and su.INNER == 5


def use_grid() -> None:
    """The record's penalty grid in place of the function's own, in this process only (nothing else changed)."""
    su.PENALTIES = GRID
    assert su.PENALTIES == record_grid(load_record())


# --- tested pieces ----------------------------------------------------------------------------------

def seed_of(k: int, hit: bool = False) -> int:
    return SEED + 10 * k + (5 if hit else 0)


def draw_stratum(hit_mask, excluded, pair_mask, doc, size, seed, hit=False):
    """(pool, drawn positions): the stratum without excluded and pair positions; epistemic_critic.draw, 5 % cap."""
    hit_mask = np.asarray(hit_mask, bool)
    pool = pc.pool_of(~hit_mask if hit else hit_mask, excluded, pair_mask)
    return pool, pc.draw(pool, doc, size, share=SHARE, seed=seed)


def fold_of(all_docs) -> dict:
    """{document: fold} for 10 folds of whole documents over all documents (epistemic_anchor.folds, 10, seed 16)."""
    docs = np.unique(np.asarray(all_docs))
    out = {}
    for f, (_, test) in enumerate(ea.folds(docs, FOLDS, FOLD_SEED)):
        out.update({int(d): f for d in docs[test]})
    assert len(out) == len(docs)
    return out


def heldout_scores(X_tr, y_tr, doc_tr, X_te, doc_te, fold):
    """Scores of the test rows, each by the probe trained without its document's fold; penalties; training documents."""
    ftr = np.array([fold[int(d)] for d in doc_tr])
    fte = np.array([fold[int(d)] for d in doc_te])
    out, pens, used = np.full(len(doc_te), np.nan), {}, {}
    for f in sorted(set(fte.tolist())):
        train, rows = ftr != f, fte == f
        assert not np.isin(doc_te[rows], doc_tr[train]).any()
        pen = su.choose_penalty(X_tr[train], y_tr[train], doc_tr[train])
        out[rows] = su._fit(X_tr[train], y_tr[train], None, pen)(X_te[rows], None)
        pens[int(f)], used[int(f)] = pen, set(np.unique(doc_tr[train]).tolist())
    return out, pens, used


def reading(g) -> tuple[str, str]:
    """The record's rule, in its order: FAIL, else NOT DECIDED with the reason, else PASS."""
    alone = g['alone']
    fail = []
    if g['auc'] is not None and g['auc'] < FAIL_AUC:
        fail.append(f'agreed AUC {g["auc"]:.3f} under {FAIL_AUC}')
    if g['gain'] is not None and g['gain'] <= 0:
        fail.append(f'agreed gain {g["gain"]:+.3f} at or under 0')
    for m in MODELS:
        a = alone[m]['auc']
        if a is not None and a < FAIL_ALONE:
            fail.append(f'{m} alone AUC {a:.3f} under {FAIL_ALONE}')
    if fail:
        return 'FAIL', '; '.join(fail)
    short = []

    def need(ok, text):
        if not ok:
            short.append(text)

    def fmt(v):
        return 'none' if v is None else f'{v:.3f}'
    need(g['positives'] >= T1['least_positives'], f'{g["positives"]} agreed positives (under {T1["least_positives"]})')
    for m in MODELS:
        need(alone[m]['positives'] >= LG['least_positives'],
             f'{alone[m]["positives"]} positives on {m} alone (under {LG["least_positives"]})')
    need(g['auc'] is not None and g['auc'] >= T1['point_min'], f'agreed AUC {fmt(g["auc"])} under {T1["point_min"]}')
    need(g['ci_auc'] is not None and g['ci_auc'][0] >= T1['ci_low_min'],
         f'agreed AUC low end {fmt(g["ci_auc"] and g["ci_auc"][0])} under {T1["ci_low_min"]}')
    need(g['gain'] is not None and g['gain'] >= T1['gain_min'], f'gain {fmt(g["gain"])} under {T1["gain_min"]}')
    need(g['ci_gain'] is not None and g['ci_gain'][0] > T1['gain_ci_low_above'],
         f'gain low end {fmt(g["ci_gain"] and g["ci_gain"][0])} not above {T1["gain_ci_low_above"]}')
    for k in RIVALS:
        v = g['rivals'].get(k)
        need(v is not None and v >= RIVAL_MIN, f'{k} removed: AUC {fmt(v)} under {RIVAL_MIN}')
    for k, v in g['t2'].items():
        need(v is not None and v >= T2_MIN, f'T2 {k} removed: AUC {fmt(v)} under {T2_MIN}')
    for m in MODELS:
        a = alone[m]
        need(a['auc'] is not None and a['auc'] >= LG['each_model_point_min'],
             f'{m} alone AUC {fmt(a["auc"])} under {LG["each_model_point_min"]}')
        need(a['ci_auc'] is not None and a['ci_auc'][0] >= LG['each_model_ci_low_min'],
             f'{m} alone AUC low end {fmt(a["ci_auc"] and a["ci_auc"][0])} under {LG["each_model_ci_low_min"]}')
        need(a['ci_gain'] is not None and a['ci_gain'][0] > LG['each_model_gain_ci_low_above'],
             f'{m} alone gain low end {fmt(a["ci_gain"] and a["ci_gain"][0])} not above '
             f'{LG["each_model_gain_ci_low_above"]}')
    for k, v in g['cross'].items():
        need(v is not None and v >= CROSS_MIN, f'cross {k}: AUC {fmt(v)} under {CROSS_MIN}')
    return ('PASS', 'every condition met') if not short else ('NOT DECIDED', '; '.join(short))


# --- freeze -----------------------------------------------------------------------------------------

def input_hashes(root) -> dict:
    """{record input name: sha256 on the host} for every input the record pins."""
    e = Path(root)
    got = {'ep45': ec.sha256(e / EP45 / 'freeze.json'), 'ep48': ec.sha256(e / EP48 / 'freeze.json'),
           'ep45 labels.jsonl': ec.sha256(e / EP45 / 'labels.jsonl'),
           'ep45 sample.jsonl': ec.sha256(e / EP45 / 'sample.jsonl'),
           'ep48 labels.jsonl': ec.sha256(e / EP48 / 'labels.jsonl'),
           'ep48 sample.jsonl': ec.sha256(e / EP48 / 'sample.jsonl')}
    return got | pv._inputs(root)


def check_inputs(root) -> dict:
    want = {k: (v['sha256'] if isinstance(v, dict) else v) for k, v in load_record()['inputs'].items() if k != 'note'}
    got = input_hashes(root)
    bad = [k for k in want if got.get(k) != want[k]]
    if bad or set(got) != set(want):
        raise SystemExit(f'refused: input hashes differ from the record: {bad or sorted(set(got) ^ set(want))}')
    return got


def code_hashes(names=None) -> dict:
    """sha256 of this script, of every experiments module loaded in this process and of the lexicon file; or of
    ``names`` (the frozen list, so the run checks exactly what the freeze recorded)."""
    if names is not None:
        return {k: ec.sha256(HERE.parent / k) for k in names}
    files = {Path(m.__file__).resolve() for n, m in list(sys.modules.items())
             if (n == 'experiments' or n.startswith('experiments.')) and getattr(m, '__file__', None)}
    files |= {Path(__file__).resolve(), HERE / 'data' / 'epistemic_lexicons.json'}
    return {str(p.relative_to(HERE.parent)): ec.sha256(p) for p in sorted(files)}


def freeze(root, out, prior_calls: int) -> dict:
    out = Path(out)
    if (out / 'freeze.json').exists() or (out / 'labels.jsonl').exists():
        raise SystemExit('refused: a freeze or labels exist; one freeze only')
    inputs = check_inputs(root)
    use_grid()
    out.mkdir(parents=True, exist_ok=True)
    n = pv._numbers(root)
    old = list(ec.read_jsonl(Path(root) / EP45 / 'sample.jsonl')) + list(ec.read_jsonl(Path(root) / EP48 / 'sample.jsonl'))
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
        sample[d] = {'excluded_ep45_ep48': len(excluded), 'pair_sentences': int(in_pair[d].sum())}
        strata = [(False, SIZE[d])] + ([(True, HIT_SIZE[d])] if d in HIT_SIZE else [])
        for hit, size in strata:
            name = 'hit' if hit else 'no_hit'
            pool, got = draw_stratum(n['hit'][d], excluded, in_pair[d], n['doc'], size, seed_of(k, hit), hit=hit)
            sample[d][name] = {'population': int((n['hit'][d] == hit).sum()), 'pool': int(len(pool)),
                               'drawn': int(len(got)), 'seed': seed_of(k, hit),
                               'documents': int(len(np.unique(n['doc'][got]))),
                               'largest_per_document': int(np.bincount(n['doc'][got]).max())}
            items += [{'dimension': d, 'hit': hit, 'pos': int(p), 'row': int(n['kept_rows'][p]), 'doc': int(n['doc'][p])}
                      for p in got]
    want = {it['row'] for it in items}
    texts = {i: u['text'] for i, u in enumerate(ec.read_jsonl(n['units_file'])) if i in want}
    for it in items:
        it['sentence'] = texts[it['row']]
        it['cues'] = er.cues(it['sentence']) | {'words': len(it['sentence'].split())}
    order = np.random.default_rng(SEED).permutation(len(items))
    items = [{'item': f'g{k:04d}', **items[j]} for k, j in enumerate(order)]
    with (out / 'sample.jsonl').open('w', encoding='utf-8') as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + '\n')
    batches = pv.make_batches(items)
    record = {'record_sha256': ec.sha256(RECORD_PATH), 'sample_sha256': ec.sha256(out / 'sample.jsonl'),
              'sample': sample, 'documents': int(len(np.unique(n['doc']))),
              'seeds': {'draw': {d: seed_of(k) for k, d in enumerate(DIMENSIONS)},
                        'hit': {d: seed_of(k, True) for k, d in enumerate(DIMENSIONS) if d in HIT_SIZE},
                        'batch_order': SEED, 'folds': FOLD_SEED, 'inner': su.INNER_SEED, 'resampling': pv.BOOT_SEED},
              'grid': list(su.PENALTIES), 'prompt_version': pv.PROMPT_VERSION, 'prompts_sha256': pv.PROMPTS_SHA256,
              'models': MODELS, 'batches': len(batches), 'planned_calls': 2 * len(batches), 'max_calls': MAX_CALLS,
              'prior_calls': prior_calls, 'inputs': inputs, 'code_sha256': code_hashes(),
              'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    (out / 'freeze.json').write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding='utf-8')
    return record


# --- run --------------------------------------------------------------------------------------------

def _auc(score, y):
    return pv.auc(score, y) if y.any() and not y.all() else None


def headline(probe, direction, y, doc):
    """AUC, interval, gain over the direction and its interval (epistemic_probe_vs_direction.gains)."""
    pos = int(y.sum())
    if pos == 0 or pos == len(y):
        return {'positives': pos, 'negatives': int(len(y) - pos), 'auc': None, 'ci_auc': None, 'gain': None,
                'ci_gain': None}
    g = pv.gains({'word_list': direction, 'probe': probe}, y, np.ones(len(y)), doc)
    return {'positives': pos, 'negatives': int(len(y) - pos), 'documents': int(len(np.unique(doc))),
            'auc': g['probe']['auc'], 'ci_auc': g['probe']['ci_auc'], 'auc_direction': g['word_list']['auc'],
            'ci_direction': g['word_list']['ci'], 'gain': g['probe']['gain'], 'ci_gain': g['probe']['ci']}


def run(root, out) -> dict:
    t0 = time.time()
    out = Path(out)
    if not (out / 'freeze.json').exists():
        raise SystemExit('refused: no freeze')
    if (out / 'results.json').exists():
        raise SystemExit('refused: results exist; no second run')
    frozen = json.loads((out / 'freeze.json').read_text())
    use_grid()
    if ec.sha256(out / 'sample.jsonl') != frozen['sample_sha256'] or frozen['prompts_sha256'] != pv.PROMPTS_SHA256 \
            or ec.sha256(RECORD_PATH) != frozen['record_sha256'] or code_hashes(frozen['code_sha256']) != frozen['code_sha256'] \
            or check_inputs(root) != frozen['inputs'] or tuple(frozen['grid']) != su.PENALTIES:
        raise SystemExit('refused: sample, prompts, record, code, inputs or grid differ from the freeze')
    items = list(ec.read_jsonl(out / 'sample.jsonl'))
    with (out / 'label_sessions.jsonl').open('a') as fh:
        fh.write(json.dumps({'labelling_started': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                             'resumed': (out / 'labels.jsonl').exists()}) + '\n')
    calls = pc.label(out, frozen, items)
    got = pv.read_labels(out)
    t_label = time.time() - t0
    # training labels: EP-45 and EP-48, all dimensions
    old_items, old_lab = [], {}
    for sub in (EP45, EP48):
        its = list(ec.read_jsonl(Path(root) / sub / 'sample.jsonl'))
        lab = pv.read_labels(Path(root) / sub)
        old_items += its
        old_lab.update({(sub, k[0], k[1]): v for k, v in lab.items()})
        for it in its:
            it['src'] = sub
    X_old, _ = pv.stored_scores(root, [it['row'] for it in old_items])
    X_new, dirs = pv.stored_scores(root, [it['row'] for it in items])
    doc_old, doc_new = np.array([it['doc'] for it in old_items]), np.array([it['doc'] for it in items])
    fold = fold_of(pv._numbers(root)['doc'])
    a_new = [got.get((it['item'], MODELS[0])) for it in items]
    b_new = [got.get((it['item'], MODELS[1])) for it in items]
    # every probe (agreed, each model) of every dimension scores every fresh sentence, its document's fold held out
    probes, train = {}, {}
    for d in DIMENSIONS:
        rows = [i for i, it in enumerate(old_items) if it['dimension'] == d]
        oa = [old_lab.get((old_items[i]['src'], old_items[i]['item'], MODELS[0])) for i in rows]
        ob = [old_lab.get((old_items[i]['src'], old_items[i]['item'], MODELS[1])) for i in rows]
        sets = {'agreed': ([r for r, x, z in zip(rows, oa, ob) if x in ('yes', 'no') and x == z],
                           [x == 'yes' for x, z in zip(oa, ob) if x in ('yes', 'no') and x == z]),
                MODELS[0]: ([r for r, x in zip(rows, oa) if x in ('yes', 'no')], [x == 'yes' for x in oa if x in ('yes', 'no')]),
                MODELS[1]: ([r for r, x in zip(rows, ob) if x in ('yes', 'no')], [x == 'yes' for x in ob if x in ('yes', 'no')])}
        for t, (idx, y) in sets.items():
            idx, y = np.array(idx), np.array(y)
            s, pens, _ = heldout_scores(X_old[idx], y, doc_old[idx], X_new, doc_new, fold)
            probes[(d, t)] = s
            train[(d, t)] = {'labels': int(len(idx)), 'positives': int(y.sum()),
                             'from_ep48': int(sum(old_items[i]['src'] == EP48 for i in idx)), 'penalties': pens}
            print(d, t, 'trained', flush=True)
    result = {'freeze_sha256': ec.sha256(out / 'freeze.json'), 'record_sha256': frozen['record_sha256'],
              'calls': calls, 'grid': list(su.PENALTIES), 'dimensions': {}}
    for d in DIMENSIONS:
        row = {'training': {t: train[(d, t)] for t in ('agreed', *MODELS)}}
        for stratum in (False, True):
            sel = [i for i, it in enumerate(items) if it['dimension'] == d and it['hit'] == stratum]
            if not sel:
                continue
            sel = np.array(sel)
            a, b = [a_new[i] for i in sel], [b_new[i] for i in sel]
            both = [k for k in range(len(sel)) if a[k] is not None and b[k] is not None]
            part = {'drawn': int(len(sel)),
                    'answers': {p: {str(x): l.count(x) for x in ('yes', 'no', 'unsure', None)}
                                for p, l in zip(MODELS, (a, b))},
                    'both_answered': len(both),
                    'kappa': pv.kappa([a[k] for k in both], [b[k] for k in both]) if both else None}
            agreed = np.array([k for k in range(len(sel)) if a[k] in ('yes', 'no') and a[k] == b[k]], int)
            part['disagreements_dropped'] = len(both) - len(agreed)
            mine = {MODELS[0]: np.array([k for k in range(len(sel)) if a[k] in ('yes', 'no')], int),
                    MODELS[1]: np.array([k for k in range(len(sel)) if b[k] in ('yes', 'no')], int)}
            lab = {MODELS[0]: a, MODELS[1]: b}
            direction = dirs[d][sel]
            doc = doc_new[sel]
            p_agreed = probes[(d, 'agreed')][sel]
            ya = np.array([a[k] == 'yes' for k in agreed], bool)
            h = headline(p_agreed[agreed], direction[agreed], ya, doc[agreed])
            part['headline'] = h
            part['alone'] = {}
            for m in MODELS:
                ym = np.array([lab[m][k] == 'yes' for k in mine[m]], bool)
                part['alone'][m] = headline(p_agreed[mine[m]], direction[mine[m]], ym, doc[mine[m]])
            if not stratum:
                cue = {k: np.array([np.log(max(items[i]['cues']['words'], 1)) if k == 'length'
                                    else float(items[i]['cues'][k]) for i in sel[agreed]]) for k in RIVALS[1:]}
                part['rivals'] = {k: _auc(s, ya) for k, s in pc.removed(p_agreed[agreed], cue, doc[agreed]).items()}
                one = np.zeros(len(agreed), int)
                part['t2'] = {o: _auc(es.residual(p_agreed[agreed], probes[(o, 'agreed')][sel][agreed][:, None], one), ya)
                              for o in DIMENSIONS if o != d}
                part['cross'], part['cross_gain_reported'] = {}, {}
                for src, dst in ((MODELS[0], MODELS[1]), (MODELS[1], MODELS[0])):
                    ym = np.array([lab[dst][k] == 'yes' for k in mine[dst]], bool)
                    c = headline(probes[(d, src)][sel][mine[dst]], direction[mine[dst]], ym, doc[mine[dst]])
                    part['cross'][f'{src}_to_{dst}'] = c['auc']
                    part['cross_gain_reported'][f'{src}_to_{dst}'] = c
                part['spearman_single_model_probes_reported'] = float(es.spearman(probes[(d, MODELS[0])][sel],
                                                                                  probes[(d, MODELS[1])][sel]))
                verdict, reason = reading(h | {'rivals': part['rivals'], 't2': part['t2'], 'alone': part['alone'],
                                               'cross': part['cross']})
                part['verdict'], part['reason'] = verdict, reason
                row['no_hit'] = part
                print(d, verdict, reason, flush=True)
            else:
                row['hit_reported_only'] = part
        result['dimensions'][d] = row
    result['reading'] = {d: {'verdict': r['no_hit']['verdict'], 'reason': r['no_hit']['reason']}
                         for d, r in result['dimensions'].items()}
    result['peak_rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    result['seconds'] = {'labelling': t_label, 'total': time.time() - t0}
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
        print(json.dumps({'freeze_sha256': ec.sha256(Path(a.out) / 'freeze.json'), 'frozen_at': got['frozen_at'],
                          'sample': got['sample'], 'planned_calls': got['planned_calls']}))
    else:
        got = run(a.root, a.out)
        print(json.dumps({'reading': got['reading'], 'calls': got['calls'], 'peak_rss_mb': got['peak_rss_mb'],
                          'seconds': got['seconds']}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
