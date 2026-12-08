"""ZP-02: does a sentence vector computed with its section in the encoder's view recover the agreed zone better than
the same vector computed from the sentence alone (D-051 item 5, D-052; row ZP-02 of docs/todo-09-corpus.md)?

No provider call, no reader, no new label. The row is the specification; the binding contract is the confirmed record
``experiments/preregistration/zone_context.json`` (promoted by the planner from ``zone_context.draft.json`` under
strong-model review). ``count`` and ``freeze --counts-only`` read the draft and write nothing; ``freeze`` and ``read``
refuse without the confirmed record. Everything read here rests on LLM-built labels; no expert judges anything.

Callers, its own command line only (row ZP-02; unwired by design otherwise)::

    python -m experiments.zone_context count  --root ROOT --record-file DRAFT [--timed-sample]   (part 1)
    python -m experiments.zone_context freeze --root ROOT --out OUT --counts-only --record-file DRAFT  (dry check)
    python -m experiments.zone_context freeze --root ROOT --out OUT                  (part 2, confirmed record)
    OMP_NUM_THREADS=2 python -m experiments.zone_context read --root ROOT --out OUT  (part 2, once)

Arms: S0, each frame sentence of a drawn paragraph through BGE-M3 alone; S1, the same pooling over the sentence's
tokens in one pass over its context (its whole section, or a window of whole sentences around its paragraph where
the section is over the token limit). Pooling: the unweighted float64 mean of the raw ``last_hidden_state`` rows.

Reused without change: ``experiments.zone_probe`` (ZP-01's freeze, labels, arms A, B and D, probe, resamples, the
rounding), ``experiments.moves_zones`` (hash checks, kappa intervals, paired differences, EP-52 scores, centred
vectors) and ``experiments.epistemic_corpus`` (sha256, the frame reader). Its own onnxruntime session keeps every
token state (2 threads).

Scale: one context pass at a time; its token states are dropped once its sentences are pooled. One document at a
time; across documents only the two paragraph vectors of each drawn paragraph are held (about 2,500 x 2 x 1,024
float64, about 40 MB). The texts of the drawn sections are held for the run (ZP-01's ``read`` held the same).
Peak memory and seconds are written to ``results.json``.
"""
from __future__ import annotations

import argparse
import bisect
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import threading
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import moves_inventory as mi
from experiments import moves_zones as mz
from experiments import zone_probe as zp

GATE = 'zone_context'
ROW = 'ZP-02'
HERE = Path(__file__).resolve().parent
REPO = HERE.parent

LIMIT = 8192  # tokens of one context pass, the two special ones included (the model's maximum)
PASS_KAPPA, PASS_MARGIN = zp.PASS_KAPPA, zp.PASS_MARGIN  # D-051's pass: 0.40, and 0.10 above A
MIN_GAIN = 0.05  # the kill: kappa(S1) minus kappa(S0) under 0.05, or the low end of its interval at or under 0
TOL = 0.0001  # the re-derivation of ZP-01's A, B and D
DIFFER_MAX = 0.01  # share of sentences whose S1 token ids differ from their S0 ids
DRAWS = zp.DRAWS
PROGRESS_SECONDS = 60  # a progress line at least this often (the row: at least every 5 minutes)
SAMPLE_PASSES, SAMPLE_SENTENCES, SEED_SAMPLE = 20, 200, 31305
MODEL_FILES = ('model.onnx', 'model.onnx.data', 'tokenizer.json')
ZP01_FILES = ('freeze.json', 'labelling.json', 'results.json', 'first.jsonl', 'rest.jsonl')
ALWAYS = 'LLM-built labels, agreed by two readers; no expert judgment; one draw; test halves already read by ZP-01'
READINGS = ('context recovers the zones', 'context adds nothing to the probe', 'context adds, not to the bar',
            'cannot tell at this size')
PASS_WITHOUT_GAIN = 'S1 meets the pass bars without a gain over S0'
_r = zp._r


# --- 1. a sentence's tokens in its context --------------------------------------------------------------------------

def join_spans(texts) -> tuple[str, list]:
    """(the texts joined by one space, [(start, end)] of each text in it)."""
    spans, pos = [], 0
    for t in texts:
        spans.append((pos, pos + len(t)))
        pos += len(t) + 1
    return ' '.join(texts), spans


def assign_tokens(enc, spans, joined) -> list:
    """[[token positions]] per span. Special tokens and zero-width tokens are left out. A token belongs to the span
    holding its start offset, the start first moved past whitespace: the tokenizer gives a word's token the space
    before it, so a token that starts on the joining space belongs to the sentence after it. (On text joined by
    spaces no token holds characters of two sentences; ``section_counts`` counts any that would.)"""
    starts = [a for a, _ in spans]
    out = [[] for _ in spans]
    for p, ((s, e), sp) in enumerate(zip(enc.offsets, enc.special_tokens_mask)):
        if sp or e <= s:
            continue
        i = s
        while i < len(joined) and joined[i].isspace():
            i += 1
        k = bisect.bisect_right(starts, i) - 1
        if k >= 0 and spans[k][0] <= i < spans[k][1]:
            out[k].append(p)
    return out


def alone_positions(enc) -> list:
    """S0: every token of the sentence passed alone but the special ones (the tokenizer's special-token mask)."""
    return [p for p, sp in enumerate(enc.special_tokens_mask) if not sp]


def straddling(enc, spans, joined) -> int:
    """Tokens whose non-space characters fall in two sentences (none expected on text joined by spaces)."""
    starts = [a for a, _ in spans]
    n = 0
    for (s, e), sp in zip(enc.offsets, enc.special_tokens_mask):
        if sp or e <= s:
            continue
        ks = {bisect.bisect_right(starts, i) - 1 for i in range(s, e) if not joined[i].isspace()}
        n += len(ks) > 1
    return n


# --- 2. the context of a paragraph -----------------------------------------------------------------------------------

def token_counter(tok, texts):
    """n(a, b): tokens of sentences a..b-1 joined by one space, the two special ones included (cached)."""
    cache = {}

    def n(a, b):
        if (a, b) not in cache:
            cache[(a, b)] = len(tok.encode(' '.join(texts[a:b])).ids)
        return cache[(a, b)]
    return n


def window(n_tokens, i, j, n, limit=LIMIT) -> tuple[int, int]:
    """The window rule for a paragraph (sentences i..j-1) of a section of n sentences over the limit: start from the
    paragraph; then, turn about, one whole sentence before and one after (before first), each taken only when the
    joined window with it stays at or under the limit; a side ends at the section's edge or at the first sentence that
    does not fit, and the window is done when both sides have ended. A paragraph alone over the limit stops."""
    if n_tokens(i, j) > limit:
        raise SystemExit(f'stopped: a paragraph alone holds {n_tokens(i, j)} tokens, over the limit {limit}')
    a, b, before, after = i, j, i > 0, j < n
    while before or after:
        if before:
            if a > 0 and n_tokens(a - 1, b) <= limit:
                a -= 1
            else:
                before = False
        if after:
            if b < n and n_tokens(a, b + 1) <= limit:
                b += 1
            else:
                after = False
    return a, b


def passes_of(texts, pars: dict, need, tok, limit=LIMIT) -> list:
    """The context passes of a section: [{'a', 'b', 'pars', 'windowed', 'tokens'}]. ``texts``: the section's frame
    sentences in order; ``pars``: {paragraph: (i, j)} into them; ``need``: the paragraphs that need vectors. The
    whole section is one pass where it fits the limit; otherwise each needed paragraph has its own window."""
    n_tokens = token_counter(tok, texts)
    need = sorted(need)
    whole = n_tokens(0, len(texts))
    if whole <= limit:
        return [{'a': 0, 'b': len(texts), 'pars': need, 'windowed': False, 'tokens': whole}]
    out = []
    for p in need:
        a, b = window(n_tokens, *pars[p], len(texts), limit)
        out.append({'a': a, 'b': b, 'pars': [p], 'windowed': True, 'tokens': n_tokens(a, b)})
    return out


def _sentences_in(texts, pars, ps, a):
    """[(paragraph, sentence index in the section, index in the pass)] of the paragraphs ``ps``."""
    return [(p, s, s - a) for p in ps for s in range(*pars[p])]


def section_counts(sec: dict, tok, limit=LIMIT) -> dict:
    """Token counts of one section, on token ids only (no state): its passes, sentences, the sentences whose S1 ids
    differ from their S0 ids, tokens alone and in context, tokens straddling two sentences."""
    texts, pars = sec['texts'], sec['pars']
    c = Counter()
    sizes = []
    passes = passes_of(texts, pars, sec['need'], tok, limit)
    for ps in passes:
        joined, spans = join_spans(texts[ps['a']:ps['b']])
        enc = tok.encode(joined)
        got = assign_tokens(enc, spans, joined)
        c['straddling'] += straddling(enc, spans, joined)
        for p, s, k in _sentences_in(texts, pars, ps['pars'], ps['a']):
            alone = tok.encode(texts[s])
            ids0 = [alone.ids[q] for q in alone_positions(alone)]
            ids1 = [enc.ids[q] for q in got[k]]
            c['sentences'] += 1
            c['differing'] += ids0 != ids1
            c['no_s0_token'] += not ids0
            c['no_s1_token'] += not ids1
            c['tokens_alone'] += len(alone.ids)
            c['largest_alone'] = max(c['largest_alone'], len(alone.ids))
        sizes.append(ps['tokens'])
        c['passes'] += 1
        c['windowed_passes'] += ps['windowed']
    c['tokens_in_passes'] = sum(sizes)
    c['largest_pass'] = max(sizes) if sizes else 0
    c['windowed'] = int(any(ps['windowed'] for ps in passes))
    c['windowed_paragraphs'] = sum(len(ps['pars']) for ps in passes if ps['windowed'])
    return dict(c) | {'pass_sizes': sizes}


def check_differing(n_diff: int, n_total: int):
    """Over 1 % of the sentences with S1 token ids other than their S0 ids, part 1 stops (no sentence is dropped)."""
    if n_total <= 0 or _r(n_diff / n_total) > DIFFER_MAX:
        raise SystemExit(f'stopped: {n_diff} of {n_total} sentences have S1 token ids other than their S0 ids '
                         f'(over {DIFFER_MAX:.0%}); back to planning')


def check_no_token(n_s0: int, n_s1: int):
    """A needed sentence with no S0 token or no S1 token cannot be pooled and the row drops none: the freeze stops
    and the plan returns to planning."""
    if n_s0 or n_s1:
        raise SystemExit(f'stopped: no token to pool: {n_s0} sentences with no S0 token and {n_s1} with no S1 '
                         f'token (the row drops no sentence); back to planning')


# --- 3. the vectors --------------------------------------------------------------------------------------------------

def _as64(states) -> np.ndarray:
    """A pass's token states in float64, cast once per pass."""
    return np.asarray(states, np.float64)


def _pool(states64, positions) -> np.ndarray:
    """The unweighted mean of the rows ``positions`` of a pass's float64 states (``_as64``)."""
    if not positions:
        raise SystemExit('stopped: a sentence has no token to pool')
    return states64[positions].mean(0)


def encode_document(doc: dict, tok, encoder, limit=LIMIT, tick=None) -> dict:
    """{(section key, paragraph): {'s0': [sentence vectors], 's1': [...], 'windowed'}} for the needed paragraphs of
    one document. ``doc``: {'doc', 'sections': [{'key', 'texts', 'pars', 'need'}]}; ``encoder(ids)``: the token
    states [tokens, dims] of one sequence. One pass at a time; its states are dropped after pooling."""
    out = {}
    for sec in doc['sections']:
        texts, pars = sec['texts'], sec['pars']
        for ps in passes_of(texts, pars, sec['need'], tok, limit):
            joined, spans = join_spans(texts[ps['a']:ps['b']])
            enc = tok.encode(joined)
            got = assign_tokens(enc, spans, joined)
            states = _as64(encoder(list(enc.ids)))
            for p, s, k in _sentences_in(texts, pars, ps['pars'], ps['a']):
                e = out.setdefault((sec['key'], p), {'s0': [], 's1': [], 'windowed': ps['windowed']})
                e['s1'].append(_pool(states, got[k]))
            del states
            if tick:
                tick('pass', 1)
        for p in sorted(sec['need']):
            e = out[(sec['key'], p)]
            for s in range(*pars[p]):
                alone = tok.encode(texts[s])
                e['s0'].append(_pool(_as64(encoder(list(alone.ids))), alone_positions(alone)))
                if tick:
                    tick('sentence', 1)
    return out


def paragraph_features(sent: dict) -> dict:
    """{key: {'s0', 's1'}}: per arm, each sentence vector minus the document's mean over every sentence of its drawn
    paragraphs (agreed or not), then the paragraph's mean, in float64."""
    got = {}
    for arm in ('s0', 's1'):
        allv = np.array([v for e in sent.values() for v in e[arm]], np.float64)
        mean = allv.mean(0)
        for k, e in sent.items():
            got.setdefault(k, {})[arm] = np.mean(np.array(e[arm], np.float64) - mean, axis=0)
    return got


def context_features(docs, tok, encoder, limit=LIMIT, tick=None) -> tuple[dict, dict]:
    """({(doc, (section key, paragraph)): {'s0', 's1', 'windowed'}}, counts), one document at a time."""
    feats, c = {}, Counter()
    for doc in docs:
        sent = encode_document(doc, tok, encoder, limit, tick)
        for k, v in paragraph_features(sent).items():
            feats[(doc['doc'], k)] = {**v, 'windowed': sent[k]['windowed']}
            c['paragraphs'] += 1
            c['sentences'] += len(sent[k]['s0'])
        if tick:
            tick('document', 1)
    return feats, dict(c)


# --- 4. the reading --------------------------------------------------------------------------------------------------

def reading_rule(halves) -> dict:
    """Row ZP-02's readings, the first that matches. Per half read as test: the kill is kappa(S1) minus kappa(S0)
    under 0.05 on the point estimate, or the low end of its paired 95 % interval at or under 0; the pass is D-051's
    (S1 0.40 or more and 0.10 or more above A, point estimates). Context recovers the zones (pass in both halves and
    killed in neither); context adds nothing to the probe (killed in both); context adds, not to the bar (killed in
    neither); cannot tell at this size (one half killed). With the pass in both halves and a kill in one or both, the
    kill's reading labelled "S1 meets the pass bars without a gain over S0". Every bar at 9 decimals."""
    passes = [_r(h['s1']) >= PASS_KAPPA and _r(h['s1'] - h['a']) >= PASS_MARGIN for h in halves]
    killed = [_r(h['diff']) < MIN_GAIN or _r(h['diff_lo']) <= 0 for h in halves]
    labels = [ALWAYS]
    if all(passes) and not any(killed):
        reading = READINGS[0]
    elif all(killed):
        reading = READINGS[1]
    elif not any(killed):
        reading = READINGS[2]
    else:
        reading = READINGS[3]
    if all(passes) and any(killed):
        labels.append(PASS_WITHOUT_GAIN)
    return {'reading': reading, 'labels': labels, 'pass_by_half': passes, 'kill_by_half': killed}


def _strip_choice(out: dict) -> dict:
    """probe_direction's output without its choice of a best arm, its curve and what rests on that choice."""
    for k in ('best', 'selection', 'best_minus_A', 'learning_curve', 'one_zone_against_rest',
              'confusion_agreed_by_predicted', 'D_minus_B', 'A_plus_P_minus_A'):
        out.pop(k, None)
    return out


def rederive(have: dict, results: dict, h: int) -> dict:
    """ZP-01's test kappas of A, B and D trained on half ``h``, recomputed against its results.json; a difference
    over 0.0001 stops the run."""
    want = results['probe']['directions'][h]['arms']
    got = {}
    for a in ('A', 'B', 'D'):
        d = _r(abs(have[a]['kappa'] - want[a]['kappa']))
        got[a] = {'recomputed': have[a]['kappa'], 'zp01': want[a]['kappa'], 'difference': d}
        if d > TOL:
            raise SystemExit(f'stopped: re-derivation: arm {a} trained on half {h} differs from ZP-01 by {d}')
    return got


def _groups(items, arms, order, h, groups, draws) -> dict:
    """S0, S1 and S1 minus S0 (paired, same resamples) on the test paragraphs in and out of each group."""
    k = len(order)
    idx = {m: i for i, m in enumerate(order)}
    y = np.array([idx[it['label']] for it in items], int)
    tr = np.flatnonzero([it['half'] == h for it in items])
    te = np.flatnonzero([it['half'] != h for it in items])
    tdocs = sorted({items[i]['doc'] for i in te})
    dense = {d: j for j, d in enumerate(tdocs)}
    doc = np.array([dense[items[i]['doc']] for i in te], int)
    C = mz.resample_counts(len(tdocs), draws, zp.SEED_BOOT)
    yt = np.array([order[i] for i in y[te]], object)
    pred = {}
    for a in ('S0', 'S1'):
        Xtr, Xte = zp._builder(arms[a])(tr, te)
        pred[a] = np.array([order[i] for i in zp.fit_predict(Xtr, y[tr], Xte, k)], object)
    out = {}
    for name, mask in groups.items():
        m = np.asarray(mask, bool)[te]
        for side, sel in ((name, m), (f'not {name}', ~m)):
            res = {a: mz.kappa_with_ci(list(pred[a][sel]), list(yt[sel]), doc[sel], C) for a in ('S0', 'S1')}
            out[side] = {'test_paragraphs': int(sel.sum()),
                         **{a: {'kappa': r['kappa'], 'ci': r['ci']} for a, r in res.items()},
                         'S1_minus_S0': mz.diff_ci(res['S1'], res['S0'])}
    return out


def rederive_first(items, arms: dict, order, results: dict, draws=DRAWS) -> list:
    """The re-derivation of ZP-01's A, B and D in both directions on B and D alone (no S0 or S1 needed), run
    before any embedding; stops on a difference."""
    return [rederive(zp.probe_direction(items, {a: arms[a] for a in ('B', 'D')}, order, h, draws)['arms'],
                     results, h) for h in (0, 1)]


def analyse(items, arms: dict, order, results: dict, groups: dict, draws=DRAWS, stage=None) -> dict:
    """Both directions through ZP-01's probe code: A, B, D (re-derived against ZP-01's results), S0, S1 and S1 with
    the profile; the paired differences; the groups; the 5-fold by document; the reading. ``stage(name)`` is
    called at each stage boundary."""
    stage = stage or (lambda name: None)
    use = {a: arms[a] for a in ('B', 'D', 'S0', 'S1')}
    if 'P' in arms:
        use['S1+P'] = np.hstack([arms['S1'], arms['P']])
    dirs, halves, red = [], [], []
    for h in (0, 1):
        stage(f'probe direction {h}')
        out = zp.probe_direction(items, use, order, h, draws)
        res = out.pop('_res')
        red.append(rederive(out['arms'], results, h))
        _strip_choice(out)
        out['S1_minus_S0'] = mz.diff_ci(res['S1'], res['S0'])
        out['S0_minus_B'] = mz.diff_ci(res['S0'], res['B'])
        out['S1_minus_B'] = mz.diff_ci(res['S1'], res['B'])
        out['S1_minus_D'] = mz.diff_ci(res['S1'], res['D'])
        if 'S1+P' in res:
            out['S1_plus_P_minus_S1'] = mz.diff_ci(res['S1+P'], res['S1'])
        stage(f'groups, direction {h}')
        out['groups'] = _groups(items, arms, order, h, groups, draws)
        dirs.append(out)
        halves.append({'s1': res['S1']['kappa'], 's0': res['S0']['kappa'], 'a': res['A']['kappa'],
                       'diff': out['S1_minus_S0']['point'], 'diff_lo': out['S1_minus_S0']['ci'][0],
                       's1_ci': res['S1']['ci'], 's0_ci': res['S0']['ci'], 'diff_ci': out['S1_minus_S0']['ci']})
    idx = {m: i for i, m in enumerate(order)}
    y = np.array([idx[it['label']] for it in items], int)
    docs = [it['doc'] for it in items]
    stage('5-fold')
    five = {a: zp.fold_kappa(zp._builder(arms[a]), y, docs, len(order)) for a in ('S0', 'S1')}
    return {'directions': dirs, 'halves': halves, 'rederivation': red, 'five_fold_all_agreed': five,
            'reading': reading_rule(halves)}


# --- 5. ZP-01's labels, the exact-lines split and the plan of passes --------------------------------------------------

def exact_lines(out, wins) -> dict:
    """{(section key, paragraph): True when both readers' accepted replies for it had exactly n non-empty lines, n
    being the paragraphs the job asked about}, for every paragraph with an outcome from both readers. The accepted
    reply of a job is its logged ``reply`` line (a parsed one) whose labels the outcome carries."""
    w_of = {(k[0], k[1], wi): w for k, wi, w in wins}
    reply, flag = {}, defaultdict(dict)
    for name in ('first.jsonl', 'rest.jsonl'):
        for r in mz._log(Path(out) / name):
            if r.get('event') == 'reply':
                reply[r['key']] = r
    for name in ('first.jsonl', 'rest.jsonl'):
        for r in mz._log(Path(out) / name):
            if r.get('event') != 'outcome' or r['key'] not in reply or reply[r['key']]['labels'] != r['labels']:
                continue
            sk = tuple(r['section'])
            a, b = r['chunk']
            n = sum(1 for line in str(reply[r['key']]['reply']).splitlines() if line.strip())
            for j in range(a, b):
                flag[((sk[0], sk[1]), w_of[sk]['drawn'][j])][r['provider']] = n == b - a
    return {k: all(v.get(p, False) for p in zp.MODELS) for k, v in flag.items() if len(v) == len(zp.MODELS)}


def agreed_of(got, order) -> tuple[list, list]:
    """(paragraphs both readers answered, [(paragraph, zone)] agreed), in draw order, as ZP-01's read builds them."""
    both = [x for x in order if got['minimax'].get(x) is not None and got['deepseek'].get(x) is not None]
    return both, [(x, got['minimax'][x]) for x in both if got['minimax'][x] == got['deepseek'][x]]


def zp01_plan(root, zp01_out) -> dict:
    """ZP-01's freeze and labels (its own functions, its hash checks) and the plan of passes: for every document that
    holds an agreed paragraph, each drawn section's frame sentences in order with every drawn paragraph needed."""
    f, record, paths, zsrc, secs, drawn, wins = zp._setup(root, zp01_out)
    got = zp.collect_labels(zp01_out, wins)
    order = zp.draw_order(drawn)
    both, agreed = agreed_of(got, order)
    adocs = {x[0][0] for x, _ in agreed}
    use = [(k, v) for k, v in drawn if k[0] in adocs]
    want = {i for k, _ in use for i in secs[k]['sentences']}
    text = {r['sentence_id']: r['text'] for r in ec.read_jsonl(paths['frame.jsonl']) if r['sentence_id'] in want}
    by_doc = defaultdict(list)
    for k, v in use:
        ids = zp.paragraph_ids(secs[k])
        sents = list(secs[k]['sentences'])
        pos = {i: n for n, i in enumerate(sents)}
        pars = {p: (pos[ids[p][0]], pos[ids[p][-1]] + 1) for p in ids}
        by_doc[k[0]].append({'key': k[1], 'texts': [text[i] for i in sents], 'pars': pars, 'need': list(v)})
    docs = [{'doc': d, 'sections': by_doc[d]} for d in sorted(by_doc)]
    return {'freeze': f, 'record': record, 'paths': paths, 'zsrc': zsrc, 'secs': secs, 'drawn': drawn,
            'wins': wins, 'order': order, 'labels': got, 'both': both, 'agreed': agreed, 'docs': docs}


def zp01_features(root, plan: dict, ep52=None) -> dict:
    """Arms A (as items), B, P and D of ZP-01's agreed paragraphs, built as ``zone_probe.read_stage`` builds them."""
    record, paths, secs, drawn = plan['record'], plan['paths'], plan['secs'], plan['drawn']
    halves, order, agreed = plan['freeze']['halves'], plan['order'], plan['agreed']
    pos_of = {x: i for i, x in enumerate(order)}
    adocs = {x[0][0] for x, _ in agreed}
    ids = {x: zp.paragraph_ids(secs[x[0]])[x[1]] for x, _ in agreed}
    want = {i for v in ids.values() for i in v}
    meta = {r['sentence_id']: (float(r['pos']), r['text']) for r in ec.read_jsonl(paths['frame.jsonl'])
            if r['sentence_id'] in want}
    cv = mz.centred_vectors(paths['vectors'], paths['frame.jsonl'], want)
    views = zp.section_views(paths['converted_sources'], paths['frame.jsonl'], secs,
                             [(k, v) for k, v in drawn if k[0] in adocs])
    area_of = mz.areas_of(paths['frame.jsonl'])
    if ep52 is None:
        ep52 = lambda sids: mz.ep52_scores(record, root, sids)  # noqa: E731
    scores, ep_counts = ep52(sorted(want))
    items, B, P = [], [], []
    for x, z in agreed:
        (d, sk), par = x
        s = secs[(d, sk)]
        sids = ids[x]
        text = ' '.join(meta[i][1] for i in sids)
        B.append(np.mean([cv[i] for i in sids], axis=0))
        prof = [scores[i] for i in sids if i in scores]
        P.append(np.mean(prof, axis=0) if prof else np.zeros(mz.EP_DIMENSIONS))
        items.append({'doc': d, 'half': halves[d], 'area': area_of[d], 'label': z,
                      'par_third': mz.ordinal_bin(s['paragraphs'].index(par), len(s['paragraphs']), 3),
                      'doc_bin': min(int(np.mean([meta[i][0] for i in sids]) * 10), 9),
                      'heading': views[(d, sk)]['heading'], 'frame_n': len(sids), 'words': len(text.split()),
                      'order': pos_of[x]})
    B, P = np.array(B), np.array(P)
    return {'items': items, 'arms': {'B': B, 'P': P, 'D': np.hstack([B, P])}, 'ep52': ep_counts}


# --- 6. record, inputs, model ----------------------------------------------------------------------------------------

def _load_json(path) -> dict:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_record(record_root=None) -> tuple[dict, Path]:
    from experiments import preregistration
    root = Path(record_root or HERE / 'preregistration')
    try:
        rec = preregistration.require_confirmed(GATE, root=root)
    except preregistration.PreregistrationError as exc:
        raise SystemExit(f'refused: {exc}') from exc
    return rec, root / f'{GATE}.json'


def _rule(record, *path):
    o = record.get('rules') or {}
    for p in path:
        o = (o or {}).get(p) if isinstance(o, dict) else None
    return o


def check_inputs(record: dict, root) -> dict:
    """Hash-check ZP-01's files (``inputs``: 'zp01 <file>') and record zone_probe; returns {name: path}."""
    ins = record.get('inputs') or {}
    names = [f'zp01 {n}' for n in ZP01_FILES] + ['zone_probe record']
    missing = [n for n in names if not isinstance(ins.get(n), dict)]
    if missing:
        raise SystemExit(f'refused: the record names no input {missing}')
    paths = {n: mz.check_entry(n, ins[n], root) for n in names}
    if paths['zone_probe record'].resolve() != (HERE / 'preregistration' / 'zone_probe.json').resolve():
        raise SystemExit('refused: the record\'s zone_probe record is not the one zone_probe reads')
    if len({paths[f'zp01 {n}'].parent for n in ZP01_FILES}) != 1:
        raise SystemExit('refused: ZP-01\'s files are not in one folder')
    return paths


def check_model(record: dict) -> Path:
    """The model folder (``rules.arms.model_dir``) and its three files at the record's sha256 (``model_files``)."""
    d, files = _rule(record, 'arms', 'model_dir'), _rule(record, 'arms', 'model_files')
    if not d or not isinstance(files, dict) or set(files) != set(MODEL_FILES):
        raise SystemExit('refused: the record names no rules.arms.model_dir and model_files')
    for n, want in files.items():
        p = Path(d) / n
        if not p.is_file() or ec.sha256(p) != want:
            raise SystemExit(f'refused: model file {n} differs from the record')
    return Path(d)


class StateEncoder:
    """BGE-M3's ``last_hidden_state`` of one sequence, every token kept (its own onnxruntime session, 2 threads)."""

    def __init__(self, model_dir, threads=2):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads, o.inter_op_num_threads = threads, 1
        o.add_session_config_entry('session.intra_op.allow_spinning', '0')
        self._s = ort.InferenceSession(str(Path(model_dir) / 'model.onnx'), o, providers=['CPUExecutionProvider'])

    def __call__(self, ids) -> np.ndarray:
        x = np.asarray([ids], np.int64)
        return self._s.run(['last_hidden_state'], {'input_ids': x, 'attention_mask': np.ones_like(x)})[0][0]


def tokenizer_of(model_dir):
    import tokenizers
    return tokenizers.Tokenizer.from_file(str(Path(model_dir) / 'tokenizer.json'))


# --- 7. count, timed sample, freeze ------------------------------------------------------------------------------------

def plan_counts(plan: dict, tok, limit=LIMIT) -> dict:
    """Part 1's counts on token ids only: sentences to embed alone, context passes, tokens, sections windowed,
    drawn paragraphs and documents, the labels and the exact-lines groups. Counts only."""
    c = Counter()
    sizes = []
    for doc in plan['docs']:
        for sec in doc['sections']:
            got = section_counts(sec, tok, limit)
            sizes += got.pop('pass_sizes')
            for k in ('largest_pass', 'largest_alone'):
                c[k] = max(c[k], got.pop(k, 0))
            c.update(got)
            c['sections'] += 1
            c['paragraphs'] += len(sec['need'])
    exact = exact_lines(plan['freeze_out'], plan['wins']) if plan.get('freeze_out') else {}
    agreed = [x for x, _ in plan['agreed']]
    out = {'documents': len(plan['docs']), 'sections': c['sections'], 'drawn_paragraphs_needed': c['paragraphs'],
           'sentences_to_embed_alone': c['sentences'], 'context_passes': c['passes'],
           'whole_section_passes': c['passes'] - c['windowed_passes'], 'window_passes': c['windowed_passes'],
           'sections_windowed': c['windowed'], 'paragraphs_from_a_window': c['windowed_paragraphs'],
           'tokens_in_all_passes': c['tokens_in_passes'], 'tokens_at_the_largest_pass': c['largest_pass'],
           'tokens_alone_all': c['tokens_alone'], 'tokens_at_the_largest_sentence': c['largest_alone'],
           'sentences_with_differing_token_ids': c['differing'], 'tokens_straddling_two_sentences': c['straddling'],
           'sentences_with_no_s0_token': c['no_s0_token'], 'sentences_with_no_s1_token': c['no_s1_token'],
           'passes_over_4096_tokens': sum(s > 4096 for s in sizes), 'passes_over_2048_tokens': sum(s > 2048 for s in sizes),
           'drawn_paragraphs': len(plan['order']), 'drawn_documents': len({x[0][0] for x in plan['order']}),
           'both_answered': len(plan['both']), 'agreed': len(agreed),
           'agreed_documents': len({x[0][0] for x in agreed}),
           'agreed_per_half': {str(h): sum(plan['freeze']['halves'][x[0][0]] == h for x in agreed) for h in (0, 1)},
           'exact_lines': {'agreed_exact': sum(bool(exact.get(x)) for x in agreed),
                           'agreed_other': sum(not exact.get(x) for x in agreed),
                           'both_answered_exact': sum(bool(exact.get(x)) for x in plan['both']),
                           'both_answered_other': sum(not exact.get(x) for x in plan['both'])}}
    return out


def timed_sample(docs, tok, encoder, n_passes=SAMPLE_PASSES, n_sentences=SAMPLE_SENTENCES, seed=SEED_SAMPLE) -> dict:
    """Times at most ``n_passes`` context passes (the largest and the rest drawn by ``default_rng(seed)``) and
    ``n_sentences`` sentences alone; states discarded, nothing stored. The run's estimate: pass seconds fitted as
    c1 n + c2 n^2 over the sample's token counts and summed over every pass; sentences at the sample's mean."""
    passes, sents = [], []
    for doc in docs:
        for sec in doc['sections']:
            for ps in passes_of(sec['texts'], sec['pars'], sec['need'], tok):
                passes.append((sec, ps))
            sents += [sec['texts'][s] for p in sec['need'] for s in range(*sec['pars'][p])]
    rng = np.random.default_rng(seed)
    big = max(range(len(passes)), key=lambda i: passes[i][1]['tokens'])
    rest = [i for i in rng.permutation(len(passes)) if i != big][:n_passes - 1]
    timed = []
    for i in [big] + rest:
        sec, ps = passes[i]
        ids = tok.encode(' '.join(sec['texts'][ps['a']:ps['b']])).ids
        t0 = time.perf_counter()
        st = encoder(list(ids))
        timed.append((len(ids), time.perf_counter() - t0))
        del st
    pick = rng.permutation(len(sents))[:n_sentences]
    t0 = time.perf_counter()
    for i in pick:
        del_ = encoder(list(tok.encode(sents[i]).ids))
        del del_
    per_sentence = (time.perf_counter() - t0) / max(len(pick), 1)
    n = np.array([x for x, _ in timed], float)
    t = np.array([y for _, y in timed])
    coef, *_ = np.linalg.lstsq(np.stack([n, n * n], 1), t, rcond=None)
    all_n = np.array([ps['tokens'] for _, ps in passes], float)
    est_passes = float(np.sum(np.maximum(coef[0] * all_n + coef[1] * all_n ** 2, 0)))
    return {'passes_timed': len(timed), 'sentences_timed': int(len(pick)),
            'largest_pass_tokens': int(n[0]), 'largest_pass_seconds': float(t[0]),
            'sample_pass_tokens': int(n.sum()), 'sample_pass_seconds': float(t.sum()),
            'seconds_per_sentence_alone': per_sentence, 'fit_seconds': {'per_token': float(coef[0]),
                                                                        'per_token_squared': float(coef[1])},
            'estimate_seconds_passes': est_passes, 'estimate_seconds_sentences': per_sentence * len(sents),
            'estimate_seconds_embedding': est_passes + per_sentence * len(sents),
            'peak_memory_kb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def _plan_from(record, root):
    paths = check_inputs(record, root)
    zout = paths['zp01 freeze.json'].parent
    plan = zp01_plan(root, zout)
    plan['freeze_out'] = zout
    return paths, plan


def _real_zp01(record, root):
    """read's ZP-01 loader: a zero-argument callable giving {'items', 'arms' (B, P, D), 'zones', 'results' (ZP-01's
    results.json), 'keys' (feature keys in ZP-01's agreed order), 'docs' (the plan of passes), 'groups' ({'exact':
    per item}), 'counts' (the exact-lines split)}, from ZP-01's own functions and its hash-checked files."""
    def load():
        paths, plan = _plan_from(record, root)
        feats = zp01_features(root, plan)
        agreed = plan['agreed']
        exact = exact_lines(plan['freeze_out'], plan['wins'])
        flags = [bool(exact.get(x)) for x, _ in agreed]
        return {'items': feats['items'], 'arms': feats['arms'],
                'zones': list(plan['zsrc']['zones']) + [zp.OTHER],
                'results': _load_json(paths['zp01 results.json']),
                'keys': [(d, (sk, par)) for ((d, sk), par), _ in agreed], 'docs': plan['docs'],
                'groups': {'exact': flags},
                'counts': {'ep52': feats.get('ep52'),
                           'exact_lines': {'agreed_exact': sum(flags), 'agreed_other': len(flags) - sum(flags)}}}
    return load


def count(root, record_file, tokenizer=None, encoder=None, timed=False) -> dict:
    """Part 1's counts (and, with ``timed``, the timed sample); nothing written."""
    record = _load_json(record_file)
    model_dir = check_model(record)
    paths, plan = _plan_from(record, root)
    tok = tokenizer or tokenizer_of(model_dir)
    got = {'counts': plan_counts(plan, tok, _rule(record, 'context', 'token_limit') or LIMIT)}
    if timed:
        got['timed_sample'] = timed_sample(plan['docs'], tok, encoder or StateEncoder(model_dir))
    return got


def check_counts(have: dict, want):
    """The freeze stops when its counts differ from the record's ``rules.counts``."""
    if not isinstance(want, dict) or not isinstance(want.get('context_passes'), int):
        raise SystemExit('refused: the record carries no rules.counts.context_passes')
    diff = {k: {'derived': have.get(k), 'record': v} for k, v in want.items() if have.get(k) != v}
    if diff:
        raise SystemExit(f'stopped: the counts differ from the record {diff}')


def freeze(root, out, record_file=None, write=True, record_root=None, tokenizer=None) -> dict:
    """Checks (inputs, ZP-01's freeze and labels, model files), the counts against the record (stop on a
    difference), the 1 % stop; writes ``freeze.json`` once. With ``record_file`` (the draft) only the dry check."""
    out = Path(out)
    if record_file is not None:
        if write:
            raise SystemExit('refused: a draft record is for the dry check only (--counts-only)')
        record, rpath = _load_json(record_file), Path(record_file)
    else:
        record, rpath = load_record(record_root)
    if record.get('gate') != GATE:
        raise SystemExit(f'refused: the record is not {GATE}')
    if write and (out / 'freeze.json').exists():
        raise SystemExit('refused: a freeze exists; one freeze only')
    model_dir = check_model(record)
    paths, plan = _plan_from(record, root)
    limit = _rule(record, 'context', 'token_limit')
    if limit != LIMIT:
        raise SystemExit(f'refused: the record\'s token limit {limit} is not the harness\'s {LIMIT}')
    counts = plan_counts(plan, tokenizer or tokenizer_of(model_dir), limit)
    check_no_token(counts['sentences_with_no_s0_token'], counts['sentences_with_no_s1_token'])
    check_differing(counts['sentences_with_differing_token_ids'], counts['sentences_to_embed_alone'])
    if write or isinstance(_rule(record, 'counts', 'context_passes'), int):
        check_counts(counts, _rule(record, 'counts'))
    rec = {'row': ROW, 'gate': GATE, 'record_sha256': ec.sha256(rpath), 'harness_sha256': ec.sha256(Path(__file__)),
           'code_sha256': mz._code_hashes(), 'counts': counts, 'token_limit': limit,
           'inputs_sha256': {k: record['inputs'][k]['sha256'] for k in paths},
           'model_files': _rule(record, 'arms', 'model_files'), 'frozen_at': mz._now()}
    if write:
        _write_atomic(out, 'freeze.json', rec)
    return rec


# --- 8. read (part 2, once) ------------------------------------------------------------------------------------------

def _frozen_checks(record, rpath, out, root):
    f = mz._load(out, 'freeze.json')
    if ec.sha256(Path(__file__)) != f.get('harness_sha256'):
        raise SystemExit('refused: this script differs from the freeze')
    bad = [k for k, v in (f.get('code_sha256') or {}).items() if not (REPO / k).is_file() or ec.sha256(REPO / k) != v]
    if bad:
        raise SystemExit(f'refused: code differs from the freeze: {bad}')
    if ec.sha256(rpath) != f.get('record_sha256'):
        raise SystemExit('refused: the record differs from the freeze')
    check_model(record)
    check_inputs(record, root)


def _progress_line(msg):
    print(msg, file=sys.stderr, flush=True)


def _write_atomic(out, name, obj):
    """``moves_zones._write``'s JSON, written to a temp file in the same folder and renamed over ``name``."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f'.{name}.', suffix='.tmp', dir=out)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps(obj, indent=1, ensure_ascii=False, default=float))
        os.replace(tmp, out / name)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _save_npz_atomic(out, name, **arrays):
    out = Path(out)
    fd, tmp = tempfile.mkstemp(prefix=f'.{name}.', suffix='.tmp', dir=out)
    try:
        with os.fdopen(fd, 'wb') as fh:
            np.savez(fh, **arrays)
        os.replace(tmp, out / name)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _feature_stamp(out, rpath) -> dict:
    """What features.json holds beside the features' own sha256: the sha256 of freeze.json and of the confirmed
    record, and the code hashes the freeze holds."""
    f = mz._load(out, 'freeze.json')
    return {'freeze_sha256': ec.sha256(Path(out) / 'freeze.json'), 'record_sha256': ec.sha256(rpath),
            'harness_sha256': f.get('harness_sha256'), 'code_sha256': f.get('code_sha256') or {}}


def _reuse_features(out, rpath, keys, items) -> dict | None:
    """The stored features of an interrupted run when features.npz and features.json are both there and every hash
    still holds (the features, the freeze, the record, the code); None when neither is there; stops otherwise."""
    have = [(Path(out) / n).exists() for n in ('features.npz', 'features.json')]
    if not any(have):
        return None
    if not all(have):
        raise SystemExit('stopped: features.npz and features.json must both be there to reuse stored features')
    stored = _load_json(Path(out) / 'features.json')
    if ec.sha256(Path(out) / 'features.npz') != stored.get('features_sha256'):
        raise SystemExit('stopped: features.npz differs from features.json; stored features not reused')
    now = _feature_stamp(out, rpath)
    for k in ('freeze_sha256', 'record_sha256', 'harness_sha256', 'code_sha256'):
        if stored.get(k) != now[k]:
            raise SystemExit(f'stopped: stored features: {k} differs from the current one; not reused')
    if stored.get('harness_sha256') is not None and ec.sha256(Path(__file__)) != stored['harness_sha256']:
        raise SystemExit('stopped: stored features: this script differs from the one that stored them')
    bad = [k for k, v in stored['code_sha256'].items() if not (REPO / k).is_file() or ec.sha256(REPO / k) != v]
    if bad:
        raise SystemExit(f'stopped: stored features: code differs: {bad}')
    z = np.load(Path(out) / 'features.npz')
    if list(z['order']) != [it['order'] for it in items] or len(z['S0']) != len(keys):
        raise SystemExit('stopped: stored features: their paragraphs are not the agreed paragraphs of this plan')
    return {'S0': z['S0'], 'S1': z['S1'], 'windowed': [bool(x) for x in z['windowed']],
            'feature_counts': stored.get('feature_counts', {})}


class _Heartbeat:
    """A daemon thread printing a line (stage, counts, seconds; never text or ids) at least every ``every`` s."""

    def __init__(self, say, state, t0, every):
        self._say, self._state, self._t0, self._every = say, state, t0, every
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, name='zone_context_heartbeat', daemon=True)

    def _run(self):
        while not self._stop.wait(self._every):
            st = self._state
            self._say(f'zone_context: heartbeat, stage {st["stage"]}, passes {st["pass"]}/{st["n_pass"]}, '
                      f'sentences {st["sentence"]}, {int(time.time() - self._t0)} s')

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


def read_stage(root, out, record_root=None, tokenizer=None, encoder=None, zp01=None, draws=DRAWS, checks=None,
               progress=None, heartbeat=PROGRESS_SECONDS) -> dict:
    """Part 2: refuses without the confirmed record and a freeze, and a second run; hash checks; ZP-01's features
    and the re-derivation of its A, B and D (stops on a difference) before any embedding; S0 and S1, one document
    and one pass at a time; ``features.npz`` and ``features.json`` stored atomically right after the embedding (an
    interrupted run's are reused when every hash holds, and stop the run when one differs); the reading; and
    ``results.json`` with peak memory and seconds. A stage line at every stage boundary and a heartbeat at least
    every ``heartbeat`` seconds to stderr."""
    t0 = time.time()
    out = Path(out)
    record, rpath = load_record(record_root)
    if (out / 'results.json').exists():
        raise SystemExit('refused: results.json exists; one run only')
    if not (out / 'freeze.json').exists():
        raise SystemExit('refused: no freeze.json')
    (checks or _frozen_checks)(record, rpath, out, root)
    model_dir = _rule(record, 'arms', 'model_dir')
    tok = tokenizer or tokenizer_of(model_dir)
    say = progress or _progress_line
    state = Counter(stage='start', n_pass='?')

    def stage(name):
        state['stage'] = name
        say(f'zone_context: stage {name}, {int(time.time() - t0)} s')

    with _Heartbeat(say, state, t0, heartbeat):
        stage('ZP-01 features')
        data = (zp01 or _real_zp01(record, root))()
        stage('re-derivation')
        rederive_first(data['items'], data['arms'], data['zones'], data['results'], draws)
        keys = data['keys']
        stage('pass count')
        n_docs = len(data['docs'])
        n_pass = sum(len(passes_of(s['texts'], s['pars'], s['need'], tok)) for d in data['docs']
                     for s in d['sections'])
        state['n_pass'] = n_pass
        stored = _reuse_features(out, rpath, keys, data['items'])
        if stored is not None:
            stage('embedding skipped: reusing the stored features (every hash equal)')
            S0, S1, windowed, fcounts = stored['S0'], stored['S1'], stored['windowed'], stored['feature_counts']
        else:
            stage(f'embedding, {n_pass} passes')
            enc = encoder or StateEncoder(model_dir)
            last = [None]

            def tick(kind, n):
                state[kind] += n
                now = time.time()
                if last[0] is None or now - last[0] >= PROGRESS_SECONDS:
                    last[0] = now
                    say(f'zone_context: document {state["document"] + 1}/{n_docs}, passes {state["pass"]}/{n_pass}, '
                        f'sentences {state["sentence"]}, {int(now - t0)} s')
            feats, fcounts = context_features(data['docs'], tok, enc, LIMIT, tick)
            S0 = np.array([feats[k]['s0'] for k in keys])
            S1 = np.array([feats[k]['s1'] for k in keys])
            windowed = [bool(feats[k]['windowed']) for k in keys]
            del feats
            out.mkdir(parents=True, exist_ok=True)
            _save_npz_atomic(out, 'features.npz', S0=S0, S1=S1, windowed=np.array(windowed, bool),
                             order=np.array([it['order'] for it in data['items']]))
            _write_atomic(out, 'features.json', {'features_sha256': ec.sha256(out / 'features.npz'),
                                                 **_feature_stamp(out, rpath), 'feature_counts': fcounts})
            stage(f'features stored, {len(keys)} agreed paragraphs')
        groups = dict(data['groups'])
        groups['windowed'] = windowed
        got = analyse(data['items'], {**data['arms'], 'S0': S0, 'S1': S1}, data['zones'], data['results'], groups,
                      draws, stage)
        res = {'row': ROW, 'agreed_labels': len(keys), 'feature_counts': fcounts, 'counts': data.get('counts', {}),
               **got, 'features_sha256': ec.sha256(out / 'features.npz'), 'features_reused': stored is not None,
               'peak_memory_kb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, 'seconds': time.time() - t0}
        _write_atomic(out, 'results.json', mz.strip(res))
        stage('written')
    return res


# --- command line ------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    s = {c: sub.add_parser(c) for c in ('count', 'freeze', 'read')}
    s['count'].add_argument('--record-file', required=True, help='the draft record (inputs and hashes)')
    s['count'].add_argument('--timed-sample', action='store_true', help='time a sample of passes; nothing stored')
    s['freeze'].add_argument('--counts-only', action='store_true', help='check and count; write nothing')
    s['freeze'].add_argument('--record-file', default=None, help='with --counts-only: the unconfirmed draft record')
    for c in s.values():
        c.add_argument('--root', required=True)
        c.add_argument('--record-root', default=None, help=argparse.SUPPRESS)
    for c in ('freeze', 'read'):
        s[c].add_argument('--out', required=True)
    a = p.parse_args(argv)
    if a.cmd == 'count':
        print(json.dumps(count(a.root, a.record_file, timed=a.timed_sample), default=float))
    elif a.cmd == 'freeze':
        if a.record_file and not a.counts_only:
            raise SystemExit('refused: --record-file only with --counts-only')
        got = freeze(a.root, a.out, record_file=a.record_file, write=not a.counts_only, record_root=a.record_root)
        print(json.dumps({'counts': got['counts']}, default=float))
    else:
        got = read_stage(a.root, a.out, a.record_root)
        print(json.dumps({'reading': got['reading']['reading'], 'agreed': got['agreed_labels']}, default=float))
    return 0


if __name__ == '__main__':
    sys.exit(main())
