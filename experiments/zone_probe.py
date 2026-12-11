"""ZP-01: a zone probe with enough labels (D-051 items 1 and 2; D-034; row ZP-01 of docs/todo-09-corpus.md).

Do the stored vectors predict the zone two LLM readers agree on, beyond position, heading, length and kind of
document? The row is the specification; the binding contract is the confirmed record
``experiments/preregistration/zone_probe.json`` (promoted by the planner from ``zone_probe.draft.json`` under
strong-model review). Every writing or calling stage refuses without it; ``count`` and ``freeze --counts-only`` read
the draft and write nothing. Everything a reader produces is LLM-built; no expert judges anything.

Callers, its own command line (the ZP-01 lanes; unwired by design otherwise)::

    python -m experiments.zone_probe count  --root ROOT --record-file DRAFT              (part 1: counts only)
    python -m experiments.zone_probe freeze --root ROOT --out OUT --counts-only --record-file DRAFT   (dry check)
    python -m experiments.zone_probe freeze --root ROOT --out OUT                        (part 2, confirmed record)
    python -m experiments.zone_probe smoke  --root ROOT --out OUT
    python -m experiments.zone_probe label  --root ROOT --out OUT
    OMP_NUM_THREADS=2 python -m experiments.zone_probe read --root ROOT --out OUT --model-dir M   (part 3)

``ROOT`` is the private output folder; ``OUT`` is private (``moves/zp01-r313``). Inputs and hashes come from the
record (``inputs`` and ``rules.rivals.ep52_scores.files``); a missing entry fails closed.

Reused without change: ``experiments.moves_zones`` (section table, prompt, renderer, parser, call counter, first
attempts before retries, kappa and document resamples, EP-52 scores, centred vectors), ``experiments.trial_provider``
(through ``moves_zones.fresh_factory``), ``service.review_placement.eligible_flags`` as
``experiments.planted_misplacement._eligible`` applies it, ``experiments.membership``.

Scale: the membership and the frame are streamed (per section only ids and sizes are kept, as MV-16); eligibility
is computed one document at a time; source texts are read for drawn sections only, one document at a time; the
sentence vectors are memory-mapped and read one drawn document's rows at a time. Arm C embeds drawn paragraphs
only, in batches. Untested bound: the read stage's peak memory with about 2,500 x 1,024 float64 per arm (about
20 MB each), stated in its results.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import moves_inventory as mi
from experiments import moves_zones as mz
from experiments import placement_recovery as pr
from experiments.membership import read_membership

GATE = 'zone_probe'
ROW = 'ZP-01'
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
MODELS = mz.MODELS  # ('minimax', 'deepseek')
OTHER = mz.OTHER

# population and draw (row ZP-01; the cap and the target are read from the record)
MIN_FRAME = 3
TARGET = 2500
WINDOW = 40  # frame sentences: MV-16's largest whole section; a longer section is shown in windows
FIRST_N = 400
LIMITS = {'minimax': mz.LIMITS['minimax'][1], 'deepseek': mz.LIMITS['deepseek'][1]}  # zoned paragraphs a call
SETTINGS = mz.SETTINGS_2  # MV-16: MiniMax timeout 300 s, 4,096 tokens, thinking disabled; DeepSeek unchanged
ATTEMPTS = mz.ATTEMPTS
SEED_HALVES, SEED_DRAW, SEED_BOOT, SEED_FOLD = 31301, 31302, 31303, 31304
DRAWS, FOLDS = 2000, 5

# bars (the evaluation's, adopted; D-051 item 2) and the planner's readings of them (row ZP-01)
PASS_KAPPA, PASS_MARGIN, KILL_KAPPA, KILL_N, EARLY_KZ, UNANSWERED_MAX = 0.40, 0.10, 0.25, 1500, 0.50, 0.10
CURVE = (125, 250, 500, 1000)
EMBEDDING_ARMS = ('B', 'C', 'D')  # this order is the tie rule: equal 5-fold kappas go to the earlier arm
ARMS = ('A', 'B', 'C', 'D', 'E')
ENGINEERING = 'engineering'
ALWAYS = 'LLM-built labels, agreed by two readers; no expert judgment; one draw'
READINGS = ('instrument unsteady', 'readers do not agree on eligible paragraphs', 'zones recovered from the vectors',
            'zones not recovered from the vectors', 'cannot tell at this size')
INCLUDES_0 = 'interval of the difference to A includes 0'

INPUT_KEYS = ('frame.jsonl', 'vectors', 'membership', 'mv10_freeze', 'mv16_freeze', 'zones_freeze', 'zone_file',
              'converted_sources')
LOGS = ('smoke.jsonl', 'first.jsonl', 'rest.jsonl')
EPS = 1e-9


def _r(x: float) -> float:
    return round(float(x), 9)


# --- 1. population ------------------------------------------------------------------------------------------------

def paragraph_ids(sec: dict) -> dict:
    """{membership paragraph: [frame sentence ids]} of one section of ``moves_zones.sections_of``."""
    it, out = iter(sec['sentences']), {}
    for p in sec['paragraphs']:
        out[p] = [next(it) for _ in range(sec['frame_size'][p])]
    return out


def spent_sections(*freezes) -> set:
    """The distinct sections of the development, main and re-read draws of MV-10's and MV-16's freezes."""
    out = set()
    for f in freezes:
        rec = json.loads(Path(f).read_text(encoding='utf-8'))
        out |= {tuple(k) for w in ('development', 'main', 'reread') for k in rec[w]}
    return out


def build_population(secs: dict, spent: set, flags_of) -> tuple[dict, dict]:
    """({section key: [population paragraphs in reading order]}, counts). A paragraph is in the population when it
    has 3 or more frame sentences, lies outside the spent sections and passes D-047's filter
    (``flags_of(doc_id)``: ``eligible_flags`` over the document's source paragraphs, indexed by the membership's
    paragraph number). Eligibility is computed one document at a time; a paragraph number beyond the source stops."""
    by_doc = defaultdict(list)
    for k in sorted(secs):
        by_doc[k[0]].append(k)
    pop, c = {}, Counter()
    for d, keys in by_doc.items():
        flags = None
        for k in keys:
            s = secs[k]
            keep = []
            for p in s['paragraphs']:
                c['mapped_paragraphs'] += 1
                if s['frame_size'][p] < MIN_FRAME:
                    c['paragraphs_under_3_frame_sentences'] += 1
                    continue
                if k in spent:
                    c['paragraphs_in_spent_sections'] += 1
                    continue
                flags = flags_of(d) if flags is None else flags
                if p >= len(flags):
                    raise SystemExit(f'stopped: eligibility: paragraph {p} beyond the source ({len(flags)})')
                if not flags[p]:
                    c['paragraphs_failing_the_filter'] += 1
                    continue
                keep.append(p)
            if keep:
                pop[k] = keep
    c['population_paragraphs'] = sum(len(v) for v in pop.values())
    c['population_sections'] = len(pop)
    c['population_documents'] = len({d for d, _ in pop})
    c['spent_sections'] = len(spent)
    return pop, dict(c)


def check_population(have: dict, want: dict):
    """The run stops, with no call, when the freeze counts another population than the record."""
    if not isinstance((want or {}).get('population_paragraphs'), int):
        raise SystemExit('stopped: the record carries no rules.population.count.population_paragraphs')
    diff = {k: {'derived': have.get(k), 'record': v} for k, v in want.items() if have.get(k) != v}
    if diff:
        raise SystemExit(f'stopped: the population differs from the record {diff}; no call')


def doc_counts(pop: dict, cap: int) -> dict:
    """{document: population paragraphs, capped at the per-document cap}."""
    n = Counter()
    for (d, _), pars in pop.items():
        n[d] += len(pars)
    return {d: min(v, cap) for d, v in sorted(n.items())}


def deal_halves(counts: dict, area_of: dict, seed=SEED_HALVES) -> dict:
    """{document: 0 or 1}, dealt once before the draw. Documents shuffled by ``default_rng(seed)``, then, kind by
    kind (areas sorted), taken by capped eligible paragraphs descending (ties in the shuffled order) and each given
    to the half with fewer of that kind's paragraphs so far (a tie to the half with fewer documents of the kind, then
    half 0); after each kind, its two halves are swapped when that lowers the overall difference of paragraphs."""
    rng = np.random.default_rng(seed)
    docs = sorted(counts)
    docs = [docs[i] for i in rng.permutation(len(docs))]
    out, total = {}, [0, 0]
    for a in sorted({area_of[d] for d in docs}):
        mine = sorted((d for d in docs if area_of[d] == a), key=lambda d: -counts[d])
        tot, n, got = [0, 0], [0, 0], {}
        for d in mine:
            h = min((0, 1), key=lambda k: (tot[k], n[k], k))
            got[d], tot[h], n[h] = h, tot[h] + counts[d], n[h] + 1
        if abs((total[0] + tot[1]) - (total[1] + tot[0])) < abs((total[0] + tot[0]) - (total[1] + tot[1])):
            got, tot = {d: 1 - h for d, h in got.items()}, [tot[1], tot[0]]
        out.update(got)
        total = [total[0] + tot[0], total[1] + tot[1]]
    return {d: out[d] for d in sorted(out)}


def draw(pop: dict, cap: int, target=TARGET, seed=SEED_DRAW) -> list:
    """[(section key, its population paragraphs)] in draw order: the sections sorted, permuted by
    ``default_rng(seed)``; walking the permutation, a section is taken whole when its document stays at or under
    ``cap`` paragraphs and the draw at or under ``target``; otherwise it is passed over (never split)."""
    keys = sorted(pop)
    rng = np.random.default_rng(seed)
    got, per_doc, total = [], Counter(), 0
    for i in rng.permutation(len(keys)):
        k = keys[i]
        n = len(pop[k])
        if per_doc[k[0]] + n > cap or total + n > target:
            continue
        got.append((k, list(pop[k])))
        per_doc[k[0]] += n
        total += n
    return got


def draw_order(drawn: list) -> list:
    """[(section key, paragraph)] in draw order: sections in draw order, paragraphs in reading order."""
    return [(k, p) for k, pars in drawn for p in pars]


# --- 2. what a reader sees ----------------------------------------------------------------------------------------

def windows(sec: dict, drawn, size=WINDOW) -> list:
    """The window rule. A section of at most ``size`` frame sentences is one window (shown whole, as MV-16). A
    longer one is cut, from the top, into consecutive windows of whole paragraphs of at most ``size`` frame
    sentences (a paragraph over ``size`` is a window alone). [{'pars': membership paragraphs, 'drawn': drawn ones}]"""
    drawn, pars = set(drawn), list(sec['paragraphs'])
    fs = sec['frame_size']
    groups = [pars] if sum(fs[p] for p in pars) <= size else []
    if not groups:
        cur, n = [], 0
        for p in pars:
            if cur and n + fs[p] > size:
                groups.append(cur)
                cur, n = [], 0
            cur.append(p)
            n += fs[p]
        groups.append(cur)
    return [{'pars': g, 'drawn': [p for p in g if p in drawn]} for g in groups]


def planned_calls(wins) -> dict:
    """First attempts per reader: each window's drawn paragraphs in consecutive chunks of at most 6 (MiniMax) or 12
    (DeepSeek), plus one smoke call per reader."""
    got = {p: sum(math.ceil(len(w['drawn']) / LIMITS[p]) for w in wins) for p in MODELS}
    got['smoke'] = len(MODELS)
    got['total'] = sum(got[p] for p in MODELS) + got['smoke']
    return got


def render_window(view: dict, window: dict, chunk: tuple) -> str:
    """The window as a reader sees it, by ``moves_zones.render_section`` (display ``n.``): the heading, then the
    section's source paragraphs from the window's first paragraph (from the section's start for the first window) up
    to the next window's first paragraph (to the end for the last). Only the window's drawn paragraphs at drawn
    positions ``chunk`` are numbered; every other paragraph is shown whole, unnumbered, as context.
    ``view``: {'heading', 'paragraphs': [{'text', 'frame': [texts], 'par': membership paragraph or None}]}."""
    paras = view['paragraphs']
    pos = {q['par']: i for i, q in enumerate(paras) if q.get('par') is not None}
    inside = set(window['pars'])
    first = pos[window['pars'][0]]
    if not any(q.get('par') is not None for q in paras[:first]):
        first = 0
    last = pos[window['pars'][-1]]
    end = next((i for i in range(last + 1, len(paras)) if paras[i].get('par') is not None
                and paras[i]['par'] not in inside), len(paras))
    drawn = set(window['drawn'])
    shown = [{'text': q['text'], 'frame': q['frame'] if q.get('par') in drawn else []} for q in paras[first:end]]
    return mz.render_section({'heading': view.get('heading'), 'paragraphs': shown}, 'zones', chunk, dot=True)


def window_prompt(view, window, chunk, rendered_zones) -> str:
    """MV-16's zone prompt unchanged, its ``{items}`` the window."""
    return mz.PROMPT_ZONE.replace('{zones}', rendered_zones).replace('{items}', render_window(view, window, chunk))


def section_views(conv, frame, secs, drawn: list) -> dict:
    """{section key: view} for the drawn sections: heading and source paragraphs (``annotation_sample._sections``,
    as MV-16), one document at a time; a drawn paragraph carries its frame texts and its membership number."""
    from experiments.annotation_sample import _sections
    want = {i for k, _ in drawn for i in secs[k]['sentences']}
    text = {r['sentence_id']: r['text'] for r in ec.read_jsonl(frame) if r['sentence_id'] in want}
    by_doc = defaultdict(list)
    for k, _ in drawn:
        by_doc[k[0]].append(k)
    views = {}
    for d, ks in sorted(by_doc.items()):
        paras = list(_sections((Path(conv) / d).read_text(encoding='utf-8'), {}))
        for k in ks:
            s = secs[k]
            ids = paragraph_ids(s)
            heading, mine = None, []
            for pi, (_, head, index, ptext) in enumerate(paras):
                if index == s['index']:
                    heading = head if heading is None else heading
                    mine.append({'text': ptext, 'par': pi if pi in ids else None,
                                 'frame': [text[i] for i in ids.get(pi, [])]})
            views[k] = {'heading': heading, 'paragraphs': mine}
    return views


# --- 3. labelling ---------------------------------------------------------------------------------------------------

def jobs_of(wins, phase) -> list:
    """(job key, reader, 'zones', (doc, section key, window), chunk) per chunk of drawn positions."""
    return [(f'{phase}:{p}:{k[0]}#{k[1]}:{wi}:{c[0]}', p, 'zones', (k[0], k[1], wi), c)
            for k, wi, w in wins for p in MODELS for c in mz.chunks(len(w['drawn']), LIMITS[p])]


def calls_so_far(out) -> int:
    return sum(r.get('event') == 'sent' for n in LOGS for r in mz._log(Path(out) / n))


def collect_labels(out, wins) -> dict:
    """{reader: {(section key, paragraph): zone or None}} for every paragraph a job with an outcome line covered;
    a paragraph never sent is absent."""
    w_of = {(k[0], k[1], wi): w for k, wi, w in wins}
    got = {p: {} for p in MODELS}
    for name in ('first.jsonl', 'rest.jsonl'):
        for r in mz._log(Path(out) / name):
            if r.get('event') != 'outcome':
                continue
            sk = tuple(r['section'])
            w = w_of[sk]
            a, b = r['chunk']
            for j, lab in zip(range(a, b), r['labels']):
                got[r['provider']][((sk[0], sk[1]), w['drawn'][j])] = lab
    return got


def first_checkpoint(a, b) -> dict:
    """On the first 400 paragraphs sent, in draw order: each reader's unanswered share (instrument unsteady over
    10 %, read first) and Kz on those both readers answered (the early stop under 0.50)."""
    n = len(a)
    share = {p: (sum(x is None for x in v) / n if n else 1.0) for p, v in zip(MODELS, (a, b))}
    both = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    kz = mz.k0(mi.kappa([x for x, _ in both], [y for _, y in both])) if both else 0.0
    unsteady = any(_r(s) > UNANSWERED_MAX for s in share.values())
    return {'paragraphs': n, 'both_answered': len(both), 'kz': kz, 'unanswered': share, 'unsteady': unsteady,
            'early_stop': _r(kz) < EARLY_KZ}


def logged_jobs(out) -> dict:
    """{job key: {'outcome': bool, 'sent': attempts logged as sent, 'labels': labels of a parsed reply or None}} from
    ``first.jsonl`` and ``rest.jsonl``. A sent attempt without a reply line counts: it was paid."""
    st = defaultdict(lambda: {'outcome': False, 'sent': 0, 'labels': None})
    for name in ('first.jsonl', 'rest.jsonl'):
        for r in mz._log(Path(out) / name):
            e, s = r.get('event'), st[r.get('key')]
            if e == 'outcome':
                s['outcome'] = True
            elif e == 'sent':
                s['sent'] = max(s['sent'], int(r['attempt']))
            elif e == 'reply':
                s['labels'] = r['labels']
    return st


def run_continued(out, name, jobs, make_prompt, parse, counter, model_factory, sleep=time.sleep) -> dict:
    """``moves_zones.run_ordered`` for one part, continuing from the logs (part 1b). A job with an outcome line is
    never sent again. A job without one: its attempts logged as sent count as made (also one with no reply line);
    with a parsed reply logged it gets its outcome with those labels; with 3 attempts made it gets its outcome
    unanswered; otherwise it goes on at its next attempt. Order as MV-16: the remaining first attempts, then the
    retries (attempt 2, or the next one, up to 3), in job order. The cap is the caller's counter (from the logs).
    Same calls, log lines and outcome lines as ``run_ordered`` on an empty log."""
    st = logged_jobs(out)
    lock = threading.Lock()
    fh = (Path(out) / name).open('a', encoding='utf-8')
    state, done = {}, set()

    def write(rec):
        with lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fh.flush()

    def outcome(j, labels, made):
        key, p, task, sk, c = j
        write({'event': 'outcome', 'key': key, 'provider': p, 'task': task, 'section': list(sk), 'chunk': list(c),
               'labels': labels, 'attempts': made})
        done.add(key)

    def job(j, first, last):
        key, p, task, sk, c = j
        n = c[1] - c[0]
        info = {'retryable': True}
        labels, tries = mz.call_with_retries(model_factory(p), make_prompt(j), lambda r, k: parse(j, r, k), n,
                                             counter, attempts=last, first=first, sleep=sleep, info=info,
                                             log=lambda rec: write({'key': key, 'provider': p, **rec}))
        made = tries if tries >= first else first - 1  # capped before this phase's first attempt
        state[key] = (labels, made, info['retryable'] and not counter.capped)
        if all(x is not None for x in labels) or last == ATTEMPTS or not state[key][2]:
            outcome(j, labels, made)

    try:
        fresh = []
        for j in jobs:
            s = st.get(j[0]) or {'outcome': False, 'sent': 0, 'labels': None}
            n = j[4][1] - j[4][0]
            if s['outcome']:
                done.add(j[0])
            elif s['labels'] is not None:
                outcome(j, s['labels'], s['sent'])
            elif s['sent'] >= ATTEMPTS:
                outcome(j, [None] * n, s['sent'])
            elif s['sent'] == 0:
                fresh.append(j)
            else:
                state[j[0]] = ([None] * n, s['sent'], True)
        with ThreadPoolExecutor(mz.WORKERS) as pool:
            list(pool.map(lambda j: job(j, 1, 1), fresh))
            again = [j for j in jobs if j[0] not in done and j[0] in state]
            list(pool.map(lambda j: job(j, state[j[0]][1] + 1, ATTEMPTS), again))
    finally:
        fh.close()
    return {'calls_total': counter.used, 'capped': counter.capped, 'jobs': len(jobs)}


def labelling(out, views, wins, order, zones, counter, model_factory=None, sleep=time.sleep, rendered=None) -> dict:
    """Part 2's calls. ``wins``: [(section key, window index, window)] in draw order; ``order``: draw order of
    paragraphs. First every job touching the first 400 paragraphs (first attempts, then retries, as MV-16), then the
    checkpoint (instrument unsteady before the early stop; only Kz and the unanswered shares are read), then, only if
    neither holds, the rest. Writes ``first.jsonl``, ``early.json``, ``rest.jsonl``. An interrupted run continues
    from its logs (``run_continued``); ``early.json`` is written once, only when every first-phase job has an
    outcome, and once written it is loaded, never recomputed, and its reading decides whether the rest runs."""
    out = Path(out)
    rendered = rendered if rendered is not None else '\n'.join(zones)
    names = [z for z in zones if z != OTHER]
    w_of = {(k[0], k[1], wi): w for k, wi, w in wins}
    first = set(order[:FIRST_N])

    def touches(j):
        sk, c = j[3], j[4]
        w = w_of[sk]
        return any(((sk[0], sk[1]), w['drawn'][i]) in first for i in range(*c))

    def prompt(j):
        return window_prompt(views[(j[3][0], j[3][1])], w_of[j[3]], j[4], rendered)

    def parse(j, reply, n):
        return mz.parse_labels(reply, n, names)
    jobs = jobs_of(wins, 'zp')
    one = [j for j in jobs if touches(j)]
    rest = [j for j in jobs if not touches(j)]
    factory = model_factory or mz.fresh_factory(SETTINGS)
    if (out / 'early.json').exists():
        stored = mz._load(out, 'early.json')
        reading = stored['reading']
        chk = {k: v for k, v in stored.items() if k not in ('reading', 'calls_total', 'at')}
    else:
        run_continued(out, 'first.jsonl', one, prompt, parse, counter, factory, sleep)
        st = logged_jobs(out)
        if not all(st[j[0]]['outcome'] for j in one):
            raise SystemExit('stopped: a first-phase job has no outcome; no checkpoint')
        got = collect_labels(out, wins)
        head = order[:FIRST_N]
        chk = first_checkpoint([got['minimax'].get(x) for x in head], [got['deepseek'].get(x) for x in head])
        reading = 'instrument unsteady' if chk['unsteady'] else \
            'readers do not agree on eligible paragraphs' if chk['early_stop'] else None
        mz._write(out, 'early.json', {**chk, 'reading': reading, 'calls_total': counter.used, 'at': mz._now()})
    if reading is None:
        run_continued(out, 'rest.jsonl', rest, prompt, parse, counter, factory, sleep)
    return {'early': chk, 'reading': reading, 'completed': reading is None, 'calls_total': counter.used,
            'capped': counter.capped, 'jobs': {'first': len(one), 'rest': len(rest)}}


def agreed_only(a, b) -> list:
    """[(position, zone)] where both readers answered and gave the same zone."""
    return [(i, x) for i, (x, y) in enumerate(zip(a, b)) if x is not None and x == y]


# --- 4. the arms and the probe --------------------------------------------------------------------------------------

def connective_list(record: dict) -> list:
    """The arm-E connectives, in the record's order (``rules.arms.E.connectives``: {class: [connectives]})."""
    c = ((((record.get('rules') or {}).get('arms') or {}).get('E') or {}).get('connectives'))
    flat = [x for v in (c or {}).values() if isinstance(v, list) for x in v]
    if not flat:
        raise SystemExit('refused: the record carries no rules.arms.E.connectives')
    return flat


def connective_counts(text: str, connectives) -> list:
    """Occurrences of each connective in the text, lowercased, bounded by non-letters."""
    t = ' '.join(text.lower().split())
    return [len(re.findall(r'(?<![a-z])' + re.escape(c.lower()) + r'(?![a-z])', t)) for c in connectives]


def heading_words(h) -> list:
    return re.findall(r'[a-z]+', str(h or '').lower())


def baseline_arm(items):
    """Arm A as a builder ``(train rows, test rows) -> (X_train, X_test)``: paragraph third in its section (3), document
    position (10 bins), heading words (a bag fitted on the training rows), frame sentences (3-4, 5 or more), words
    (quintile cut points fitted on the training rows) and kind of document (the areas seen in training)."""
    def build(tr, te):
        vocab = {w: i for i, w in enumerate(sorted({w for i in tr for w in heading_words(items[i]['heading'])}))}
        cuts = np.quantile([items[i]['words'] for i in tr], [0.2, 0.4, 0.6, 0.8]) if len(tr) else np.zeros(4)
        areas = {a: i for i, a in enumerate(sorted({items[i]['area'] for i in tr}))}

        def row(it):
            v = np.zeros(3 + 10 + len(vocab) + 2 + 5 + len(areas))
            v[min(int(it['par_third']), 2)] = 1
            v[3 + min(int(it['doc_bin']), 9)] = 1
            for w in heading_words(it['heading']):
                if w in vocab:
                    v[13 + vocab[w]] = 1
            o = 13 + len(vocab)
            v[o + (0 if it['frame_n'] <= 4 else 1)] = 1
            v[o + 2 + int(np.searchsorted(cuts, it['words'], side='right'))] = 1
            if it['area'] in areas:
                v[o + 7 + areas[it['area']]] = 1
            return v
        return (np.array([row(items[i]) for i in tr]).reshape(len(tr), -1),
                np.array([row(items[i]) for i in te]).reshape(len(te), -1))
    return build


def _builder(X):
    X = np.asarray(X, float)
    return lambda tr, te: (X[tr], X[te])


def fit_predict(Xtr, ytr, Xte, k) -> np.ndarray:
    """MV-16's probe: multinomial logistic regression (``placement_recovery._fit_softmax``, L2 0.01, 400 steps),
    untuned, standardised on the training rows."""
    if len(ytr) == 0:
        return np.zeros(len(Xte), int)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    W, b = pr._fit_softmax((Xtr - mu) / sd, np.asarray(ytr, int), classes=k)
    return np.argmax(((Xte - mu) / sd) @ W + b, axis=1)


def folds_of(docs, seed=SEED_FOLD) -> dict:
    """Documents sorted, shuffled by ``default_rng(seed)``, dealt round-robin into 5 folds."""
    names = sorted(set(docs))
    perm = np.random.default_rng(seed).permutation(len(names))
    return {names[j]: i % FOLDS for i, j in enumerate(perm)}


def fold_kappa(build, y, docs, k) -> float:
    """Kappa of pooled out-of-fold predictions, 5 folds by document."""
    f = folds_of(docs)
    fi = np.array([f[d] for d in docs])
    pred = np.zeros(len(y), int)
    for q in range(FOLDS):
        te = np.flatnonzero(fi == q)
        tr = np.flatnonzero(fi != q)
        if not len(te):
            continue
        Xtr, Xte = build(tr, te)
        pred[te] = fit_predict(Xtr, y[tr], Xte, k)
    return mz.k0(mi.kappa(pred.tolist(), list(y)))


def tie_break(scores: dict) -> str:
    """The best embedding arm: highest 5-fold kappa (to 9 decimals); a tie goes to the earlier of B, C, D."""
    top = max(_r(scores[a]) for a in EMBEDDING_ARMS if a in scores)
    return next(a for a in EMBEDDING_ARMS if a in scores and _r(scores[a]) == top)


def choose_best(items, arms: dict, order, train_half: int) -> tuple[str, dict]:
    """(best embedding arm, its 5-fold kappas) on the training half only: every row given must be of
    ``train_half``; a test-half row raises."""
    if any(it['half'] != train_half for it in items):
        raise ValueError('choose_best sees only the training half')
    idx = {m: i for i, m in enumerate(order)}
    y = np.array([idx[it['label']] for it in items], int)
    docs = [it['doc'] for it in items]
    scores = {a: fold_kappa(_builder(arms[a]), y, docs, len(order)) for a in EMBEDDING_ARMS if a in arms}
    return tie_break(scores), scores


def curve_sizes(n: int) -> list:
    """125, 250, 500 and 1,000 agreed labels where the training half holds more, then all of them."""
    return [s for s in CURVE if s < n] + [n]


def engineering_split(areas) -> tuple[np.ndarray, np.ndarray]:
    eng = np.array([a == ENGINEERING for a in areas], bool)
    return eng, ~eng


def _kappa(pred, y):
    return mz.k0(mi.kappa(list(pred), list(y))) if len(y) else 0.0


def arm_builders(items, arms: dict) -> dict:
    """A (built here), every given arm, and A+P when P is given."""
    builders = {'A': baseline_arm(items), **{a: _builder(X) for a, X in arms.items()}}
    if 'P' in arms:
        base = builders['A']

        def a_plus_p(r, s):
            (A1, A2), P = base(r, s), np.asarray(arms['P'], float)
            return np.hstack([A1, P[r]]), np.hstack([A2, P[s]])
        builders['A+P'] = a_plus_p
    return builders


def probe_direction(items, arms: dict, order, train_half: int, draws=DRAWS) -> dict:
    """One direction: train on ``train_half``, read on the other. ``arms``: B, C, D, E (matrices aligned with
    ``items``) and, beside them, P (the profile, 4 columns) when given; A is built here."""
    k = len(order)
    idx = {m: i for i, m in enumerate(order)}
    y = np.array([idx[it['label']] for it in items], int)
    tr = np.flatnonzero([it['half'] == train_half for it in items])
    te = np.flatnonzero([it['half'] != train_half for it in items])
    builders = arm_builders(items, arms)
    best, selection = choose_best([items[i] for i in tr], {a: np.asarray(arms[a])[tr] for a in EMBEDDING_ARMS
                                                           if a in arms}, order, train_half)
    tdocs = sorted({items[i]['doc'] for i in te})
    dense = {d: j for j, d in enumerate(tdocs)}
    doc = [dense[items[i]['doc']] for i in te]
    C = mz.resample_counts(len(tdocs), draws, SEED_BOOT)
    yt = [order[i] for i in y[te]]
    preds, res = {}, {}
    for a, b in builders.items():
        Xtr, Xte = b(tr, te)
        preds[a] = [order[i] for i in fit_predict(Xtr, y[tr], Xte, k)]
        res[a] = mz.kappa_with_ci(preds[a], yt, doc, C)
    out = {'train_half': train_half, 'test_paragraphs': len(te), 'test_documents': len(tdocs),
           'train_paragraphs': len(tr), 'best': best, 'selection': selection,
           'arms': {a: {'kappa': r['kappa'], 'ci': r['ci'], 'n': r['n']} for a, r in res.items()},
           'best_minus_A': mz.diff_ci(res[best], res['A'])}
    if 'D' in res and 'B' in res:
        out['D_minus_B'] = mz.diff_ci(res['D'], res['B'])
    if 'A+P' in res:
        out['A_plus_P_minus_A'] = mz.diff_ci(res['A+P'], res['A'])
    # learning curve: the first n agreed labels of the training half in draw order
    by_order = tr[np.argsort([items[i]['order'] for i in tr], kind='stable')]
    out['learning_curve'] = {}
    for n in curve_sizes(len(tr)):
        sub = np.sort(by_order[:n])
        row = {}
        for a in (best, 'A'):
            Xtr, Xte = builders[a](sub, te)
            row[a] = _kappa([order[i] for i in fit_predict(Xtr, y[sub], Xte, k)], yt)
        out['learning_curve'][str(n)] = row
    # engineering against the rest
    eng, rest = engineering_split([items[i]['area'] for i in te])
    tr_eng = np.array([i for i in tr if items[i]['area'] == ENGINEERING], int)
    te_eng = te[eng]
    out['engineering'] = {'test_paragraphs': {'engineering': int(eng.sum()), 'others': int(rest.sum())}, 'arms': {}}
    for a in builders:
        p = np.array(preds[a], object)
        row = {'engineering': _kappa(p[eng], np.array(yt, object)[eng]),
               'others': _kappa(p[rest], np.array(yt, object)[rest])}
        if len(tr_eng) and len(te_eng):
            Xtr, Xte = builders[a](tr_eng, te_eng)
            row['trained_within_engineering'] = _kappa([order[i] for i in fit_predict(Xtr, y[tr_eng], Xte, k)],
                                                       [order[i] for i in y[te_eng]])
        out['engineering']['arms'][a] = row
    out['one_zone_against_rest'] = {m: _kappa([x == m for x in preds[best]], [x == m for x in yt]) for m in order}
    conf = Counter(zip(yt, preds[best]))
    out['confusion_agreed_by_predicted'] = {m: {q: conf.get((m, q), 0) for q in order} for m in order}
    out['_res'] = res
    return out


def probe_reading(items, arms: dict, order, draws=DRAWS, checks=None) -> dict:
    """Both directions, the 5-fold kappa over all agreed labels (beside, for MV-16's 0.06) and the reading."""
    dirs = [probe_direction(items, arms, order, h, draws) for h in (0, 1)]
    halves = [{'best_kappa': d['arms'][d['best']]['kappa'], 'a_kappa': d['arms']['A']['kappa'],
               'diff_ci': d['best_minus_A']['ci'], 'best_ci': d['arms'][d['best']]['ci']} for d in dirs]
    checks = checks or {}
    f = {'agreed_total': len(items), 'unsteady_first': bool(checks.get('unsteady_first')),
         'unsteady_end': bool(checks.get('unsteady_end')), 'early_kz': checks.get('early_kz'), 'halves': halves}
    idx = {m: i for i, m in enumerate(order)}
    y = np.array([idx[it['label']] for it in items], int)
    docs = [it['doc'] for it in items]
    five = {a: fold_kappa(_builder(arms[a]), y, docs, len(order)) for a in arms}
    five['A'] = fold_kappa(baseline_arm(items), y, docs, len(order))
    for d in dirs:
        d.pop('_res', None)
    return {'directions': dirs, 'five_fold_all_agreed': five, 'reading': reading_rule(f), 'inputs': f}


# --- 5. the reading -------------------------------------------------------------------------------------------------

def reading_rule(f: dict) -> dict:
    """Row ZP-01's readings, the first that matches: instrument unsteady (at the first 400 or at the end); readers
    do not agree (early stop, Kz under 0.50); zones recovered (pass: in each half read as test, best embedding arm
    0.40 or more and 0.10 or more over A, point estimates); zones not recovered (kill: 1,500 or more agreed labels in
    all and, in each half, best under 0.25 or the paired interval of best minus A at or under 0); where pass and kill
    both hold, the pass labelled "interval of the difference to A includes 0"; otherwise cannot tell at this size."""
    labels = [ALWAYS]
    halves = f['halves']
    passes = [_r(h['best_kappa']) >= PASS_KAPPA and _r(h['best_kappa'] - h['a_kappa']) >= PASS_MARGIN
              for h in halves]
    killed = [_r(h['best_kappa']) < KILL_KAPPA or _r(h['diff_ci'][0]) <= 0 for h in halves]
    big = f['agreed_total'] >= KILL_N
    kill = big and all(killed)
    ok = all(passes)
    if f.get('unsteady_first') or f.get('unsteady_end'):
        reading = 'instrument unsteady'
    elif f.get('early_kz') is not None and _r(f['early_kz']) < EARLY_KZ:
        reading = 'readers do not agree on eligible paragraphs'
    elif ok:
        reading = 'zones recovered from the vectors'
        if kill:
            labels.append(INCLUDES_0)
        for i, h in enumerate(halves):
            if _r(h['best_ci'][0]) < PASS_KAPPA:
                labels.append(f'low end of the best embedding arm under 0.40 (test half {1 - i})')
            if _r(h['diff_ci'][0]) < PASS_MARGIN:
                labels.append(f'low end of the difference to A under 0.10 (test half {1 - i})')
    elif kill:
        reading = 'zones not recovered from the vectors'
    else:
        reading = 'cannot tell at this size'
        if not big:
            labels.append('fewer than 1,500 agreed labels and no pass')
        elif any(killed):
            labels.append('one half killed, the other not')
    return {'reading': reading, 'labels': labels, 'pass_by_half': passes, 'kill_by_half': killed,
            'agreed_total': f['agreed_total']}


# --- 5b. ZP-16: does the reading rest on a converged fit? (offline; called only from the CLI, unwired by design) -----

FIT_REFIT = {'lr': 0.05, 'iters': 4000}
FIT_TOL = 0.03
STABLE, UNSTABLE, NO_REPRO = "ZP-01's fit is stable at 0.03", "ZP-01's reading rests on an unstable fit", \
    'cannot reproduce'


def arm_fits(items, arms: dict, order, train_half: int, **fit) -> dict:
    """Per arm, trained on ``train_half`` and read on the other exactly as ``fit_predict`` does (same columns, same
    standardisation) but with ``_fit_softmax(**fit)``: the test kappa and the training cross-entropy at the end."""
    k = len(order)
    idx = {m: i for i, m in enumerate(order)}
    y = np.array([idx[it['label']] for it in items], int)
    tr = np.flatnonzero([it['half'] == train_half for it in items])
    te = np.flatnonzero([it['half'] != train_half for it in items])
    out = {}
    for a, b in arm_builders(items, arms).items():
        Xtr, Xte = b(tr, te)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Ztr = (Xtr - mu) / sd
        W, c = pr._fit_softmax(Ztr, y[tr], classes=k, **fit)
        L = Ztr @ W + c
        L = L - L.max(1, keepdims=True)
        ce = float(np.mean(np.log(np.exp(L).sum(1)) - L[np.arange(len(tr)), y[tr]]))
        pred = np.argmax(((Xte - mu) / sd) @ W + c, axis=1)
        out[a] = {'kappa': _kappa([order[i] for i in pred], [order[i] for i in y[te]]), 'train_ce': ce}
    return out


def _numbers(o, path=''):
    if isinstance(o, dict):
        for kk, v in o.items():
            yield from _numbers(v, f'{path}/{kk}')
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _numbers(v, f'{path}/{i}')
    else:
        yield path, o


def _reproduce(stored: dict, got: dict) -> list:
    """Every leaf of the stored probe against the unchanged rerun: numbers to 9 decimals, the rest exactly."""
    a, b = dict(_numbers(stored)), dict(_numbers(got))
    bad = []
    for p in sorted(set(a) | set(b)):
        x, y = a.get(p, '<missing>'), b.get(p, '<missing>')
        num = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (x, y))
        if (num and not (math.isfinite(x) and math.isfinite(y) and round(x, 9) == round(y, 9))) or \
                (not num and x != y):
            bad.append({'path': p, 'stored': x, 'rerun': y})
    return bad


def fit_check(items, arms: dict, order, stored_probe: dict, draws=DRAWS, checks=None) -> dict:
    """ZP-16's frozen rule. First the unchanged fit must reproduce every figure of ``stored_probe`` to 9 decimals,
    else "cannot reproduce" and nothing else. Then, per test half and arm: the unchanged kappa and training
    cross-entropy at step 400 beside ln k, the refit (``FIT_REFIT``) kappa and cross-entropy, and best minus A with
    both fits. Unstable if any kappa or best-minus-A difference moves by more than 0.03 or is not a number."""
    got = mz.strip(probe_reading(items, arms, order, draws, checks))
    bad = _reproduce(stored_probe, got)
    halves = []
    for d in stored_probe['directions']:
        h, best = d['train_half'], d['best']
        old = arm_fits(items, arms, order, h)
        new = arm_fits(items, arms, order, h, **FIT_REFIT)
        bad += [{'path': f'/directions/{h}/arms/{a}/kappa (arm_fits)', 'stored': r['kappa'], 'rerun': old[a]['kappa']}
                for a, r in d['arms'].items() if a not in old or round(old[a]['kappa'], 9) != round(r['kappa'], 9)]
        rows = {a: {'kappa_400': old[a]['kappa'], 'kappa_refit': new[a]['kappa'],
                    'change': new[a]['kappa'] - old[a]['kappa'], 'train_ce_400': old[a]['train_ce'],
                    'train_ce_refit': new[a]['train_ce']} for a in old}
        bm = {'best': best, 'point_400': old[best]['kappa'] - old['A']['kappa'],
              'point_refit': new[best]['kappa'] - new['A']['kappa']}
        bm['change'] = bm['point_refit'] - bm['point_400']
        halves.append({'train_half': h, 'test_half': 1 - h, 'arms': rows, 'best_minus_A': bm})
    if bad:
        return {'reading': NO_REPRO, 'reproduced': False, 'mismatches': bad[:50]}
    moves = [r['change'] for hh in halves for r in hh['arms'].values()] + [hh['best_minus_A']['change'] for hh in halves]
    finite = all(math.isfinite(r[x]) for hh in halves for r in hh['arms'].values() for x in ('kappa_400', 'kappa_refit'))
    worst = max(abs(m) for m in moves)
    reading = UNSTABLE if (not finite or _r(worst) > FIT_TOL) else STABLE
    return {'reading': reading, 'reproduced': True, 'ln_k': math.log(len(order)), 'fit_400': {'lr': 0.5, 'iters': 400},
            'fit_refit': FIT_REFIT, 'tolerance': FIT_TOL, 'max_change': worst, 'halves': halves}


# --- 6. record, inputs, freeze ------------------------------------------------------------------------------------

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


def check_inputs(record: dict, root) -> dict:
    """Hash-check every input of the harness and every EP-52 file and code file at promotion; any mismatch stops."""
    ins = record.get('inputs') or {}
    missing = [k for k in INPUT_KEYS if not isinstance(ins.get(k), dict)]
    if missing:
        raise SystemExit(f'refused: the record names no input {missing}')
    paths = {k: mz.check_entry(k, ins[k], root) for k in INPUT_KEYS}
    pinned = mz.ep52_files(record)
    for n, e in pinned['files'].items():
        mz.check_entry(n, e, root)
    for rel, want in pinned['code'].items():
        if not (REPO / rel).is_file() or ec.sha256(REPO / rel) != want:
            raise SystemExit(f'refused: {rel} differs from the EP-52 code at promotion')
    return paths


def check_zones(paths) -> dict:
    """The pinned MV-10 zone freeze and the tracked zone file must match each other (as MV-16 checked them)."""
    zsrc, zfile = _load_json(paths['zones_freeze']), _load_json(paths['zone_file'])
    if zsrc.get('zone_sha256') != ec.sha256(paths['zone_file']) or \
            mz.validate_zone_file(zfile) != zsrc.get('zones') or mz.render_zones(zfile) != zsrc.get('rendered') or \
            mz.PROMPT_ZONE.replace('{zones}', zsrc['rendered']) != zsrc.get('prompt_zone'):
        raise SystemExit('refused: the pinned zones_freeze.json and zone file do not match each other')
    return zsrc


def _eligible(doc_id):
    from experiments.planted_misplacement import _eligible as e
    return e(doc_id)


def _rule(record, *path):
    o = record.get('rules') or {}
    for p in path:
        o = (o or {}).get(p) if isinstance(o, dict) else None
    return o


def population_of(paths, flags_of) -> tuple:
    m = read_membership(paths['membership'])
    secs = mz.sections_of(m)
    spent = spent_sections(paths['mv10_freeze'], paths['mv16_freeze'])
    area_of = mz.areas_of(paths['frame.jsonl'])
    pop, counts = build_population(secs, spent, flags_of)
    counts['population_paragraphs_per_area'] = dict(sorted(Counter(
        area_of[d] for (d, _), v in pop.items() for _ in v).items()))
    counts['membership_left_out'] = {'rows': m.rows, 'unmapped': dict(m.unmapped)}
    return secs, spent, area_of, pop, counts


def _converted_ok(paths, flags_of):
    if flags_of is _eligible:
        from service.review_placement import CONVERTED
        if Path(paths['converted_sources']).resolve() != Path(CONVERTED).resolve():
            raise SystemExit('refused: the record\'s converted sources are not those eligible_flags reads')


def frame_fields(frame) -> list:
    """The frame's metadata field names (first row's keys); no text is read out."""
    for r in ec.read_jsonl(frame):
        return sorted(r)
    return []


def count(root, record_file, flags_of=_eligible) -> dict:
    """Part 1's counts, nothing written: the population by code, per area, the distribution of population paragraphs
    per document (counts only, largest first), what candidate caps leave, sections over the window."""
    record = _load_json(record_file)
    paths = check_inputs(record, root)
    _converted_ok(paths, flags_of)
    secs, spent, area_of, pop, counts = population_of(paths, flags_of)
    per_doc = Counter()
    for (d, _), v in pop.items():
        per_doc[d] += len(v)
    sizes = sorted(per_doc.values(), reverse=True)
    total = sum(sizes)
    caps = {}
    for cap in (20, 30, 40, 50, 60, 80, 100, 150):
        capped = sorted((min(n, cap) for n in sizes), reverse=True)
        caps[str(cap)] = {'drawable': sum(capped), 'top3_share': sum(capped[:3]) / max(sum(capped), 1)}
    over = sum(1 for k in pop if len(secs[k]['sentences']) > WINDOW)
    sec_par = sorted((len(v) for v in pop.values()), reverse=True)
    return {'population': counts, 'per_document_largest_first': sizes,
            'top3_share_uncapped': sum(sizes[:3]) / max(total, 1), 'caps': caps,
            'population_sections_over_the_window': over, 'population_paragraphs_per_section_largest': sec_par[:10],
            'frame_fields': frame_fields(paths['frame.jsonl'])}


def code_hashes() -> dict:
    return mz._code_hashes()


def freeze(root, out, record=None, record_file=None, write=True, flags_of=_eligible, record_root=None) -> dict:
    """Checks, population (stop when the count differs from the record), halves, draw, windows, plan (stop when the
    planned first attempts differ from the record or exceed its cap); writes ``freeze.json`` once. With
    ``record_file`` (the unconfirmed draft) only the dry check runs (``write`` False)."""
    out = Path(out)
    if record_file is not None:
        if write:
            raise SystemExit('refused: a draft record is for the dry check only (--counts-only)')
        record, rpath = _load_json(record_file), Path(record_file)
    elif record is None:
        record, rpath = load_record(record_root)
    else:
        rpath = None
    if write and not record.get('confirmed_by'):
        raise SystemExit('refused: no confirmed record; nothing is written before the record is promoted')
    if write and (out / 'freeze.json').exists():
        raise SystemExit('refused: a freeze exists; one freeze only')
    if record.get('gate') != GATE:
        raise SystemExit(f'refused: the record is not {GATE}')
    cap, target = _rule(record, 'draw', 'per_document_cap'), _rule(record, 'draw', 'target')
    calls_max = _rule(record, 'calls', 'max')
    if not all(isinstance(x, int) for x in (cap, target)) or (write and not isinstance(calls_max, int)):
        raise SystemExit('refused: the record lacks rules.draw.per_document_cap, rules.draw.target or '
                         'rules.calls.max')
    connectives = connective_list(record)
    paths = check_inputs(record, root)
    _converted_ok(paths, flags_of)
    zsrc = check_zones(paths)
    secs, spent, area_of, pop, counts = population_of(paths, flags_of)
    check_population(counts, _rule(record, 'population', 'count'))
    halves = deal_halves(doc_counts(pop, cap), area_of)
    drawn = draw(pop, cap, target)
    wins = [(k, wi, w) for k, _ in drawn for wi, w in enumerate(windows(secs[k], pop[k])) if w['drawn']]
    plan = planned_calls([w for _, _, w in wins])
    want = _rule(record, 'calls', 'planned_first_attempts')
    if isinstance(want, int) and want != plan['total']:
        raise SystemExit(f'stopped: {plan["total"]} planned first attempts differ from the record ({want}); no call')
    if write and not isinstance(want, int):
        raise SystemExit('refused: the record carries no rules.calls.planned_first_attempts')
    if isinstance(calls_max, int) and plan['total'] > calls_max:
        raise SystemExit(f'stopped: {plan["total"]} planned first attempts exceed the cap {calls_max}; no call')
    order = draw_order(drawn)
    per_doc = Counter()
    for k, v in drawn:
        per_doc[k[0]] += len(v)
    by_half = Counter(halves[k[0]] for k, v in drawn for _ in v)
    summary = {'drawn_paragraphs': len(order), 'drawn_sections': len(drawn), 'drawn_documents': len(per_doc),
               'paragraphs_per_half': {str(h): by_half.get(h, 0) for h in (0, 1)},
               'documents_per_half': {str(h): sum(1 for d in halves.values() if d == h) for h in (0, 1)},
               'paragraphs_per_area': dict(sorted(Counter(area_of[k[0]] for k, v in drawn for _ in v).items())),
               'largest_document_share': max(per_doc.values()) / len(order) if order else 0.0,
               'top3_share': sum(sorted(per_doc.values(), reverse=True)[:3]) / len(order) if order else 0.0,
               'documents_at_the_cap': sum(1 for n in per_doc.values() if n == cap),
               'sections_over_the_cap_never_drawn': sum(1 for v in pop.values() if len(v) > cap),
               'drawn_sections_over_the_window': sum(1 for k, _ in drawn if len(secs[k]['sentences']) > WINDOW),
               'windows': len(wins)}
    rec = {'row': ROW, 'gate': GATE, 'record_sha256': ec.sha256(rpath) if rpath else
           hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest(),
           'harness_sha256': ec.sha256(Path(__file__).resolve()), 'population': counts, 'summary': summary,
           'halves': halves, 'draw': [[k[0], k[1], v] for k, v in drawn],
           'windows': [[k[0], k[1], wi, w['pars'], w['drawn']] for k, wi, w in wins],
           'planned_first_attempts': plan, 'cap': calls_max, 'per_document_cap': cap, 'target': target,
           'attempts': ATTEMPTS, 'first_n': FIRST_N, 'window_frame_sentences': WINDOW,
           'seeds': {'halves': SEED_HALVES, 'draw': SEED_DRAW, 'bootstrap': SEED_BOOT, 'folds': SEED_FOLD},
           'readers': {p: {'settings': SETTINGS[p], 'paragraphs_per_call': LIMITS[p]} for p in MODELS},
           'zones': zsrc['zones'], 'prompt_zone_sha256': hashlib.sha256(zsrc['prompt_zone'].encode()).hexdigest(),
           'connectives': connectives,
           'bars': {'pass_kappa': PASS_KAPPA, 'pass_margin': PASS_MARGIN, 'kill_kappa': KILL_KAPPA,
                    'kill_min_agreed': KILL_N, 'early_stop_kz': EARLY_KZ, 'unanswered_max': UNANSWERED_MAX},
           'inputs_sha256': {k: (record['inputs'][k].get('sha256') or record['inputs'][k].get('manifest_sha256'))
                             for k in INPUT_KEYS},
           'code_sha256': code_hashes(), 'frozen_at': mz._now()}
    if write:
        mz._write(out, 'freeze.json', rec)
    return rec


def _frozen(out, record_root=None, harness=True) -> tuple[dict, dict]:
    """(freeze, record); refuses when the harness, any frozen code file or the record differs from the freeze."""
    if not (Path(out) / 'freeze.json').exists():
        raise SystemExit('refused: no freeze.json')
    f = mz._load(out, 'freeze.json')
    if harness and ec.sha256(Path(__file__).resolve()) != f.get('harness_sha256'):
        raise SystemExit('refused: this script differs from the freeze')
    bad = [k for k, v in f['code_sha256'].items() if not (REPO / k).is_file() or ec.sha256(REPO / k) != v]
    if bad:
        raise SystemExit(f'refused: code differs from the freeze: {bad}')
    record, rpath = load_record(record_root)
    if ec.sha256(rpath) != f['record_sha256']:
        raise SystemExit('refused: the record differs from the freeze')
    return f, record


def _setup(root, out, record_root=None, harness=True):
    f, record = _frozen(out, record_root, harness)
    paths = check_inputs(record, root)
    zsrc = check_zones(paths)
    secs = mz.sections_of(read_membership(paths['membership']))
    drawn = [((d, s), v) for d, s, v in f['draw']]
    wins = [((d, s), wi, {'pars': p, 'drawn': q}) for d, s, wi, p, q in f['windows']]
    return f, record, paths, zsrc, secs, drawn, wins


def smoke_stage(root, out, record_root=None, model_factory=None) -> dict:
    """One counted call per reader on the first window's first chunk; each must parse within 3 attempts, else the
    run stops with a named reason. Writes ``smoke.json``; once only."""
    f, record, paths, zsrc, secs, drawn, wins = _setup(root, out, record_root)
    out = Path(out)
    if (out / 'smoke.json').exists() or any(True for _ in mz._log(out / 'smoke.jsonl')):
        raise SystemExit('refused: the smoke step has run; once only')
    key, wi, w = wins[0]
    views = section_views(paths['converted_sources'], paths['frame.jsonl'], secs, [(key, w['drawn'])])
    names = [z for z in zsrc['zones'] if z != OTHER]
    counter = mz.CallCounter(f['cap'], calls_so_far(out))
    factory = model_factory or mz.fresh_factory(SETTINGS)
    res = {'passed': True, 'jobs': []}
    with (out / 'smoke.jsonl').open('a', encoding='utf-8') as fh:
        for p in MODELS:
            c = mz.chunks(len(w['drawn']), LIMITS[p])[0]
            jk = f'smoke:{p}:{key[0]}#{key[1]}:{wi}:{c[0]}'

            def log(rec, jk=jk, p=p):
                fh.write(json.dumps({'key': jk, 'provider': p, **rec}, ensure_ascii=False) + '\n')
                fh.flush()
            labels, tries = mz.call_with_retries(factory(p), window_prompt(views[key], w, c, zsrc['rendered']),
                                                 lambda r, n: mz.parse_labels(r, n, names), c[1] - c[0], counter,
                                                 log=log)
            ok = all(x is not None for x in labels)
            res['jobs'].append({'provider': p, 'attempts': tries, 'parsed': ok})
            if not ok:
                res.update(passed=False, reason=f'smoke: {p} reply did not parse after {tries} attempts')
                break
    res['calls_total'] = calls_so_far(out)
    mz._write(out, 'smoke.json', res)
    if not res['passed']:
        raise SystemExit(f'stopped: {res["reason"]}; no further call')
    return res


def label_stage(root, out, record_root=None, model_factory=None) -> dict:
    """The labelling run (part 2) after a passed smoke step. An interrupted run continues from its logs; a run whose
    ``labelling.json`` exists (finished, or ended by a reading) is refused: one run only."""
    f, record, paths, zsrc, secs, drawn, wins = _setup(root, out, record_root)
    out = Path(out)
    if not (out / 'smoke.json').exists() or not mz._load(out, 'smoke.json').get('passed'):
        raise SystemExit('refused: no passed smoke step')
    if (out / 'labelling.json').exists():
        raise SystemExit('refused: the labelling has run; one run only')
    views = section_views(paths['converted_sources'], paths['frame.jsonl'], secs, drawn)
    counter = mz.CallCounter(f['cap'], calls_so_far(out))
    got = labelling(out, views, wins, draw_order(drawn), zsrc['zones'], counter, model_factory,
                    rendered=zsrc['rendered'])
    mz._write(out, 'labelling.json', {k: v for k, v in got.items() if k != 'early'} | {'at': mz._now()})
    return got


# --- 7. part 3: features and the reading (no provider call) ---------------------------------------------------------

def paragraph_vectors(texts, embedder, batch=16) -> np.ndarray:
    """Arm C: each paragraph (its frame sentences joined) embedded whole by the local model, in batches."""
    from service.vectors import Level
    out = []
    for i in range(0, len(texts), batch):
        out += [np.asarray(v.values, float) for v in embedder.embed(texts[i:i + batch], Level.SENTENCE)]
    return np.array(out)


def read_stage(root, out, record_root=None, embedder=None, ep52=None, draws=DRAWS) -> dict:
    """Part 3: agreed labels, the five arms, both directions, the reading, every figure beside it; ``results.json``.
    ``embedder`` defaults to the local BGE-M3 at the record's model folder; ``ep52`` to ``moves_zones.ep52_scores``."""
    t0 = time.time()
    res, checks, items, arms, zones = _part3_inputs(root, out, record_root, embedder, ep52)
    out = Path(out)
    if items is None:
        res['reading'] = reading_rule({'agreed_total': res['agreed_labels'], 'halves': [
            {'best_kappa': 0.0, 'a_kappa': 0.0, 'diff_ci': [0.0, 0.0], 'best_ci': [0.0, 0.0]}] * 2, **checks})
        mz._write(out, 'results.json', res)
        return res
    res['probe'] = probe_reading(items, arms, zones, draws, checks)
    res['reading'] = res['probe']['reading']
    res['seconds'] = time.time() - t0
    mz._write(out, 'results.json', mz.strip(res))
    return res


def _part3_inputs(root, out, record_root=None, embedder=None, ep52=None, harness=True) -> tuple:
    """``read``'s inputs: (res so far, checks, items, arms, zones); items is None where ``read`` stops before the
    probe. Writes nothing. ``harness=False`` (fitcheck only) skips the harness hash, every other check kept."""
    lab = Path(out) / 'labelling.json'
    done = json.loads(lab.read_text(encoding='utf-8')) if lab.exists() else {}
    if not (done.get('completed') is True or done.get('reading') is not None):
        raise SystemExit('refused: the labelling has not finished')
    f, record, paths, zsrc, secs, drawn, wins = _setup(root, out, record_root, harness)
    out = Path(out)
    early = mz._load(out, 'early.json')
    got = collect_labels(out, wins)
    order = draw_order(drawn)
    sent = {p: [x for x in order if x in got[p]] for p in MODELS}
    end_share = {p: (sum(got[p][x] is None for x in sent[p]) / len(sent[p]) if sent[p] else 1.0) for p in MODELS}
    checks = {'unsteady_first': early['unsteady'], 'unsteady_end': any(_r(s) > UNANSWERED_MAX
                                                                     for s in end_share.values()),
              'early_kz': early['kz']}
    res = {'row': ROW, 'early': {k: early[k] for k in ('kz', 'both_answered', 'unanswered', 'unsteady', 'early_stop')},
           'unanswered_end': end_share, 'calls_total': calls_so_far(out)}
    zones = zsrc['zones'] + [OTHER]
    both = [x for x in order if got['minimax'].get(x) is not None and got['deepseek'].get(x) is not None]
    a = [got['minimax'][x] for x in both]
    b = [got['deepseek'][x] for x in both]
    halves = f['halves']
    area_of = mz.areas_of(paths['frame.jsonl'])
    def kz_of(keep):
        pairs = [(x, y) for x, y, k in zip(a, b, both) if keep(k)]
        return {'kz': mz.k0(mi.kappa([x for x, _ in pairs], [y for _, y in pairs])) if pairs else 0.0,
                'n': len(pairs)}
    res['kz'] = {**kz_of(lambda k: True),
                 'per_half': {str(h): kz_of(lambda k, h=h: halves[k[0][0]] == h) for h in (0, 1)},
                 'per_kind': {ar: kz_of(lambda k, ar=ar: area_of[k[0][0]] == ar)
                              for ar in sorted({area_of[k[0][0]] for k in both})}}
    res['share_per_zone'] = {p: {z: sum(v == z for v in got[p].values()) / max(1, sum(v is not None for v in
                                                                                     got[p].values()))
                                 for z in zones} for p in MODELS}
    agreed = [(x, got['minimax'][x]) for x in both if got['minimax'][x] == got['deepseek'][x]]
    res['agreed_labels'] = len(agreed)
    if checks['unsteady_first'] or checks['unsteady_end'] or early['early_stop'] or not agreed:
        return res, checks, None, None, zones
    # features: B, D, E and A of the agreed paragraphs; C embedded for every drawn paragraph of a document holding an
    # agreed one, so its document mean (over the document's drawn paragraphs) does not depend on the labels
    pos_of = {x: i for i, x in enumerate(order)}
    adocs = {x[0][0] for x, _ in agreed}
    ids = {x: paragraph_ids(secs[x[0]])[x[1]] for x in order if x[0][0] in adocs}
    want = {i for v in ids.values() for i in v}
    meta = {r['sentence_id']: (float(r['pos']), r['text']) for r in ec.read_jsonl(paths['frame.jsonl'])
            if r['sentence_id'] in want}
    agreed_ids = {i for x, _ in agreed for i in ids[x]}
    cv = mz.centred_vectors(paths['vectors'], paths['frame.jsonl'], agreed_ids)
    views = section_views(paths['converted_sources'], paths['frame.jsonl'], secs,
                          [(k, v) for k, v in drawn if k[0] in adocs])
    connectives = connective_list(record)
    if ep52 is None:
        ep52 = lambda sids: mz.ep52_scores(record, root, sids)  # noqa: E731
    scores, ep_counts = ep52(sorted(agreed_ids))
    if embedder is None:
        embedder = ec.bge_m3(_rule(record, 'arms', 'C', 'model_dir'), 2)
    keys = list(ids)
    text_of = {x: ' '.join(meta[i][1] for i in ids[x]) for x in keys}
    Call = paragraph_vectors([text_of[x] for x in keys], embedder)
    row_of = {x: j for j, x in enumerate(keys)}
    for d in adocs:
        rows = [j for j, x in enumerate(keys) if x[0][0] == d]
        Call[rows] -= Call[rows].mean(0)
    items, B, P, E, C = [], [], [], [], []
    for x, z in agreed:
        (d, sk), par = x
        s = secs[(d, sk)]
        sids = ids[x]
        text = text_of[x]
        B.append(np.mean([cv[i] for i in sids], axis=0))
        C.append(Call[row_of[x]])
        prof = [scores[i] for i in sids if i in scores]
        P.append(np.mean(prof, axis=0) if prof else np.zeros(mz.EP_DIMENSIONS))
        E.append(connective_counts(text, connectives))
        items.append({'doc': d, 'half': halves[d], 'area': area_of[d], 'label': z,
                      'par_third': mz.ordinal_bin(s['paragraphs'].index(par), len(s['paragraphs']), 3),
                      'doc_bin': min(int(np.mean([meta[i][0] for i in sids]) * 10), 9),
                      'heading': views[(d, sk)]['heading'], 'frame_n': len(sids), 'words': len(text.split()),
                      'order': pos_of[x]})
    C = np.array(C)
    B, P = np.array(B), np.array(P)
    arms = {'B': B, 'C': C, 'D': np.hstack([B, P]), 'E': np.array(E, float), 'P': P}
    res['ep52'] = ep_counts
    return res, checks, items, arms, zones


def fitcheck_stage(root, out, record_root=None, embedder=None, ep52=None, draws=DRAWS) -> dict:
    """ZP-16: rebuild ``read``'s rows, arms, halves and standardisation from the stored inputs (freeze, record, code
    and input hashes checked; the harness hash is not, since this subcommand is added after the freeze: the 9-decimal
    reproduction of every stored figure stands in for it), refuse where anything ``read`` stored before the probe
    differs, then ``fit_check``. Writes ``fitcheck.json`` beside ``results.json``; once only."""
    out = Path(out)
    if (out / 'fitcheck.json').exists():
        raise SystemExit('refused: the fit check has run; once only')
    if not (out / 'results.json').exists():
        raise SystemExit('refused: no results.json')
    stored = mz._load(out, 'results.json')
    if 'probe' not in stored:
        raise SystemExit('refused: results.json holds no probe figure')
    res, checks, items, arms, zones = _part3_inputs(root, out, record_root, embedder, ep52, harness=False)
    diff = [k for k in res if _reproduce(stored.get(k), json.loads(json.dumps(res[k], default=float)))]  # 9 decimals
    if items is None or diff:
        raise SystemExit(f'refused: the rebuilt inputs differ from results.json: {diff or ["no probe"]}')
    f = mz._load(out, 'freeze.json')
    rec = {'row': 'ZP-16', 'of': ROW, 'results_sha256': ec.sha256(out / 'results.json'),
           'freeze_harness_sha256': f['harness_sha256'], 'harness_sha256': ec.sha256(Path(__file__).resolve()),
           'agreed_labels': stored['agreed_labels'], **fit_check(items, arms, zones, stored['probe'], draws, checks),
           'at': mz._now()}
    mz._write(out, 'fitcheck.json', rec)
    return rec


# --- command line ---------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    s = {c: sub.add_parser(c) for c in ('count', 'freeze', 'smoke', 'label', 'read', 'fitcheck')}
    s['count'].add_argument('--record-file', required=True, help='the draft record (inputs and hashes)')
    s['freeze'].add_argument('--counts-only', action='store_true', help='check and count; write nothing')
    s['freeze'].add_argument('--record-file', default=None, help='with --counts-only: the unconfirmed draft record')
    for c in s.values():
        c.add_argument('--root', required=True)
        c.add_argument('--record-root', default=None, help=argparse.SUPPRESS)
    for c in ('freeze', 'smoke', 'label', 'read', 'fitcheck'):
        s[c].add_argument('--out', required=True)
    a = p.parse_args(argv)
    if a.cmd == 'count':
        print(json.dumps(count(a.root, a.record_file), default=float))
    elif a.cmd == 'freeze':
        if a.record_file and not a.counts_only:
            raise SystemExit('refused: --record-file only with --counts-only')
        got = freeze(a.root, a.out, record_file=a.record_file, write=not a.counts_only, record_root=a.record_root)
        print(json.dumps({'population': got['population'], 'summary': got['summary'],
                          'planned_first_attempts': got['planned_first_attempts']}, default=float))
    elif a.cmd == 'smoke':
        print(json.dumps(smoke_stage(a.root, a.out, a.record_root)))
    elif a.cmd == 'label':
        got = label_stage(a.root, a.out, a.record_root)
        print(json.dumps({k: got[k] for k in ('reading', 'completed', 'calls_total', 'jobs')}))
    elif a.cmd == 'fitcheck':
        got = fitcheck_stage(a.root, a.out, a.record_root)
        print(json.dumps({k: got.get(k) for k in ('reading', 'reproduced', 'max_change')}, default=float))
    else:
        got = read_stage(a.root, a.out, a.record_root)
        print(json.dumps({'reading': got['reading']['reading'], 'agreed': got['agreed_labels']}, default=float))
    return 0


if __name__ == '__main__':
    sys.exit(main())
