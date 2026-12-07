"""PL-07: a stand-in read of native placement candidates by the two D-019 trial readers (LLM-built; no expert judgment).

Do two LLM readers, blind, say that a candidate sentence fits another paragraph better more often than they say it of a
control sentence? Criteria are frozen in row PL-07 of ``docs/todo-09-corpus.md`` (PR #993). Readers: MiniMax-M3 with
thinking disabled and deepseek-v4-flash, through ``experiments.trial_provider`` (LLMs, not experts; D-031 stand-ins).
Callers, in this order (its own command line; unwired by design, the reading against OP-01's marks wires the placement
modules)::

    OMP_NUM_THREADS=2 python -m experiments.placement_read sample --root ROOT --membership M --out OUT
    python -m experiments.placement_read freeze --out OUT
    python -m experiments.placement_read label  --out OUT     (smoke step first; resumable; never a second freeze)
    python -m experiments.placement_read report --out OUT

``ROOT``, ``M`` as PL-01..PL-05; ``OUT`` is private (``moves/pl07-r313``): sample, frozen prompt and raw replies stay
there. PL-03's and PL-05's candidates and PL-05's results are read from ``OUT/../pl03-r313`` and ``OUT/../pl05-r313``.

Reused unchanged: ``placement_wide._records``, ``reps``, ``score_all``, ``score_one``, ``read``;
``placement_recovery.neighbours``, ``loo_centroids``, ``_documents``, ``_membership``; ``placement_far._structure_pass``;
``planted_misplacement.hosts``, ``resample_index``; ``service.review_placement._source_paragraphs``, ``_clean``,
``eligible_flags``, ``eligible_sentence``, ``words``; ``trial_provider.cloud_model``.

Choices this file makes where the row leaves them open, fixed and committed before ``sample``:

* Native pass: centred arm as PL-05 (paragraph centroids of the document's centred rows; own = leave-one-out centroid);
  N, W and the best paragraph from ``placement_wide.read``; better neighbour = the neighbour with the larger centred
  score, the lower index on an exact tie. Paragraph eligibility: ``eligible_flags`` over all the document's source
  paragraphs (so a best paragraph at a population edge has a flag too). The text of a population paragraph h is
  ``_clean`` of source paragraph ``keys[h][1]``; a sentence's text is its frame text, ``_clean``-ed; its span is
  ``str.find`` of that text in its own cleaned paragraph (first occurrence; -1 = not found = not showable).
* Re-derivation stop: the set of (sentence id, better-neighbour key) with centred N at or above PL-05's
  ``threshold_used`` must equal PL-03's (id, ``neighbour``) pairs, and the set of (id, best key) with centred W at or
  above PL-05's W ``count_threshold`` must equal PL-05's (id, ``best``) pairs; 938 each; natives must be 27,707.
* Draw: "not already drawn" is applied before the group's permutation (the pool excludes earlier groups' sentences);
  the per-document cap is 3 within the group; an own paragraph is (document, population index). Medians are
  ``numpy.median`` over all 27,707 native values of the score. ``default_rng(20261213)`` draws the four groups, then
  sets own-first: per group in group order, a permutation of the group's items; the first n // 2 in that permutation
  show the own paragraph as A, the rest as B. Items are numbered p000.. in group order (the number is never sent).
* Development items: per document in frame order, the showable-under-N sentences not in the draw, first by sentence id;
  the first eight such documents; A/B alternates own-first, other-first by item number. Never counted.
* Item text: the sentence (cleaned); A and B are the own paragraph with the sentence's span cut out and whitespace
  collapsed (no gap mark), and the other paragraph whole (cleaned).
* Prompt: ``PROMPT`` below, the same words for every item; one item to a call, temperature 0.
* Reply budget 1,024 tokens (``max_tokens``), timeout 120 s; MiniMax ``extra_body={'thinking': {'type': 'disabled'}}``;
  DeepSeek with trial_provider's own reasoning-off field.
* Parse rule (``parse``): any thinking block removed (``trial_provider._THINK``); surrounding whitespace and
  ``string.punctuation`` trimmed; case ignored; a reply that is exactly A or B, or begins with A or B followed by
  ``. : , ( ) [ ] { }`` or a line end, is that letter; a reply that begins with CANNOT TELL is "cannot tell"; anything
  else is unparsed.
* Attempts: every request sent counts as one attempt against the cap (a parsed reply, an unparsed reply, a provider
  error, a timeout or a truncated/empty reply alike). An item and reader is retried after an unparsed reply or a
  retryable error, at most 3 attempts in all; a non-retryable error (HTTP 401/403) ends that item and reader. The smoke
  step has its own cap of 24 attempts over both readers; the main read's cap of 800 counts main attempts only. Order:
  item by item, MiniMax then DeepSeek. Unanswered = no parsed reply after the attempts (or never sent at the cap).
* Smoke step: the 8 development items, each reader once (retries as above); passes when each reader has a parsed reply
  on at least 7; else "blocked" with the whitelisted failure diagnostics (``last_failure_meta``, counts of unparsed
  replies; no reply text) and no main call.
* Figures: rival rate = answers naming the other paragraph / items of the group. Difference = candidates' rate minus
  controls' rate per reader; 95 % interval = 2.5th and 97.5th percentiles of 2,000 resamples of the 65 documents
  (``planted_misplacement.resample_index(65, 2000, 20261209)``), whole documents with their items; a resample with no
  candidate or no control of that score is dropped (more than 100 dropped: no interval, "cannot tell at this size").
* Reading order per score: fewer than 30 candidates or 30 controls -> "cannot tell at this size"; else either reader
  over 15 % unanswered in the score's candidate or control group -> "instrument unsteady"; else too many dropped
  resamples -> "cannot tell at this size"; else the row's three readings (a lower end of exactly 0 is not above 0).
* Beside it: Cohen's kappa on the three-way answer (A, B, cannot tell) over items both readers answered, per group,
  with a document interval on the same resamples (undefined resamples dropped and counted); share of A = A answers /
  parsed answers per reader; rival rate by own-first; cannot tell and unanswered per reader and group; W candidates'
  rate by whether the best paragraph is a neighbour; candidates' rate in the upper half (the n // 2 highest drawn
  scores, ties by item number) and the lower half; both readers naming the other paragraph, count per group and
  ``agreed.jsonl`` (sentence id, score, other paragraph key; no text).

Memory: one document at a time for the native pass (scalars, ids and keys held per native); texts held only for the
drawn and development items. LLM-built figures; no expert judgment.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import string
import sys
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import placement_far as pf
from experiments import placement_recovery as pl
from experiments import placement_wide as pw
from experiments import planted_misplacement as pm
from experiments import trial_provider as tp
from experiments.moves_inventory import _paths
from service import review_placement as rp

SCORES = ('N', 'W')
GROUPS = ('N/candidate', 'W/candidate', 'N/control', 'W/control')
NAMES = {'N': 'the neighbour list', 'W': 'the document-wide list'}
SIZE, PER_DOC, DEV = 60, 3, 8
DRAW_SEED, BOOT_SEED, BOOT, DOCUMENTS = 20261213, 20261209, 2000, 65
MODELS = ('minimax', 'deepseek')
MAX_TOKENS, TIMEOUT = 1024, 120.0
ATTEMPTS, SMOKE_CAP, MAIN_CAP, SMOKE_LEAST, BACKOFF = 3, 24, 800, 7, 2.0
LEAST_GROUP, UNSTEADY, DROP_SHARE, BAR = 30, 0.15, 0.05, 0.25
NATIVES, CANDIDATES = 27707, 938
PL05_RESULTS_SHA256 = '4565558a26c0d2bc77b9ce1ec343362a82df1664fae6559b838672f612589b11'
LABEL = "LLM-built stand-in read on 60 candidates, one draw; no expert judgment; the operator's marks outrank it"
LIMITS = [
    'LLM readers, not people, and not shown to judge placement well (no figure of theirs on planted sentences exists; '
    'reading plants is not part of this row)',
    'a reader may prefer the paragraph that still holds a full run of sentences over the one with a sentence taken '
    'out, which the controls share',
    'the controls are the lower half of the score, an easy contrast, so agreement shows that readers see what the '
    'score sees and not yet that a sentence is misplaced',
    "D-047's filter leaves out most of the corpus and the reading holds for showable sentences only",
    'the lists were calibrated on the same vectors the candidates come from',
    'a sentence that fits elsewhere better is not thereby misplaced',
    'one draw']
PROMPT = '''Below are one sentence from a document and two paragraphs from the same document, headed A and B.

Sentence:
{sentence}

A:
{a}

B:
{b}

In which paragraph does the sentence fit better, A, B, or cannot tell?
Reply with exactly one of: A, B, CANNOT TELL.'''
PARSE_RULE = ('the reply with any thinking block removed, trimmed of surrounding whitespace and punctuation, case '
              'ignored: exactly A or B, or beginning with A or B followed by . : , ( ) [ ] { } or a line end, is that '
              'letter; beginning with CANNOT TELL is "cannot tell"; anything else is unparsed')
PROMPT_SHA256 = hashlib.sha256(json.dumps({'prompt': PROMPT, 'parse_rule': PARSE_RULE}).encode()).hexdigest()
_LETTER = re.compile(r'([AB])(?:[.:,()\[\]{}]|\r?\n|$)')


def _file_sha(path) -> str:
    return ec.sha256(path)


# --- native pass ---------------------------------------------------------------------------------------------------

def better_neighbour(sc, q: int) -> int:
    nb = pl.neighbours(q, len(sc))
    best = nb[0]
    for j in nb[1:]:
        if sc[j] > sc[best]:
            best = j
    return best


def showable(sentence, own_text, other_text, own_flag, other_flag) -> bool:
    """D-047 as review_placement codes it: both paragraphs eligible and at most 150 words, the sentence whole."""
    own, other = rp._clean(own_text), rp._clean(other_text)
    k = own.find(rp._clean(sentence))
    span = [k, k + len(rp._clean(sentence))] if k >= 0 else None
    return bool(own_flag and other_flag and rp.words(own) <= rp.MAX_PARA_WORDS
                and rp.words(other) <= rp.MAX_PARA_WORDS and rp.eligible_sentence(sentence, span))


def take_out(sentence, own_text):
    """The own paragraph with the sentence cut out, no gap shown; None when the sentence is not found."""
    t, s = rp._clean(own_text), rp._clean(sentence)
    k = t.find(s)
    if k < 0:
        return None
    return ' '.join((t[:k] + ' ' + t[k + len(s):]).split())


def natives_of(rec, k, texts, paras) -> list:
    """Scalars per native host sentence of one document record (centred arm)."""
    flags = rp.eligible_flags(paras)
    C, keys, sids = rec['centred'], rec['keys'], rec['sids']
    R = pw.reps(C, 'centred', None)

    def text(h):
        return paras[keys[h][1]][3]
    out = []
    for q in pm.hosts(len(C)):
        loo = pl.loo_centroids(C[q])
        for i, x in enumerate(C[q]):
            sc = pw.score_all(x, R, 'centred', None)
            r = pw.read(sc, pw.score_one(x, loo[i], 'centred', None), q)
            nb = better_neighbour(sc, q)
            sent = texts[sids[q][i]]
            fq = flags[keys[q][1]]
            out.append({'sid': sids[q][i], 'doc': k, 'q': q, 'N': float(r['N']), 'W': float(r['W']), 'nb': nb,
                        'best': int(r['best']), 'own_key': tuple(keys[q]), 'nb_key': tuple(keys[nb]),
                        'best_key': tuple(keys[r['best']]), 'best_is_nb': int(r['best']) in pl.neighbours(q, len(C)),
                        'show_N': showable(sent, text(q), text(nb), fq, flags[keys[nb][1]]),
                        'show_W': showable(sent, text(q), text(r['best']), fq, flags[keys[r['best']][1]])})
    return out


def native_pass(root, membership):
    p = _paths(root)
    member = pl._membership(membership)
    X = np.load(p['vectors'], mmap_mode='r')
    _idf, got, _structure, doc_ids = pf._structure_pass(p, member)
    if got != pm.EXPECT:
        raise SystemExit(f'population differs from PL-01: {got} != {pm.EXPECT}')
    if len(doc_ids) != DOCUMENTS:
        raise SystemExit(f'population documents with hosts: {len(doc_ids)} != {DOCUMENTS}')
    cache = {}

    def elig(d):
        cache.clear()
        cache[d] = rp._source_paragraphs(d)
        return rp.eligible_flags(cache[d])
    frames = pl._documents(p['frame'])
    out = []
    for k, rec in enumerate(pw._records(p, member, X, doc_ids, elig)):
        d = doc_ids[k]
        for fd, rows in frames:
            if fd == d:
                break
        else:
            raise SystemExit('frame order differs from the records')
        out.extend(natives_of(rec, k, {r['sentence_id']: r['text'] for _, r in rows}, cache[d]))
    return out, doc_ids, got, p


def check_candidates(nat, thr_n, thr_w, pl03, pl05, expect=CANDIDATES):
    got_n = {(x['sid'], tuple(x['nb_key'])) for x in nat if x['N'] >= thr_n}
    got_w = {(x['sid'], tuple(x['best_key'])) for x in nat if x['W'] >= thr_w}
    want_n = {(r['sentence_id'], tuple(r['neighbour'])) for r in pl03}
    want_w = {(r['sentence_id'], tuple(r['best'])) for r in pl05}
    faults = []
    if expect is not None and (len(want_n), len(want_w)) != (expect, expect):
        faults.append(f'candidate files hold {len(want_n)} and {len(want_w)}, not {expect}')
    if got_n != want_n:
        faults.append(f'N candidates differ from PL-03 ({len(got_n ^ want_n)} pairs)')
    if got_w != want_w:
        faults.append(f'W candidates differ from PL-05 ({len(got_w ^ want_w)} pairs)')
    if faults:
        raise SystemExit('refused: ' + '; '.join(faults))


# --- draw ----------------------------------------------------------------------------------------------------------

def draw(nat, thr, rng=None):
    rng = np.random.default_rng(DRAW_SEED) if rng is None else rng
    nat = sorted(nat, key=lambda x: x['sid'])
    med = {s: float(np.median([x[s] for x in nat])) for s in SCORES}

    def cand(x):
        return x['N'] >= thr['N'] or x['W'] >= thr['W']
    drawn, used, groups, pools = set(), set(), {}, {}
    for g in GROUPS:
        s, kind = g.split('/')
        if kind == 'candidate':
            pool = [x for x in nat if x['show_' + s] and x[s] >= thr[s] and x['sid'] not in drawn]
        else:
            pool = [x for x in nat if x['show_' + s] and x[s] < med[s] and not cand(x) and x['sid'] not in drawn]
        pools[g] = len(pool)
        per_doc, take = Counter(), []
        for j in rng.permutation(len(pool)):
            if len(take) == SIZE:
                break
            x = pool[j]
            if per_doc[x['doc']] >= PER_DOC or (x['doc'], x['q']) in used:
                continue
            take.append(x)
            per_doc[x['doc']] += 1
            used.add((x['doc'], x['q']))
            drawn.add(x['sid'])
        groups[g] = take
    info = {'median': med, 'pools': pools, 'drawn': {g: len(v) for g, v in groups.items()},
            'documents': {g: len({x['doc'] for x in v}) for g, v in groups.items()},
            'showable': {s: sum(x['show_' + s] for x in nat) for s in SCORES}}
    return groups, info


def own_first(groups, rng) -> dict:
    out = {}
    for g in GROUPS:
        n = len(groups[g])
        perm = rng.permutation(n)
        for rank, j in enumerate(perm):
            out[groups[g][j]['sid']] = bool(rank < n // 2)
    return out


def development(nat, groups, doc_order) -> list:
    drawn = {x['sid'] for g in groups.values() for x in g}
    by = defaultdict(list)
    for x in nat:
        if x['show_N'] and x['sid'] not in drawn:
            by[x['doc']].append(x)
    out = []
    for d in doc_order:
        if by[d]:
            out.append(min(by[d], key=lambda x: x['sid']))
        if len(out) == DEV:
            break
    return out


def _texts(p, doc_ids, wanted):
    """{sid: (sentence, own paragraph text, other paragraph text)} for the wanted natives, one document at a time."""
    by = defaultdict(list)
    for x, other_key in wanted:
        by[doc_ids[x['doc']]].append((x, other_key))
    out = {}
    for d, rows in pl._documents(p['frame']):
        if d not in by:
            continue
        texts = {r['sentence_id']: r['text'] for _, r in rows}
        paras = rp._source_paragraphs(d)
        for x, ok in by[d]:
            out[x['sid']] = (texts[x['sid']], paras[x['own_key'][1]][3], paras[ok[1]][3])
    return out


def make_item(name, x, group, score, first, text):
    sentence, own, other = text
    shown = take_out(sentence, own)
    if shown is None:
        raise SystemExit('refused: a drawn sentence is not found in its paragraph')
    key = x['nb_key'] if score == 'N' else x['best_key']
    return {'item': name, 'group': group, 'score': score, 'sentence_id': x['sid'], 'doc': x['doc'], 'q': x['q'],
            'other_key': list(key), 'value': x[score], 'best_is_nb': x['best_is_nb'], 'own_first': first,
            'sentence': rp._clean(sentence), 'own': shown, 'other': rp._clean(other)}


def sample(root, membership, out) -> dict:
    out = Path(out)
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: a freeze exists; the sample is fixed')
    res_path = out.parent / 'pl05-r313' / 'results.json'
    if _file_sha(res_path) != PL05_RESULTS_SHA256:
        raise SystemExit('refused: PL-05 results differ from the pinned sha256')
    th = json.loads(res_path.read_text())['figures']['thresholds']['centred']
    thr = {'N': th['N']['threshold_used'], 'W': th['W']['count_threshold']['threshold']}
    if (round(thr['N'], 6), round(thr['W'], 6)) != (0.248831, 0.397621):
        raise SystemExit(f'refused: thresholds {thr}')
    pl03 = list(ec.read_jsonl(out.parent / 'pl03-r313' / 'candidates.jsonl'))
    pl05 = list(ec.read_jsonl(out.parent / 'pl05-r313' / 'candidates.jsonl'))
    nat, doc_ids, got, p = native_pass(root, membership)
    if len(nat) != NATIVES:
        raise SystemExit(f'refused: {len(nat)} natives, not {NATIVES}')
    check_candidates(nat, thr['N'], thr['W'], pl03, pl05)
    rng = np.random.default_rng(DRAW_SEED)
    groups, info = draw(nat, thr, rng)
    first = own_first(groups, rng)
    dev = development(nat, groups, range(len(doc_ids)))
    wanted = [(x, x['nb_key'] if g.startswith('N') else x['best_key']) for g in GROUPS for x in groups[g]]
    wanted += [(x, x['nb_key']) for x in dev]
    texts = _texts(p, doc_ids, wanted)
    out.mkdir(parents=True, exist_ok=True)
    items, k = [], 0
    for g in GROUPS:
        for x in groups[g]:
            items.append(make_item(f'p{k:03d}', x, g, g[0], first[x['sid']], texts[x['sid']]))
            k += 1
    devs = [make_item(f'd{j:03d}', x, 'development', 'N', j % 2 == 0, texts[x['sid']]) for j, x in enumerate(dev)]
    for name, rows in (('sample.jsonl', items), ('development.jsonl', devs)):
        with (out / name).open('w', encoding='utf-8') as fh:
            for it in rows:
                fh.write(json.dumps(it, ensure_ascii=False) + '\n')
    record = {'sample_sha256': _file_sha(out / 'sample.jsonl'), 'development_sha256': _file_sha(out / 'development.jsonl'),
              'natives': len(nat), 'documents': len(doc_ids), 'population': got, 'thresholds': thr, **info,
              'own_first': {g: sum(first[x['sid']] for x in groups[g]) for g in GROUPS},
              'largest_per_document': {g: max(Counter(x['doc'] for x in v).values()) if v else 0
                                       for g, v in groups.items()},
              'development_documents': len({x['doc'] for x in dev}),
              'inputs_sha256': {'membership': _file_sha(membership), 'frame': _file_sha(p['frame']),
                                'vectors': _file_sha(p['vectors']), 'pl05_results': PL05_RESULTS_SHA256,
                                'pl03_candidates': _file_sha(out.parent / 'pl03-r313' / 'candidates.jsonl'),
                                'pl05_candidates': _file_sha(out.parent / 'pl05-r313' / 'candidates.jsonl')},
              'code_sha256': _file_sha(Path(__file__).resolve())}
    (out / 'sample.json').write_text(json.dumps(record, indent=1), encoding='utf-8')
    return record


# --- prompt, parse -------------------------------------------------------------------------------------------------

def prompt(item) -> str:
    a, b = (item['own'], item['other']) if item['own_first'] else (item['other'], item['own'])
    return PROMPT.format(sentence=item['sentence'], a=a, b=b)


def parse(reply):
    t = tp._THINK.sub('', reply or '').strip(string.whitespace + string.punctuation).upper()
    if t.startswith('CANNOT TELL'):
        return 'cannot tell'
    m = _LETTER.match(t)
    return m.group(1) if m else None


def meaning(answer, own_first) -> str:
    if answer == 'cannot tell':
        return answer
    return 'own' if (answer == 'A') == bool(own_first) else 'other'


# --- freeze --------------------------------------------------------------------------------------------------------

def freeze(out) -> dict:
    out = Path(out)
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: freeze.json exists; resume label, never a second freeze')
    if (out / 'smoke.jsonl').exists() or (out / 'labels.jsonl').exists():
        raise SystemExit('refused: replies exist without a freeze')
    meta = json.loads((out / 'sample.json').read_text())
    if (_file_sha(out / 'sample.jsonl'), _file_sha(out / 'development.jsonl')) != (meta['sample_sha256'],
                                                                                    meta['development_sha256']):
        raise SystemExit('refused: the sample differs from sample.json')
    record = {'sample_sha256': meta['sample_sha256'], 'development_sha256': meta['development_sha256'],
              'sample_json_sha256': _file_sha(out / 'sample.json'), 'prompt': PROMPT, 'parse_rule': PARSE_RULE,
              'prompt_sha256': PROMPT_SHA256, 'models': {p: tp.PROVIDERS[p][2] for p in MODELS},
              'call': {'temperature': 0, 'max_tokens': MAX_TOKENS, 'timeout_s': TIMEOUT,
                       'minimax_extra_body': {'thinking': {'type': 'disabled'}}},
              'caps': {'smoke': SMOKE_CAP, 'main': MAIN_CAP, 'attempts_per_item_reader': ATTEMPTS,
                       'smoke_least_parsed': SMOKE_LEAST},
              'code_sha256': _file_sha(Path(__file__).resolve()), 'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    (out / 'freeze.json').write_text(json.dumps(record, indent=1), encoding='utf-8')
    return record


def check_frozen(out) -> dict:
    out = Path(out)
    if not (out / 'freeze.json').exists():
        raise SystemExit('refused: no freeze.json; freeze before any call')
    fz = json.loads((out / 'freeze.json').read_text())
    if (_file_sha(out / 'sample.jsonl') != fz['sample_sha256'] or _file_sha(out / 'development.jsonl') !=
            fz['development_sha256'] or fz['prompt_sha256'] != PROMPT_SHA256):
        raise SystemExit('refused: the sample or the prompt differs from freeze.json')
    return fz


# --- read ----------------------------------------------------------------------------------------------------------

def _log(path):
    try:
        with open(path, encoding='utf-8') as fh:
            for line in fh:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue
    except FileNotFoundError:
        return


def answers(path, prompt_hash) -> dict:
    return {(r['item'], r['provider']): r['label'] for r in _log(path)
            if r.get('event') == 'reply' and r.get('prompt_sha256') == prompt_hash and r.get('label')}


def read_items(items, models, log_path, prompt_hash, cap, attempts=ATTEMPTS, backoff=BACKOFF) -> dict:
    done = answers(log_path, prompt_hash)
    tried = Counter()
    total = 0
    for r in _log(log_path):
        if r.get('event') == 'sent':
            total += 1
            tried[(r['item'], r['provider'])] += 1
        elif r.get('event') == 'exhausted':
            tried[(r['item'], r['provider'])] = attempts
    new, hit = 0, False
    with open(log_path, 'a', encoding='utf-8') as fh:
        def write(rec):
            fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fh.flush()
        for item in items:
            for p, model in models.items():
                key = (item['item'], p)
                if key in done:
                    continue
                while tried[key] < attempts:
                    if total >= cap:
                        hit = True
                        break
                    total += 1
                    new += 1
                    tried[key] += 1
                    base = {'item': item['item'], 'provider': p, 'attempt': tried[key], 'prompt_sha256': prompt_hash}
                    write({'event': 'sent', **base})
                    t = time.time()
                    try:
                        reply = model(prompt(item), temperature=0)
                    except tp.TrialProviderError as exc:
                        write({'event': 'error', **base, 'error': str(exc),
                               'failure': getattr(model, 'last_failure_meta', None)})
                        if not exc.retryable:
                            write({'event': 'exhausted', **base})
                            break
                        if tried[key] < attempts:
                            time.sleep(backoff * tried[key])
                        continue
                    label = parse(reply)
                    write({'event': 'reply', **base, 'model': model.model_id, 'label': label, 'reply': reply,
                           'seconds': round(time.time() - t, 2), 'meta': getattr(model, 'last_reply_meta', None)})
                    if label:
                        break
                if hit:
                    break
            if hit:
                break
    return {'attempts': total, 'new_attempts': new, 'stopped_at_cap': hit,
            'answered': len(answers(log_path, prompt_hash))}


def diagnostics(log_path) -> dict:
    """Whitelisted: failure metas from trial_provider, counts of errors and unparsed replies; no reply text."""
    out = {p: {'errors': 0, 'unparsed': 0, 'failures': []} for p in MODELS}
    for r in _log(log_path):
        p = r.get('provider')
        if p not in out:
            continue
        if r.get('event') == 'error':
            out[p]['errors'] += 1
            out[p]['failures'].append(r.get('failure'))
        elif r.get('event') == 'reply' and not r.get('label'):
            out[p]['unparsed'] += 1
    return out


def smoke(dev, models, log_path, prompt_hash) -> dict:
    st = read_items(dev, models, log_path, prompt_hash, SMOKE_CAP)
    got = answers(log_path, prompt_hash)
    parsed = {p: sum((it['item'], p) in got for it in dev) for p in models}
    passed = all(v >= SMOKE_LEAST for v in parsed.values())
    out = {**st, 'parsed': parsed, 'items': len(dev), 'passed': passed}
    if not passed:
        out['diagnostics'] = diagnostics(log_path)
    return out


def cloud_models() -> dict:
    return {'minimax': tp.cloud_model('minimax', timeout=TIMEOUT, max_tokens=MAX_TOKENS,
                                      extra_body={'thinking': {'type': 'disabled'}}),
            'deepseek': tp.cloud_model('deepseek', timeout=TIMEOUT, max_tokens=MAX_TOKENS)}


def label(out, models=None) -> dict:
    out = Path(out)
    fz = check_frozen(out)
    models = cloud_models() if models is None else models
    if (out / 'smoke.json').exists():
        sm = json.loads((out / 'smoke.json').read_text())
    else:
        sm = smoke(list(ec.read_jsonl(out / 'development.jsonl')), models, out / 'smoke.jsonl', fz['prompt_sha256'])
        (out / 'smoke.json').write_text(json.dumps(sm, indent=1), encoding='utf-8')
    if not sm['passed']:
        return {'status': 'blocked', 'smoke': sm}
    st = read_items(list(ec.read_jsonl(out / 'sample.jsonl')), models, out / 'labels.jsonl', fz['prompt_sha256'],
                    MAIN_CAP)
    return {'status': 'read', 'smoke': {k: sm[k] for k in ('attempts', 'parsed', 'passed')}, 'main': st}


# --- figures -------------------------------------------------------------------------------------------------------

def rate(items, got, group, p) -> dict:
    mine = [it for it in items if it['group'] == group]
    c = Counter()
    for it in mine:
        a = got.get((it['item'], p))
        if a is None:
            c['unanswered'] += 1
        else:
            c[meaning(a, it['own_first'])] += 1
            c['letter ' + a] += a in ('A', 'B')
    n = len(mine)
    parsed = n - c['unanswered']
    return {'items': n, 'other': c['other'], 'own': c['own'], 'cannot_tell': c['cannot tell'],
            'unanswered': c['unanswered'], 'rival_rate': c['other'] / n if n else None,
            'unanswered_share': c['unanswered'] / n if n else None, 'A': c['letter A'], 'B': c['letter B'],
            'share_A': c['letter A'] / parsed if parsed else None}


def _per_doc(items, got, group, p, n_docs):
    other, n = np.zeros(n_docs), np.zeros(n_docs)
    for it in items:
        if it['group'] == group:
            n[it['doc']] += 1
            a = got.get((it['item'], p))
            other[it['doc']] += a is not None and meaning(a, it['own_first']) == 'other'
    return other, n


def difference(items, got, score, p, idx, n_docs) -> dict:
    co, cn = _per_doc(items, got, f'{score}/candidate', p, n_docs)
    ko, kn = _per_doc(items, got, f'{score}/control', p, n_docs)
    if not cn.sum() or not kn.sum():
        return {'point': None, 'ci95': None, 'dropped': BOOT}
    point = co.sum() / cn.sum() - ko.sum() / kn.sum()
    a, b = cn[idx].sum(1), kn[idx].sum(1)
    keep = (a > 0) & (b > 0)
    f = co[idx].sum(1)[keep] / a[keep] - ko[idx].sum(1)[keep] / b[keep]
    dropped = int((~keep).sum())
    ci = [float(np.percentile(f, 2.5)), float(np.percentile(f, 97.5))] if dropped <= DROP_SHARE * BOOT else None
    return {'point': float(point), 'ci95': ci, 'dropped': dropped}


def decide(readers, n_cand, n_ctrl, unanswered, dropped) -> dict:
    out = {'label': LABEL}
    if n_cand < LEAST_GROUP or n_ctrl < LEAST_GROUP:
        return {**out, 'reading': 'cannot tell at this size', 'why': f'{n_cand} candidates, {n_ctrl} controls'}
    if any(unanswered[p] > UNSTEADY for p in readers):
        return {**out, 'reading': 'instrument unsteady', 'why': 'a reader left over 15 % of a group unanswered'}
    if dropped > DROP_SHARE * BOOT:
        return {**out, 'reading': 'cannot tell at this size', 'why': f'{dropped} resamples dropped'}
    above = [readers[p]['lo'] > 0 for p in readers]
    if not all(above):
        return {**out, 'reading': 'readers do not agree with the list'}
    if all(readers[p]['cand_rate'] >= BAR for p in readers):
        return {**out, 'reading': 'readers agree with the list'}
    return {**out, 'reading': 'readers agree weakly'}


def _kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if not len(a):
        return float('nan')
    po = float((a == b).mean())
    pe = sum(float((a == x).mean() * (b == x).mean()) for x in ('A', 'B', 'cannot tell'))
    return (po - pe) / (1 - pe) if pe < 1 else float('nan')


def kappa_block(items, got, group, idx) -> dict:
    x, y = MODELS
    both = [it for it in items if it['group'] == group and (it['item'], x) in got and (it['item'], y) in got]
    la = [got[(it['item'], x)] for it in both]
    lb = [got[(it['item'], y)] for it in both]
    docs = np.array([it['doc'] for it in both], int)
    figs = []
    for row in idx:
        cnt = Counter(row.tolist())
        sel = [j for j, d in enumerate(docs) for _ in range(cnt.get(int(d), 0))]
        figs.append(_kappa([la[j] for j in sel], [lb[j] for j in sel]))
    f = np.array(figs)
    good = f[~np.isnan(f)]
    k = _kappa(la, lb)
    return {'both_answered': len(both), 'kappa': None if np.isnan(k) else k,
            'ci95': [float(np.percentile(good, 2.5)), float(np.percentile(good, 97.5))] if len(good) else None,
            'resamples_dropped': int(np.isnan(f).sum())}


def _sub_rate(rows, got, p):
    if not rows:
        return {'items': 0, 'rival_rate': None}
    other = sum(1 for it in rows if (it['item'], p) in got and meaning(got[(it['item'], p)], it['own_first']) == 'other')
    return {'items': len(rows), 'rival_rate': other / len(rows)}


def summarise(items, got, n_docs=DOCUMENTS) -> dict:
    idx = pm.resample_index(n_docs, BOOT, BOOT_SEED)
    groups = {g: {p: rate(items, got, g, p) for p in MODELS} for g in GROUPS}
    scores = {}
    for s in SCORES:
        cand, ctrl = f'{s}/candidate', f'{s}/control'
        readers, rows, dropped = {}, {}, 0
        for p in MODELS:
            d = difference(items, got, s, p, idx, n_docs)
            dropped = d['dropped']
            rows[p] = {'candidate': groups[cand][p], 'control': groups[ctrl][p], 'difference': d}
            readers[p] = {'lo': d['ci95'][0] if d['ci95'] else None, 'cand_rate': groups[cand][p]['rival_rate']}
        unanswered = {p: max(groups[cand][p]['unanswered_share'] or 0, groups[ctrl][p]['unanswered_share'] or 0)
                      for p in MODELS}
        n_c = sum(it['group'] == cand for it in items)
        n_k = sum(it['group'] == ctrl for it in items)
        scores[s] = {'name': NAMES[s], **decide(readers, n_c, n_k, unanswered, dropped), 'candidates': n_c,
                     'controls': n_k, 'resamples_dropped': dropped, 'readers': rows}
    x, y = MODELS
    agreed = [it for it in items if all((it['item'], p) in got and meaning(got[(it['item'], p)], it['own_first'])
                                        == 'other' for p in MODELS)]
    halves = {}
    for g in ('N/candidate', 'W/candidate'):
        mine = sorted((it for it in items if it['group'] == g), key=lambda it: (-it['value'], it['item']))
        up, low = mine[:len(mine) // 2], mine[len(mine) // 2:]
        halves[g] = {p: {'upper': _sub_rate(up, got, p), 'lower': _sub_rate(low, got, p)} for p in MODELS}
    wc = [it for it in items if it['group'] == 'W/candidate']
    beside = {
        'kappa': {g: kappa_block(items, got, g, idx) for g in GROUPS},
        'share_A': {p: {g: groups[g][p]['share_A'] for g in GROUPS} for p in MODELS},
        'by_own_first': {g: {p: {'own_first': _sub_rate([it for it in items if it['group'] == g and it['own_first']],
                                                        got, p),
                                 'other_first': _sub_rate([it for it in items if it['group'] == g and
                                                           not it['own_first']], got, p)} for p in MODELS}
                         for g in GROUPS},
        'cannot_tell_unanswered': {g: {p: {'cannot_tell': groups[g][p]['cannot_tell'],
                                           'unanswered': groups[g][p]['unanswered']} for p in MODELS} for g in GROUPS},
        'by_best_is_neighbour': {'W/candidate': {p: {'neighbour': _sub_rate([it for it in wc if it['best_is_nb']], got, p),
                                                     'not_neighbour': _sub_rate([it for it in wc if not it['best_is_nb']],
                                                                                got, p)} for p in MODELS}},
        'by_score_half': halves,
        'both_name_other': {g: sum(it['group'] == g for it in agreed) for g in GROUPS}}
    return {'scores': scores, 'groups': groups, 'beside': beside, 'agreed': agreed, 'limits': LIMITS}


def report(out) -> dict:
    out = Path(out)
    fz = check_frozen(out)
    items = list(ec.read_jsonl(out / 'sample.jsonl'))
    got = answers(out / 'labels.jsonl', fz['prompt_sha256'])
    res = summarise(items, got)
    agreed = res.pop('agreed')
    with (out / 'agreed.jsonl').open('w', encoding='utf-8') as fh:
        for it in agreed:
            fh.write(json.dumps({'sentence_id': it['sentence_id'], 'score': it['score'], 'other': it['other_key']}) + '\n')

    def count(path):
        log = list(_log(path))
        return {'attempts': sum(r.get('event') == 'sent' for r in log), 'errors': sum(r.get('event') == 'error'
                                                                                       for r in log),
                'replies': sum(r.get('event') == 'reply' for r in log)}
    result = {'row': 'PL-07', 'built_by': 'LLM-built stand-in read; no expert judgment',
              'freeze_sha256': _file_sha(out / 'freeze.json'), 'sample_sha256': fz['sample_sha256'],
              'attempts': {'smoke': count(out / 'smoke.jsonl'), 'main': count(out / 'labels.jsonl'),
                           'caps': {'smoke': SMOKE_CAP, 'main': MAIN_CAP}}, **res}
    result = json.loads(json.dumps(result, default=float))
    path = out / 'results.json'
    path.write_text(json.dumps(result, indent=1), encoding='utf-8')
    (out / 'results.json.sha256').write_text(f'{_file_sha(path)}  results.json\n', encoding='utf-8')
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('sample')
    s.add_argument('--root', required=True)
    s.add_argument('--membership', required=True)
    s.add_argument('--out', required=True)
    for name in ('freeze', 'label', 'report'):
        sub.add_parser(name).add_argument('--out', required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'sample':
        got = sample(a.root, a.membership, a.out)
        print(json.dumps({k: v for k, v in got.items() if k not in ('inputs_sha256',)}))
    elif a.cmd == 'freeze':
        got = freeze(a.out)
        print('frozen', got['frozen_at'], 'sha256', _file_sha(Path(a.out) / 'freeze.json'), 'sample',
              got['sample_sha256'])
    elif a.cmd == 'label':
        print(json.dumps(label(a.out)))
    else:
        got = report(a.out)
        print(json.dumps({'attempts': got['attempts'], 'scores': {
            s: {k: v for k, v in got['scores'][s].items() if k != 'readers'} for s in SCORES}}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
