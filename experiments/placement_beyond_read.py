"""PL-10: a careful read beyond shared words of PL-09's word-silent native candidates (LLM-built; no expert judgment).

Does PL-08's careful reader, unchanged, name the paragraph the centred vector points to for PL-09's word-silent native
candidates more often than for word-silent native sentences the vector does not flag? Criteria are frozen in row PL-10
of ``docs/todo-09-corpus.md`` (D-034). Readers: the two D-019 trial readers (MiniMax-M3, thinking left on;
deepseek-v4-flash) exactly as PL-08's Arm 2 sends them (D-031 stand-ins). Callers, in this order (its own command line;
unwired by design, the reading against OP-01's marks wires the placement modules)::

    OMP_NUM_THREADS=2 python -m experiments.placement_beyond_read check --root ROOT --out OUT
    python -m experiments.placement_beyond_read freeze --out OUT
    python -m experiments.placement_beyond_read label  --out OUT     (smoke step first; resumable; never a second freeze)
    python -m experiments.placement_beyond_read report --out OUT

``ROOT`` is the private output folder (PL-09's pinned inputs under it); ``OUT`` is private (``moves/pl10-r313``);
PL-09's outputs are read from ``OUT/../pl09-r313`` and PL-08's freeze from ``OUT/../pl08-r313``.

Reused unchanged: ``placement_reread`` (``mark``, ``prompt`` via ``read_items``, ``parse``, ``read_items``, ``smoke``,
``cloud_models``, ``pinned``, ``PROMPT``, ``PARSE_RULE``, ``PROMPT_SHA256``); ``placement_read`` (``showable``,
``take_out``, ``answers``, ``rate``, ``difference``, ``kappa_block``, ``_sub_rate``, ``_log``); ``placement_candidates
.misfit_vec``; ``placement_beyond_words.PINS``; ``placement_recovery`` (``_documents``, ``_paragraphs``,
``_membership``); ``planted_misplacement`` (``hosts``, ``resample_index``); ``service.review_placement``
(``_source_paragraphs``, ``eligible_flags``, ``_clean``); ``trial_provider.PROVIDERS``.

Choices this file makes where the row leaves them open, fixed and committed before ``check``:

* Documents, paragraphs and centred rows as PL-09 builds them (``placement_beyond_words.collect``): the frame grouped by
  document, population paragraphs from the membership, documents with at least one host numbered in frame order (the
  ``d`` of ``units.jsonl``); centred rows = the document's frame vectors minus their mean. ``misfit_vec`` on host h
  gives each sentence's pointed neighbour; the other paragraph's key is that population paragraph's key (section key,
  source paragraph number), as PL-03 names it. The run stops when, for any of the 151 candidates, that key is not the
  pinned ``neighbour`` (naming how many differ). Recomputed misfits and neighbours that differ from ``units.jsonl``
  are counted in ``check.json`` (no stop; the row names none); the median and the pools use ``units.jsonl``'s misfit.
* The other paragraph's text "as PL-07 builds them for N" (``placement_read.natives_of``): own text = source paragraph
  ``own_key[1]`` (raw), other text = source paragraph ``neighbour_key[1]`` (raw), flags = ``eligible_flags`` over all
  the document's source paragraphs, sentence = its frame text (raw); showable = ``placement_read.showable`` of these.
* Word-silent = ``silent`` in ``units.jsonl``; "not one of PL-03's 938" = sentence id not in PL-03's pinned
  ``candidates.jsonl``; median = ``numpy.median`` of ``misfit`` over all word-silent natives; a control has misfit
  strictly below it. Candidates = rows of the pinned list (all word-silent, all among the 938).
* Draw: ``default_rng(20261214)``; the candidate group then the control group, each pool sorted by sentence id and
  taken in ``rng.permutation`` order; per document at most 3 within the group; an own paragraph (document, host index)
  used once across both groups; no sentence twice; the candidate group has no size cap, the control group stops at n_c
  (or at its pool's end, counted). Then ``own_first`` from the same generator, group by group: the first n // 2 items
  of a permutation show the own paragraph as A. Items p000.. in group order, draw order (the number is never sent).
* Development: the first sentence by id per document, in document order, among the showable word-silent natives not
  drawn; the first eight; own-first alternates by item number (d000 own first). Never counted.
* Item text as PL-07 (``make_item``): sentence ``_clean``-ed; own = ``take_out``; other = ``_clean`` of the other
  paragraph; then PL-08's ``mark`` on the raw sentence, the own and the document's source paragraphs gives the marked
  own paragraph and whether the sentence opens it. Items carry |S|, wm, TF-IDF misfit, eligible host and rule-2 from
  ``units.jsonl`` for the beside figures (none of them is sent).
* Freeze: this file's own ``freeze.json`` with PL-08's fields; ``caps.main`` = 12 x n_c (3 attempts x 2 readers x n_c
  items x 2 groups). Label: PL-08's ``smoke`` (cap 24, at least 7 of 8 parsed per reader), then ``read_items`` on all
  items against ``caps.main``; resumable from the logs.
* Figures: PL-07's ``rate`` and ``difference`` with group names ``N/candidate`` and ``N/control`` (the vector's
  neighbour); resamples ``planted_misplacement.resample_index(65, 2000, 20261209)`` (= ``default_rng(20261209)``),
  whole documents with their items; dropped = the larger count over the two readers. Strict = wm < 0; both-silent =
  TF-IDF misfit <= 0; body = eligible host; long = rule-2 sentence; a subset's interval only with 30 or more
  candidates and 30 or more controls.

Memory: ``units.jsonl``'s native scalars (27,707) and one document's vectors and source paragraphs at a time; texts
only for the drawn and development items. LLM-built figures; no expert judgment.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import placement_beyond_words as bw
from experiments import placement_candidates as pc
from experiments import placement_read as pr
from experiments import placement_recovery as pl
from experiments import placement_reread as rr
from experiments import planted_misplacement as pm
from experiments import trial_provider as tp
from experiments.moves_inventory import _paths
from service import review_placement as rp

GROUPS = ('N/candidate', 'N/control')
CAND, CTRL = GROUPS
MODELS = pr.MODELS
CANDIDATES_SHA256 = '59725da6603f5be49d3d6da8a438a4036bfbc64fad250c8053dcdf2d48593b0c'
UNITS_SHA256 = '3876b420537c5953c165d2a036616a052892f980d19e0b75c71eda889f26f23f'
PL09_RESULTS_SHA256 = 'e78e3c25ce80a289cd5c35978220ca846c69a915530f53ad61e588e6ec3c2958'
PL08_FREEZE_SHA256 = '2c1235988cc9e2024a6eb9731c8b0827a9af6874e3381e192f4ba692375c3230'
PL08_PROMPT_SHA256 = '95558bcf816dc17757b8012acdf75a8b2c4d0f91c6428b00d83c74aee49ea0a8'
N_CANDIDATES, PL03_CANDIDATES, NATIVES = 151, 938, 27707
DRAW_SEED, BOOT_SEED, BOOT, DOCUMENTS = 20261214, 20261209, 2000, 65
PER_DOC, DEV = 3, 8
LEAST_GROUP, UNSTEADY, DROP_SHARE, BAR = 30, 0.15, 0.05, 0.25
SIZE = 'cannot tell at this size'
UNSTEADY_READING = 'instrument unsteady'
STRONG = "careful readers name the vector's paragraph beyond shared words"
WEAK = 'careful readers name it beyond shared words, weakly'
NOT = 'not shown beyond shared words at this size'
LABEL = ("LLM-built stand-in read of PL-09's word-silent native candidates, one draw; no expert judgment; the "
         "operator's marks outrank it")
LIMITS = [
    'LLM readers, not people, not shown to judge placement (no figure on plants)',
    'a reader agreeing with the vector is not the sentence being misplaced',
    'the marker gives the own paragraph a visible gap, which may favour it',
    'controls are the lower half of word-silent natives, so the contrast is candidates against clearly unflagged '
    'sentences',
    'candidates and controls may differ in length and kind (|S| reported, not matched)',
    "word-silent is the unweighted rule's silence only",
    'the reader may still follow words the rule does not count (function words of under 3 letters, TF-IDF weights)',
    'showable items only',
    'at most 151 candidates, one draw',
    '"not shown" means not shown at this size, not shown absent']


def _module_sha() -> str:
    return ec.sha256(Path(__file__).resolve())


pinned = rr.pinned


def check_pl08(freeze_path, sha=PL08_FREEZE_SHA256):
    """PL-08's freeze.json has its pinned sha256 and its prompt hash is placement_reread's, unchanged."""
    pinned(freeze_path, sha)
    got = json.loads(Path(freeze_path).read_text())['prompt_sha256']
    if not (rr.PROMPT_SHA256 == got == PL08_PROMPT_SHA256):
        raise SystemExit("refused: placement_reread's prompt hash differs from PL-08's frozen prompt_sha256")


def _key(k) -> str:
    return json.dumps(list(k))


def check_neighbours(cands, named):
    """Stop unless the vector's neighbour (``named``: sentence id -> key) is the pinned neighbour for every candidate."""
    differ = sum(_key(named[c['sentence_id']]) != _key(c['neighbour']) if c['sentence_id'] in named else 1
                 for c in cands)
    if differ:
        raise SystemExit(f'refused: the vector names another neighbour for {differ} of {len(cands)} candidates')


# --- pools, draw ---------------------------------------------------------------------------------------------------

def pools(nat):
    """(candidate pool, control pool, median); ``nat`` rows carry sid, doc, q, misfit, silent, show, cand, pinned."""
    med = float(np.median([x['misfit'] for x in nat if x['silent']]))
    cand = [x for x in nat if x['pinned'] and x['show']]
    ctrl = [x for x in nat if x['silent'] and not x['cand'] and x['misfit'] < med and x['show']]
    return cand, ctrl, med


def draw(cand_pool, ctrl_pool, rng):
    """``placement_read.draw``'s loop for one candidate group (no size cap) and one control group of the same size."""
    drawn, used, groups, sizes = set(), set(), {}, {}
    for g, pool in ((CAND, cand_pool), (CTRL, ctrl_pool)):
        pool = sorted((x for x in pool if x['sid'] not in drawn), key=lambda x: x['sid'])
        sizes[g] = len(pool)
        cap = len(groups[CAND]) if g == CTRL else None
        per_doc, take = Counter(), []
        for j in rng.permutation(len(pool)):
            if cap is not None and len(take) == cap:
                break
            x = pool[j]
            if per_doc[x['doc']] >= PER_DOC or (x['doc'], x['q']) in used or x['sid'] in drawn:
                continue
            take.append(x)
            per_doc[x['doc']] += 1
            used.add((x['doc'], x['q']))
            drawn.add(x['sid'])
        groups[g] = take
    info = {'pools': sizes, 'drawn': {g: len(v) for g, v in groups.items()},
            'documents': {g: len({x['doc'] for x in v}) for g, v in groups.items()},
            'largest_per_document': {g: max(Counter(x['doc'] for x in v).values()) if v else 0
                                     for g, v in groups.items()}}
    return groups, info


def own_first(groups, rng) -> dict:
    out = {}
    for g in GROUPS:
        n = len(groups[g])
        for rank, j in enumerate(rng.permutation(n)):
            out[groups[g][j]['sid']] = bool(rank < n // 2)
    return out


def development(showable_silent, groups) -> list:
    drawn = {x['sid'] for g in groups.values() for x in g}
    by = defaultdict(list)
    for x in showable_silent:
        if x['sid'] not in drawn:
            by[x['doc']].append(x)
    out = []
    for d in sorted(by):
        out.append(min(by[d], key=lambda x: x['sid']))
        if len(out) == DEV:
            break
    return out


# --- check ---------------------------------------------------------------------------------------------------------

def _natives(units_path):
    out = {}
    for r in ec.read_jsonl(units_path):
        if r.get('unit') == 'native':
            out[(r['d'], r['h'], r['i'])] = r
    return out


def corpus_pass(root, units):
    """PL-09's documents: recomputed neighbour key, keys and showable per native host sentence; no text kept."""
    root = Path(root)
    p = _paths(root)
    member = pl._membership(root / 'moves/paragraphs-r313/membership.jsonl')
    X = np.load(p['vectors'], mmap_mode='r')
    rows_out, doc_ids, faults = {}, [], Counter()
    for d, rows in pl._documents(p['frame']):
        keys, groups = pl._paragraphs(rows, member)
        if not groups:
            continue
        hs = pm.hosts(len(groups))
        if not hs:
            continue
        k = len(doc_ids)
        doc_ids.append(d)
        paras = rp._source_paragraphs(d)
        flags = rp.eligible_flags(paras)
        base = rows[0][0]
        dX = np.asarray(X[base:rows[-1][0] + 1], dtype=np.float64)
        mean = dX.mean(axis=0)
        cen = [dX[[i - base for i, _ in g]] - mean for g in groups]
        for h in hs:
            mis, best = pc.misfit_vec(cen, h)
            for i, (_, r) in enumerate(groups[h]):
                u = units.get((k, h, i))
                if u is None or u['sentence_id'] != r['sentence_id']:
                    raise SystemExit('refused: units.jsonl does not match the corpus pass')
                faults['neighbour_differs_from_units'] += int(best[i]) != u['nb']
                faults['misfit_differs_from_units'] += abs(mis[i] - u['misfit']) > 1e-9
                own_k, nb_k = tuple(keys[h]), tuple(keys[best[i]])
                show = bool(u['silent']) and pr.showable(r['text'], paras[own_k[1]][3], paras[nb_k[1]][3],
                                                         flags[own_k[1]], flags[nb_k[1]])
                rows_out[r['sentence_id']] = {'doc_id': d, 'own_key': own_k, 'nb_key': nb_k, 'show': show}
        del cen, dX
    if len(doc_ids) != DOCUMENTS:
        raise SystemExit(f'refused: {len(doc_ids)} documents with hosts, not {DOCUMENTS}')
    return rows_out, doc_ids, dict(faults), p


def _texts(p, wanted):
    """{sid: (raw sentence, own shown, marked own, opens, other cleaned)} for the wanted natives."""
    by = defaultdict(list)
    for sid, row in wanted.items():
        by[row['doc_id']].append((sid, row))
    out = {}
    for d, rows in pl._documents(p['frame']):
        if d not in by:
            continue
        texts = {r['sentence_id']: r['text'] for _, r in rows}
        paras = rp._source_paragraphs(d)
        for sid, row in by[d]:
            sent = texts[sid]
            shown = pr.take_out(sent, paras[row['own_key'][1]][3])
            if shown is None:
                raise SystemExit('refused: a drawn sentence is not found in its paragraph')
            marked, first = rr.mark(sent, shown, paras)
            out[sid] = (rp._clean(sent), shown, marked, first, rp._clean(paras[row['nb_key'][1]][3]))
    return out


def make_item(name, x, group, first, text, unit):
    sentence, shown, marked, opens, other = text
    return {'item': name, 'group': group, 'score': 'N', 'sentence_id': x['sid'], 'doc': x['doc'], 'q': x['q'],
            'other_key': list(x['nb_key']), 'value': unit['misfit'], 'own_first': first, 'sentence': sentence,
            'own': shown, 'other': other, 'marked': marked, 'first': opens, 'size': unit['size'], 'wm': unit['wm'],
            'tfidf': unit['tfidf'], 'elig': unit['elig'], 'rule2': unit['rule2']}


def check(root, out) -> dict:
    root, out = Path(root), Path(out)
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: a freeze exists; the items are fixed')
    pl09, pl08 = out.parent / 'pl09-r313', out.parent / 'pl08-r313'
    pinned(pl09 / 'candidates-beyond-words.jsonl', CANDIDATES_SHA256)
    pinned(pl09 / 'units.jsonl', UNITS_SHA256)
    pinned(pl09 / 'results.json', PL09_RESULTS_SHA256)
    for rel, sha in bw.PINS.items():
        pinned(root / rel, sha)
    check_pl08(pl08 / 'freeze.json')
    cands = list(ec.read_jsonl(pl09 / 'candidates-beyond-words.jsonl'))
    pl03 = {r['sentence_id'] for r in ec.read_jsonl(root / 'moves/pl03-r313/candidates.jsonl')}
    if len(cands) != N_CANDIDATES or len(pl03) != PL03_CANDIDATES:
        raise SystemExit(f'refused: {len(cands)} candidates, {len(pl03)} PL-03 candidates')
    units = _natives(pl09 / 'units.jsonl')
    if len(units) != NATIVES:
        raise SystemExit(f'refused: {len(units)} natives, not {NATIVES}')
    by_sid = {u['sentence_id']: u for u in units.values()}
    cand_ids = {c['sentence_id'] for c in cands}
    if not cand_ids <= pl03 or not all(by_sid[s]['silent'] for s in cand_ids):
        raise SystemExit('refused: a candidate is not a word-silent PL-03 candidate')
    rows, doc_ids, faults, p = corpus_pass(root, units)
    check_neighbours(cands, {s: r['nb_key'] for s, r in rows.items()})
    nat = []
    for (d, h, i), u in sorted(units.items()):
        r = rows[u['sentence_id']]
        nat.append({'sid': u['sentence_id'], 'doc': d, 'q': h, 'misfit': u['misfit'], 'silent': bool(u['silent']),
                    'show': r['show'], 'cand': u['sentence_id'] in pl03, 'pinned': u['sentence_id'] in cand_ids,
                    'nb_key': r['nb_key'], 'own_key': r['own_key'], 'doc_id': r['doc_id']})
    cand_pool, ctrl_pool, med = pools(nat)
    rng = np.random.default_rng(DRAW_SEED)
    groups, info = draw(cand_pool, ctrl_pool, rng)
    first = own_first(groups, rng)
    dev = development([x for x in nat if x['show']], groups)
    wanted = {x['sid']: x for g in GROUPS for x in groups[g]}
    wanted.update({x['sid']: x for x in dev})
    texts = _texts(p, wanted)
    items, k = [], 0
    for g in GROUPS:
        for x in groups[g]:
            items.append(make_item(f'p{k:03d}', x, g, first[x['sid']], texts[x['sid']], by_sid[x['sid']]))
            k += 1
    devs = [make_item(f'd{j:03d}', x, 'development', j % 2 == 0, texts[x['sid']], by_sid[x['sid']])
            for j, x in enumerate(dev)]
    out.mkdir(parents=True, exist_ok=True)
    for name, rws in (('items.jsonl', items), ('development.jsonl', devs)):
        with (out / name).open('w', encoding='utf-8') as fh:
            for it in rws:
                fh.write(json.dumps(it, ensure_ascii=False) + '\n')
    n_c = info['drawn'][CAND]
    rec = {'n_c': n_c, 'candidates': len(cands), 'showable_candidates': len(cand_pool),
           'word_silent_natives': sum(x['silent'] for x in nat),
           'showable_word_silent_natives': sum(x['show'] for x in nat), 'median_misfit_word_silent': med,
           'control_pool_before_draw': len(ctrl_pool), **info,
           'own_first': {g: sum(first[x['sid']] for x in groups[g]) for g in GROUPS},
           'first_in_paragraph': {g: sum(it['first'] for it in items if it['group'] == g) for g in GROUPS},
           'development': len(devs), 'development_documents': len({x['doc'] for x in dev}),
           'units_recompute': faults, 'neighbour_check': f'{N_CANDIDATES} of {N_CANDIDATES} equal',
           'inputs_sha256': {'candidates': CANDIDATES_SHA256, 'units': UNITS_SHA256, 'pl09_results': PL09_RESULTS_SHA256,
                             'pl08_freeze': PL08_FREEZE_SHA256, **bw.PINS},
           'items_sha256': ec.sha256(out / 'items.jsonl'), 'development_sha256': ec.sha256(out / 'development.jsonl'),
           'code_sha256': _module_sha()}
    (out / 'check.json').write_text(json.dumps(rec, indent=1), encoding='utf-8')
    return rec


# --- freeze --------------------------------------------------------------------------------------------------------

def freeze(out) -> dict:
    out = Path(out)
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: freeze.json exists; resume label, never a second freeze')
    if (out / 'smoke.jsonl').exists() or (out / 'labels.jsonl').exists():
        raise SystemExit('refused: replies exist without a freeze')
    n_c = json.loads((out / 'check.json').read_text())['n_c']
    rec = {'items_sha256': ec.sha256(out / 'items.jsonl'), 'development_sha256': ec.sha256(out / 'development.jsonl'),
           'check_json_sha256': ec.sha256(out / 'check.json'), 'prompt': rr.PROMPT, 'parse_rule': rr.PARSE_RULE,
           'prompt_sha256': rr.PROMPT_SHA256, 'models': {p: tp.PROVIDERS[p][2] for p in MODELS},
           'call': {'temperature': 0, 'max_tokens': rr.MAX_TOKENS, 'timeout_s': rr.TIMEOUT, 'extra_body': None},
           'caps': {'smoke': rr.SMOKE_CAP, 'main': 12 * n_c, 'attempts_per_item_reader': rr.ATTEMPTS,
                    'smoke_least_parsed': rr.SMOKE_LEAST},
           'n_c': n_c, 'code_sha256': _module_sha(), 'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    (out / 'freeze.json').write_text(json.dumps(rec, indent=1), encoding='utf-8')
    return rec


def check_frozen(out) -> dict:
    out = Path(out)
    if not (out / 'freeze.json').exists():
        raise SystemExit('refused: no freeze.json; freeze before any call')
    fz = json.loads((out / 'freeze.json').read_text())
    if (ec.sha256(out / 'items.jsonl') != fz['items_sha256'] or ec.sha256(out / 'development.jsonl') !=
            fz['development_sha256'] or fz['prompt_sha256'] != rr.PROMPT_SHA256
            or fz['prompt_sha256'] != PL08_PROMPT_SHA256):
        raise SystemExit('refused: the items or the prompt differ from freeze.json')
    if fz['code_sha256'] != _module_sha():
        raise SystemExit('refused: this module differs from the one frozen')
    return fz


# --- label ---------------------------------------------------------------------------------------------------------

def label(out, models=None) -> dict:
    out = Path(out)
    fz = check_frozen(out)
    models = rr.cloud_models() if models is None else models
    if (out / 'smoke.json').exists():
        sm = json.loads((out / 'smoke.json').read_text())
    else:
        sm = rr.smoke(list(ec.read_jsonl(out / 'development.jsonl')), models, out / 'smoke.jsonl', fz['prompt_sha256'])
        (out / 'smoke.json').write_text(json.dumps(sm, indent=1), encoding='utf-8')
    if not sm['passed']:
        return {'status': 'blocked', 'smoke': sm}
    st = rr.read_items(list(ec.read_jsonl(out / 'items.jsonl')), models, out / 'labels.jsonl', fz['prompt_sha256'],
                       fz['caps']['main'])
    return {'status': 'read', 'smoke': {k: sm[k] for k in ('attempts', 'parsed', 'passed')}, 'main': st}


# --- figures -------------------------------------------------------------------------------------------------------

def decide(readers, n_c, unanswered, dropped) -> dict:
    out = {'label': LABEL}
    if n_c < LEAST_GROUP:
        return {**out, 'reading': SIZE, 'why': f'n_c = {n_c}'}
    if any(unanswered[p] > UNSTEADY for p in readers):
        return {**out, 'reading': UNSTEADY_READING, 'why': 'a reader left over 15 % of a group unanswered'}
    if dropped > DROP_SHARE * BOOT:
        return {**out, 'reading': SIZE, 'why': f'{dropped} resamples dropped'}
    if not all(readers[p]['lo'] is not None and readers[p]['lo'] > 0 for p in readers):
        return {**out, 'reading': NOT}
    if all(readers[p]['cand_rate'] >= BAR for p in readers):
        return {**out, 'reading': STRONG}
    return {**out, 'reading': WEAK}


def _subset(rows, got, idx, n_docs) -> dict:
    c = [it for it in rows if it['group'] == CAND]
    k = [it for it in rows if it['group'] == CTRL]
    out = {}
    for p in MODELS:
        row = {'candidate': pr._sub_rate(c, got, p), 'control': pr._sub_rate(k, got, p)}
        row['difference'] = (pr.difference(rows, got, 'N', p, idx, n_docs)
                             if len(c) >= LEAST_GROUP and len(k) >= LEAST_GROUP else SIZE)
        out[p] = row
    return out


def summarise(items, got, n_docs=DOCUMENTS) -> dict:
    idx = pm.resample_index(n_docs, BOOT, BOOT_SEED)
    groups = {g: {p: pr.rate(items, got, g, p) for p in MODELS} for g in GROUPS}
    rows, readers, dropped = {}, {}, 0
    for p in MODELS:
        d = pr.difference(items, got, 'N', p, idx, n_docs)
        rows[p] = {'candidate': groups[CAND][p], 'control': groups[CTRL][p], 'difference': d}
        dropped = max(dropped, d['dropped'])
        readers[p] = {'lo': d['ci95'][0] if d['ci95'] else None, 'cand_rate': groups[CAND][p]['rival_rate']}
    unanswered = {p: max(groups[CAND][p]['unanswered_share'] or 0, groups[CTRL][p]['unanswered_share'] or 0)
                  for p in MODELS}
    n_c = sum(it['group'] == CAND for it in items)
    n_k = sum(it['group'] == CTRL for it in items)
    dec = decide(readers, n_c, unanswered, dropped)
    strata = {'strict': lambda it: it['wm'] < 0, 'both_silent': lambda it: it['tfidf'] <= 0,
              'body': lambda it: bool(it['elig']), 'long': lambda it: bool(it['rule2'])}

    def mean(g, k):
        v = [float(it[k]) for it in items if it['group'] == g]
        return sum(v) / len(v) if v else None
    beside = {
        'share_A': {p: {g: groups[g][p]['share_A'] for g in GROUPS} for p in MODELS},
        'by_own_first': {g: {p: {'own_first': pr._sub_rate([it for it in items if it['group'] == g and it['own_first']],
                                                           got, p),
                                 'other_first': pr._sub_rate([it for it in items if it['group'] == g
                                                              and not it['own_first']], got, p)} for p in MODELS}
                         for g in GROUPS},
        'cannot_tell_unanswered': {g: {p: {'cannot_tell': groups[g][p]['cannot_tell'],
                                           'unanswered': groups[g][p]['unanswered']} for p in MODELS} for g in GROUPS},
        'kappa': {g: pr.kappa_block(items, got, g, idx) for g in GROUPS},
        'strata': {name: _subset([it for it in items if f(it)], got, idx, n_docs) for name, f in strata.items()},
        'means': {g: {'misfit': mean(g, 'value'), 'size': mean(g, 'size')} for g in GROUPS}}
    return {**dec, 'candidates': n_c, 'controls': n_k, 'resamples_dropped': dropped, 'unanswered_share': unanswered,
            'readers': rows, 'groups': groups, 'beside': beside, 'limits': LIMITS}


def report(out) -> dict:
    out = Path(out)
    fz = check_frozen(out)
    items = list(ec.read_jsonl(out / 'items.jsonl'))
    res = summarise(items, pr.answers(out / 'labels.jsonl', fz['prompt_sha256']))
    chk = json.loads((out / 'check.json').read_text())

    def count(path):
        log = list(pr._log(path))
        return {'attempts': sum(r.get('event') == 'sent' for r in log),
                'errors': sum(r.get('event') == 'error' for r in log),
                'replies': sum(r.get('event') == 'reply' for r in log),
                'unparsed': sum(r.get('event') == 'reply' and not r.get('label') for r in log)}
    counts = {k: chk[k] for k in ('n_c', 'candidates', 'showable_candidates', 'word_silent_natives',
                                  'showable_word_silent_natives', 'median_misfit_word_silent',
                                  'control_pool_before_draw', 'pools', 'drawn', 'documents', 'largest_per_document',
                                  'own_first', 'first_in_paragraph', 'units_recompute')}
    result = {'row': 'PL-10', 'built_by': 'LLM-built stand-in read; no expert judgment',
              'freeze_sha256': ec.sha256(out / 'freeze.json'), 'items_sha256': fz['items_sha256'],
              'attempts': {'smoke': count(out / 'smoke.jsonl'), 'main': count(out / 'labels.jsonl'),
                           'caps': fz['caps']}, 'counts': counts, **res}
    result = json.loads(json.dumps(result, default=float))
    path = out / 'results.json'
    path.write_text(json.dumps(result, indent=1), encoding='utf-8')
    (out / 'results.json.sha256').write_text(f'{ec.sha256(path)}  results.json\n', encoding='utf-8')
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('check')
    c.add_argument('--root', required=True)
    for sp in (c, sub.add_parser('freeze'), sub.add_parser('label'), sub.add_parser('report')):
        sp.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'check':
        got = check(a.root, a.out)
        print(json.dumps({k: v for k, v in got.items() if k != 'inputs_sha256'}))
    elif a.cmd == 'freeze':
        got = freeze(a.out)
        print('frozen', got['frozen_at'], 'sha256', ec.sha256(Path(a.out) / 'freeze.json'))
    elif a.cmd == 'label':
        print(json.dumps(label(a.out)))
    else:
        got = report(a.out)
        print(json.dumps({'reading': got['reading'], 'why': got.get('why'), 'attempts': got['attempts']}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
