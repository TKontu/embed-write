"""PL-12: the careful read inside paragraphs, against distance-matched controls (LLM-built; no expert judgment).

Does PL-08's careful reader, unchanged, name the paragraph the centred vector points to for word-silent interior
native sentences at or above T95 more often than for word-silent interior controls matched on paragraph distance?
Criteria are frozen in row PL-12 of ``docs/todo-09-corpus.md`` (D-034). Readers: the two D-019 trial readers exactly
as PL-08's Arm 2 sends them (D-031 stand-ins). Callers, in this order (its own command line; unwired by design, the
reading against OP-01's marks wires the placement modules)::

    OMP_NUM_THREADS=2 python -m experiments.placement_interior_read check --root ROOT --out OUT
    python -m experiments.placement_interior_read freeze --out OUT
    python -m experiments.placement_interior_read label  --out OUT     (smoke first; resumable; never a second freeze)
    python -m experiments.placement_interior_read report --out OUT

``ROOT`` is the private output folder; ``OUT`` is private (``moves/pl12-r313``); PL-09's outputs are read from
``OUT/../pl09-r313``, PL-08's freeze from ``OUT/../pl08-r313``, PL-10's and PL-11's four files each from
``OUT/../pl10-r313`` and ``OUT/../pl11-r313`` (read only).

Reused unchanged: ``placement_beyond_read`` (``pinned``, ``check_pl08``, ``check_neighbours``, ``_natives``,
``corpus_pass``, ``_texts``, ``make_item``, ``own_first``, ``development``, ``decide``, ``PER_DOC``, constants),
``placement_band_read`` (``check_pl10`` with PL-10's and then PL-11's pins, ``mark_band``, ``check_band``,
``attempts_by_group``, ``_hit``, ``LIMITS``), ``placement_read`` (``take_out``, ``rate``, ``difference``,
``kappa_block``, ``_sub_rate``, ``answers``, ``_log``, ``meaning``), ``placement_reread`` (``mark``, ``smoke``,
``read_items``, ``cloud_models``, ``PROMPT``, ``PARSE_RULE``, ``PROMPT_SHA256``). This module owns ``check``,
``freeze``, ``check_frozen``, ``label``, ``summarise``, ``report`` and the small helpers below.

Choices this file makes where the row leaves them open, fixed and committed before ``check``:

* PL-11's checks re-run as PL-11 runs them: PL-09, PL-08 and PL-10 pins, the 151-neighbour check, ``mark_band`` and
  ``check_band`` (724 in 58 documents, T95 in [0.129, 0.130]), PL-10's 72 sentences counted. Then the candidate flag
  (``mark_candidates``) replaces the band flag: ``pinned`` = word-silent and misfit >= T95 (T95 recomputed the same
  way); ``source`` = ``pl03`` when the sentence is one of PL-03's 938, else ``band``.
* Interior (``edges``, ``is_interior``): for every showable word-silent native (the development source, which holds
  both pools) before the draw: shown = ``take_out(sentence, own source paragraph)``; opens = the ``first`` of
  ``placement_reread.mark(sentence, shown, paras)``; closes = in the one source paragraph whose ``take_out`` equals
  shown (the paragraph ``mark`` uses), with t and s ``_clean``-ed and trailing whitespace stripped, ``k = t.find(s)``
  and ``k + len(s) == len(t)``. Interior = neither. Distance = ``abs(own_key[1] - nb_key[1])``; stratum ``'1'`` when
  it is 1, else ``'more'``.
* Pools (``pools``): candidates = pinned, showable, interior; controls = word-silent, not one of the 938, misfit
  strictly below the median of all word-silent natives, showable, interior.
* Excluded 236 (``exclude``): the sentence ids of PL-10's and PL-11's ``items.jsonl`` and ``development.jsonl``; the
  set must hold 236 ids, and every one must be removed from the development source (all showable word-silent natives,
  which contains both pools), else stop; they are also removed from both pools.
* Draw ``default_rng(20261216)`` (``draw``): the candidate group by ``placement_beyond_read.draw``'s loop (same code
  path, no cap); then, same generator, the controls per stratum, ``'1'`` then ``'more'``: ``rng.permutation`` over that
  stratum's control sub-pool sorted by sentence id with drawn sentences removed, taken until the candidates' count in
  that stratum. Limits as ``draw``'s: at most 3 a document within a group (the control counter shared across both
  strata), one item per (document, own paragraph) across both groups, no sentence twice. ``check_groups`` stops
  "blocked" before any item file is written when n_c < 30 or any stratum's controls come out short.
* Then ``own_first`` from the same generator, then 8 ``development`` items from the interior development source not
  drawn and not excluded. Items p000.. in group order, draw order; ``make_item`` unchanged plus ``own_key``,
  ``closes``, ``distance``, ``stratum`` and ``source`` (never sent). Development d000.. own-first alternating.
* Freeze: PL-11's fields; ``caps.main`` = 12 x n_c. Label: PL-08's ``smoke`` (cap 24, at least 7 of 8 per reader),
  then ``read_items`` against ``caps.main``; resumable from the logs.
* Figures: PL-07's ``rate`` and ``difference``, resamples ``planted_misplacement.resample_index(65, 2000,
  20261209)``; dropped = the larger count over the two readers. Beside: kappa on own/other as PL-11; rates by
  stratum per group; by source within candidates; TF-IDF positive = ``tfidf > 0``, count per group and rates within
  positive and not; hits, documents and largest share as PL-11; attempts and budget cuts per group as PL-11.

LLM-built figures; no expert judgment.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import placement_band_read as bd
from experiments import placement_beyond_read as br
from experiments import placement_beyond_words as bw
from experiments import placement_read as pr
from experiments import placement_recovery as pl
from experiments import placement_reread as rr
from experiments import planted_misplacement as pm
from experiments import trial_provider as tp
from service import review_placement as rp

GROUPS = br.GROUPS
CAND, CTRL = GROUPS
MODELS = br.MODELS
STRATA = ('1', 'more')
PL11_PINS = {'items.jsonl': '986659256cae098ba5afdad86170a3d8e629e1889c7c935ac86f4d7d1fa62220',
             'development.jsonl': 'c99c1df520060e8f8d3021e7c535eb8cff7c6338f13f00fd28c746b1765c7262',
             'labels.jsonl': 'b0d362b6eff931e7eddbd1c28554f52c1036ff223372ca82a9e8a9f346ff5eb2',
             'results.json': 'c0cbb6340ff7f9a59ed6b34509195a8da336aa833574e1f8b9037bd408ad7da3'}
EXCLUDED = 236
DRAW_SEED, BOOT_SEED, BOOT, DOCUMENTS = 20261216, br.BOOT_SEED, br.BOOT, br.DOCUMENTS
SIZE, UNSTEADY_READING = br.SIZE, br.UNSTEADY_READING
STRONG = "careful readers name the vector's paragraph inside paragraphs"
WEAK = 'careful readers name it inside paragraphs, weakly'
NOT = 'not shown inside paragraphs at this size'
LABEL = ('LLM-built stand-in read of word-silent interior sentences at or above T95 against distance-matched interior '
         "controls, one draw; no expert judgment; the operator's marks outrank it")
_MAP = {br.STRONG: STRONG, br.WEAK: WEAK, br.NOT: NOT, br.SIZE: SIZE, br.UNSTEADY_READING: UNSTEADY_READING}
LIMITS = bd.LIMITS + [
    'interior sentences only, so a sentence at the edge that is misplaced is not read',
    'distance matched, not edge position within the interior or length',
    "candidates mix PL-03's and the band's",
    'weighted words (TF-IDF) not matched',
    'one draw']


def _module_sha() -> str:
    return ec.sha256(Path(__file__).resolve())


# --- interior, pools, draw -----------------------------------------------------------------------------------------

def edges(sentence, own_text, paras) -> tuple:
    """(opens, closes) of the sentence in the source paragraph ``mark`` uses."""
    shown = pr.take_out(sentence, own_text)
    if shown is None:
        raise SystemExit('refused: a pool sentence is not found in its paragraph')
    _, opens = rr.mark(sentence, shown, paras)
    hit = [q for q in paras if pr.take_out(sentence, q[3]) == shown][0]
    t, s = rp._clean(hit[3]).rstrip(), rp._clean(sentence).rstrip()
    k = t.find(s)
    return bool(opens), k + len(s) == len(t)


def is_interior(opens, closes) -> bool:
    return not opens and not closes


def stratum(distance) -> str:
    return '1' if distance == 1 else 'more'


def mark_candidates(nat) -> float:
    """Set ``pinned`` to the candidate flag (word-silent, misfit >= T95) and ``source``; return T95."""
    t95 = float(np.quantile([x['misfit'] for x in nat if x['silent']], bd.QUANTILE))
    for x in nat:
        x['pinned'] = bool(x['silent'] and x['misfit'] >= t95)
        x['source'] = 'pl03' if x['cand'] else 'band'
    return t95


def pools(nat):
    cand, ctrl, med = br.pools(nat)
    return [x for x in cand if x['interior']], [x for x in ctrl if x['interior']], med


def exclude(cand_pool, ctrl_pool, dev_src, drop, expect=EXCLUDED):
    removed = sum(x['sid'] in drop for x in dev_src)
    if len(drop) != expect or removed != expect:
        raise SystemExit(f'refused: {removed} of {len(drop)} prior sentences removed, the row expects exactly {expect}')
    keep = tuple([x for x in pool if x['sid'] not in drop] for pool in (cand_pool, ctrl_pool, dev_src))
    return (*keep, removed)


def draw(cand_pool, ctrl_pool, rng):
    """Candidates by ``placement_beyond_read.draw``'s loop; then controls per stratum to the candidates' counts."""
    drawn, used = set(), set()

    def take(pool, per_doc, out, cap):
        for j in rng.permutation(len(pool)):
            if cap is not None and len(out) == cap:
                break
            x = pool[j]
            if per_doc[x['doc']] >= br.PER_DOC or (x['doc'], x['q']) in used or x['sid'] in drawn:
                continue
            out.append(x)
            per_doc[x['doc']] += 1
            used.add((x['doc'], x['q']))
            drawn.add(x['sid'])
        return out

    cands = take(sorted(cand_pool, key=lambda x: x['sid']), Counter(), [], None)
    want = Counter(x['stratum'] for x in cands)
    per_doc, ctrls, sub = Counter(), [], {}
    for s in STRATA:
        pool = sorted((x for x in ctrl_pool if x['stratum'] == s and x['sid'] not in drawn), key=lambda x: x['sid'])
        sub[s] = len(pool)
        ctrls += take(pool, per_doc, [], want[s])
    groups = {CAND: cands, CTRL: ctrls}
    info = {'pools': {CAND: len(cand_pool), CTRL: len(ctrl_pool)},
            'control_subpools': sub,
            'drawn': {g: len(v) for g, v in groups.items()},
            'by_stratum': {g: {s: sum(x['stratum'] == s for x in v) for s in STRATA} for g, v in groups.items()},
            'documents': {g: len({x['doc'] for x in v}) for g, v in groups.items()},
            'largest_per_document': {g: max(Counter(x['doc'] for x in v).values()) if v else 0
                                     for g, v in groups.items()}}
    return groups, info


def check_groups(info):
    n_c = info['drawn'][CAND]
    if n_c < br.LEAST_GROUP:
        raise SystemExit(f'blocked: n_c = {n_c}, under {br.LEAST_GROUP}; no freeze')
    short = [f"stratum {s}: {info['by_stratum'][CTRL].get(s, 0)} controls for {c} candidates"
             for s, c in info['by_stratum'][CAND].items() if info['by_stratum'][CTRL].get(s, 0) < c]
    if short:
        raise SystemExit('blocked: controls short, ' + '; '.join(short) + '; no freeze')


# --- check ---------------------------------------------------------------------------------------------------------

def _edge_pass(p, show):
    """{sid: (opens, closes)} for the showable natives; no text kept."""
    by = {}
    for x in show:
        by.setdefault(x['doc_id'], []).append(x)
    out = {}
    for d, rows in pl._documents(p['frame']):
        if d not in by:
            continue
        texts = {r['sentence_id']: r['text'] for _, r in rows}
        paras = rp._source_paragraphs(d)
        for x in by[d]:
            out[x['sid']] = edges(texts[x['sid']], paras[x['own_key'][1]][3], paras)
    return out


def _prepare(root, out):
    root, out = Path(root), Path(out)
    pl09, pl08 = out.parent / 'pl09-r313', out.parent / 'pl08-r313'
    pl10, pl11 = out.parent / 'pl10-r313', out.parent / 'pl11-r313'
    br.pinned(pl09 / 'candidates-beyond-words.jsonl', br.CANDIDATES_SHA256)
    br.pinned(pl09 / 'units.jsonl', br.UNITS_SHA256)
    br.pinned(pl09 / 'results.json', br.PL09_RESULTS_SHA256)
    for rel, sha in bw.PINS.items():
        br.pinned(root / rel, sha)
    br.check_pl08(pl08 / 'freeze.json')
    bd.check_pl10(pl10)
    bd.check_pl10(pl11, PL11_PINS)

    def ids(folder):
        return {r['sentence_id'] for name in ('items.jsonl', 'development.jsonl')
                for r in ec.read_jsonl(folder / name)}
    pl10_ids, pl11_ids = ids(pl10), ids(pl11)
    if len(pl10_ids) != 72:
        raise SystemExit(f'refused: {len(pl10_ids)} PL-10 sentences, not 72')
    drop = pl10_ids | pl11_ids
    cands = list(ec.read_jsonl(pl09 / 'candidates-beyond-words.jsonl'))
    pl03 = {r['sentence_id'] for r in ec.read_jsonl(root / 'moves/pl03-r313/candidates.jsonl')}
    if len(cands) != br.N_CANDIDATES or len(pl03) != br.PL03_CANDIDATES:
        raise SystemExit(f'refused: {len(cands)} candidates, {len(pl03)} PL-03 candidates')
    units = br._natives(pl09 / 'units.jsonl')
    if len(units) != br.NATIVES:
        raise SystemExit(f'refused: {len(units)} natives, not {br.NATIVES}')
    by_sid = {u['sentence_id']: u for u in units.values()}
    rows, doc_ids, faults, p = br.corpus_pass(root, units)
    br.check_neighbours(cands, {s: r['nb_key'] for s, r in rows.items()})
    nat = []
    for (d, h, i), u in sorted(units.items()):
        r = rows[u['sentence_id']]
        dist = abs(int(r['own_key'][1]) - int(r['nb_key'][1]))
        nat.append({'sid': u['sentence_id'], 'doc': d, 'q': h, 'misfit': u['misfit'], 'silent': bool(u['silent']),
                    'show': r['show'], 'cand': u['sentence_id'] in pl03, 'pinned': False,
                    'nb_key': r['nb_key'], 'own_key': r['own_key'], 'doc_id': r['doc_id'],
                    'distance': dist, 'stratum': stratum(dist)})
    t95_band = bd.mark_band(nat)
    n_band, band_docs = bd.check_band(nat, t95_band)
    t95 = mark_candidates(nat)
    show = [x for x in nat if x['show']]
    ed = _edge_pass(p, show)
    for x in nat:
        x['opens'], x['closes'] = ed.get(x['sid'], (None, None))
        x['interior'] = bool(x['show']) and is_interior(x['opens'], x['closes'])
    cand_all = [x for x in nat if x['pinned'] and x['show']]
    cand_pool, ctrl_pool, med = pools(nat)
    dev_src = [x for x in show if x['interior']]
    before = {'candidates_at_or_above_t95': sum(x['pinned'] for x in nat),
              'candidates_by_source': dict(Counter(x['source'] for x in nat if x['pinned'])),
              'pl03_word_silent': sum(x['cand'] and x['silent'] for x in nat),
              'showable_candidates': len(cand_all),
              'showable_candidates_opens': sum(bool(x['opens']) for x in cand_all),
              'showable_candidates_closes': sum(bool(x['closes']) for x in cand_all),
              'interior_candidate_pool_before_removal': len(cand_pool),
              'interior_control_pool_before_removal': len(ctrl_pool),
              'showable_word_silent_natives_interior': len(dev_src),
              'distance_zero': sum(x['distance'] == 0 for x in nat)}
    removed_from_pools = (sum(x['sid'] in drop for x in cand_pool), sum(x['sid'] in drop for x in ctrl_pool))
    cand_pool, ctrl_pool, _, n_removed = exclude(cand_pool, ctrl_pool, show, drop)
    dev_src = [x for x in dev_src if x['sid'] not in drop]
    rng = np.random.default_rng(DRAW_SEED)
    groups, info = draw(cand_pool, ctrl_pool, rng)
    ctx = {'rng': rng, 'dev_src': dev_src, 'p': p, 'by_sid': by_sid, 'faults': faults,
           'counts': {'band': n_band, 'band_documents': band_docs, 't95': t95, 't95_band_check': t95_band,
                      'median_misfit_word_silent': med, 'word_silent_natives': sum(x['silent'] for x in nat),
                      'showable_word_silent_natives': len(show), **before,
                      'prior_sentences_removed': n_removed,
                      'prior_removed_from_pools': {CAND: removed_from_pools[0], CTRL: removed_from_pools[1]},
                      'pl10_sentences': len(pl10_ids), 'pl11_sentences': len(pl11_ids),
                      'candidate_pool_after_removal': len(cand_pool), 'control_pool_after_removal': len(ctrl_pool),
                      'candidate_pool_by_stratum': dict(Counter(x['stratum'] for x in cand_pool)),
                      'control_pool_by_stratum': dict(Counter(x['stratum'] for x in ctrl_pool))}}
    return groups, info, ctx


def check(root, out) -> dict:
    out = Path(out)
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: a freeze exists; the items are fixed')
    groups, info, ctx = _prepare(root, out)
    check_groups(info)
    first = br.own_first(groups, ctx['rng'])
    dev = br.development(ctx['dev_src'], groups)
    wanted = {x['sid']: x for g in GROUPS for x in groups[g]}
    wanted.update({x['sid']: x for x in dev})
    texts = br._texts(ctx['p'], wanted)
    by_sid = ctx['by_sid']

    def build(name, x, g, f):
        it = br.make_item(name, x, g, f, texts[x['sid']], by_sid[x['sid']])
        if it['first'] != x['opens']:
            raise SystemExit('refused: an item opens its paragraph against the pass before the draw')
        return {**it, 'own_key': list(x['own_key']), 'closes': x['closes'], 'distance': x['distance'],
                'stratum': x['stratum'], 'source': x['source']}
    items, k = [], 0
    for g in GROUPS:
        for x in groups[g]:
            items.append(build(f'p{k:03d}', x, g, first[x['sid']]))
            k += 1
    devs = [build(f'd{j:03d}', x, 'development', j % 2 == 0) for j, x in enumerate(dev)]
    out.mkdir(parents=True, exist_ok=True)
    for name, rws in (('items.jsonl', items), ('development.jsonl', devs)):
        with (out / name).open('w', encoding='utf-8') as fh:
            for it in rws:
                fh.write(json.dumps(it, ensure_ascii=False) + '\n')
    rec = {'n_c': info['drawn'][CAND], **ctx['counts'], **info,
           'drawn_by_source': dict(Counter(x['source'] for x in groups[CAND])),
           'own_first': {g: sum(first[x['sid']] for x in groups[g]) for g in GROUPS},
           'development': len(devs), 'development_documents': len({x['doc'] for x in dev}),
           'units_recompute': ctx['faults'], 'neighbour_check': f'{br.N_CANDIDATES} of {br.N_CANDIDATES} equal',
           'inputs_sha256': {'candidates': br.CANDIDATES_SHA256, 'units': br.UNITS_SHA256,
                             'pl09_results': br.PL09_RESULTS_SHA256, 'pl08_freeze': br.PL08_FREEZE_SHA256,
                             **{f'pl10/{k}': v for k, v in bd.PL10_PINS.items()},
                             **{f'pl11/{k}': v for k, v in PL11_PINS.items()}, **bw.PINS},
           'items_sha256': ec.sha256(out / 'items.jsonl'), 'development_sha256': ec.sha256(out / 'development.jsonl'),
           'code_sha256': _module_sha()}
    (out / 'check.json').write_text(json.dumps(rec, indent=1), encoding='utf-8')
    return rec


# --- freeze, label -------------------------------------------------------------------------------------------------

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
            or fz['prompt_sha256'] != br.PL08_PROMPT_SHA256):
        raise SystemExit('refused: the items or the prompt differ from freeze.json')
    if fz['code_sha256'] != _module_sha():
        raise SystemExit('refused: this module differs from the one frozen')
    return fz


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
    got = br.decide(readers, n_c, unanswered, dropped)
    return {**got, 'label': LABEL, 'reading': _MAP[got['reading']]}


def summarise(items, got, log=(), n_docs=DOCUMENTS) -> dict:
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
    of = {g: [it for it in items if it['group'] == g] for g in GROUPS}
    meant = {k: ('cannot tell' if a == 'cannot tell' else 'A' if pr.meaning(a, it['own_first']) == 'own' else 'B')
             for it in items for k, a in ((key, got[key]) for key in [(it['item'], p) for p in MODELS] if key in got)}

    def hits(g, p):
        c = Counter(it['doc'] for it in of[g] if bd._hit(it, got, p))
        n = sum(c.values())
        return {'hits': n, 'documents': len(c), 'largest_share': max(c.values()) / n if n else None}

    def split(rws):
        return {p: pr._sub_rate(rws, got, p) for p in MODELS}

    def mean(g, k):
        v = [float(it[k]) for it in of[g]]
        return sum(v) / len(v) if v else None

    def tfidf(g):
        pos = [it for it in of[g] if float(it['tfidf']) > 0]
        rest = [it for it in of[g] if float(it['tfidf']) <= 0]
        return {'count': len(pos), 'of': len(of[g]),
                **{p: {'positive': pr._sub_rate(pos, got, p), 'not': pr._sub_rate(rest, got, p)} for p in MODELS}}
    beside = {
        'share_A': {p: {g: groups[g][p]['share_A'] for g in GROUPS} for p in MODELS},
        'by_own_first': {g: {p: {'own_first': pr._sub_rate([it for it in of[g] if it['own_first']], got, p),
                                 'other_first': pr._sub_rate([it for it in of[g] if not it['own_first']], got, p)}
                             for p in MODELS} for g in GROUPS},
        'by_stratum': {g: {s: split([it for it in of[g] if it['stratum'] == s]) for s in STRATA} for g in GROUPS},
        'by_source': {s: split([it for it in of[CAND] if it['source'] == s]) for s in ('pl03', 'band')},
        'cannot_tell_unanswered': {g: {p: {'cannot_tell': groups[g][p]['cannot_tell'],
                                           'unanswered': groups[g][p]['unanswered']} for p in MODELS} for g in GROUPS},
        'attempts': bd.attempts_by_group(items, log),
        'kappa': {g: pr.kappa_block(items, meant, g, idx) for g in GROUPS},
        'hits': {g: {p: hits(g, p) for p in MODELS} for g in GROUPS},
        'tfidf_positive': {g: tfidf(g) for g in GROUPS},
        'means': {g: {'misfit': mean(g, 'value'), 'size': mean(g, 'size')} for g in GROUPS}}
    return {**dec, 'candidates': n_c, 'controls': n_k, 'resamples_dropped': dropped, 'unanswered_share': unanswered,
            'readers': rows, 'groups': groups, 'beside': beside, 'limits': LIMITS}


def report(out) -> dict:
    out = Path(out)
    fz = check_frozen(out)
    items = list(ec.read_jsonl(out / 'items.jsonl'))
    log = list(pr._log(out / 'labels.jsonl'))
    res = summarise(items, pr.answers(out / 'labels.jsonl', fz['prompt_sha256']), log)
    chk = json.loads((out / 'check.json').read_text())

    def count(path):
        lg = list(pr._log(path))
        return {'attempts': sum(r.get('event') == 'sent' for r in lg),
                'errors': sum(r.get('event') == 'error' for r in lg),
                'replies': sum(r.get('event') == 'reply' for r in lg),
                'unparsed': sum(r.get('event') == 'reply' and not r.get('label') for r in lg)}
    counts = {k: v for k, v in chk.items() if k not in ('inputs_sha256', 'items_sha256', 'development_sha256',
                                                       'code_sha256')}
    result = {'row': 'PL-12', 'built_by': 'LLM-built stand-in read; no expert judgment',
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
