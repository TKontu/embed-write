"""PL-11: the careful read in the next band, under PL-03's candidate threshold (LLM-built; no expert judgment).

Does PL-08's careful reader, unchanged, name the paragraph the centred vector points to for word-silent native
sentences in the band just under PL-03's candidate threshold (centred misfit at or above T95, not one of PL-03's 938)
more often than for word-silent natives the vector does not flag? Criteria are frozen in row PL-11 of
``docs/todo-09-corpus.md`` (D-034). Readers: the two D-019 trial readers exactly as PL-08's Arm 2 sends them (D-031
stand-ins). Callers, in this order (its own command line; unwired by design, the reading against OP-01's marks wires
the placement modules)::

    OMP_NUM_THREADS=2 python -m experiments.placement_band_read check --root ROOT --out OUT
    python -m experiments.placement_band_read freeze --out OUT
    python -m experiments.placement_band_read label  --out OUT     (smoke step first; resumable; never a second freeze)
    python -m experiments.placement_band_read report --out OUT

``ROOT`` is the private output folder; ``OUT`` is private (``moves/pl11-r313``); PL-09's outputs are read from
``OUT/../pl09-r313``, PL-08's freeze from ``OUT/../pl08-r313`` and PL-10's four files from ``OUT/../pl10-r313``
(read only).

Reused unchanged from ``placement_beyond_read`` (and what it reuses): ``corpus_pass``, ``_natives``, ``_texts``,
``make_item``, ``pools``, ``draw``, ``own_first``, ``development``, ``decide`` (its label and three reading strings
mapped one to one to this row's), ``check_pl08``, ``check_neighbours``, ``pinned``; ``placement_read`` (``rate``,
``difference``, ``kappa_block``, ``_sub_rate``, ``answers``, ``_log``, ``meaning``); ``placement_reread`` (``smoke``,
``read_items``, ``cloud_models``, ``PROMPT``, ``PARSE_RULE``, ``PROMPT_SHA256``). This module owns ``check``,
``freeze``, ``check_frozen``, ``label``, ``summarise`` and ``report``, and small helpers named below.

Choices this file makes where the row leaves them open, fixed and committed before ``check``:

* Band (``mark_band``): T95 = ``numpy.quantile`` of ``units.jsonl``'s ``misfit`` over all word-silent natives; the
  ``pinned`` flag that ``pools`` reads is set to "word-silent, not among PL-03's 938, misfit >= T95". ``check_band``
  stops unless the band has 724 sentences in 58 documents and T95 lies in [0.129, 0.130], naming what it found.
  PL-10's neighbour check (151 of 151) is run as PL-10 runs it, a guard that the corpus pass is PL-10's.
* PL-10's 72 sentences = sentence ids of its ``items.jsonl`` (64) and ``development.jsonl`` (8); removed from both
  pools and from the development source (showable word-silent natives) after ``pools`` and before ``draw``.
* Draw ``default_rng(20261215)``: ``draw``, then ``own_first`` from the same generator, then ``development``. A
  control group smaller than n_c stops ``check`` "blocked" before any item file is written (so before the freeze).
* Items: ``make_item`` unchanged, then ``own_key`` added (for the distance figure; never sent). Items p000.. in group
  order, draw order; development d000.. with own-first alternating (d000 own first), as PL-10.
* Freeze: PL-10's fields; ``caps.main`` = 12 x n_c. Label: PL-08's ``smoke`` (cap 24, at least 7 of 8 per reader),
  then ``read_items`` against ``caps.main``; resumable from the logs.
* Figures: PL-07's ``rate`` and ``difference`` (groups ``N/candidate``, ``N/control``), resamples
  ``planted_misplacement.resample_index(65, 2000, 20261209)``; dropped = the larger count over the two readers.
* Beside: kappa on own/other = ``kappa_block`` on the answers mapped own -> "A", other -> "B" ("cannot tell" kept),
  so it reads meaning, not letters. Hits = answers naming the other paragraph; documents holding them and the largest
  share of one reader's hits in one document, per group. Distance = |own_key[1] - other_key[1]|, "1" or "more".
  Opens = the item's ``first``. Halves: split at ``numpy.median`` of the drawn band candidates' misfit, upper = at or
  above; each half's rate against all controls (rates and counts, no interval). Attempts per group and reader =
  ``sent`` events; budget-cut = ``error`` events whose failure ``finish_reason`` is ``length``.
* Pooled with PL-10: PL-10's 64 items with its stored ``labels.jsonl`` answers (prompt hash PL-08's), and this run's
  items, each keyed by sentence id (item names would collide); same ``rate``, ``difference`` and resamples.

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
from experiments import placement_beyond_read as br
from experiments import placement_beyond_words as bw
from experiments import placement_read as pr
from experiments import placement_reread as rr
from experiments import planted_misplacement as pm
from experiments import trial_provider as tp

GROUPS = br.GROUPS
CAND, CTRL = GROUPS
MODELS = br.MODELS
PL10_PINS = {'items.jsonl': '8a2345df52ff60cd5966b030decbe4c848cff06353244a32fd4c7de220bb01e1',
             'development.jsonl': '6dfe738502be200332f943ff1cb06e44538f58e57babdbf6144a1b6f03173680',
             'results.json': '254b858e239ab3a9d21438f91a51f2095d9568e6980d8af748dd6025fc87529f',
             'labels.jsonl': '5f626f52d5ba29b405ce669e0e096ffa550f21743f0bb01f0f968c172164459d'}
BAND, BAND_DOCUMENTS, T95_RANGE, QUANTILE = 724, 58, (0.129, 0.130), 0.95
DRAW_SEED, BOOT_SEED, BOOT, DOCUMENTS = 20261215, br.BOOT_SEED, br.BOOT, br.DOCUMENTS
SIZE, UNSTEADY_READING = br.SIZE, br.UNSTEADY_READING
STRONG = "careful readers name the vector's paragraph in the next band"
WEAK = 'careful readers name it in the next band, weakly'
NOT = 'not shown in the next band at this size'
LABEL = ("LLM-built stand-in read of word-silent natives in the band under PL-03's threshold, one draw; no expert "
         "judgment; the operator's marks outrank it")
_MAP = {br.STRONG: STRONG, br.WEAK: WEAK, br.NOT: NOT, br.SIZE: SIZE, br.UNSTEADY_READING: UNSTEADY_READING}
LIMITS = br.LIMITS[:8] + ['at most 724 band candidates, one draw'] + br.LIMITS[9:] + [
    "the band is below PL-03's candidate threshold, so these are not sentences any list would show",
    'a pass here is not a pass of PL-10',
    'the other paragraph is always the next population paragraph and often the adjacent source paragraph, so a '
    'reader may be seeing a paragraph boundary that could sit elsewhere (rates by distance reported, not matched)',
    'one draw']


def _module_sha() -> str:
    return ec.sha256(Path(__file__).resolve())


def check_pl10(folder, pins=PL10_PINS):
    for name, sha in pins.items():
        br.pinned(Path(folder) / name, sha)


def mark_band(nat) -> float:
    """Set ``pinned`` (the flag ``pools`` reads) to the band flag; return T95."""
    t95 = float(np.quantile([x['misfit'] for x in nat if x['silent']], QUANTILE))
    for x in nat:
        x['pinned'] = bool(x['silent'] and not x['cand'] and x['misfit'] >= t95)
    return t95


def check_band(nat, t95, expect=(BAND, BAND_DOCUMENTS), t95_range=T95_RANGE):
    band = [x for x in nat if x['pinned']]
    n, docs = len(band), len({x['doc'] for x in band})
    if (n, docs) != tuple(expect) or not t95_range[0] <= t95 <= t95_range[1]:
        raise SystemExit(f'refused: {n} band candidates in {docs} documents, T95 {t95:.6f}; the row expects '
                         f'{expect[0]} in {expect[1]}, T95 in [{t95_range[0]}, {t95_range[1]}]')
    return n, docs


def remove_pl10(cand_pool, ctrl_pool, dev_src, drop):
    return tuple([x for x in pool if x['sid'] not in drop] for pool in (cand_pool, ctrl_pool, dev_src))


def check_groups(info):
    n_c, n_k = info['drawn'][CAND], info['drawn'][CTRL]
    if n_k < n_c:
        raise SystemExit(f'blocked: the control group came out at {n_k}, under n_c = {n_c}; no freeze')


# --- check ---------------------------------------------------------------------------------------------------------

def _prepare(root, out):
    root, out = Path(root), Path(out)
    pl09, pl08, pl10 = out.parent / 'pl09-r313', out.parent / 'pl08-r313', out.parent / 'pl10-r313'
    br.pinned(pl09 / 'candidates-beyond-words.jsonl', br.CANDIDATES_SHA256)
    br.pinned(pl09 / 'units.jsonl', br.UNITS_SHA256)
    br.pinned(pl09 / 'results.json', br.PL09_RESULTS_SHA256)
    for rel, sha in bw.PINS.items():
        br.pinned(root / rel, sha)
    br.check_pl08(pl08 / 'freeze.json')
    check_pl10(pl10)
    drop = {r['sentence_id'] for name in ('items.jsonl', 'development.jsonl') for r in ec.read_jsonl(pl10 / name)}
    if len(drop) != 72:
        raise SystemExit(f'refused: {len(drop)} PL-10 sentences, not 72')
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
        nat.append({'sid': u['sentence_id'], 'doc': d, 'q': h, 'misfit': u['misfit'], 'silent': bool(u['silent']),
                    'show': r['show'], 'cand': u['sentence_id'] in pl03, 'pinned': False,
                    'nb_key': r['nb_key'], 'own_key': r['own_key'], 'doc_id': r['doc_id']})
    t95 = mark_band(nat)
    n_band, band_docs = check_band(nat, t95)
    cand_pool, ctrl_pool, med = br.pools(nat)
    before = {'band_showable': len(cand_pool), 'control_pool_before_removal': len(ctrl_pool)}
    cand_pool, ctrl_pool, dev_src = remove_pl10(cand_pool, ctrl_pool, [x for x in nat if x['show']], drop)
    rng = np.random.default_rng(DRAW_SEED)
    groups, info = br.draw(cand_pool, ctrl_pool, rng)
    ctx = {'rng': rng, 'nat': nat, 'dev_src': dev_src, 'p': p, 'by_sid': by_sid, 'faults': faults,
           'counts': {'band': n_band, 'band_documents': band_docs, 't95': t95, 'median_misfit_word_silent': med,
                      'word_silent_natives': sum(x['silent'] for x in nat),
                      'showable_word_silent_natives': sum(x['show'] for x in nat), **before,
                      'band_pool_after_removal': len(cand_pool), 'control_pool_after_removal': len(ctrl_pool),
                      'pl10_sentences_removed': len(drop)}}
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
        return {**br.make_item(name, x, g, f, texts[x['sid']], by_sid[x['sid']]), 'own_key': list(x['own_key'])}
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
           'own_first': {g: sum(first[x['sid']] for x in groups[g]) for g in GROUPS},
           'first_in_paragraph': {g: sum(it['first'] for it in items if it['group'] == g) for g in GROUPS},
           'development': len(devs), 'development_documents': len({x['doc'] for x in dev}),
           'units_recompute': ctx['faults'], 'neighbour_check': f'{br.N_CANDIDATES} of {br.N_CANDIDATES} equal',
           'inputs_sha256': {'candidates': br.CANDIDATES_SHA256, 'units': br.UNITS_SHA256,
                             'pl09_results': br.PL09_RESULTS_SHA256, 'pl08_freeze': br.PL08_FREEZE_SHA256,
                             **{f'pl10/{k}': v for k, v in PL10_PINS.items()}, **bw.PINS},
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


def _hit(it, got, p):
    a = got.get((it['item'], p))
    return a is not None and pr.meaning(a, it['own_first']) == 'other'


def attempts_by_group(items, log) -> dict:
    group = {it['item']: it['group'] for it in items}
    out = {g: {p: {'attempts': 0, 'budget_cut': 0} for p in MODELS} for g in GROUPS}
    for r in log:
        g, p = group.get(r.get('item')), r.get('provider')
        if g not in out or p not in MODELS:
            continue
        if r.get('event') == 'sent':
            out[g][p]['attempts'] += 1
        elif r.get('event') == 'error' and (r.get('failure') or {}).get('finish_reason') == 'length':
            out[g][p]['budget_cut'] += 1
    return out


def pooled(items, got, old_items, old_got, idx, n_docs) -> dict:
    rows, ans = [], {}
    for its, g in ((items, got), (old_items, old_got)):
        for it in its:
            rows.append({**it, 'item': it['sentence_id']})
            for p in MODELS:
                if (it['item'], p) in g:
                    ans[(it['sentence_id'], p)] = g[(it['item'], p)]
    return {p: {'candidate': pr.rate(rows, ans, CAND, p), 'control': pr.rate(rows, ans, CTRL, p),
                'difference': pr.difference(rows, ans, 'N', p, idx, n_docs)} for p in MODELS}


def summarise(items, got, old_items, old_got, log=(), n_docs=DOCUMENTS) -> dict:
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
        c = Counter(it['doc'] for it in of[g] if _hit(it, got, p))
        n = sum(c.values())
        return {'hits': n, 'documents': len(c), 'largest_share': max(c.values()) / n if n else None}

    def split(rws):
        return {p: pr._sub_rate(rws, got, p) for p in MODELS}

    def dist(it):
        return abs(int(it['own_key'][1]) - int(it['other_key'][1]))
    cvals = [float(it['value']) for it in of[CAND]]
    cut = float(np.median(cvals)) if cvals else None
    halves = {'split': cut}
    for name, keep in (('upper', lambda v: v >= cut), ('lower', lambda v: v < cut)):
        half = [it for it in of[CAND] if keep(float(it['value']))] if cvals else []
        halves[name] = {p: {'candidate': pr._sub_rate(half, got, p), 'control': pr._sub_rate(of[CTRL], got, p)}
                        for p in MODELS}

    def mean(g, k):
        v = [float(it[k]) for it in of[g]]
        return sum(v) / len(v) if v else None
    beside = {
        'share_A': {p: {g: groups[g][p]['share_A'] for g in GROUPS} for p in MODELS},
        'by_own_first': {g: {p: {'own_first': pr._sub_rate([it for it in of[g] if it['own_first']], got, p),
                                 'other_first': pr._sub_rate([it for it in of[g] if not it['own_first']], got, p)}
                             for p in MODELS} for g in GROUPS},
        'cannot_tell_unanswered': {g: {p: {'cannot_tell': groups[g][p]['cannot_tell'],
                                           'unanswered': groups[g][p]['unanswered']} for p in MODELS} for g in GROUPS},
        'attempts': attempts_by_group(items, log),
        'kappa': {g: pr.kappa_block(items, meant, g, idx) for g in GROUPS},
        'hits': {g: {p: hits(g, p) for p in MODELS} for g in GROUPS},
        'by_distance': {g: {'1': split([it for it in of[g] if dist(it) == 1]),
                            'more': split([it for it in of[g] if dist(it) != 1])} for g in GROUPS},
        'by_opens': {g: {'opens': split([it for it in of[g] if it['first']]),
                         'not': split([it for it in of[g] if not it['first']])} for g in GROUPS},
        'halves': halves,
        'means': {g: {'misfit': mean(g, 'value'), 'size': mean(g, 'size')} for g in GROUPS},
        'pooled_with_pl10': {'note': 'two bands read under two draws; deciding nothing',
                             'readers': pooled(items, got, old_items, old_got, idx, n_docs)}}
    return {**dec, 'candidates': n_c, 'controls': n_k, 'resamples_dropped': dropped, 'unanswered_share': unanswered,
            'readers': rows, 'groups': groups, 'beside': beside, 'limits': LIMITS}


def report(out) -> dict:
    out = Path(out)
    fz = check_frozen(out)
    pl10 = out.parent / 'pl10-r313'
    check_pl10(pl10)
    items = list(ec.read_jsonl(out / 'items.jsonl'))
    log = list(pr._log(out / 'labels.jsonl'))
    res = summarise(items, pr.answers(out / 'labels.jsonl', fz['prompt_sha256']),
                    list(ec.read_jsonl(pl10 / 'items.jsonl')), pr.answers(pl10 / 'labels.jsonl', fz['prompt_sha256']),
                    log)
    chk = json.loads((out / 'check.json').read_text())

    def count(path):
        lg = list(pr._log(path))
        return {'attempts': sum(r.get('event') == 'sent' for r in lg),
                'errors': sum(r.get('event') == 'error' for r in lg),
                'replies': sum(r.get('event') == 'reply' for r in lg),
                'unparsed': sum(r.get('event') == 'reply' and not r.get('label') for r in lg)}
    counts = {k: chk[k] for k in ('n_c', 'band', 'band_documents', 't95', 'median_misfit_word_silent',
                                  'word_silent_natives', 'showable_word_silent_natives', 'band_showable',
                                  'control_pool_before_removal', 'band_pool_after_removal',
                                  'control_pool_after_removal', 'pl10_sentences_removed', 'pools', 'drawn',
                                  'documents', 'largest_per_document', 'own_first', 'first_in_paragraph',
                                  'units_recompute')}
    result = {'row': 'PL-11', 'built_by': 'LLM-built stand-in read; no expert judgment',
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
