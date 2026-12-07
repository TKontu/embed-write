"""PL-08: a re-read of PL-07's frozen 240 items, a word-overlap rule beside a careful reader (LLM-built; no expert judgment).

Criteria are frozen in row PL-08 of ``docs/todo-09-corpus.md`` (PR #997, D-034). Arm 1 is a word-overlap rule (no
provider call); Arm 2 is a careful reader: the two D-019 trial readers (MiniMax-M3, thinking left on; deepseek-v4-flash)
through ``experiments.trial_provider``, asked to reason, with the own paragraph showing ``[...]`` where the sentence was
taken out. Callers, in this order (its own command line; unwired by design, the reading against OP-01's marks wires the
placement modules)::

    python -m experiments.placement_reread check  --root ROOT --out OUT [--pl07 DIR]
    python -m experiments.placement_reread freeze --out OUT
    python -m experiments.placement_reread label  --out OUT     (smoke step first; resumable; never a second freeze)
    python -m experiments.placement_reread report --out OUT [--pl07 DIR]

``ROOT`` holds ``epistemic-corpus-v3/frame.jsonl``; ``OUT`` is private (``moves/pl08-r313``); ``DIR`` defaults to
``OUT/../pl07-r313``. Reused unchanged: ``placement_read`` (``take_out``, ``meaning``, ``answers``, ``rate``,
``difference``, ``kappa_block``, ``_sub_rate``, ``_log``, ``diagnostics``, ``PROMPT_SHA256``),
``placement_recovery._documents``, ``planted_misplacement.resample_index``, ``service.review_placement``
(``_source_paragraphs``, ``_clean``), ``trial_provider`` (``cloud_model``, ``_THINK``).

Choices this file makes where the row leaves them open:

* ``check`` writes ``items.jsonl`` / ``development.jsonl`` (the frozen items plus ``marked`` and ``first``, whether the
  sentence opened its paragraph) and ``check.json``; ``freeze`` hashes these with the prompt, parse rule and this file.
* The sentence handed to ``take_out`` is the frame text (raw), as PL-07 did; source paragraphs raw.
* Marked own paragraph: cleaned source paragraph t, cleaned sentence s, k = first occurrence;
  ``' '.join((t[:k] + ' [...] ' + t[k+len(s):]).split())``.
* Attempts, retries, order, smoke and cap as ``placement_read`` (every request counts; at most 3 an item and reader;
  a 401/403 ends the pair; smoke cap 24, main cap 800 main attempts only).
* The word rule's answer is turned into the letter it would give, so PL-07's rate and interval code reads it unchanged.
* Rule agreement with a PL-07 reader: same three-way answer / items both answered.
* Beyond-words strata: "not other" = the rule says own or cannot tell; "other" = its complement.
* Unsteady: either reader over 15 % unanswered in the score's candidate or control group; then only the reading and
  the counts are given for that score.

Memory: the 248 items, one document's source paragraphs at a time; the frame is streamed once.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import string
import sys
import time

from experiments import epistemic_corpus as ec
from experiments import placement_read as pr
from experiments import placement_recovery as pl
from experiments import planted_misplacement as pm
from experiments import trial_provider as tp
from service import review_placement as rp

SCORES, GROUPS, MODELS, NAMES = pr.SCORES, pr.GROUPS, pr.MODELS, pr.NAMES
SAMPLE_SHA256 = '4e787317998a7da3446f9122509d2f7afc71544cadf5cc0598d4b20ca5f2b404'
DEVELOPMENT_SHA256 = '8f186c863cbfb7eaa85a57f20becc3f676a0695482e3d52f0e112d3f259f13a2'
LABELS_SHA256 = 'f829653085131fe6b4e6bf4803611495a0bb97bdf2d64e3bbe66780ad1b56058'
PL07_COUNTS = (39, 7, 40, 7, 47, 13, 42, 11)  # rival answers: per score, per reader, candidates then controls
DOCUMENTS, BOOT, BOOT_SEED = 65, 2000, 20261209
MAX_TOKENS, TIMEOUT = 4096, 300.0
ATTEMPTS, SMOKE_CAP, MAIN_CAP, SMOKE_LEAST, BACKOFF = 3, 24, 800, 7, 2.0
LEAST_GROUP, UNSTEADY, DROP_SHARE, BAR = 30, 0.15, 0.05, 0.25
MARK = '[...]'
SIZE = 'cannot tell at this size'
LABEL = ("LLM-built stand-in re-read of PL-07's 60 candidates, one draw; no expert judgment; the operator's marks "
         "outrank it")
LIMITS = [
    'LLM readers, not people, and not shown to judge placement (no figure on plants)',
    "the prompt invites reasoning but the reader's reasoning is not checked",
    "the marker gives the own paragraph a visible gap, which may favour it, the opposite bias to PL-07's",
    'the controls are the lower half of the score',
    'the same 240 items already read once, by different prompts',
    'showable sentences only',
    'one draw',
    'function words of 3 letters or more count as shared words',
    'the reading per score does not separate the careful readers from word matching: "careful readers agree with the '
    'list" can hold while their answers follow shared words; only the beyond-words figures bear on that, they decide '
    "nothing, and under N the audit's count (the rule favours the other paragraph for 51 of 60 candidates) leaves "
    'about 9 candidates there, so N is expected to read "cannot tell at this size"',
    'Arm 1 runs on items and answers that already exist and the audit computed a near-identical rule, so its reading is '
    'a re-derivation, not a test fixed before its data',
    '"the agreement does not survive a careful reader" means not shown at 60 against 60, not shown absent; a true '
    'difference of about 0.1 would usually read so',
    "thresholds were set with PL-07's figures and its audit's in view, which is why the reading asks for each reader "
    "alone and keeps PL-07's bars; 0.25 is PL-07's bar"]
INSTRUCTION = ('Below are one sentence from a document and two paragraphs from the same document, headed A and B. The '
               'sentence was taken out of one of them; `[...]` marks the place. It may belong there, or it may fit the '
               'other paragraph better. Read both paragraphs. Consider the flow of the argument, what the sentence '
               'refers back to, and what it answers or introduces, not only shared topic words. Reason briefly, then '
               'end with one last line: ANSWER: A, ANSWER: B or ANSWER: CANNOT TELL.')
PROMPT = INSTRUCTION + '\n\nSentence:\n{sentence}\n\nA:\n{a}\n\nB:\n{b}'
PARSE_RULE = ('the last line of the reply (thinking blocks removed) that, after stripping leading and trailing '
              'whitespace and * _ # > backtick, begins with ANSWER: (case ignored); the rest, trimmed of whitespace and '
              'punctuation and upper-cased, is exactly A, B or CANNOT TELL; anything else, or no such line, is unparsed')
PROMPT_SHA256 = hashlib.sha256(json.dumps({'prompt': PROMPT, 'parse_rule': PARSE_RULE}).encode()).hexdigest()
_WORD = re.compile(r'[^\W\d_]+')
_LINE_STRIP = string.whitespace + '*_#>`'


def _module_sha() -> str:
    return ec.sha256(Path(__file__).resolve())


def pinned(path, sha):
    if ec.sha256(path) != sha:
        raise SystemExit(f'refused: {Path(path).name} differs from the pinned sha256')


# --- Arm 1: word rule ----------------------------------------------------------------------------------------------

def words(text) -> set:
    return {w for w in _WORD.findall(text.lower()) if len(w) >= 3}


def rule(sentence, own, other) -> str:
    s = words(sentence)
    if not s:
        return 'cannot tell'
    a, b = len(s & words(own)) / len(s), len(s & words(other)) / len(s)
    return 'own' if a > b else 'other' if b > a else 'cannot tell'


def as_letter(it, meaning) -> str:
    if meaning == 'cannot tell':
        return meaning
    return 'A' if (meaning == 'own') == bool(it['own_first']) else 'B'


def rule_answers(items) -> dict:
    return {(it['item'], 'rule'): as_letter(it, rule(it['sentence'], it['own'], it['other'])) for it in items}


# --- Arm 2 items ---------------------------------------------------------------------------------------------------

def mark(sentence, own, paras):
    """(marked own paragraph, sentence opens it) from the one source paragraph whose take_out equals the frozen own."""
    hits = [p for p in paras if pr.take_out(sentence, p[3]) == own]
    if len(hits) != 1:
        raise SystemExit(f'refused: {len(hits)} source paragraphs give the frozen own paragraph')
    t, s = rp._clean(hits[0][3]), rp._clean(sentence)
    k = t.find(s)
    marked = ' '.join((t[:k] + f' {MARK} ' + t[k + len(s):]).split()) if k >= 0 else None
    if marked is None or ' '.join(marked.replace(MARK, ' ').split()) != ' '.join(own.split()):
        raise SystemExit('refused: the marked paragraph does not give back the frozen own paragraph')
    return marked, k == 0


def counts(items, got) -> tuple:
    return tuple(pr.rate(items, got, f'{s}/{kind}', p)['other'] for s in SCORES for p in MODELS
                 for kind in ('candidate', 'control'))


def check_counts(items, got):
    c = counts(items, got)
    if c != PL07_COUNTS:
        raise SystemExit(f"refused: PL-07's labels give {c}, not {PL07_COUNTS}")


def check(root, out, pl07=None) -> dict:
    out = Path(out)
    pl07 = Path(pl07) if pl07 else out.parent / 'pl07-r313'
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: a freeze exists; the items are fixed')
    pinned(pl07 / 'sample.jsonl', SAMPLE_SHA256)
    pinned(pl07 / 'development.jsonl', DEVELOPMENT_SHA256)
    pinned(pl07 / 'labels.jsonl', LABELS_SHA256)
    items = list(ec.read_jsonl(pl07 / 'sample.jsonl'))
    dev = list(ec.read_jsonl(pl07 / 'development.jsonl'))
    check_counts(items, pr.answers(pl07 / 'labels.jsonl', pr.PROMPT_SHA256))
    want = {it['sentence_id'] for it in items + dev}
    found, firsts = {}, Counter()
    for d, rows in pl._documents(Path(root) / 'epistemic-corpus-v3' / 'frame.jsonl'):
        mine = {r['sentence_id']: r['text'] for _, r in rows if r['sentence_id'] in want}
        if not mine:
            continue
        paras = rp._source_paragraphs(d)
        for it in items + dev:
            if it['sentence_id'] in mine:
                if it['sentence_id'] in found and it['item'] in found[it['sentence_id']]:
                    raise SystemExit('refused: a sentence id is in two documents')
                marked, first = mark(mine[it['sentence_id']], it['own'], paras)
                it['marked'], it['first'] = marked, first
                found.setdefault(it['sentence_id'], set()).add(it['item'])
                firsts[it['group']] += first
    if any('marked' not in it for it in items + dev):
        raise SystemExit('refused: an item\'s sentence id is not in the frame')
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (('items.jsonl', items), ('development.jsonl', dev)):
        with (out / name).open('w', encoding='utf-8') as fh:
            for it in rows:
                fh.write(json.dumps(it, ensure_ascii=False) + '\n')
    rec = {'items': len(items), 'development': len(dev), 'pl07_counts': list(PL07_COUNTS),
           'first_in_paragraph': dict(firsts), 'sample_sha256': SAMPLE_SHA256, 'labels_sha256': LABELS_SHA256,
           'development_sha256': DEVELOPMENT_SHA256, 'items_sha256': ec.sha256(out / 'items.jsonl'),
           'arm2_development_sha256': ec.sha256(out / 'development.jsonl'), 'code_sha256': _module_sha()}
    (out / 'check.json').write_text(json.dumps(rec, indent=1), encoding='utf-8')
    return rec


# --- prompt, parse -------------------------------------------------------------------------------------------------

def prompt(item) -> str:
    a, b = (item['marked'], item['other']) if item['own_first'] else (item['other'], item['marked'])
    return PROMPT.format(sentence=item['sentence'], a=a, b=b)


def parse(reply):
    for line in reversed(tp._THINK.sub('', reply or '').splitlines()):
        t = line.strip(_LINE_STRIP)
        if t.upper().startswith('ANSWER:'):
            rest = t[7:].strip(string.whitespace + string.punctuation).upper()
            return {'A': 'A', 'B': 'B', 'CANNOT TELL': 'cannot tell'}.get(rest)
    return None


# --- freeze --------------------------------------------------------------------------------------------------------

def freeze(out) -> dict:
    out = Path(out)
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: freeze.json exists; resume label, never a second freeze')
    if (out / 'smoke.jsonl').exists() or (out / 'labels.jsonl').exists():
        raise SystemExit('refused: replies exist without a freeze')
    rec = {'items_sha256': ec.sha256(out / 'items.jsonl'), 'development_sha256': ec.sha256(out / 'development.jsonl'),
           'check_json_sha256': ec.sha256(out / 'check.json'), 'prompt': PROMPT, 'parse_rule': PARSE_RULE,
           'prompt_sha256': PROMPT_SHA256, 'models': {p: tp.PROVIDERS[p][2] for p in MODELS},
           'call': {'temperature': 0, 'max_tokens': MAX_TOKENS, 'timeout_s': TIMEOUT, 'extra_body': None},
           'caps': {'smoke': SMOKE_CAP, 'main': MAIN_CAP, 'attempts_per_item_reader': ATTEMPTS,
                    'smoke_least_parsed': SMOKE_LEAST},
           'code_sha256': _module_sha(), 'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    (out / 'freeze.json').write_text(json.dumps(rec, indent=1), encoding='utf-8')
    return rec


def check_frozen(out) -> dict:
    out = Path(out)
    if not (out / 'freeze.json').exists():
        raise SystemExit('refused: no freeze.json; freeze before any call')
    fz = json.loads((out / 'freeze.json').read_text())
    if (ec.sha256(out / 'items.jsonl') != fz['items_sha256'] or ec.sha256(out / 'development.jsonl') !=
            fz['development_sha256'] or fz['prompt_sha256'] != PROMPT_SHA256):
        raise SystemExit('refused: the items or the prompt differ from freeze.json')
    if fz['code_sha256'] != _module_sha():
        raise SystemExit('refused: this module differs from the one frozen')
    return fz


# --- read ----------------------------------------------------------------------------------------------------------

def read_items(items, models, log_path, prompt_hash, cap, attempts=ATTEMPTS, backoff=BACKOFF) -> dict:
    """As ``placement_read.read_items`` with this row's prompt and parse rule."""
    done = pr.answers(log_path, prompt_hash)
    tried, total = Counter(), 0
    for r in pr._log(log_path):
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
                    lab = parse(reply)
                    write({'event': 'reply', **base, 'model': model.model_id, 'label': lab, 'reply': reply,
                           'seconds': round(time.time() - t, 2), 'meta': getattr(model, 'last_reply_meta', None)})
                    if lab:
                        break
                if hit:
                    break
            if hit:
                break
    return {'attempts': total, 'new_attempts': new, 'stopped_at_cap': hit,
            'answered': len(pr.answers(log_path, prompt_hash))}


def smoke(dev, models, log_path, prompt_hash) -> dict:
    st = read_items(dev, models, log_path, prompt_hash, SMOKE_CAP)
    got = pr.answers(log_path, prompt_hash)
    parsed = {p: sum((it['item'], p) in got for it in dev) for p in models}
    passed = all(v >= SMOKE_LEAST for v in parsed.values())
    out = {**st, 'parsed': parsed, 'items': len(dev), 'passed': passed}
    if not passed:
        out['diagnostics'] = pr.diagnostics(log_path)
    return out


def cloud_models() -> dict:
    return {p: tp.cloud_model(p, timeout=TIMEOUT, max_tokens=MAX_TOKENS) for p in MODELS}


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
    st = read_items(list(ec.read_jsonl(out / 'items.jsonl')), models, out / 'labels.jsonl', fz['prompt_sha256'],
                    MAIN_CAP)
    return {'status': 'read', 'smoke': {k: sm[k] for k in ('attempts', 'parsed', 'passed')}, 'main': st}


# --- figures -------------------------------------------------------------------------------------------------------

def decide(readers, n_cand, n_ctrl, unanswered, dropped) -> dict:
    out = {'label': LABEL}
    if n_cand < LEAST_GROUP or n_ctrl < LEAST_GROUP:
        return {**out, 'reading': SIZE, 'why': f'{n_cand} candidates, {n_ctrl} controls'}
    if any(unanswered[p] > UNSTEADY for p in readers):
        return {**out, 'reading': 'instrument unsteady', 'why': 'a reader left over 15 % of a group unanswered'}
    if dropped > DROP_SHARE * BOOT:
        return {**out, 'reading': SIZE, 'why': f'{dropped} resamples dropped'}
    if not all(readers[p]['lo'] > 0 for p in readers):
        return {**out, 'reading': 'the agreement does not survive a careful reader'}
    if all(readers[p]['cand_rate'] >= BAR for p in readers):
        return {**out, 'reading': 'careful readers agree with the list'}
    return {**out, 'reading': 'careful readers agree weakly'}


def word_reading(ci, cand_rate) -> str:
    if ci is None:
        return SIZE
    if ci[0] > 0 and cand_rate >= BAR:
        return 'words alone give the contrast'
    return 'words alone do not give the contrast'


def _pair(items, got, s, p, idx, n_docs) -> dict:
    return {'candidate': pr.rate(items, got, f'{s}/candidate', p), 'control': pr.rate(items, got, f'{s}/control', p),
            'difference': pr.difference(items, got, s, p, idx, n_docs)}


def _stratum(items, got, p, idx, n_docs) -> dict:
    out = {}
    for s in SCORES:
        c = [it for it in items if it['group'] == f'{s}/candidate']
        k = [it for it in items if it['group'] == f'{s}/control']
        row = {'candidate': pr._sub_rate(c, got, p), 'control': pr._sub_rate(k, got, p)}
        if len(c) >= LEAST_GROUP and len(k) >= LEAST_GROUP:
            row['difference'] = pr.difference(items, got, s, p, idx, n_docs)
        else:
            row['difference'] = SIZE
        out[s] = row
    return out


def summarise(items, pl07, arm2, n_docs=DOCUMENTS) -> dict:
    idx = pm.resample_index(n_docs, BOOT, BOOT_SEED)
    ru = rule_answers(items)
    groups = {g: {p: pr.rate(items, arm2, g, p) for p in MODELS} for g in GROUPS}
    scores = {}
    for s in SCORES:
        cand, ctrl = f'{s}/candidate', f'{s}/control'
        rows, readers, dropped = {}, {}, 0
        for p in MODELS:
            rows[p] = _pair(items, arm2, s, p, idx, n_docs)
            d = rows[p]['difference']
            dropped = max(dropped, d['dropped'])
            readers[p] = {'lo': d['ci95'][0] if d['ci95'] else None, 'cand_rate': groups[cand][p]['rival_rate']}
        unanswered = {p: max(groups[cand][p]['unanswered_share'] or 0, groups[ctrl][p]['unanswered_share'] or 0)
                      for p in MODELS}
        n_c = sum(it['group'] == cand for it in items)
        n_k = sum(it['group'] == ctrl for it in items)
        wr = _pair(items, ru, s, 'rule', idx, n_docs)
        dec = decide(readers, n_c, n_k, unanswered, dropped)
        scores[s] = {'name': NAMES[s], **dec, 'candidates': n_c, 'controls': n_k, 'resamples_dropped': dropped,
                     'counts': {p: {g: {k: groups[g][p][k] for k in ('items', 'other', 'own', 'cannot_tell',
                                                                         'unanswered')} for g in (cand, ctrl)}
                                for p in MODELS},
                     'word_rule': {**wr, 'reading': word_reading(wr['difference']['ci95'],
                                                                 wr['candidate']['rival_rate'])}}
        if dec['reading'] != 'instrument unsteady':
            scores[s]['readers'] = rows
    agree = {}
    for p in MODELS:
        both = [it for it in items if (it['item'], p) in pl07]
        same = sum(pl07[(it['item'], p)] == ru[(it['item'], 'rule')] for it in both)
        agree[p] = {'items': len(both), 'same': same, 'share': same / len(both) if both else None}
    merged = {**ru}
    for tag, got in (('pl07', pl07), ('arm2', arm2)):
        merged.update({(k[0], f'{tag}/{k[1]}'): v for k, v in got.items()})
    readers_all = [f'{t}/{p}' for t in ('pl07', 'arm2') for p in MODELS]
    rule_other = {it['item'] for it in items if pr.meaning(ru[(it['item'], 'rule')], it['own_first']) == 'other'}
    beyond = {name: {r: _stratum([it for it in items if (it['item'] in rule_other) == want], merged, r, idx, n_docs)
                     for r in readers_all} for name, want in (('not_other', False), ('other', True))}
    kept = {}
    for p in MODELS:
        for g in GROUPS:
            riv = [it for it in items if it['group'] == g and (it['item'], p) in pl07
                   and pr.meaning(pl07[(it['item'], p)], it['own_first']) == 'other']
            k = sum((it['item'], p) in arm2 and pr.meaning(arm2[(it['item'], p)], it['own_first']) == 'other'
                    for it in riv)
            kept.setdefault(p, {})[g] = {'pl07_rival': len(riv), 'kept': k, 'share': k / len(riv) if riv else None}
    beside = {
        'rule_agreement_with_pl07': agree,
        'beyond_words_counts': {name: {g: sum(it['group'] == g and (it['item'] in rule_other) == want for it in items)
                                       for g in GROUPS} for name, want in (('not_other', False), ('other', True))},
        'pl07_rival_kept': kept,
        'share_A': {p: {g: groups[g][p]['share_A'] for g in GROUPS} for p in MODELS},
        'by_own_first': {g: {p: {'own_first': pr._sub_rate([it for it in items if it['group'] == g and it['own_first']],
                                                           arm2, p),
                                 'other_first': pr._sub_rate([it for it in items if it['group'] == g
                                                              and not it['own_first']], arm2, p)} for p in MODELS}
                         for g in GROUPS},
        'cannot_tell_unanswered': {g: {p: {'cannot_tell': groups[g][p]['cannot_tell'],
                                           'unanswered': groups[g][p]['unanswered']} for p in MODELS} for g in GROUPS},
        'first_vs_interior': {g: {p: {'first': pr._sub_rate([it for it in items if it['group'] == g and it['first']],
                                                            arm2, p),
                                      'interior': pr._sub_rate([it for it in items if it['group'] == g
                                                                and not it['first']], arm2, p)} for p in MODELS}
                              for g in GROUPS},
        'kappa': {g: pr.kappa_block(items, arm2, g, idx) for g in GROUPS}}
    return {'scores': scores, 'groups': groups, 'beyond_words': beyond, 'beside': beside, 'limits': LIMITS}


def report(out, pl07=None) -> dict:
    out = Path(out)
    pl07 = Path(pl07) if pl07 else out.parent / 'pl07-r313'
    fz = check_frozen(out)
    pinned(pl07 / 'labels.jsonl', LABELS_SHA256)
    items = list(ec.read_jsonl(out / 'items.jsonl'))
    old = pr.answers(pl07 / 'labels.jsonl', pr.PROMPT_SHA256)
    check_counts(items, old)
    res = summarise(items, old, pr.answers(out / 'labels.jsonl', fz['prompt_sha256']))

    def count(path):
        log = list(pr._log(path))
        return {'attempts': sum(r.get('event') == 'sent' for r in log),
                'errors': sum(r.get('event') == 'error' for r in log),
                'replies': sum(r.get('event') == 'reply' for r in log),
                'unparsed': sum(r.get('event') == 'reply' and not r.get('label') for r in log)}
    result = {'row': 'PL-08', 'built_by': 'LLM-built stand-in re-read; no expert judgment',
              'freeze_sha256': ec.sha256(out / 'freeze.json'), 'items_sha256': fz['items_sha256'],
              'attempts': {'smoke': count(out / 'smoke.jsonl'), 'main': count(out / 'labels.jsonl'),
                           'caps': {'smoke': SMOKE_CAP, 'main': MAIN_CAP}}, **res}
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
    for name, sp in (('check', c), ('freeze', sub.add_parser('freeze')), ('label', sub.add_parser('label')),
                     ('report', sub.add_parser('report'))):
        sp.add_argument('--out', required=True)
        if name in ('check', 'report'):
            sp.add_argument('--pl07')
    a = ap.parse_args(argv)
    if a.cmd == 'check':
        print(json.dumps(check(a.root, a.out, a.pl07)))
    elif a.cmd == 'freeze':
        got = freeze(a.out)
        print('frozen', got['frozen_at'], 'sha256', ec.sha256(Path(a.out) / 'freeze.json'))
    elif a.cmd == 'label':
        print(json.dumps(label(a.out)))
    else:
        got = report(a.out, a.pl07)
        print(json.dumps({'attempts': got['attempts'], 'scores': {
            s: {k: v for k, v in got['scores'][s].items() if k in ('reading', 'why')} for s in SCORES}}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
