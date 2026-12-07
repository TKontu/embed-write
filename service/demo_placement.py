"""DE-07/DE-08: stored neighbour-list placement suggestions for one real report, as a sidecar the thin demo shows.

Machine suggestions only: read from PL-03's stored candidate file (the neighbour list N, chosen in DE-07's fill-in
after PL-08); nothing is scored again, no model is loaded, no provider is called, no network. Command::

    python -m service.demo_placement build [--out OUT]

Caller: its own command line, then the demo's documented launch line
(``npm run demo -- --report OUT/report.md --placement OUT/report.placement.json``, editor/demo/README.md). The
sidecar's consumer is editor/demo (``--placement``). OUT is private (outside git or gitignored); the report copy and
the sidecar are never committed or quoted.

The report, by DE-07's rule: OP-01's 15 candidates in the freeze's order (``output/op01-r313/out-2/freeze.json``); the
first that is neither that freeze's report nor the first freeze's report and has at least 3 showable suggestions.
Every candidate passed over is recorded with its reason (doc_key and counts only).

A suggestion is showable when its sentence's text is found exactly once in the report's Markdown, the sentence passes
``review_placement.eligible_sentence`` (its span in the one source paragraph that holds it), the paragraph it points
to passes ``review_placement.eligible_flags``, and that paragraph's first frame sentence is found exactly once in the
Markdown, and (DE-08) the sentence's own paragraph passes ``eligible_flags`` too; checked in that order, the first
failure is the reason counted (the own-paragraph check comes last, so the earlier counts stay comparable with DE-07's). Source paragraphs are
``review_placement._source_paragraphs`` (the index the candidate file's ``neighbour`` uses); both helpers are
imported, never changed. At most ``CAP`` are shown, strongest first by the list's own score (``misfit``), ties by
position in the Markdown.

Offsets in the sidecar are UTF-16 code units of the Markdown file (how JavaScript indexes strings).

Memory: the candidate file's rows (938) and, per candidate report, that one document's frame rows and paragraphs;
the frame is streamed (``review_placement._doc_rows``).
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

from experiments import epistemic_corpus as ec
from service import review_placement as rp
from service.review_calibration import Refusal, _root

ROW = 'DE-08'
LIST = 'N'
CAP = 10
MIN_SHOWN = 3
DATA = rp.DATA
OUT = DATA / 'demo-r313-b'
REPORT_NAME = 'report.md'
SIDECAR_NAME = 'report.placement.json'
INPUTS = {
    'candidates': (DATA / 'moves/pl03-r313/candidates.jsonl',
                   '830f2dedcc2c13fe923b94a393557fecbe4befdad635127228f6d17ef895f4da'),
    'frame': rp.INPUTS['frame'],
    'freeze': (DATA / 'op01-r313/out-2/freeze.json',
               'e97dea3e94b043a55d4961aa1da9bc1970c684128405ffc555b97d36e5453832'),
    'first_freeze': (DATA / 'op01-r313/out/freeze.json',
                     '5008f4e5a1b9dcaeb581cfbb8b69ca6ee9c644a9610f413be4c6334e0b7246a9'),
}
LABEL = 'machine suggestion'
# DE-07, "Filled in after PL-08": quoted word for word from PL-08's audited reading (docs/todo-09-corpus.md).
QUOTE = ("In a stand-in re-read by two LLM readers (60 listed sentences against 60 others, one draw, no person's "
         "judgment), the readers named the other paragraph for 10 and 20 of the 60 listed sentences, against 1 and 6 "
         "of the 60 others: most listed sentences were read as belonging where they stand. A rule that only counts "
         "shared words names the other paragraph for 50 of the 60 listed sentences against 7 of the 60 others, and "
         "the readers' choices fell among those 50.")
# DE-08: which paragraphs list N compares a sentence with, as experiments/placement_candidates.py has it
# (misfit_vec: ``pl.neighbours(q, len(paras))`` = q - 1 and q + 1 over the population paragraphs, which
# placement_recovery._membership keeps at paragraph_size_frame >= 3 and _paragraphs orders by paragraph number,
# with no section test).
RULE = ('The list compares each sentence only with the paragraph just before and the paragraph just after its own, '
        'counting only paragraphs of at least 3 sentences, so headings and shorter paragraphs are skipped and the '
        'other paragraph may lie beyond them or under another heading.')
LIMITS = ('Each machine suggestion is computed from sentence vectors; no person has judged them, and many will be '
          'wrong. ' + RULE + ' A suggestion may be no more than words shared with the other paragraph. ' + QUOTE)
FORBIDDEN = ('misplaced', 'error', 'should')
QUOTE_BASIS = ("PL-08's outcome in docs/todo-09-corpus.md (LLM-built, D-023 audit pass with limits); list N chosen "
               "in DE-07's fill-in (PR #1000)")


def check_inputs(inputs) -> dict:
    got = {}
    for name, (path, want) in inputs.items():
        path = Path(path)
        if not path.exists():
            raise Refusal(f'input {name} missing: {path}')
        sha = ec.sha256(path)
        if sha != want:
            raise Refusal(f'input {name} differs from its pinned sha256')
        got[name] = sha
    return got


def utf16(text, k) -> int:
    """The UTF-16 offset of code point ``k`` of ``text``."""
    return len(text[:k].encode('utf-16-le')) // 2


def _home(paras, sentence):
    """The one source paragraph whose cleaned text holds the cleaned sentence, and the span; (None, None) else."""
    s = rp._clean(sentence)
    homes = [j for j, p in enumerate(paras) if s in rp._clean(p[3])]
    if len(homes) != 1:
        return None, None
    t = rp._clean(paras[homes[0]][3])
    k = t.find(s)
    return homes[0], [k, k + len(s)]


def _first_sentence(paras, j, texts):
    """The frame sentence that opens source paragraph ``j`` (earliest position in its cleaned text), or None."""
    t = rp._clean(paras[j][3])
    at = [(t.find(rp._clean(s)), s) for s in texts if rp._clean(s) and rp._clean(s) in t]
    return min(at)[1] if at else None


def showable(markdown, paras, rows, texts):
    """(found items, dropped counts) for one report. ``rows``: its candidate rows; ``texts``: sentence_id -> text."""
    flags = rp.eligible_flags(paras)
    doc_texts = list(texts.values())
    found, dropped = [], Counter()
    for r in rows:
        s = texts.get(r['sentence_id'])
        n = markdown.count(s) if s else 0
        if n != 1:
            dropped['sentence not found in the Markdown' if n == 0 else
                    'sentence found more than once in the Markdown'] += 1
            continue
        home, span = _home(paras, s)
        if not rp.eligible_sentence(s, span):
            dropped['sentence fails eligible_sentence'] += 1
            continue
        other = r['neighbour'][1]
        if not (0 <= other < len(paras)) or not flags[other]:
            dropped['other paragraph fails eligible_flags'] += 1
            continue
        first = _first_sentence(paras, other, doc_texts)
        if first is None or markdown.count(first) != 1:
            dropped["other paragraph's first sentence not found once in the Markdown"] += 1
            continue
        if home is None or not flags[home]:
            dropped['own paragraph fails eligible_flags'] += 1
            continue
        a, c = markdown.index(s), markdown.index(first)
        found.append({'list': LIST, 'score': float(r['misfit']),
                      'sentence': {'paragraph': home, 'start': utf16(markdown, a), 'end': utf16(markdown, a + len(s))},
                      'other': {'paragraph': other, 'start': utf16(markdown, c),
                                'end': utf16(markdown, c + len(first))}})
    found.sort(key=lambda it: (-it['score'], it['sentence']['start']))
    return found, dropped


def _doc_key(doc_id) -> str:
    return hashlib.sha256(doc_id.encode('utf-8')).hexdigest()


def choose(inputs):
    """Walk the freeze's candidates in order; return (doc_id, markdown, found, dropped, passed_over)."""
    freeze = json.loads(Path(inputs['freeze'][0]).read_text(encoding='utf-8'))
    first = json.loads(Path(inputs['first_freeze'][0]).read_text(encoding='utf-8'))
    rows = list(ec.read_jsonl(inputs['candidates'][0]))
    by_key = {}
    for r in rows:
        by_key.setdefault(_doc_key(r['sentence_id'].rsplit(':', 1)[0]), []).append(r)
    passed = []
    for rank, cand in enumerate(freeze['candidates']):
        key = cand['doc_key']
        skip = {'rank': rank, 'doc_key': key}
        if key == freeze['report']['doc_key']:
            passed.append({**skip, 'reason': 'the OP-01 page report'})
            continue
        if key == first['report']['doc_key']:
            passed.append({**skip, 'reason': "the first freeze's report"})
            continue
        mine = by_key.get(key, [])
        if not mine:
            passed.append({**skip, 'reason': 'no candidate rows'})
            continue
        doc_id = mine[0]['sentence_id'].rsplit(':', 1)[0]
        _, frame_rows = rp._doc_rows(inputs['frame'][0], doc_id)
        texts = {fr['sentence_id']: fr['text'] for fr in frame_rows}
        markdown = (rp.CONVERTED / doc_id).read_text(encoding='utf-8')
        found, dropped = showable(markdown, rp._source_paragraphs(doc_id), mine, texts)
        if len(found) < MIN_SHOWN:
            passed.append({**skip, 'reason': f'fewer than {MIN_SHOWN} showable suggestions ({len(found)})',
                           'candidate_rows': len(mine)})
            continue
        return doc_id, markdown, mine, found, dropped, passed
    raise Refusal(f'no candidate report has {MIN_SHOWN} showable suggestions: '
                  + '; '.join(f"{p['rank']}: {p['reason']}" for p in passed))


def validate(side, markdown) -> None:
    """Refuse a sidecar that does not hold the row's shape, wording, order, cap and in-range offsets."""
    def need(ok, what):
        if not ok:
            raise Refusal(f'sidecar: {what}')
    need(side.get('schema') == 1 and side.get('row') == ROW and side.get('list') == LIST, 'header')
    w = side.get('wording') or {}
    need(w.get('label') == LABEL, 'label')
    need(w.get('limits') == LIMITS, 'limits text')
    need(not any(b in (w.get('limits') or '').lower() for b in FORBIDDEN), 'forbidden word')
    items = side.get('items')
    need(isinstance(items, list) and 0 < len(items) <= CAP, 'item count')
    n16 = utf16(markdown, len(markdown))
    keys = []
    for it in items:
        need(set(it) == {'list', 'score', 'sentence', 'other'} and it['list'] == LIST, 'item keys')
        need(isinstance(it['score'], float), 'score')
        for part in ('sentence', 'other'):
            p = it[part]
            need(set(p) == {'paragraph', 'start', 'end'}, f'{part} keys')
            need(all(isinstance(p[k], int) for k in p) and 0 <= p['start'] < p['end'] <= n16, f'{part} range')
        keys.append((-it['score'], it['sentence']['start']))
    need(keys == sorted(keys), 'order')
    need(len({k[1] for k in keys}) == len(keys), 'duplicate sentence')


def build(out=OUT, inputs=None) -> dict:
    inputs = INPUTS if inputs is None else inputs
    shas = check_inputs(inputs)
    out = Path(out)
    _root(out, 'output directory')
    if (out / SIDECAR_NAME).exists():
        raise Refusal(f'refused: {SIDECAR_NAME} exists in the output directory; the build is made once')
    doc_id, markdown, rows, found, dropped, passed = choose(inputs)
    items = found[:CAP]
    counts = {'candidate_rows': len(rows), 'found': len(found), 'dropped': dict(sorted(dropped.items())),
              'over_cap': len(found) - len(items), 'shown': len(items)}
    out.mkdir(parents=True, exist_ok=True)
    report = out / REPORT_NAME
    shutil.copyfile(rp.CONVERTED / doc_id, report)
    side = {'schema': 1, 'row': ROW, 'list': LIST, 'built_by': 'machine-computed; no person has judged these',
            'wording': {'label': LABEL, 'limits': LIMITS, 'quote_basis': QUOTE_BASIS},
            'report': doc_id, 'report_sha256': ec.sha256(report), 'offsets': 'UTF-16 code units of the Markdown',
            'score': "PL-03 candidate file's misfit (centred arm), strongest first", 'cap': CAP,
            'inputs_sha256': shas, 'code': rp.code_commit(), 'code_sha256': ec.sha256(Path(__file__)),
            'passed_over': passed, 'counts': counts, 'items': items}
    validate(side, markdown)
    (out / SIDECAR_NAME).write_text(json.dumps(side, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    return side


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='python -m service.demo_placement', description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build', help='choose the report, write the report copy and its placement sidecar')
    b.add_argument('--out', type=Path, default=OUT)
    args = ap.parse_args(argv)
    try:
        side = build(args.out)
    except Refusal as exc:
        print(f'refused: {exc}')
        return 2
    c = side['counts']
    print(json.dumps({'passed_over': [{k: p[k] for k in ('rank', 'reason')} for p in side['passed_over']],
                      'candidate_rows': c['candidate_rows'], 'found': c['found'], 'dropped': c['dropped'],
                      'over_cap': c['over_cap'], 'shown': c['shown'],
                      'sidecar_sha256': ec.sha256(Path(args.out) / SIDECAR_NAME)}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
