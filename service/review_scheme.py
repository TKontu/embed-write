"""MV-43's page (D-079, D-080, D-092 step 6): the operator edits the proposed roles and marks beside real text.

Made ahead of the row's freeze and tried on invented data only; it fixes nothing the freeze will fix. Commands::

    python -m service.review_scheme build   --out OUT --root ROOT [--page ID]
    python -m service.review_scheme summary --out OUT --answers ROOT/answers.json [--page ID]

Caller: its own command line, run by the planner once MV-43 is frozen; unwired until then. OUT and ROOT must be
private (outside git or gitignored). ``build`` reads OUT/freeze.json, which the planner writes::

    {"candidates": [{"kind": "role" or "mark", "name", "definition", "test", "question"}],
     "not_shown": [document id, ...],
     "meta": {label: caveat},                                                        (optional)
     "sections": [{"document", "heading", "paragraphs": [{"text", "sentences": [
         {"text", "role": name, "marks": [name, ...]}]}]}]}                          (role and marks optional)

A sentence that carries a role or mark is an example of it and gets one bubble for each; the others are plain text.
Which sections and sentences those are is the input's choice, made by the row's freeze. Words of a paragraph in no
listed sentence are shown too. A whole section of a document in ``not_shown`` refuses, with or without an example.
The template's ``categories`` are not used: they print the names in a strip above the text. Every example asks its
candidate's question, so one candidate can be answered in two ways; ``summary`` counts that. The input is a handful
of sections, so nothing is bounded here beyond the page's own 4 MiB. ``summary`` prints counts only.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from service import review_placement as rp
from service.review_calibration import Refusal
from service.review_moves import sentence_spans
from service.review_pages import _register

PAGE = 'scheme-r313'
TEMPLATE_SHA = '4ae06ca19afceb65d6568fd083bf71e2f6020dab6d96ac06582bdcad6c9ba0a6'  # as MV-33's page
TITLE = 'Does the proposed scheme fit the text?'
SUBTITLE = ('A proposal made by language models, shown on example sentences. One answer for each role or mark is '
            'enough: where it comes back, answer again only if you see it differently there. The text is rough as '
            'converted.')
HINTS = {'Keep': 'good as it is; a note can still change the wording',
         'Rename': 'the group is right, the name is not: write the new name in the note',
         'Merge with another': 'too close to another one: write which in the note',
         'Split': 'holds two different things: write which in the note',
         'Drop': 'not worth having'}
DROPPED_HINTS = {'Leave dropped': 'keep this candidate out of the scheme, as MV-42 dropped it',
                 'Keep': 'bring this dropped candidate back into the scheme; note any wording change'}
DROPPED_HEADING = 'Candidates dropped by MV-42'
PARTS = ('name', 'definition', 'test', 'question')
DROPPED_PARTS = ('name', 'definition', 'test', 'reason')


def _keys(value, what, required, optional=()) -> dict:
    """``value`` if it is an object with the required keys and no unknown one, else a refusal naming the keys."""
    if not isinstance(value, dict):
        raise Refusal(f'refused: {what} is not an object')
    wrong = (set(required) - set(value)) | (set(value) - set(required) - set(optional))
    if wrong:
        raise Refusal(f'refused: {what}: missing or unknown: {", ".join(sorted(wrong))}')
    return value


def _text(value, what) -> str:
    if not isinstance(value, str) or not value.strip():
        raise Refusal(f'refused: {what} is not a text')
    return ' '.join(value.split())


def _list(value, what) -> list:
    if not isinstance(value, list):
        raise Refusal(f'refused: {what} is not a list')
    return value


def _fields(value, what) -> dict:
    if not isinstance(value, dict):
        raise Refusal(f'refused: {what} is not an object')
    return {_text(k, f'{what}: label'): _text(v, f'{what}: value') for k, v in value.items()}


def _candidates(data) -> dict:
    """{name: candidate}, in the input's order."""
    out = {}
    for n, entry in enumerate(_list(data['candidates'], 'candidates'), 1):
        _keys(entry, f'candidate {n}', ('kind', *PARTS), ('note', 'fields'))
        if entry['kind'] not in ('role', 'mark'):
            raise Refusal(f'refused: candidate {n}: kind is neither role nor mark')
        got = {'kind': entry['kind'], **{k: _text(entry[k], f'candidate {n}: {k}') for k in PARTS}}
        if 'note' in entry:
            got['note'] = _text(entry['note'], f'candidate {n}: note')
        if 'fields' in entry:
            got['fields'] = _fields(entry['fields'], f'candidate {n}: fields')
        if got['name'].casefold() in {name.casefold() for name in out}:
            raise Refusal(f'refused: the name {got["name"]} stands twice')
        out[got['name']] = got
    return out


def _dropped(data, candidates) -> list[dict]:
    """Optional list of dropped candidates to show at the end of the paper."""
    if 'dropped' not in data:
        return []
    out, seen = [], {name.casefold() for name in candidates}
    for n, entry in enumerate(_list(data['dropped'], 'dropped'), 1):
        _keys(entry, f'dropped {n}', ('kind', *DROPPED_PARTS), ('note', 'fields'))
        if entry['kind'] not in ('role', 'mark'):
            raise Refusal(f'refused: dropped {n}: kind is neither role nor mark')
        got = {'kind': entry['kind'], **{k: _text(entry[k], f'dropped {n}: {k}') for k in DROPPED_PARTS}}
        if 'note' in entry:
            got['note'] = _text(entry['note'], f'dropped {n}: note')
        if 'fields' in entry:
            got['fields'] = _fields(entry['fields'], f'dropped {n}: fields')
        if got['name'].casefold() in seen:
            raise Refusal(f'refused: the name {got["name"]} stands twice')
        seen.add(got['name'].casefold())
        out.append(got)
    return out


def _meta(data, candidates, dropped=()) -> dict:
    """The caveats under the title; none may hold a candidate's name (as a whole word), definition, test or
    question."""
    meta = data.get('meta', {})
    if not isinstance(meta, dict):
        raise Refusal('refused: meta is not an object')
    meta = {_text(k, 'a meta label'): _text(v, 'a meta value') for k, v in meta.items()}
    shown = ' | '.join(part for pair in meta.items() for part in pair)
    for c in candidates.values():
        if any(re.search(rf'(?<!\w){re.escape(c[k])}(?!\w)', shown, re.IGNORECASE) for k in PARTS):
            raise Refusal(f'refused: meta shows {c["name"]} above the text; a candidate stands in the margin only')
    for d in dropped:
        if any(re.search(rf'(?<!\w){re.escape(d[k])}(?!\w)', shown, re.IGNORECASE) for k in ('name', 'definition', 'test')):
            raise Refusal(f'refused: meta shows {d["name"]} above the text; a candidate stands in the margin only')
    return meta


def _carried(sentence, candidates, where) -> list[str]:
    """The role, then the marks, that the sentence is an example of."""
    marks = _list(sentence.get('marks', []), f'{where}: marks')
    names = [('role', sentence['role'])] if 'role' in sentence else []
    names += [('mark', m) for m in marks]
    for kind, name in names:
        if not isinstance(name, str) or candidates.get(name, {}).get('kind') != kind:
            raise Refusal(f'refused: {where}: {name} is not a proposed {kind}')
    if len(set(marks)) < len(marks):
        raise Refusal(f'refused: {where}: a mark stands twice')
    return [name for _, name in names]


def _stop(text: str) -> str:
    return text if text[-1] in '.?!' else text + '.'


def _body(c) -> str:
    parts = [f'Definition: {_stop(c["definition"])}', f'Test: {_stop(c["test"])}', f'Question: {c["question"]}']
    if 'note' in c:
        parts.append(f'Note: {_stop(c["note"])}')
    return ' '.join(parts)


def _dropped_body(d) -> str:
    parts = [f'Definition: {_stop(d["definition"])}', f'Test: {_stop(d["test"])}', f'Dropped: {_stop(d["reason"])}']
    if 'note' in d:
        parts.append(f'Note: {_stop(d["note"])}')
    parts.append('Question: Leave this candidate dropped, or bring it back into the scheme?')
    return ' '.join(parts)


def _page_data(data) -> tuple[dict, dict, dict]:
    """The template's document, {item id: candidate's name}, and {dropped id: candidate's name}."""
    _keys(data, 'the input', ('candidates', 'not_shown', 'sections'), ('meta', 'dropped'))
    candidates = _candidates(data)
    dropped = _dropped(data, candidates)
    hidden = {_text(d, 'a document of not_shown') for d in _list(data['not_shown'], 'not_shown')}
    if not hidden:
        raise Refusal('refused: not_shown is empty')
    blocks, places, shows = [], [], {}
    for n, section in enumerate(_list(data['sections'], 'sections'), 1):
        _keys(section, f'section {n}', ('document', 'heading', 'paragraphs'))
        if _text(section['document'], f'section {n}: document') in hidden:
            raise Refusal(f'refused: section {n} is from a document not to be shown')
        blocks.append({'id': f's{n}-heading', 'type': 'h2',
                       'text': rp.show(_text(section['heading'], f'section {n}: heading'))})
        for k, paragraph in enumerate(_list(section['paragraphs'], f'section {n}: paragraphs'), 1):
            where, block = f'section {n}, paragraph {k}', f's{n}-p{k}'
            _keys(paragraph, where, ('text', 'sentences'))
            sentences = _list(paragraph['sentences'], f'{where}: sentences')
            for s in sentences:
                _text(_keys(s, f'{where}: a sentence', ('text',), ('role', 'marks'))['text'], f'{where}: a sentence')
            text = rp.show(_text(paragraph['text'], where))
            spans = sentence_spans({'text': paragraph['text'], 'frame': [s['text'] for s in sentences]})
            if spans is None:
                raise Refusal(f'refused: {where}: a sentence is not in its paragraph, or not in this order')
            blocks.append({'id': block, 'type': 'p', 'text': text})
            for sentence, (start, end) in zip(sentences, spans, strict=True):
                for name in _carried(sentence, candidates, where):
                    ident = f'q{len(places) + 1:03d}'
                    shows[ident] = name
                    places.append({'id': ident, 'block': block, 'start': rp._utf16(text[:start]),
                                   'end': rp._utf16(text[:end])})
    total, seen = Counter(shows.values()), Counter()
    missing = [name for name in candidates if not total[name]]
    if missing:
        raise Refusal(f'refused: no example sentence for {", ".join(missing)}')
    items = []
    for place in places:
        c = candidates[shows[place['id']]]
        seen[c['name']] += 1
        item = {**place, 'side': 'right', 'kind': 'question', 'status': 'open', 'title':
                f'{c["kind"].capitalize()}: {c["name"]} ({seen[c["name"]]} of {total[c["name"]]})',
                'body': _body(c), 'options': list(HINTS)}
        if c.get('fields'):
            item['fields'] = dict(c['fields'])
        items.append(item)
    dropped_shows = {}
    if dropped:
        blocks.append({'id': 'dropped-heading', 'type': 'h2', 'text': DROPPED_HEADING})
        dropped_opts = [{'label': o, 'hint': h} for o, h in DROPPED_HINTS.items()]
        for k, d in enumerate(dropped, 1):
            block_id = f'dropped-{k}'
            text = rp.show(f'{d["kind"].capitalize()}: {d["name"]} — {d["reason"]}')
            blocks.append({'id': block_id, 'type': 'p', 'text': text})
            ident = f'd{k:03d}'
            dropped_shows[ident] = d['name']
            item = {'id': ident, 'block': block_id, 'start': 0, 'end': rp._utf16(text), 'side': 'right',
                    'kind': 'question', 'status': 'open', 'title': f'Dropped {d["kind"]}: {d["name"]}',
                    'body': _dropped_body(d), 'options': dropped_opts}
            if d.get('fields'):
                item['fields'] = dict(d['fields'])
            items.append(item)
    option_hints = dict(HINTS) | ({'Leave dropped': DROPPED_HINTS['Leave dropped']} if dropped else {})
    return {'schema': 'doc-review/1', 'title': TITLE, 'subtitle': SUBTITLE, 'meta': _meta(data, candidates, dropped),
            'option_hints': option_hints, 'blocks': blocks, 'annotations': items}, shows, dropped_shows


def page_data(data) -> tuple[dict, dict]:
    """The template's document, and {item id: candidate's name} for the key. Caller: ``build``."""
    view, shows, dropped_shows = _page_data(data)
    return view, shows | dropped_shows


def build(out, root, page=PAGE) -> dict:
    """Build and register the page from OUT/freeze.json; its key goes to OUT first. Returns counts and hashes."""
    out, root = Path(out), Path(root).resolve()
    path, code = rp.build_checks(out, root, page)
    template = rp.TEMPLATE.read_bytes()
    if hashlib.sha256(template).hexdigest() != TEMPLATE_SHA:
        raise Refusal('refused: the template file is not the pinned one')
    raw = path.read_bytes()
    try:
        data = json.loads(raw)
    except ValueError:
        raise Refusal('refused: freeze.json is not JSON') from None
    view, shows, dropped_shows = _page_data(data)
    html, page_sha, template_sha = rp.render_doc_review(page, view, template)
    choices = ({ident: {o: o for o in HINTS} for ident in shows}
               | {ident: {o: o for o in DROPPED_HINTS} for ident in dropped_shows})
    key = {'page': page, 'page_sha256': page_sha, 'template_sha256': template_sha,
           'freeze_sha256': hashlib.sha256(raw).hexdigest(), 'code': code, 'items': shows, 'choices': choices}
    if dropped_shows:
        key['dropped'] = dropped_shows
    (out / f'key-{page}-{page_sha[:12]}.json').write_text(json.dumps(key, ensure_ascii=False) + '\n',
                                                          encoding='utf-8')
    try:
        _register(root, {page: (TITLE, html)})
    except ValueError:
        raise Refusal('review root: invalid registry or page exceeds 4 MiB') from None
    result = {'candidates': len(set(shows.values())), 'examples': len(shows), 'sections': len(data['sections']),
              'words': sum(rp.words(b['text']) for b in view['blocks']), 'page_sha256': page_sha,
              'code_commit': code['commit']}
    if dropped_shows:
        result['dropped'] = len(dropped_shows)
    return result


def summary(out, answers, page=PAGE) -> dict:
    """Counts of the answers. A candidate counts as answered with a choice at one of its examples."""
    key, answer, _ = rp.saved_answer(out, answers, page)
    entries = rp.template_entries(answer, key['choices']) if answer else {}
    if any(not isinstance(note, (str, type(None))) for _, note in entries.values()):
        raise Refusal('answers: malformed item')
    given = {name: set() for name in key['items'].values()}
    dropped_items = key.get('dropped', {})
    choices, dropped_choices = Counter(), Counter()
    dropped_answered = 0
    for ident, (choice, _) in entries.items():
        if choice is None:
            continue
        if ident in key['items']:
            given[key['items'][ident]].add(choice)
            choices[choice] += 1
        elif ident in dropped_items:
            dropped_choices[choice] += 1
            dropped_answered += 1
    result = {'candidates': len(given), 'candidates_answered': sum(map(bool, given.values())),
              'complete': all(given.values()), 'answered_in_two_ways': sum(len(c) > 1 for c in given.values()),
              'examples': len(key['items']), 'examples_answered': choices.total(),
              'comments': sum(bool((note or '').strip()) for _, note in entries.values()),
              'choices': {o: choices[o] for o in HINTS}}
    if dropped_items:
        result |= {'dropped': len(dropped_items), 'dropped_answered': dropped_answered,
                   'dropped_choices': {o: dropped_choices[o] for o in DROPPED_HINTS}}
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    for name, other in (('build', '--root'), ('summary', '--answers')):
        s = sub.add_parser(name)
        s.add_argument('--out', required=True)
        s.add_argument(other, required=True)
        s.add_argument('--page', default=PAGE)
    a = p.parse_args(argv)
    try:
        got = build(a.out, a.root, a.page) if a.cmd == 'build' else summary(a.out, a.answers, a.page)
    except Refusal as exc:
        p.exit(2, f'scheme page refused: {exc}\n')
    print(json.dumps(got, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
