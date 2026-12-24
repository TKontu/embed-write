"""MV-43's page (D-079, D-080, D-092 step 6): the operator edits the proposed roles and marks beside real text.
MV-124 builds the same page from public text (D-121); what that input may say more is listed below.

It fixes nothing a row's freeze fixes: candidates, questions, sections, examples and caveats are its input. Commands::

    python -m service.review_scheme build   --out OUT --root ROOT [--page ID]
    python -m service.review_scheme summary --out OUT --answers ROOT/answers.json [--page ID]

Caller: its own command line, run by the planner once MV-43 is frozen and by the lane of MV-124 onto a private
preview root; no page is linked live until the row's release (MV-43-release). OUT and ROOT must be private (outside
git or gitignored). ``build`` reads OUT/freeze.json, which the row's freeze writes::

    {"candidates": [{"kind": "role" or "mark", "name", "definition", "test", "question"}],
     "not_shown": [document id, ...],
     "meta": {label: caveat},                                                        (optional)
     "sections": [{"document", "heading", "paragraphs": [{"text", "sentences": [
         {"text", "role": name, "marks": [name, ...]}]}]}]}                          (role and marks optional)

Optional, for MV-124's public input; an input without them reads as before: ``"public_text": true`` (the text is
public, so ``not_shown`` may be empty); on a candidate ``"definition_only": true`` with a ``note`` that says why (no
sentence may carry it; it stands under "Shown by definition only" after the text, with the same answers);
``"dropped_by"`` (who dropped the candidates of ``dropped``, MV-42 if left out); ``"frozen"`` (the record of the
freeze: rule, parameters, counts, hashes; it rides along and nothing of it is shown); on a section ``"source":
{"title", "url", "licence", "note" (optional)}``, shown as the template's ``source`` item in the left margin beside
the section's heading.

The short form (D-130: at most 15 minutes for reading and answering together): ``"short": true``, and on every
candidate and every dropped one ``"plain"``, one plain sentence of at most 25 words. Each label then has exactly one
question, at its first example in the text, with its plain sentence; a further example shows the label and asks
nothing; optional on every candidate or on none, ``"firm"``, one short sentence on how far two readers agree, stands on
a line of its own between the plain sentence and the question (the template's ``fields``, which it shows there);
optional ``"aside"``, one sentence of at most 15 words on the examples, follows the plain one; a candidate with
``"proposed": true`` is not in the scheme yet, is called a candidate and has the answers "Leave out" and "Add"; one with
``"accepted"``, the date, and no ``question`` is settled: it is shown like the others, says so, takes a note and asks
nothing; the full wording (definition, test, note, fields) is an item of the left margin beside the question, which
the template folds to its title until it is clicked. ``estimate`` gives the time the page takes and ``build`` refuses
above ``SHORT_LIMIT``. Names stand with spaces for underscores, so that the template can break a long one.

``public_text`` is not taken on its word alone. What the input itself can show is asked of it: every section names
its source (an http or https address and a licence), and ``frozen`` names the files the freeze was made from, each
with its sha256. That the address holds this text, and that the hashes are those of a public pool, is not checked
here: the builder reads no data but its input (the freeze that wrote the input reads the pool and pins it).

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
import math
from pathlib import Path
import re

from service import review_placement as rp
from service.review_calibration import Refusal
from service.review_moves import sentence_spans
from service.review_pages import _register

PAGE = 'scheme-r313'
TEMPLATE_SHA = '1bd688d929a41b214d3b5c0931f26949a980097355dd7015802fd9193a89daa0'  # LP-27: repaired doc-review (c7c7486)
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
PROPOSED_HINTS = {'Leave out': 'do not add this label to the scheme',
                  'Add': 'take it into the scheme; a note can still change the wording'}
DROPPED_HEADING = 'Candidates dropped by MV-42'
DROPPED_BY = 'MV-42'  # unless the input names another
ONLY_HEADING = 'Shown by definition only'
PARTS = ('name', 'definition', 'test', 'question')
DROPPED_PARTS = ('name', 'definition', 'test', 'reason')
SOURCE_PARTS = ('title', 'url', 'licence')
SHORT_TIME = 'about {minutes} minutes, full wordings not counted'
SHORT_LIMIT = 13 * 60  # seconds, for reading and answering; the ruling (D-130) is at most 15 minutes for the whole
WORDS_A_MINUTE, SECONDS_A_QUESTION, PLAIN_WORDS, FIRM_WORDS, ASIDE_WORDS = 200, 15, 25, 12, 15
SHORT_SUBTITLE = ('Language models proposed these {count} labels{accepted}. Click a highlighted sentence to see its '
                  'label: is it one thing, worth having and well named? One click answers; a comment is optional. The text is '
                  'rough as converted.')
SHORT_ACCEPTED = ' ({accepted} already accepted; {asked} ask one question each)'
SHORT_DROPPED_QUESTION = 'Leave it dropped?'
SHORT_DROPPED_HEADING = 'Dropped from the scheme'
_ADDRESS = re.compile(r'https?://\S+')
_SHA256 = re.compile(r'[0-9a-f]{64}')
_DATE = re.compile(r'\d{1,2} [A-Z][a-z]+ \d{4}')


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


def _plain(value, what, key='plain', most=PLAIN_WORDS) -> str:
    """The plain sentence of a label in the short form: one sentence, at most ``PLAIN_WORDS`` words; with ``key``
    firm, the one on how far its readers agree."""
    text = _text(value, f'{what}: {key}')
    if rp.words(text) > most:
        raise Refusal(f'refused: {what}: {key} has more than {most} words')
    if text[-1] != '.' or re.search(r'[.?!]["”’)]*\s', text):
        raise Refusal(f'refused: {what}: {key} is not one sentence')
    return text


def _short(data) -> bool:
    if data.get('short', True) is not True:
        raise Refusal('refused: short is true or is left out')
    return 'short' in data


def _candidates(data) -> dict:
    """{name: candidate}, in the input's order."""
    out, plain = {}, ('plain',) * _short(data)
    more = ('firm', 'proposed', 'accepted', 'aside') if plain else ()
    for n, entry in enumerate(_list(data['candidates'], 'candidates'), 1):
        settled = bool(plain) and isinstance(entry, dict) and 'accepted' in entry
        parts = [k for k in PARTS if not (settled and k == 'question')]
        _keys(entry, f'candidate {n}', ('kind', *parts, *plain), ('note', 'fields', 'definition_only', *more))
        if entry['kind'] not in ('role', 'mark'):
            raise Refusal(f'refused: candidate {n}: kind is neither role nor mark')
        got = {'kind': entry['kind'], **{k: _text(entry[k], f'candidate {n}: {k}') for k in parts}}
        if plain:
            got['plain'] = _plain(entry['plain'], f'candidate {n}')
        if 'firm' in entry:
            got['firm'] = _plain(entry['firm'], f'candidate {n}', 'firm', FIRM_WORDS)
        if 'aside' in entry:
            got['aside'] = _plain(entry['aside'], f'candidate {n}', 'aside', ASIDE_WORDS)
        if settled:
            date = entry['accepted']
            if not (isinstance(date, str) and _DATE.fullmatch(date)) or 'proposed' in entry or 'firm' not in entry:
                raise Refusal(f'refused: candidate {n}: accepted is a date, beside firm and without proposed')
            got['accepted'] = date
        if entry.get('proposed', True) is not True:
            raise Refusal(f'refused: candidate {n}: proposed is true or is left out')
        if 'proposed' in entry:
            got['proposed'] = True
        if 'note' in entry:
            got['note'] = _text(entry['note'], f'candidate {n}: note')
        if 'fields' in entry:
            got['fields'] = _fields(entry['fields'], f'candidate {n}: fields')
        if 'definition_only' in entry:
            if entry['definition_only'] is not True or 'note' not in got:
                raise Refusal(f'refused: candidate {n}: definition_only is true and has a note that says why, or is '
                              'left out')
            got['definition_only'] = True
        if got['name'].casefold() in {name.casefold() for name in out}:
            raise Refusal(f'refused: the name {got["name"]} stands twice')
        out[got['name']] = got
    if len({'firm' in c for c in out.values()}) > 1:
        raise Refusal('refused: firm stands on every candidate or on none')
    return out


def _dropped(data, candidates) -> list[dict]:
    """Optional list of dropped candidates to show at the end of the paper."""
    if 'dropped' not in data:
        return []
    out, seen, plain = [], {name.casefold() for name in candidates}, ('plain',) * _short(data)
    for n, entry in enumerate(_list(data['dropped'], 'dropped'), 1):
        _keys(entry, f'dropped {n}', ('kind', *DROPPED_PARTS, *plain), ('note', 'fields'))
        if entry['kind'] not in ('role', 'mark'):
            raise Refusal(f'refused: dropped {n}: kind is neither role nor mark')
        got = {'kind': entry['kind'], **{k: _text(entry[k], f'dropped {n}: {k}') for k in DROPPED_PARTS}}
        if plain:
            got['plain'] = _plain(entry['plain'], f'dropped {n}')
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
        if any(re.search(rf'(?<!\w){re.escape(c[k])}(?!\w)', shown, re.IGNORECASE) for k in PARTS if k in c):
            raise Refusal(f'refused: meta shows {c["name"]} above the text; a candidate stands in the margin only')
    for d in dropped:
        if any(re.search(rf'(?<!\w){re.escape(d[k])}(?!\w)', shown, re.IGNORECASE) for k in ('name', 'definition', 'test')):
            raise Refusal(f'refused: meta shows {d["name"]} above the text; a candidate stands in the margin only')
    return meta


def _source(value, what) -> dict:
    """Where a section is published: title, address and licence, and the note to stand beside them if one is given."""
    _keys(value, f'{what}: source', SOURCE_PARTS, ('note',))
    got = {k: _text(value[k], f'{what}: source: {k}') for k in (*SOURCE_PARTS, 'note') if k in value}
    if not _ADDRESS.fullmatch(got['url']):
        raise Refusal(f'refused: {what}: source: url is not an http or https address')
    return got


def _public(data) -> bool:
    """Whether the input says its text is public. If it does, ``frozen`` names the inputs of its freeze, each with
    its sha256; the sections are asked for their sources where they are read."""
    if data.get('public_text', True) is not True:
        raise Refusal('refused: public_text is true or is left out')
    if not isinstance(data.get('frozen', {}), dict):
        raise Refusal('refused: frozen is not an object')
    if 'public_text' not in data:
        return False
    inputs = data.get('frozen', {}).get('inputs')
    if not (isinstance(inputs, dict) and inputs and all(
            isinstance(name, str) and name.strip() and isinstance(sha, str) and _SHA256.fullmatch(sha)
            for name, sha in inputs.items())):
        raise Refusal('refused: public_text is true, so frozen names the inputs of the freeze, each with its sha256')
    return True


def _carried(sentence, candidates, where) -> list[str]:
    """The role, then the marks, that the sentence is an example of."""
    marks = _list(sentence.get('marks', []), f'{where}: marks')
    names = [('role', sentence['role'])] if 'role' in sentence else []
    names += [('mark', m) for m in marks]
    for kind, name in names:
        if not isinstance(name, str) or candidates.get(name, {}).get('kind') != kind:
            raise Refusal(f'refused: {where}: {name} is not a proposed {kind}')
        if candidates[name].get('definition_only'):
            raise Refusal(f'refused: {where}: {name} is shown by definition only and may have no example')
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


def _dropped_hints(by) -> dict:
    """The two answers of a dropped candidate; ``by`` is who dropped it."""
    return DROPPED_HINTS | {'Leave dropped': DROPPED_HINTS['Leave dropped'].replace(DROPPED_BY, by)}


def _named(name) -> str:
    """A label's name as the short form shows it: with spaces, so that the template can break the line."""
    return name.replace('_', ' ')


def _short_page(candidates, dropped, places, shows, by) -> tuple[list, list, dict, dict, dict, dict, dict]:
    """The short form: (blocks after the text, items, {question: label}, {question: dropped label}, those of the
    first that stand by definition only, {question: its words}, {item: accepted label}). ``places`` and ``shows`` are
    the examples in reading order. Caller: ``_page_data``."""
    blocks, items, asked, dropped_asked, only_asked, questions, settled = [], [], {}, {}, {}, {}, {}
    lines = any('firm' in c for c in candidates.values())  # then each bubble has its lines, the dropped ones too
    wordings = 0

    def ask(ident, place, c, question, options):
        nonlocal wordings
        name, body = _named(c['name']), [c['plain'], *([c['aside']] if 'aside' in c else [])]
        kind = f'Candidate {c["kind"]}' if 'proposed' in c else c['kind'].capitalize()
        rows = {'Agreement': c['firm']} if 'firm' in c else {}
        if question is None:
            rows['Decision'] = f'Accepted on {c["accepted"]}.'
        elif lines:
            rows['Question'] = question
        else:
            body.append(question)
        items.append({**place, 'id': ident, 'side': 'right', 'title': f'{kind}: {name}', 'options': options,
                      **({'kind': 'decision', 'status': 'decided'} if question is None else
                         {'kind': 'question', 'status': 'open'}),
                      'body': ' '.join(body), **({'fields': rows} if rows else {})})
        body = [f'Definition: {_stop(c["definition"])}', f'Test: {_stop(c["test"])}']
        if 'note' in c:
            body.append(f'Note: {_stop(c["note"])}')
        wordings += 1
        items.append({**place, 'id': f'w{wordings:03d}', 'side': 'left', 'kind': 'meta',
                      'title': f'Full wording: {name}', 'body': ' '.join(body),
                      'fields': {'Name': c['name'], **c.get('fields', {})}})
        if question is not None:
            questions[ident] = question

    def show(place, c) -> bool:
        """The bubble of a label of the scheme; whether it asks something. An accepted one does not."""
        if 'accepted' in c:
            ident = f'a{len(settled) + 1:03d}'
            ask(ident, place, c, None, [])  # no answers; the template still offers its note
            settled[ident] = c['name']
            return False
        ident = f'q{len(asked) + 1:03d}'
        ask(ident, place, c, c['question'], answers(c))
        asked[ident] = c['name']
        return True

    def answers(c):
        return [{'label': o, 'hint': h} for o, h in PROPOSED_HINTS.items()] if 'proposed' in c else list(HINTS)

    def line(ident, text):
        blocks.append({'id': ident, 'type': 'p', 'text': rp.show(text)})
        return {'block': ident, 'start': 0, 'end': rp._utf16(blocks[-1]['text'])}

    again = 0
    for place in places:
        c = candidates[shows[place['id']]]
        if c['name'] in (*asked.values(), *settled.values()):
            again += 1
            items.append({**place, 'id': f'e{again:03d}', 'side': 'right', 'kind': 'meta',
                          'title': f'Again: {_named(c["name"])}'})
            continue
        show(place, c)
    only = [c for c in candidates.values() if 'definition_only' in c]
    if only:
        blocks.append({'id': 'only-heading', 'type': 'h2', 'text': ONLY_HEADING})
    for k, c in enumerate(only, 1):
        place = line(f'only-{k}', f'{c["kind"].capitalize()}: {_named(c["name"])} — no example in this text.')
        if show(place, c):
            only_asked[list(asked)[-1]] = c['name']
    if dropped:
        blocks.append({'id': 'dropped-heading', 'type': 'h2', 'text': SHORT_DROPPED_HEADING})
    for k, d in enumerate(dropped, 1):
        ident = f'd{k:03d}'
        ask(ident, line(f'dropped-{k}', f'{d["kind"].capitalize()}: {_named(d["name"])} — {_stop(d["reason"])}'), d,
            SHORT_DROPPED_QUESTION, [{'label': o, 'hint': h} for o, h in _dropped_hints(by).items()])
        dropped_asked[ident] = d['name']
    return blocks, items, asked, dropped_asked, only_asked, questions, settled


def _estimate(view, questions) -> dict:
    """What the short page takes: the words of all that stands on it without a click that opens the full wording, by
    kind, each place counted once (the answers again in every bubble; the template's own controls are not in the
    input and are not counted), and the seconds for reading them and for answering. Caller: ``_page_data``."""
    count = lambda *texts: sum(rp.words(text) for text in texts)
    fields = lambda a: [x for pair in a.get('fields', {}).items() for x in pair]
    words = Counter(introduction=count(view['title'], view['subtitle'], *(x for p in view['meta'].items() for x in p)))
    behind = 0
    for b in view['blocks']:
        words['text' if b['type'] == 'p' and b['id'].startswith('s') else 'headings'] += count(b['text'])
    for a in view['annotations']:
        if a['kind'] == 'source':
            words['sources'] += count(a['title'], a.get('body', ''), *fields(a))
            continue
        words['labels'] += count(a['title'])
        if a['id'] in questions:
            words['questions'] += count(questions[a['id']])
            words['definitions'] += count(a['body'], *fields(a)) - count(questions[a['id']])
            words['answers'] += count(*(o if isinstance(o, str) else o['label'] for o in a['options']))
        elif a['kind'] == 'decision':  # an accepted label: in sight like a question, and nothing to answer
            words['definitions'] += count(a['body'], *fields(a))
        else:
            behind += count(a.get('body', ''), *fields(a))
    reading, answering = words.total() * 60 / WORDS_A_MINUTE, len(questions) * SECONDS_A_QUESTION
    return {'words': dict(words), 'words_shown': words.total(), 'words_behind_a_click': behind,
            'questions': len(questions), 'reading_seconds': round(reading, 1), 'answering_seconds': answering,
            'seconds': round(reading + answering, 1), 'minutes': round((reading + answering) / 60, 2)}


def _page_data(data) -> tuple[dict, dict, dict, dict, dict | None, dict]:
    """The template's document, {item id: candidate's name}, {dropped id: candidate's name}, the items of the
    first that stand by definition only, the estimate of the short form (None for the long one), and {item id: name}
    of the accepted labels, which ask nothing."""
    _keys(data, 'the input', ('candidates', 'not_shown', 'sections'),
          ('meta', 'dropped', 'public_text', 'dropped_by', 'frozen', 'short'))
    public, short = _public(data), _short(data)
    by = _text(data['dropped_by'], 'dropped_by') if 'dropped_by' in data else DROPPED_BY
    candidates = _candidates(data)
    dropped = _dropped(data, candidates)
    hidden = {_text(d, 'a document of not_shown') for d in _list(data['not_shown'], 'not_shown')}
    if not hidden and not public:
        raise Refusal('refused: not_shown is empty')
    blocks, places, shows, sources = [], [], {}, []
    for n, section in enumerate(_list(data['sections'], 'sections'), 1):
        _keys(section, f'section {n}', ('document', 'heading', 'paragraphs'), ('source',))
        if _text(section['document'], f'section {n}: document') in hidden:
            raise Refusal(f'refused: section {n} is from a document not to be shown')
        if 'source' in section:
            s = _source(section['source'], f'section {n}')
            sources.append({'id': f'src{n:03d}', 'block': f's{n}-heading', 'side': 'left', 'kind': 'source',
                            'title': s['title'], **({'body': s['note']} if 'note' in s else {}),
                            'fields': {'URL': s['url'], 'Licence': s['licence']}})
        elif public:
            raise Refusal(f'refused: public_text is true, so section {n} names its source: title, url and licence')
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
    missing = [name for name, c in candidates.items() if not total[name] and 'definition_only' not in c]
    if missing:
        raise Refusal(f'refused: no example sentence for {", ".join(missing)}')
    if short:
        meta = _meta(data, candidates, dropped)
        shown = ' | '.join(x for pair in meta.items() for x in pair).casefold()
        if 'Time' in meta or any(re.search(rf'(?<!\w){re.escape(_named(c["name"]).casefold())}(?!\w)', shown)
                                 for c in (*candidates.values(), *dropped)):
            raise Refusal('refused: meta holds the time, which the builder gives, or the name of a label')
        more, items, asked, dropped_asked, only_asked, questions, settled = _short_page(candidates, dropped, places,
                                                                                        shows, by)
        said = SHORT_ACCEPTED.format(accepted=len(settled), asked=len(questions)) if settled else ''
        first = dict(list(meta.items())[:1])
        subtitle = SHORT_SUBTITLE.format(count=len(questions) + len(settled), accepted=said)
        view = {'schema': 'doc-review/1', 'title': TITLE, 'subtitle': subtitle,
                'meta': {**first, 'Time': SHORT_TIME.format(minutes=0), **meta},
                'option_hints': dict(HINTS) | ({'Leave dropped': _dropped_hints(by)['Leave dropped']} if dropped
                                               else {}),
                'blocks': blocks + more, 'annotations': items + sources}
        took = _estimate(view, questions)
        view['meta']['Time'] = SHORT_TIME.format(minutes=math.ceil(took['seconds'] / 60))
        return view, asked, dropped_asked, only_asked, took, settled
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
    only = [c for c in candidates.values() if 'definition_only' in c]
    only_shows = {}
    if only:
        blocks.append({'id': 'only-heading', 'type': 'h2', 'text': ONLY_HEADING})
    for k, c in enumerate(only, 1):
        text = rp.show(f'{c["kind"].capitalize()}: {c["name"]} — no example sentence is shown.')
        blocks.append({'id': f'only-{k}', 'type': 'p', 'text': text})
        ident = f'q{len(shows) + 1:03d}'
        shows[ident] = only_shows[ident] = c['name']
        item = {'id': ident, 'block': f'only-{k}', 'start': 0, 'end': rp._utf16(text), 'side': 'right',
                'kind': 'question', 'status': 'open', 'body': _body(c), 'options': list(HINTS),
                'title': f'{c["kind"].capitalize()}: {c["name"]} (definition only)'}
        if c.get('fields'):
            item['fields'] = dict(c['fields'])
        items.append(item)
    dropped_shows, dropped_hints = {}, _dropped_hints(by)
    if dropped:
        blocks.append({'id': 'dropped-heading', 'type': 'h2', 'text': DROPPED_HEADING.replace(DROPPED_BY, by)})
        dropped_opts = [{'label': o, 'hint': h} for o, h in dropped_hints.items()]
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
    option_hints = dict(HINTS) | ({'Leave dropped': dropped_hints['Leave dropped']} if dropped else {})
    return ({'schema': 'doc-review/1', 'title': TITLE, 'subtitle': SUBTITLE, 'meta': _meta(data, candidates, dropped),
             'option_hints': option_hints, 'blocks': blocks, 'annotations': items + sources},
            shows, dropped_shows, only_shows, None, {})


def page_data(data) -> tuple[dict, dict]:
    """The template's document, and {item id: candidate's name} of all that asks something. Caller: the public freeze
    (``scheme_inputs.public_freeze``), for the builder's checks."""
    view, shows, dropped_shows, *_ = _page_data(data)
    return view, shows | dropped_shows


def estimate(data) -> dict:
    """The time the short page of this input takes, with its working. Callers: ``build`` refuses by the same figures;
    the final freeze (``scheme_inputs.final_freeze``) takes a shorter text when they are above ``SHORT_LIMIT``."""
    took = _page_data(data)[4]
    if took is None:
        raise Refusal('refused: the estimate is of the short form')
    return took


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
    view, shows, dropped_shows, only, took, settled = _page_data(data)
    if took and took['seconds'] > SHORT_LIMIT:
        raise Refusal(f'refused: the page takes {took["minutes"]} minutes, above {SHORT_LIMIT / 60:g} minutes')
    html, page_sha, template_sha = rp.render_doc_review(page, view, template)
    waiting = {c['name'] for c in data['candidates'] if 'proposed' in c}
    proposed = {ident: name for ident, name in shows.items() if name in waiting}
    choices = ({ident: {o: o for o in (PROPOSED_HINTS if ident in proposed else HINTS)} for ident in shows}
               | {ident: {o: o for o in DROPPED_HINTS} for ident in dropped_shows}
               | {ident: {} for ident in settled})  # a note, and no answer
    key = {'page': page, 'page_sha256': page_sha, 'template_sha256': template_sha,
           'freeze_sha256': hashlib.sha256(raw).hexdigest(), 'code': code, 'items': shows, 'choices': choices}
    if dropped_shows:
        key['dropped'] = dropped_shows
    if proposed:
        key['proposed'] = proposed
    if settled:
        key['accepted'] = settled
    if only:
        key['definition_only'] = only
    if took:
        key['short'] = True
    (out / f'key-{page}-{page_sha[:12]}.json').write_text(json.dumps(key, ensure_ascii=False) + '\n',
                                                          encoding='utf-8')
    try:
        _register(root, {page: (TITLE, html)})
    except ValueError:
        raise Refusal('review root: invalid registry or page exceeds 4 MiB') from None
    result = {'candidates': len(set(shows.values())), 'examples': len(shows) - len(only),
              'sections': len(data['sections']), 'words': sum(rp.words(b['text']) for b in view['blocks']),
              'page_sha256': page_sha, 'code_commit': code['commit']}
    if dropped_shows:
        result['dropped'] = len(dropped_shows)
    if only:
        result['definition_only'] = len(only)
    if settled:
        result['accepted'] = len(settled)
    sources = sum(a['kind'] == 'source' for a in view['annotations'])
    if sources:
        result['sources'] = sources
    if took:  # an example is a highlighted place, with the question or without one
        result |= {'examples': sum(a['side'] == 'right' and a['block'].startswith('s') for a in view['annotations']),
                   'questions': took['questions'], 'estimate': took}
    return result


def summary(out, answers, page=PAGE) -> dict:
    """Counts of the answers. A candidate counts as answered with a choice at one of its examples, or at its one
    place if it stands by definition only; that place is no example and is counted apart."""
    key, answer, _ = rp.saved_answer(out, answers, page)
    entries = rp.template_entries(answer, key['choices']) if answer else {}
    if any(not isinstance(note, (str, type(None))) for _, note in entries.values()):
        raise Refusal('answers: malformed item')
    given = {name: set() for name in key['items'].values()}
    dropped_items, only = key.get('dropped', {}), key.get('definition_only', {})
    choices, dropped_choices = Counter(), Counter()
    dropped_answered = only_answered = 0
    for ident, (choice, _) in entries.items():
        if choice is None:
            continue
        if ident in key['items']:
            given[key['items'][ident]].add(choice)
            choices[choice] += 1
            only_answered += ident in only
        elif ident in dropped_items:
            dropped_choices[choice] += 1
            dropped_answered += 1
    result = {'candidates': len(given), 'candidates_answered': sum(map(bool, given.values())),
              'complete': all(given.values()), 'answered_in_two_ways': sum(len(c) > 1 for c in given.values()),
              'examples': len(key['items']) - len(only), 'examples_answered': choices.total() - only_answered,
              'comments': sum(bool((note or '').strip()) for _, note in entries.values()),
              'choices': {o: choices[o] for o in HINTS}}
    if dropped_items:
        result |= {'dropped': len(dropped_items), 'dropped_answered': dropped_answered,
                   'dropped_choices': {o: dropped_choices[o] for o in DROPPED_HINTS}}
    if only:
        result |= {'definition_only': len(only), 'definition_only_answered': only_answered}
    if key.get('proposed'):
        result['proposed_choices'] = {o: choices[o] for o in PROPOSED_HINTS}
    if key.get('short'):
        result |= {'questions': len(key['choices']) - len(key.get('accepted', {})),
                   'questions_answered': choices.total() + dropped_answered}
    if key.get('accepted'):
        result['accepted'] = len(key['accepted'])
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
