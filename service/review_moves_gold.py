"""MV-33 step 1 page (D-079, D-080): a person chooses each sentence's move without seeing any model's answer.

The row in ``docs/todo-09-corpus.md`` fixes every rule and word below. No request, no model's answer: nothing here
opens, takes or names one. Commands, in order::

    python -m service.review_moves_gold freeze  --out OUT
    python -m service.review_moves_gold build   --out OUT --root ROOT [--page ID]
    python -m service.review_moves_gold summary --out OUT --answers ROOT/answers.json [--page ID]

Caller: its own command line, run by the planner for the live page. ``freeze`` chooses the sections from text and
counts and stops on other counts than the row's; ``build`` repeats the choice and refuses if it differs. OUT and ROOT
must be private (outside git or gitignored). ``summary`` prints counts only.

Choices on points the row leaves open:

- Sections are loaded here and not by ``review_moves.load_sections``, which rebuilds MV-20's plan and for that
  hash-checks files of earlier model answers. Here only MV-20's freeze (the confirmed one) and the pinned membership,
  frame, converted sources and inventory are opened.
- The number passed over is recorded twice: over all 40 (``failed``) and before the last section taken
  (``passed_over``), by the first condition failed, in the order shown before, (b), (c), (d).
- Item ids are the sentence numbers; the private key maps each to [drawn section, place among its sentences].
- Words of a paragraph that stand in no frame sentence are shown and not asked about, as on MV-22's page.
- A heading that the conversion cut out of a sentence may be shown under the section's real title: the private file
  OUT/titles.json maps a section's place on the page ("1" is the first) to that title. The cut heading then stands as
  a line of its own under it. No question, sentence, offset or order changes, nor does the freeze.
- ``summary`` gives what step 2 waits for (how many are answered, whether all are). The marker's shares per move
  belong to the row's one ``read``.

Memory: membership and frame are streamed; only the drawn sections' text is held.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

from experiments import epistemic_corpus as ec
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import preregistration
from service import review_placement as rp
from service.review_calibration import Refusal
from service.review_moves import op01_reports, section_words, sentence_spans
from service.review_pages import _register

PAGE = 'moves-gold-r313'
# The template with option hints (reviewserver 6114c92); ``review_moves`` keeps the one its own page was built on.
TEMPLATE_SHA = '1bd688d929a41b214d3b5c0931f26949a980097355dd7015802fd9193a89daa0'  # LP-27: repaired doc-review (c7c7486)
SHOWN = rp.DATA / 'moves/mv22-r313/freeze.json'  # the three sections of ``moves-r313``
INPUTS = ('membership', 'frame.jsonl', 'converted_sources', 'inventory')  # of the record MV-20 drew from
ENOUGH, LEAST = 150, 100  # sentences: sections are taken until the first, under the second stop
COUNTS = {'drawn': 40, 'meeting': 8, 'meeting_documents': 8, 'meeting_sentences': 170, 'sentences': 152}
TAKEN = 7
RULE = {'shown': 'not one of the three sections of MV-22\'s freeze',
        'b': 'every frame sentence found in its own paragraph, in order, each search from the last match\'s end',
        'c': 'every paragraph with a frame sentence passes OP-01\'s text filter, without its 40-word minimum and '
             'without the preceding-paragraph guard',
        'd': 'the report is not the one of OP-01\'s first or second freeze',
        'taken': f'whole, in drawn order, until the sentences first reach {ENOUGH}; under {LEAST} stop'}

TITLE = 'What does each sentence do?'
SUBTITLE = ('Sections from different documents; the rest of each is left out, and the text is rough as converted. '
            'No model\'s answer is shown; the models\' answers will be compared with yours afterwards.')
META = {'Definitions': 'the eight moves are defined after the last section',
        'Time': 'about 150 sentences take about 45 to 60 minutes and can be done in two sittings'}
QUESTION = 'What does this sentence do here?'
NONE = 'none of these'
DEFINITIONS = 'The eight moves'
# One line per option, the inventory's definition shortened: the template shows it on hover, on focus and in its menu
# (the operator, 2026-12-14). Display only: the stored answer stays the option's name.
HINTS = {
    'apparatus': 'the document as an object: title, credits, navigation, caption, list lead-in, reference, notice',
    'orient': 'tells what the text or the coming part is about, why it matters or what it is going to do',
    'describe': 'what something is, how it is made up or done, or its state: definitions, set-ups, background facts',
    'explain': 'gives the reason, cause or mechanism behind something, or a step of a derivation or argument',
    'report': 'states what was observed, measured, found or happened: a result, figure, event or outcome',
    'support': 'backs up a point made nearby with evidence, an example, a comparison or another source',
    'qualify': 'limits or contrasts what was just said: caveat, exception, objection, condition, assumption',
    'conclude': "the writer's own position: conclusion, judgment, evaluation, emphasis, summary, recommendation",
    NONE: 'fits none of the eight moves, or cannot be read as a sentence of the text'}
BASIS = 'one marker, no model\'s answer in view'
VIEW_KEYS = {'schema', 'title', 'subtitle', 'meta', 'option_hints', 'blocks', 'annotations'}
ITEM_KEYS = {'id', 'side', 'kind', 'block', 'start', 'end', 'title', 'body', 'options', 'status'}


# --- section rule (text and counts only) --------------------------------------------------------------------------

def _sentences(section) -> int:
    return sum(len(p['frame']) for p in section['paragraphs'])


def first_failure(section, shown, reports) -> str | None:
    """Shown before, or the first of MV-22's conditions (b) to (d) the section fails, or None. Its (a), the word
    count, is not applied, so ``review_moves.first_failure`` cannot be called; a test holds the two equal
    on the rest."""
    if tuple(section['key']) in shown:
        return 'shown'
    if any(sentence_spans(p) is None for p in section['paragraphs']):
        return 'b'
    if not all(rp._eligible_text(rp._clean(p['text']), min_words=0) for p in section['paragraphs'] if p['frame']):
        return 'c'
    return 'd' if section['key'][0] in reports else None


def choose_sections(sections, shown, reports) -> dict:
    """The sections that pass, whole and in drawn order, until their sentences first reach 150."""
    failures = [first_failure(s, shown, reports) for s in sections]
    meeting = [i for i, failed in enumerate(failures) if failed is None]
    chosen, total = [], 0
    for i in meeting:
        if total >= ENOUGH:
            break
        chosen.append(i)
        total += _sentences(sections[i])
    if total < LEAST:
        raise Refusal(f'refused: {total} sentences in the sections that pass; {LEAST} are needed')
    count = lambda part: {c: Counter(part)[c] for c in ('shown', 'b', 'c', 'd')}
    return {'chosen': chosen, 'sentences': total, 'drawn': len(sections), 'meeting': len(meeting),
            'meeting_documents': len({sections[i]['key'][0] for i in meeting}),
            'meeting_sentences': sum(_sentences(sections[i]) for i in meeting),
            'failed': count(failures), 'passed_over': count(failures[:chosen[-1]])}


def check_counts(choice) -> None:
    """Stop unless the counts are the ones the row froze."""
    got = {k: choice[k] for k in COUNTS}
    if got != COUNTS or len(choice['chosen']) != TAKEN:
        raise Refusal(f'refused: counts {got}, {len(choice["chosen"])} taken; the row has {COUNTS}, {TAKEN} taken')


# --- page ---------------------------------------------------------------------------------------------------------

def check_blind(view) -> None:
    """Refuse a document with any field beyond the row's, where a model's answer could stand."""
    if set(view) != VIEW_KEYS:
        raise Refusal('refused: the page data has a field the row does not name')
    if view['option_hints'] != HINTS:
        raise Refusal('refused: the option hints are not the fixed ones')
    if any(not set(a) <= ITEM_KEYS or (a['side'], a['kind']) != ('right', 'question') for a in view['annotations']):
        raise Refusal('refused: an item is not a plain question')


def page_data(sections, definitions) -> dict:
    """The template's document: the sections whole, one question on each frame sentence, then the definitions.
    ``definitions``: the inventory, whose order is the options'."""
    if [*definitions, NONE] != list(HINTS):
        raise Refusal('refused: the inventory does not hold the eight moves')
    blocks, items, total = [], [], sum(map(_sentences, sections))
    for n, section in enumerate(sections, 1):
        heading = rp.show(section['heading'] or '')
        if not heading:
            raise Refusal('refused: a section has no heading')
        title = rp.show(section.get('title') or '')
        blocks.append({'id': f's{n}-heading', 'type': 'h2', 'text': title or heading})
        if title:
            blocks.append({'id': f's{n}-cut', 'type': 'p', 'text': heading})
        for k, paragraph in enumerate(section['paragraphs'], 1):
            text, spans, block = rp.show(paragraph['text']), sentence_spans(paragraph), f's{n}-p{k}'
            if spans is None:
                raise Refusal('refused: a sentence is not in its paragraph')
            blocks.append({'id': block, 'type': 'p', 'text': text})
            for start, end in spans:
                number = len(items) + 1
                items.append({'id': f'q{number:03d}', 'side': 'right', 'kind': 'question', 'block': block,
                              'start': rp._utf16(text[:start]), 'end': rp._utf16(text[:end]),
                              'title': f'Sentence {number} of {total}', 'body': QUESTION,
                              'options': [*definitions, NONE]})
    blocks.append({'id': 'moves-heading', 'type': 'h2', 'text': DEFINITIONS})
    blocks += [{'id': f'move-{k}', 'type': 'p', 'text': f'{name}: {definition}'}
               for k, (name, definition) in enumerate(definitions.items(), 1)]
    view = {'schema': 'doc-review/1', 'title': TITLE, 'subtitle': SUBTITLE, 'meta': dict(META),
            'option_hints': dict(HINTS), 'blocks': blocks, 'annotations': items}
    check_blind(view)
    return view


# --- inputs (real data) -------------------------------------------------------------------------------------------

def load_sections() -> dict:
    """MV-20's drawn sections in drawn order, from its confirmed freeze and the text inputs its draw was pinned to."""
    path = mt.OUT / 'freeze.json'
    digest = preregistration.require_confirmed(mt.GATE)['freeze_sha256']
    if not path.is_file() or ec.sha256(path) != digest:
        raise Refusal('refused: MV-20\'s freeze is not the confirmed one')
    main = [tuple(k) for k in json.loads(path.read_bytes())['main']]
    record = mz.load_record(None, mz.GATE_2)
    paths = mz.check_inputs(record, mt.ROOT, list(INPUTS))
    wanted = set(main)
    table = mz.sections_of(r for r in mz.read_membership(paths['membership'])
                           if (r['doc_id'], r['section_key']) in wanted)
    views = mz.section_views(mt.ROOT, record, table, main)
    inventory = json.loads(Path(paths['inventory']).read_bytes())
    return {'sections': [{'key': k, **views[k]} for k in main],
            'inventory': {m['name']: m['definition'] for m in inventory['moves']},
            'inputs_sha256': {'mv20 freeze': digest, **{n: mz.record_input(record, n, mt.ROOT)[1] for n in INPUTS}}}


def shown_sections() -> tuple[set, dict]:
    """The sections ``moves-r313`` shows, and the hash of MV-22's freeze."""
    if not SHOWN.is_file():
        raise Refusal(f'input missing: {SHOWN}')
    return ({tuple(s['key']) for s in json.loads(SHOWN.read_text(encoding='utf-8'))['sections']},
            {'mv22 freeze': ec.sha256(SHOWN)})


# --- commands -----------------------------------------------------------------------------------------------------

def _choice(loaded) -> dict:
    """The choice as the freeze stores it, with a digest of the chosen text and the definitions."""
    (shown, shown_sha), (reports, op01_sha) = shown_sections(), op01_reports()
    got = choose_sections(loaded['sections'], shown, reports)
    check_counts(got)
    chosen = [loaded['sections'][i] for i in got['chosen']]
    text = json.dumps([[[s['heading'], s['paragraphs']] for s in chosen], list(loaded['inventory'].items())],
                      ensure_ascii=False)
    return {'sections': [{'drawn': i, 'key': list(s['key']), 'words': section_words(s), 'sentences': _sentences(s)}
                         for i, s in zip(got['chosen'], chosen)],
            **{k: v for k, v in got.items() if k != 'chosen'}, 'text_sha256': hashlib.sha256(text.encode()).hexdigest(),
            'inputs_sha256': {**loaded['inputs_sha256'], **shown_sha, **op01_sha}}


def freeze(out) -> dict:
    """Choose the sections by rule, from text and counts only, and write OUT/freeze.json once, at a clean commit."""
    code = rp.code_commit()
    if code['dirty']:
        raise Refusal('refused: the checkout of this module has uncommitted changes; freeze at a clean commit')
    record = {'row': 'MV-33', 'step': 1, 'page': PAGE, 'rule': RULE, **_choice(load_sections()), 'code': code,
              'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    rp.write_freeze(out, record)
    return record


def _titled(out, sections) -> list:
    """The sections, with ``title`` where OUT/titles.json gives one. Caller: ``build``, after the choice is checked."""
    path = Path(out) / 'titles.json'
    titles = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    places = {str(n) for n in range(1, len(sections) + 1)}
    if not isinstance(titles, dict) or not set(titles) <= places or not all(
            isinstance(t, str) and t.strip() for t in titles.values()):
        raise Refusal('refused: titles.json does not give titles to sections of the page')
    return [{**s, 'title': titles[str(n)]} if str(n) in titles else s for n, s in enumerate(sections, 1)]


def build(out, root, page=PAGE) -> dict:
    """Build and register the page from the frozen choice; its key goes to OUT first. Returns counts only."""
    out, root = Path(out), Path(root).resolve()
    path, code = rp.build_checks(out, root, page)
    template = rp.TEMPLATE.read_bytes()
    if hashlib.sha256(template).hexdigest() != TEMPLATE_SHA:
        raise Refusal('refused: the template file is not the pinned one')
    frozen = json.loads(path.read_text(encoding='utf-8'))
    loaded = load_sections()
    choice = _choice(loaded)
    if any(frozen.get(k) != v for k, v in choice.items()):
        raise Refusal('refused: the sections chosen now differ from the freeze')
    sections = _titled(out, [loaded['sections'][s['drawn']] for s in choice['sections']])
    view = page_data(sections, loaded['inventory'])
    html, page_sha, template_sha = rp.render_doc_review(page, view, template)
    places = [[s['drawn'], pos] for s in choice['sections'] for pos in range(s['sentences'])]
    key = {'page': page, 'page_sha256': page_sha, 'template_sha256': template_sha, 'freeze_sha256': ec.sha256(path),
           'code': code, 'choices': {a['id']: {o: o for o in a['options']} for a in view['annotations']},
           'items': {a['id']: place for a, place in zip(view['annotations'], places, strict=True)}}
    (out / f'key-{page}-{page_sha[:12]}.json').write_text(json.dumps(key, ensure_ascii=False) + '\n',
                                                          encoding='utf-8')
    try:
        _register(root, {page: (TITLE, html)})
    except ValueError:
        raise Refusal('review root: invalid registry or page exceeds 4 MiB') from None
    return {'sections': len(choice['sections']), 'sentences': len(view['annotations']),
            'words': sum(s['words'] for s in choice['sections']), 'blocks': len(view['blocks']),
            'page_bytes': len(html.encode()), 'page_sha256': page_sha,
            'html_sha256': hashlib.sha256(html.encode()).hexdigest(), 'code_commit': code['commit']}


def summary(out, answers, page=PAGE) -> dict:
    """How many sentences are answered, per section and in all; "none of these" is an answer."""
    key, answer, _ = rp.saved_answer(out, answers, page)
    entries = rp.template_entries(answer, key['choices']) if answer else {}
    if any(not isinstance(note, (str, type(None))) for _, note in entries.values()):
        raise Refusal('answers: malformed item')
    total, answered = Counter(), Counter()
    for item, (drawn, _) in key['items'].items():
        total[drawn] += 1
        answered[drawn] += entries.get(item, (None, None))[0] is not None
    return {'basis': BASIS, 'sentences': total.total(), 'answered': answered.total(),
            'complete': answered == total, 'notes': sum(bool(note) for _, note in entries.values()),
            'sections': [{'section': n, 'sentences': total[d], 'answered': answered[d]}
                         for n, d in enumerate(total, 1)]}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('freeze', 'build', 'summary'):
        s = sub.add_parser(name)
        s.add_argument('--out', required=True)
        if name == 'build':
            s.add_argument('--root', required=True)
        if name == 'summary':
            s.add_argument('--answers', required=True)
        if name != 'freeze':
            s.add_argument('--page', default=PAGE)
    a = p.parse_args(argv)
    try:
        if a.cmd == 'freeze':
            got = {k: v for k, v in freeze(a.out).items() if k not in ('rule', 'sections', 'inputs_sha256')}
        elif a.cmd == 'build':
            got = build(a.out, a.root, a.page)
        else:
            got = summary(a.out, a.answers, a.page)
    except Refusal as exc:
        p.exit(2, f'moves gold page refused: {exc}\n')
    print(json.dumps(got, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
