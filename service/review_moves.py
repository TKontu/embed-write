"""MV-22 page (D-078 to D-080): three sections with agreed moves in colour and disagreements between two moves in grey
(MV-25, MV-29, D-084). The first note of each category carries the explanation, the later ones only their name (MV-30).

LLM-built labels, MV-20's stored outcomes of arms L and D; no expert or operator judged one, and nothing here sends a
request. The rows in ``docs/todo-09-corpus.md`` fix every rule and word below. Commands, in order::

    python -m service.review_moves freeze  --out OUT
    python -m service.review_moves build   --out OUT --root ROOT [--page ID]
    python -m service.review_moves summary --out OUT --answers ROOT/answers.json [--page ID]

Caller: its own command line, run by the planner for the live page. ``freeze`` chooses the sections from their text
alone and never opens the label file; ``build`` repeats the choice, refuses if it differs, and only then reads labels.
OUT and ROOT must be private (outside git or gitignored). ``summary`` prints the operator's free text: keep it private.

Memory: the frame and the membership are streamed by MV-20's own loaders, which keep the drawn sections' text.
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
from service.review_pages import _register

PAGE = 'moves-r313'
TEMPLATE_SHA = 'e15c64a161c6d3d623393fa2db67d345b4680faec23ed6bbc04022f3db7467d7'  # MV-25: reviewserver 1ecd950
SECTIONS, MIN_WORDS, MAX_WORDS = 3, 250, 600
ARMS = ('L', 'D')
REQUESTS_SHA = '42fa5df01ae0d324daaaa38e047abc658c3fb182362b6d9490a0291210df6550'  # MV-20's run record
JOINT, AGREED = 925, 658  # MV-20's run record: sentences both arms answered, and gave the same label
OP01 = [rp.DATA / 'op01-r313' / folder / 'freeze.json' for folder in ('out', 'out-2')]
RULE = {'a': f'{MIN_WORDS} to {MAX_WORDS} words over the source paragraphs of the section\'s own index, as shown',
        'b': 'every frame sentence found in its own paragraph, in order, each search from the last match\'s end',
        'c': 'every paragraph with a frame sentence passes OP-01\'s text filter, without its 40-word minimum and '
             'without the preceding-paragraph guard',
        'd': 'the report is not the one of OP-01\'s first or second freeze'}

TITLE = 'Notes on the sentences of three sections'
SUBTITLE = ('Three sections from three documents; the rest of each is left out, and the text is rough as converted. '
            'Two language models made the notes and nobody has checked them. '
            'Where the two models chose different notes, the sentence is marked as unsettled and names both '
            '({split} of the {sentences} sentences).')
_NO_NOTE = ' {unmarked} have no note because a model gave no answer or chose "other".'
NOT_ASKED = ' Another {words} words have no note because the models were not asked about them.'  # left out at 0
EXPLAINED = ' Each note is explained where it first appears.'
QUESTION = 'Do the notes on the highlighted sentences say what those sentences do in this section?'
QUESTION_BODY = 'If a note seems wrong or unclear, say which one in the text field.'
OPTIONS = ['Yes, mostly', 'Partly', 'No, mostly not', 'Cannot tell']
BASIS = 'one reader, three sections'


# --- section rule (text only) -------------------------------------------------------------------------------------

def sentence_spans(paragraph) -> list | None:
    """Character span of each frame sentence in the shown paragraph, in order; None when one is not found."""
    text, at, spans = rp.show(paragraph['text']), 0, []
    for sentence in map(rp.show, paragraph['frame']):
        start = text.find(sentence, at)
        if start < 0 or not sentence:
            return None
        at = start + len(sentence)
        spans.append((start, at))
    return spans


def section_words(section) -> int:
    return sum(rp.words(rp.show(p['text'])) for p in section['paragraphs'])


def first_failure(section, reports) -> str | None:
    """The first of the row's conditions (a) to (d) the section fails, or None."""
    paragraphs = section['paragraphs']
    if not MIN_WORDS <= section_words(section) <= MAX_WORDS:
        return 'a'
    if any(sentence_spans(p) is None for p in paragraphs):
        return 'b'
    if not all(rp._eligible_text(rp._clean(p['text']), min_words=0) for p in paragraphs if p['frame']):
        return 'c'
    return 'd' if section['key'][0] in reports else None


def choose_sections(sections, reports) -> dict:
    """The first three sections, in drawn order, that meet the rule; those passed over before the third are counted
    by the first condition failed."""
    failures = [first_failure(s, reports) for s in sections]
    meeting = [i for i, failed in enumerate(failures) if failed is None]
    if len(meeting) < SECTIONS:
        raise Refusal(f'refused: {len(meeting)} of {len(sections)} sections meet the rule; {SECTIONS} are needed')
    chosen = meeting[:SECTIONS]
    passed = Counter(failures[:chosen[-1]])
    return {'chosen': chosen, 'passed_over': {c: passed[c] for c in RULE}, 'drawn': len(sections),
            'meeting': len(meeting)}


# --- labels -------------------------------------------------------------------------------------------------------

def label_pairs(plan, events) -> dict:
    """``{section: [(L, D) per sentence]}`` from the logged outcomes; refuses unless every job has exactly one."""
    found = {}
    for arm in ARMS:
        outcomes = {}
        for e in events:
            if e['event'] == 'outcome' and e['arm'] == arm:
                if e['job'] in outcomes:
                    raise Refusal('labels: a job has two outcomes')
                outcomes[e['job']] = e['labels']
        if set(outcomes) != set(range(len(plan.jobs[arm]))):
            raise Refusal('labels: the jobs and their outcomes differ')
        for i, job in enumerate(plan.jobs[arm]):
            if len(outcomes[i]) != job.chunk[1] - job.chunk[0]:
                raise Refusal('labels: an outcome does not cover its sentences')
            for pos, label in zip(range(*job.chunk), outcomes[i]):
                found[arm, job.section, pos] = label
    pairs = {}
    for r in plan.rows:
        pairs.setdefault(r['section'], []).append(tuple(found[arm, r['section'], r['pos']] for arm in ARMS))
    return pairs


def agreement(pairs) -> tuple[int, int]:
    """(sentences both arms answered, of those the ones with the same label), ``other`` included."""
    both = [p for section in pairs.values() for p in section if None not in p]
    return len(both), sum(a == b for a, b in both)


# --- page ---------------------------------------------------------------------------------------------------------

def _runs(text, spans, moves) -> list[list]:
    """Group neighbouring equal moves or move pairs over whitespace; count the sentences in each highlight."""
    runs = []
    for (start, end), move in zip(spans, moves, strict=True):
        if move is None:
            continue
        if runs and runs[-1][2] == move and not text[runs[-1][1]:start].strip():
            runs[-1][1] = end
            runs[-1][3] += 1
        else:
            runs.append([start, end, move, 1])
    return runs


def _words_outside(text, spans) -> int:
    """Words of the shown paragraph with a letter or digit that stand in no frame sentence."""
    edges = [0, *(x for span in spans for x in span), len(text)]
    return sum(any(c.isalnum() for c in w) for a, b in zip(edges[::2], edges[1::2]) for w in text[a:b].split())


def page_data(sections, labels, definitions) -> dict:
    """The template's document, the counts and the answer choices. ``labels``: (L, D) pairs per section;
    ``definitions``: the inventory, whose order is the legend's."""
    blocks, notes, questions, reasons, total, outside = [], [], [], Counter(), 0, 0
    order = {move: i for i, move in enumerate(definitions)}
    agreed_notes = unsettled_notes = marked = split = 0
    explained = set()  # categories whose first note has been written
    for n, (section, pairs) in enumerate(zip(sections, labels, strict=True), 1):
        heading = rp.show(section['heading'] or '')
        if not heading:
            raise Refusal('refused: a section has no heading to ask its question on')
        if len(pairs) != sum(len(p['frame']) for p in section['paragraphs']):
            raise Refusal('refused: labels and sentences differ in number')
        moves = []
        for pair in pairs:
            if None in pair or mz.OTHER in pair:
                reasons['no answer' if None in pair else 'other'] += 1
                moves.append(None)
            elif any(move not in order for move in pair):
                raise Refusal('refused: a label is not in the inventory')
            elif pair[0] == pair[1]:
                moves.append(pair[0])
            else:
                moves.append(tuple(sorted(pair, key=order.__getitem__)))
        total += len(pairs)
        section_moves = iter(moves)
        blocks.append({'id': f's{n}-heading', 'type': 'h2', 'text': heading})
        questions.append({'id': f'q{n}', 'side': 'right', 'kind': 'question', 'block': f's{n}-heading',
                          'title': QUESTION, 'body': QUESTION_BODY, 'options': list(OPTIONS)})
        for k, paragraph in enumerate(section['paragraphs'], 1):
            text, spans, block = rp.show(paragraph['text']), sentence_spans(paragraph), f's{n}-p{k}'
            if spans is None:
                raise Refusal('refused: a sentence is not in its paragraph')
            blocks.append({'id': block, 'type': 'p', 'text': text})
            outside += _words_outside(text, spans)
            for start, end, move, count in _runs(text, spans, [next(section_moves) for _ in spans]):
                if isinstance(move, tuple):
                    a, b = move
                    split += count
                    unsettled_notes += 1
                    note_id, category, title = f'u{unsettled_notes:02d}', 'unsettled', f'{a} or {b}'
                    body = f'The two models differed here: one chose "{a}", the other "{b}". Neither is settled.'
                else:
                    marked += count
                    agreed_notes += 1
                    note_id, category, title, body = f'm{agreed_notes:02d}', move, move, definitions[move]
                notes.append({'id': note_id, 'side': 'left', 'kind': 'move', 'block': block,
                              'start': rp._utf16(text[:start]), 'end': rp._utf16(text[:end]),
                              'title': title, **({} if category in explained else {'body': body}),
                              'category': category})
                explained.add(category)
    unmarked = sum(reasons.values())
    if marked + split + unmarked != total:
        raise Refusal('refused: highlight coverage does not match the labelled sentences')
    view = {'schema': 'doc-review/1', 'title': TITLE,
            'subtitle': SUBTITLE.format(split=split, sentences=total)
            + (_NO_NOTE.format(unmarked=unmarked) if unmarked else '')
            + (NOT_ASKED.format(words=outside) if outside else '') + EXPLAINED,
            'categories': [{'key': move, 'label': move.capitalize()} for move in definitions]
            + [{'key': 'unsettled', 'label': 'Unsettled', 'color': '#BBBBBB'}],
            'blocks': blocks, 'annotations': questions + notes}
    return {'view': view, 'choices': {q['id']: {o: o for o in OPTIONS} for q in questions},
            'counts': {'words': [section_words(s) for s in sections], 'sentences': total, 'marked': marked,
                       'unsettled': split,
                       'unmarked': {r: reasons[r] for r in ('differ', 'no answer', 'other')},
                       'words_not_asked': outside, 'highlights': len(notes), 'questions': len(questions)}}


# --- inputs (real data) -------------------------------------------------------------------------------------------

def load_sections() -> dict:
    """MV-20's drawn sections through its own loaders, checked against its confirmed record. Opens no MV-20 label."""
    plan, digest = mt._confirmed(mt.ROOT, mt.OUT, preregistration.DEFAULT_ROOT)
    record, _, sections, paths = mz._stage_setup(mt.ROOT, mt.ROOT / 'moves/zones2-r313', None, mz.GATE_2)
    main = [tuple(k) for k in plan.snapshot['main']]
    views = mz.section_views(mt.ROOT, record, sections, main)
    inventory = json.loads(Path(paths['inventory']).read_bytes())
    return {'plan': plan, 'digest': digest, 'sections': [{'key': k, **views[k]} for k in main],
            'inventory': {m['name']: m['definition'] for m in inventory['moves']}}


def load_labels(loaded) -> dict:
    """MV-20's stored L and D labels, only if the log and its two counts are the run record's."""
    if ec.sha256(mt.OUT / 'requests.jsonl') != REQUESTS_SHA:
        raise Refusal('labels: the request log differs from the run record')
    pairs = label_pairs(loaded['plan'], mt._events(mt.OUT, loaded['digest']))
    if agreement(pairs) != (JOINT, AGREED):
        raise Refusal('labels: answered and agreed sentences differ from the run record')
    return pairs


def op01_reports() -> tuple[set, dict]:
    """The reports of OP-01's two freezes, and the freezes' hashes."""
    for path in OP01:
        if not path.is_file():
            raise Refusal(f'input missing: {path}')
    return ({json.loads(p.read_text(encoding='utf-8'))['report']['doc_id'] for p in OP01},
            {f'op01 {p.parent.name}': ec.sha256(p) for p in OP01})


# --- commands -----------------------------------------------------------------------------------------------------

def _choice(loaded) -> dict:
    """The choice as the freeze stores it."""
    reports, hashes = op01_reports()
    got = choose_sections(loaded['sections'], reports)
    chosen = [loaded['sections'][i] for i in got['chosen']]
    return {'sections': [{'drawn': i, 'key': list(s['key']), 'words': section_words(s),
                          'sentences': sum(len(p['frame']) for p in s['paragraphs'])}
                         for i, s in zip(got['chosen'], chosen)],
            'passed_over': got['passed_over'], 'drawn': got['drawn'], 'meeting': got['meeting'],
            'inputs_sha256': {'mv20 freeze': loaded['digest'], **hashes}}


def freeze(out) -> dict:
    """Choose the three sections by rule, from text and counts only, and write OUT/freeze.json once."""
    record = {'row': 'MV-22', 'page': PAGE, 'rule': RULE, **_choice(load_sections()),
              'wording': {'title': TITLE, 'subtitle': SUBTITLE + _NO_NOTE + NOT_ASKED + EXPLAINED, 'question': QUESTION,
                          'body': QUESTION_BODY, 'options': OPTIONS},
              'code': rp.code_commit(), 'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    rp.write_freeze(out, record)
    return record


def build(out, root, page=PAGE) -> dict:
    """Build and register the page from the frozen choice; its key goes to OUT first. Returns counts only."""
    out, root = Path(out), Path(root).resolve()
    path, code = rp.build_checks(out, root, page)
    template = rp.TEMPLATE.read_bytes()
    if hashlib.sha256(template).hexdigest() != TEMPLATE_SHA:
        raise Refusal('refused: the template file is not the one the row names')
    frozen = json.loads(path.read_text(encoding='utf-8'))
    loaded = load_sections()
    choice = _choice(loaded)
    if any(frozen.get(k) != v for k, v in choice.items()):
        raise Refusal('refused: the sections chosen now differ from the freeze')
    sections = [loaded['sections'][s['drawn']] for s in choice['sections']]
    labels = load_labels(loaded)
    data = page_data(sections, [labels[s['key']] for s in sections], loaded['inventory'])
    counts = data['counts']
    if counts['unsettled'] != 14 or any(counts['unmarked'].values()):
        raise Refusal('refused: MV-29 requires exactly 14 unsettled sentences and no unmarked sentences')
    html, page_sha, template_sha = rp.render_doc_review(page, data['view'], template)
    key = {'page': page, 'page_sha256': page_sha, 'template_sha256': template_sha, 'freeze_sha256': ec.sha256(path),
           'code': code, 'choices': data['choices'], 'counts': data['counts']}
    (out / f'key-{page}-{page_sha[:12]}.json').write_text(json.dumps(key, indent=1, ensure_ascii=False) + '\n',
                                                          encoding='utf-8')
    try:
        _register(root, {page: (TITLE, html)})
    except ValueError:
        raise Refusal('review root: invalid registry or page exceeds 4 MiB') from None
    return {**data['counts'], 'passed_over': choice['passed_over'], 'meeting': choice['meeting'],
            'drawn': choice['drawn'], 'page_bytes': len(html.encode()), 'page_sha256': page_sha,
            'code_commit': code['commit']}


def summary(out, answers, page=PAGE) -> dict:
    """The three choices and the free text as given; nothing is computed from them."""
    key, answer, _ = rp.saved_answer(out, answers, page)
    entries = rp.template_entries(answer, key['choices']) if answer else {}
    if any(not isinstance(note, (str, type(None))) for _, note in entries.values()):
        raise Refusal('answers: malformed item')
    given = [entries.get(q, (None, None)) for q in key['choices']]
    return {'basis': BASIS, 'answers': [{'section': n, 'choice': choice, 'text': note or ''}
                                        for n, (choice, note) in enumerate(given, 1)]}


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
            got = freeze(a.out)
            got = {k: got[k] for k in ('passed_over', 'drawn', 'meeting', 'code', 'frozen_at')} | {
                'words': [s['words'] for s in got['sections']], 'sentences': [s['sentences'] for s in got['sections']]}
        elif a.cmd == 'build':
            got = build(a.out, a.root, a.page)
        else:
            got = summary(a.out, a.answers, a.page)
    except Refusal as exc:
        p.exit(2, f'moves page refused: {exc}\n')
    print(json.dumps(got, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
