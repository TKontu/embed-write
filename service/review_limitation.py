"""MV-139's page (D-167, D-079, D-080): for each of about 30 public sentences one person says whether it states a limitation.

Commands, in order::

    python -m service.review_limitation freeze        --out OUT
    python -m service.review_limitation verify-freeze --out OUT
    python -m service.review_limitation build         --out OUT --root ROOT [--page ID]
    python -m service.review_limitation report        --out OUT --answers ROOT/answers.json [--page ID]

Caller: its own command line; the page server (``service.review_server``) shows what ``build`` registers, live only after the
loop-manager's look. OUT and ROOT must be private (outside git or gitignored), and OUT may not lie inside ROOT.

``freeze`` takes the sentences by the rule below from MV-136's stored sample and the stored first answers of its two readers,
and copies the shared template, pinned by its hash, to OUT. ``page_view`` gets only what ``shown`` lets through, so the page
cannot hold an answer, a group or a document id; ``give_aways`` searches the finished page all the same, and ``build``
refuses if it finds something. The key stays in OUT. All commands print counts only. The sample is 3,360 sentences and is
held whole. ``report`` is part of the freeze: every command refuses once this file has changed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import re

from experiments import d162_limitation_mark as d162
from service import review_placement as rp, scheme_inputs as si
from service.review_calibration import Refusal
from service.review_moves import sentence_spans
from service.review_pages import _register
from service.review_scheme import _ADDRESS

PAGE = 'limitation-public-r313-b'
TEMPLATE = rp.TEMPLATE
TEMPLATE_SHA = '1bd688d929a41b214d3b5c0931f26949a980097355dd7015802fd9193a89daa0'  # LP-27: repaired doc-review (c7c7486)
TEMPLATE_COPY = 'doc-review-template.html'  # in OUT; the repair is not committed in the template's own repository
OUTPUT = Path('/work/embed-write/output')
INPUTS = {  # under OUTPUT, as MV-136's two records give them
    'moves/mv136-r313/sample.jsonl': '262af980936ab88caa83104ad8b722d81ef80ad9cc73853424183e00d3fd0189',
    'moves/mv136-r313/run/mark-gemma.jsonl': '279138039c1f7f7ba7693863640f29878c5f3cbb946c7785c414ea0b38fb3650',
    'moves/mv136-r313/run/mark-qwen.jsonl': 'ab90bd1c086bbf9590a47bcf923c880fdbae07aba95a896c77082b76cf6475ad',
    'public-mv136/manifest.json': '52706a8312df90e44a79f9c181f1f42730705fca82743df842a121ab58c47883'}
READERS = ('gemma', 'qwen')
GROUPS = ('differ', 'both', 'neither')  # the readers differ; both say yes; both say no
KINDS = {'arxiv', 'gutenberg'}

LEAST_WORDS, MOST_WORDS, PARAGRAPH_WORDS = 8, 45, 180
SIZES = (30, 25)  # 18, 6 and 6; if that takes too long 15, 5 and 5, the one smaller size of these proportions above 23
PER_DOCUMENT, PER_PARAGRAPH, CRITICISM = 2, 1, 6
SEED, ORDER_SEED, ATTEMPTS = 139001, 139002, 200
LIMIT, WORDS_A_MINUTE, SECONDS_AN_ANSWER = 600, 200, 8

TITLE = 'What counts as a limitation?'
SUBTITLE = ('Say for each highlighted sentence whether it states a limitation. Only the highlighted sentences need reading; the '
            'paragraph around each is there to look at. No definition is given, because the answer is to be your own.')
QUESTION = 'Does this sentence state a limitation?'
GENERAL = 'Does criticism of other people’s work count as a limitation?'
ANSWERS = {'Yes': 'yes', 'No': 'no', 'Not sure': 'not_sure'}
TIME = 'about {minutes} minutes for the highlighted sentences; one click answers, a note is optional'
TEXT = 'single paragraphs from {documents} research papers and books, rough in places where the conversion lost something'
LAST_HEADING, LAST_LINE = 'One general question', 'This one asks for your view in general, not about one sentence.'
NO_HEADING = 'Section without a heading'
ROUGH = 'The text is rough here: formulas, symbols or italics were lost or garbled in the conversion.'

# --- the rule for criticism of other people's work: a pointer to somebody else's work and a word for a fault --------

_YEAR = r'(?:1[5-9]|20)\d\d[a-z]?'
_MONTH = r'(?:January|February|March|April|May|June|July|August|September|October|November|December)'
_NAME = (r'(?<![\w.])(?!(?:I|It|He|She|We|They|You|This|That|These|Those|There|Here|One|Some|Who|What|Which|The|A|An|Our|My|His|'
         r'Her|Their|Its|Man|Men|Nobody|Everybody|Everyone|God|Nature|Theory|Evidence|Reason|Law|Figure|Table|Section|Let|Now|But|'
         r'And|As|If|In|On|So)\b)[A-Z][a-zA-Z-]*[a-z]')
_SAYS = (r'(?:argue|claim|assert|maintain|contend|believe|think|suppose|say|write|hold|insist|state|assume|declare|propose|'
         r'conclude|affirm|suggest|report|teach)(?:s|es|d|ed)?|said|wrote|held|thought|taught')
_WORK = (r'(?:works?|stud(?:y|ies)|research|literature|approach(?:es)?|methods?|models?|theor(?:y|ies)|writers?|authors?|'
         r'critics?|analys[ei]s|algorithms?|techniques?|systems?|frameworks?|benchmarks?|datasets?|investigat(?:ors?|ions?)|'
         r'historians?|philosophers?|scholars?|researchers?|economists?|commentators?|estimates?|surveys?|reviews?|'
         r'experiments?|solutions?|evaluations?|efforts?|attempts?|accounts?|explanations?|proposals?|schemes?|doctrines?|'
         r'opinions?|views?|books?|papers?|tools?|baselines?)')
OTHERS = re.compile('|'.join((
    r'\[[1-9]\d{0,2}(?:\s*[,;–-]\s*\d{1,3})*\]',                                      # [12], [3, 4]
    rf'\((?!\s*{_MONTH})[^()]*[A-Z][^()]*?,?\s{_YEAR}(?:[,;)][^()]*\)|\))',            # (Berg and Holm, 2019)
    rf'{_NAME}\s+\({_YEAR}',                                                           # Holm (2019
    r'\bet al\b',
    r'\b(?:Mr|Mrs|Dr|Prof|Professor|Sir|Lord|Bishop|Messrs)\b\.?\s+[A-Z]',
    rf'{_NAME}\s+(?:\w+ly\s+)?(?:{_SAYS})\b',                                          # Holm argues
    rf'{_NAME}[’\']s\s+(?:\w+\s+)?{_WORK}\b',                                          # Holm's theory
    r'(?i:\b(?:previous|prior|earlier|existing|past|recent|traditional|conventional|current|classical|former|other|most|many|'
    rf'several|some|older|published|standard|state-of-the-art)\s+(?:[\w-]+\s+){{0,2}}?{_WORK})\b',  # earlier studies
    r'(?i:\b(?:the|this|previous|existing) literature\b|\bpredecessors?\b|\bstate[ -]of[ -]the[ -]art\b)')))
FAULT = re.compile(
    r'\b(?:limitations?|limited|lack(?:s|ed|ing)?|fail(?:s|ed|ing|ures?)?|ignor(?:es?|ed|ing)|neglect(?:s|ed|ing)?|'
    r'overlook(?:s|ed|ing)?|omit(?:s|ted|ting)?|suffer(?:s|ed)?|insufficient(?:ly)?|inadequa(?:te|tely|cy)|incomplete|'
    r'inaccura(?:te|cy|cies)|inconsisten(?:t|cy|cies)|unreliable|unable|cannot|could not|shortcomings?|drawbacks?|'
    r'weakness(?:es)?|flaw(?:s|ed)?|errors?|erroneous(?:ly)?|err(?:s|ed)?|mistakes?|mistaken(?:ly)?|wrong(?:ly)?|false(?:ly)?|'
    r'fallac(?:y|ies|ious)|bias(?:es|ed)?|poor(?:ly)?|struggles?|struggled|restrict(?:s|ed|ive)|unclear|under-?explored|'
    r'underestimat(?:es?|ed)|overestimat(?:es?|ed)|rarely|seldom|little attention|scarce|not enough|too (?:narrow|simple|few|'
    r'small|broad)|absurd(?:ity)?|unfair|unjust|misle(?:d|ads?|ading)|misunderst(?:ood|ands?|anding)|'
    r'misrepresent(?:s|ed|ation)?|confus(?:es?|ed|ion)|contradict(?:s|ed|ions?|ory)?|untenable|unsatisfactory|'
    r'(?:do|does|did|has|have) not)\b', re.IGNORECASE)
_GARBLED = re.compile(r'\\|[\^{}\ufffd]|(?<!\w)_\w|\w_(?!\w)|\$[^\s\d]')


def is_criticism(sentence) -> bool:
    """Whether the sentence points at somebody else's work and holds a word for a fault. A rule on words: it finds cases and
    proves none."""
    return bool(OTHERS.search(sentence) and FAULT.search(sentence))


def is_rough(text) -> bool:
    """Whether the text as shown holds a trace of something the conversion lost: MV-124's gap, or leftover markup."""
    return si.has_gap(text) or bool(_GARBLED.search(text))


# --- which sentences qualify, and the draw ---------------------------------------------------------------------------

def _entry(d) -> dict | None:
    """Title, address and licence of a document, or None if one is missing."""
    got = {k: ' '.join(str(d.get(old) or '').split()) for k, old in
           (('title', 'title'), ('url', 'url'), ('licence', 'license'))}
    return dict(got, title=rp.show(got['title'])) if all(got.values()) and _ADDRESS.fullmatch(got['url']) else None


def pool(rows, answers, manifest) -> tuple[list, dict]:
    """(the sentences that qualify, counts). ``answers``: each reader's first answers in the order of the sentences."""
    if any(len(answers[who]) != sum(r['stretch'][1] - r['stretch'][0] for r in rows) for who in READERS):
        raise Refusal('refused: the answers do not fit the sentences')
    documents = {d['doc_id']: _entry(d) for d in manifest['documents']}
    items, at = [], 0
    for n, row in enumerate(rows):
        first, last = row['stretch']
        said = {i: {who: answers[who][at + i - first] for who in READERS} for i in range(first, last)}
        at += last - first
        entry = documents.get(row['doc'])
        if entry is None or not si.clean_section(row):
            continue
        frame, i = [s for p in row['paragraphs'] for s in p['frame']], 0
        for k, paragraph in enumerate(row['paragraphs']):
            text, spans = rp.show(paragraph['text']), sentence_spans(paragraph)
            here = range(i, i + len(paragraph['frame']))
            i = here.stop
            if spans is None or rp.words(text) > PARAGRAPH_WORDS:
                continue
            for j, (start, end) in zip(here, spans, strict=True):
                group = {('yes', 'yes'): 'both', ('no', 'no'): 'neither', ('yes', 'no'): 'differ',
                         ('no', 'yes'): 'differ'}.get(tuple(said[j].values())) if j in said else None
                sentence = text[start:end]
                if (group is None or not LEAST_WORDS <= rp.words(sentence) <= MOST_WORDS
                        or not si.may_be_example(frame, j)):
                    continue
                items.append({'doc': row['doc'], 'source': row['source'], 'place': [n, k, j],
                              'heading': rp.show(row.get('heading') or '') or NO_HEADING, 'paragraph': text, 'start': start,
                              'end': end, 'sentence': sentence, **entry, 'group': group,
                              'rough': is_rough(text) or is_rough(row.get('heading') or ''),
                              'criticism': is_criticism(sentence), 'answers': said[j]})
    count = lambda key, its, names: {name: sum(x[key] == name for x in its) for name in names}
    return items, {'sentences': at, 'qualify': len(items), 'documents': len({x['doc'] for x in items}),
                   'groups': count('group', items, GROUPS), 'kinds_of_text': count('source', items, sorted(KINDS)),
                   'criticism': count('group', [x for x in items if x['criticism']], GROUPS)}


def in_page_order(items) -> list:
    """By document, the documents in an order drawn from their ids alone, the sentences of one as they stand in it."""
    documents = sorted({x['doc'] for x in items})
    random.Random(str(ORDER_SEED)).shuffle(documents)
    return sorted(items, key=lambda x: (documents.index(x['doc']), x['place']))


def _attempt(items, quota, rng) -> list | None:
    order, left = list(items), dict(quota)
    rng.shuffle(order)
    taken, documents, paragraphs = [], Counter(), Counter()

    def take(x) -> bool:
        paragraph = tuple(x['place'][:2])
        if not left[x['group']] or documents[x['doc']] >= PER_DOCUMENT or paragraphs[paragraph] >= PER_PARAGRAPH:
            return False
        left[x['group']] -= 1
        documents[x['doc']] += 1
        paragraphs[paragraph] += 1
        taken.append(x)
        return True

    waiting = {g: iter([x for x in order if x['criticism'] and x['group'] == g]) for g in GROUPS}
    while waiting and len(taken) < CRITICISM:
        for g in GROUPS:
            if len(taken) < CRITICISM and g in waiting and not any(take(x) for x in waiting[g]):
                del waiting[g]
    for g in ('both', 'neither', 'differ'):
        for x in order:
            if not left[g]:
                break
            if x['group'] == g and x not in taken:
                take(x)
    return taken if not any(left.values()) and {x['source'] for x in taken} == KINDS else None


def draw(items, size) -> list:
    """``size`` sentences in the order of the page. The criticism cases first, from the three groups in turn, then the rest of
    each group. A draw that misses a number, or one of the two kinds of text, is drawn again with the next seed; if no draw
    holds the criticism cases asked for, the first with the most of them stands."""
    items = sorted(items, key=lambda x: x['place'])
    quota = {'differ': size * 3 // 5, 'both': size // 5, 'neither': size // 5}
    best, most = None, -1
    for n in range(ATTEMPTS):
        got = _attempt(items, quota, random.Random(f'{SEED}:{n}'))
        found = -1 if got is None else sum(x['criticism'] for x in got)
        if found > most:
            best, most = got, found
        if most >= CRITICISM:
            break
    if best is None:
        raise Refusal(f'refused: the groups cannot be filled for {size} sentences')
    return in_page_order(best)


# --- the page --------------------------------------------------------------------------------------------------------

def shown(item) -> dict:
    """The part of a sentence's record that the page may hold; ``section`` only says whether two share a heading."""
    return {'section': item['place'][0], **{k: item[k] for k in ('heading', 'paragraph', 'start', 'end', 'title', 'url',
                                                                 'licence', 'rough')}}


def _part(block, a) -> str:
    return block['text'].encode('utf-16-le')[2 * a['start']:2 * a['end']].decode('utf-16-le')


def estimate(view) -> dict:
    """The time: the highlighted sentences, the questions and the lines at the top and the end at 200 words a minute, and 8
    seconds an answer. The paragraphs, headings and sources are there to look at and are not counted."""
    blocks = {b['id']: b for b in view['blocks']}
    asked = [a for a in view['annotations'] if a['side'] == 'right']
    words = {'sentences': sum(rp.words(_part(blocks[a['block']], a)) for a in asked[:-1]),
             'questions': sum(rp.words(a['title']) for a in asked),
             'lines': sum(map(rp.words, (view['title'], view['subtitle'], *(x for pair in view['meta'].items() for x in pair),
                                         LAST_HEADING, LAST_LINE)))}
    seconds = round(sum(words.values()) * 60 / WORDS_A_MINUTE + len(asked) * SECONDS_AN_ANSWER, 1)
    return {'words': words, 'questions': len(asked), 'seconds': seconds, 'minutes': round(seconds / 60, 2)}


def page_view(items) -> dict:
    """The template's document from what ``shown`` gives, in that order."""
    blocks, asked, sources, section = [], [], [], None
    for n, x in enumerate(items, 1):
        if x['section'] != section:
            section, head = x['section'], f'h{len(sources) + 1:02d}'
            blocks.append({'id': head, 'type': 'h2', 'text': x['heading']})
            rough = any(y['rough'] for y in items if y['section'] == section)
            sources.append({'id': f'src{len(sources) + 1:02d}', 'side': 'left', 'kind': 'source', 'block': head,
                            'title': x['title'], **({'body': ROUGH} if rough else {}),
                            'fields': {'Address': x['url'], 'Licence': x['licence']}})
        blocks.append({'id': f'p{n:02d}', 'type': 'p', 'text': x['paragraph']})
        asked.append({'id': f'q{n:02d}', 'side': 'right', 'kind': 'question', 'status': 'open', 'title': QUESTION,
                      'options': list(ANSWERS), 'block': f'p{n:02d}', 'start': rp._utf16(x['paragraph'][:x['start']]),
                      'end': rp._utf16(x['paragraph'][:x['end']])})
    blocks += [{'id': 'last-heading', 'type': 'h2', 'text': LAST_HEADING}, {'id': 'last', 'type': 'p', 'text': LAST_LINE}]
    asked.append({'id': 'general', 'side': 'right', 'kind': 'question', 'status': 'open', 'title': GENERAL,
                  'options': list(ANSWERS), 'block': 'last', 'start': 0, 'end': rp._utf16(LAST_LINE)})
    view = {'schema': 'doc-review/1', 'title': TITLE, 'subtitle': SUBTITLE,
            'meta': {'Time': TIME.format(minutes=0), 'Text': TEXT.format(documents=len({x['url'] for x in items}))},
            'blocks': blocks, 'annotations': asked + sources}
    view['meta']['Time'] = TIME.format(minutes=math.ceil(estimate(view)['seconds'] / 60))
    return view


_TELLING = re.compile(
    r'gemma|qwen|\bmodels?\b|reader|\bLLM|\bAI\b|machine|differ|agree|disput|contest|unsettled|\bboth\b|neither|group|sampl|chose|'
    r'select|\bdraw|seed|random|criti|other people|\bhard|difficult|\bMV-|\bD-\d|[0-9a-f]{12}', re.IGNORECASE)


def give_aways(html) -> list[str]:
    """What on a finished page could tell how a sentence came to stand there: an unknown field, a telling id, a question unlike
    the others, or a telling word in anything that is not the text, heading, title, address or licence of a document."""
    data = json.loads(rp._DATA_SCRIPT.search(html.encode('utf-8')).group(2))
    found, blocks = [], data['blocks']
    say = lambda ok, what: ok or found.append(what)
    right, left = ([a for a in data['annotations'] if a['side'] == side] for side in ('right', 'left'))
    say(set(data) == {'schema', 'title', 'subtitle', 'meta', 'blocks', 'annotations', 'id', 'page_sha256'}, 'fields of the page')
    say(set(data['meta']) == {'Time', 'Text'}, 'fields under the title')
    say(all(set(b) == {'id', 'type', 'text'} and b['type'] in ('h2', 'p') for b in blocks), 'fields of a block')
    heads, paras = ([b['id'] for b in blocks if b['type'] == kind] for kind in ('h2', 'p'))
    say(heads == [f'h{n:02d}' for n in range(1, len(heads))] + ['last-heading']
        and paras == [f'p{n:02d}' for n in range(1, len(paras))] + ['last'], 'ids of the blocks')
    say([a['id'] for a in right] == [f'q{n:02d}' for n in range(1, len(right))] + ['general']
        and [a['id'] for a in left] == [f'src{n:02d}' for n in range(1, len(left) + 1)]
        and [a['block'] for a in right] == paras and [a['block'] for a in left] == heads[:-1], 'ids or order of the items')
    alike = {'side': 'right', 'kind': 'question', 'status': 'open', 'options': list(ANSWERS)}
    for n, a in enumerate(right, 1):
        rest = {k: v for k, v in a.items() if k not in ('id', 'block', 'start', 'end')}
        say(rest == alike | {'title': GENERAL if n == len(right) else QUESTION}, f'question {n} is unlike the others')
    for a in left:
        say(set(a) - {'body'} == {'id', 'side', 'kind', 'block', 'title', 'fields'} and a['kind'] == 'source'
            and a.get('body', ROUGH) == ROUGH and set(a['fields']) == {'Address', 'Licence'}, 'fields of a source')
    own = [data['title'], data['subtitle'], *(x for pair in data['meta'].items() for x in pair), ROUGH, QUESTION, *ANSWERS,
           *(b['text'] for b in blocks if b['id'].startswith('last'))]
    found += [f'the word {m.group()!r}' for text in own for m in _TELLING.finditer(text)]
    return found


# --- freeze, build, report -------------------------------------------------------------------------------------------

def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _code_sha() -> str:
    return _sha(Path(__file__).read_bytes())


def _bytes(record) -> bytes:
    return (json.dumps(record, indent=1, ensure_ascii=False) + '\n').encode('utf-8')  # as rp.write_freeze writes it


def _load() -> tuple[list, dict, dict]:
    """MV-136's sample, each reader's first answers by that row's own loader, and the manifest. Hashes first."""
    for name, want in INPUTS.items():
        path = OUTPUT / name
        if not path.is_file() or _sha(path.read_bytes()) != want:
            raise Refusal(f'refused: {name} is missing or not the pinned file')
    out = OUTPUT / 'moves/mv136-r313'
    rows = [json.loads(line) for line in (out / 'sample.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    at = d162.PRODUCTION._replace(output=OUTPUT, out=out, public=OUTPUT / 'public-mv136')
    reader = d162._reader()
    said = {who: d162.load_answers(reader, at, 'mark', who, rows)[0] for who in READERS}
    return rows, said, json.loads((OUTPUT / 'public-mv136/manifest.json').read_text(encoding='utf-8'))


def _record() -> dict:
    """What ``freeze`` writes and ``verify-freeze`` makes again. No date and no commit, so two are the same bytes."""
    items, counts = pool(*_load())
    tried = {}
    for size in SIZES:
        chosen = draw(items, size)
        took = estimate(page_view([shown(x) for x in chosen]))
        tried[str(size)] = took['seconds']
        if took['seconds'] <= LIMIT:
            break
    else:
        raise Refusal(f'refused: {size} sentences take {took["minutes"]} minutes, above {LIMIT / 60:g} minutes')
    return {'row': 'MV-139', 'decision': 'D-167', 'code_sha256': _code_sha(), 'template_sha256': TEMPLATE_SHA,
            'inputs_sha256': dict(INPUTS), 'seeds': [SEED, ORDER_SEED], 'pool': counts, 'seconds_by_size': tried,
            'estimate': took, 'chosen': chosen}


def _frozen(out) -> tuple[dict, bytes]:
    """The freeze; refused if there is none or if this file has changed since."""
    path = Path(out) / 'freeze.json'
    if not path.is_file():
        raise Refusal('refused: no freeze.json; freeze first')
    raw = path.read_bytes()
    try:
        record = json.loads(raw)
    except ValueError:
        raise Refusal('refused: freeze.json is not JSON') from None
    if record.get('code_sha256') != _code_sha():
        raise Refusal('refused: the code has changed since the freeze')
    return record, raw


def _template(path) -> bytes:
    path = Path(path)
    if not path.is_file() or _sha(path.read_bytes()) != TEMPLATE_SHA:
        raise Refusal('refused: the template is missing or not the pinned one')
    return path.read_bytes()


def _summary(record, raw) -> dict:
    """Counts of a freeze, for its printout and the tracked record."""
    chosen = record['chosen']
    count = lambda key: dict(sorted(Counter(x[key] for x in chosen).items()))
    return {'freeze_sha256': _sha(raw), 'pool': record['pool'], 'sentences': len(chosen), 'groups': count('group'),
            'kinds_of_text': count('source'), 'documents': len({x['doc'] for x in chosen}),
            'criticism': dict(sorted(Counter(x['group'] for x in chosen if x['criticism']).items())),
            'rough_paragraphs': sum(x['rough'] for x in chosen), 'seconds_by_size': record['seconds_by_size'],
            'estimate': record['estimate']}


def freeze(out) -> dict:
    """Draw once; write OUT/freeze.json and the copy of the template."""
    template, record = _template(TEMPLATE), _record()
    path = rp.write_freeze(out, record)
    (Path(out) / TEMPLATE_COPY).write_bytes(template)
    return _summary(record, path.read_bytes())


def verify_freeze(out) -> dict:
    """Make the freeze again from the pinned inputs and compare the bytes."""
    _, raw = _frozen(out)
    _template(Path(out) / TEMPLATE_COPY)
    if _bytes(_record()) != raw:
        raise Refusal('refused: freeze.json differs from what the rule gives')
    return {'ok': True, 'freeze_sha256': _sha(raw)}


def build(out, root, page=PAGE) -> dict:
    """Build and register the page from the freeze and the copied template; its key goes to OUT first."""
    out, root = Path(out), Path(root).resolve()
    if out.resolve().is_relative_to(root):
        raise Refusal('refused: the output directory with the key lies inside the review root')
    _, code = rp.build_checks(out, root, page)
    record, raw = _frozen(out)
    template = _template(out / TEMPLATE_COPY)
    if record['estimate']['seconds'] > LIMIT:
        raise Refusal(f'refused: the page takes {record["estimate"]["minutes"]} minutes, above {LIMIT / 60:g} minutes')
    verify_freeze(out)
    view = page_view([shown(x) for x in record['chosen']])
    html, page_sha, template_sha = rp.render_doc_review(page, view, template)
    found = give_aways(html)
    if found:
        raise Refusal(f'refused: the page gives the choice away: {"; ".join(found)}')
    asked = [a['id'] for a in view['annotations'] if a['side'] == 'right']
    key = {'page': page, 'page_sha256': page_sha, 'template_sha256': template_sha, 'freeze_sha256': _sha(raw), 'code': code,
           'items': {ident: {k: x[k] for k in ('group', 'criticism', 'answers', 'doc', 'place')}
                     for ident, x in zip(asked, record['chosen'])},
           'choices': {ident: dict(ANSWERS) for ident in asked}}
    (out / f'key-{page}-{page_sha[:12]}.json').write_text(json.dumps(key, ensure_ascii=False) + '\n', encoding='utf-8')
    try:
        _register(root, {page: (TITLE, html)})
    except ValueError:
        raise Refusal('review root: invalid registry or page exceeds 4 MiB') from None
    return {'sentences': len(key['items']), 'questions': len(asked), 'minutes': record['estimate']['minutes'],
            'page_sha256': page_sha, 'html_sha256': _sha(html.encode('utf-8')), 'code_commit': code['commit']}


def _tally(given) -> dict:
    given = list(given)
    return {name: sum(x == name for x in given) for name in (*ANSWERS.values(), 'unanswered')}


def report(out, answers, page=PAGE) -> dict:
    """What was fixed before any answer: for each reader on how many of the sentences that the operator answered with yes or no
    it gave the same answer, in all and in each group; "not sure" and unanswered apart; the cases that the word rule
    for criticism finds beside the general answer. Counts only."""
    _, raw = _frozen(out)
    key, answer, _ = rp.saved_answer(out, answers, page)
    if key['freeze_sha256'] != _sha(raw):
        raise Refusal('refused: the page was built from another freeze')
    entries = rp.template_entries(answer, key['choices']) if answer else {}
    if any(not isinstance(note, (str, type(None))) for _, note in entries.values()):
        raise Refusal('answers: malformed item')
    given = {ident: entries.get(ident, (None, None))[0] or 'unanswered' for ident in key['choices']}
    items = key['items']

    def beside(who, idents) -> dict:
        n = Counter((given[i], items[i]['answers'][who]) for i in idents if given[i] in ('yes', 'no'))
        return {'same': n['yes', 'yes'] + n['no', 'no'], 'of': n.total(),
                'counts': {'both yes': n['yes', 'yes'], 'only the operator yes': n['yes', 'no'],
                           'only the reader yes': n['no', 'yes'], 'both no': n['no', 'no']}}

    parts = {'all': list(items), **{g: [i for i in items if items[i]['group'] == g] for g in GROUPS}}
    readers = {who: {part: beside(who, idents) for part, idents in parts.items()} for who in READERS}
    return {'basis': 'one person, a chosen sample',
            'said': [f'{who.capitalize()} gave the same answer as the operator on {r["all"]["same"]} of the {r["all"]["of"]} '
                     'sentences the operator answered with yes or no (one person, a chosen sample).'
                     for who, r in readers.items()],
            'sentences': len(items), 'operator': _tally(given[i] for i in items), 'readers': readers,
            'groups': {g: _tally(given[i] for i in parts[g]) for g in GROUPS},
            'found_by_the_word_rule_for_criticism': _tally(given[i] for i in items if items[i]['criticism']),
            'general_question': given['general'],
            'notes': sum(bool((note or '').strip()) for _, note in entries.values())}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    for name, other in (('freeze', None), ('verify-freeze', None), ('build', '--root'), ('report', '--answers')):
        s = sub.add_parser(name)
        s.add_argument('--out', required=True)
        if other:
            s.add_argument(other, required=True)
            s.add_argument('--page', default=PAGE)
    a = p.parse_args(argv)
    try:
        got = (freeze(a.out) if a.cmd == 'freeze' else verify_freeze(a.out) if a.cmd == 'verify-freeze' else
               build(a.out, a.root, a.page) if a.cmd == 'build' else report(a.out, a.answers, a.page))
    except Refusal as exc:
        p.exit(2, f'limitation page refused: {exc}\n')
    print(json.dumps(got, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
