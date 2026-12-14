"""MV-40: what do two local models say, in their own words, that each sentence does, and what do they find notable in
how it is written (D-092 steps 1 and 2)?

The rule and the prompt are frozen in row MV-40 of ``docs/todo-09-corpus.md``. Caller: its own command line, unwired by
design (a discovery run) until step 2 runs it::

    python -m experiments.open_labels freeze
    python -m experiments.open_labels smoke {L,E}
    python -m experiments.open_labels annotate {L,E} [--operator-folder DIR]
    python -m experiments.open_labels read [--operator-folder DIR]

``freeze`` makes no request and runs before the record is reviewed. The other stages refuse until the confirmed record
stands on ``origin/main`` as it stands here. L and E are local language models; nobody judges anything here, and no
phrase or label of this row trains or scores a model (D-093 C). The journals hold the phrases, which can quote the
text: they are private, and until MV-42 is frozen only MV-41's module and its auditor open them. ``read`` writes and
prints counts and never a phrase.

Memory: section texts are read one document at a time, and the drawn discovery sections' text is held (126 sections). A
prompt repeats its whole section, so it is built when it is sent or hashed and never kept. The journals are appended
and flushed per request.

Points the row leaves open, settled here before any request:

- **The first annotator** is ``c0.qwen3.8-27b-hq`` since the fifth freeze (D-097, part 262; the row calls it N). The
  fourth named the same model as ``c0.qwen3.8-27b`` (D-096, part 261), which is served with 16,384 tokens per slot where
  24,225 are required, so nothing was sent to it. Before that it was ``c0.qwen4-35b-a3b-iq4``, to which the three smokes
  of the earlier freezes went. The letter L stays its name in stages, jobs and journals, so what is said here of L holds
  for it, unless an earlier smoke is meant. No rule changed with it. Like E it has a private instance of MV-20's client
  with MV-20's settings, which asks its alias alone; MV-20's own client and alias are untouched. The gateway passes the
  alias on under the server's own name, so a reply can name its model otherwise; nothing here compares that name.
- **Order of the stages.** Both smokes come before either pass, and a smoke that does not pass stops both annotators:
  the row sends nothing more then, and L's answers would fall with the freeze. E's pass waits until every job of L has
  an outcome. The smokes refuse without MV-41's record too, since the row freezes MV-41 before the first request.
- **A smoke** is one request with the prompt of the most words; its line keeps counts and tags and no phrase. By the
  planner's decision after the first smoke of L (part 258) it passes if the prompt was taken whole, the reply is not
  cut, every a-line parses and no b-line is doubled or in another form; absent and empty b-lines are counted and shown.
  An answered smoke is never sent again. One for which no reply came (the connection refused or broken, or an HTTP 5xx)
  ends the command with ``waiting:``, and the same command then sends it once more, after ``GET /v1/models`` has
  answered twice two minutes apart; until then the other annotator's smoke waits. A timeout, HTTP 504 (the gateway's
  own timeout) among them, any other status, and a smoke whose command died before an outcome stop for the planner, as
  does a second loss. The smoke also stops if the gateway counts fewer prompt tokens than the prompt has words: such a
  prompt was not taken whole. Where the gateway gives no count the line says null, and the lane shows it another way. A
  model's context size is the lane's to record.
- **Parsing.** Markdown bold or italics may stand around "<n>a:" or around the whole line, and a list mark before it. An
  answer without a letter or a digit is missing. A line for a number that was not asked is no answer and spoils none. A
  reply cut for length answers nothing, as in MV-20.
- **Why a line did not parse.** Every reply's event counts the four reasons of the decision for a and for b, the first
  that is true of each line; they add up to the lines that did not parse. To see another form, list marks (a number
  with "." or ")" among them, where a number follows it) and bold are taken off the start of a line. A line that begins
  with anything else before its number ("(1b)", "Sentence 1b") shows as no line. The lines of a cut reply in the run are
  not read and count as no line; the event's ``cut`` tells them apart. ``read`` counts the replies that stand.
- **The shape of a smoke's reply** (part 259, D-095) stands in the smoke's outcome event alone, as ``shape``; no
  command prints it and the smoke's verdict does not look at it. ``entries`` holds the first 200, ``entries_in_all``
  the count of all, ``doubled`` the number and letter of two or more lines, with ``equal`` for all of them and
  ``nothing`` for each in its order. Read here where the row leaves it open: several further tags stand in one pair of
  brackets in their order, repeats kept (``-[3a 3b]``); they are looked for in the whole of a line that counts for no
  letter. A further tag is the number, the letter, spaces or none and the colon, as the row words it: "5B:", "5 b:" and
  bold closed before the colon ("**5b**:") inside a line give none. ``doubled`` covers the whole reply, also past the
  first 200 and for numbers that were not asked; two lines of different numbers written ``#`` are not doubled. Equal is
  equal in the normal form, which drops digits and marks, so two answers without a letter are equal. A number from 1 to
  twice the sentences asked is written also where it is a figure that begins a line of text. A cut reply shows its
  shape too.
- **Attempts.** The three attempts of a job are its replies. A request lost in transport ends the command with
  ``waiting:``, counts toward the cap and not toward the three. Of two replies with as many a-lines the earlier stands,
  with its own b-lines. HTTP 400 and 413 are a refusal for length, which stops that journal for the planner. The three
  attempts made under the first three freezes count toward the cap as the constant ``SPENT_BEFORE``: each journal is
  kept with its freeze, and this freeze's begins empty.
- **Lease and card.** ``gq status`` is read before every request: the lane's own lease must stand there as granted and
  name the model asked, else the stage is refused. The request may load its model over any model on card c0 that no
  lease names (D-089). It waits for a leased one, for one whose name gives no card, for its own model while it is
  neither ready nor gone, and where the status or the listing is unreadable. The lane unloads, not this module.
- **Figures.** "Nothing" is given as a share of the b that were answered and, with the missing ones, of all sentences.
  Distinct phrases are counted in reading (2)'s normal form, those of b without "nothing"; the median length is in
  words, of b without "nothing". The shares of the ten most frequent phrases and first words are of all sentences. A
  long section has over 40 mapped sentences. Areas are numbered by name.
- **Earlier draws** are read from each row's last freeze; the superseded freezes of MV-20 and MV-26 add no section.
- **The operator's documents** are off unless a folder is given: one Markdown file each. Their sentences are those the
  second version of the frame's rules keeps, without its rule on words that are rare in the corpus, and without its
  boilerplate list and hand-set bounds. Each is placed in its paragraph as the corpus's are, under the same limits and
  cuts. A document gives the first ten stretches of its own list, permuted by a fresh generator of the same seed and
  used from its end. They are asked after the annotator's corpus pass, stand in a journal of their own under the
  file's sha256, count toward the cap, and leave room for one request of every corpus job not yet answered. ``read``
  with the folder writes their counts to a file of their own, without a reading.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
from importlib import import_module
import json
import math
import os
from pathlib import Path
import re
import statistics
import tempfile
import time
import unicodedata

import numpy as np

from experiments import epistemic_frame as ef
from experiments import move_reports as mr
from experiments import move_segments as ms
from experiments import moves_paragraphs
from experiments import moves_reader_budget as budget
from experiments import moves_reader_local as mv18
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import preregistration

GATE = 'open_labels'
ROOT, OUT = mt.ROOT, mt.OUT.with_name('mv40-r313')
CODEBOOK = preregistration.DEFAULT_ROOT/'open_codebook.json'  # row MV-41's record, frozen before the first request
ALIASES = {'L': 'c0.qwen3.8-27b-hq', 'E': 'c0.gemma-26b'}  # L is the row's N (D-096, D-097)
SEED, CAP = 40001, 1000
SPENT_BEFORE = 3  # attempts of the cap made under earlier freezes: the smokes of the first L, 2026-12-13 and 14
SHAPE_ENTRIES = 200  # lines of a smoke's reply whose form its event shows
LISTING_GAP = 120  # seconds between the two answers of the listing before a lost smoke is sent once more
MIN_SENTENCES, MAX_WORDS, LONG = 5, 6000, 40
UNCUT, STRETCH, PER_REQUEST, OPERATOR_STRETCHES = 25, 20, 10, 10
TARGETS = dict(discovery=3000, test=900)
# The earlier rows' freezes and the fields of each that name a section somebody read.
EARLIER = {'zones-r313': ('development', 'main', 'reread'), 'zones2-r313': ('development', 'main', 'reread'),
           'mv20-r313': ('main', 'reread', 'smoke'), 'sq06-r313': ('draw', 'smoke'), 'mv22-r313': ('sections',),
           'mv26-r313': ('drawn', 'sections', 'smoke'), 'mv27-r313': ('sections', 'smoke'),
           'mv28-r313': ('sections', 'smoke'), 'mv32-r313': ('sections', 'reread', 'smoke'),
           'mv33-r313': ('sections',), 'mv35-r313': ('sections', 'smoke'), 'mv36-r313': ('sections',)}
# What the row and its reviews state; a freeze of anything else would not be the row's.
POPULATION = dict(
    mapped=dict(sections=3021, sentences=40607, documents=65), earlier_sections=426,
    pool=dict(sections=1549, sentences=27568, documents=62), too_long=[6976, 9888, 15542], longest_kept=5509,
    discovery=dict(stretches=189, sentences=3007, sections=126, documents=33, areas=7, smallest_area=204,
                   largest_area=622, largest_document=.061, sentences_of_sections_over_40=2195, sections_of_5_to_9=48),
    test=dict(stretches=58, sentences=907, sections=47, documents=29, areas=7, smallest_area=102, largest_area=161,
              largest_document=.088, sentences_of_sections_over_40=669, sections_of_5_to_9=17))
JOBS = 364

PROMPT = '''You read one section of a document of one of many kinds: its heading and its full text in reading order, \
with paragraph breaks. Unnumbered text is context only.

For each sentence in the list under the section, answer two questions in your own words.
a: What is this sentence doing for the reader?
b: What else is notable about how it's written? Say 'nothing' if nothing is.

Each answer has at most 12 words. Write about what the sentence does and how it is written, not about its topic.

Reply with two lines per sentence, "<n>a: <answer>" and "<n>b: <answer>", and nothing else.

Two examples from an assembly manual for a shelf. They show the form of a reply only, not what to look for:
1. SENTENCE: Lay the two side boards on the floor with the holes facing up.
1a: gives the next action to take
1b: speaks to the reader directly
2. SENTENCE: The bag holds the screws.
2a: points out where a part is kept
2b: nothing

{items}'''
STEMS = ('apparatus', r'orient\w*', r'descri\w*', r'explain\w*', r'explanat\w*', r'report\w*', r'support\w*',
         r'qualif\w*', r'conclu\w*', 'set-?up', 'set up', r'method\w*', r'result\w*', r'limit\w*', r'counter\w*',
         r'referenc\w*', r'hedg\w*', r'boost\w*', 'cite', 'cites', 'cited', 'citing', 'citation', 'citations',
         r'sourc\w*', r'quantif\w*', r'evaluat\w*', 'unsupported', r'overreach\w*', r'recommend\w*', r'sequenc\w*',
         r'timeline\w*', r'caus\w*', r'claim\w*', r'illustrat\w*', r'assum\w*')

WITHOUT_A_BAR, COLLAPSE_BAR, NOTHING_BAR, TOP = .10, .60, .95, 10
READINGS = ('an annotator does not answer steadily', 'the answers collapse', 'the open labels can be consolidated')
LEADS_TO = ('the planner decides, before MV-41 is run', 'the planner decides, before MV-41 is run', 'MV-41')
QUALIFIER = ('two local language models, 33 documents, 73 % of the sentences from sections of over 40 sentences, no '
             'expert or operator judgment')


def _second_client(arm='E'):
    """MV-20's local client again, for one annotator: ZP-13's rule for card c0, and no alias but the annotator's."""
    client = budget._private_module(mv18.zrl)
    client.MAX_TOKENS, client.TIMEOUT = mt.LOCAL.MAX_TOKENS, mt.LOCAL.TIMEOUT
    rule = client.check_alias

    def check_alias(alias):
        if rule(alias) != ALIASES[arm]:
            raise SystemExit(f'refused: this client asks only {ALIASES[arm]}')
        return alias
    client.check_alias = check_alias
    return client


CLIENTS = {arm: _second_client(arm) for arm in ALIASES}


@dataclass
class Plan:
    snapshot: dict
    jobs: list  # without their prompts
    prompt: object  # job number -> the prompt, built anew
    rows: list


@dataclass
class Document:
    """One of the operator's documents."""
    sha256: str
    stretches: list
    jobs: list
    prompt: object


# --- the draw -----------------------------------------------------------------------------------------------------

def cut(n):
    """The stretches of a section of n mapped sentences; Python's ``round`` gives a half to the even number."""
    m = 1 if n <= UNCUT else round(n / STRETCH)
    at = [round(i * n / m) for i in range(m + 1)]
    return list(zip(at, at[1:]))


def requests(start, end):
    """A stretch in requests of near equal length, the longer first."""
    return [(int(part[0]), int(part[-1]) + 1)
            for part in np.array_split(np.arange(start, end), math.ceil((end - start) / PER_REQUEST))]


def _permuted(rng, items):
    return [items[i] for i in rng.permutation(len(items))]


def _stretches(keys, sizes):
    return [(key, start, end) for key in sorted(keys) for start, end in cut(sizes[key])]


def orders(pool, sizes, area_of):
    """{half: every stretch of its documents as (section, start, end), in the order of the draw}."""
    rng, by_doc, areas = np.random.default_rng(SEED), defaultdict(list), defaultdict(list)
    for key in pool:
        by_doc[key[0]].append(key)
    for doc in sorted(by_doc):
        areas[area_of[doc]].append(doc)
    halves = {half: {} for half in TARGETS}
    for area in sorted(areas):
        docs = _permuted(rng, areas[area])
        for half, its in zip(halves.values(), (docs[0::2], docs[1::2]), strict=True):
            half[area] = sorted(its)
    out = {}
    for half, docs_of in halves.items():
        left = {doc: _permuted(rng, _stretches(by_doc[doc], sizes)) for docs in docs_of.values() for doc in docs}
        turn = {area: _permuted(rng, docs) for area, docs in docs_of.items()}
        given, order = Counter(), []
        while any(left.values()):
            for docs in turn.values():
                if open_docs := [doc for doc in docs if left[doc]]:
                    doc = min(open_docs, key=given.__getitem__)  # of equals the earlier in the area's permutation
                    given[doc] += 1
                    order.append(left[doc].pop())
        out[half] = order
    return out


def drawn(order, target):
    """The order up to the stretch with which the sentences reach the target."""
    total = 0
    for i, (_, start, end) in enumerate(order, 1):
        total += end - start
        if total >= target:
            return order[:i]
    raise SystemExit(f'refused: a half holds {total} sentences, fewer than {target}')


def _named(value):
    """The sections, as (document, section key), that a field of a stored freeze names."""
    if isinstance(value, dict):
        for field in ('section', 'neighbour', 'key'):
            if field in value:
                yield tuple(value[field])
    elif len(value) == 2 and all(isinstance(x, str) for x in value):
        yield tuple(value)
    else:
        for x in value:
            yield from _named(x)


def earlier(root):
    """(every section in a draw of an earlier row, the sha256 of each freeze read)."""
    sections, digests = set(), {}
    for name, fields in EARLIER.items():
        path = root/'moves'/name/'freeze.json'
        held = json.loads(path.read_bytes())
        for field in fields:
            if field not in held:
                raise SystemExit(f'refused: the freeze of {name} has no field {field}')
            sections |= set(_named(held[field]))
        digests[name] = mz.ec.sha256(path)
    return sections, digests


def _counts(stretches, sizes, area_of):
    per_area, per_doc, long = Counter(), Counter(), 0
    for key, start, end in stretches:
        per_area[area_of[key[0]]] += end - start
        per_doc[key[0]] += end - start
        long += (end - start) * (sizes[key] > LONG)
    keys = {key for key, _, _ in stretches}
    return dict(stretches=len(stretches), sentences=per_doc.total(), sections=len(keys), documents=len(per_doc),
                areas=len(per_area), smallest_area=min(per_area.values()), largest_area=max(per_area.values()),
                largest_document=round(max(per_doc.values()) / per_doc.total(), 3),
                sentences_of_sections_over_40=long, sections_of_5_to_9=sum(sizes[k] < 10 for k in keys))


# --- the prompt ---------------------------------------------------------------------------------------------------

def prompt(view, chunk):
    """The row's prompt over MV-20's display of the section and of the sentences asked."""
    before, after = mz.PROMPT_MOVE.replace('{inventory}', '').split('{items}')
    shown = mt._prompt(view, chunk, '', 'L')
    return PROMPT.replace('{items}', shown[len(before):len(shown) - len(after)])


def own_words(n):
    """The prompt as sent for n sentences, less the section's text and the listed sentences."""
    return prompt(dict(heading=' ', paragraphs=[dict(text='', frame=[''] * n)]), (0, n))


def hits(text):
    """The word test: the stems that ``text`` holds as whole words."""
    return [stem for stem in STEMS if re.search(rf'(?<!\w)(?:{stem})(?!\w)', text.lower())]


def check_words():
    for n in range(1, PER_REQUEST + 1):
        if found := hits(own_words(n)):
            raise SystemExit(f'refused: the prompt fails the word test on {found}')


# --- plan ---------------------------------------------------------------------------------------------------------

def _module_hash():
    return mz.ec.sha256(__file__)


def _words(view):
    return len(str(view['heading'] or '').split()) + sum(len(p['text'].split()) for p in view['paragraphs'])


def _checked_views(root, record, sections, keys):
    views = mz.section_views(root, record, sections, keys)
    if any(sum(len(p['frame']) for p in views[k]['paragraphs']) != len(sections[k]['sentences']) for k in keys):
        raise SystemExit('refused: a section has another number of sentences than its paragraphs')
    return views


def _reused():
    names = ('annotation_sample', 'epistemic_corpus', 'epistemic_frame', 'membership', 'move_reports', 'move_segments',
             'moves_inventory', 'moves_paragraphs', 'moves_reader_budget', 'moves_reader_local', 'moves_targets',
             'moves_zones', 'zone_reader_local')
    return {f'{name}.py': mz.ec.sha256(import_module(f'experiments.{name}').__file__) for name in names}


def _build(root):
    check_words()
    source = root/'moves/zones2-r313'
    record, f, sections, paths = mz._stage_setup(root, source, None, mz.GATE_2)
    area_of = mz.areas_of(paths['frame.jsonl'])
    sizes = {k: len(s['sentences']) for k, s in sections.items()}
    spent, digests = earlier(root)
    if spent - set(sections):
        raise SystemExit('refused: an earlier freeze names a section that has no mapped sentence')
    free = defaultdict(list)
    for key, n in sizes.items():
        if n >= MIN_SENTENCES and key not in spent:
            free[key[0]].append(key)
    words = {}
    for doc in sorted(free):  # one document's text at a time
        words |= {k: _words(v) for k, v in _checked_views(root, record, sections, free[doc]).items()}
    pool = [k for k, n in words.items() if n <= MAX_WORDS]
    order = orders(pool, sizes, area_of)
    halves = {half: drawn(order[half], target) for half, target in TARGETS.items()}

    def of(keys):
        return dict(sections=len(keys), sentences=sum(sizes[k] for k in keys), documents=len({k[0] for k in keys}))
    ms._same('population', dict(
        mapped=of(list(sizes)), earlier_sections=len(spent), pool=of(pool),
        too_long=sorted(n for n in words.values() if n > MAX_WORDS), longest_kept=max(words[k] for k in pool),
        **{half: _counts(stretches, sizes, area_of) for half, stretches in halves.items()}), POPULATION)

    jobs = [mt.Job(key, chunk, None) for key, start, end in halves['discovery'] for chunk in requests(start, end)]
    ms._same('first request', len(jobs), JOBS)
    views = _checked_views(root, record, sections, sorted({key for key, _, _ in halves['discovery']}))

    def prompt_of(i):
        return prompt(views[jobs[i].section], jobs[i].chunk)
    lengths = [len(prompt_of(i).split()) for i in range(len(jobs))]
    longest = int(np.argmax(lengths))
    number = {area: i for i, area in enumerate(sorted(set(area_of.values())), 1)}
    rows = [dict(area=number[area_of[key[0]]], long=sizes[key] > LONG)
            for key, start, end in halves['discovery'] for _ in range(start, end)]
    local = mt.LOCAL
    snapshot = dict(
        row='MV-40', module_sha256=_module_hash(), reused_sha256=_reused(),
        inputs_sha256={k: mz.record_input(record, k, root)[1] for k in paths}, mv16_record_sha256=f['record_sha256'],
        earlier_sha256=digests, population=POPULATION,
        **{half: dict(drawn=len(halves[half]), order=[dict(section=list(key), start=start, end=end)
                                                      for key, start, end in order[half]]) for half in TARGETS},
        first_requests=dict.fromkeys(ALIASES, len(jobs)), smoke=longest,
        prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest(),
        prompts_sha256={name: mt._digest(mt.Job(None, None, prompt_of(i)) for i in chosen)
                        for name, chosen in (('smoke', [longest]), ('annotate', range(len(jobs))))},
        words=dict(as_sent=sum(lengths), longest=lengths[longest]),
        local={arm: dict(base=mt.BASE, alias=alias, timeout=local.TIMEOUT, max_tokens=local.MAX_TOKENS, temperature=0,
                         presence_penalty=local.PRESENCE_PENALTY) for arm, alias in ALIASES.items()},
        attempts=mz.ATTEMPTS, cap=CAP, attempts_under_earlier_freezes=SPENT_BEFORE, seed=SEED, targets=TARGETS,
        operator_stretches=OPERATOR_STRETCHES,
        bars=dict(without_a=WITHOUT_A_BAR, collapse=COLLAPSE_BAR, nothing=NOTHING_BAR, top=TOP))
    return Plan(snapshot, jobs, prompt_of, rows)


def freeze(root=ROOT, out=OUT):
    if (out/'freeze.json').exists():
        raise SystemExit('refused: freeze.json exists')
    plan = _build(root)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    mt._publish(out/'freeze.json', plan.snapshot)
    return plan.snapshot


def operator_documents(folder, work):
    """The operator's documents of a folder, cut and drawn as the corpus is; ``work`` holds a passing copy."""
    out = {}
    for path in sorted(Path(folder).glob('*.md')):
        doc, raw, digest = path.name, path.read_text(encoding='utf-8'), mz.ec.sha256(path)
        kept = ef.rows_v2(doc, raw, {w.lower() for w in ef.words(raw)})[0]
        placed = moves_paragraphs.membership(doc, raw, kept)[0]
        sections = mz.sections_of(r for r in placed if r['paragraph'] is not None)
        keys = [k for k, s in sections.items() if len(s['sentences']) >= MIN_SENTENCES]
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            frame = Path(tmp)/'frame.jsonl'
            frame.write_text(''.join(json.dumps(r) + '\n' for r in kept), encoding='utf-8')
            inputs = {'converted_sources': dict(path=str(path.parent.resolve())), 'frame.jsonl': dict(path=str(frame))}
            views = _checked_views(work, dict(inputs=inputs), sections, keys)
        views = {k: v for k, v in views.items() if _words(v) <= MAX_WORDS}
        listed = _permuted(np.random.default_rng(SEED), _stretches(views, {k: len(sections[k]['sentences'])
                                                                            for k in views}))
        stretches = listed[::-1][:OPERATOR_STRETCHES]
        jobs = [mt.Job(key, chunk, None) for key, start, end in stretches for chunk in requests(start, end)]
        out[digest] = Document(digest, stretches, jobs,
                               lambda i, jobs=jobs, views=views: prompt(views[jobs[i].section], jobs[i].chunk))
    if not out:
        raise SystemExit('refused: the folder holds no .md file')
    return list(out.values())


def _confirmed(root, out, record_root):
    try:
        record = preregistration.require_confirmed(GATE, root=record_root)
    except preregistration.PreregistrationError as e:
        raise SystemExit(f'refused: {e}') from None
    if record.get('aliases') != ALIASES or 'D-092' not in str(record.get('opt_in', '')):
        raise SystemExit('refused: the aliases, or D-092 in the opt_in, differ')
    if not ms.on_main(Path(record_root)/f'{GATE}.json'):
        raise SystemExit('refused: the confirmed record is not merged to main')
    path = out/'freeze.json'
    if not path.is_file() or mz.ec.sha256(path) != record.get('freeze_sha256'):
        raise SystemExit('refused: freeze differs from confirmed record')
    if record.get('module_sha256') != _module_hash():
        raise SystemExit('refused: module differs from confirmed record')
    plan = _build(root)
    if plan.snapshot != json.loads(path.read_bytes()):
        raise SystemExit('refused: rebuilt plan differs from freeze')
    return plan, record['freeze_sha256']


# --- replies ------------------------------------------------------------------------------------------------------

_LINE = re.compile(r'(?:(?:[-*+•]|\d+[.)])\s+)*(\*{1,3}|_{1,3})?(\d+)([ab])(\*{1,3}|_{1,3})?\s*:(.*)')


# The number a line begins with, once list marks and bold are taken off its start.
_NUMBER = re.compile(r'(?:[-+•*]\s+|\d+[.)][*_]*\s+|[*_])*(\d+)')
# A further "<number><letter>:" inside a line; a number of ten digits is none of the asked.
_TAG = re.compile(r'(?<!\d)(\d{1,9})([ab])\s*:')
REASONS = ('doubled', 'empty', 'another form', 'no line')


def _lines(reply):
    """Each line of a reply that is not empty, in order: (its text, its number, its letter, its answer). Letter and
    answer are None where it begins with a number and counts for no letter, the number too where it does not."""
    for line in reply.splitlines():
        line = line.strip()
        if not (m := _LINE.fullmatch(line)):
            if line:
                yield line, int(m[1]) if (m := _NUMBER.match(line)) else None, None, None
            continue
        mark, number, letter, closed, answer = m.groups()
        answer = answer.strip()
        if mark and not closed:  # the bold goes on past the colon, or to the end of the line
            answer = answer.removeprefix(mark) if answer.startswith(mark) else answer.removesuffix(mark)
        yield line, int(number), letter, answer.strip()


def _found(reply):
    """({(letter, number): the answers of its lines}, the numbers that begin a line which counts for no letter)."""
    found, others = defaultdict(list), set()
    for _, number, letter, answer in _lines(reply):
        if letter:
            found[letter, number].append(answer)
        elif number is not None:
            others.add(number)
    return found, others


def _is_empty(answer):
    return not any(c.isalnum() for c in answer)


def _reason(answers, other):
    """Why a line did not parse, the first of the row's four that is true; None where it did."""
    if len(answers) > 1:
        return 'doubled'
    if answers:
        return 'empty' if _is_empty(answers[0]) else None
    return 'another form' if other else 'no line'


def parse(reply, n):
    """(the a-answers, the b-answers) of sentences 1 to n; a missing or doubled line is None."""
    found, _ = _found(reply)
    return tuple([None if _reason(found[x, i], False) else found[x, i][0] for i in range(1, n + 1)] for x in 'ab')


def missing(reply, n):
    """{letter: {reason: how many of its lines did not parse for it}}."""
    found, others = _found(reply)
    counts = {x: Counter(_reason(found[x, i], i in others) for i in range(1, n + 1)) for x in 'ab'}
    return {x: {reason: its[reason] for reason in REASONS} for x, its in counts.items()}


def normal(text):
    """The row's normal form: NFKC, lower case, letters and single spaces only."""
    text = unicodedata.normalize('NFKC', text).lower()
    return ' '.join(''.join(c for c in text if c.isalpha() or c.isspace()).split())


def is_nothing(text):
    return normal(text) in ('nothing', 'nothing notable')


def shape(reply, n):
    """The form of a smoke's reply to n sentences without its words (D-095): tags, counts, true and false."""
    number = lambda i: str(i) if 1 <= i <= 2 * n else '#'  # so that no figure of the text gets in
    entries, answers = [], defaultdict(list)
    for line, i, letter, answer in _lines(reply):
        if letter:
            entry = f'{number(i)}{letter}'
            answers[i, entry].append(answer)
            entry += '0' if _is_empty(answer) else ''
        else:
            entry = '-' if i is None else f'{number(i)}?'
        tags = [f'{int(m[1])}{m[2]}' for m in _TAG.finditer(answer if letter else line) if 1 <= int(m[1]) <= n]
        entries.append(entry + (f"[{' '.join(tags)}]" if tags else ''))
    return dict(entries=entries[:SHAPE_ENTRIES], entries_in_all=len(entries),
                doubled=[dict(line=tag, equal=len(set(map(normal, its))) == 1, nothing=[is_nothing(x) for x in its])
                         for (_, tag), its in answers.items() if len(its) > 1])


# --- sending ------------------------------------------------------------------------------------------------------

class _Reader:
    """One annotator: the lease, the card and its client."""
    def __init__(self, arm, env_file):
        self.alias, self.module, self.tokens, self.listing = ALIASES[arm], CLIENTS[arm], None, None
        self.lease = os.environ.get('GQ_LEASE', '').strip()
        if not self.lease:
            raise SystemExit('refused: a sending stage requires a gq lease')
        reader = self

        class Client(self.module.Client):
            def _open(self, url, data=None):  # keeps the prompt tokens of a reply, which ``chat`` drops
                status, raw = super()._open(url, data)
                if data:
                    reader.tokens = _prompt_tokens(raw)
                return status, raw
        self.client = Client(mt.BASE, env_file)
        if self.client.ep['gateway'] and not self.client.key:
            raise SystemExit('refused: no gateway credential')

    def ready(self):
        """Stop unless the next request may be sent (D-069, D-089)."""
        held = mr.leases(mr._gq_status())
        if held is None:
            raise SystemExit('waiting: gq status is unreadable')
        state, models = held.pop(self.lease, (None, ()))
        if state != 'granted' or self.alias not in models:
            raise SystemExit(f'refused: {self.lease} is not a granted gq lease on llm={self.alias}')
        named = set().union(*(models for _, models in held.values()))
        self.listing, seen = self.module.loaded(self.client, self.alias)
        if self.listing == 'unreadable':
            raise SystemExit('waiting: the listing is unreadable')
        card_of, card = self.module.card_of, self.module.CARD
        there = [x['model'] for x in seen['running']['running'] if card_of(x['model']) in (None, card)]
        if self.alias not in seen['models']['ids'] or self.listing != 'loaded' and self.alias in there:
            raise SystemExit('waiting: the model is not served, or neither ready nor gone')
        if any(card_of(model) is None or model in named for model in there if model != self.alias):
            raise SystemExit('waiting: card c0 holds a leased model or one that names no card')

    def listed_twice(self):
        """When ``GET /v1/models`` answered, two times two minutes apart; stops where one does not."""
        times = []
        for wait in (0, LISTING_GAP):
            if wait:
                time.sleep(wait)
            if self.module.loaded(self.client, self.alias)[1]['models'].get('ids') is None:
                raise SystemExit("waiting: the gateway's model listing does not answer; the smoke is not sent again "
                                 'yet')
            times.append(mz._now())
        return times

    def ask(self, text):
        self.tokens = None
        try:
            return self.client.chat(self.alias, text)
        except self.module.EndpointDown as e:
            code = re.fullmatch(r'http (\d+)', str(e))
            raise mr._Lost(str(e), int(code[1]) if code else None) from None


def _prompt_tokens(raw):
    try:
        got = json.loads(raw)['usage']['prompt_tokens']
    except (ValueError, KeyError, TypeError):
        return None
    return got if isinstance(got, int) else None


def _no_reply(why):
    """Whether a request was lost so that no reply came, by the decision's words: a timeout is none of these."""
    return why == 'connection' or bool(re.fullmatch(r'http 5\d\d', why)) and why != 'http 504'


class _Run:
    """The two journals under one freeze, one cap and one annotator's requests."""
    def __init__(self, out, digest, jobs):
        self.out, self.digest, self.reader, self.jobs = out, digest, None, jobs
        self.events = {name: mr._events(out, name, digest) for name in ('corpus', 'operator')}

    def of(self, name, event):
        return [e for e in self.events[name] if e['event'] == event]

    def answered(self, arm):
        return {e['job'] for e in self.of('corpus', 'outcome') if e['arm'] == arm}

    def used(self):
        """The requests sent under this freeze."""
        return sum(len(self.of(name, 'sent')) for name in self.events)

    def spent(self):
        """The attempts of the cap, those under earlier freezes included."""
        return SPENT_BEFORE + self.used()

    def write(self, name, event, **fields):
        row = dict(event=event, **fields, freeze_sha256=self.digest, at=mz._now(), lease_id=self.reader.lease,
                   listing=self.reader.listing)
        with (self.out/f'requests-{name}.jsonl').open('a', encoding='utf-8') as log:
            log.write(json.dumps(row, allow_nan=False) + '\n')
            log.flush()
            os.fsync(log.fileno())
        self.events[name].append(row)

    def send(self, name, text, about=None, **job):
        """One request; its reply, or ``mr._Lost`` once the loss is written. ``about``: more to say of the sending."""
        self.reader.ready()
        self.write(name, 'sent', **job, **about or {})  # reserves capacity even if the process dies before the reply
        try:
            return self.reader.ask(text)
        except mr._Lost as e:
            self.write(name, 'refused' if e.length else 'lost', **job, why=str(e))
            if e.length:
                raise SystemExit(f'stopped: refused for length ({e}); the planner decides') from None
            raise

    def request(self, name, text, **job):
        """One request; its reply, or the end of the command."""
        try:
            return self.send(name, text, **job)
        except mr._Lost as e:
            if job['arm'].startswith('smoke'):
                raise SystemExit(f'stopped: the smoke was lost ({e}); the planner decides') from None
            raise SystemExit(f'waiting: {e}') from None

    def ask_all(self, name, arm, jobs, prompt_of, reserve=0, **which):
        """Ask every job without an outcome; whether the cap left room for all. ``reserve``: requests kept free."""
        mine = [e for e in self.events[name] if e['arm'] == arm and all(e[k] == v for k, v in which.items())]
        done = {e['job'] for e in mine if e['event'] == 'outcome'}
        replies = defaultdict(list)
        for e in mine:
            if e['event'] == 'attempt':
                replies[e['job']].append((e['a'], e['b'], e['missing']))
        for i, job in enumerate(jobs):
            n = job.chunk[1] - job.chunk[0]
            while i not in done:
                if self.spent() + reserve >= CAP:
                    return False
                about = dict(arm=arm, **which, job=i, attempt=len(replies[i]) + 1)
                reply = self.request(name, prompt_of(i), **about)
                said = '' if reply['cut'] else reply['text'] or ''
                got = *parse(said, n), missing(said, n)
                replies[i].append(got)
                last = None not in got[0] or len(replies[i]) == mz.ATTEMPTS
                a, b, why = min(replies[i], key=lambda x: x[0].count(None)) if last else got  # the earlier of equals
                self.write(name, 'outcome' if last else 'attempt', **about, a=a, b=b, missing=why, cut=reply['cut'],
                           seconds=reply['seconds'], prompt_tokens=self.reader.tokens)
                if last:
                    done.add(i)
        return True

    def may_resend(self, name):
        """Whether a smoke was sent once and no reply came, so that it may be sent once more."""
        its = [e for e in self.events['corpus'] if e['arm'] == name]
        return [e['event'] for e in its] == ['sent', 'lost'] and _no_reply(its[1]['why'])

    def check_smokes(self):
        """Stop if a smoke was sent and neither passed nor may be sent once more, or at a refusal for length."""
        if self.of('corpus', 'refused'):
            raise SystemExit('stopped: a request was refused for length; the planner decides')
        passed = {e['arm'] for e in self.of('corpus', 'outcome') if e.get('passed')}
        if any(e['arm'].startswith('smoke_') and e['arm'] not in passed and not self.may_resend(e['arm'])
               for e in self.of('corpus', 'sent')):
            raise SystemExit('stopped: a smoke did not pass; the planner decides through a new reviewed freeze')
        return passed

    def smoke(self, arm, plan):
        name, text = f'smoke_{arm}', plan.prompt(plan.snapshot['smoke'])
        if name not in self.check_smokes():
            for other in ALIASES:
                if other != arm and self.may_resend(f'smoke_{other}'):
                    raise SystemExit(f'waiting: the lost smoke of {other} is sent once more first')
            job, again = plan.jobs[plan.snapshot['smoke']], self.may_resend(name)
            n, about = job.chunk[1] - job.chunk[0], dict(arm=name, job=0, attempt=2 if again else 1)
            listed = dict(listing_answered=self.reader.listed_twice()) if again else {}
            try:
                reply = self.send('corpus', text, listed, **about)
            except mr._Lost as e:
                if self.may_resend(name):
                    raise SystemExit(f'waiting: the smoke was lost ({e}); the same command sends it once more'
                                     ) from None
                raise SystemExit(f'stopped: the smoke was lost ({e}); the planner decides') from None
            a, b = parse(reply['text'] or '', n)
            why = missing(reply['text'] or '', n)
            words, tokens = len(text.split()), self.reader.tokens
            whole = tokens is None or tokens >= words
            passed = whole and not reply['cut'] and None not in a and not (why['b']['doubled'] or
                                                                           why['b']['another form'])
            self.write('corpus', 'outcome', **about, passed=passed, cut=reply['cut'], seconds=reply['seconds'],
                       sentences=n, a_lines=n - a.count(None), b_lines=n - b.count(None), missing=why, words=words,
                       prompt_tokens=tokens, shape=shape(reply['text'] or '', n))
            if not whole:
                raise SystemExit(f'stopped: {tokens} prompt tokens for {words} words, so the prompt was not taken '
                                 'whole; the planner decides')
            if not passed:
                raise SystemExit(f"stopped: the smoke did not pass (cut: {reply['cut']}; lines that did not parse: "
                                 f'{json.dumps(why)}); the planner decides through a new reviewed freeze')
        last = next(e for e in self.of('corpus', 'outcome') if e['arm'] == name)
        return dict(complete=True, requests=self.used()) | {k: last[k] for k in (
            'seconds', 'words', 'prompt_tokens', 'sentences', 'a_lines', 'b_lines', 'missing')}

    def annotate(self, arm, plan, documents):
        if self.check_smokes() != {f'smoke_{x}' for x in ALIASES}:
            raise SystemExit('refused: the smokes of both annotators come first')
        if arm == 'E' and len(self.answered('L')) < len(plan.jobs):
            raise SystemExit('refused: L first, and it has a job without an outcome')
        complete = self.ask_all('corpus', arm, plan.jobs, plan.prompt)
        if documents and complete:
            if self.of('operator', 'refused'):
                raise SystemExit("stopped: a request on the operator's documents was refused for length; the planner "
                                 'decides')
            reserve = sum(len(plan.jobs) - len(self.answered(x)) for x in ALIASES)
            complete = all(self.ask_all('operator', arm, d.jobs, d.prompt, reserve, document=d.sha256)
                           for d in documents)
        return dict(complete=complete, requests=self.used()) | (
            {} if complete else dict(stop='cap; the planner decides'))


def run(stage, arm=None, root=ROOT, out=OUT, record_root=preregistration.DEFAULT_ROOT, env_file=None, folder=None):
    plan, digest = _confirmed(root, out, record_root)
    if stage != 'read' and not (CODEBOOK.is_file() and ms.on_main(CODEBOOK)):
        raise SystemExit(f"refused: row MV-41's record, {CODEBOOK.name}, does not stand on main")
    with mv18._exclusive(out):
        work = _Run(out, digest, plan.jobs)
        if stage != 'read':
            work.reader = _Reader(arm, env_file)
        documents = operator_documents(folder, out) if folder else []
        if stage == 'read':
            return _read_operator(work, documents) if documents else _read(work, plan)
        return work.smoke(arm, plan) if stage == 'smoke' else work.annotate(arm, plan, documents)


# --- figures ------------------------------------------------------------------------------------------------------

def _share(part, whole):
    return part / whole if whole else None


def figures(a, b):
    """Counts of one annotator's answers to both questions on the same sentences; None is a missing answer."""
    n, some_a, some_b = len(a), [x for x in a if x is not None], [x for x in b if x is not None]
    notable = [x for x in some_b if not is_nothing(x)]
    length = lambda texts: statistics.median(len(x.split()) for x in texts) if texts else None

    def top(values):
        return _share(sum(count for _, count in Counter(values).most_common(TOP)), n)
    first = lambda texts: [(normal(x).split() or [''])[0] for x in texts]
    return dict(sentences=n, answered_a=len(some_a), answered_b=len(some_b), without_a=_share(n - len(some_a), n),
                nothing=_share(len(some_b) - len(notable), len(some_b)), nothing_or_missing=_share(n - len(notable), n),
                distinct_a=len(set(map(normal, some_a))), distinct_b=len(set(map(normal, notable))),
                median_words_a=length(some_a), median_words_b=length(notable),
                over_12_words_a=sum(len(x.split()) > 12 for x in some_a),
                over_12_words_b=sum(len(x.split()) > 12 for x in some_b),
                ten_phrases_a=top(map(normal, some_a)), ten_first_words_a=top(first(some_a)),
                ten_first_words_b=top(first(some_b)))


def decide(of):
    """The first reading whose condition holds; ``of``: each annotator's figures over every sentence."""
    over = lambda figure, bar: [arm for arm, f in of.items() if f[figure] > bar]
    unsteady, canned, silent = over('without_a', WITHOUT_A_BAR), over('ten_phrases_a', COLLAPSE_BAR), \
        over('nothing_or_missing', NOTHING_BAR)
    number, why = (1, unsteady) if unsteady else (2, canned) if canned else (3, silent)
    reading = READINGS[number - 1] + (', for a only' if number == 3 and silent else '') + (
        f" ({' and '.join(why)})" if why else '')
    return dict(number=number, reading=reading, qualifier=QUALIFIER, leads_to=LEADS_TO[number - 1])


def summarize(rows, answers):
    """``rows``: each sentence's area and whether its section is long; ``answers``: per annotator its a and its b."""
    def of(arm, chosen):
        a, b = answers[arm]
        picked = [i for i, r in enumerate(rows) if chosen(r)]
        return figures([a[i] for i in picked], [b[i] for i in picked])
    got = {arm: dict(all=of(arm, lambda r: True),
                     areas=[dict(area=x) | of(arm, lambda r: r['area'] == x)
                            for x in sorted({r['area'] for r in rows})],
                     long_sections=of(arm, lambda r: r['long']), other_sections=of(arm, lambda r: not r['long']))
           for arm in answers}
    return dict(order='the D-023 audit comes before this reading is reported', annotators=got,
                **decide({arm: x['all'] for arm, x in got.items()}))


def _collected(work, name, arm, jobs, **which):
    """The answers of one annotator to the jobs, in their order."""
    held = {e['job']: e for e in work.of(name, 'outcome')
            if e['arm'] == arm and all(e[k] == v for k, v in which.items())}
    if set(held) != set(range(len(jobs))):
        raise SystemExit('refused: a job has no outcome')
    return tuple([x for i in range(len(jobs)) for x in held[i][letter]] for letter in 'ab')


def _with_reasons(work, name, arm, figures, documents=None):
    """The figures of one annotator with why lines of its standing replies did not parse, in counts. ``documents``: the
    sha256 of those that count, where the journal is the operator's."""
    its = [e['missing'] for e in work.of(name, 'outcome')
           if e['arm'] == arm and (documents is None or e['document'] in documents)]
    why = {x: {reason: sum(e[x][reason] for e in its) for reason in REASONS} for x in 'ab'}
    n = figures['sentences']
    return dict(lines_that_did_not_parse=why, without_b=dict(
        all=_share(sum(why['b'].values()), n), by_reason={reason: _share(k, n) for reason, k in why['b'].items()}))


def _requests(work, name):
    out = {}
    for arm in ALIASES:
        log = [e for e in work.events[name] if e['arm'] == arm]
        out[arm] = dict(sent=sum(e['event'] == 'sent' for e in log),
                        replies=sum(e['event'] in ('attempt', 'outcome') for e in log),
                        jobs_without_every_a=sum(e['event'] == 'outcome' and None in e['a'] for e in log),
                        length_cuts=sum(bool(e.get('cut')) for e in log), lost=sum(e['event'] == 'lost' for e in log))
    return out


def _publish(work, name, file, result):
    if (work.out/file).exists():
        raise SystemExit(f'refused: {file} exists')
    result = dict(row='MV-40', freeze_sha256=work.digest) | result | dict(
        requests=_requests(work, name), attempts_of_the_cap=work.spent(),
        lease_ids=sorted({e['lease_id'] for e in work.events[name]}))
    mt._publish(work.out/file, result)
    return result


def _read(work, plan):
    answers = {arm: _collected(work, 'corpus', arm, plan.jobs) for arm in ALIASES}
    result = summarize(plan.rows, answers)
    for arm, its in result['annotators'].items():
        its |= _with_reasons(work, 'corpus', arm, its['all'])
    return _publish(work, 'corpus', 'results.json', result)


def _read_operator(work, documents):
    """The operator's documents apart: counts, no reading, nothing with the corpus."""
    got = {}
    for arm in ALIASES:
        each = [_collected(work, 'operator', arm, d.jobs, document=d.sha256) for d in documents]
        got[arm] = figures(*([x for answers in each for x in answers[i]] for i in (0, 1)))
        got[arm] |= _with_reasons(work, 'operator', arm, got[arm], {d.sha256 for d in documents})
    return _publish(work, 'operator', 'results-operator.json', dict(
        stratum="the operator's documents, in no figure of the corpus", documents=len(documents),
        stretches=sum(len(d.stretches) for d in documents), annotators=got))


def main(argv=None):
    parser = argparse.ArgumentParser(description='MV-40: open labels of two local models; see the module docstring.')
    stages = parser.add_subparsers(dest='stage', required=True)
    for name in ('freeze', 'smoke', 'annotate', 'read'):
        sub = stages.add_parser(name)
        if name in ('smoke', 'annotate'):
            sub.add_argument('arm', choices=tuple(ALIASES))
            sub.add_argument('--env-file', type=Path, help="the local gateway's key")
        if name in ('annotate', 'read'):
            sub.add_argument('--operator-folder', type=Path, help="the operator's documents, as Markdown")
    args = parser.parse_args(argv)
    if args.stage == 'freeze':
        snapshot = freeze()
        result = {k: snapshot[k] for k in ('population', 'words', 'first_requests', 'cap')} | {
            'freeze_sha256': mz.ec.sha256(OUT/'freeze.json')}
    else:
        result = run(args.stage, getattr(args, 'arm', None), env_file=getattr(args, 'env_file', None),
                     folder=getattr(args, 'operator_folder', None))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 2 if result.get('complete') is False else 0


if __name__ == '__main__':
    raise SystemExit(main())
