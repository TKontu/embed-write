"""MV-40: what do two models say, in their own words, that each sentence does, and what do they find notable in how it
is written (D-092 steps 1 and 2), asked by the protocol of D-098?

The rule and the prompt are frozen in row MV-40 of ``docs/todo-09-corpus.md``, "The protocol of D-098". Caller: its
own command line, unwired by design (a discovery run) until step 2 runs it::

    python -m experiments.open_labels freeze
    python -m experiments.open_labels smoke {L,D,E}
    python -m experiments.open_labels annotate {L,D,E} [--operator-folder DIR]
    python -m experiments.open_labels read [--operator-folder DIR]

``freeze`` makes no request and runs before the record is reviewed. The other stages refuse until the confirmed record
stands on ``origin/main`` as it stands here. L and E are local language models, D is DeepSeek (corpus text only,
D-019, D-094); nobody judges anything here, and no phrase or label of this row trains or scores a model (D-093 C). The
journals hold the phrases, which can quote the text: they are private, and until MV-42 is frozen only MV-41's module
and its auditor open them. ``read`` writes and prints counts and never a phrase.

**For MV-41.** Each reader has a folder of its own, ``<out>/<letter>/``, with ``requests-corpus.jsonl``: per job one
event ``outcome`` whose ``arm`` is the letter, with the lists ``a`` and ``b`` in sentence order, None where an answer
is missing. (A smoke's ``arm`` is ``smoke_<letter>``; its lists hold true for an answer and no word.) ``results.json``
names under ``readers`` each reader whose answers stand, with ``reader`` (the letter), ``alias`` and ``parts`` (``a``,
and ``b`` where its b is used), and under ``annotators`` its figures, ``missing_by_reason`` among them. A reader whose
b did not pass the smoke has only None in ``b``; what it said stands under ``b_apart`` and is used for nothing.
``number`` and ``reading`` are null where fewer than two readers are in.

Memory: section texts are read one document at a time, and the drawn discovery sections' text is held (126 sections).
A prompt repeats its whole section, so it is built when it is sent or hashed and never kept. The journals are appended
and flushed per request.

Points the row leaves open, settled here before any request:

- **The letters.** ``ALIASES`` holds the two local readers, as MV-41's module takes it; ``READERS`` holds all three.
- **What a reply says.** It is read as JSON as it stands: an object in a code fence or behind a sentence is no JSON.
  An object without a list ``answers`` gives nothing. An entry whose id was not asked is left aside and counted; the
  sentence it may have meant is then *not given*. A field that is no text, or is absent, is *empty*.
- **The beginning of a sentence.** Three words are counted as the text's, between spaces, and compared in the normal
  form, whole words only; so a figure or a dash among them counts as a word and is not compared. ``starts`` must reach
  at least as far as the sentence's own first three words do in that form. Pairs that begin alike are counted in that
  form too.
- **The reason** of a missing answer is that of the last reply in which it was asked for.
- **A refusal.** HTTP 400 with the schema drops the schema for the rest of that reader's run, and the request goes out
  again as the same try. HTTP 400 without it, or 413, is the server's answer and no loss: a try that holds nothing
  (*no JSON*). So a reader that cannot take the longest prompt is not *in*, and no outcome is left without a
  consequence.
- **A lost request** (no connection, a timeout, any other status, for D also a body without ``choices``) is sent again
  after a minute, twice at most. Each counts toward the cap. A request whose command died before the reply is one
  sent.
- **A smoke** is sent once: a finished one is shown again from the journal. It keeps no phrase. ``words`` and
  ``prompt_tokens`` stand side by side, so that the lane can show that the prompt was taken whole.
- **Lease and card** (L and E). ``gq status`` is read before every request: the lane's own lease must stand there as
  granted and name the model asked, else the stage is refused. The request may load its model over any model on card
  c0 that no lease names (D-089). It waits for a leased one, for one whose name gives no card, for its own model while
  it is neither ready nor gone, and where the status or the listing is unreadable. The lane unloads, not this module.
  D needs none of it.
- **D's money.** Every request is held at its worst before it is sent: one token per byte of the prompt and 64 beside,
  since no token is shorter than a byte, and the whole of ``max_tokens``. A reply that reports its tokens is counted
  at those; one that reports none, a lost and a refused request stay at the worst. The estimate takes two tokens a
  word in and 80 a sentence out, the planner's rough figures.
- **D's client** is a private instance of ``trial_provider`` with another model name and ``response_format``; the
  module itself, which nine records pin, is unchanged. Its key is the environment's, else ``--env-file``'s.
- **Figures.** "Nothing" is given as a share of the b that were answered and, with the missing ones, of all sentences.
  Distinct phrases are counted in reading (2)'s normal form, those of b without "nothing"; the median length is in
  words, of b without "nothing". The shares of the ten most frequent phrases and first words are of all sentences. A
  long section has over 40 mapped sentences. Areas are numbered by name.
- **Earlier draws** are read from each row's last freeze; the superseded freezes of MV-20 and MV-26 add no section.
- **The operator's documents** are off unless a folder is given: one Markdown file each. Their sentences are those the
  second version of the frame's rules keeps, without its rule on words that are rare in the corpus, and without its
  boilerplate list and hand-set bounds. Each is placed in its paragraph as the corpus's are, under the same limits and
  cuts. A document gives the first ten stretches of its own list, permuted by a fresh generator of the same seed and
  used from its end. A local reader is asked them after its corpus pass; they stand in a journal of their own under
  the file's sha256 and count toward its cap. ``read`` with the folder writes the counts of the local readers that are
  in to a file of their own, without a reading. D is never asked them.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
from importlib import import_module
from itertools import product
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
from experiments import trial_provider as tp

GATE = 'open_labels'
ROOT, OUT = mt.ROOT, mt.OUT.with_name('mv40-r313')
CODEBOOK = preregistration.DEFAULT_ROOT/'open_codebook.json'  # row MV-41's record, frozen before the first request
ALIASES = {'L': 'c0.qwen3.8-27b-hq', 'E': 'c0.gemma-26b'}  # the local readers (D-097)
PAID = 'D'
READERS = {'L': ALIASES['L'], PAID: 'deepseek-flash', 'E': ALIASES['E']}  # E only where L or D is not in
SEED, CAP = 40001, 1200  # requests a reader, everything sent counted
SPENT_BEFORE = 3  # smokes sent under earlier freezes to a model that is no reader here; recorded, not counted
MAX_TOKENS, CLOUD_TIMEOUT, RESENDS, WAIT = 4096, 300, 2, 60
PRICE = dict(input_per_million=.30, output_per_million=1.20, read_on='2026-12-14',
             page='https://api-docs.deepseek.com/quick_start/pricing', basis='peak hours, no cache hit')
TOKENS_A_WORD, TOKENS_A_SENTENCE, OVERHEAD = 2, 80, 64
CAP_FACTOR, MOST_USD = 1.5, 3.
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

Reply with one JSON object and nothing else. It has one entry per sentence in the list: "id" is the sentence's number, \
"starts" its first three words, copied, "doing" your answer to a, "notable" your answer to b.

Two examples from an assembly manual for a shelf. They show the form of a reply only, not what to look for:
1. SENTENCE: Lay the two side boards on the floor with the holes facing up.
2. SENTENCE: The bag holds the screws.
{"answers": [{"id": 1, "starts": "Lay the two", "doing": "gives the next action to take", "notable": "speaks to the \
reader directly"}, {"id": 2, "starts": "The bag holds", "doing": "points out where a part is kept", "notable": \
"nothing"}]}

{items}'''
STEMS = ('apparatus', r'orient\w*', r'descri\w*', r'explain\w*', r'explanat\w*', r'report\w*', r'support\w*',
         r'qualif\w*', r'conclu\w*', 'set-?up', 'set up', r'method\w*', r'result\w*', r'limit\w*', r'counter\w*',
         r'referenc\w*', r'hedg\w*', r'boost\w*', 'cite', 'cites', 'cited', 'citing', 'citation', 'citations',
         r'sourc\w*', r'quantif\w*', r'evaluat\w*', 'unsupported', r'overreach\w*', r'recommend\w*', r'sequenc\w*',
         r'timeline\w*', r'caus\w*', r'claim\w*', r'illustrat\w*', r'assum\w*')

WITHOUT_A_BAR, COLLAPSE_BAR, NOTHING_BAR, TOP = .10, .60, .95, 10
SMOKE_TENTHS = 9  # of the sentences of a smoke that must have a part
READINGS = ('an annotator does not answer steadily', 'the answers collapse', 'the open labels can be consolidated')
LEADS_TO = ('the planner decides, before MV-41 is run', 'the planner decides, before MV-41 is run', 'MV-41')
QUALIFIER = ('33 documents, 73 % of the sentences from sections of over 40 sentences, no expert or operator judgment')
REASONS = ('not given', 'doubled', 'wrong beginning', 'empty', 'no JSON')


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
for _client in CLIENTS.values():
    _client.MAX_TOKENS = MAX_TOKENS


@dataclass
class Plan:
    snapshot: dict
    jobs: list  # without their prompts
    prompt: object  # job number and the numbers of the sentences asked -> the prompt, built anew
    rows: list
    sentences: object = None  # job number -> its sentences as shown


@dataclass
class Document:
    """One of the operator's documents."""
    sha256: str
    stretches: list
    jobs: list
    prompt: object
    sentences: object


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

def prompt(view, chunk, ids=None):
    """The row's prompt over MV-20's display of the section and of the sentences asked; ``ids``: only these of them,
    each under its own number."""
    before, after = mz.PROMPT_MOVE.replace('{inventory}', '').split('{items}')
    shown = mt._prompt(view, chunk, '', 'L')
    *lines, end = shown[len(before):len(shown) - len(after)].split('\n')
    if ids is not None:
        n = chunk[1] - chunk[0]
        lines[-n:] = [lines[i - 1 - n] for i in ids]
    return PROMPT.replace('{items}', '\n'.join([*lines, end]))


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

def normal(text):
    """The row's normal form: NFKC, lower case, letters and single spaces only."""
    text = unicodedata.normalize('NFKC', text).lower()
    return ' '.join(''.join(c for c in text if c.isalpha() or c.isspace()).split())


def _beginning(sentence):
    return normal(' '.join(sentence.split()[:3]))


def beginnings(jobs):
    """``jobs``: the sentences of each. How many pairs of one job begin with the same three words, and how many
    sentences are not checked since those hold no letter."""
    each = [Counter(map(_beginning, texts)) for texts in jobs]
    return dict(pairs_alike=sum(math.comb(n, 2) for its in each for words, n in its.items() if words),
                not_checked=sum(its[''] for its in each))


def usd(tokens_in, tokens_out):
    return (tokens_in * PRICE['input_per_million'] + tokens_out * PRICE['output_per_million']) / 10 ** 6


def estimate(words, sentences):
    """D's tokens and cost for prompts of so many words that ask so many sentences, and its cap (D-094)."""
    tokens = words * TOKENS_A_WORD, sentences * TOKENS_A_SENTENCE
    return dict(tokens_in=tokens[0], tokens_out=tokens[1], usd=usd(*tokens),
                cap_usd=min(MOST_USD, CAP_FACTOR * usd(*tokens)))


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
             'moves_zones', 'trial_provider', 'zone_reader_local')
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

    def prompt_of(i, ids=None):
        return prompt(views[jobs[i].section], jobs[i].chunk, ids)

    def sentences_of(i):
        return mt._frame(views[jobs[i].section])[slice(*jobs[i].chunk)]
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
        first_requests=dict.fromkeys(READERS, len(jobs)), smoke=longest,
        prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest(),
        prompts_sha256={name: mt._digest(mt.Job(None, None, prompt_of(i)) for i in chosen)
                        for name, chosen in (('smoke', [longest]), ('annotate', range(len(jobs))))},
        words=dict(as_sent=sum(lengths), longest=lengths[longest]),
        local={arm: dict(base=mt.BASE, alias=alias, timeout=local.TIMEOUT, max_tokens=MAX_TOKENS, temperature=0,
                         presence_penalty=local.PRESENCE_PENALTY) for arm, alias in ALIASES.items()},
        cloud={PAID: _cloud_settings()}, price=PRICE,
        estimate=estimate(sum(lengths) + lengths[longest],
                          sum(job.chunk[1] - job.chunk[0] for job in [*jobs, jobs[longest]])),
        beginnings=beginnings(map(sentences_of, range(len(jobs)))), what_follows=outcomes(),
        attempts=mz.ATTEMPTS, cap=CAP, attempts_under_earlier_freezes=SPENT_BEFORE, seed=SEED, targets=TARGETS,
        operator_stretches=OPERATOR_STRETCHES,
        bars=dict(without_a=WITHOUT_A_BAR, collapse=COLLAPSE_BAR, nothing=NOTHING_BAR, top=TOP,
                  smoke=SMOKE_TENTHS / 10))
    return Plan(snapshot, jobs, prompt_of, rows, sentences_of)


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
                               lambda i, ids=None, jobs=jobs, views=views: prompt(views[jobs[i].section], jobs[i].chunk,
                                                                                  ids),
                               lambda i, jobs=jobs, views=views: mt._frame(
                                   views[jobs[i].section])[slice(*jobs[i].chunk)])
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

def schema(ids):
    """The JSON schema of a reply to these sentences: their ids in their order, and the four fields."""
    text, fields = dict(type='string'), ('id', 'starts', 'doing', 'notable')
    entries = [dict(type='object', properties=dict(id=dict(type='integer', const=i), starts=text, doing=text,
                                                   notable=text), required=list(fields), additionalProperties=False)
               for i in ids]
    answers = dict(type='array', prefixItems=entries, minItems=len(entries), maxItems=len(entries))
    return dict(type='json_schema', json_schema=dict(name='answers', strict=True, schema=dict(
        type='object', properties=dict(answers=answers), required=['answers'], additionalProperties=False)))


def _begins(starts, sentence):
    """Whether ``starts`` is the beginning of the sentence, by the row's rule."""
    need = _beginning(sentence).split()
    if not need:
        return True
    if not isinstance(starts, str) or len(starts.split()) < min(3, len(sentence.split())):
        return False
    got = normal(starts).split()
    return len(got) >= len(need) and got == normal(sentence).split()[:len(got)]


def parse(reply, sentences):
    """``sentences``: {number asked: its text}. (the answers that count, why the others do not, both as {letter:
    {number: ...}}, and how many entries name no number asked)."""
    held, entries, others = None, defaultdict(list), 0
    if not reply['cut']:
        try:
            held = json.loads(reply['text'] or '')
        except (ValueError, RecursionError):
            pass
    its = held.get('answers') if isinstance(held, dict) else None
    number = {str(i): i for i in sentences}
    for entry in its if isinstance(its, list) else ():
        i = entry.get('id') if isinstance(entry, dict) else None
        i = number.get(i) if isinstance(i, str) else i if type(i) in (int, float) and i in sentences else None
        if i is None:
            others += 1
        else:
            entries[i].append(entry)
    got, why = dict(a={}, b={}), dict(a={}, b={})
    for i, text in sentences.items():
        its = entries[i]
        reason = ('no JSON' if not isinstance(held, dict) else 'not given' if not its else
                  'doubled' if len(its) > 1 else None if _begins(its[0].get('starts'), text) else 'wrong beginning')
        for letter, field in (('a', 'doing'), ('b', 'notable')):
            answer = None if reason else its[0].get(field)
            if isinstance(answer, str) and any(c.isalnum() for c in answer):
                got[letter][i] = answer.strip()
            else:
                why[letter][i] = reason or 'empty'
    return got, why, others


def is_nothing(text):
    return normal(text) in ('nothing', 'nothing notable')


# --- the readers --------------------------------------------------------------------------------------------------

class _Reader:
    """One annotator: the lease, the card and its client."""
    def __init__(self, arm, env_file):
        self.alias, self.module, self.listing = ALIASES[arm], CLIENTS[arm], None
        self.tokens = self.completion = self.form = None
        self.lease = os.environ.get('GQ_LEASE', '').strip()
        if not self.lease:
            raise SystemExit('refused: a sending stage requires a gq lease')
        reader = self

        class Client(self.module.Client):
            def _open(self, url, data=None):  # sends the form, and keeps the tokens of a reply, which ``chat`` drops
                if data and reader.form:
                    data = json.dumps(json.loads(data) | dict(response_format=reader.form)).encode()
                status, raw = super()._open(url, data)
                if data:
                    reader.tokens, reader.completion = _usage(_loads(raw))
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

    def ask(self, text, form=None):
        """The reply; ``form``: the ``response_format`` to send with it."""
        self.tokens, self.completion, self.form = None, None, form
        try:
            return self.client.chat(self.alias, text)
        except self.module.EndpointDown as e:
            code = re.fullmatch(r'http (\d+)', str(e))
            raise mr._Lost(str(e), int(code[1]) if code else None) from None


def _usage(body):
    """(prompt tokens, completion tokens) that the body of a reply reports, each None where it does not."""
    usage = tp.reply_meta(None, body.get('usage') if isinstance(body, dict) else None)
    return usage['prompt_tokens'], usage['completion_tokens']


def _loads(raw):
    try:
        return json.loads(raw)
    except ValueError:
        return None


class _Json:
    """``json`` for D's client; keeps the last body it read."""
    dumps, body = staticmethod(json.dumps), None

    @classmethod
    def loads(cls, raw):
        cls.body = json.loads(raw)
        return cls.body


_trial = budget._private_module(tp)
_trial.TrialProviderError, _trial.json = tp.TrialProviderError, _Json
_trial.PROVIDERS['deepseek'] = (*tp.PROVIDERS['deepseek'][:2], READERS[PAID], tp.PROVIDERS['deepseek'][3])
_trial._REASONING_OFF['deepseek']['response_format'] = dict(type='json_object')


def _cloud_settings():
    return dict(base=_trial.PROVIDERS['deepseek'][1], model=READERS[PAID], timeout=CLOUD_TIMEOUT, max_tokens=MAX_TOKENS,
                temperature=0, **_trial._REASONING_OFF['deepseek'])


class _Cloud(mr._Cloud):
    """D through MV-27's transport: no lease, no card."""
    lease = listing = None

    def __init__(self, env_file=None):
        super().__init__()
        _trial._ENV_FILE = env_file or tp._ENV_FILE
        try:
            self.models['deepseek'] = _trial.cloud_model('deepseek', timeout=CLOUD_TIMEOUT, max_tokens=MAX_TOKENS)
        except tp.TrialProviderError as e:  # its text names no value
            raise SystemExit(f'refused: credential: {e}') from None

    def ready(self):
        pass

    def ask(self, text, form=None):
        _Json.body = self.tokens = self.completion = None
        reply = super().ask(PAID, text)
        self.tokens, self.completion = _usage(_Json.body)
        return reply | dict(model=_Json.body.get('model') if isinstance(_Json.body, dict) else None)


# --- what follows a smoke -----------------------------------------------------------------------------------------

def passed(a, b):
    """The parts of a smoke that pass, '' where the reader is not in."""
    need = math.ceil(SMOKE_TENTHS * len(a) / 10)
    has_a, has_b = (len(x) - x.count(None) >= need for x in (a, b))
    return ('ab' if has_b else 'a') if has_a else ''


def calls_e(parts):
    """Whether E may be asked; ``parts``: each reader's parts that passed, None before its smoke ended."""
    return '' in (parts['L'], parts[PAID])


def follow(parts):
    """The row's "What follows": the readers of the result, and those whose b is used."""
    for arm in ('L', PAID, *('E' if calls_e(parts) else '')):
        if parts[arm] is None:
            raise SystemExit(f'refused: the smoke of {arm} comes first')
    its = [arm for arm in ('L', PAID, *('E' if calls_e(parts) else '')) if parts[arm]]
    return its, [arm for arm in its if parts[arm] == 'ab']


def outcomes():
    """Every outcome of the smokes with its one consequence, for the freeze."""
    out, says = {}, {'ab': 'a and b', 'a': 'a only', '': 'not in', None: 'not asked'}
    for l, d, e in product(('ab', 'a', ''), ('ab', 'a', ''), ('ab', 'a', '', None)):
        parts = {'L': l, PAID: d, 'E': e}
        if (e is None) != calls_e(parts):
            its, with_b = follow(parts)
            out[', '.join(f'{arm}: {says[x]}' for arm, x in parts.items())] = dict(
                readers=its, b_from=with_b, gives=('nothing runs; the planner decides',
                                                   'its pass and counts, no reading; the planner decides',
                                                   'both passes and a reading')[len(its)])
    return out


# --- sending ------------------------------------------------------------------------------------------------------

class _Capped(Exception):
    """A cap leaves no room for the next request."""


class _Run:
    """The journals under one freeze in one folder, and one reader's requests. MV-41's module builds on it."""
    def __init__(self, out, digest, reader=None):
        self.out, self.digest, self.reader = out, digest, reader
        self.events = {name: mr._events(out, name, digest) for name in ('corpus', 'operator')}

    def of(self, name, event):
        return [e for e in self.events[name] if e['event'] == event]

    def used(self):
        """The requests sent under this freeze."""
        return sum(len(self.of(name, 'sent')) for name in self.events)

    def write(self, name, event, **fields):
        row = dict(event=event, **fields, freeze_sha256=self.digest, at=mz._now(), lease_id=self.reader.lease,
                   listing=self.reader.listing)
        with (self.out/f'requests-{name}.jsonl').open('ab', buffering=0) as log:  # a line at once: others read it
            log.write((json.dumps(row, allow_nan=False) + '\n').encode())
            os.fsync(log.fileno())
        self.events[name].append(row)

    def request(self, name, text, **job):
        """One request; its reply, or the end of the command. For MV-41's module: this row sends by ``_Labels.send``."""
        self.reader.ready()
        self.write(name, 'sent', **job)  # reserves capacity even if the process dies before the reply
        try:
            return self.reader.ask(text)
        except mr._Lost as e:
            self.write(name, 'refused' if e.length else 'lost', **job, why=str(e))
            if e.length:
                raise SystemExit(f'stopped: refused for length ({e}); the planner decides') from None
            if job['arm'].startswith('smoke'):
                raise SystemExit(f'stopped: the smoke was lost ({e}); the planner decides') from None
            raise SystemExit(f'waiting: {e}') from None


class _Labels(_Run):
    """One reader of this row, in its own folder."""
    def __init__(self, out, digest, arm, reader=None, cap_usd=None):
        super().__init__(out/arm, digest, reader)
        self.arm, self.cap_usd = arm, cap_usd

    def without_schema(self):
        return any(self.of(name, 'schema refused') for name in self.events)

    def parts(self):
        """The parts that passed this reader's smoke, None before it ended."""
        done = [e for e in self.of('corpus', 'outcome') if e['arm'] == f'smoke_{self.arm}']
        return passed(done[0]['a'], done[0]['b']) if done else None

    def cost(self, worst=None, charged=None):
        """D's spend with one more request at its ``worst``, or with the last one at what its reply ``charged``."""
        each = []
        for e in (e for its in self.events.values() for e in its):
            if 'worst' in e:
                each.append(e['worst'])
            elif 'charged' in e:
                each[-1] = e['charged']
        if worst:
            each.append(worst)
        if charged:
            each[-1] = charged
        return usd(*map(sum, zip((0, 0), *each)))

    def send(self, name, text, ids, **about):
        """One request, sent until it is answered; a refusal is an answer that holds nothing."""
        lost = 0
        while True:
            if self.used() >= CAP:
                raise _Capped(f'{CAP} requests')
            more, form = {}, None
            if self.arm == PAID:
                worst = [len(text.encode()) + OVERHEAD, MAX_TOKENS]
                more = dict(worst=worst, cost_usd=self.cost(worst))
                if more['cost_usd'] > self.cap_usd:
                    raise _Capped(f'{self.cap_usd:.2f} USD')
            elif not self.without_schema():
                form = schema(ids)
            self.reader.ready()
            self.write(name, 'sent', **about, asked=len(ids), schema=form is not None, **more)  # before the request
            try:
                return self.reader.ask(text, form)
            except mr._Lost as e:
                if form and str(e) == 'http 400':
                    self.write(name, 'schema refused', **about)
                    continue
                self.write(name, 'refused' if e.length else 'lost', **about, why=str(e))
                if e.length:
                    return dict(text='', cut=False, seconds=None, model=None)
                if lost == RESENDS:
                    raise SystemExit(f'waiting: {e}') from None
            lost += 1
            time.sleep(WAIT)

    def job(self, name, arm, i, source, parts='ab', **which):
        """Ask one job, then again by number what it lacks of ``parts``, three tries in all; its outcome event."""
        about = dict(arm=arm, **which, job=i)
        mine = [e for e in self.events[name] if all(e[k] == v for k, v in about.items())]
        if done := [e for e in mine if e['event'] == 'outcome']:
            return done[0]
        sentences = dict(enumerate(source.sentences(i), 1))
        tries = [e for e in mine if e['event'] == 'attempt']
        blank = dict.fromkeys('ab', [None] * len(sentences)) | dict(reasons=dict(a={}, b={}))
        while True:
            held = tries[-1] if tries else blank
            ids = [k for k in sentences if any(held[x][k - 1] is None for x in parts)]
            say = about | dict(attempt=len(tries) + 1)
            reply = self.send(name, source.prompt(i, ids), ids, **say)
            got, why, others = parse(reply, {k: sentences[k] for k in ids})
            if arm != self.arm:  # a smoke keeps no phrase
                got = {x: dict.fromkeys(its, True) for x, its in got.items()}
            now = {x: [got[x].get(k) if old is None else old for k, old in enumerate(held[x], 1)] for x in 'ab'}
            reasons = {x: {str(k): why[x].get(k) or held['reasons'][x][str(k)]
                           for k, answer in enumerate(now[x], 1) if answer is None} for x in 'ab'}
            tries.append(now | dict(reasons=reasons))
            last = len(tries) == mz.ATTEMPTS or not any(None in now[x] for x in parts)
            if last and parts == 'a':
                now |= dict(b=[None] * len(sentences), b_apart=now['b'])
            self.write(name, 'outcome' if last else 'attempt', **say, **now, reasons=reasons, missing=_counted(reasons),
                       ids_not_asked=others, from_two_replies=_from_two(tries), cut=reply['cut'],
                       seconds=reply['seconds'], model=reply['model'], prompt_tokens=self.reader.tokens,
                       completion_tokens=self.reader.completion, **self.charge(name))
            if last:
                return self.events[name][-1]

    def charge(self, name):
        if self.arm != PAID:
            return {}
        worst = next(e['worst'] for e in reversed(self.events[name]) if 'worst' in e)
        charged = [w if t is None else t for t, w in zip((self.reader.tokens, self.reader.completion), worst)]
        return dict(charged=charged, cost_usd=self.cost(charged=charged))

    def smoke(self, plan):
        i = plan.snapshot['smoke']
        got = self.job('corpus', f'smoke_{self.arm}', i, plan)
        n, parts = len(got['a']), self.parts()
        return dict(complete=True, reader=self.arm, is_in=bool(parts), parts=list(parts), sentences=n,
                    given={x: n - got[x].count(None) for x in 'ab'}, words=len(plan.prompt(i).split())) | {
            k: got[k] for k in ('missing', 'attempt', 'model')} | self.so_far() | dict(
            replies=[{k: e[k] for k in ('prompt_tokens', 'completion_tokens', 'seconds', 'cut')}
                     for e in self.events['corpus'] if e['arm'] == got['arm'] and 'completion_tokens' in e])

    def annotate(self, plan, documents):
        parts = self.parts()
        if not parts:
            raise SystemExit(f'refused: the smoke of {self.arm} comes first' if parts is None else
                             f'refused: {self.arm} is not in, so its pass does not run')
        for i in range(len(plan.jobs)):
            self.job('corpus', self.arm, i, plan, parts)
        for document in documents:
            for i in range(len(document.jobs)):
                self.job('operator', self.arm, i, document, parts, document=document.sha256)
        return dict(complete=True) | self.so_far()

    def so_far(self):
        return dict(requests=self.used()) | (dict(cost_usd=self.cost(), cap_usd=self.cap_usd) if self.arm == PAID else
                                             dict(without_schema=self.without_schema()))


def _counted(reasons):
    return {x: dict.fromkeys(REASONS, 0) | Counter(its.values()) for x, its in reasons.items()}


def _from_two(tries):
    """How many sentences have their two answers from two replies."""
    first = lambda x, k: next((t for t, its in enumerate(tries) if its[x][k] is not None), None)
    return sum(None not in (pair := (first('a', k), first('b', k))) and pair[0] != pair[1]
               for k in range(len(tries[0]['a'])))


def run(stage, arm=None, root=ROOT, out=OUT, record_root=preregistration.DEFAULT_ROOT, env_file=None, folder=None):
    if arm == PAID and folder:
        raise SystemExit("refused: the operator's documents go to a local reader only")
    plan, digest = _confirmed(root, out, record_root)
    cap_usd = plan.snapshot['estimate']['cap_usd']
    if stage == 'read':
        works = {x: _Labels(out, digest, x, cap_usd=cap_usd) for x in READERS}
        return _read_operator(works, operator_documents(folder, out)) if folder else _read(works, plan)
    if not (CODEBOOK.is_file() and ms.on_main(CODEBOOK)):
        raise SystemExit(f"refused: row MV-41's record, {CODEBOOK.name}, does not stand on main")
    if arm == 'E' and not calls_e({x: _Labels(out, digest, x).parts() for x in READERS}):
        raise SystemExit('refused: E is asked only after a finished smoke left L or D not in')
    (out/arm).mkdir(mode=0o700, exist_ok=True)
    with mv18._exclusive(out/arm):
        work = _Labels(out, digest, arm, _Cloud(env_file) if arm == PAID else _Reader(arm, env_file), cap_usd)
        documents = operator_documents(folder, out) if folder else []
        try:
            return work.smoke(plan) if stage == 'smoke' else work.annotate(plan, documents)
        except _Capped as e:
            return dict(complete=False, stop=f'cap of {e}; the planner decides') | work.so_far()


# --- figures ------------------------------------------------------------------------------------------------------

def _share(part, whole):
    return part / whole if whole else None


def figures(a, b):
    """Counts of one annotator's answers on the same sentences; None is a missing answer. ``b`` None: a alone."""
    n, some_a = len(a), [x for x in a if x is not None]
    length = lambda texts: statistics.median(len(x.split()) for x in texts) if texts else None

    def top(values):
        return _share(sum(count for _, count in Counter(values).most_common(TOP)), n)
    first = lambda texts: [(normal(x).split() or [''])[0] for x in texts]
    got = dict(sentences=n, answered_a=len(some_a), without_a=_share(n - len(some_a), n),
               distinct_a=len(set(map(normal, some_a))), median_words_a=length(some_a),
               over_12_words_a=sum(len(x.split()) > 12 for x in some_a), ten_phrases_a=top(map(normal, some_a)),
               ten_first_words_a=top(first(some_a)))
    if b is None:
        return got
    some_b = [x for x in b if x is not None]
    notable = [x for x in some_b if not is_nothing(x)]
    return got | dict(answered_b=len(some_b), without_b=_share(n - len(some_b), n),
                      nothing=_share(len(some_b) - len(notable), len(some_b)),
                      nothing_or_missing=_share(n - len(notable), n), distinct_b=len(set(map(normal, notable))),
                      median_words_b=length(notable), over_12_words_b=sum(len(x.split()) > 12 for x in some_b),
                      ten_first_words_b=top(first(some_b)))


def qualifier(names):
    """The row's words on every reading, for these readers."""
    local = sum(arm != PAID for arm in names)
    return ' and '.join(['two local language models'] if local == 2 else
                        ['one local language model'] * local + ['one cloud language model'] * (PAID in names)
                        ) + ', ' + QUALIFIER


def decide(of):
    """The first reading whose condition holds; ``of``: each reader's figures over every sentence, those of b only where
    its b is used. Under two readers there is none."""
    if len(of) < 2:
        return dict(number=None, reading=None, leads_to='the planner decides')
    over = lambda figure, bar: [arm for arm, f in of.items() if f.get(figure, 0) > bar]
    unsteady, canned, silent = over('without_a', WITHOUT_A_BAR), over('ten_phrases_a', COLLAPSE_BAR), \
        over('nothing_or_missing', NOTHING_BAR)
    with_b = sum('answered_b' in f for f in of.values())
    number, why = (1, unsteady) if unsteady else (2, canned) if canned else (3, silent)
    reading = READINGS[number - 1] + (', for a only' if number == 3 and silent or not with_b else '') + (
        f" ({' and '.join(why)})" if why else '') + (', b from one reader' if with_b == 1 else '')
    return dict(number=number, reading=reading, leads_to=LEADS_TO[number - 1])


def summarize(rows, answers):
    """``rows``: each sentence's area and whether its section is long; ``answers``: per reader its a and its b, or None
    where its b is not used."""
    def of(arm, chosen):
        a, b = answers[arm]
        picked = [i for i, r in enumerate(rows) if chosen(r)]
        return figures([a[i] for i in picked], b and [b[i] for i in picked])
    got = {arm: dict(all=of(arm, lambda r: True),
                     areas=[dict(area=x) | of(arm, lambda r: r['area'] == x)
                            for x in sorted({r['area'] for r in rows})],
                     long_sections=of(arm, lambda r: r['long']), other_sections=of(arm, lambda r: not r['long']))
           for arm in answers}
    return dict(order='the D-023 audit comes before this reading is reported', annotators=got,
                qualifier=qualifier(answers) if answers else None, **decide({arm: x['all'] for arm, x in got.items()}))


def _collected(work, name, arm, jobs, **which):
    """The answers of one annotator to the jobs, in their order."""
    held = {e['job']: e for e in work.of(name, 'outcome')
            if e['arm'] == arm and all(e[k] == v for k, v in which.items())}
    if set(held) != set(range(len(jobs))):
        raise SystemExit('refused: a job has no outcome')
    return tuple([x for i in range(len(jobs)) for x in held[i][letter]] for letter in 'ab')


def _with_reasons(work, name, parts, documents=None):
    """Why answers of one reader are missing, in counts, and how many sentences have theirs from two replies.
    ``documents``: the sha256 of those that count, where the journal is the operator's."""
    its = [e for e in work.of(name, 'outcome')
           if e['arm'] == work.arm and (documents is None or e['document'] in documents)]
    return dict(missing_by_reason={x: {reason: sum(e['missing'][x][reason] for e in its) for reason in REASONS}
                                   for x in parts},
                from_two_replies=sum(e['from_two_replies'] for e in its) if parts == 'ab' else None)


def _requests(work, name):
    log = work.events[name]
    said = [e for e in log if e['event'] in ('attempt', 'outcome')]
    return dict(sent=len(work.of(name, 'sent')), tries=len(said), lost=len(work.of(name, 'lost')),
                refused=len(work.of(name, 'refused')), cut=sum(e['cut'] for e in said),
                ids_not_asked=sum(e['ids_not_asked'] for e in said), models=sorted({str(e['model']) for e in said}),
                prompt_tokens=sum(e['prompt_tokens'] or 0 for e in said),
                completion_tokens=sum(e['completion_tokens'] or 0 for e in said),
                replies_without_tokens=sum(None in (e['prompt_tokens'], e['completion_tokens']) for e in said)
                ) | work.so_far()


def _publish(works, name, file, names, held):
    out = works['L'].out.parent
    if (out/file).exists():
        raise SystemExit(f'refused: {file} exists')
    result = dict(row='MV-40', freeze_sha256=works['L'].digest,
                  readers=[dict(reader=x, alias=READERS[x], parts=list(works[x].parts())) for x in names])
    result |= held | dict(
        requests={x: _requests(work, name) for x, work in works.items() if work.events[name]},
        lease_ids=sorted({e['lease_id'] for work in works.values() for e in work.events[name] if e['lease_id']}))
    mt._publish(out/file, result)
    return result


def _read(works, plan):
    names, with_b = follow({x: work.parts() for x, work in works.items()})
    answers = {}
    for x in names:
        a, b = _collected(works[x], 'corpus', x, plan.jobs)
        answers[x] = a, b if x in with_b else None
    result = summarize(plan.rows, answers)
    for x, its in result['annotators'].items():
        its |= _with_reasons(works[x], 'corpus', works[x].parts())
    return _publish(works, 'corpus', 'results.json', names, result)


def _read_operator(works, documents):
    """The operator's documents apart: counts, no reading, nothing with the corpus."""
    names, with_b = follow({x: work.parts() for x, work in works.items()})
    got, names = {}, [x for x in names if x != PAID]
    if not names:
        raise SystemExit('refused: no local reader is in')
    for x in names:
        each = [_collected(works[x], 'operator', x, d.jobs, document=d.sha256) for d in documents]
        a, b = ([y for answers in each for y in answers[i]] for i in (0, 1))
        got[x] = figures(a, b if x in with_b else None) | _with_reasons(
            works[x], 'operator', works[x].parts(), {d.sha256 for d in documents})
    return _publish(works, 'operator', 'results-operator.json', names, dict(
        stratum="the operator's documents, in no figure of the corpus", documents=len(documents),
        stretches=sum(len(d.stretches) for d in documents), annotators=got))


def main(argv=None):
    parser = argparse.ArgumentParser(description='MV-40: open labels of two models; see the module docstring.')
    stages = parser.add_subparsers(dest='stage', required=True)
    for name in ('freeze', 'smoke', 'annotate', 'read'):
        sub = stages.add_parser(name)
        if name in ('smoke', 'annotate'):
            sub.add_argument('arm', choices=tuple(READERS))
            sub.add_argument('--env-file', type=Path, help="the file with the reader's key")
        if name in ('annotate', 'read'):
            sub.add_argument('--operator-folder', type=Path, help="the operator's documents, as Markdown")
    args = parser.parse_args(argv)
    if args.stage == 'freeze':
        snapshot = freeze()
        result = {k: snapshot[k] for k in ('population', 'words', 'first_requests', 'estimate', 'beginnings',
                                           'cap')} | {
            'freeze_sha256': mz.ec.sha256(OUT/'freeze.json')}
    else:
        result = run(args.stage, getattr(args, 'arm', None), env_file=getattr(args, 'env_file', None),
                     folder=getattr(args, 'operator_folder', None))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 2 if result.get('complete') is False else 0


if __name__ == '__main__':
    raise SystemExit(main())
