"""MV-42: which of MV-41's candidate roles and marks do two cloud readers use alike on documents nobody has
read for this?

The rule stands in row MV-42 of ``docs/todo-09-corpus.md``, a draft until it is frozen. Caller: its own command line,
unwired by design (a discovery run) until the row's step 2 runs it::

    python -m experiments.candidate_test freeze --given FILE --baselines FILE
    python -m experiments.candidate_test candidates
    python -m experiments.candidate_test baselines map --file FILE       # which class for which candidate, no label yet
    python -m experiments.candidate_test smoke {M,D}
    python -m experiments.candidate_test label {M,D} [--set 2]
    python -m experiments.candidate_test revise {briefs,same,settle}     # the sessions' replies are files beside them
    python -m experiments.candidate_test baselines run --models DIR      # under a cpu lease, offline
    python -m experiments.candidate_test read
    python -m experiments.candidate_test marks {briefs,crosswalk,ask,score} [--reader {M,D}] [--file ANSWERS]

``freeze`` comes after MV-41's seal and before its step F, so it knows no candidate; ``candidates`` takes the list that
step F sends on. Both send nothing. Every other stage refuses until the confirmed record stands on ``origin/main`` as it
stands here and the list's hash stands in a file under ``docs/`` there; set 2 also waits for the revisions' hash. M and
D are cloud language models and so are the sessions: nobody judges here but MV-33's marker, and only in ``marks``.

What the row leaves to the freeze comes in as files, each stored in the freeze with its hash. ``--given`` holds
``codebook_sha256``, ``sealed_entries``, ``price`` (``input_per_million``, ``output_per_million``, ``page``,
``read_on``: the day of the freeze) and ``tokens_per_byte`` (``value``, ``basis``). ``--baselines`` is the list of at most
six ready models, each with the fields of ``BASELINE``. The token bound and the cap are counted from them and the text.

The journals, briefs, replies, list and results are private: they hold text and names. No stage prints a candidate's
name, a document or text; candidates are printed by their number in the asking order.

Memory: the text of the sections of both sets is held (about 110 sections), at most 2,502 sentences, 24 candidates and
two readers; a prompt is built when it is sent or counted. Each reader has a journal and a lock of its own, so both can
run at once; the journal is appended and flushed per request, and no job with an outcome is sent again.

Readings of the draft where it leaves a point open, each the closest to its words that I found. The points that the
planner settled in part 258 stand in the row and are not repeated. The first five came with parts 258 and 259:

- **The rule on examples** is decided from the list that goes on and from MV-41's verdicts alone, so it stays left out
  on set 2 and in the person check where *illustrate* came out too rare on set 1. A discovered role that only bears
  the name is neither "itself" nor judged the same, and the rule then stays.
- **A lost smoke** (259) ends the command with ``waiting:``, and the same command sends it once more. Lost again,
  whatever the loss, that reader and task is sent no more and the planner decides; the reader's other smoke goes on in
  the same call. Sent once more: connection refused or broken, an HTTP 5xx other than 504, a body that is not JSON, a
  JSON body without an answer. Every other loss stops as before: a timeout, HTTP 504, any other status, a failure of no
  known kind. No listing wait applies; these readers have none.
- **The 1.35 and a smoke.** The 1.35 does not hold a smoke back; a smoke is sent at most twice per reader and task;
  each smoke sent, the resent ones too, counts in the 1.35 for the later stages and toward the money.
- **A revision or sameness reply** is kept by its hash when it is first read, in a file beside it, and one that was
  replaced is refused. So a sameness reply without one sound line is mended once, in a file of its own,
  ``.reply-2.txt``; unsound twice, nobody said "same" and the revision is dropped. The crosswalk's are mended in place.
- **The record** carries the module's own texts as frozen, under ``texts``: ``revise``, ``crosswalk``, ``neighbours``.
- **A job** is answered whole or not at all: after three replies with a missing or unknown line every sentence of the
  request is unanswered, as in every earlier row of M and D. A numbered line outside the items spoils a reply (MV-38).
- **A lost request** ends the command with ``waiting:`` and the next call sends it again. A body that carries an
  answer and names no model, or names it with an empty string, is read and stops the row.
- **Money.** Before each request to D its worst case, the bound of its text and a reply of full length, is added to what
  was spent. A reply counts at the provider's tokens, one without them and a lost request at the worst case. A count
  over the bound stops the row, since the bound is then none. M's tokens are logged and have no cap.
- **The bound** is ``tokens_per_byte`` times the UTF-8 bytes, and 64 a request for what the provider adds. A revision's
  words are taken at the bytes a word has in the longest sealed or listed wording. Replies are bounded as whole replies
  with the longest name. First requests only: later attempts are what the factor 1.5 is for.
- **The model field** is compared with the reader's first, smokes included.
- **No share** means none or 0 in step F's pass. "The loop manager's five" and D-090's nine are known by list 1. The
  entry *describe* of list 1 is the last role also where it has a share; a discovered entry of that name is not.
- **Doubled names** skip a number that would double another name.
- **Split sentences of a mark** are those with a yes and a no; *unsure* is no side.
- **A baseline** is a sentence classifier in ONNX with a ``tokenizer.json``; any other form needs an adapter before the
  freeze. It sees the sentence alone. Its class is the most probable one, or the one at or over its threshold.
- **What a reading says of the codebook** stands in the freeze: that D, where it was a reader of MV-41, helped to find the
  categories, and of the roles that they come from one order of the groups. ``shares_in_mv41`` and ``only_d_in_mv41``
  stand beside each candidate that is an entry of MV-41, from the sealed codebook, and decide nothing.
- **MV-33 is read** when its record ``docs/discovery/move-gold-r313.md`` stands on main.
- **The long sections** of "beside" have over 40 mapped sentences; documents are given by their number in id order.
"""
import argparse
from collections import Counter, defaultdict
import contextlib
from dataclasses import dataclass
import datetime
from fractions import Fraction
import hashlib
from importlib import import_module
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re

import numpy as np

from experiments import epistemic_probe_vs_direction as ep45
from experiments import epistemic_stats as es
from experiments import move_categories as mc
from experiments import move_reports as mr
from experiments import move_segments as ms
from experiments import move_windows as mw
from experiments import moves_inventory as mi
from experiments import moves_reader_budget as budget
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import open_labels as ol
from experiments import preregistration
from experiments import trial_provider as tp
from service import candidates as onnx
from service import review_placement as rp
from service.review_moves_gold import NONE, PAGE

GATE = 'candidate_test'
REPO = Path(__file__).resolve().parents[1]
ROOT, SOURCE, OUT = ol.ROOT, ol.OUT, ol.OUT.with_name('mv42-r313')
MV33, MV33_RECORD = ol.OUT.with_name('mv33-r313'), REPO/'docs/discovery/move-gold-r313.md'
READERS = {'M': 'minimax', 'D': 'deepseek'}
PAID = 'D'  # the reader whose spend D-094 caps
ALIASES = {'M': tp.PROVIDERS['minimax'][2], PAID: ol.READERS[ol.PAID]}  # D as MV-40 asked it

TARGETS = (1500, 2500)  # sentences at which set 1 ends, and both together
COUNTS = {1: dict(stretches=94, sentences=1501, sections=65, documents=29),
          2: dict(stretches=63, sentences=1001, sections=49, documents=22)}
SECTIONS_IN_BOTH, PERSON = 14, dict(sections=7, sentences=152)
LIMITS, MARKS_A_REQUEST, ATTEMPTS = dict(role=14, mark=10), 10, mz.ATTEMPTS
SHARE_BAR, KAPPA_BAR, KEEP_KAPPA, KEEP_SHARE = .03, .60, .50, .015
HELD_BAR = .01  # a share in MV-41 under this does not hold an entry
GONE_BAR, OUTSIDE_BAR, MIN_ROLES = .10, .25, 5
MODEL_MARGIN, PERSON_BAR, PERSON_LEAST = .05, .50, 8
SEEDS, SPLIT_SEED, DRAWS = {1: 42001, 2: 42002}, 42003, 2000
SHOWN, PER_DOCUMENT, DEFINITION_WORDS, TEST_WORDS, MAX_BASELINES = 20, 2, 40, 30, 6
CAP_FACTOR, LINE_STOP, OVERHEAD, ATTEMPTS_PERCENT = 1.5, 18., 64, 135

OTHER = 'other'
# D-090's nine in MV-38's order
D090 = ('reference', 'set-up', 'limit', 'counter', 'conclude', 'explain', 'method', 'result', 'describe')
MOVES = mw.MOVES
CROSSWALK = {'reference': 'apparatus', 'set-up': 'orient', 'describe': 'describe', 'method': 'describe',
             'result': 'report', 'explain': 'explain', 'limit': 'qualify', 'counter': 'qualify', 'conclude': 'conclude'}
EXAMPLES = 'A sentence given as an example or as evidence takes the role of what it says itself.'
NO = 'it does not.'
NO_STAYS = 'The no line is fixed and stays as it is:'  # to the reviser of a mark
BOTH_ASKED = 'Both are asked with this fixed line: no: {no}'  # under both wordings of a mark
NEIGHBOURS = 'Context before: {before}\n   SENTENCE: {sentence}\n   Context after: {after}'  # a mark's display
NO_LINES = {  # MV-39's, for D-091's five
    'hedged': 'it is asserted plainly, it only gives a permission or a condition, or it makes no statement.',
    'boosted': 'it is asserted plainly, or such a word only states a fact, as in a rule or a proof.',
    'cites a source': 'the writer says it in their own voice, it points to another part of this same document, or it '
                      'is itself an entry in a list of sources.',
    'quantified': 'its only numbers are dates, reference marks, list numbers or the numbers of figures, tables and '
                  'sections.',
    'evaluative': "it states a fact, a result or someone else's judgment."}

RARE, FAILED, PASSES = 'too rare in this order', 'failed on kappa', 'passes'
UNSTEADY_BESIDE = 'not steady beside the revised roles'
ALONE, JOINED_FAILS = 'failed on kappa, no role to merge with', 'failed on kappa, and the joined role fails'
OUTCOMES = ('passed', 'passed after one revision', 'merged', 'to be dropped')
NO_OUTCOME = 'no outcome'
MERGED_WORDS = 'scored on the labels that led to the merge'
ROLE_READINGS = ('the readers do not answer steadily', 'a set of <n> roles holds',
                 'these roles hold but leave too much out', 'the set does not hold')
MARK_READINGS = ('not answered steadily', 'too rare', 'two readers use this mark alike',
                 'two readers do not use this mark alike')
QUALIFIER = ('two cloud language models, 29 documents (22 for what set 2 decided, none of them new), about three '
             'quarters of the sentences from sections of over 40, no expert or operator judgment')
HELPED = 'one of the two readers also helped to find the categories'  # where D is among MV-41's readers
ONE_ORDER = ('the roles come from one order of the groups; two other orders agreed with it by adjusted Rand index 0.139 '
             'and 0.070')  # said of the roles only
NOT_MADE = 'not made yet; it is added later under its own heading'
AGREES, DISAGREES = "agrees with the person's marks", "does not agree with the person's marks"
UNCHECKED = 'not checked against a person'
EASIER = 'the easier sentences'
OWN_TEXTS = ('revise', 'crosswalk', 'neighbours')  # the module's, which the record carries in full
BASELINE = dict(name=str, source=str, revision=str, licence=str, classes=list, kind=str, scores=str, max_tokens=int,
                pad_token_id=int)  # and ``threshold``, a number or null

REVISE = '''\
Two careful readers labelled sentences with the category below and too often did not agree on it. Reword its \
definition and its test so that two careful readers would give the same answer.

- It must stay the same category: do not widen it, narrow it or turn it into another one.
- Do not tie it to single words or to the look of a sentence.
- The name stays as it is.
- The definition has at most 40 words. The test has at most 30 words, is one yes/no question and starts with "Does it".

Reply with two lines and nothing else:
definition: <the definition>
test: <the test>

THE CATEGORY, a {kind}
{category}
{partner}
SENTENCES on which the two readers split, each as they saw it, with both answers

{sentences}'''
CROSS = '''\
You compare two lists of roles that a sentence can play for the reader. Judge by the wording alone. Do not look for \
where a list comes from, and do not open any other file.

For each numbered role of the second list, name the one role of the first list that is the same: a careful reader \
would give both to nearly the same sentences. Say none if there is no such role.

Reply with one line per numbered role and nothing else:
<number> | <name from the first list, or none>

THE FIRST LIST
{old}

THE NEW ONE
{new}'''


def _mv41():
    """MV-41's module as its second attempt runs it (D-104): the folder of the seal, list 1 and 2, the judges' brief,
    its parser, and the look at main."""
    return import_module('experiments.open_codebook_keyed').book


def _today():
    return datetime.datetime.now(datetime.timezone.utc).date().isoformat()


def _number(x):
    return float(x) if mt._finite(x) else None


def _sha(value):
    return hashlib.sha256(value if isinstance(value, bytes) else value.encode()).hexdigest()


# --- the population -----------------------------------------------------------------------------------------------

def _size(stretches):
    keys = {key for key, _, _ in stretches}
    return dict(stretches=len(stretches), sentences=sum(end - start for _, start, end in stretches),
                sections=len(keys), documents=len({key[0] for key in keys}))


def _tuples(order):
    return [(tuple(s['section']), s['start'], s['end']) for s in order]


def sets_of(frozen):
    """{1: set 1, 2: set 2} as (section, start, end), from the start of MV-40's frozen order of the test half."""
    order = _tuples(frozen['test']['order'])
    one = ol.drawn(order, TARGETS[0])
    both = ol.drawn(order, TARGETS[1])
    sets = {1: one, 2: both[len(one):]}
    if len(set(both)) != len(both):
        raise SystemExit('refused: a stretch stands in both sets, or twice in one')
    docs, sections = ({n: {f(key) for key, _, _ in its} for n, its in sets.items()}
                      for f in (lambda key: key[0], lambda key: key))
    if (docs[1] | docs[2]) & {key[0] for key, _, _ in _tuples(frozen['discovery']['order'])}:
        raise SystemExit('refused: a set holds a discovery document')
    for n, its in sets.items():
        ms._same(f'set {n}', _size(its), COUNTS[n])
    ms._same('sections in both sets', len(sections[1] & sections[2]), SECTIONS_IN_BOTH)
    if docs[2] - docs[1]:
        raise SystemExit('refused: set 2 has a document that set 1 lacks, and the row says it has none')
    return sets


def rows_of(stretches):
    """(section, place in it) of every sentence, in draw and reading order."""
    return [(key, i) for key, start, end in stretches for i in range(start, end)]


def role_jobs(stretches, reader):
    """(section, chunk) of every role request; no request crosses two stretches."""
    return [(key, (start + a, start + b)) for key, start, end in stretches
            for a, b in mz.chunks(end - start, mz.LIMITS[READERS[reader]][0])]


def mark_jobs(stretches):
    """The sentences of every request of one mark, across stretch ends."""
    rows = rows_of(stretches)
    return [rows[a:b] for a, b in mz.chunks(len(rows), MARKS_A_REQUEST)]


# --- the list -----------------------------------------------------------------------------------------------------

def form(name):
    return ''.join(c for c in name.lower() if c.isalnum())


def renamed(names, roles=True):
    """The names in asking order, a later one of equals with " 2", the next with " 3"."""
    taken, out = set(), []
    for name in names:
        if not form(name):
            raise SystemExit('refused: a name holds no letter or digit; the planner decides')
        if roles and form(name) in (OTHER, 'none'):
            raise SystemExit('stopped: a role has a name that means no role; the planner decides')
        k, new = 1, name
        while form(new) in taken:
            k += 1
            new = f'{name} {k}'
        taken.add(form(new))
        out.append(new)
    return out


def ask_order(goes, verdicts):
    """MV-41's roles in the order they are asked. ``verdicts``: {number in list 1: (verdict, entries)}."""
    sent = {id(x): i for i, x in enumerate(goes)}
    last = [x for x in goes if x['source'] == 'list 1' and x['name'] == 'describe']
    its = [x for x in goes if x not in last]
    order = sorted((x for x in its if x['mean_share']), key=lambda x: (x['mean_share'], x['name'], sent[id(x)]))
    entries = [x['number'] for x in order if x['source'] == 'discovery']
    before, after, rest = defaultdict(list), defaultdict(list), []
    for x in its:
        if x['mean_share']:
            continue
        verdict, on = verdicts.get(x['number'], ('none', ())) if x['source'] == 'list 1' else ('none', ())
        on = [n for n in entries if n in on]  # in the order, and only those that go on
        (before[on[0]] if verdict == 'part' and on else after[on[-1]] if verdict == 'spread' and on else rest).append(x)
    out = []
    for x in order:
        n = x['number'] if x['source'] == 'discovery' else None
        out += [*before[n], x, *after[n]] if n is not None else [x]

    def fixed(x):
        nine = x['source'] == 'list 1' and x['name'] in D090
        return nine, D090.index(x['name']) if nine else x['number'], sent[id(x)]
    return out + sorted(rest, key=fixed) + last


def keeps_examples(goes, verdicts, list_1):
    """Whether MV-38's line on examples stands: not where *illustrate*, as itself or as the entry that MV-41's judges
    call the same, is among the roles."""
    its = next(c['number'] for c in list_1 if c['name'] == 'illustrate')
    verdict, on = verdicts.get(its, ('none', ()))
    return not any(x['source'] == 'list 1' and x['number'] == its or
                   x['source'] == 'discovery' and verdict == 'same' and x['number'] in on for x in goes)


def worded(x, book, list_1, prior):
    """Definition and test of one that goes on, word for word as sealed or listed."""
    its = {'discovery': book['entries'], 'list 1': list_1, 'list 2': prior}[x['source']]
    found = next(c for c in its if c['number'] == x['number'])
    test = f"Does it fit the definition of {found['name']}?" if x['source'] == 'list 2' else found['test']
    return dict(name=x['name'], definition=found['definition'], test=test)


def in_mv41(share):
    """What stands beside an entry of MV-41 and decides nothing: its share with each reader there (of a mark under
    "b from one reader" only that reader's), and whether only D's answers hold it."""
    return dict(shares_in_mv41=share, only_d_in_mv41=PAID in share and all(
        x < HELD_BAR for reader, x in share.items() if reader != PAID))


def qualifiers(book):
    """What every reading carries, of the roles and of each mark."""
    marks = '; '.join([QUALIFIER, *([HELPED] if PAID in (x['reader'] for x in book['readers']) else [])])
    return dict(roles=f'{marks}; {ONE_ORDER}', marks=marks)


# --- prompts and replies ------------------------------------------------------------------------------------------

def inventory(roles, other, examples=True):
    """MV-38's inventory text with these roles; ``examples``: whether its last line stands."""
    return '\n'.join([
        'Inventory (role name: definition):', *(f"- {r['name']}: {r['definition']}" for r in roles),
        f'- {OTHER}: {other}',
        'Decision procedure (ask in order; take the first role whose question is answered yes):',
        *(f"{k}. {r['test']} Then {r['name']}." for k, r in enumerate(roles, 1)),
        f'{len(roles) + 1}. Otherwise: {OTHER}.', *([EXAMPLES] if examples else [])])


def role_prompt(view, chunk, text):
    return mt._prompt(view, chunk, text, 'M')  # MV-20's display, the same for both readers


def role_display(view, i):
    """One sentence with its whole section, as a role request shows it."""
    before, after = mz.PROMPT_MOVE.replace('{inventory}', '').split('{items}')
    shown = role_prompt(view, (i, i + 1), '')
    return shown[len(before):len(shown) - len(after)].strip()


def mark_display(view, i):
    """One sentence with the mapped one before it and after it in its section."""
    texts = mt._frame(view)
    beside = lambda k: texts[k] if 0 <= k < len(texts) else '(none)'
    return NEIGHBOURS.format(before=beside(i - 1), sentence=texts[i], after=beside(i + 1))


def mark_prompt(items, mark):
    """EP-45's prompt with the mark's question and "no" line, and for a mark of list 2 its definition as a "yes" line,
    since its test only names it; ``items``: (view, place) of each sentence."""
    shown = '\n'.join(f'{k}. {mark_display(view, i)}' for k, (view, i) in enumerate(items, 1))
    yes = f"yes: {mark['definition']}\n" if mark.get('source') == 'list 2' else ''
    return ep45._PROMPT.format(question=mark['test'], define=f"{yes}no: {mark['no']}", items=shown)


def _answers(reply, n):
    """The n numbered answers, or none at all where a numbered line stands outside the items."""
    if any(not 1 <= int(a or b) <= n for a, b, _ in mi._LINE.findall(reply)):
        return [None] * n
    return mi._numbered(reply, n)


def parse_roles(reply, n, names):
    """The place in ``names`` of each answer, from 1; 0 is *other*, None no answer."""
    known = {form(name): k for k, name in enumerate(names, 1)} | {OTHER: 0}
    return [None if x is None else known.get(form(x)) for x in _answers(reply, n)]


def parse_marks(reply, n):
    return [x if x in ('yes', 'no', 'unsure') else None for x in (form(y or '') for y in _answers(reply, n))]


# MV-39's rule for *quantified*: what is taken out, in this order, and what must then be left.
_YEAR = r'(?:1[5-9]|20)\d\d'
_MONTH = (r'(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sept?(?:ember)?|'
          r'Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?')
TAKEN_OUT = (
    r'\[\s*\d+(?:\s*[,;–-]\s*\d+)*\s*\]',  # bracketed reference marks
    rf'\([^()]*(?<!\d){_YEAR}(?!\d)[^()]*\)',  # parentheses that hold a four-digit year
    r'\b(?:Figures?|Tables?|Sections?|Chapters?|Appendix|Equations?|Eqs?\.|Figs?\.|Nos?\.)'
    r'\s*\(?\d+(?:[.–-]\d+)*[a-z]?\b\)?',
    r'^\s*(?:\(\d+\)|\d+(?:\.\d+)*[.)])(?=\s)',  # a list number at the start
    rf'\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH}(?:,?\s+{_YEAR})?(?!\d)',  # whole dates
    rf'\b{_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+{_YEAR})?(?!\d)',
    rf'(?<!\d){_YEAR}-\d\d-\d\d(?!\d)', rf'(?<!\d)\d{{1,2}}[./]\d{{1,2}}[./]{_YEAR}(?!\d)',
    rf'(?<![\d.,]){_YEAR}(?![\d]|[.,]\d)')  # single years
LEFT = (r'\d|%|\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|dozen|hundred|thousand|million|billion|'
        r'half|third|quarter|twice|double)\b')


def states_a_number(text):
    for pattern in TAKEN_OUT:
        text = re.sub(pattern, ' ', text, flags=re.I)
    return re.search(LEFT, text, re.I) is not None


# --- figures ------------------------------------------------------------------------------------------------------

@dataclass
class Labels:
    """What both readers said of one set, sentence by sentence; None is no answer."""
    docs: list
    long: list  # whether the sentence's section has over 40
    roles: dict  # reader -> role numbers, 0 for other; None where roles were not asked
    asked: tuple  # the role numbers asked, in their order
    marks: dict  # mark number -> reader -> yes, no, unsure


def weights(docs, seed):
    """How often each document, in id order, stands in each resample."""
    n = len(set(docs))
    return np.array([np.bincount(d, minlength=n) for d in es.document_draws(n, DRAWS, seed)], float)


def _per_document(its, columns, keep):
    _, at = np.unique(np.asarray(its.docs), return_inverse=True)
    keep = np.ones(len(at), bool) if keep is None else np.asarray(keep, bool)
    return np.stack([np.bincount(at, weights=c & keep, minlength=at.max() + 1) for c in columns], 1)


def role_counts(its, group, keep=None):
    """Per document, over the sentences both answered: both say the group, M, D, all; then each share's two counts."""
    a, b = (np.array([-1 if x is None else x for x in its.roles[r]]) for r in READERS)
    both = (a >= 0) & (b >= 0)
    a, b = np.isin(a, group) & both, np.isin(b, group) & both
    return _per_document(its, (a & b, a, b, both, a, both, b, both), keep)


def mark_counts(its, number, keep=None):
    """As ``role_counts``; kappa's counts over a yes or no from both, each share's over the reader's own."""
    a, b = (np.array([x or '' for x in its.marks[number][r]]) for r in READERS)
    yes_a, yes_b, in_a, in_b = a == 'yes', b == 'yes', np.isin(a, ('yes', 'no')), np.isin(b, ('yes', 'no'))
    both = in_a & in_b
    return _per_document(its, (yes_a & yes_b, yes_a & both, yes_b & both, both, yes_a, in_a, yes_b, in_b), keep)


def counts(its, key, keep=None):
    kind, number = key
    return role_counts(its, [number], keep) if kind == 'role' else mark_counts(its, number, keep)


def _measures(c):
    """(share with M, share with D, their mean, kappa); whole numbers until the last division, so a bar is exact."""
    both, a, b, n, ya, na, yb, nb = np.moveaxis(np.asarray(c, float), -1, 0)
    with np.errstate(invalid='ignore', divide='ignore'):
        chance = a * b + (n - a) * (n - b)
        return ya / na, yb / nb, (ya * nb + yb * na) / (2 * na * nb), \
            (n * (n - a - b + 2 * both) - chance) / (n * n - chance)


def figure(c, W=None):
    """Shares and kappa from counts per document; with ``W`` their intervals over whole documents."""
    a, b, mean, kappa = (_number(x) for x in _measures(c.sum(0)))
    out = dict(sentences=int(c.sum(0)[3]), share=dict(zip(READERS, (a, b))), mean_share=mean, kappa=kappa)
    if W is not None:
        _, _, means, kappas = _measures(W @ c)
        for name, samples in (('share', means), ('kappa', kappas)):
            got = mt._interval(samples)
            out |= {f'{name}_interval': got['interval'], f'{name}_left_out': got['left_out']}
    return out


def table(its, keep=None):
    """Per document the crossed counts of M's and D's labels, over the sentences both answered; first *other*."""
    names = [0, *its.asked]
    at = {name: i for i, name in enumerate(names)}
    doc = {d: i for i, d in enumerate(sorted(set(its.docs)))}
    out = np.zeros((len(doc), len(names), len(names)))
    for k, (d, a, b) in enumerate(zip(its.docs, *(its.roles[r] for r in READERS))):
        if a is not None and b is not None and (keep is None or keep[k]):
            out[doc[d], at[a], at[b]] += 1
    return out


def overall(its, W=None):
    """Kappa over all roles and *other*."""
    def of(T):
        n, same = T.sum((-1, -2)), np.trace(T, axis1=-2, axis2=-1)
        chance = (T.sum(-1) * T.sum(-2)).sum(-1)
        with np.errstate(invalid='ignore', divide='ignore'):
            return (n * same - chance) / (n * n - chance)
    T = table(its)
    out = dict(sentences=int(T.sum()), kappa=_number(of(T.sum(0))))
    if W is not None:
        got = mt._interval(of(np.tensordot(W, T, 1)))
        out |= dict(kappa_interval=got['interval'], kappa_left_out=got['left_out'])
    return out


def _at_least(x, bar):
    return x is not None and x >= bar


def state(f):
    """The first that is true; a figure that is no number fails."""
    return RARE if not _at_least(f['mean_share'], SHARE_BAR) else \
        PASSES if _at_least(f['kappa'], KAPPA_BAR) else FAILED


def near(f):
    """The figures whose interval holds their bar."""
    return [name for name, bar in (('share', SHARE_BAR), ('kappa', KAPPA_BAR))
            if None not in f[f'{name}_interval'] and f[f'{name}_interval'][0] <= bar <= f[f'{name}_interval'][1]]


def gone(values, *more):
    """The share of sentences without an answer, or with one of ``more``."""
    return sum(x is None or x in more for x in values) / len(values) if values else 1.


def steady(its):
    return all(gone(its.roles[r]) <= GONE_BAR for r in READERS)


def mark_number(its, number):
    """The mark's reading on one set, 1 to 4."""
    if any(gone(its.marks[number][r], 'unsure') > GONE_BAR for r in READERS):
        return 1
    return {RARE: 2, PASSES: 3, FAILED: 4}[state(figure(mark_counts(its, number)))]


# --- what the candidates come to ----------------------------------------------------------------------------------

def _swaps(its):
    """{(role, other role): sentences on which one reader says the one and the other the other}."""
    T = table(its).sum(0)
    return {(a, b): int(T[i, j] + T[j, i]) for i, a in enumerate(its.asked, 1) for j, b in enumerate(its.asked, 1)
            if i != j}


def swapped_with(its, role, among=None):
    """The role it is most often swapped with, of equals the earlier in the order; None without a swap."""
    swaps = _swaps(its)
    able = [b for b in its.asked if b != role and swaps[role, b] and (among is None or b in among)]
    return max(able, key=lambda b: swaps[role, b], default=None)


def revisable(one):
    """The candidates that failed on kappa on set 1 and may be revised once, in the order of their sessions."""
    roles = [('role', i) for i in one.asked if state(figure(role_counts(one, [i]))) == FAILED] \
        if one.asked and steady(one) else []
    return roles + [('mark', j) for j in sorted(one.marks) if mark_number(one, j) == 4]


def asked_again(one, stands):
    """What set 2 asks where these revisions stand."""
    roles = tuple(i for i in one.asked if state(figure(role_counts(one, [i]))) != RARE) \
        if any(kind == 'role' for kind, _ in stands) else ()
    return dict(roles=roles, marks=tuple(sorted(j for kind, j in stands if kind == 'mark')))


def settle(one, two=None, stands=frozenset()):
    """Every candidate's outcome and the reading of the roles, by point values alone. ``stands``: the candidates
    whose revision stands; ``two``: set 2 as ``asked_again`` has it, None where nothing stands."""
    roles_again = two is not None and bool(two.asked)
    out = dict(roles={}, marks={}, merges=[], left=[], role_set=2 if roles_again else 1, outside=None)
    for j in sorted(one.marks):
        again = ('mark', j) in stands
        number = mark_number(two if again else one, j)
        x = dict(number=number, set=2 if again else 1)
        out['marks'][j] = x | (dict(outcome=OUTCOMES[1] if again else OUTCOMES[0]) if number == 3 else dict(
            outcome=OUTCOMES[3], reason={1: MARK_READINGS[0], 2: RARE, 4: FAILED}[number]))
        if again:
            out['marks'][j]['use_changed'] = number == 3 and _changed(one, two, ('mark', j))
    if one.asked and not (steady(one) and (not roles_again or steady(two))):
        out['roles'] = {i: dict(outcome=NO_OUTCOME, reason=ROLE_READINGS[0]) for i in one.asked}
        return out | dict(reading=1)

    base, roles = two if roles_again else one, out['roles']
    passed, failed = [], []
    for i in one.asked:
        first = state(figure(role_counts(one, [i])))
        x = roles[i] = dict(state=first, set=1)
        if ('role', i) in stands:
            x |= dict(state=state(figure(role_counts(two, [i]))), set=2)
            x['use_changed'] = x['state'] == PASSES and _changed(one, two, ('role', i))
        elif first == PASSES and roles_again:
            f = figure(role_counts(two, [i]))
            if not (_at_least(f['kappa'], KEEP_KAPPA) and _at_least(f['mean_share'], KEEP_SHARE)):
                x |= dict(state=UNSTEADY_BESIDE, set=2)
        if x['state'] == PASSES:
            passed.append(i)
            x['outcome'] = OUTCOMES[1] if ('role', i) in stands else OUTCOMES[0]
        elif x['state'] == RARE:
            x |= dict(outcome=OUTCOMES[3], reason=RARE)
        else:
            failed.append(i)

    used, place = set(), {i: k for k, i in enumerate(one.asked)}
    small = {i: figure(role_counts(base, [i]))['mean_share'] or 0. for i in failed}
    for i in sorted(failed, key=lambda i: (small[i], place[i])):
        if i in used:
            continue
        partner = swapped_with(base, i, {*passed, *failed} - used)
        if partner is None:
            roles[i] |= dict(outcome=OUTCOMES[3], reason=ALONE)
            continue
        used |= {i, partner}
        passes = state(figure(role_counts(base, [i, partner]))) == PASSES
        out['merges'].append(dict(roles=[i, partner], into=partner, passes=passes, words=MERGED_WORDS))
        for k in (i, partner):
            if passes:
                roles[k] |= dict(outcome=OUTCOMES[2], into=partner)
            elif k in failed:
                roles[k] |= dict(outcome=OUTCOMES[3], reason=JOINED_FAILS)

    out['left'] = [i for i in one.asked if roles[i]['outcome'] in OUTCOMES[:2] or roles[i].get('into') == i]
    held = {i for i in one.asked if roles[i]['outcome'] != OUTCOMES[3]}
    if one.asked:
        answered = {r: [x for x in base.roles[r] if x is not None] for r in READERS}  # some, since the roles are steady
        out['outside'] = {r: sum(x not in held for x in its) / len(its) for r, its in answered.items()}
    enough = len(out['left']) >= MIN_ROLES
    return out | dict(reading=4 if not enough else 2 if max(out['outside'].values()) <= OUTSIDE_BAR else 3)


def _changed(one, two, key):
    """Whether the share on set 2 is over twice, or under half, of that on set 1."""
    first, second = (Fraction(figure(counts(x, key))['mean_share']) for x in (one, two))
    return second > 2 * first or 2 * second < first


# --- the revision -------------------------------------------------------------------------------------------------

def _said(its, key):
    """{reader: yes, no, unsure or None} for a candidate of either kind."""
    kind, number = key
    if kind == 'mark':
        return its.marks[number]
    return {r: [None if x is None else 'yes' if x == number else 'no' for x in its.roles[r]] for r in READERS}


def split_sentences(one, keys):
    """{candidate: up to 20 sentences of set 1 on which the readers split over it}; one generator for all."""
    rng, out = np.random.default_rng(SPLIT_SEED), {}
    for key in keys:
        split = [i for i, pair in enumerate(zip(*(_said(one, key)[r] for r in READERS))) if set(pair) == {'yes', 'no'}]
        given, taken = Counter(), []
        for i in (split[k] for k in rng.permutation(len(split))):
            if len(taken) < SHOWN and given[one.docs[i]] < PER_DOCUMENT:
                given[one.docs[i]] += 1
                taken.append(i)
        out[key] = taken
    return out


def parse_revision(text):
    """The new definition and test, or None where the reply is not the two lines within their lengths."""
    found = defaultdict(list)
    for line in text.splitlines():
        if m := re.fullmatch(r'\s*(?:[-*•]\s+)?[*_]*(definition|test|name)[*_]*\s*:[*_]*\s*(.*?)\s*', line, re.I):
            found[m[1].lower()].append(' '.join(m[2].split()))
    if 'name' in found or any(len(found[k]) != 1 or not found[k][0] for k in ('definition', 'test')):
        return None
    definition, test = found['definition'][0], found['test'][0]
    if len(definition.split()) > DEFINITION_WORDS or len(test.split()) > TEST_WORDS or not test.startswith('Does it '):
        return None
    return dict(definition=definition, test=test)


def unchanged(old, new):
    return all(' '.join(old[k].split()) == ' '.join(new[k].split()) for k in ('definition', 'test'))


# --- a ready model, the rule, the person --------------------------------------------------------------------------

def stand_in(its, key, said):
    """A ready model's or the rule's yes and no (``said``, one a sentence) against both readers."""
    answers = _said(its, key)

    def against(chosen, truth):
        rows = [(x == 'yes', bool(y)) for x, y, ok in zip(truth, said, chosen) if ok]
        return _number(mi.kappa(*zip(*rows))) if rows else None
    readers = {r: against([x in ('yes', 'no') for x in answers[r]], answers[r]) for r in READERS}
    alike = [a == b and a in ('yes', 'no') for a, b in zip(*(answers[r] for r in READERS))]
    between = figure(counts(its, key))['kappa']
    bar = None if between is None else max(KAPPA_BAR, between - MODEL_MARGIN)
    return dict(kappa_with=readers, share=sum(map(bool, said)) / len(said), kappa_of_the_readers=between,
                easier_sentences=dict(words=EASIER, kappa=against(alike, answers['M'])),
                stands_in=bar is not None and all(_at_least(k, bar) for k in readers.values()))


def person_figures(asked, person, groups, lines):
    """MV-38's third condition for each role left. ``groups``: role left -> the roles that count as it; ``lines``:
    role -> its old name, or None; ``person``: the marker's move of each sentence, or None."""
    out = {}
    for i, group in groups.items():
        given = [p for p, a, b in zip(person, *(asked[r] for r in READERS)) if a in group and b in group]
        its = [p for p in given if p is not None and p != 'support']
        old = {k: lines[k] for k in group}
        share = sum(p in old.values() for p in its) / len(its) if its and any(old.values()) else None
        out[i] = dict(sentences=len(its), left_out=len(given) - len(its), share=share, lines=old,
                      state=UNCHECKED if share is None or len(its) < PERSON_LEAST else
                      AGREES if share >= PERSON_BAR else DISAGREES)
    return out


class Classifier:
    """A ready sentence classifier on local files: one list of class probabilities a sentence."""
    def __init__(self, entry, folder, threads):
        import onnxruntime
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
        session = onnx._NumpySession(onnxruntime.InferenceSession(
            str(Path(folder)/'model.onnx'), options, providers=['CPUExecutionProvider']), np)
        self.entry, self.held = entry, onnx.OnnxEmbedder(onnx.CandidateModel(
            entry['name'], entry['revision'], len(entry['classes']), (), entry['max_tokens'], 'cls',
            pad_token_id=entry['pad_token_id'], end_token_id=entry.get('end_token_id')), folder, session=session)

    def __call__(self, texts):
        self.held._load()
        encoded = self.held._tokenizer.encode_batch(list(texts))
        ids = [self.held._truncate(list(e.ids)) for e in encoded]
        width = max(map(len, ids))
        logits = np.asarray(self.held._session.run(None, dict(
            input_ids=[x + [self.entry['pad_token_id']] * (width - len(x)) for x in ids],
            attention_mask=[list(e.attention_mask)[:len(x)] + [0] * (width - len(x))
                            for e, x in zip(encoded, ids)]))[0], float)
        if logits.shape != (len(ids), len(self.entry['classes'])):
            raise SystemExit('refused: a baseline gives another number of classes than its entry names')
        if self.entry['scores'] == 'sigmoid':
            return (1 / (1 + np.exp(-logits))).tolist()
        top = np.exp(logits - logits.max(1, keepdims=True))
        return (top / top.sum(1, keepdims=True)).tolist()


def classified(entry, name, probabilities):
    """Whether each sentence falls in the class."""
    at = entry['classes'].index(name)
    if entry['threshold'] is None:
        return [int(np.argmax(p)) == at for p in probabilities]
    return [p[at] >= entry['threshold'] for p in probabilities]


# --- money --------------------------------------------------------------------------------------------------------

def cost(price, tokens_in, tokens_out):
    """USD at the day's price; exact until the last step."""
    per = [Fraction(str(price[k])) for k in ('input_per_million', 'output_per_million')]
    return float((tokens_in * per[0] + tokens_out * per[1]) / 10 ** 6)


def cap_of(usd):
    return CAP_FACTOR * usd


def allowed(first, stages):
    """Attempts a reader may make in all: 1.35 times the first requests of the stages asked."""
    return ATTEMPTS_PERCENT * sum(first[s] for s in stages) // 100


def tokens_of(text, rate):
    return math.ceil(rate * len(text.encode())) + OVERHEAD


def _max_tokens(reader):
    return mz.SETTINGS_2[READERS[reader]].get('max_tokens', tp.MAX_TOKENS)


def longest(wordings, list_1, prior):
    """Stand-ins with the longest name, definition and test of any wording, or of a revision if that is longer; as a
    mark it is one of list 2, which has the most lines."""
    its = [*wordings, *list_1, *(dict(p, test=f"Does it fit the definition of {p['name']}?") for p in prior)]
    size = lambda text: len(text.encode())
    per_word = max(size(x[k]) / len(x[k].split()) for x in its for k in ('definition', 'test') if x[k].split())
    most = lambda k, words: 'x' * max(max(size(x[k]) for x in its), math.ceil(words * (per_word + 1)))
    return dict(name='x' * (max(size(x['name']) for x in its) + 3), definition=most('definition', DEFINITION_WORDS),
                test=most('test', TEST_WORDS), no=max(NO_LINES.values(), key=size), source='list 2')


def bound(src, worst, given):
    """Per reader an upper bound of the tokens of every first request, at 14 roles and 10 marks; D's cost."""
    rate, out = given['tokens_per_byte']['value'], {}
    stretches = [src.sets[1], src.sets[2], src.person]
    text = inventory([worst] * LIMITS['role'], src.other)
    for reader in READERS:
        n = Counter()

        def add(prompt, lines, answer, times=1):
            n['requests'] += times
            n['tokens_in'] += times * tokens_of(prompt, rate)
            n['tokens_out'] += times * tokens_of(f'99: {answer}\n' * lines, rate)
        smoke = role_jobs([src.smoke], reader)[:1]
        for key, chunk in [*smoke, *(job for its in stretches for job in role_jobs(its, reader))]:
            add(role_prompt(src.views[key], chunk, text), chunk[1] - chunk[0], worst['name'])
        for times, jobs in ((1, mark_jobs([src.smoke])[:1]),
                            (LIMITS['mark'], mark_jobs(src.sets[1]) + mark_jobs(src.sets[2]))):
            for rows in jobs:
                add(mark_prompt([(src.views[key], i) for key, i in rows], worst), len(rows), 'unsure', times)
        out[reader] = dict(n)
    paid = out[PAID]
    return out | dict(cost_usd=cost(given['price'], paid['tokens_in'], paid['tokens_out']))


# --- the freeze ---------------------------------------------------------------------------------------------------

@dataclass
class Sources:
    """The text and the draws; ``smoke``: the first stretch of MV-40's discovery order."""
    sets: dict
    views: dict
    smoke: tuple
    person: list
    other: str
    moves: list
    hashes: dict


def _sources(root):
    path, record = SOURCE/'freeze.json', preregistration.DEFAULT_ROOT/f'{ol.GATE}.json'
    if mz.ec.sha256(path) != json.loads(record.read_bytes())['freeze_sha256']:
        raise SystemExit("refused: MV-40's freeze differs from its record")
    frozen = json.loads(path.read_bytes())
    sets, smoke = sets_of(frozen), _tuples(frozen['discovery']['order'][:1])[0]
    pinned, _, sections, paths = mz._stage_setup(root, root/'moves/zones2-r313', None, mz.GATE_2)
    person = [(tuple(s['key']), 0, s['sentences']) for s in json.loads((MV33/'freeze.json').read_bytes())['sections']]
    ms._same("MV-33's", dict(sections=len(person), sentences=sum(n for _, _, n in person)), PERSON)
    stretches = [*sets[1], *sets[2], smoke, *person]
    if any(end > len(sections[key]['sentences']) for key, _, end in stretches):
        raise SystemExit('refused: a stretch ends after its section')
    views = ol._checked_views(root, pinned, sections, sorted({key for key, _, _ in stretches}))
    old = json.loads(paths['inventory'].read_bytes())
    if tuple(m['name'] for m in old['moves']) != MOVES:
        raise SystemExit('refused: the old inventory differs')
    return Sources(sets, views, smoke, person, old['other'], old['moves'], dict(
        mv40_freeze=mz.ec.sha256(path), mv40_record=mz.ec.sha256(record), mv33_freeze=mz.ec.sha256(MV33/'freeze.json'),
        **{k: mz.record_input(pinned, k, root)[1] for k in paths}))


def _module_hash():
    return mz.ec.sha256(__file__)


def _reused():
    modules = (budget, budget.mv18, ep45, es, mc, mi, mr, ms, mt, mw, mz, mz.ec, ol, tp, preregistration, onnx, rp,
               _mv41(), import_module('experiments.open_codebook_keyed'))  # the first is open_codebook.py's file
    return {Path(m.__file__).name: mz.ec.sha256(m.__file__) for m in modules if getattr(m, '__file__', None)}


def _need(value, name, kind=None):
    if value in (None, '') or kind and (not isinstance(value, kind) or isinstance(value, bool)):
        raise SystemExit(f'refused: {name} is missing or malformed, and the freeze needs it')
    return value


def check_given(given, baselines):
    """Stop while something the row leaves to the freeze is missing."""
    for name, kind in (('codebook_sha256', str), ('sealed_entries', int), ('price', dict), ('tokens_per_byte', dict)):
        _need(given.get(name), name, kind)
    for group, fields in (('price', dict(input_per_million=(int, float), output_per_million=(int, float), page=str,
                                         read_on=str)), ('tokens_per_byte', dict(value=(int, float), basis=str))):
        for name, kind in fields.items():
            _need(given[group].get(name), f'{group}.{name}', kind)
    if min(given['price']['input_per_million'], given['price']['output_per_million'],
           given['tokens_per_byte']['value']) <= 0:
        raise SystemExit('refused: a price and the tokens per byte are over 0')
    if not isinstance(baselines, list) or len(baselines) > MAX_BASELINES:
        raise SystemExit('refused: the baselines are a list of at most six')
    for i, x in enumerate(baselines, 1):
        for name, kind in BASELINE.items():
            _need(x.get(name), f'baseline {i}: {name}', kind)
        if x['scores'] not in ('softmax', 'sigmoid') or x['kind'] not in LIMITS or 'threshold' not in x or \
                x['scores'] == 'sigmoid' and x['threshold'] is None:
            raise SystemExit(f'refused: baseline {i} has an unknown kind or scores, or no threshold where it needs one')


def _codebook(digest, entries):
    """MV-41's sealed codebook, taken by its hash, and list 2 as it was sealed with it."""
    other = _mv41()
    path, sealed = other.OUT/'codebook.json', other.OUT/'seal.json'
    if not path.is_file() or not sealed.is_file():
        raise SystemExit('refused: MV-41 has sealed no codebook')
    sealed = json.loads(sealed.read_bytes())
    if not mz.ec.sha256(path) == digest == sealed['codebook_sha256']:
        raise SystemExit('refused: the codebook has another hash than the one given or sealed')
    if mz.ec.sha256(other.LIST_2) != sealed['list_2_sha256']:
        raise SystemExit('refused: list 2 differs from the one sealed with the codebook')
    if not all(other.recorded_on_main(sealed[k]) for k in ('codebook_sha256', 'list_2_sha256')):
        raise SystemExit("refused: the seal's two hashes do not stand in a record on main")
    book = json.loads(path.read_bytes())
    if len(book['entries']) != entries:
        raise SystemExit('refused: the codebook holds another number of entries than given')
    return book


@dataclass
class Plan:
    snapshot: dict
    src: Sources
    book: dict


def _build(root, given, baselines):
    check_given(given, baselines)
    other, book, src = _mv41(), _codebook(given['codebook_sha256'], given['sealed_entries']), _sources(root)
    counted = bound(src, longest(book['entries'], other.LIST_1, other.prior_list()), given)
    cap = cap_of(counted['cost_usd'])
    if cap > LINE_STOP:
        raise SystemExit(f'refused: the cap of {cap:.2f} USD would pass the {LINE_STOP:.0f} USD of D-094')
    digest = {f'set {n}, {r}': mt._digest(mt.Job(None, None, role_prompt(src.views[key], chunk, '')) for key, chunk in
                                         role_jobs(its, r)) for n, its in src.sets.items() for r in READERS}
    snapshot = dict(
        row='MV-42', module_sha256=_module_hash(), reused_sha256=_reused(), inputs_sha256=src.hashes,
        given=given, baselines=baselines, sealed=dict(Counter(e['kind'] for e in book['entries'])),
        population=dict({f'set {n}': _size(its) for n, its in src.sets.items()}, sections_in_both=SECTIONS_IN_BOTH,
                        person=_size(src.person)),
        display_sha256=digest, smoke_sha256=_sha(role_display(src.views[src.smoke[0]], src.smoke[1])),
        first_requests={r: {f'set {n}': dict(roles=len(role_jobs(its, r)), each_mark=len(mark_jobs(its)))
                            for n, its in src.sets.items()} for r in READERS}, bound=counted, cap_usd=cap,
        cloud={r: dict(model=ALIASES[r], temperature=0, max_tokens=_max_tokens(r), sentences=mz.LIMITS[p][0],
                       reasoning=tp._REASONING_OFF[p]) | mz.SETTINGS_2[p] for r, p in READERS.items()},
        marks_a_request=MARKS_A_REQUEST, attempts=ATTEMPTS, attempts_percent=ATTEMPTS_PERCENT, limits=LIMITS,
        bars=dict(share=SHARE_BAR, kappa=KAPPA_BAR, keep_kappa=KEEP_KAPPA, keep_share=KEEP_SHARE, unanswered=GONE_BAR,
                  outside=OUTSIDE_BAR, roles=MIN_ROLES, model_margin=MODEL_MARGIN, person=PERSON_BAR,
                  person_least=PERSON_LEAST), seeds=dict(intervals=SEEDS, split=SPLIT_SEED), draws=DRAWS,
        revision=dict(shown=SHOWN, per_document=PER_DOCUMENT, definition=DEFINITION_WORDS, test=TEST_WORDS),
        texts=dict(move=mz.PROMPT_MOVE, examples=EXAMPLES, other=src.other, mark=ep45._PROMPT, no=NO, no_lines=NO_LINES,
                   revise=REVISE, crosswalk=CROSS, neighbours=NEIGHBOURS, no_stays=NO_STAYS, both_asked=BOTH_ASKED,
                   fixed_lines=CROSSWALK, rule_takes_out=TAKEN_OUT, rule_left=LEFT),
        readings=dict(roles=ROLE_READINGS, marks=MARK_READINGS, qualifier=qualifiers(book)))
    return Plan(json.loads(json.dumps(snapshot, allow_nan=False)), src, book)


def _file(path, name):
    if path is None or not Path(path).is_file():
        raise SystemExit(f'refused: the file of {name} is missing, and the freeze needs it')
    return json.loads(Path(path).read_bytes())


def freeze(root, out, given, baselines):
    if (out/'freeze.json').exists():
        raise SystemExit('refused: freeze.json exists')
    held, models = _file(given, 'what is given'), _file(baselines, 'the baselines')
    check_given(held, models)
    if held['price']['read_on'] != _today():
        raise SystemExit('refused: the price is read again on the day of the freeze')
    plan = _build(root, held, models)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    mt._publish(out/'freeze.json', plan.snapshot)
    return plan.snapshot


_own = budget._private_module(ol)  # its confirmation of a record and a freeze, for this row
_own.GATE, _own.ALIASES, _own._module_hash = GATE, ALIASES, _module_hash


def _confirmed(root, out, record_root):
    def again(root):
        held = json.loads((out/'freeze.json').read_bytes())
        return _build(root, held['given'], held['baselines'])
    _own._build = again
    plan, digest = _own._confirmed(root, out, record_root)
    record = preregistration.load(GATE, root=record_root)
    if record.get('row') != 'MV-42':
        raise SystemExit("refused: the record's row is not exactly MV-42, which MV-41's compare looks for")
    held, texts = record.get('texts'), plan.snapshot['texts']
    if not isinstance(held, dict) or any(held.get(k) != texts[k] for k in OWN_TEXTS):
        raise SystemExit(f"refused: the record does not carry the module's own texts in full: {', '.join(OWN_TEXTS)}")
    if any(d not in str(record.get('opt_in', '')) for d in ('D-019', 'D-094')):
        raise SystemExit('refused: the opt_in does not cite D-019 and D-094')
    return plan, digest


# --- the readers --------------------------------------------------------------------------------------------------

_trial = budget._private_module(tp)  # the pinned trial client, run so that the body of a reply can be seen
_trial.TrialProviderError = tp.TrialProviderError
_trial.PROVIDERS['deepseek'] = (*tp.PROVIDERS['deepseek'][:2], ALIASES[PAID], tp.PROVIDERS['deepseek'][3])


class _Json:
    """``json`` for that instance; keeps the last body it read."""
    dumps, body = staticmethod(json.dumps), None

    @classmethod
    def loads(cls, raw):
        cls.body = json.loads(raw)
        return cls.body


_trial.json = _Json


class Reader(mr._Cloud):
    """M or D through MV-27's transport, with the model and the tokens that a reply names."""
    def __init__(self, reader):
        super().__init__()
        self.reader, provider = reader, READERS[reader]
        try:
            self.models[provider] = _trial.cloud_model(provider, **mz.SETTINGS_2[provider])
        except tp.TrialProviderError as e:  # its text names no value
            raise SystemExit(f'refused: credential: {e}') from None

    def ask(self, text):
        _Json.body = None
        reply = super().ask(self.reader, text)
        body = _Json.body
        if not isinstance(body, dict):  # no JSON, so no model field: it counts as lost, not as a reply
            raise mr._Lost('the body is not JSON')
        usage = tp.reply_meta(None, body.get('usage'))
        return reply | dict(model=body.get('model'), **{k: usage[k] for k in ('prompt_tokens', 'completion_tokens')})


class _Capped(Exception):
    """A cap leaves no room for the next request."""


class _SmokeLost(SystemExit):
    """A smoke was lost in a way that leaves the reader's other smoke free to go on."""


def _once_more(why):
    """Whether a smoke lost for this reason may be sent once more: a closed list, every other loss stops."""
    return why in ('connection', 'the body is not JSON') or bool(re.fullmatch(r'http 5\d\d', why)) and why != 'http 504' \
        or why == 'no_choices' or why.startswith('no_choices,')


class _Run:
    """One reader's journal under one freeze, its caps and its client. ``first``: first requests of each stage."""
    def __init__(self, out, digest, reader, snapshot, client=None, first=None):
        self.out, self.digest, self.reader, self.snapshot = out, digest, reader, snapshot
        self.client, self.first = client, first
        self.events = mr._events(out, reader, digest)

    def of(self, event, arm=None):
        return [e for e in self.events if e['event'] == event and arm in (None, e['arm'])]

    def write(self, event, **fields):
        row = dict(event=event, **fields, freeze_sha256=self.digest, at=mz._now())
        with (self.out/f'requests-{self.reader}.jsonl').open('a', encoding='utf-8') as log:
            log.write(json.dumps(row, allow_nan=False) + '\n')
            log.flush()
            os.fsync(log.fileno())
        self.events.append(row)

    def used(self):
        return len(self.of('sent'))

    def worst(self, text):
        """The most tokens a request can take, in and out."""
        return tokens_of(text, self.snapshot['given']['tokens_per_byte']['value']), _max_tokens(self.reader)

    def tokens(self):
        """Tokens in and out so far: each request at its worst until its reply is counted."""
        each = []
        for e in self.events:
            if e['event'] == 'sent':
                each.append(e['worst'])
            elif e['event'] == 'reply':
                each[-1] = e['tokens']
        return tuple(map(sum, zip(*each))) if each else (0, 0)

    def spent(self, more=(0, 0)):
        return cost(self.snapshot['given']['price'], *(a + b for a, b in zip(self.tokens(), more)))

    def sound(self):
        """Stop for good where the journal holds an end that only the planner can lift."""
        if self.of('refused'):
            raise SystemExit('stopped: a request was refused for its length; the planner decides')
        replies, worst = self.of('reply'), [e['worst'] for e in self.of('sent')]
        if any(not e['model'] or e['model'] != replies[0]['model'] for e in replies):
            raise SystemExit('stopped: a reply names no model, or another model than the first; the planner decides')
        if any(a > b for e in replies for a, b in zip(e['tokens'], worst[e['number'] - 1])):
            raise SystemExit('stopped: a reply has more tokens than the bound allows; the planner decides')

    def lost_smokes(self):
        """{smoke that was lost: (whether it may be sent once more, why it was lost last)}, the others left out."""
        its = defaultdict(list)
        for e in self.events:
            if e['arm'].startswith('smoke'):
                its[e['arm']].append(e)
        return {arm: (len(x) == 2, x[-1]['why']) for arm, x in its.items()
                if [e['event'] for e in x] in (['sent', 'lost'], ['sent', 'lost'] * 2) and _once_more(x[1]['why'])}

    def check(self, smoking=False):
        """Stop where a smoke has not passed; while ``smoking``, a lost one does not hold the reader's other back."""
        self.sound()
        fine = {e['arm'] for e in self.of('outcome') if None not in e['labels']} | set(
            self.lost_smokes() if smoking else ())
        if any(e['arm'].startswith('smoke') and e['arm'] not in fine for e in self.of('sent')):
            raise SystemExit('stopped: a smoke did not pass; the planner decides through a new reviewed freeze')

    def request(self, arm, job, attempt, text):
        """The text of one reply, '' where it was cut; or the end of the command."""
        stages = {e['arm'].split(':')[0] for e in self.of('sent')} | {arm.split(':')[0]}
        smoking = arm.startswith('smoke')
        if not smoking and self.used() >= allowed(self.first, stages):
            raise _Capped('attempts cap')
        worst = self.worst(text)
        if self.reader == PAID and self.spent(worst) > self.snapshot['cap_usd']:
            raise _Capped('spend cap')
        about = dict(arm=arm, job=job, attempt=attempt)
        self.write('sent', **about, prompt_sha256=_sha(text), worst=worst)
        try:
            got = self.client.ask(text)
        except mr._Lost as e:
            self.write('refused' if e.length else 'lost', **about, why=str(e))
            if e.length:
                raise SystemExit(f'stopped: refused for its length ({e}); the planner decides') from None
            if arm in self.lost_smokes():
                raise _SmokeLost(str(e)) from None
            raise SystemExit(f'stopped: the smoke was lost ({e}); the planner decides' if smoking else
                             f'waiting: {e}') from None
        reported = got['prompt_tokens'], got['completion_tokens']
        self.write('reply', **about, number=self.used(), text='' if got['cut'] else got['text'] or '', cut=got['cut'],
                   seconds=got['seconds'], model=got['model'], reported=reported,
                   tokens=[w if t is None else t for t, w in zip(reported, worst)])
        self.sound()
        return self.events[-1]['text']

    def ask(self, arm, jobs, prompt_of, parse):
        """Ask every job without an outcome; ``parse`` gives a reply's labels for the job."""
        done, replies, asked = {e['job'] for e in self.of('outcome', arm)}, defaultdict(list), {}
        for e in self.of('reply', arm):
            replies[e['job']].append(e['text'])
        for e in self.of('sent', arm):
            asked[e['job']] = e['prompt_sha256']
        for i, job in enumerate(jobs):
            if i in done:
                continue
            text = prompt_of(job)
            if asked.get(i, _sha(text)) != _sha(text):
                raise SystemExit('refused: a job was asked otherwise in the journal')
            while True:
                labels = parse(replies[i][-1], job) if replies[i] else [None]
                if replies[i] and (None not in labels or len(replies[i]) == ATTEMPTS or arm.startswith('smoke')):
                    full = None not in labels
                    self.write('outcome', arm=arm, job=i, attempt=len(replies[i]),
                               labels=labels if full else [None] * len(labels))
                    break
                replies[i].append(self.request(arm, i, len(replies[i]) + 1, text))
        self.check(arm.startswith('smoke'))

    def collected(self, arm, n):
        """The labels of all n jobs of an arm, in their order."""
        held = {e['job']: e['labels'] for e in self.of('outcome', arm)}
        if set(held) != set(range(n)):
            raise SystemExit(f"refused: a job of {arm.split(':')[0]} has no outcome with {self.reader}")
        return [x for i in range(n) for x in held[i]]

    def summary(self):
        tokens, replies = self.tokens(), self.of('reply')
        return dict(sent=self.used(), replies=len(replies), lost=len(self.of('lost')),
                    cut=sum(e['cut'] for e in replies),
                    jobs_unanswered=sum(None in e['labels'] for e in self.of('outcome')),
                    replies_without_tokens=sum(None in e['reported'] for e in replies),
                    model=sorted({str(e['model']) for e in replies}), tokens_in=tokens[0], tokens_out=tokens[1],
                    **(dict(cost_usd=self.spent(), cap_usd=self.snapshot['cap_usd']) if self.reader == PAID else {}))


# --- the stages ---------------------------------------------------------------------------------------------------

class _Work:
    """One call of a stage: the plan, the files written so far and the journals."""
    def __init__(self, out, plan, digest):
        self.out, self.src, self.book, self.snapshot, self.digest = out, plan.src, plan.book, plan.snapshot, digest
        self._list, self._runs, self.read = None, {}, {}  # ``read``: {session's reply: its hash}

    # files

    def held(self, name):
        path = self.out/name
        if not path.is_file():
            return None
        value = json.loads(path.read_bytes())
        if value.get('freeze_sha256', self.digest) != self.digest:
            raise SystemExit(f'refused: {name} belongs to another freeze')
        return value

    def publish(self, name, value):
        if (self.out/name).exists():
            raise SystemExit(f'refused: {name} exists')
        mt._publish(self.out/name, dict(row='MV-42', freeze_sha256=self.digest) | value)
        return mz.ec.sha256(self.out/name)

    def _on_main(self, name, stage):
        held = self.held(name)
        if held is None:
            raise SystemExit(f'refused: the stage {stage} comes first')
        if not _mv41().recorded_on_main(mz.ec.sha256(self.out/name)):
            raise SystemExit(f'refused: the hash of {name} does not stand in a record on main')
        return held

    @property
    def list(self):
        self._list = self._list or self._on_main('list.json', 'candidates')
        return self._list

    def run(self, reader):
        """One reader's journal; the other's is not opened, since it may be being written."""
        if reader not in self._runs:
            self._runs[reader] = _Run(self.out, self.digest, reader, self.snapshot)
        return self._runs[reader]

    def text(self, name, value):
        """A brief, written once."""
        path = self.out/name
        if path.exists() and path.read_text(encoding='utf-8') != value:
            raise SystemExit(f'refused: {name} exists and differs')
        path.write_text(value, encoding='utf-8')

    def replies(self, names):
        missing = [name for name in names if not (self.out/name).is_file()]
        if missing:
            raise SystemExit(f"waiting: {', '.join(missing)}: no reply yet")
        return [(self.out/name).read_text(encoding='utf-8') for name in names]

    def once(self, name):
        """A session's reply, kept by its hash from the first reading on; a replaced one is refused."""
        path = self.out/name
        if not path.is_file():
            raise SystemExit(f'waiting: {name}: no reply yet')
        raw = path.read_bytes()
        first = self.held(f'{name}.read.json')
        if first is None:
            self.publish(f'{name}.read.json', dict(sha256=_sha(raw)))
        elif first['sha256'] != _sha(raw):
            raise SystemExit(f'refused: {name} was replaced after it was read; a further reply has a file of its own')
        self.read[name] = _sha(raw)
        return raw.decode('utf-8', 'replace')

    def twice(self, names, parse):
        """What ``parse`` makes of the first reply, or of the second where the first is unreadable; None twice."""
        for name in names:
            if (got := parse(self.once(name))) is not None:
                return got
        return None

    # candidates

    def row(self, key):
        kind, number = key
        return self.list[f'{kind}s'][number - 1]

    def revisions(self):
        """How the revisions ended; where a wording stands, once its hash is on main."""
        held = self.held('revisions.json')
        return held if held and not held['stand'] else self._on_main('revisions.json', 'revise')

    def asked(self, number):
        """(role rows, mark rows) that a set asks, with the wordings it asks them in."""
        if number == 1:
            return self.list['roles'], self.list['marks']
        held = self.revisions()
        if not held['stand']:
            raise SystemExit('refused: no revision stands, so set 2 is not asked')
        new = {(x['kind'], x['number']): x['new'] for x in held['stand']}
        return tuple([self.row((kind, i)) | new.get((kind, i), {}) for i in held['asks'][f'{kind}s']]
                     for kind in ('role', 'mark'))

    def arms(self, reader, stage, roles, marks):
        """(arm, jobs, prompt of a job, parser) of every arm of a stage, roles first."""
        views, names = self.src.views, [r['name'] for r in roles]
        text, numbers = inventory(roles, self.src.other, self.list['examples']), [0, *(r['number'] for r in roles)]
        stretches = dict(smoke=[self.src.smoke], person=self.src.person).get(stage) or self.src.sets[int(stage[3:])]
        one = slice(1 if stage == 'smoke' else None)

        def role_labels(reply, job):
            got = parse_roles(reply, job[1][1] - job[1][0], names)
            return [None if x is None else numbers[x] for x in got]
        out = [(f'{stage}:roles', role_jobs(stretches, reader)[one],
                lambda job: role_prompt(views[job[0]], job[1], text), role_labels)] if roles else []
        for mark in marks[one]:
            arm = f'{stage}:marks' if stage == 'smoke' else f"{stage}:mark {mark['number']}"
            out.append((arm, mark_jobs(stretches)[one],
                        lambda job, mark=mark: mark_prompt([(views[key], i) for key, i in job], mark),
                        lambda reply, job: parse_marks(reply, len(job))))
        return out

    def first(self, reader, stages):
        """First requests of each stage asked so far or now."""
        count = lambda *what: sum(len(jobs) for _, jobs, _, _ in self.arms(reader, *what))
        out = {s: count(s, *self.asked(int(s[3:]) if s.startswith('set') else 1)) for s in stages if s != 'person'}
        return out | (dict(person=count('person', self.person_roles(), [])) if 'person' in stages else {})

    def send(self, reader, stage, roles, marks, client):
        run = self.run(reader)
        run.check(stage == 'smoke')
        done = {e['arm'].split(':')[0] for e in run.of('sent')}
        run.client, run.first = client, self.first(reader, sorted(done | {stage}))
        stop = None
        try:
            for arm in self.arms(reader, stage, roles, marks):
                if run.lost_smokes().get(arm[0], (True,))[0]:  # one lost twice is sent no more
                    with contextlib.suppress(_SmokeLost):  # told below, after the reader's other smoke
                        run.ask(*arm)
        except _Capped as e:
            stop = f'{e}; no reading, the planner decides'
        return dict(complete=stop is None, requests=run.used(), first_requests=run.first, tokens=run.tokens(),
                    **(dict(spent_usd=run.spent()) if reader == PAID else {}), **(dict(stop=stop) if stop else {}))

    def labels(self, number):
        """Both readers' labels of a set, refused while a job has no outcome."""
        roles, marks = self.asked(number)
        rows = rows_of(self.src.sets[number])
        got = {r: {arm: self.run(r).collected(arm, len(jobs)) for arm, jobs, _, _ in
                   self.arms(r, f'set{number}', roles, marks)} for r in READERS}
        long = {key: len(mt._frame(view)) > ol.LONG for key, view in self.src.views.items()}
        return Labels([key[0] for key, _ in rows], [long[key] for key, _ in rows],
                      {r: got[r][f'set{number}:roles'] for r in READERS} if roles else None,
                      tuple(r['number'] for r in roles),
                      {m['number']: {r: got[r][f"set{number}:mark {m['number']}"] for r in READERS} for m in marks})

    def settled(self):
        """(set 1, set 2 or None, the candidates whose revision stands, what they all come to)."""
        one, two, stands = self.labels(1), None, set()
        if revisable(one):
            stands = {(x['kind'], x['number']) for x in self.revisions()['stand']}
            two = self.labels(2) if stands else None
        return one, two, stands, settle(one, two, stands)

    def person_roles(self):
        """The role set's list, order and wordings."""
        one, _, stands, _ = self.settled()
        return self.asked(2 if asked_again(one, stands)['roles'] else 1)[0]


def _first_lines(row):
    return f"name: {row['name']}\ndefinition: {row['definition']}\ntest: {row['test']}"


def candidates(work):
    """The list of MV-41's step F, in the order of asking, with its names made plain; nothing is sent before its hash
    stands on main."""
    other = _mv41()
    path = other.OUT/'results.json'
    if not path.is_file():
        raise SystemExit("refused: MV-41's step F has not ended")
    result = json.loads(path.read_bytes())
    if result['number'] != 3 or result['seal']['codebook_sha256'] != work.snapshot['given']['codebook_sha256']:
        raise SystemExit("refused: MV-41 does not read (3) for the codebook of this row's freeze")
    for name in ('candidates.json', 'comparison.json'):
        if mz.ec.sha256(other.OUT/name) != result['files_sha256'][name]:
            raise SystemExit(f'refused: {name} differs from the one MV-41 read')
    sent = json.loads((other.OUT/'candidates.json').read_bytes())
    verdicts = {int(n): (x['verdict'], tuple(x['entries'])) for n, x in
                json.loads((other.OUT/'comparison.json').read_bytes())['lists']['1'].items()}
    prior, out, entries = other.prior_list(), {}, {e['number']: e for e in work.book['entries']}
    quantified = next(c['number'] for c in other.LIST_1 if c['name'] == 'quantified')
    for kind, limit in LIMITS.items():
        goes = sent[f'{kind}s']['goes']
        if len(goes) > limit:
            raise SystemExit(f'refused: more than {limit} {kind}s were sent on')
        if kind == 'role':
            out['examples'], goes = keeps_examples(goes, verdicts, other.LIST_1), ask_order(goes, verdicts)
        rows = [dict(number=i, kind=kind) | worded(x, work.book, other.LIST_1, prior) | dict(
            name=name, source=x['source'], source_number=x['number'], mark=x['mark'], share_in_mv41=x['mean_share'],
            **(in_mv41(entries[x['number']]['share']) if x['source'] == 'discovery' else {}))
            for i, (x, name) in enumerate(zip(goes, renamed([x['name'] for x in goes], kind == 'role')), 1)]
        if kind == 'mark':
            verdict, on = verdicts.get(quantified, ('none', ()))
            for x in rows:
                own = x['source'] == 'list 1'
                x['no'] = NO_LINES[next(c['name'] for c in other.LIST_1 if c['number'] == x['source_number'])] \
                    if own else NO
                x['rule'] = x['source_number'] == quantified if own else \
                    x['source'] == 'discovery' and verdict == 'same' and x['source_number'] in on
        out[f'{kind}s'] = rows
    work._list = out
    digests = {f'{stage}, {r}': mt._digest(mt.Job(None, None, prompt_of(job)) for _, jobs, prompt_of, _ in
                                           work.arms(r, stage, out['roles'], out['marks']) for job in jobs)
               for stage in ('smoke', 'set1') for r in READERS}
    digest = work.publish('list.json', dict(codebook_sha256=work.snapshot['given']['codebook_sha256'],
                                            mv41_results_sha256=mz.ec.sha256(path), prompts_sha256=digests,
                                            inventory=inventory(out['roles'], work.src.other, out['examples']), **out))
    return dict(complete=True, roles=len(out['roles']), marks=len(out['marks']), list_sha256=digest,
                first_requests={r: work.first(r, ['smoke', 'set1']) for r in READERS})


def smoke(work, reader, client):
    run = work.run(reader)
    result = work.send(reader, 'smoke', *work.asked(1), client)
    if result['complete'] and (lost := run.lost_smokes()):
        ends = [f"{'waiting' if again else 'stopped'}: the smoke of {arm.split(':')[1]} was lost " + (
            f'({why}); the same command sends it once more' if again else f'twice ({why}); the planner decides')
            for arm, (again, why) in lost.items()]
        raise SystemExit('; '.join(sorted(ends, key=lambda end: not end.startswith('stopped'))))
    name = f'smoke-{reader}.json'
    if result['complete'] and not (work.out/name).exists():
        work.publish(name, dict(passed=True, model=run.of('reply')[0]['model']))
    return result


def label(work, reader, number, client):
    roles, marks = work.asked(number)
    if any(work.held(f'smoke-{r}.json') is None for r in READERS):
        raise SystemExit('refused: the smokes of both readers come first')
    if work.snapshot['baselines'] and work.held('map.json') is None:
        raise SystemExit('refused: the stage baselines map comes first: its classes are fixed before any label is seen')
    return work.send(reader, f'set{number}', roles, marks, client)


def _name(key):
    return f'{key[0]}-{key[1]}'


def revise(work, step):
    """The briefs of the revising sessions and of those that say whether it is still the same thing, and their end."""
    one = work.labels(1)
    keys = revisable(one)
    if (work.out/'revisions.json').exists():
        raise SystemExit('refused: revisions.json exists')
    if step == 'briefs':
        rows, shown = rows_of(work.src.sets[1]), split_sentences(one, keys)
        for key in keys:
            kind, number = key
            partner = swapped_with(one, number) if kind == 'role' else None
            said = (lambda r, i: _said(one, key)[r][i]) if kind == 'mark' else (
                lambda r, i: work.row(('role', one.roles[r][i]))['name'] if one.roles[r][i] else OTHER)
            its = []
            for k, i in enumerate(shown[key], 1):
                view, place = work.src.views[rows[i][0]], rows[i][1]
                seen = role_display(view, place) if kind == 'role' else mark_display(view, place)
                its.append(f"--- {k} ---\n{seen}\nOne reader: {said('M', i)}\nThe other: {said('D', i)}")
            category = _first_lines(work.row(key)) + (
                f"\n{NO_STAYS}\nno: {work.row(key)['no']}" if kind == 'mark' else '')
            parts = dict(kind=kind, category=category, sentences='\n\n'.join(its), partner='' if
                         partner is None else '\nTHE ROLE it was most often swapped with\n' +
                         _first_lines(work.row(('role', partner))) + '\n')
            work.text(f'revise-{_name(key)}.txt', _filled(REVISE, **parts))
        return dict(complete=True, to_revise=len(keys), sentences={_name(k): len(x) for k, x in shown.items()})

    def new(key):
        """('stands' so far or why not, the new wording)."""
        got = work.twice([f'revise-{_name(key)}.reply-{k}.txt' for k in (1, 2)], parse_revision)
        return ('unreadable', None) if got is None else ('unchanged', got) if unchanged(work.row(key), got) else \
            ('stands', got)
    got = {key: new(key) for key in keys}
    open_ = [key for key in keys if got[key][0] == 'stands']
    pair = lambda key: ([dict(work.row(key), number=1)], [dict(
        number=1, kind=key[0], name=work.row(key)['name'],
        definition=f"{got[key][1]['definition']} Test: {got[key][1]['test']}")])
    if step == 'same':
        for key in open_:
            line = '\n\n' + BOTH_ASKED.format(no=work.row(key)['no']) if key[0] == 'mark' else ''
            work.text(f'same-{_name(key)}.txt', _mv41().brief(*pair(key), 0) + line)
        return dict(complete=True, briefs=len(open_), why_not=dict(Counter(why for why, _ in got.values()
                                                                           if why != 'stands')))

    def verdict(key, text):
        try:
            return _mv41().parse_verdicts(text, *pair(key), _name(key))[1][0]
        except SystemExit:  # its refusal of a reply without one sound line
            return None
    for key in open_:
        name = f'same-{_name(key)}'
        said = work.twice([f'{name}.reply.txt', f'{name}.reply-2.txt'], lambda text: verdict(key, text))
        if said != 'same':
            got[key] = 'no sound verdict' if said is None else 'another thing', got[key][1]
    stands = [key for key in keys if got[key][0] == 'stands']
    digest = work.publish('revisions.json', dict(
        stand=[dict(kind=k, number=n, new=got[k, n][1]) for k, n in stands],
        end={_name(key): why for key, (why, _) in got.items()}, asks=asked_again(one, stands),
        replies_sha256=work.read))
    return dict(complete=True, stand=len(stands), revisions_sha256=digest,
                why_not=dict(Counter(why for why, _ in got.values() if why != 'stands')))


def _filled(template, **parts):
    """The template with its fields filled at once, so that a filled text is never searched for a field."""
    return re.sub(r'\{(%s)\}' % '|'.join(parts), lambda m: parts[m[1]], template)


def baselines(work, step, path, models, classifier):
    entries, names = work.snapshot['baselines'], {f'{x["kind"]} {x["number"]}': (x['kind'], x['number'])
                                                  for kind in LIMITS for x in work.list[f'{kind}s']}
    if step == 'map':
        if any(not e['arm'].startswith('smoke') for r in READERS for e in work.run(r).of('sent')):
            raise SystemExit('refused: a label was asked already, and the classes are fixed before any is seen')
        given = _file(path, 'the map')
        for name, x in given.items():
            if name not in names or not isinstance(x.get('baseline'), int) or not 1 <= x['baseline'] <= len(entries) \
                    or x.get('class') not in entries[x['baseline'] - 1]['classes']:
                raise SystemExit('refused: the map names a candidate, a baseline or a class that is not there')
        return dict(complete=True, mapped=len(given), map_sha256=work.publish('map.json', dict(map=given)))
    lease = os.environ.get('GQ_LEASE', '').strip()
    held = mr.leases(mr._gq_status()) if lease else None
    if not lease or not held or held.get(lease, ('',))[0] != 'granted':
        raise SystemExit('refused: the baselines run under a granted gq lease')
    mapped = work.held('map.json')
    if mapped is None:
        raise SystemExit('refused: the stage baselines map comes first')
    _, _, stands, _ = work.settled()
    caps, out = mc._thread_caps(), {}
    for name, x in mapped['map'].items():
        key, entry, folder = names[name], entries[x['baseline'] - 1], Path(models)/str(x['baseline'])
        number = 2 if key in stands else 1
        texts = [mt._frame(work.src.views[k])[i] for k, i in rows_of(work.src.sets[number])]
        ask = classifier(entry, folder) if classifier else Classifier(entry, folder, int(caps['OMP_NUM_THREADS'] or 1))
        got = [p for i in range(0, len(texts), 16) for p in ask(texts[i:i + 16])]
        out[name] = dict(x, set=number, said=[bool(y) for y in classified(entry, x['class'], got)], files_sha256={
            p.name: mz.ec.sha256(p) for p in sorted(folder.glob('*')) if p.is_file()})
    digest = work.publish('baselines-run.json', dict(candidates=out, lease_id=lease, thread_caps=caps))
    return dict(complete=True, candidates=len(out), run_sha256=digest)


def _beside(work, one, two, stands):
    """Figures that decide nothing; candidates and documents by their numbers."""
    deciding = lambda key: two if key in stands else one
    keys = [('role', i) for i in one.asked] + [('mark', j) for j in sorted(one.marks)]
    kappa = lambda c: _number(_measures(c)[3])
    without, long = {}, {}
    for key in keys:
        its = deciding(key)
        c = counts(its, key)
        without[_name(key)] = [kappa(c.sum(0) - x) for x in c]
        long[_name(key)] = {name: kappa(counts(its, key, [x == want for x in its.long]).sum(0))
                            for name, want in (('over 40', True), ('others', False))}
    tables = {f'set {n}': dict(order=[OTHER, *(work.row(('role', i))['name'] for i in its.asked)],
                               m_by_d=table(its).sum(0).astype(int).tolist())
              for n, its in ((1, one), (2, two)) if its is not None and its.asked}
    by_role, pairs = {}, {}
    for r in READERS:
        yes = {j: np.array([x == 'yes' for x in one.marks[j][r]]) for j in sorted(one.marks)}
        own = {j: np.array([x in ('yes', 'no') for x in one.marks[j][r]]) for j in yes}
        by_role[r] = {_name(('mark', j)): {str(i): ol._share(int((yes[j] & at).sum()), int((own[j] & at).sum()))
                                           for i in (0, *one.asked)
                                           for at in [np.array([x == i for x in one.roles[r]])]}
                      for j in yes} if one.asked else {}
        pairs[r] = {f'{a}+{b}': int((yes[a] & yes[b]).sum()) for a, b in combinations(yes, 2)}
    return dict(confusion=tables, without_each_document=without, long_sections=long, mark_share_by_role=by_role,
                mark_pairs=pairs)


def _rare(work, its, key, number):
    """The sentences either reader gave a too rare candidate, and for a role what the other reader said there."""
    said, rows = _said(its, key), rows_of(work.src.sets[number])
    where = [i for i in range(len(rows)) if 'yes' in (said['M'][i], said['D'][i])]
    out = dict(set=number, sentences=[[list(rows[i][0]), rows[i][1]] for i in where])
    if key[0] == 'role':
        others = Counter(b for i in where for a, b in (('M', 'D'), ('D', 'M'))
                         if said[a][i] == 'yes' for b in [its.roles[b][i]] if b not in (None, key[1]))
        name = lambda i: work.row(('role', i))['name'] if i else OTHER
        order = {i: k for k, i in enumerate((*its.asked, 0))}
        ranked = sorted(others.items(), key=lambda x: (-x[1], order[x[0]]))
        out |= dict(the_other_gave={name(i): n for i, n in ranked}, most_often=name(ranked[0][0]) if ranked else None)
    return out


def read(work):
    if (work.out/'results.json').exists():
        raise SystemExit('refused: results.json exists')
    for r in READERS:
        work.run(r).check()
    one, two, stands, got = work.settled()
    mapped, ran = work.held('map.json'), work.held('baselines-run.json')
    if mapped and mapped['map'] and ran is None:
        raise SystemExit('refused: the stage baselines run comes first')
    sets = {1: one} | ({2: two} if two is not None else {})
    W = {n: weights(its.docs, SEEDS[n]) for n, its in sets.items()}
    base, ended = sets[got['role_set']], (work.held('revisions.json') or {}).get('end', {})
    rows, qualifier = [], work.snapshot['readings']['qualifier']
    for key in [('role', i) for i in one.asked] + [('mark', j) for j in sorted(one.marks)]:
        kind, number = key
        row, x = work.row(key), got[f'{kind}s'][number]
        figures = {f'set {n}': figure(counts(its, key), W[n]) for n, its in sets.items()
                   if number in (its.asked if kind == 'role' else its.marks)}
        for n, f in figures.items():
            f['near_the_line'] = near(f)
            if kind == 'mark':
                its = sets[int(n[4:])].marks[number]
                f |= dict(unsure={r: its[r].count('unsure') for r in READERS},
                          unanswered={r: its[r].count(None) for r in READERS})
        out = dict(kind=kind, number=number, name=row['name'], definition=row['definition'], test=row['test'],
                   mark=row['mark'], share_in_mv41=row['share_in_mv41'],
                   **{k: row[k] for k in ('shares_in_mv41', 'only_d_in_mv41') if k in row}, figures=figures,
                   decided_on_set=x.get('set'), **{k: v for k, v in x.items() if k not in ('set', 'number')})
        if f'{_name(key)}' in ended:
            out['revision'] = ended[_name(key)]
        if x.get('use_changed'):
            out['words'] = 'its use changed with the wording'
        if x.get('reason') == RARE:
            out['too_rare'] = _rare(work, sets[x['set']], key, x['set'])
        its, stand = sets[x.get('set') or 1], []
        if row.get('rule'):
            texts = [mt._frame(work.src.views[k])[i] for k, i in rows_of(work.src.sets[x['set']])]
            out['rule'] = stand_in(its, key, [states_a_number(t) for t in texts])
            stand.append(('rule', 'the rule stands in'))
        if ran and (said := ran['candidates'].get(f'{kind} {number}')):
            entry = work.snapshot['baselines'][said['baseline'] - 1]
            out['baseline'] = stand_in(sets[said['set']], key, said['said']) | dict(
                name=entry['name'], licence=entry['licence'], class_=said['class'])
            stand.append(('baseline', 'a ready model stands in'))
        for name, _ in stand:
            out[name]['stands_in'] &= kind == 'mark' and x.get('number') == 3  # only a mark that passed is replaced
        if kind == 'mark':
            out['reading'] = '; '.join([MARK_READINGS[x['number'] - 1],
                                        *(w for name, w in stand if out[name]['stands_in'])])
            out['qualifier'] = qualifier['marks']
        rows.append(out)
    merges = []
    for m in got['merges']:
        f = figure(role_counts(base, m['roles']), W[got['role_set']])
        merges.append(dict(m, names=[work.row(('role', i))['name'] for i in m['roles']],
                           figures=dict(f, near_the_line=near(f))))
    reading = ROLE_READINGS[got['reading'] - 1].replace('<n>', str(len(got['left'])))
    person = work.held('person.json')
    near_names = [f"{x['name']} ({', '.join(near_)})" for x in rows
                  if (near_ := x['figures'].get(f"set {x['decided_on_set'] or 1}", {}).get('near_the_line'))]
    result = dict(
        order='the D-023 audit comes before this reading is reported', qualifier=qualifier['marks'],
        roles=dict(number=got['reading'], reading=reading, qualifier=qualifier['roles'],
                   left=[work.row(('role', i))['name'] for i in got['left']],
                   role_set=got['role_set'], outside=got['outside'], merges=merges,
                   sets={f'set {n}': dict(
                       overall(its, W[n]), unanswered={r: gone(its.roles[r]) for r in READERS},
                       other={r: ol._share(its.roles[r].count(0), len(its.docs) - its.roles[r].count(None))
                              for r in READERS})
                         for n, its in sets.items() if its.asked}),
        candidates=rows, near_the_line=near_names,
        decided_on_set_2=[x['name'] for x in rows if x['decided_on_set'] == 2], person_check=person or NOT_MADE,
        beside=_beside(work, one, two, stands), spend={r: work.run(r).summary() for r in READERS},
        list_sha256=mz.ec.sha256(work.out/'list.json'))
    digest = work.publish('results.json', result)
    return dict(
        complete=True, results_sha256=digest, qualifier=qualifier['marks'],
        roles=dict(number=got['reading'], reading=reading, qualifier=qualifier['roles']),
        marks={str(x['number']): x['reading'] for x in rows if x['kind'] == 'mark'},
        outcomes={kind: dict(Counter(x['outcome'] for x in rows if x['kind'] == kind)) for kind in LIMITS},
        decided_on_set_2=len(result['decided_on_set_2']), near_the_line=len(near_names),
        person_check='made' if person else NOT_MADE, spend=result['spend'])


def marks(work, step, reader, path, client_of):
    """The check against MV-33's marker, beside the reading and never changing it."""
    if not (MV33_RECORD.is_file() and ms.on_main(MV33_RECORD)):
        raise SystemExit('refused: MV-33 is not read: its record does not stand on main')
    *_, got = work.settled()
    if not got['left']:
        raise SystemExit('refused: no role is left to check')
    roles = work.person_roles()
    by_number = {r['number']: r for r in roles}
    groups = {i: sorted({i, *(k for m in got['merges'] if m['passes'] and m['into'] == i for k in m['roles'])})
              for i in got['left']}
    fixed = {i: CROSSWALK[next(c['name'] for c in _mv41().LIST_1 if c['number'] == r['source_number'])]
             for i, r in by_number.items() if r['source'] == 'list 1' and r['source_number'] > 5}
    members = [i for i in by_number if any(i in its for its in groups.values())]  # each has a line of its own
    fixed = {i: x for i, x in fixed.items() if i in members}
    open_ = [i for i in members if i not in fixed]
    if step == 'briefs':
        old = '\n'.join(f"- {m['name']}: {m['definition']} Not: {m['not']}" for m in work.src.moves)
        new = '\n'.join(f"{i}. {by_number[i]['name']}: {by_number[i]['definition']} Test: {by_number[i]['test']}"
                        for i in open_)
        for k in (1, 2):
            work.text(f'crosswalk-{k}.txt', _filled(CROSS, old=old, new=new))
        return dict(complete=True, briefs=2, roles=len(open_))
    if step == 'crosswalk':
        names = {form(x): x for x in MOVES} | {'none': None}
        said = []
        for k, text in enumerate(work.replies(['crosswalk-1.reply.txt', 'crosswalk-2.reply.txt']) if open_ else (), 1):
            its = re.findall(r'^\s*(\d+)\s*\|\s*(.*?)\s*$', text, re.M)
            if sorted(int(n) for n, _ in its) != sorted(open_) or any(form(x) not in names for _, x in its):
                raise SystemExit(f'refused: crosswalk-{k}.reply.txt lacks a sound line for every role; the same '
                                 'session mends it')
            said.append({int(n): names[form(x)] for n, x in its})
        lines = fixed | {i: said[0][i] if said[0][i] == said[1][i] else None for i in open_}
        digest = work.publish('crosswalk.json', dict(lines={str(i): x for i, x in lines.items()}, groups={
            str(i): its for i, its in groups.items()}))
        return dict(complete=True, roles=len(lines), without_a_line=sum(x is None for x in lines.values()),
                    crosswalk_sha256=digest)
    crosswalk = work.held('crosswalk.json')
    if crosswalk is None:
        raise SystemExit('refused: the crosswalk is made before any of these requests')
    if step == 'ask':
        return work.send(reader, 'person', roles, [], client_of(reader))
    asked = {r: work.run(r).collected('person:roles', len(role_jobs(work.src.person, r))) for r in READERS}
    key, answer, _ = rp.saved_answer(MV33, path, PAGE)
    said = {tuple(key['items'][item]): move for item, (move, _) in rp.template_entries(answer, key['choices']).items()}
    drawn = {tuple(s['key']): s['drawn'] for s in json.loads((MV33/'freeze.json').read_bytes())['sections']}
    person = [said.get((drawn[k], i)) for k, i in rows_of(work.src.person)]
    if unknown := {x for x in person if x is not None} - {*MOVES, NONE}:
        raise SystemExit(f'refused: {len(unknown)} kinds of mark are no old move')
    figures = person_figures(asked, person, groups, {int(i): x for i, x in crosswalk['lines'].items()})
    digest = work.publish('person.json', dict(heading='The check against a person, added beside the reading', roles=[
        dict(x, name=by_number[i]['name'], number=i, lines={by_number[k]['name']: old for k, old in x['lines'].items()})
        for i, x in figures.items()],
        marked=sum(x is not None for x in person), sentences=len(person)))
    return dict(complete=True, roles=dict(Counter(x['state'] for x in figures.values())), person_sha256=digest)


def run(stage, step, root=ROOT, out=OUT, record_root=preregistration.DEFAULT_ROOT, *, reader_of=None, reader=None,
        number=1, file=None, models=None, classifier=None):
    plan, digest = _confirmed(root, out, record_root)
    work, reader_of = _Work(out, plan, digest), reader_of or Reader
    reader = step if stage in ('smoke', 'label') else reader
    sending = stage in ('smoke', 'label') or (stage, step) == ('marks', 'ask')
    if sending and reader not in READERS:
        raise SystemExit('refused: a sending stage names its reader, M or D')
    first, second = (reader, None) if stage in ('smoke', 'label') else READERS
    with mr._locked(out, first), mr._locked(out, second) if second else contextlib.nullcontext():
        if stage == 'candidates':
            return candidates(work)
        work.list  # every other stage waits for its hash on main
        if stage == 'smoke':
            return smoke(work, reader, reader_of(reader))
        if stage == 'label':
            return label(work, reader, number, reader_of(reader))
        if stage == 'revise':
            return revise(work, step)
        if stage == 'baselines':
            return baselines(work, step, file, models, classifier)
        if stage == 'marks':
            return marks(work, step, reader, file, reader_of)
        return read(work)


def main(argv=None):
    parser = argparse.ArgumentParser(description='MV-42: the candidate roles and marks, tested; see the docstring.')
    stages = parser.add_subparsers(dest='stage', required=True)
    sub = {name: stages.add_parser(name) for name in ('freeze', 'candidates', 'smoke', 'label', 'revise', 'baselines',
                                                      'marks', 'read')}
    sub['freeze'].add_argument('--given', type=Path, help='codebook hash, entries, price and tokens per byte, as JSON')
    sub['freeze'].add_argument('--baselines', type=Path, help='the list of ready models, as JSON')
    for name in ('smoke', 'label'):
        sub[name].add_argument('step', choices=tuple(READERS))
    sub['label'].add_argument('--set', dest='number', type=int, choices=(1, 2), default=1)
    sub['revise'].add_argument('step', choices=('briefs', 'same', 'settle'))
    sub['baselines'].add_argument('step', choices=('map', 'run'))
    sub['baselines'].add_argument('--file', type=Path, help='map: which class of which model for which candidate')
    sub['baselines'].add_argument('--models', type=Path, help='run: a folder with one folder a model, by its number')
    sub['marks'].add_argument('step', choices=('briefs', 'crosswalk', 'ask', 'score'))
    sub['marks'].add_argument('--reader', choices=tuple(READERS), help='ask: the reader')
    sub['marks'].add_argument('--file', type=Path, help="score: MV-33's saved answers")
    args = vars(parser.parse_args(argv))
    stage = args.pop('stage')
    if stage == 'freeze':
        snapshot = freeze(ROOT, OUT, args['given'], args['baselines'])
        result = {k: snapshot[k] for k in ('sealed', 'population', 'first_requests', 'bound', 'cap_usd')} | {
            'freeze_sha256': mz.ec.sha256(OUT/'freeze.json')}
    else:
        result = run(stage, args.pop('step', None), ROOT, OUT, preregistration.DEFAULT_ROOT, **args)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 2 if result.get('complete') is False else 0


if __name__ == '__main__':
    raise SystemExit(main())
