"""MV-41: which roles and marks do MV-40's open labels come to, and how do they differ from D-090's and D-091's?

The rule, the six prompts and the judges' brief are frozen in row MV-41 of ``docs/todo-09-corpus.md``. Caller: its own
command line, unwired by design (a discovery run) until step 2 runs it::

    python -m experiments.open_codebook freeze
    python -m experiments.open_codebook smoke | sort | merge | place [--operator]      # G, under its lease
    python -m experiments.open_codebook groups                                         # cpu:8, thread caps 8
    python -m experiments.open_codebook seal
    python -m experiments.open_codebook compare {judges,third,pass}                    # only ``pass`` asks G
    python -m experiments.open_codebook read

``freeze`` makes no request and runs before the record is reviewed. Every other stage refuses until the confirmed
record stands on ``origin/main`` as it stands here. G is a local language model and the judges are language models:
no person judges anything here, and a candidate is not a finding. The journal and the files beside it hold phrases and
names and are private; no stage prints a phrase, an entry's name or a listed category's, only counts and hashes.

The client, the lease and card rule, the journal and the freeze are MV-40's, run here from a private instance of
``open_labels`` with this row's alias, so that module and its record stay as they are. MV-40's changed rule on a lost
smoke (part 258) is not this row's: a lost smoke still stops it.

Memory: at most 12,028 answers and their vectors of 1,024 float32 are held at once, embedded in batches of 64. The
journal is appended and flushed per request. Each stage replays the journal from its start: a reply is found again by
its arm, try and number, and one whose prompt would now differ is refused.

Points the row leaves open, settled here before any request and before any phrase exists:

- **Settled by the planner after the review:** in filling rule (4), "a list 2 category already taken" means one and
  the same category; of several, the one with the most such answers is named (tie: the lower number).
- **Prompts.** The capital lines of the row's block ("SORT", "MERGE, for a" and so on) are its labels and are not sent.
- **Answers.** "Nothing" is no answer under a either. Phrases and wordings are made for a and b apart. A sentence "has
  an a" if its a is an answer, and "has a b line" if one was read, "nothing" included; a share counts only sentences
  that stand in its denominator.
- **Half left out.** Under "for a only", or where b has no group or no readable category, a group or phrase that
  belongs to b has nowhere to go: the group goes to no merge, the phrase "fits none".
- **SORT.** A group given twice with one letter counts as doubled, with two letters as missing.
- **MERGE.** Only the row's two grounds make a reply unreadable. A line without four parts is passed over, as is one
  whose name or definition is empty (counted), and its groups show as missing. A last part that is no list of numbers
  gives its line no group (counted): a category is then dropped, the last line ignored, and groups that so lack a place
  are missing. Categories without a group are dropped before the rules are tried. A number given twice in one category
  is doubled too. Names are compared without case. Each of the two passes beside is asked once; an unreadable one is
  given as such. In their ``ari`` the last line is a class; a half of one group has none.
- **PLACE.** In a cut reply nothing parses. Two equal lines for a phrase are one answer; a line that repeats a number
  gives it once. First tries are split near equal, later tries are cut at 20. Moved phrases are asked after their own
  half, with three tries of their own.
- **Lines left out of b** (the planner's decision under MV-40, part 258, and issuecomment-7680398604). A mark's share
  counts over the sentences with a b line, so lines left out raise it. ``read`` gives for each annotator the sentences
  without a b line, by MV-40's four reasons, over the sentences it gave an a, "an a" as under *Answers*; where that is
  over 0.10 for either, the words "b-lines missing for over 0.10" stand with it. The whole figure is in
  ``results.json``; both shares and the words stand in every row of ``comparison.json`` and ``candidates.json`` that
  gives a mark's share. The sealed codebook does not hold them. They decide nothing.
- **Shares by half** are by the question the answer was given to. "Fits none" is of the answers placed in either half
  or fitting none; "unplaced" and "moved" are of all its answers.
- **b not sealed.** Its bars are read first, then a's with every X as "fits none". Where b is sealed but no mark has a
  mean share of 0.01, so that none can go on, marks are treated as under "for a only". The words "marks from the lists
  only" stand, as the row says, wherever b gave no entry that goes on: also where its marks were looked at and the
  limit of 10 cut them off. ``marks_looked_at`` in the result tells the two apart; ``candidates.json`` names the cut.
- **A stopped seal.** Where a stop left ``codebook.json`` without ``seal.json``, ``seal`` makes the codebook again and
  writes the seal only if the file is the same byte for byte; a differing one is refused and left as it is.
- **Examples and vectors** use the vectors as clustered. "One annotator's" is either annotator's. The codebook keeps a
  sentence's place (document, section, number in it) and not its text. Entries are numbered roles first, then marks.
- **Where the seal's hashes stand on main.** ``compare`` looks for both in any file under ``docs/`` of origin/main.
  MV-42's record is any confirmed record whose ``row`` is "MV-42" and which stands on main byte for byte.
- **List 1** keeps D-090's own order for its nine, since rule (3) fills in it. Its 14 roles and 5 marks are numbered 1
  to 19 and have no scheme's name above them.
- **List 2** was not opened by the lane that wrote this module, only hashed. ``prior_list`` reads ``scheme``, ``name``,
  ``definition``, ``kind`` and ``rest`` from the file's one list, and refuses on other counts than the row's 81, 25 and
  22 or other rest classes than the 44 and 106 the review of PR #1344 names. Whoever may open the file should try it.
- **Judges.** Each gets its two briefs in turn, list 1 first. A reply that lacks a category, gives one twice, names an
  entry that is not there or of the other kind, or has the wrong number of entries for its verdict is refused whole.
  The third session gets one brief a list with every category the two differ on, and the lines ``THIRD`` puts under it;
  the two answers stand in the alphabet's order.
- **Step F's pass** asks the phrases as step D left them: one moved, and not given back by a second X, is asked in the
  other half. Any phrase of a sentence there counts for it. Shares are over the sentences of step E's.
- **Filling.** Rule (4) weighs answers, not phrases; a category cut off by the limit has taken no place.
- **Beside:** MV-23's and MV-27's figures are given with the list 1 category they tried, and so with its entries.
- **Losses.** A request lost in transport ends the command with ``waiting:``, counts toward the cap and not toward the
  three tries; a lost smoke stops the row. A lane that loses the same request twice stops and reports, as the review of
  PR #1343 asks. The lane records the model's context size and unloads the model, not this module.
- **The operator's documents** come last, after step F's pass, so that they take no request from the row's own. Their
  replies stand in the same journal under arms of their own and count toward the cap.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from experiments import move_reports as mr
from experiments import move_segments as ms
from experiments import moves_inventory as mi
from experiments import moves_reader_budget as budget
from experiments import moves_reader_local as mv18
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import open_labels as ol
from experiments import preregistration
from service.vectors import Level

GATE, NAME = 'open_codebook', 'codebook'
ALIAS = 'c0.granite-4.1-30b'
ROOT, SOURCE, OUT = ol.ROOT, ol.OUT, ol.OUT.with_name('mv41-r313')
LIST_2 = Path(__file__).parents[1]/'docs/research/prior-schemes-r313.json'
MODEL_DIR = Path('~/.cache/embed-write/models/bge-m3').expanduser()
MODEL_FILES = ('model.onnx', 'model.onnx.data', 'tokenizer.json')
CAP, PLACE_MAX, ATTEMPTS = 1600, 1000, 3
KS, SEEDS, THREADS, BATCH = dict(a=(30, 45, 60), b=(20, 30, 45)), range(10), 8, 64
NUMBER_SEED, BESIDE_SEEDS, TRY_SEEDS, JUDGE_SEEDS = 41000, (41001, 41002), (41003, 41004), (41005, 41006)
SHOWN, PER_REQUEST, MAX_CATEGORIES, MAX_MARKS, REPAIRS_BAR = 12, 20, 20, 3, .10
UNPLACED_BAR, NONE_BAR, FULL, LOW, MIN_ROLES = .10, .30, .03, .01, 4
LIMITS = dict(role=14, mark=10)
B_LINES = dict(over=.10, of='the sentences the annotator gave an a', words='b-lines missing for over 0.10')
PRIOR, RESTS = dict(role=81, mark=25, neither=22), (44, 106)
HALVES, OTHER, KIND = ('a', 'b'), dict(a='b', b='a'), dict(a='role', b='mark')
ARMS = tuple(ol.ALIASES)

READINGS = ('the phrases cannot be sorted by this model', 'the open labels give no usable roles',
            'a candidate codebook: <n> roles and <m> marks found by discovery go on')
LEADS_TO = ('the planner decides', 'the planner decides', 'MV-42')
QUALIFIER = ("made by a local language model from two local language models' phrases on 33 documents; no expert or "
             'operator judgment; a candidate is not a finding')
JUDGED_BY = 'verdicts of language models on wording alone'
LINES = dict(missed='in the open labels, missed by the merge', under='in the open labels, under the share',
             absent='not in the open labels')

PROMPTS = {
    'sort': '''\
Readers of many documents were asked two questions about single sentences.
A: What is this sentence doing for the reader?
B: What else is notable about how it's written?
Below are numbered groups of their answers. Each shows the number of answers in it and some of them.

For each group, say which question its answers fit: A if they say what a sentence does, B if they say how it is \
written, N if they say neither or have nothing in common.

Reply with one line per group, "<n>: A", "<n>: B" or "<n>: N", and nothing else.

{groups}''',
    'merge_a': '''\
Readers of many documents said in their own words what single sentences do for the reader. Their answers were put \
into numbered groups by likeness. Each group shows the number of answers in it and some of them. The grouping is \
rough: two groups may say the same thing.

Put the groups together into kinds of sentence, by what the sentence does for the reader and not by topic.
- Put groups together when they say the same thing in other words.
- Keep them apart when they do not, also when one of them is small.
- Two kinds must differ enough for a careful reader to tell which one a sentence belongs to.
- Use every group number once. A group that fits no kind goes on the last line.
- Make at most 20 kinds.

Reply with one line per kind and nothing else, four parts with "|" between them:
<name, one to three words> | <definition, one sentence> | <a yes/no question that starts with "Does it" and can be \
answered from the sentence and its section> | <group numbers with commas between them>
The last line is: none | - | - | <group numbers, or ->

{groups}''',
    'merge_b': '''\
Readers of many documents said in their own words what is notable about how single sentences are written. Their \
answers were put into numbered groups by likeness. Each group shows the number of answers in it and some of them. \
The grouping is rough: two groups may say the same thing.

Put the groups together into features of writing, by how the sentence is written and not by topic. One sentence can \
have several features.
- Put groups together when they say the same thing in other words.
- Keep them apart when they do not, also when one of them is small.
- A careful reader must be able to say yes or no to each feature for any sentence.
- Use every group number once. A group that fits no feature goes on the last line.
- Make at most 20 features.

Reply with one line per feature and nothing else, four parts with "|" between them:
<name, one to three words> | <definition, one sentence> | <a yes/no question that starts with "Does it" and can be \
answered from the sentence and the ones beside it> | <group numbers with commas between them>
The last line is: none | - | - | <group numbers, or ->

{groups}''',
    'place_a': '''\
Below are numbered kinds of sentence, by what the sentence does for the reader, and then a list of answers. Each \
answer was given by a reader who was asked what one sentence does.

For each answer, give the number of the kind it fits best. Give 0 if it fits none. Give X if it only says how the \
sentence is written, not what it does.

Reply with one line per answer, "<answer number>: <kind number, 0 or X>", and nothing else.

KINDS
{kinds}

ANSWERS
{answers}''',
    'place_b': '''\
Below are numbered features of writing, and then a list of answers. Each answer was given by a reader who was asked \
what is notable about how one sentence is written.

For each answer, give the numbers of the features it names, at most three, with commas between them. Give 0 if it \
names none. Give X if it only says what the sentence does for the reader, not how it is written.

Reply with one line per answer, "<answer number>: <feature numbers, 0 or X>", and nothing else.

FEATURES
{features}

ANSWERS
{answers}''',
    'again': '''\
Below are numbered kinds of sentence, by what the sentence does for the reader, and then a list of answers. Each \
answer was given by a reader who was asked what one sentence does.

For each answer, give the numbers of the kinds it fits, the best first, at most three, with commas between them. \
Give 0 if it fits none.

Reply with one line per answer, "<answer number>: <kind numbers or 0>", and nothing else.

KINDS
{kinds}

ANSWERS
{answers}''',
}

BRIEF = '''\
You compare two lists of categories for sentences. ENTRIES is the first list, LISTED the second. Judge by the \
wording of the names, definitions and questions alone. Do not look for where a list comes from, and do not open any \
other file.

For each category in LISTED give one verdict and the numbers of the entries it rests on:
- same: one entry asks the same thing. A careful reader would say yes to both for nearly the same sentences.
- part: one entry is wider and holds all of it.
- spread: one or more entries each hold a part of it, and none holds all of it.
- none: no entry holds any real part of it.
Take the first verdict that is true, in that order. Compare roles with roles and marks with marks.

Reply with one line per category and nothing else:
<listed number> | <same, part, spread or none> | <entry numbers with commas between them, or -> | <reason, at most \
20 words>

ENTRIES
{entries}

LISTED
{listed}'''


# Put under the brief for the third session, which takes one of two answers; the brief itself is unchanged.
THIRD = '''

TWO ANSWERS
Each category in LISTED has been given two answers, shown below. For each category take one of the two as it stands, \
with its verdict and its entry numbers, and no third one.

{answers}'''


def _listed():
    """List 1: the loop manager's five and D-090's nine roles, then D-091's five marks; the question is the test."""
    roles = (
        ('recommend', 'Does it say what should be done, or advise for or against something?',
         'Says what should be done, or advises for or against something.'),
        ('sequence', 'Does it place events or steps in their order in time?',
         'Places events or steps in their order in time.'),
        ('causal claim', 'Does it state that one thing brings about, changes or prevents another?',
         'States that one thing brings about, changes or prevents another.'),
        ('illustrate', 'Does it give one concrete case of something general?',
         'Gives one concrete case of something general.'),
        ('assumption',
         'Does it state something taken as given, without showing it, on which other statements rest?',
         'States something taken as given, without showing it, on which other statements rest.'),
        ('set-up', 'Does it tell the reader what the text or the coming part is about, why that matters, or what the '
         'text will do, without yet giving the content?',
         'Tells the reader what the text or the coming part is about, why that matters, or what the text will do, '
         'without yet giving the content.'),
        ('describe', 'Does it say what something is, how it is made up, or what holds in general?',
         'Says what something is, how it is made up, or what holds in general.'),
        ('method', 'Does it say how the work behind the text was done or is to be done, a step, procedure or choice '
         'made to obtain, make or test something (not an act of the people or things the text is about)?',
         'Says how the work behind the text was done or is to be done, a step, procedure or choice made to obtain, '
         'make or test something (not an act of the people or things the text is about).'),
        ('result', 'Does it state what was observed, measured, found or happened in a particular case?',
         'States what was observed, measured, found or happened in a particular case.'),
        ('explain', 'Does it give the reason, cause or mechanism of something?',
         'Gives the reason, cause or mechanism of something.'),
        ('limit', 'Does it restrict another statement nearby by giving the condition, exception or assumption under '
         'which that statement holds?',
         'Restricts another statement nearby by giving the condition, exception or assumption under which that '
         'statement holds.'),
        ('counter', 'Does it set itself against another statement nearby, as a contrast, an objection or a '
         'counterpoint to it?',
         'Sets itself against another statement nearby, as a contrast, an objection or a counterpoint to it.'),
        ('conclude', "Does it state a judgment, summary or recommendation of the writer's own that a reader could "
         'dispute?',
         "States a judgment, summary or recommendation of the writer's own that a reader could dispute."),
        ('reference', "Does it stand outside the running text as part of the document's apparatus: a title, credit, "
         'notice, navigation, caption, a line that only introduces a list, or an entry in a list of sources (not a '
         'sentence of the running text that names or cites a source)?',
         "Stands outside the running text as part of the document's apparatus: a title, credit, notice, navigation, "
         'caption, a line that only introduces a list, or an entry in a list of sources (not a sentence of the '
         'running text that names or cites a source).'))
    marks = (
        ('hedged', 'Does the writer signal uncertainty about what the sentence says (may, likely, suggests)?',
         'The writer signals uncertainty about what the sentence says (may, likely, suggests).'),
        ('boosted', 'Does the writer put more certainty or force into the sentence than the plain statement needs '
         '(clearly, proves, undoubtedly, always)?',
         'The writer puts more certainty or force into the sentence than the plain statement needs (clearly, proves, '
         'undoubtedly, always).'),
        ('cites a source', 'Does the sentence attribute what it says to another document, person or dataset, by '
         'naming it or by a reference mark?',
         'The sentence attributes what it says to another document, person or dataset, by naming it or by a '
         'reference mark.'),
        ('quantified', 'Does the sentence state a number, a measurement or a range as part of what it says?',
         'The sentence states a number, a measurement or a range as part of what it says.'),
        ('evaluative', 'Does the writer judge how good, bad, important or desirable something is, or say what should '
         'be done, rather than state how it is?',
         'The writer judges how good, bad, important or desirable something is, or says what should be done, rather '
         'than states how it is.'))
    rows = [('role', *r) for r in roles] + [('mark', *m) for m in marks]
    return tuple(dict(number=i, kind=kind, name=name, test=test, definition=definition)
                 for i, (kind, name, test, definition) in enumerate(rows, 1))


LIST_1 = _listed()
FIVE = range(1, 6)  # the loop manager's, in list 1; the others are D-090's and D-091's
# What earlier rows found for something close to a category of list 1: shares with M and D, kappa(M, D). MV-23's are
# of half B's unsettled sentences (docs/discovery/move-categories-r313.md), MV-27's of its 1,531 sentences.
PUBLISHED = {'sequence': dict(row='MV-23', share=[.037, .048], kappa=.615, note='tried as narrate'),
             'illustrate': dict(row='MV-23', share=[.064, .048], kappa=.567),
             'method': dict(row='MV-23', share=[.021, .021], kappa=.624),
             'hedged': dict(row='MV-23', share=[.032, .011], kappa=.368),
             'cites a source': dict(row='MV-23', share=[.021, .032], kappa=.624),
             'evaluative': dict(row='MV-23', share=[.011, .037], kappa=.657),
             'limit': dict(row='MV-27', share=[.039, .052], kappa=.551, note='with counter, as one move'),
             'counter': dict(row='MV-27', share=[.039, .052], kappa=.551, note='with limit, as one move')}


# --- the private instance of MV-40's module -----------------------------------------------------------------------

_own = budget._private_module(ol)  # its client, lease and card rule, journal, freeze and confirmation, for this row


def _client():
    """MV-20's local client once more, for G: ZP-13's rule for card c0, and no alias but G's."""
    client = _own._second_client()

    def check_alias(alias):
        if mv18.zrl.check_alias(alias) != ALIAS:
            raise SystemExit(f'refused: this client asks only {ALIAS}')
        return alias
    client.check_alias = check_alias
    return client


CLIENT = _client()
_own.GATE, _own.ALIASES, _own.CLIENTS = GATE, {'G': ALIAS}, {'G': CLIENT}
_own._build, _own._module_hash = lambda root: _build(root), lambda: mz.ec.sha256(__file__)


# --- prompts ------------------------------------------------------------------------------------------------------

def _filled(template, **fields):
    return re.sub(r'\{(\w+)\}', lambda m: fields[m[1]], template)


def check_words():
    for name, prompt in PROMPTS.items():
        if found := ol.hits(re.sub(r'\{\w+\}', '', prompt)):
            raise SystemExit(f'refused: prompt {name} fails the word test on {found}')


def _group_lines(groups):
    return '\n'.join(f"{g['number']}. [{g['answers']}] {'; '.join(g['shown'])}" for g in groups)


def sort_prompt(groups):
    return _filled(PROMPTS['sort'], groups=_group_lines(groups))


def merge_prompt(half, groups):
    return _filled(PROMPTS[f'merge_{half}'], groups=_group_lines(groups))


def place_prompt(which, kinds, texts):
    """``which``: a, b or again; ``kinds``: the categories shown, numbered from 1."""
    shown = '\n'.join(f"{i}. {k['name']}: {k['definition']}" for i, k in enumerate(kinds, 1))
    answers = '\n'.join(f'{i}. {text}' for i, text in enumerate(texts, 1))
    return _filled(PROMPTS['again' if which == 'again' else f'place_{which}'], kinds=shown, features=shown,
                   answers=answers)


def smoke_prompts():
    """The six prompts at full size on invented phrases of twelve words about putting a shelf together."""
    does = ('gives the next action', 'shows where to find', 'warns about damage to', 'greets and thanks for',
            'lists the tools for', 'names the finished look', 'tells how long takes', 'offers another way with',
            'asks to check again', 'repeats an earlier step', 'says who can help', 'gives the size of',
            'compares old and new', 'tells what comes after', 'says why care helps')
    looks = ('speaks directly to you', 'uses very short words', 'joins many small clauses', 'puts the verb first',
             'repeats the same word', 'leaves out the subject', 'asks a question about', 'uses an exclamation for',
             'writes numbers as digits', 'uses a playful tone', 'puts text in brackets', 'uses capital letters for',
             'compares to an animal', 'uses an old-fashioned word', 'lists things with commas')
    things = ('the long side board', 'the four short screws', 'the small metal bracket', 'the upper wooden shelf',
              'the thin back panel', 'the round plastic feet', 'the flat paper sheet', 'the second glass door',
              'the narrow bottom rail', 'the loose corner piece')
    places = ('near the left corner', 'on the kitchen floor', 'beside the open box', 'under the middle plank',
              'behind the heavy frame', 'above the lower rail', 'along the outer edge')

    def phrases(openings, groups):
        """``groups`` groups of 12 phrases, each of one opening."""
        per = groups // len(openings)
        return [[f'{opening} {things[(g * 12 + i) % 7]} {places[(g * 12 + i) // 7]}' for i in range(12)]
                for opening in openings for g in range(per)]
    groups = [(half, shown) for half, openings, n in (('a', does, 60), ('b', looks, 45))
              for shown in phrases(openings, n)]
    order = np.random.default_rng(NUMBER_SEED).permutation(len(groups))
    groups = [dict(number=n, half=groups[i][0], answers=12 + 7 * n % 90, shown=groups[i][1])
              for n, i in enumerate(order, 1)]

    def kinds(openings, n):
        pairs = [(o, thing) for thing in things for o in openings][:n]
        return [dict(name=' '.join([o.split()[0], *thing.split()[-2:]]), definition=f'The sentence {o} {thing}.')
                for o, thing in pairs]

    def answers(half):
        return [g['shown'][n % 12] for n, g in enumerate(groups) if g['half'] == half][:PER_REQUEST]
    return [('sort', sort_prompt(groups)), *((f'merge_{h}', merge_prompt(h, [g for g in groups if g['half'] == h]))
                                             for h in HALVES),
            ('place_a', place_prompt('a', kinds(does, 20), answers('a'))),
            ('place_b', place_prompt('b', kinds(looks, 20), answers('b'))),
            ('again', place_prompt('again', kinds(does, 137), answers('a')))]


# --- step A -------------------------------------------------------------------------------------------------------

def wordings(raws):
    """{normal form: its most frequent raw answer, spaces collapsed; of equals the first of the alphabet}."""
    counts = defaultdict(Counter)
    for raw in raws:
        counts[ol.normal(raw)][' '.join(raw.split())] += 1
    return {phrase: min(c, key=lambda text: (-c[text], text)) for phrase, c in counts.items()}


def answers_of(answers):
    """{half: every answer as its annotator, sentence, phrase and raw text}, L's before E's, in the sentences' order."""
    return {half: [dict(arm=arm, sentence=i, phrase=ol.normal(raw), raw=raw) for arm in ARMS
                   for i, raw in enumerate(answers[arm][at])
                   if raw is not None and ol.normal(raw) and not ol.is_nothing(raw)]
            for at, half in enumerate(HALVES)}


def best(tables):
    """(k, the seed's index, each k's stability) from each k's table of ``ari`` between the seeds."""
    stability = {k: float(np.median(m[np.triu_indices(len(m), 1)])) for k, m in tables.items()}
    k = max(tables, key=lambda k: (stability[k], k))
    others = (tables[k].sum(1) - np.diag(tables[k])) / (len(tables[k]) - 1)
    return k, int(np.argmax(others)), stability


def grouping(X, ks):
    """The labels of the k and seed the rule takes, with every k's best labels beside."""
    labels = {k: [mi.kmeans(X, k, seed) for seed in SEEDS] for k in ks}
    tables = {}
    for k, its in labels.items():
        m = tables[k] = np.eye(len(its))
        for i, j in combinations(range(len(its)), 2):
            m[i, j] = m[j, i] = mi.ari(its[i], its[j])
    k, at, stability = best(tables)
    return dict(k=k, seed=list(SEEDS)[at], labels=labels[k][at], stability=stability,
                each={k: labels[k][best({k: tables[k]})[1]] for k in ks})


def numbered(labels):
    """The groups of both halves, a's first and each by its lowest row, in their drawn order and numbered from 1."""
    listed = []
    for half in labels:
        rows = defaultdict(list)
        for i, label in enumerate(labels[half]):
            rows[int(label)].append(i)
        listed += [(half, its) for its in sorted(rows.values())]
    order = np.random.default_rng(NUMBER_SEED).permutation(len(listed))
    return [dict(number=n, half=listed[i][0], rows=listed[i][1]) for n, i in enumerate(order, 1)]


def shown(rows, phrases, X):
    """The up to 12 phrases G sees of a group: most answers, then nearest to the group's mean, then the alphabet."""
    rows = list(rows)
    distance = ((X[rows] - X[rows].mean(0)) ** 2).sum(1)
    counts, nearest = Counter(), {}
    for row, d in zip(rows, distance):
        counts[phrases[row]] += 1
        nearest[phrases[row]] = min(float(d), nearest.get(phrases[row], math.inf))
    return sorted(counts, key=lambda p: (-counts[p], nearest[p], p))[:SHOWN]


def embedded(texts):
    got = mz.ec.embed(mz.ec.bge_m3(MODEL_DIR, threads=THREADS), texts, Level.SENTENCE, batch_size=BATCH)
    return np.array([v.values for v in got], np.float32)


def read_results(digest):
    """MV-40's ``read``, only under its confirmed freeze and with its third reading."""
    path = SOURCE/'results.json'
    if not path.is_file():
        raise SystemExit('refused: MV-40 has no reading')
    got = json.loads(path.read_bytes())
    if (got.get('row'), got.get('freeze_sha256'), got.get('number')) != ('MV-40', digest, 3):
        raise SystemExit("refused: MV-40's reading is not its third, or of another freeze")
    return got


def annotated(root, record_root):
    """MV-40's sentences in the order of its freeze, and both annotators' a and b on them."""
    plan, digest = ol._confirmed(root, SOURCE, record_root)
    got = read_results(digest)
    work = ol._Run(SOURCE, digest, plan.jobs)
    where = [(job.section, at) for job in plan.jobs for at in range(*job.chunk)]
    return dict(
        sentences=[dict(section=list(section), position=at, area=row['area'])
                   for (section, at), row in zip(where, plan.rows, strict=True)],
        answers={arm: ol._collected(work, 'corpus', arm, plan.jobs) for arm in ARMS},
        only_a='for a only' in got['reading'],
        b_missing={arm: got['annotators'][arm]['lines_that_did_not_parse']['b'] for arm in ARMS},
        inputs=dict(freeze=digest, results=mz.ec.sha256(SOURCE/'results.json'),
                    journal=mz.ec.sha256(SOURCE/'requests-corpus.jsonl')))


def _number(x):
    return None if x is None or math.isnan(x) else float(x)


def groups(root, out, digest, record_root):
    """Step A: embed, group and number the answers; writes the private ``groups.json`` and the vectors."""
    if (out/'groups.json').exists():
        raise SystemExit('refused: groups.json exists')
    given = annotated(root, record_root)
    answers, sentences = answers_of(given['answers']), given['sentences']
    if given['only_a']:
        answers['b'] = []
    words, labels, vectors, beside = {}, {}, {}, {}
    for half in HALVES:
        rows = answers[half]
        words[half] = wordings(x['raw'] for x in rows)
        if not rows:
            labels[half] = np.zeros(0, int)
            continue
        listed = sorted(words[half])
        at = {phrase: i for i, phrase in enumerate(listed)}
        X = embedded([words[half][p] for p in listed])[[at[x['phrase']] for x in rows]]
        arms = np.array([ARMS.index(x['arm']) for x in rows])
        vectors[half] = mi.centre(X, arms)
        got = grouping(X, KS[half])
        labels[half] = got['labels']
        of = dict(annotator=arms, document=[sentences[x['sentence']]['section'][0] for x in rows],
                  area=[sentences[x['sentence']]['area'] for x in rows])
        beside[half] = dict(answers=len(rows), phrases=len(listed), k=got['k'], seed=got['seed'], each={k: dict(
            stability=got['stability'][k], sizes=sorted(Counter(map(int, its)).values(), reverse=True),
            nmi={name: _number(mi.nmi(its, values)) for name, values in of.items()}) for k, its in
            got['each'].items()})
    listed = numbered(labels)
    for g in listed:
        rows = answers[g['half']]
        for row in g['rows']:
            rows[row]['group'] = g['number']
        g['answers'] = len(g['rows'])
        g['shown'] = [words[g['half']][p] for p in
                      shown(g.pop('rows'), [x['phrase'] for x in rows], vectors[g['half']])]
    for half, X in vectors.items():
        np.save(out/f'vectors-{half}.npy', X)
    mt._publish(out/'groups.json', dict(
        row='MV-41', freeze_sha256=digest, inputs_sha256=given['inputs'], only_a=given['only_a'],
        vectors_sha256={half: mz.ec.sha256(out/f'vectors-{half}.npy') for half in vectors},
        thread_caps={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
        lease_id=os.environ.get('GQ_LEASE'), sentences=sentences,
        b_missing=given['b_missing'],
        b_lines={arm: [i for i, b in enumerate(given['answers'][arm][1]) if b is not None] for arm in ARMS},
        answers={half: [{k: x[k] for k in ('arm', 'sentence', 'phrase', 'group')} for x in rows]
                 for half, rows in answers.items()}, wordings=words, groups=listed, beside=beside))
    return dict(complete=True, groups={half: sum(g['half'] == half for g in listed) for half in HALVES},
                beside=beside)


def _held(out):
    path = out/'groups.json'
    if not path.is_file():
        raise SystemExit('refused: the stage groups comes first')
    return json.loads(path.read_bytes())


# --- replies ------------------------------------------------------------------------------------------------------

_MARK = re.compile(r'^(?:[-+•]|\*(?!\*))\s+')
_QUOTES = '"\'`*_“”‘’ '


def _lines(text):
    """(a reply's lines without blank ones, code fences and list marks; how many were so changed or left out)."""
    out, dressed = [], 0
    for line in text.splitlines():
        line = line.strip()
        if line.startswith('```'):
            dressed += 1
        elif line:
            bare = _MARK.sub('', line)
            dressed += bare != line
            out.append(bare)
    return out, dressed


def _plain(text):
    """The lines of a reply that holds numbers and letters only, without quotes and bold."""
    out, dressed = _lines(text)
    bare = [re.sub(r'["`*_“”]', '', line).strip() for line in out]
    return bare, dressed + sum(a != b for a, b in zip(out, bare))


def parse_sort(text, numbers):
    """Which half each group belongs to (None: neither); a missing one is not in it."""
    lines, dressed = _plain(text)
    found, shown_, unknown = defaultdict(list), set(numbers), 0
    for line in lines:
        if m := re.fullmatch(r'(\d+)\s*:\s*([ABN])\.?', line, re.I):
            if int(m[1]) in shown_:
                found[int(m[1])].append(m[2].upper())
            else:
                unknown += 1
    half = {n: dict(A='a', B='b', N=None)[its[0]] for n, its in found.items() if len(set(its)) == 1}
    missing, doubled = len(shown_) - len(half), sum(len(found[n]) > 1 for n in half)
    return dict(half=half, repairs=dict(missing=missing, doubled=doubled, not_shown=unknown, dressed=dressed),
                readable=missing + doubled == 0 or (missing + doubled) / len(shown_) <= REPAIRS_BAR)


def _numbers(cell):
    """The numbers of a list; [] for "-", None for anything else."""
    if cell in ('-', '–', '—', ''):
        return []
    return [int(x) for x in re.findall(r'\d+', cell)] if re.fullmatch(r'\d+(?:\s*,\s*\d+)*\s*[,.]?', cell) else None


def parse_merge(text, numbers):
    """The categories of a reply with their groups, the groups on its last line, and every repair counted."""
    lines, dressed = _lines(text)
    rows = []
    for line in lines:
        if line.startswith('|') or line.endswith('|'):
            line, dressed = line.strip('|'), dressed + 1
        raw = [x.strip() for x in line.split('|')]
        if len(raw) != 4:
            continue
        cells = [x.strip(_QUOTES) for x in raw]
        dressed += cells != raw
        cells[0], changed = re.subn(r'^\d+[.)]\s+', '', cells[0])
        rows.append(cells)
        dressed += changed
        if all(re.fullmatch(r':?-{3,}:?', x) for x in raw) or (
                len(rows) == 1 and cells[0].casefold() != 'none' and cells[3] and not cells[2].startswith('Does it')
                and not re.search(r'\d|^[-–—]$', cells[3])):
            rows.pop()  # a table's rule, or its head
            dressed += 1
    shown_, taken, repairs = set(numbers), set(), Counter(dressed=dressed)
    twice, categories, none = set(), [], []
    for last in (False, True):  # the last line only after every category, wherever it stands
        for name, definition, test, cell in rows:
            if (name.casefold() == 'none') != last:
                continue
            if not last and not (name and definition):
                repairs['incomplete'] += 1
                continue
            given = _numbers(cell)
            repairs['no_list'] += given is None
            mine = []
            for n in given or ():
                if n not in shown_:
                    repairs['not_shown'] += 1
                elif n in taken:
                    twice.add(n)
                else:
                    taken.add(n)
                    mine.append(n)
            if last:
                none += mine
            elif mine:
                categories.append(dict(name=name, definition=definition, test=test, groups=mine))
            elif given is not None:
                repairs['emptied'] += 1
    missing = sorted(shown_ - taken)
    repairs.update(missing=len(missing), doubled=len(twice))
    names = [' '.join(c['name'].casefold().split()) for c in categories]
    broken = (len(categories) > MAX_CATEGORIES or len(set(names)) < len(names)
              or any(not c['test'].startswith('Does it') for c in categories))
    return dict(categories=categories, none=sorted(none + missing),
                repairs={k: repairs[k] for k in ('missing', 'doubled', 'not_shown', 'emptied', 'no_list', 'incomplete',
                                                 'dressed')},
                readable=not broken and (len(missing) + len(twice)) / len(shown_) <= REPAIRS_BAR)


def parse_place(text, n, kinds, which):
    """For each of the n answers: the numbers of its kinds, () for none, 'X', or None where it stays unplaced."""
    most = 1 if which == 'a' else MAX_MARKS
    found = defaultdict(set)
    for line in _plain(text)[0]:
        if not (m := re.match(r'(\d+)\s*:\s*(.*)', line)):
            continue
        said, got = m[2].strip().rstrip('.'), None
        if said.upper() == 'X':
            got = 'X' if which != 'again' else None
        elif re.fullmatch(r'\d+(?:\s*,\s*\d+)*', said):
            given = [int(x) for x in said.split(',')]
            if given == [0]:
                got = ()
            elif len(given) <= most and all(1 <= x <= kinds for x in given):
                got = tuple(dict.fromkeys(given))
        found[int(m[1])].add(got)
    return [next(iter(found[i])) if len(found[i]) == 1 else None for i in range(1, n + 1)]


# --- sending ------------------------------------------------------------------------------------------------------

class _Unasked(Exception):
    """A reply that is not in the journal, in a stage that does not ask for it."""


class _Capped(Exception):
    """The cap is reached."""


class _Run(_own._Run):
    """The journal under one freeze and one cap, replayed from its start; ``asks``: the arms this stage may ask."""
    def __init__(self, out, digest, asks=()):
        self.out, self.digest, self.reader, self.asks = out, digest, None, asks
        self.events = {NAME: mr._events(out, NAME, digest)}
        self.held = {(e['arm'], e['attempt'], e['job']): e for e in self.of(NAME, 'outcome')}

    def reply(self, arm, attempt, job, text):
        """The reply to one request, from the journal or from G."""
        about = dict(arm=arm, attempt=attempt, job=job, prompt_sha256=hashlib.sha256(text.encode()).hexdigest())
        if held := self.held.get((arm, attempt, job)):
            if held['prompt_sha256'] != about['prompt_sha256']:
                raise SystemExit(f'refused: {arm} {attempt}/{job} was asked otherwise in the journal')
            return held['reply']
        if arm not in self.asks:
            raise _Unasked(arm)
        if self.used() >= CAP:
            raise _Capped
        got = self.request(NAME, text, **about)
        words = '' if got['cut'] else got['text'] or ''
        self.write(NAME, 'outcome', **about, reply=words, cut=got['cut'], seconds=got['seconds'],
                   words=len(text.split()), prompt_tokens=self.reader.tokens)
        self.held[arm, attempt, job] = self.events[NAME][-1]
        return words

    def begun(self, *arms):
        return any(e['arm'] in arms for e in self.of(NAME, 'sent'))

    def check(self, sending):
        """Stop where a smoke failed or a prompt was refused for its length, and before the smokes passed."""
        if self.of(NAME, 'refused'):
            raise SystemExit('stopped: a request was refused for length; the planner decides')
        passed = {e['arm'] for e in self.of(NAME, 'smoked') if e['passed']}
        if any(e['arm'].startswith('smoke_') and e['arm'] not in passed for e in self.of(NAME, 'sent')):
            raise SystemExit('stopped: a smoke did not pass; the planner decides through a new reviewed freeze')
        if sending and len(passed) < len(PROMPTS):
            raise SystemExit('refused: the smoke of all six prompts comes first')

    def smoke(self):
        self.check(False)
        for name, text in smoke_prompts():
            arm = f'smoke_{name}'
            if self.begun(arm):
                continue
            reply = self.reply(arm, 1, 0, text)
            numbers = [int(n) for n in re.findall(r'^(\d+)\. \[\d+\] ', text, re.M)]
            if name == 'sort':
                parsed = parse_sort(reply, numbers)['readable']
            elif name.startswith('merge'):
                parsed = parse_merge(reply, numbers)['readable']
            else:
                kinds = len(re.findall(r'^\d+\. ', text.split('\n\nANSWERS\n')[0], re.M))
                parsed = None not in parse_place(reply, PER_REQUEST, kinds, name.removeprefix('place_'))
            held = self.held[arm, 1, 0]
            whole = held['prompt_tokens'] is None or held['prompt_tokens'] >= held['words']
            self.write(NAME, 'smoked', arm=arm, parsed=parsed, whole=whole, passed=parsed and whole)
            self.check(False)
        return dict(complete=True, smokes={e['arm']: {k: e[k] for k in ('words', 'prompt_tokens', 'seconds')}
                                           for e in self.of(NAME, 'outcome') if e['arm'].startswith('smoke_')})

    def until_readable(self, arm, its, prompt_of, parse):
        """Up to three tries of a SORT or MERGE, the second and third with the groups in another order."""
        for attempt, seed in enumerate((None, *TRY_SEEDS), 1):
            order = its if seed is None else [its[i] for i in np.random.default_rng(seed).permutation(len(its))]
            got = parse(self.reply(arm, attempt, 0, prompt_of(order)), [g['number'] for g in its])
            if got['readable']:
                return got
        return None

    def place(self, arm, phrases, kinds, which):
        """{key: its kinds, () or 'X'; None if it stays unplaced}; ``phrases``: (key, wording) in their order."""
        got, left = {}, phrases
        for attempt in range(1, ATTEMPTS + 1):
            if attempt == 1:
                batches = [left[a:b] for a, b in _batches(len(left))]
            else:
                batches = [left[i:i + PER_REQUEST] for i in range(0, len(left), PER_REQUEST)]
            for job, batch in enumerate(batches):
                reply = self.reply(arm, attempt, job, place_prompt(which, kinds, [text for _, text in batch]))
                got |= {key: said for (key, _), said in zip(batch, parse_place(reply, len(batch), len(kinds), which))}
            left = [(key, text) for key, text in left if got[key] is None]
        return got


def _batches(n):
    """n phrases in requests of near equal length, the longer first."""
    if not n:
        return []
    return [(int(part[0]), int(part[-1]) + 1) for part in np.array_split(np.arange(n), _first(n))]


def _first(n):
    return math.ceil(n / PER_REQUEST)


def used_up(work, first):
    return work.used() + first > CAP


# --- steps B to D -------------------------------------------------------------------------------------------------

@dataclass
class State:
    """What the journal comes to; ``number``: the reading (1) or (2) if it holds, 3 if not, None before ``place``."""
    number: int = None
    sort: dict = None
    halves: dict = None  # half -> its groups after SORT
    merges: dict = field(default_factory=dict)
    categories: dict = field(default_factory=lambda: dict(a=[], b=[]))
    outcome: dict = None  # (half asked under, phrase) -> (the half it stands in, its kinds, or None if unplaced)
    figures: dict = None
    unplaced_phrases: dict = None
    b_kept: bool = False
    role: dict = None
    marks: dict = None


def decide(sort, merge_a, unplaced_a, none_a, roles):
    """The row's reading (1) or (2), else 3. A share without an answer under it is None and passes no bar."""
    if not sort or not merge_a or (unplaced_a or 0) > UNPLACED_BAR:
        return 1
    return 2 if (none_a or 0) > NONE_BAR or roles < MIN_ROLES else 3


def _sorted(work, held, s):
    got = work.until_readable('sort', held['groups'], sort_prompt, parse_sort)
    if got is None:
        s.number = 1
        return
    s.sort, s.halves = got, dict(a=[], b=[])
    for g in held['groups']:
        half = got['half'].get(g['number'], g['half'])
        if half and not (half == 'b' and held['only_a']):
            s.halves[half].append(g)


def _merged(work, s):
    for half in HALVES:
        if its := s.halves[half]:
            s.merges[half] = work.until_readable(f'merge_{half}', its, lambda x, h=half: merge_prompt(h, x),
                                                 parse_merge)
            if half == 'a' and s.merges['a'] is None:
                s.number = 1
                return
            s.categories[half] = (s.merges[half] or dict(categories=[]))['categories']
    if not s.categories['a']:
        s.number = 2


def placed(work, prefix, phrases, categories):
    """Every phrase placed in its half, an X once more in the other; {(half, phrase): (half it stands in, kinds)}."""
    out = {}
    own = {h: work.place(f'{prefix}place_{h}', [((h, p), text) for p, text in phrases[h]], categories[h], h)
           for h in HALVES if categories[h]}
    for h in HALVES:
        if h not in own:
            out |= {(h, p): (h, None) for p, _ in phrases[h]}
            continue
        out |= {key: (h, () if said == 'X' else said) for key, said in own[h].items()}
        crossed = [((h, p), text) for p, text in phrases[h] if own[h][h, p] == 'X']
        if crossed and categories[OTHER[h]]:
            again = work.place(f'{prefix}moved_{h}', crossed, categories[OTHER[h]], OTHER[h])
            out |= {key: (OTHER[h], said) for key, said in again.items() if said != 'X'}
    return out


def _figures(answers, outcome):
    out = {}
    for half in HALVES:
        its = [outcome[half, x['phrase']] for x in answers[half]]
        n, unplaced, none = len(its), sum(k is None for _, k in its), sum(k == () for _, k in its)
        moved = sum(home != half for home, _ in its)
        out[half] = dict(answers=n, fits_none=none, unplaced=unplaced, moved=moved,
                         fits_none_share=ol._share(none, n - unplaced), unplaced_share=ol._share(unplaced, n),
                         moved_share=ol._share(moved, n))
    return out


def assign(answers, outcome):
    """({(annotator, sentence): its role}, {the same: its marks}) by the places of its phrases."""
    role, marks = defaultdict(lambda: None), defaultdict(set)
    for half in HALVES:  # a's answers first, so a moved b gives a role only where the a gave none
        for x in answers[half]:
            home, kinds = outcome[half, x['phrase']]
            key = x['arm'], x['sentence']
            if kinds and home == 'a' and role[key] is None:
                role[key] = kinds[0]
            elif kinds and home == 'b':
                marks[key] |= set(kinds)
    return role, marks


def state_of(work, held, upto='place'):
    s = State()
    _sorted(work, held, s)
    if upto == 'sort' or s.number:
        return s
    _merged(work, s)
    if upto == 'merge' or s.number:
        return s
    phrases = {h: sorted(held['wordings'][h].items()) for h in HALVES}
    if not work.begun('place_a') and 'place_a' in work.asks:
        if sum(_first(len(phrases[h])) for h in HALVES if s.categories[h]) > PLACE_MAX:
            raise SystemExit('stopped: the first requests of place pass the bar; the planner decides')
    s.outcome = placed(work, '', phrases, s.categories)
    b = _figures(held['answers'], s.outcome)['b']
    s.b_kept = bool(s.categories['b']) and (b['unplaced_share'] or 0) <= UNPLACED_BAR and \
        (b['fits_none_share'] or 0) <= NONE_BAR
    if not s.b_kept:  # an a-phrase that went over fits none; a b-phrase moved to a stays there
        s.outcome |= {key: ('a', ()) for key, (home, _) in s.outcome.items() if key[0] == 'a' and home == 'b'}
    s.figures = _figures(held['answers'], s.outcome)
    s.unplaced_phrases = {h: sum(key[0] == h and kinds is None for key, (_, kinds) in s.outcome.items())
                          for h in HALVES}
    s.role, s.marks = assign(held['answers'], s.outcome)
    if not s.b_kept:
        s.marks = defaultdict(set)
    roles = [_mean(shares(held, 'role', {k for k, r in s.role.items() if r == i}))
             for i in range(1, len(s.categories['a']) + 1)]
    s.number = decide(True, True, s.figures['a']['unplaced_share'], s.figures['a']['fits_none_share'],
                      sum(x >= FULL for x in roles))
    return s


def _base(held, kind):
    """{annotator: the sentences a share of this kind counts over}."""
    if kind == 'mark':
        return {arm: set(held['b_lines'][arm]) for arm in ARMS}
    return {arm: {x['sentence'] for x in held['answers']['a'] if x['arm'] == arm} for arm in ARMS}


def shares(held, kind, its):
    """{annotator: the share of its sentences in ``its``, a set of (annotator, sentence)}."""
    base = _base(held, kind)
    return {arm: sum((arm, i) in its for i in base[arm]) / len(base[arm]) if base[arm] else 0. for arm in ARMS}


def _mean(share):
    return sum(share.values()) / len(share)


def b_lines_missing(held):
    """{annotators: the sentences without a b line by reason, over those given an a; over: who passes the bar}."""
    given = {arm: len(its) for arm, its in _base(held, 'role').items()}
    each = {arm: dict(sentences=sum(why.values()), by_reason=why, given_an_a=given[arm],
                      share=ol._share(sum(why.values()), given[arm])) for arm, why in held['b_missing'].items()}
    over = [arm for arm, x in each.items() if x['share'] is not None and x['share'] > B_LINES['over']]
    return dict(annotators=each, over=over, words=B_LINES['words'] if over else None)


def _beside_marks(rows, missing):
    """The rows of marks, each that gives a share with the b lines missing beside it."""
    beside = dict(share={arm: x['share'] for arm, x in missing['annotators'].items()}, words=missing['words'])
    return [x | dict(b_lines_missing=beside) if x.get('mean_share') is not None else x for x in rows]


# --- step E -------------------------------------------------------------------------------------------------------

def examples(both, either, document, vectors, mean):
    """Sentences nearest the mean, one a document, up to 5; none where there are fewer than three documents."""
    its = both if len({document[i] for i in both}) >= 3 else either
    out, seen = [], set()
    for i in sorted(its, key=lambda i: (float(((vectors[i] - mean) ** 2).sum()), i)):
        if document[i] not in seen:
            seen.add(document[i])
            out.append(i)
    return out[:5] if len(out) >= 3 else []


def _vectors(out, held):
    got = {}
    for half, digest in held['vectors_sha256'].items():
        path = out/f'vectors-{half}.npy'
        if mz.ec.sha256(path) != digest:
            raise SystemExit('refused: the vectors differ from groups.json')
        got[half] = np.load(path)
    return got


def entries_of(held, s, vectors):
    """The entries of the codebook, roles first."""
    sentences, out = held['sentences'], []
    document = [x['section'][0] for x in sentences]
    areas = sorted({x['area'] for x in sentences})
    for half in HALVES if s.b_kept else 'a':
        kind = KIND[half]
        base = _base(held, kind)
        for i, c in enumerate(s.categories[half], 1):
            its = {key for key, r in s.role.items() if r == i} if half == 'a' else \
                {key for key, m in s.marks.items() if i in m}
            own, every = defaultdict(list), []
            for h in HALVES:
                for row, x in enumerate(held['answers'][h]):
                    home, kinds = s.outcome[h, x['phrase']]
                    if home == half and kinds and i in kinds:
                        every.append(vectors[h][row])
                        if (x['arm'], x['sentence']) in its:
                            own[x['sentence']].append(vectors[h][row])
            by_arm = [{j for a, j in its if a == arm} for arm in ARMS]
            picked = examples(by_arm[0] & by_arm[1], by_arm[0] | by_arm[1], document,
                              {j: np.mean(v, 0) for j, v in own.items()}, np.mean(every, 0)) if its else []
            share = shares(held, kind, its)
            out.append(dict(
                number=len(out) + 1, kind=kind, place=i, name=c['name'], definition=c['definition'], test=c['test'],
                groups=c['groups'], share=share, mean_share=_mean(share),
                area_share={arm: [ol._share(sum((arm, j) in its for j in base[arm] if sentences[j]['area'] == area),
                                            sum(sentences[j]['area'] == area for j in base[arm])) for area in areas]
                            for arm in ARMS},
                one_annotator_only=min(share.values()) < LOW <= max(share.values()),
                too_few_documents=not picked, examples=[sentences[j] for j in picked]))
    return out


def prior_list(path=None):
    """List 2 as the study's file gives it, checked by its counts only; a refusal names no category."""
    data = json.loads(Path(path or LIST_2).read_bytes())
    lists = [data] if isinstance(data, list) else [x for x in data.values() if isinstance(x, list)
                                                   and x and all(isinstance(y, dict) for y in x)]
    if len(lists) != 1:
        raise SystemExit('refused: list 2 does not hold one list of categories')
    out = []
    for i, x in enumerate(lists[0], 1):
        if any(not isinstance(x.get(k), str) or not x[k].strip() for k in ('scheme', 'name', 'definition', 'kind')):
            raise SystemExit(f'refused: category {i} of list 2 lacks its scheme, name, definition or kind')
        out.append(dict(number=i, kind=x['kind'], scheme=x['scheme'], name=x['name'], definition=x['definition'],
                        rest=x.get('rest') is True))
    if Counter(x['kind'] for x in out) != Counter(PRIOR) or tuple(x['number'] for x in out if x['rest']) != RESTS:
        raise SystemExit("refused: list 2 has other kinds or rest classes than the row's")
    return out


def seal(work, held, out):
    if (out/'seal.json').exists():
        raise SystemExit('refused: seal.json exists; nothing in the codebook is changed')
    if not (LIST_2.is_file() and ms.on_main(LIST_2)):
        raise SystemExit('refused: list 2 does not stand on main')
    prior_list()
    s = state_of(work, held)
    if s.number != 3:
        raise SystemExit(f'refused: reading ({s.number}) holds, so nothing is sealed; the stage read gives it')
    entries = entries_of(held, s, _vectors(out, held))
    hashes = dict(groups_sha256=mz.ec.sha256(out/'groups.json'), list_2_sha256=mz.ec.sha256(LIST_2))
    book = dict(row='MV-41', freeze_sha256=work.digest, **hashes, made_by=QUALIFIER, marks_sealed=s.b_kept,
                entries=entries)
    if not (out/'codebook.json').exists():
        mt._publish(out/'codebook.json', book)
    elif (out/'codebook.json').read_bytes() != (json.dumps(book, indent=2, allow_nan=False) + '\n').encode():
        raise SystemExit('refused: codebook.json exists and differs; nothing in it is changed')
    result = dict(complete=True, codebook_sha256=mz.ec.sha256(out/'codebook.json'), **hashes,
                  roles=sum(e['kind'] == 'role' for e in entries), marks=sum(e['kind'] == 'mark' for e in entries),
                  roles_at_the_bar=sum(e['kind'] == 'role' and e['mean_share'] >= FULL for e in entries),
                  one_annotator_only=sum(e['one_annotator_only'] for e in entries),
                  too_few_documents=sum(e['too_few_documents'] for e in entries), figures=s.figures)
    mt._publish(out/'seal.json', result)
    return result


# --- step F: the judges -------------------------------------------------------------------------------------------

def _side(kind):
    return 'mark' if kind == 'mark' else 'role'


def brief(entries, listed, seed):
    """The judges' brief, with the entries in the order of the seed under their own numbers."""
    order = np.random.default_rng(seed).permutation(len(entries))
    lines, scheme = [], None
    for c in listed:
        if c.get('scheme') and c['scheme'] != scheme:
            scheme = c['scheme']
            lines.append(scheme)
        lines.append(f"{c['number']}. [{_side(c['kind'])}] {c['name']}: {c['definition']}")
    return _filled(BRIEF, listed='\n'.join(lines), entries='\n'.join(
        f"{e['number']}. [{e['kind']}] {e['name']}: {e['definition']} Test: {e['test']}"
        for e in (entries[i] for i in order)))


def _verdict_lines(text):
    """(number, verdict, entries or None, the line) of every line of a judge's reply that has a verdict's form."""
    for line in _lines(text)[0]:
        cells = [x.strip(_QUOTES) for x in line.strip('| ').split('|', 3)]
        if len(cells) == 4 and cells[0].isdigit():
            yield int(cells[0]), cells[1].lower(), _numbers(cells[2]), ' | '.join(cells)


def parse_verdicts(text, entries, listed, who):
    """{listed number: (verdict, entries)}, or a refusal that names the numbers without one sound line."""
    kind_of = {e['number']: e['kind'] for e in entries}
    found = defaultdict(list)
    for number, verdict, its, _ in _verdict_lines(text):
        found[number].append((verdict, its))
    out, bad = {}, []
    for c in listed:
        verdict, its = found[c['number']][0] if len(found[c['number']]) == 1 else (None, None)
        right = dict(same=1, part=1, none=0).get(verdict)
        if its is None or verdict not in ('same', 'part', 'spread', 'none') or (
                len(set(its)) != right if right is not None else not its) or any(
                kind_of.get(n) != _side(c['kind']) for n in its):
            bad.append(c['number'])
        else:
            out[c['number']] = verdict, tuple(sorted(set(its)))
    if bad:
        raise SystemExit(f'refused: {who} gives no sound line for the categories {bad}; the same session mends it')
    return out


class _Judging:
    """The briefs and replies of one sealed codebook, as files beside it."""
    def __init__(self, out, book):
        self.out, marks = out, _marks_judged(book)
        sealed = book['entries']
        first = [dict(c, number=len(sealed) + c['number']) for c in LIST_1]
        self.lists = {1: list(LIST_1), 2: prior_list()}
        self.entries = {1: sealed, 2: sealed + first}
        self.listed = {w: [c for c in its if marks or _side(c['kind']) == 'role'] for w, its in self.lists.items()}

    def write(self):
        for j, seed in enumerate(JUDGE_SEEDS, 1):
            for w in self.lists:
                self._write(f'judge-{j}-list-{w}.txt', brief(self.entries[w], self.listed[w], seed))
        return dict(complete=True, briefs=len(JUDGE_SEEDS) * len(self.lists),
                    listed={str(w): len(its) for w, its in self.listed.items()}, judged_by=JUDGED_BY)

    def _write(self, name, text):
        path = self.out/name
        if path.exists() and path.read_text(encoding='utf-8') != text:
            raise SystemExit(f'refused: {name} exists and differs')
        path.write_text(text, encoding='utf-8')

    def _reply(self, name):
        path = self.out/f'{name}.reply.txt'
        if not path.is_file():
            raise SystemExit(f'waiting: {path.name} is missing')
        return path.read_text(encoding='utf-8')

    def both(self, w):
        """(the two judges' verdicts, their lines by number)."""
        names = [f'judge-{j}-list-{w}' for j in (1, 2)]
        texts = [self._reply(name) for name in names]
        return [parse_verdicts(x, self.entries[w], self.listed[w], name) for x, name in zip(texts, names)], [
            {number: line for number, _, _, line in _verdict_lines(x)} for x in texts]

    def differ(self, w, one, two):
        return [c for c in self.listed[w] if one[c['number']] != two[c['number']]]

    def third(self):
        counts = {}
        for w in self.lists:
            (one, two), lines = self.both(w)
            open_ = self.differ(w, one, two)
            counts[str(w)] = len(open_)
            if open_:
                answers = '\n\n'.join('\n'.join(sorted(x[c['number']] for x in lines)) for c in open_)
                self._write(f'third-list-{w}.txt', brief(self.entries[w], open_, JUDGE_SEEDS[0])
                            + _filled(THIRD, answers=answers))
        return dict(complete=True, differ=counts)

    def settled(self):
        out, counts = {}, {}
        for w in self.lists:
            (one, two), _ = self.both(w)
            open_ = self.differ(w, one, two)
            out[w], counts[str(w)] = dict(one), len(open_)
            if open_:
                name = f'third-list-{w}'
                third = parse_verdicts(self._reply(name), self.entries[w], open_, name)
                if wrong := [n for n, said in third.items() if said not in (one[n], two[n])]:
                    raise SystemExit(f'refused: {name} takes neither of the two answers for {wrong}')
                out[w] |= third
        return out, counts


def _marks_judged(book):
    """Whether marks get a verdict: b is sealed and one of its entries can go on at all."""
    return any(e['kind'] == 'mark' and e['mean_share'] >= LOW for e in book['entries'])


def recorded_on_main(digest):
    """Whether a file under docs/ of ``origin/main``, as last fetched, holds the hash: the run's record."""
    return subprocess.run(['git', 'grep', '-qF', digest, 'origin/main', '--', 'docs'], cwd=Path(__file__).parents[1],
                          capture_output=True).returncode == 0


def _next_record(record_root):
    """Stop unless MV-42's confirmed record stands on main."""
    for path in sorted(Path(record_root).glob('*.json')):
        try:
            if json.loads(path.read_bytes()).get('row') == 'MV-42' and ms.on_main(path):
                preregistration.require_confirmed(path.stem, root=record_root)
                return
        except (ValueError, AttributeError):  # a draft's or another row's file
            continue
    raise SystemExit("refused: row MV-42's record does not stand on main")


def _sealed(out, digest):
    """The codebook, if it and list 2 are still what ``seal`` hashed."""
    if not (out/'seal.json').is_file():
        raise SystemExit('refused: the stage seal comes first')
    sealed = json.loads((out/'seal.json').read_bytes())
    for path, name in ((out/'codebook.json', 'codebook_sha256'), (LIST_2, 'list_2_sha256'),
                       (out/'groups.json', 'groups_sha256')):
        if mz.ec.sha256(path) != sealed[name]:
            raise SystemExit(f'refused: {path.name} has another hash than the seal names')
    book = json.loads((out/'codebook.json').read_bytes())
    if book['freeze_sha256'] != digest:
        raise SystemExit('refused: the codebook belongs to another freeze')
    return book, sealed


def compared(work, held, out, record_root, step):
    _next_record(record_root)
    book, sealed = _sealed(out, work.digest)
    if not all(recorded_on_main(sealed[k]) for k in ('codebook_sha256', 'list_2_sha256')):
        raise SystemExit("refused: the seal's two hashes do not stand in a record on main")
    judging = _Judging(out, book)
    if step == 'judges':
        return judging.write()
    if step == 'third':
        return judging.third()
    verdicts, counts = judging.settled()
    value = {str(w): {str(n): [v, list(its)] for n, (v, its) in x.items()} for w, x in verdicts.items()} | dict(
        settled_by_the_third=counts, judged_by=JUDGED_BY, codebook_sha256=sealed['codebook_sha256'])
    if (out/'verdicts.json').exists():
        if json.loads((out/'verdicts.json').read_bytes()) != value:
            raise SystemExit('refused: the replies differ from verdicts.json')
    else:
        mt._publish(out/'verdicts.json', value)
    got = missed(work, held, state_of(work, held), book, judging.lists, verdicts)
    return dict(complete=True, verdicts={str(w): dict(Counter(v for v, _ in x.values())) for w, x in verdicts.items()},
                settled_by_the_third=counts, asked_again={h: got['asked'][h] for h in HALVES},
                unplaced_phrases=got['unplaced'])


# --- step F: why discovery did not produce it ---------------------------------------------------------------------

def missed(work, held, s, book, lists, verdicts):
    """One more pass over each half's phrases: what G gives to the listed categories that no entry holds."""
    open_ = {half: [(w, c) for w in lists for c in lists[w] if _side(c['kind']) == KIND[half]
                    and verdicts[w].get(c['number'], ('unjudged',))[0] == 'none'] for half in HALVES}
    phrases = {half: sorted([(p, h != half, (h, p), held['wordings'][h][p]) for (h, p), (home, _) in
                             s.outcome.items() if home == half]) for half in HALVES if open_[half]}
    arms = [f'missed_{half}' for half in phrases]
    if arms and not work.begun(*arms) and set(arms) & set(work.asks) and \
            used_up(work, sum(_first(len(x)) for x in phrases.values())):
        raise SystemExit("stopped: step F's pass would pass what is left of the cap; the planner decides")
    sentences, named, unplaced = defaultdict(set), defaultdict(set), dict.fromkeys(HALVES, 0)
    for half, its in phrases.items():
        sealed = [e for e in book['entries'] if e['kind'] == KIND[half]]
        got = work.place(f'missed_{half}', [(key, text) for _, _, key, text in its],
                         sealed + [c for _, c in open_[half]], 'again' if half == 'a' else 'b')
        unplaced[half] = sum(said is None for said in got.values())
        for h in HALVES:
            for x in held['answers'][h]:
                said = got.get((h, x['phrase']))
                for n in said if isinstance(said, tuple) else ():
                    if n > len(sealed):
                        w, c = open_[half][n - len(sealed) - 1]
                        sentences[w, c['number']].add((x['arm'], x['sentence']))
                        named[w, c['number']].add((x['arm'], h, x['sentence']))
    lines = {}
    for half in HALVES:
        for w, c in open_[half]:
            share = shares(held, KIND[half], sentences[w, c['number']])
            line = 'missed' if min(share.values()) >= LOW else 'under' if max(share.values()) > 0 else 'absent'
            lines[w, c['number']] = dict(share=share, mean_share=_mean(share), line=line)
    return dict(lines=lines, named=named, unplaced=unplaced, asked={h: len(phrases.get(h, ())) for h in HALVES})


def fates(verdicts, numbers):
    """D-092's words for the categories of D-090 and D-091, and the entries none of them touches."""
    its = {n: v for n, v in verdicts.items() if n not in FIVE}
    same = Counter(entries[0] for verdict, entries in its.values() if verdict == 'same')
    of = {}
    for n, (verdict, entries) in its.items():
        of[n] = ('merged' if same[entries[0]] > 1 else 'kept') if verdict == 'same' else \
            ('split' if len(entries) > 1 else 'narrowed') if verdict == 'spread' else \
            dict(part='merged', none='dropped')[verdict]
    touched = {n for _, entries in its.values() for n in entries}
    return dict(of=of, new=[n for n in numbers if n not in touched])


def fill(kind, limit, entries, verdicts, prior, named, shares_1=None):
    """What goes on to MV-42 by the row's five rules, what the limit cuts off, and what (4) passes over."""
    goes, cut, passed_over, taken = [], [], [], []
    rank = lambda x: (-x['mean_share'], -min(x['share'].values()), x['name'])
    mine = sorted((e for e in entries if e['kind'] == kind), key=rank)

    def put(rule, source, x, mark):
        share = x if 'mean_share' in x else (shares_1 or {}).get(x['number'], {})
        row = dict(name=x['name'], rule=rule, mark=mark, source=source, number=x['number'],
                   share=share.get('share'), mean_share=share.get('mean_share'))
        (goes if len(goes) < limit else cut).append(row)
        return row is goes[-1] if goes else False

    def only(e):
        return 'one annotator only' if e.get('one_annotator_only') else None
    listed = [c for c in LIST_1 if c['kind'] == kind]
    for c in listed:  # (1), the loop manager's five, all roles
        verdict = verdicts.get(c['number'], ('none', ()))[0]
        if c['number'] in FIVE and verdict != 'same':
            put(1, 'list 1', c, dict(none='not found by discovery', part='found inside a wider entry',
                                     spread='found in part')[verdict])
    for e in mine:
        if e['mean_share'] >= FULL and not e['too_few_documents']:
            put(2, 'discovery', e, only(e))
    for c in listed:
        verdict, its = verdicts.get(c['number'], ('none', ()))
        if c['number'] not in FIVE and (verdict == 'none' or verdict == 'spread' and len(its) == 1):
            put(3, 'list 1', c, 'not found by discovery' if verdict == 'none' else 'found in part')
    for p in sorted((p for p in prior if p['kind'] == kind and not p['rest'] and p['line'] == 'missed'), key=rank):
        shared = {n: len(named.get(p['number'], set()) & named.get(n, set())) for n in taken}
        by = min(shared, key=lambda n: (-shared[n], n), default=None)
        if by is not None and shared[by] and 2 * shared[by] >= len(named[p['number']]):
            passed_over.append(dict(name=p['name'], number=p['number'], mean_share=p['mean_share'], taken_by=by))
        elif put(4, 'list 2', p, 'from prior work'):
            taken.append(p['number'])
    for few in (False, True):
        for e in mine:
            if e['too_few_documents'] == few and e['mean_share'] >= LOW and (few or e['mean_share'] < FULL):
                put(5, 'discovery', e, 'too few documents' if few else only(e))
    return dict(goes=goes, cut=cut, passed_over=passed_over)


# --- the reading --------------------------------------------------------------------------------------------------

def reading(number, roles=0, marks=0):
    text = READINGS[number - 1].replace('<n>', str(roles)).replace('<m>', str(marks))
    return text + (', marks from the lists only' if number == 3 and not marks else '')


def _beside(held, s, entries):
    """Figures that decide nothing; entries by number only."""
    group_of = {half: {n: i for i, c in enumerate(s.categories[half], 1) for n in c['groups']} for half in HALVES}
    in_group, of_group = 0, 0
    for half in HALVES:
        for x in held['answers'][half]:
            home, kinds = s.outcome[half, x['phrase']]
            if kinds:
                of_group += 1
                in_group += group_of[home].get(x['group']) in kinds
    each, sentences = {}, held['sentences']
    for e in entries:
        its = {arm: {i for (a, i), r in s.role.items() if a == arm and r == e['place']} if e['kind'] == 'role' else
               {i for (a, i), m in s.marks.items() if a == arm and e['place'] in m} for arm in ARMS}
        base = set.intersection(*_base(held, e['kind']).values())
        one, two = ([i in its[arm] for i in sorted(base)] for arm in ARMS)
        with_l = its['L'] & base
        each[e['number']] = dict(given_by_E_too_of_Ls=ol._share(len(with_l & its['E']), len(with_l)),
                                 kappa=_number(mi.kappa(one, two)) if base else None)
    nmi = {}
    for arm in ARMS:
        rows = [(r, sentences[i]) for (a, i), r in s.role.items() if a == arm and r is not None]
        nmi[arm] = {name: _number(mi.nmi([r for r, _ in rows], [of(x) for _, x in rows])) if rows else None
                    for name, of in (('document', lambda x: x['section'][0]), ('area', lambda x: x['area']))}
    number = {e['place']: e['number'] for e in entries if e['kind'] == 'mark'}
    together = Counter(f'{number[i]}+{number[j]}' for m in s.marks.values() for i, j in combinations(sorted(m), 2))
    return dict(answers_placed_with_their_group=ol._share(in_group, of_group), entries=each, nmi_of_role=nmi,
                marks_on_one_sentence=dict(sorted(together.items())))


def read(work, held, out):
    if (out/'results.json').exists():
        raise SystemExit('refused: results.json exists')
    s, no_b = state_of(work, held), b_lines_missing(held)
    common = dict(row='MV-41', freeze_sha256=work.digest, order='the D-023 audit comes before this reading is reported')
    tail = dict(qualifier=QUALIFIER, leads_to=LEADS_TO[s.number - 1], halves=s.figures, only_a=held['only_a'],
                b_lines_missing=no_b,
                attempts_of_the_cap=work.used(), lost=len(work.of(NAME, 'lost')),
                length_cuts=sum(e['cut'] for e in work.of(NAME, 'outcome')),
                lease_ids=sorted({e['lease_id'] for e in work.events[NAME]}))
    if s.number != 3:
        result = common | dict(number=s.number, reading=reading(s.number)) | tail
        mt._publish(out/'results.json', result)
        return result
    if not (out/'verdicts.json').is_file():
        raise SystemExit('refused: the comparison did not end, so there is no reading; the planner decides')
    book, sealed = _sealed(out, work.digest)
    held_v = json.loads((out/'verdicts.json').read_bytes())
    if held_v['codebook_sha256'] != sealed['codebook_sha256']:
        raise SystemExit('refused: the verdicts are of another codebook')
    lists = {1: list(LIST_1), 2: prior_list()}
    verdicts = {w: {int(n): (v, tuple(its)) for n, (v, its) in held_v[str(w)].items()} for w in lists}
    got, entries = missed(work, held, s, book, lists, verdicts), book['entries']
    lines = {w: {} for w in lists}
    for w, its in lists.items():
        for c in its:
            verdict, on = verdicts[w].get(c['number'], (None, ()))
            why = got['lines'].get((w, c['number']))
            lines[w][c['number']] = dict(kind=c['kind'], name=c['name'], verdict=verdict, entries=list(on)) | (
                dict(share=why['share'], mean_share=why['mean_share'], line=LINES[why['line']]) if why else {})
    named = {n: its for (w, n), its in got['named'].items() if w == 2}
    prior = [c | got['lines'][2, c['number']] for c in lists[2] if (2, c['number']) in got['lines']]
    shares_1 = {n: x for (w, n), x in got['lines'].items() if w == 1}
    filled = {f'{kind}s': fill(kind, LIMITS[kind], entries, verdicts[1], prior, named, shares_1) for kind in LIMITS}
    filled['marks'] = {part: _beside_marks(its, no_b) for part, its in filled['marks'].items()}
    for w, its in lines.items():
        lines[w] = {n: _beside_marks([x], no_b)[0] if x['kind'] == 'mark' else x for n, x in its.items()}
    found = {name: sum(c['source'] == 'discovery' for c in x['goes']) for name, x in filled.items()}
    fate = fates(verdicts[1], [e['number'] for e in entries])
    by_number = {e['number']: e for e in entries}
    words = {word: dict(categories=len(its), mean_shares=[[by_number[k]['mean_share'] for k in verdicts[1][n][1]]
                                                          for n in its])
             for word in ('kept', 'split', 'narrowed', 'merged', 'dropped')
             for its in [[n for n, x in fate['of'].items() if x == word]]}
    words['new'] = dict(entries=len(fate['new']), mean_shares=[by_number[n]['mean_share'] for n in fate['new']])
    mt._publish(out/'comparison.json', dict(
        row='MV-41', judged_by=JUDGED_BY, lists=lines, fates=fate, entries=[
            _beside_marks([e], no_b)[0] if e['kind'] == 'mark' else e for e in entries], published=[
            dict(PUBLISHED[c['name']], category=c['name'], entries=list(verdicts[1].get(c['number'], (None, ()))[1]))
            for c in LIST_1 if c['name'] in PUBLISHED]))
    mt._publish(out/'candidates.json', dict(row='MV-41', made_by=QUALIFIER, **filled))
    result = common | dict(number=3, reading=reading(3, found['roles'], found['marks'])) | tail | dict(
        judged_by=JUDGED_BY, marks_looked_at=_marks_judged(book),
        seal={k: sealed[k] for k in ('codebook_sha256', 'list_2_sha256', 'roles', 'marks')},
        settled_by_the_third=held_v['settled_by_the_third'],
        verdicts={w: dict(Counter(x['verdict'] or 'not looked at' for x in its.values())) for w, its in lines.items()},
        why_not_found={w: dict(Counter(x['line'] for x in its.values() if 'line' in x)) for w, its in lines.items()},
        words_of_d092=words, unplaced_in_step_f=got['unplaced'],
        go_on={name: dict(by_rule=dict(Counter(c['rule'] for c in x['goes'])), cut_off=len(x['cut']),
                          passed_over=len(x['passed_over'])) for name, x in filled.items()},
        beside=_beside(held, s, entries) | dict(groups=held['beside']),
        files_sha256={name: mz.ec.sha256(out/name) for name in ('comparison.json', 'candidates.json')})
    mt._publish(out/'results.json', result)
    return result


# --- the operator's documents -------------------------------------------------------------------------------------

def operator_answers():
    """Both annotators' a and b on the operator's documents, from MV-40's journal of them."""
    path = SOURCE/'results-operator.json'
    if not path.is_file():
        raise SystemExit("refused: MV-40 read none of the operator's documents")
    results, digest = json.loads(path.read_bytes()), mz.ec.sha256(SOURCE/'freeze.json')
    if results['freeze_sha256'] != digest:
        raise SystemExit("refused: the operator's documents were read under another freeze")
    answers = {}
    for arm in ARMS:
        its = sorted((e for e in mr._events(SOURCE, 'operator', digest) if e['event'] == 'outcome' and e['arm'] == arm),
                     key=lambda e: (e['document'], e['job']))
        answers[arm] = tuple([x for e in its for x in e[letter]] for letter in HALVES)
        if len(answers[arm][0]) != results['annotators'][arm]['sentences']:
            raise SystemExit("refused: the journal holds another number of the operator's sentences")
    return dict(answers=answers, documents=results['documents'])


def operator(work, held, out):
    """The operator's phrases placed in the sealed codebook; counts in a file of their own, by entry number."""
    if not (out/'verdicts.json').is_file():
        raise SystemExit("refused: step F's pass comes first")
    book, _ = _sealed(out, work.digest)
    verdicts = json.loads((out/'verdicts.json').read_bytes())
    missed(_Run(out, work.digest), held, state_of(work, held), book, {1: list(LIST_1), 2: prior_list()},
           {w: {int(n): (v, tuple(its)) for n, (v, its) in verdicts[str(w)].items()} for w in (1, 2)})
    given = operator_answers()
    answers = answers_of(given['answers'])
    if not book['marks_sealed']:
        answers['b'] = []
    categories = {h: [e for e in book['entries'] if e['kind'] == KIND[h]] for h in HALVES}
    outcome = placed(work, 'operator_', {h: sorted(wordings(x['raw'] for x in answers[h]).items()) for h in HALVES},
                     categories)
    role, marks = assign(answers, outcome)
    result = dict(
        row='MV-41', stratum="the operator's documents, in no figure of the corpus and in no entry",
        codebook_sha256=mz.ec.sha256(out/'codebook.json'), documents=given['documents'],
        sentences=len(given['answers']['L'][0]), halves=_figures(answers, outcome),
        entries={str(e['number']): {arm: sum(a == arm and (r == e['place'] if e['kind'] == 'role' else e['place'] in r)
                                             for (a, _), r in (role if e['kind'] == 'role' else marks).items())
                                    for arm in ARMS} for e in book['entries']})
    path = out/'results-operator.json'
    if not path.exists():
        mt._publish(path, result)
    elif json.loads(path.read_bytes()) != result:
        raise SystemExit('refused: results-operator.json exists and differs')
    return result


# --- freeze and stages --------------------------------------------------------------------------------------------

def _reused():
    modules = (budget, mi, mr, ms, mt, mv18, mz, mz.ec, ol, mv18.zrl)
    return {Path(m.__file__).name: mz.ec.sha256(m.__file__) for m in modules} | {
        f'service/{name}.py': mz.ec.sha256(Path(__file__).parents[1]/f'service/{name}.py')
        for name in ('candidates', 'embedder', 'normalize')}


def _build(root):
    """The whole rule as one snapshot; it reads no answer, opens no journal and no category of list 2."""
    check_words()
    smokes = smoke_prompts()
    snapshot = dict(
        row='MV-41', module_sha256=_own._module_hash(), reused_sha256=_reused(),
        mv40=dict(freeze_sha256=mz.ec.sha256(SOURCE/'freeze.json'), module_sha256=mz.ec.sha256(ol.__file__),
                  record_sha256=mz.ec.sha256(preregistration.DEFAULT_ROOT/f'{ol.GATE}.json')),
        model_files_sha256={name: mz.ec.sha256(MODEL_DIR/name) for name in MODEL_FILES},
        prompts=PROMPTS, brief=BRIEF, third=THIRD, list_1=LIST_1,
        list_2=dict(path='docs/research/prior-schemes-r313.json', sha256=mz.ec.sha256(LIST_2), kinds=PRIOR,
                    rests=RESTS),
        prompts_sha256={name: hashlib.sha256(text.encode()).hexdigest() for name, text in
                        (PROMPTS | dict(brief=BRIEF)).items()},
        smokes={name: dict(sha256=hashlib.sha256(text.encode()).hexdigest(), words=len(text.split()))
                for name, text in smokes},
        local=dict(base=mt.BASE, alias=ALIAS, timeout=CLIENT.TIMEOUT, max_tokens=CLIENT.MAX_TOKENS, temperature=0,
                   presence_penalty=CLIENT.PRESENCE_PENALTY),
        groups=dict(ks=KS, seeds=list(SEEDS), threads=THREADS, batch=BATCH, shown=SHOWN),
        seeds=dict(numbers=NUMBER_SEED, beside=BESIDE_SEEDS, tries=TRY_SEEDS, judges=JUDGE_SEEDS),
        cap=CAP, place_max=PLACE_MAX, attempts=ATTEMPTS, per_request=PER_REQUEST,
        most=dict(categories=MAX_CATEGORIES, marks_of_a_phrase=MAX_MARKS),
        bars=dict(repairs=REPAIRS_BAR, unplaced=UNPLACED_BAR, fits_none=NONE_BAR, full=FULL, low=LOW,
                  roles=MIN_ROLES), limits=LIMITS, readings=READINGS, qualifier=QUALIFIER, lines=LINES,
        published=PUBLISHED, b_lines_missing=B_LINES)
    return ol.Plan(json.loads(json.dumps(snapshot)), None, None, None)


def freeze(root=ROOT, out=OUT):
    return _own.freeze(root, out)


def _longest(work, arms):
    its = [e for e in work.of(NAME, 'outcome') if e['arm'] in arms]
    top = max(its, key=lambda e: e['words'], default=None)
    return top and {k: top[k] for k in ('words', 'prompt_tokens', 'seconds')}


def _sort(work, held):
    s = state_of(work, held, 'sort')
    if s.sort is None:
        return dict(readable=False, reading=READINGS[0])
    said, moved = s.sort['half'], {}
    for name, test in (('a_to_b', lambda g, h: (g['half'], h) == ('a', 'b')),
                       ('b_to_a', lambda g, h: (g['half'], h) == ('b', 'a')), ('neither', lambda g, h: h is None)):
        its = [g for g in held['groups'] if test(g, said.get(g['number'], g['half']))]
        moved[name] = dict(groups=len(its), answers=sum(g['answers'] for g in its))
    return dict(readable=True, moved=moved, repairs=s.sort['repairs'])


def _merge(work, held):
    s = state_of(work, held, 'merge')
    if s.sort is None:
        raise SystemExit('refused: SORT stayed unreadable, which is reading (1); the stage read gives it')
    result = dict(readable={h: m is not None for h, m in s.merges.items()}, beside={}, categories={}, repairs={},
                  last_line={})
    for half, first in s.merges.items():
        if first is None:
            continue
        its = s.halves[half]
        result['categories'][half], result['repairs'][half] = len(first['categories']), first['repairs']
        result['last_line'][half] = len(first['none'])

        def labels(got):
            of = {n: i for i, c in enumerate(got['categories'], 1) for n in c['groups']}
            return [of.get(g['number'], 0) for g in its]
        result['beside'][half] = []
        for seed in BESIDE_SEEDS:
            order = [its[i] for i in np.random.default_rng(seed).permutation(len(its))]
            got = parse_merge(work.reply(f'beside_{half}_{seed}', 1, 0, merge_prompt(half, order)),
                              [g['number'] for g in its])
            result['beside'][half].append(  # one group has no pair, and so no ``ari``
                mi.ari(labels(first), labels(got)) if got['readable'] and len(its) > 1 else None)
    return result


def _place(work, held):
    s = state_of(work, held)
    if s.outcome is None:
        raise SystemExit(f'refused: reading ({s.number}) holds already; the stage read gives it')
    return dict(figures=s.figures, unplaced_phrases=s.unplaced_phrases, marks_can_be_sealed=s.b_kept)


_PLACING = ('place_a', 'place_b', 'moved_a', 'moved_b')
ASKS = {('smoke', None): tuple(f'smoke_{name}' for name in PROMPTS), ('sort', None): ('sort',),
        ('merge', None): ('merge_a', 'merge_b', *(f'beside_{h}_{seed}' for h in HALVES for seed in BESIDE_SEEDS)),
        ('place', None): _PLACING, ('place', 'operator'): tuple(f'operator_{arm}' for arm in _PLACING),
        ('compare', 'pass'): ('missed_a', 'missed_b')}


def run(stage, step=None, root=ROOT, out=OUT, record_root=preregistration.DEFAULT_ROOT, env_file=None):
    _, digest = _own._confirmed(root, out, record_root)
    asks = ASKS.get((stage, step), ())
    with mv18._exclusive(out):
        work = _Run(out, digest, asks)
        if asks:
            work.reader = _own._Reader('G', env_file)
            work.reader.ready()
        if stage == 'smoke':
            return work.smoke()
        if stage == 'groups':
            return groups(root, out, digest, record_root)
        work.check(bool(asks))
        held = _held(out) if stage != 'compare' or (out/'groups.json').exists() else None
        try:
            if stage == 'seal':
                return seal(work, held, out)
            if stage == 'read':
                return read(work, held, out)
            if stage == 'compare':
                result = compared(work, held, out, record_root, step)
            elif step == 'operator':
                return operator(work, held, out)
            else:
                result = dict(complete=True) | dict(sort=_sort, merge=_merge, place=_place)[stage](work, held)
        except _Capped:
            return dict(complete=False, requests=work.used(), stop='cap; no reading, the planner decides')
        except _Unasked as e:
            if stage == 'read':
                raise SystemExit(f'refused: {e} did not end, so there is no reading; the planner decides') from None
            raise SystemExit(f'refused: {e} has no outcome, and its stage comes first') from None
        return result | (dict(requests=work.used(), longest=_longest(work, asks)) if asks else {})


def main(argv=None):
    parser = argparse.ArgumentParser(description='MV-41: roles and marks from the open labels; see the docstring.')
    stages = parser.add_subparsers(dest='stage', required=True)
    for name in ('freeze', 'smoke', 'groups', 'sort', 'merge', 'place', 'seal', 'compare', 'read'):
        sub = stages.add_parser(name)
        if name == 'compare':
            sub.add_argument('step', choices=('judges', 'third', 'pass'))
        if name == 'place':
            sub.add_argument('--operator', dest='step', action='store_const', const='operator',
                             help="the operator's phrases, after step F")
        if name in ('smoke', 'sort', 'merge', 'place', 'compare'):
            sub.add_argument('--env-file', type=Path, help="the local gateway's key")
    args = parser.parse_args(argv)
    if args.stage == 'freeze':
        snapshot = freeze()
        result = {k: snapshot[k] for k in ('smokes', 'cap', 'mv40')} | {
            'freeze_sha256': mz.ec.sha256(OUT/'freeze.json')}
    else:
        result = run(args.stage, getattr(args, 'step', None), env_file=getattr(args, 'env_file', None))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 2 if result.get('complete') is False else 0


if __name__ == '__main__':
    raise SystemExit(main())
