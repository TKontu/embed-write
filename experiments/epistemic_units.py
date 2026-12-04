"""EP-01 pilot units: clause, sentence and windows of 2 or 3 adjacent sentences (English only).

Caller: ``python -m experiments.epistemic_dims`` (experiment code, not product code).

Clause rules (transparent, no parser; applied left to right, never inside brackets or double
quotation marks). A *clause start* is a subject opener (pronoun, determiner, possessive,
existential "there", or a capitalised word) with a finite-verb cue among the next ten words and
before the next comma, semicolon or colon; a subject pronoun followed by any word also counts. A
*finite-verb cue* is an auxiliary, a modal, a common irregular past or present form, or a word in
-ed. Cuts are made
1. after a semicolon;
2. after a colon followed by a clause start;
3. before and/but/or/so/yet/nor, with or without a comma, when a clause start follows and the text
   since the last cut already has a finite-verb cue;
4. before a subordinator (because, although, though, whereas, while, if, unless, since, when,
   whenever, until, after, before, even though, so that), under the same two conditions;
5. after the first comma followed by a clause start, when the sentence opens with a subordinator.
A cut that would leave fewer than two words on either side is dropped. "that", "which", "who" and
"as" never cut: their clauses complete or modify the one they sit in. A sentence with no cut is one
clause. Clauses are contiguous slices; known error: -ed adjectives and participles count as finite.

Windows have stride 1 and only join sentences that are neighbours in the source document (ordinals
differ by one, so a sentence the frame dropped breaks the window) under the same heading.
Memory: one document's sentences and units at a time.
"""
from __future__ import annotations

import math
import random
import re
from typing import Iterable, Iterator

from experiments.annotation_sample import document_sentences

TYPES = ('clause', 'sentence', 'window2', 'window3')

_PRONOUN = {'i', 'we', 'you', 'he', 'she', 'it', 'they', 'there'}
_OPENER = _PRONOUN | set(
    'the a an this that these those my our your his her its their some any no each every all most '
    'many few several both one another such'.split())
_FINITE = set(
    'is are was were am be has have had do does did can could may might must shall should will '
    'would cannot became began came found gave got grew held kept knew led left lost made meant '
    'met paid put ran rose said saw sent set showed stood took thought told went won wrote fell '
    'felt broke brought built chose drew flew spoke makes takes gives shows means seems appears '
    'remains becomes goes comes needs says follows requires contains provides exists depends '
    "isn't aren't wasn't weren't hasn't haven't hadn't don't doesn't didn't can't couldn't won't "
    "wouldn't shouldn't".split())
_SUB = (r'even\s+though|so\s+that|because|although|though|whereas|while|if|unless|since|whenever|'
        r'when|until|after|before')
_CONJ = re.compile(r'(?<=\s)(?:(?:and|but|or|so|yet|nor)|(?P<sub>' + _SUB + r'))\s+', re.I)
_FRONT = re.compile(r'(?:' + _SUB + r')\s', re.I)
_WORD = re.compile(r"[A-Za-z][A-Za-z'’-]*|[,;:]|\d+")


def _finite(word: str) -> bool:
    w = word.lower().replace('’', "'")
    return w in _FINITE or (len(w) > 4 and w.endswith('ed'))


def _has_finite(text: str) -> bool:
    return any(_finite(m[0]) for m in _WORD.finditer(text))


def _clause_start(text: str) -> bool:
    words = []
    for m in _WORD.finditer(text):
        if m[0] in ',;:' or len(words) == 11:
            break
        words.append(m[0])
    if len(words) < 2:
        return False
    first = words[0].lower()
    if first in _PRONOUN:
        return True
    return (first in _OPENER or words[0][0].isupper()) and any(_finite(w) for w in words[1:])


def _outside(text: str) -> list[bool]:
    """Per character: True outside brackets and double quotation marks."""
    out, depth, quoted = [], 0, False
    for ch in text:
        if ch in '([{':
            depth += 1
        elif ch in ')]}':
            depth = max(0, depth - 1)
        elif ch == '“':
            quoted = True
        elif ch == '”':
            quoted = False
        elif ch == '"':
            quoted = not quoted
        out.append(depth == 0 and not quoted)
    return out


def split_clauses(sentence: str) -> list[str]:
    """Contiguous clauses of one sentence by the rules in the module docstring."""
    free = _outside(sentence)
    points = []  # (offset, needs a finite verb before it)
    for i, ch in enumerate(sentence):
        if free[i] and sentence[i + 1:i + 2].isspace():
            if ch == ';' or (ch == ':' and _clause_start(sentence[i + 1:])):
                points.append((i + 1, False))
    for m in _CONJ.finditer(sentence):
        if free[m.start()] and _clause_start(sentence[m.end():]):
            points.append((m.start(), True))
    if _FRONT.match(sentence):
        for i, ch in enumerate(sentence):
            if ch == ',' and free[i] and _clause_start(sentence[i + 1:]):
                points.append((i + 1, False))
                break
    cuts = [0]
    for at, need in sorted(points):
        left, right = sentence[cuts[-1]:at], sentence[at:]
        if len(left.split()) < 2 or len(right.split()) < 2 or (need and not _has_finite(left)):
            continue
        cuts.append(at)
    parts = [sentence[a:b].strip() for a, b in zip(cuts, cuts[1:] + [len(sentence)])]
    return [p for p in parts if p]


def source_index(doc_id: str, markdown: str) -> dict[str, tuple[int, int]]:
    """sentence_id -> (ordinal, section index) over every sentence of the source document."""
    return {s['sentence_id']: (s['ordinal'], s['section_index'])
            for s in document_sentences(doc_id, markdown, {})}


def clause_sample(doc_id: str, n: int, share: float, seed: int, block: int = 10,
                  least: int = 3) -> set[int]:
    """Row numbers whose clauses are kept: a seeded ``share`` of one document's blocks of 10 rows.

    At least three blocks per document (all of a shorter one). Whole blocks, so that windows with
    every member sampled exist."""
    blocks = range(math.ceil(n / block))
    take = min(len(blocks), max(least, math.ceil(share * len(blocks))))
    chosen = random.Random(f'{seed}:{doc_id}').sample(blocks, take)
    return {i for b in chosen for i in range(b * block, min(n, (b + 1) * block))}


def document_units(rows: Iterable[dict], index: dict[str, tuple[int, int]],
                   clause_rows: set[int] | None = None) -> Iterator[dict]:
    """Units of one document; ``rows`` are its frame sentences in order.

    ``clause_rows``: row numbers that yield clauses (None: all); other unit types are never sampled.

    Yields {type, doc_id, area, members, pos, text} and, for clauses, ``part``. ``pos`` is the mean
    frame position of the members. A sentence missing from ``index`` raises KeyError."""
    rows = list(rows)
    if len({r['doc_id'] for r in rows}) > 1:
        raise ValueError('document_units takes one document at a time')
    where = [index[r['sentence_id']] for r in rows]

    def unit(kind, members, text, **extra):
        return {'type': kind, 'doc_id': members[0]['doc_id'], 'area': members[0]['area'],
                'members': [m['sentence_id'] for m in members],
                'pos': sum(m['pos'] for m in members) / len(members), 'text': text, **extra}

    for i, r in enumerate(rows):
        if clause_rows is not None and i not in clause_rows:
            continue
        for k, clause in enumerate(split_clauses(r['text'])):
            yield unit('clause', [r], clause, part=k)
    for r in rows:
        yield unit('sentence', [r], r['text'])
    for size in (2, 3):
        for i in range(len(rows) - size + 1):
            if all(where[j + 1][0] == where[j][0] + 1 and where[j + 1][1] == where[j][1]
                   for j in range(i, i + size - 1)):
                group = rows[i:i + size]
                yield unit(f'window{size}', group, ' '.join(g['text'] for g in group))
