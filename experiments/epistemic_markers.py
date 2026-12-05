"""EP-01 pilot method M: graded marker scores on five epistemic dimensions (English only).

Caller: ``python -m experiments.epistemic_dims`` (experiment code, not product code).

Every marker family, its pole and its literature source sit in one tracked file,
``experiments/data/epistemic_lexicons.json``; none was taken from the corpus. For one unit and one
dimension, let H and L be the number of non-overlapping matches of the families of the high and the
low pole. The score is ``(H - L) / (H + L + 1)``: signed, inside (-1, 1), 0 when nothing fired or
the poles balance, and moving towards a pole as more markers point to it. Each match counts once;
families carry no weights. A unit with no match on a dimension is "not measurable by M" there.

The evidence for each pole is also given alone, as ``H / (H + 1)`` and ``L / (L + 1)`` (0 when that
pole's families did not fire), because one pole can be measurable when the other is not (EP-09).
Lexicon versions 1 and 2 are kept, so that the earlier iterations can be scored by the same code.

Version 3 (EP-15) has six dimensions (``AXES``; attributed vs own became two) and is exclusive: a
stretch of text counts once, for one family of one dimension. Where matches overlap the longer one
wins, and at equal length the family that comes first in the file. A family may name a pattern
(``unless``) that cancels its hits in a unit. A named group (``mark``) limits the counted stretch, so that
a quotation is marked by its opening and not by all the words in it.

Version 4 (EP-18) is version 3 without ``descriptive_predicates`` and with the five families that fell under
the floor in audit 3's read narrowed and read once; a family below the floor was dropped. A unit of several
sentences is scored by ``score_members``: the matches of its sentences are added up, so that a pattern
anchored at the start of a sentence also matches in the second one.

Version 5 (EP-17) is version 4 with three families changed (``version_5`` in the file), and two wide families of
modals. A wide family marks nothing: it only keeps a sentence out of the marker-free group of its dimension.
``wording_share`` measures how far one wording makes up a family.

Version 6 (EP-21) is version 5 with the quotation and reporting-verb families read again, without ``past_events``,
whose words are now a wide family, and with ``definite_occasions`` for the particular pole. ``cancelled`` counts the
hits that an ``unless`` pattern takes away.
"""
from __future__ import annotations

import collections
from functools import lru_cache
import json
from pathlib import Path
import re

LEXICON = Path(__file__).resolve().parent / 'data' / 'epistemic_lexicons.json'
DIMENSIONS = ('attributed_own', 'inferred_observed', 'general_particular',
              'prescriptive_descriptive', 'hedged_asserted')
AXES = ('attribution_frame', 'stance_other_own', *DIMENSIONS[1:])  # versions 3 to 6


def dimensions(version: int) -> tuple[str, ...]:
    return AXES if version >= 3 else DIMENSIONS


@lru_cache(maxsize=1)
def lexicon() -> dict:
    return json.loads(LEXICON.read_text(encoding='utf-8'))


def families(version: int = 2) -> list[dict]:
    """The families of one lexicon version; version 1 is iteration 1's (EP-01)."""
    lex = lexicon()
    if version == 3:
        return lex['version_3']['families']
    if version == 4:
        new = lex['version_4']
        changed = {f['id']: f for f in new['families']}
        gone = {f['id'] for f in new['removed'] + new['dropped']}
        return [changed.get(f['id'], f) for f in lex['version_3']['families'] if f['id'] not in gone]
    if version in (5, 6):
        new = lex[f'version_{version}']
        changed, gone = {f['id']: f for f in new['families']}, {f['id'] for f in new.get('removed', []) + new['dropped']}
        kept = [changed.pop(f['id'], f) for f in families(version - 1) if f['id'] not in gone]
        return kept + list(changed.values())
    if version == 2:
        return lex['families']
    if version == 1:
        return [f for f in lex['families'] if f.get('since', 1) == 1] + lex['retired']
    raise ValueError(f'unknown lexicon version {version}')


@lru_cache(maxsize=8)
def _compiled(version):
    out = []
    for f in families(version):
        parts = []
        if f.get('words'):
            words = sorted(f['words'], key=lambda w: (-len(w), w))
            body = '|'.join(re.escape(w).replace(r'\ ', r'\s+') for w in words)
            parts.append(rf'(?i:\b(?:{body})\b)')
        parts += [f'(?:{r})' for r in f.get('regex', ())]
        unless = re.compile(f['unless']) if f.get('unless') else None
        out.append((f['id'], f['dimension'], f['pole'] == 'high', re.compile('|'.join(parts)), unless))
    return out


def exclusive(found: list[dict]) -> list[dict]:
    """The matches that stay when no character may count twice: longer first, then family order."""
    kept = []
    for m in sorted(found, key=lambda m: (m['start'] - m['end'], m['order'], m['start'])):
        if all(m['end'] <= k['start'] or k['end'] <= m['start'] for k in kept):
            kept.append(m)
    return sorted(kept, key=lambda m: m['start'])


def matches(text: str, version: int = 2) -> list[dict]:
    """Every counted match: family, dimension, high (bool), start, end, order of the family."""
    found = []
    for order, (name, dim, high, pattern, unless) in enumerate(_compiled(version)):
        if unless and unless.search(text):
            continue
        for m in pattern.finditer(text):
            marked = next((k for k, v in m.groupdict().items() if v is not None), 0)
            start, end = m.span(marked)
            found.append({'family': name, 'dimension': dim, 'high': high, 'start': start, 'end': end,
                          'order': order})
    return exclusive(found) if version >= 3 else found


def cancelled(text: str, version: int) -> dict[str, int]:
    """{family: matches that its ``unless`` pattern cancels in this text}, before overlaps are settled."""
    found = {name: sum(1 for _ in pattern.finditer(text)) for name, _, _, pattern, unless in _compiled(version)
             if unless and unless.search(text)}
    return {name: n for name, n in found.items() if n}


@lru_cache(maxsize=8)
def _wide(version):
    return {d: re.compile(p) for d, p in lexicon().get(f'version_{version}', {}).get('wide', {}).items()}


def wide(text: str, version: int) -> dict[str, bool]:
    """{dimension: whether a word of its wide family occurs}; such a sentence is not marker-free there."""
    return {d: bool(p.search(text)) for d, p in _wide(version).items()}


_FUNCTION = set('a an the it we one this that these is was were be been being can may could from on to of in and at by'.split())


def wording(text: str) -> str:
    """The wording of a marked stretch: the first four letters of its first word that is no function word."""
    words = re.findall(r'[a-z]+', text.lower())
    return next((w for w in words if w not in _FUNCTION), words[0] if words else '')[:4]


def wording_share(hits) -> dict:
    """The wording that most of the marked stretches ``hits`` share, and its share."""
    count = collections.Counter(map(wording, hits))
    if not count:
        return {'wording': None, 'share': 0.0, 'hits': 0}
    top = max(sorted(count), key=count.get)
    return {'wording': top, 'share': count[top] / sum(count.values()), 'hits': sum(count.values())}


def wording_cap(version: int) -> dict:
    """The cap of version 5; version 6 keeps it."""
    return lexicon()[f'version_{min(version, 5)}']['wording_cap']


def over_cap(hits_by_family: dict, version: int = 5) -> list[str]:
    """The capped families in which one wording makes up more than the cap; caller: the freeze of the run."""
    rule = wording_cap(version)
    return [f for f in rule['families'] if f in hits_by_family and wording_share(hits_by_family[f])['share'] > rule['cap']]


def graded(high, low) -> dict:
    """Score and evidence per pole from counted matches (numbers or arrays)."""
    return {'score': (high - low) / (high + low + 1), 'high': high / (high + 1), 'low': low / (low + 1)}


def tally(text: str, version: int = 2) -> dict[str, list[int]]:
    """{dimension: [matches of the high pole, of the low pole]}."""
    counts = {d: [0, 0] for d in dimensions(version)}
    for m in matches(text, version):
        counts[m['dimension']][0 if m['high'] else 1] += 1
    return counts


def score_members(texts, version: int = 2) -> dict[str, dict]:
    """``score`` of a unit made of these sentences: each is matched alone, the counts are added up."""
    hits = {d: [] for d in dimensions(version)}
    counts = {d: [0, 0] for d in hits}
    for text in texts:
        for m in matches(text, version):
            counts[m['dimension']][0 if m['high'] else 1] += 1
            hits[m['dimension']].append(f"{m['family']}: {text[m['start']:m['end']].strip()}")
    return {d: {**graded(h, low), 'hits': hits[d]} for d, (h, low) in counts.items()}


def score(text: str, version: int = 2) -> dict[str, dict]:
    """{dimension: {'score': signed, 'high': float, 'low': float, 'hits': ['family: text', ...]}}."""
    return score_members([text], version)
