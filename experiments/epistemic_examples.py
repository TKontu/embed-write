"""Rule-chosen example units of one dimension (EP-09); caller ``python -m experiments.epistemic_dims``.

Nothing is picked by reading. Five groups of at most five units: ``both_high``, ``both_low`` and
``disagree`` by the ranks of the marker and the direction score; ``free_high`` and ``free_low`` are a
seeded random sample of units with no marker of the dimension, from the top and the bottom tenth of
the direction score. In a group at most one unit comes from a document and two from an area. Exact
duplicates, conversion debris and non-sentences (EP-18) never enter. Only numbers are held; texts are
fetched afterwards.

The blind reading of EP-18 is here too: ``draw_blind`` picks the sentences, ``tally_blind`` joins the labels
with the groups. A reader sees only the mixed texts; the groups are drawn again, by the same seed, after the
labels are complete.
"""
from __future__ import annotations

import re

import numpy as np

from experiments import epistemic_stats as es
from experiments import epistemic_units as eu

KINDS = {'both_high': 'high', 'both_low': 'low', 'disagree': None, 'free_high': 'high', 'free_low': 'low'}
PER_GROUP, PER_DOCUMENT, PER_AREA = 5, 1, 2
MIN_WORDS, MAX_NON_LETTER, MAX_SINGLE = 6, 0.30, 0.20
_WORD = re.compile(r'[^\W\d_]+')


def is_debris(text: str) -> bool:
    """Mechanical: fewer than 6 words; more than 30 % of the visible characters are not letters; more
    than 20 % of the words are single letters (spaced-out print); or a replacement character."""
    words, visible = _WORD.findall(text), [c for c in text if not c.isspace()]
    return (len(words) < MIN_WORDS
            or sum(not c.isalpha() for c in visible) > MAX_NON_LETTER * len(visible)
            or sum(len(w) == 1 for w in words) > MAX_SINGLE * len(words)
            or '�' in text)


_END = re.compile(r'[.!?][\"”’\')\]]*(?:\s?\[?\d{1,3}(?:\s?[,–-]\s?\d{1,3})*\]?)?$')
_START = re.compile(r'[\"“‘\'(]*[A-Z]')
_CITED = re.compile(r'\bpp?\. ?\d|\bVol\.|\bISBN\b|\bdoi\b|\bReport No\b|\b[A-Z][a-z]+, [A-Z]\.[ ,](?:.*\b(?:1[6-9]|20)\d\d\b)')
_VERB = re.compile(
    r'\b(?:[Ii]|[Ww]e|[Yy]ou|[Tt]hey|[Hh]e|[Ss]he|[Ii]t|[Tt]here|[Tt]his|[Ww]ho|which|that) (?:\w+ly |also |not )?[a-z]{2,}'
    r'|\b[a-z]{2,}(?<![su])s (?:the|an?|that|to|its|their|his|her|our|this|these|those|no|how|whether|why|us|it|them|one|\d)\b'
    r'|^(?:Please |Also,? |Always |Never )?(?:See|Consider|Let|Suppose|Note|Recall|Assume|Use|Make|Take|Give|Keep|Ensure|Avoid|Develop|'
    r'Establish|Require|Provide|Include|Identify|Review|Remove|Replace|Inspect|Check|Verify|Conduct|Implement|Revise|Define|Finalize|Publish|'
    r'Do|Try|Look|Think|Imagine|Compare|Apply|Select|Choose|Install|Maintain|Increase|Reduce|Adopt)\b')


def is_non_sentence(text: str) -> bool:
    """Mechanical: no closing mark, no capital at the start, a bibliography entry, or no sign of a finite verb.

    Strict on purpose, because it only decides what may be shown as an example: some real sentences fall too
    (a plain present verb that none of the cues knows), and some headings with a full stop pass."""
    text = ' '.join(text.split())
    return bool(not _END.search(text) or not _START.match(text) or _CITED.search(text)
                or not (eu._has_finite(text) or _VERB.search(text)))


def _capped(order, doc, area) -> list[int]:
    rows, docs, areas = [], set(), {}
    for i in order:
        if doc[i] not in docs and areas.get(area[i], 0) < PER_AREA:
            rows.append(int(i))
            docs.add(doc[i])
            areas[area[i]] = areas.get(area[i], 0) + 1
            if len(rows) == PER_GROUP:
                break
    return rows


def pick(m, d, free, usable, doc, area, seed: int) -> dict[str, dict]:
    """{kind: {'rows': [...], 'candidates': int}}.

    ``m``, ``d``: scores; ``free``: no marker of either pole; ``usable``: neither debris nor a non-sentence; ``area``: per
    unit. Ranks and deciles are over all units given, the choice is among the usable ones."""
    a, b = ((es.ranks(v) - 0.5) / len(v) for v in (m, d))
    keys = {'both_high': -np.minimum(a, b), 'both_low': np.maximum(a, b), 'disagree': -np.abs(a - b)}
    out = {}
    for kind, key in keys.items():
        order = np.argsort(key, kind='stable')
        out[kind] = {'rows': _capped(order[usable[order]], doc, area), 'candidates': int(usable.sum())}
    for n, (kind, tail) in enumerate((('free_high', b >= 0.9), ('free_low', b <= 0.1))):
        pool = np.flatnonzero(usable & free & tail)
        order = np.random.default_rng([seed, n]).permutation(pool)
        out[kind] = {'rows': _capped(order, doc, area), 'candidates': len(pool)}
    return out


# --- blind reading (EP-18) ----------------------------------------------------------------------------

BLIND = {'top': 14, 'bottom': 14, 'free_top': 8, 'free_bottom': 8, 'middle': 8, 'fiftieth': 8}
LABELS = ('high', 'low', 'neither', 'non_sentence')


def draw_blind(d, free, usable, seed: int) -> list[tuple[int, str]]:
    """[(row, group)] of one dimension in mixed order; no row twice.

    top, bottom: the outer tenths of ``d``; free_top, free_bottom: marker-free rows of these tenths, after the
    first two groups; middle: ranks between 45 % and 55 %; fiftieth: the top fiftieth, after the others (EP-17). ``usable``: not debris."""
    rank, rng, taken, out = (es.ranks(d) - 0.5) / len(d), np.random.default_rng(seed), set(), []
    pools = {'top': rank >= 0.9, 'bottom': rank <= 0.1, 'free_top': free & (rank >= 0.9),
             'free_bottom': free & (rank <= 0.1), 'middle': (rank > 0.45) & (rank < 0.55), 'fiftieth': rank >= 0.98}
    for group, count in BLIND.items():
        order = [int(i) for i in rng.permutation(np.flatnonzero(pools[group] & usable)) if i not in taken][:count]
        taken |= set(order)
        out += [(i, group) for i in order]
    return [out[i] for i in rng.permutation(len(out))]


def tally_blind(drawn, labels, free) -> dict:
    """Counts of the labels per group; ``marker_free_top`` and ``marker_free_bottom`` pool every marker-free
    row of a tenth, whichever group drew it."""
    groups = {g: [label for (_, x), label in zip(drawn, labels) if x == g] for g in BLIND}
    for side in ('top', 'bottom'):
        groups[f'marker_free_{side}'] = [label for (i, x), label in zip(drawn, labels) if x.endswith(side) and free[i]]
    return {g: {'read': len(v), **{k: v.count(k) for k in LABELS}} for g, v in groups.items()}
