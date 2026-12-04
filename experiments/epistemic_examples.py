"""Rule-chosen example units of one dimension (EP-09); caller ``python -m experiments.epistemic_dims``.

Nothing is picked by reading. Five groups of at most five units: ``both_high``, ``both_low`` and
``disagree`` by the ranks of the marker and the direction score; ``free_high`` and ``free_low`` are a
seeded random sample of units with no marker of the dimension, from the top and the bottom tenth of
the direction score. In a group at most one unit comes from a document and two from an area. Exact
duplicates and conversion debris never enter. Only numbers are held; texts are fetched afterwards.
"""
from __future__ import annotations

import re

import numpy as np

from experiments import epistemic_stats as es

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

    ``m``, ``d``: scores; ``free``: no marker of either pole; ``usable``: not debris; ``area``: per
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
