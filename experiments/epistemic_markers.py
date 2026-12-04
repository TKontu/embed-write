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
Lexicon version 1 is kept beside version 2, so that iteration 1 can be scored by the same code.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import re

LEXICON = Path(__file__).resolve().parent / 'data' / 'epistemic_lexicons.json'
DIMENSIONS = ('attributed_own', 'inferred_observed', 'general_particular',
              'prescriptive_descriptive', 'hedged_asserted')


@lru_cache(maxsize=1)
def lexicon() -> dict:
    return json.loads(LEXICON.read_text(encoding='utf-8'))


def families(version: int = 2) -> list[dict]:
    """The families of one lexicon version; version 1 is iteration 1's (EP-01)."""
    lex = lexicon()
    if version == 2:
        return lex['families']
    if version == 1:
        return [f for f in lex['families'] if f.get('since', 1) == 1] + lex['retired']
    raise ValueError(f'unknown lexicon version {version}')


@lru_cache(maxsize=2)
def _compiled(version):
    out = []
    for f in families(version):
        parts = []
        if f.get('words'):
            words = sorted(f['words'], key=lambda w: (-len(w), w))
            body = '|'.join(re.escape(w).replace(r'\ ', r'\s+') for w in words)
            parts.append(rf'(?i:\b(?:{body})\b)')
        parts += [f'(?:{r})' for r in f.get('regex', ())]
        out.append((f['id'], f['dimension'], f['pole'] == 'high', re.compile('|'.join(parts))))
    return out


def score(text: str, version: int = 2) -> dict[str, dict]:
    """{dimension: {'score': signed, 'high': float, 'low': float, 'hits': ['family: text', ...]}}."""
    counts = {d: [0, 0] for d in DIMENSIONS}
    hits = {d: [] for d in DIMENSIONS}
    for name, dim, high, pattern in _compiled(version):
        for m in pattern.finditer(text):
            counts[dim][0 if high else 1] += 1
            hits[dim].append(f'{name}: {m[0].strip()}')
    return {d: {'score': (h - low) / (h + low + 1), 'high': h / (h + 1), 'low': low / (low + 1),
                'hits': hits[d]}
            for d, (h, low) in counts.items()}
