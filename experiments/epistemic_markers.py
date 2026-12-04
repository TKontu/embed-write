"""EP-01 pilot method M: graded marker scores on five epistemic dimensions (English only).

Caller: ``python -m experiments.epistemic_dims`` (experiment code, not product code).

Every marker family, its pole and its literature source sit in one tracked file,
``experiments/data/epistemic_lexicons.json``; none was taken from the corpus. For one unit and one
dimension, let H and L be the number of non-overlapping matches of the families of the high and the
low pole. The score is ``(H - L) / (H + L + 1)``: signed, inside (-1, 1), 0 when nothing fired or
the poles balance, and moving towards a pole as more markers point to it. Each match counts once;
families carry no weights. A unit with no match on a dimension is "not measurable by M" there.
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


@lru_cache(maxsize=1)
def _compiled():
    out = []
    for f in lexicon()['families']:
        parts = []
        if f.get('words'):
            words = sorted(f['words'], key=lambda w: (-len(w), w))
            body = '|'.join(re.escape(w).replace(r'\ ', r'\s+') for w in words)
            parts.append(rf'(?i:\b(?:{body})\b)')
        parts += [f'(?:{r})' for r in f.get('regex', ())]
        out.append((f['id'], f['dimension'], f['pole'] == 'high', re.compile('|'.join(parts))))
    return out


def score(text: str) -> dict[str, dict]:
    """{dimension: {'score': float, 'hits': ['family: matched text', ...]}} for one unit."""
    counts = {d: [0, 0] for d in DIMENSIONS}
    hits = {d: [] for d in DIMENSIONS}
    for name, dim, high, pattern in _compiled():
        for m in pattern.finditer(text):
            counts[dim][0 if high else 1] += 1
            hits[dim].append(f'{name}: {m[0].strip()}')
    return {d: {'score': (h - low) / (h + low + 1), 'hits': hits[d]}
            for d, (h, low) in counts.items()}
