"""MV-12: section outline, the shared section key, and the reader of membership files.

Section key (both MV-08 ``moves_frame`` and MV-11 ``moves_paragraphs`` derive it here, the same way):
``<doc_id>#<16 hex>``, the sha256 of the section's own heading text (normalised by ``norm``) and the occurrence
number of that text among the document's headings (so a repeated heading is keyed apart). Text before the first
heading has the empty text. It depends neither on the section's index nor on its nesting, so it joins across the two
files where the cleaned document (MV-08) and the raw source (MV-11) number their sections differently, and where the
cleaning rewrote every heading to level 1 (the cleaned documents carry no nesting; MV-11's raw sources do). ``section_level`` is the Markdown heading depth (0
before the first heading); ``*_section_path`` lists the file's own indices of the enclosing sections, outermost first.

Callers: ``moves_frame.membership``, ``moves_paragraphs.membership`` (``section_outline``) and
``placement_recovery.run`` (``read_membership``). Heading levels come from ``annotation_sample._sections`` itself
(its ``outline`` argument); there is no second parser. ``section_type`` stays ``unknown``: the frame has no genre
heading map (the corpus is multi-subject), so the section types are not derived here.
"""
from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path

from experiments import epistemic_corpus as ec, epistemic_frame as ef
from experiments.annotation_sample import _sections


def norm(text: str) -> str:
    return ' '.join(ef.unescape(text).split())


def section_outline(doc_id: str, markdown: str) -> dict:
    """``section_index -> {section_level, section_path, section_key}`` for every section of ``markdown``."""
    raw = {}
    for _ in _sections(markdown, {}, outline=raw):
        pass
    out, stack, seen = {}, [], Counter()  # stack of (level, index, normalised text)
    out[0] = {'section_level': 0, 'section_path': [], 'section_key': _key(doc_id, ('',), 0)}
    for index in sorted(raw):
        level, text = raw[index]
        while stack and stack[-1][0] >= level:
            stack.pop()
        path = [i for _, i, _ in stack]
        stack.append((level, index, norm(text)))
        own = (norm(text),)
        seen[own] += 1
        out[index] = {'section_level': level, 'section_path': path, 'section_key': _key(doc_id, own, seen[own])}
    return out


def _key(doc_id: str, texts: tuple, nth: int) -> str:
    body = '\n'.join(texts) + '\n' + str(nth)
    return doc_id + '#' + hashlib.sha256(body.encode('utf-8')).hexdigest()[:16]


def read_membership(path) -> 'MembershipReader':
    return MembershipReader(path)


class MembershipReader:
    """Iterate the mapped rows of a membership file (``paragraph`` and ``section_key`` both set).

    Rows left out are counted, never dropped silently: ``unmapped`` holds ``paragraph:<reason>`` for a null
    paragraph, ``section`` for a mapped paragraph without a section key and ``paragraph_size_frame`` for a mapped
    row without its frame size (a reader would otherwise fail on it); ``rows`` counts every row read. Files
    from before MV-12 (field ``section``, ``paragraph_size``) are read with ``section_key`` taken from ``section``.
    Streamed: one row at a time.
    """

    def __init__(self, path):
        self.path, self.unmapped, self.rows = Path(path), Counter(), 0

    def __iter__(self):
        self.unmapped, self.rows = Counter(), 0
        for r in ec.read_jsonl(self.path):
            self.rows += 1
            if 'section_key' not in r and 'section' in r:  # pre-MV-12 file
                r = dict(r, section_key=r['section'], paragraph_size_frame=r.get('paragraph_size'))
            if r.get('paragraph') is None:
                self.unmapped[f"paragraph:{r.get('reason', 'unknown')}"] += 1
            elif r.get('section_key') is None:
                self.unmapped['section'] += 1
            elif r.get('paragraph_size_frame') is None:
                self.unmapped['paragraph_size_frame'] += 1
            else:
                yield r

