"""EP-10 body-sentence frame of the converted corpus, rules v1 and v2 (private output only).

Caller: ``python -m experiments.epistemic_frame build --converted DIR --out DIR --rules v1|v2
[--bounds JSON] [--boilerplate JSON]`` and ``... compare --old DIR --new DIR [--old-units
DIR --new-units DIR]``. The frame is what
``python -m experiments.epistemic_corpus units --frame`` reads.

``--bounds`` is a private ``{doc_id: [start heading regex, end heading regex]}`` map for documents
with hand-set body bounds; ``--boilerplate`` is the intake report with ``flags[].text``. They hold
corpus material, so they are arguments and not code.

v1 describes the frame of 2026-12-02. Its sentence rules were reconstructed from that frame and its
per-document drop counts, not copied (see docs/discovery/epistemic-frame-v2-r313.md for how exact it
is). v2 first cleans each document's lines (``clean_blocks``), writes the cleaned Markdown to
``OUT/converted`` and takes its sentences from there. Pass that directory to ``units --converted``.

Ids are those of ``document_sentences`` in both versions: document id, hash of the sentence text, and
``#n`` for the n-th repeat. Unchanged text therefore keeps its id, changed text gets a new one. (The
``#n`` of a repeated sentence can move when v2 drops or adds an earlier copy.)

Memory: one document at a time, plus the corpus word counter. ``compare`` holds one document of each
frame, or the digests of one unit type.
"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import groupby
import hashlib
import json
from pathlib import Path
import re
import resource
from statistics import median
from typing import NamedTuple

from experiments.annotation_sample import _sections, document_sentences
from experiments.epistemic_units import TYPES
from service.segment import segment_sentences

_WORD = re.compile(r'[A-Za-z]+')
_URL = re.compile(r'https?:|www\.')
_LEADER = re.compile(r'\.{4,}')
_MIN_COUNT = 3  # a word seen this often in the corpus is not an OCR error
_FINITE = re.compile(
    r"\b(is|are|was|were|be|been|has|have|had|do|does|did|can|could|may|might|must|shall|should|will|would|"
    r"cannot|became|made|used|shows?|showed|refers?|said|says|states?|stated|describes?|provides?|includes?|"
    r"included|requires?|required|occurs?|occurred|indicates?|indicated|fail(s|ed)|relates?|believe)\b", re.I)


def words(text: str) -> list[str]:
    return _WORD.findall(text)


def alpha_share(text: str) -> float:
    return sum(c.isalpha() for c in text) / len(text) if text else 0.0


# --- sentence rules shared by both versions --------------------------------------------------

def is_url(text, vocab=None):
    """Holds a web address."""
    return bool(_URL.search(text))


def is_contents(text, vocab=None):
    """Table-of-contents line: four or more dots in a row."""
    return bool(_LEADER.search(text))


def _numbered_note(text):
    return re.match(r'\d+\s+[A-Z“"(]', text)


def is_reference(text, vocab=None):
    """Numbered note without a finite-verb cue: a bibliographic entry."""
    return bool(_numbered_note(text)) and not _FINITE.search(text)


def is_footnote(text, vocab=None):
    """Numbered note with a finite-verb cue: a footnote sentence."""
    return bool(_numbered_note(text)) and bool(_FINITE.search(text))


def is_nonalpha(text, vocab=None):
    """Fewer than 60 % of the characters are letters (formulas, numbers)."""
    return alpha_share(text) < 0.6


def is_fragment(text, vocab=None):
    """Starts with a lower-case letter."""
    return text[:1].islower()


def is_caps(text, vocab=None):
    """No lower-case letter at all."""
    return text == text.upper()


def is_ocr(text, vocab):
    """More than 15 % of the words (two letters or more, acronyms aside) are rare in the corpus."""
    found = [w for w in words(text) if len(w) > 1 and not w.isupper()]
    return bool(found) and sum(w.lower() not in vocab for w in found) / len(found) > 0.15


def is_list_entry(text, vocab=None):
    """Log or checklist entry: a two- to four-character upper-case code, a spaced dash, text."""
    return bool(re.match(r'[A-Z][A-Z0-9]{1,3} - ', text))


def is_noword(text, vocab=None):
    """Mail header line."""
    return bool(re.match(r'(To|Cc): ', text))


# --- v1 ----------------------------------------------------------------------------------------

def v1_short(text, vocab=None):
    """Under 40 characters."""
    return len(text) < 40


def v1_table(text, vocab=None):
    """Holds a pipe character anywhere."""
    return '|' in text


def v1_caption(text, vocab=None):
    """Starts like a caption, source line or note, or is a lettered label of at most 120 characters
    without a finite-verb cue."""
    if re.match(r'\(?(figure|table|note|source|photo)\b', text, re.I):
        return True
    return len(text) <= 120 and bool(re.match(r'\([a-z]\)\s', text)) and not _FINITE.search(text)


V1_RULES = (('short', v1_short), ('table', v1_table), ('url', is_url), ('contents', is_contents),
            ('reference', is_reference), ('footnote', is_footnote), ('caption', v1_caption),
            ('nonalpha', is_nonalpha), ('fragment', is_fragment), ('caps', is_caps), ('ocr', is_ocr),
            ('list', is_list_entry), ('noword', is_noword))

# the first back-matter heading after 30 % of the sentences ends the body for good
_V1_END = re.compile(r'^(\d+(\.\d+)*\.?\s*)?(references?|bibliography|works cited|literature cited|'
                     r'notes and references|appendix\b|appendices|index$)', re.I)
# unanchored on purpose: this is what v1 did ("Preferences" matches ``references?$``)
_V1_SKIP = re.compile(r'contents|endnote|footnote|references?$|bibliography|abbreviation|acronym|glossary|'
                      r'^figures|^tables|board member|filed the following|list of (figures|tables)|acknowledg',
                      re.I)


def _first(rules, text, vocab):
    return next((name for name, rule in rules if rule(text, vocab)), None)


def v1_reason(text: str, vocab) -> str | None:
    """Drop reason of one body sentence under v1, or None."""
    return _first(V1_RULES, text, vocab)


class _Bounds:
    """Hand-set body bounds of one document; a document without them starts inside its body."""

    def __init__(self, pair):
        self.pair, self.on, self.done = pair, pair is None, False

    def reason(self, heading: str) -> str | None:
        if self.pair:
            if not self.on and re.search(self.pair[0], heading, re.I):
                self.on = True
            elif self.on and re.search(self.pair[1], heading, re.I):
                self.done = True
        return 'before_body' if not self.on else 'after_body' if self.done else None


# --- v2: lines ---------------------------------------------------------------------------------

_MATH = re.compile(r'(?<!\\)\$[^$]+(?<!\\)\$')
_ESCAPE = re.compile(r'\\([!-/:-@\[-`{-~])')


def unescape(text: str) -> str:
    """Remove Markdown backslash escapes and keep the escaped character.

    Outside ``$...$`` repeated (nested) escapes are removed too; inside, one level, because LaTeX
    commands need the backslash that remains."""
    def plain(part):
        while (new := _ESCAPE.sub(r'\1', part)) != part:
            part = new
        return part

    out, at = [], 0
    for m in _MATH.finditer(text):
        out += [plain(text[at:m.start()]), _ESCAPE.sub(r'\1', m[0])]
        at = m.end()
    return ''.join(out) + plain(text[at:])


def is_table_row(line: str) -> bool:
    """Starts with a pipe or holds three or more: one or two pipes occur in prose formulas."""
    return line.startswith('|') or line.count('|') > 2


def is_equation_line(line: str) -> bool:
    """Display-math fence, LaTeX environment, or a line that is one ``$...$`` formula."""
    return bool(re.match(r'\$\$|\\+(begin|end|tag)\b', line) or re.fullmatch(r'\$[^$]+\$\s*[.,;]?', line))


def is_image_line(line: str) -> bool:
    """Image placeholder or image link alone on its line."""
    return bool(re.fullmatch(r'\[image\]|!\[[^\]]*\]\([^)]*\)', line))


def is_caption_line(line: str) -> bool:
    """Figure or table caption, source line or note. "Figure 4 shows ..." is a sentence, not a caption."""
    if re.match(r'(figure|fig\.|table)\s+[\w.-]+\s+(\([a-z]\)\s+)?(\w+ly\s+|also\s+)?'
                r'(is|are|was|shows?|presents?|illustrates?|gives?|lists?|summari[sz]es?|depicts?|displays?|'
                r'compares?|provides?|describes?|contains?|indicates?|reveals?|may|can)\b', line, re.I):
        return False
    return bool(re.match(r'\(?(figure:|(figure|fig\.|table)\s*(\d|(?-i:[A-Z])[\d.:\s-])|notes?:|source:|photo\b)', line, re.I))


_MARKER = re.compile(r'(?:[\x88•●◦·‣▪]\s*|[-*+]\s+|\d{1,2}[.)]\s+|\((?:[a-z]|[ivx]{1,4}|\d{1,2})\)\s*|[a-z][.)]\s+)'
                     r'(?=\S)')


def is_full_sentence(text: str) -> bool:
    """At least three words, upper-case start, closing punctuation, and mostly lower-case words.

    No verb list, so short directives pass; names, places and imprints fail on the word case."""
    found = words(text)
    return (len(found) > 2 and bool(re.match(r'["“\'‘(\[]?[A-Z0-9]', text))
            and bool(re.search(r'([.?!:;]["”’)\]]*(\d{1,3}|\[\d+\])?|[;,] (and|or))$', text))
            and sum(w.islower() for w in found[1:]) / (len(found) - 1) >= 0.6)


# a citation number after closing punctuation: ``end.”3 Next`` and ``end.45 Next``
_CITED = re.compile(r'(?:(?<=[a-z]{2}[.?!])|(?<=[.?!]["”’)]))\s?(?:\d{1,3}|\[\d+(?:[,–-]\s*\d+)*\])\s+(?=["“]?[A-Z])')
# a sentence end the splitter protects (inside quotation marks or brackets) or that lost its space
_INNER = re.compile(r'(?<=[a-z]{3}[.?!])\s*(?=[A-Z][a-z]*[\s,]+[a-z])')
_ABBREVIATION = re.compile(r'\b(Figs?|Nos?|[Vv]ol|Eqs?|[Ss]ecs?|Refs?|Chs?|Drs?|Mrs?|St|Prof|approx|Capt|Gen|Sgt|Col|Inc|'
                           r'Corp|Dept|Univ|Press|Proc|Ann|Rev|Amer|Assoc)\.\s*$')


def split_merged(text: str) -> list[str]:
    """Cut where the splitter misses a sentence end: after a citation number, at a glued period, and at
    a sentence end inside quotation marks or brackets."""
    cuts = sorted({m.end() for rx in (_CITED, _INNER) for m in rx.finditer(text)
                   if not _ABBREVIATION.search(text[:m.start()])})
    return [p for a, b in zip([0] + cuts, cuts + [len(text)]) if (p := text[a:b].strip())]


class Block(NamedTuple):
    heading: str | None
    section: int
    text: str
    reason: str | None  # drop reason; None is prose


def _continues(left: str, right: str) -> bool:
    """``left`` stops inside a sentence and ``right`` goes on in lower case (not a lettered bullet)."""
    return bool(re.search(r'[a-z,]$', left) and re.match(r'(a\s+[a-z]|[a-z]{2})', right)
                and not _URL.match(right))


def clean_blocks(lines, changes: Counter | None = None) -> list[Block]:
    """v2 line rules for the (heading, section, line) triples of one document, in order.

    Unescape; drop table rows, equation lines, image lines and captions whole; join a paragraph that
    was broken in mid-sentence (also across dropped lines, never across a heading); then remove list
    markers. An item of a single sentence that is not a full sentence is dropped."""
    changes = Counter() if changes is None else changes
    blocks, last, math_end = [], None, -1
    lines = list(lines)
    for i, (heading, section, raw) in enumerate(lines):
        raw = raw.strip()
        if not raw:
            continue
        text = unescape(raw)
        if i > math_end and raw.startswith('$$') and not raw.endswith('$$', 2):
            # a display block ends at the next fence of the section; without one, only this line goes
            for j in range(i + 1, min(i + 60, len(lines))):
                if lines[j][1] != section:
                    break
                if lines[j][2].strip().endswith('$$'):
                    math_end = j
                    break
        reason = ('equation' if i <= math_end or is_equation_line(raw) or is_equation_line(text) else
                  'table' if is_table_row(raw) else 'image' if is_image_line(text) else
                  'caption' if is_caption_line(text) else None)
        if reason:
            blocks.append(Block(heading, section, raw, reason))
            continue
        changes['unescaped_lines'] += text != raw
        if last is not None and blocks[last].section == section and _continues(blocks[last].text, text):
            blocks[last] = blocks[last]._replace(text=f'{blocks[last].text} {text}')
            changes['joined_paragraphs'] += 1
            continue
        last = len(blocks)
        blocks.append(Block(heading, section, text, None))
    for i, b in enumerate(blocks):
        m = None if b.reason else _MARKER.match(b.text)
        if m:
            body = b.text[m.end():]
            if is_full_sentence(body) or (not body[0].islower() and len(segment_sentences(body)) > 1):
                blocks[i] = b._replace(text=body)
                changes['list_markers_removed'] += 1
            else:
                blocks[i] = b._replace(reason='list_fragment')
    return blocks


# --- v2: sections and sentences ----------------------------------------------------------------

_NUMBER = r'^\W*(?:\d+(?:\.\d+)*\W*)?'
_V2_SECTIONS = (
    ('reference_section', re.compile(_NUMBER + r'(references?( and notes| cited)?|bibliography|works cited|'
                                     r'literature cited|notes and references|linked citations)\b(?!\s+[a-z])', re.I)),
    ('appendix_section', re.compile(_NUMBER + r'(appendix\b|appendices\b|index\W*$)', re.I)),
    ('contents_section', re.compile(_NUMBER + r'(table of )?contents\b', re.I)),
    ('skip_section', re.compile(_NUMBER + r'(end ?notes?\b|foot ?notes?\b|(list of )?(abbreviations?|acronyms?)\b|'
                                r'glossary\b|figures\b|tables\b|list of (figures|tables)|acknowledge?ments?\b)|'
                                r'board member|filed the following', re.I)))


def v2_section(heading: str | None) -> str | None:
    """Reason why the sentences directly under ``heading`` are not body, or None.

    Unlike v1 the patterns are anchored, and a reference list or an appendix heading ends only its own
    section: the body goes on at the next heading."""
    return next((name for name, rx in _V2_SECTIONS if rx.search((heading or '').strip())), None)


def v2_short_debris(text, vocab=None):
    """Under 40 characters and not a full sentence (see ``is_full_sentence``)."""
    return len(text) < 40 and not is_full_sentence(text)


V2_RULES = (('short_debris', v2_short_debris),) + tuple(
    (name, rule) for name, rule in V1_RULES if name not in ('short', 'table', 'caption'))


def v2_reason(text: str, vocab) -> str | None:
    """Drop reason of one sentence of the cleaned document under v2, or None."""
    return _first(V2_RULES, text, vocab)


# --- building ----------------------------------------------------------------------------------

def _squash(text):
    return re.sub(r'\s+', ' ', text.strip().lower())


def _rows(doc_id, sentences, reason_of, boilerplate, vocab, rule, drops, bounded):
    """Frame rows of one document; ``reason_of(i, sentence)`` gives the section-level reason."""
    rows, seen = [], set()
    for i, s in enumerate(sentences):
        text, reason = s['text'], reason_of(i, s)
        if not reason:
            reason = 'boilerplate' if _squash(text) in boilerplate else rule(text, vocab)
            if not reason and text in seen:
                reason = 'duplicate'
            seen.add(text)
        if reason:
            drops[reason] += 1
            continue
        rows.append({'sentence_id': s['sentence_id'], 'doc_id': doc_id, 'area': doc_id.split('/')[0],
                     'section_type': s['section_type'], 'text': text,
                     'context': {'heading': (s['heading'] or '').strip(),
                                 'previous': sentences[i - 1]['text'] if i else '',
                                 'next': sentences[i + 1]['text'] if i + 1 < len(sentences) else ''},
                     'candidate3': bounded})
    for k, row in enumerate(rows):
        row['pos'] = k / len(rows)
    return rows


def rows_v1(doc_id, markdown, vocab, pair=None, boilerplate=frozenset()):
    """(rows, drops, changes) of one document under v1."""
    sentences, bounds, state = document_sentences(doc_id, markdown, {}), _Bounds(pair), {'ended': False}

    def section(i, s):
        heading = (s['heading'] or '').strip()
        if pair is None and _V1_END.search(heading) and i > len(sentences) * 0.3:
            state['ended'] = True
        return (bounds.reason(heading) or ('after_body' if state['ended'] else None)
                or ('skip_section' if _V1_SKIP.search(heading) else None))

    drops = Counter()
    return _rows(doc_id, sentences, section, boilerplate, vocab, v1_reason, drops, pair is not None), drops, Counter()


def _markdown(blocks) -> str:
    """Cleaned document: headings and one sentence group per paragraph, safe against new structure."""
    out, section = [''], None
    for b in blocks:
        if b.section != section:
            section = b.section
            if b.heading is not None:
                out += ['# ' + b.heading, '']
        text = re.sub(r'\s+', ' ', b.text)
        out += ['\\' + text if re.match(r'#{1,6}(\s|$)|```|~~~', text) else text, '']
    return '\n'.join(out)


def clean_document(markdown: str, pair=None):
    """(cleaned Markdown, dropped sentences per reason, changes) of one document under v2."""
    drops, changes, kept, bounds = Counter(), Counter(), [], _Bounds(pair)
    sections = groupby(_sections(markdown, {}), key=lambda p: p[2])
    for index, paragraphs in sections:
        paragraphs = list(paragraphs)
        heading = paragraphs[0][1]
        reason = bounds.reason((heading or '').strip()) or v2_section(heading)
        lines = [(heading, index, line) for *_, text in paragraphs for line in text.split('\n')]
        if reason and reason != 'contents_section':
            drops[reason] += sum(len(segment_sentences(line)) for _, _, line in lines)
            continue
        for b in clean_blocks(lines, changes):
            if b.reason:
                drops[b.reason] += len(segment_sentences(b.text))
                continue
            parts = split_merged(b.text)
            if len(parts) > 1:  # count only the cuts the splitter would not have made
                changes['merged_splits'] += max(0, sum(len(segment_sentences(p)) for p in parts)
                                                - len(segment_sentences(b.text)))
            for part in parts:
                if reason and not (len(words(part)) > 7 and is_full_sentence(part) and not is_contents(part)):
                    drops[reason] += len(segment_sentences(part))
                else:
                    kept.append(b._replace(text=part))
    return _markdown(kept), drops, changes


def rows_v2(doc_id, markdown, vocab, pair=None, boilerplate=frozenset()):
    """(rows, drops, changes, cleaned Markdown) of one document under v2."""
    cleaned, drops, changes = clean_document(markdown, pair)
    rows = _rows(doc_id, document_sentences(doc_id, cleaned, {}), lambda i, s: None, boilerplate, vocab,
                 v2_reason, drops, pair is not None)
    return rows, drops, changes, cleaned


def vocabulary(paths) -> set[str]:
    """Words (lower case) with three or more corpus occurrences; reads one file at a time."""
    counts = Counter()
    for path in paths:
        counts.update(w.lower() for w in words(path.read_text(encoding='utf-8')))
    return {w for w, n in counts.items() if n >= _MIN_COUNT}


def sha256(path) -> str:
    with open(path, 'rb') as fh:
        return hashlib.file_digest(fh, 'sha256').hexdigest()


def build(converted, out, rules: str, bounds=None, boilerplate=()) -> dict:
    """Write ``frame.jsonl`` and ``stats.json`` (v2: also ``converted/``) under ``out``."""
    converted, out, bounds = Path(converted), Path(out), bounds or {}
    boilerplate = {_squash(t) for t in boilerplate}
    paths = {str(p.relative_to(converted)): p for p in converted.rglob('*.md')}
    if not paths:
        raise ValueError(f'no .md file under {converted}')
    if missing := set(bounds) - set(paths):
        raise ValueError(f'{len(missing)} documents of the bounds map are not in the corpus')
    if rules == 'v2' and (out / 'converted').resolve() == converted.resolve():
        raise ValueError('v2 would overwrite its input')
    vocab = vocabulary(paths.values())
    out.mkdir(parents=True, exist_ok=True)
    documents, dropped, changes = {}, Counter(), Counter()
    with open(out / 'frame.jsonl', 'w', encoding='utf-8') as fh:
        for doc_id in sorted(paths):
            markdown = paths[doc_id].read_text(encoding='utf-8')
            args = (doc_id, markdown, vocab, bounds.get(doc_id), boilerplate)
            if rules == 'v1':
                rows, drops, changed = rows_v1(*args)
            else:
                rows, drops, changed, cleaned = rows_v2(*args)
                target = out / 'converted' / doc_id
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(cleaned, encoding='utf-8')
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + '\n')
            drops = +drops
            documents[doc_id] = {'source_sentences': len(rows) + sum(drops.values()), 'kept': len(rows),
                                 'dropped': dict(drops)}
            dropped += drops
            changes += changed
    stats = {'rules': rules, 'code_sha256': sha256(__file__), 'frame_sha256': sha256(out / 'frame.jsonl'),
             'source_sentences': sum(d['source_sentences'] for d in documents.values()),
             'kept': sum(d['kept'] for d in documents.values()), 'dropped': dict(dropped.most_common()),
             'changes': dict(changes), 'documents': documents}
    (out / 'stats.json').write_text(json.dumps(stats, indent=1), encoding='utf-8')
    return stats


# --- comparison --------------------------------------------------------------------------------

_SHARES = {  # damage measures, the same for both frames; the last two follow the audit of 2026-12-04
    'escape_residue': lambda t: bool(re.search(r'\\[^\w\s]', t)),
    'math_pair': lambda t: bool(_MATH.search(t)),
    'dollar_sign': lambda t: '$' in t,
    'no_closing_punctuation': lambda t: not re.search(r'[.?!]["”’)]?$', t)}


def _key(text):
    """Letters and digits only, without a leading list marker: equal keys are the same sentence."""
    text = unescape(text)
    return re.sub(r'[\W_]+', '', _MARKER.sub('', text, count=1)).lower()


def _documents(frame):
    with open(frame, encoding='utf-8') as fh:
        for doc_id, rows in groupby(map(json.loads, fh), key=lambda r: r['doc_id']):
            yield doc_id, list(rows)


def _kept_shares(stats_dir) -> dict:
    """Minimum, median and maximum kept share per document, from ``stats.json`` (v1's 2026-12 form too)."""
    documents = json.loads((Path(stats_dir) / 'stats.json').read_text(encoding='utf-8'))['documents']
    shares = [d['kept'] / (d['source_sentences'] if 'source_sentences' in d else d['total'])
              for d in documents.values()]
    return {'min': min(shares), 'median': median(shares), 'max': max(shares),
            'documents_under_25_percent': sum(x < 0.25 for x in shares)}


def _unit_digests(path):
    with open(path, encoding='utf-8') as fh:
        for unit in map(json.loads, fh):
            yield hashlib.sha256(f"{unit['doc_id']}\0{unit['text']}".encode()).digest()[:12], unit


def compare_units(old, new) -> dict:
    """Per unit type: new units whose text an old unit of that type and document has; and the new
    sentences that all unit types cover. Holds short digests and sentence ids, never texts."""
    result, covered = {}, None
    for kind in TYPES:
        before = {digest for digest, _ in _unit_digests(Path(old) / f'units-{kind}.jsonl')}
        total = same = 0
        members = set()
        for digest, unit in _unit_digests(Path(new) / f'units-{kind}.jsonl'):
            total += 1
            same += digest in before
            members.update(unit['members'])
        covered = members if covered is None else covered & members
        result[kind] = {'units': total, 'unchanged': same, 'to_embed': total - same, 'sentences': len(members)}
    return {'types': result, 'sentences_in_all_types': len(covered)}


def compare(old, new) -> dict:
    """Counts only: sentences in one or both frames, kept shares per document, damage shares."""
    result = Counter()
    kept = {'v1': 0, 'v2': 0}
    hits = {'v1': Counter(), 'v2': Counter()}
    news = _documents(Path(new) / 'frame.jsonl')
    for (doc, a), (doc_b, b) in zip(_documents(Path(old) / 'frame.jsonl'), news, strict=True):
        if doc != doc_b:
            raise ValueError('the frames do not hold the same documents')
        for name, rows in (('v1', a), ('v2', b)):
            kept[name] += len(rows)
            for row in rows:
                hits[name].update(k for k, f in _SHARES.items() if f(row['text']))
        ids, texts = {r['sentence_id'] for r in a}, {r['text'] for r in a}
        result['unchanged'] += sum(r['text'] in texts for r in b)
        result['unchanged_same_id'] += sum(r['text'] in texts and r['sentence_id'] in ids for r in b)
        both = texts & {r['text'] for r in b}
        left = Counter(_key(r['text']) for r in a if r['text'] not in both)
        right = Counter(_key(r['text']) for r in b if r['text'] not in both)
        changed = sum((left & right).values())
        result['changed_text'] += changed
        result['only_v1'] += sum(left.values()) - changed
        result['only_v2'] += sum(right.values()) - changed
    return {'kept': kept, 'kept_share': {'v1': _kept_shares(old), 'v2': _kept_shares(new)}, **result, 'share_counts': {k: dict(v) for k, v in hits.items()},
            'shares': {n: {k: hits[n][k] / max(1, kept[n]) for k in _SHARES} for n in hits}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--converted', type=Path, required=True)
    b.add_argument('--out', type=Path, required=True)
    b.add_argument('--rules', choices=('v1', 'v2'), required=True)
    b.add_argument('--bounds', type=Path, help='private JSON: doc_id -> [start, end] heading regex')
    b.add_argument('--boilerplate', type=Path, help='intake boilerplate JSON (flags[].text)')
    c = sub.add_parser('compare')
    c.add_argument('--old', type=Path, required=True)
    c.add_argument('--new', type=Path, required=True)
    c.add_argument('--old-units', type=Path)
    c.add_argument('--new-units', type=Path)
    args = ap.parse_args(argv)
    if args.cmd == 'compare':
        result = compare(args.old, args.new)
        if args.old_units and args.new_units:
            result['units'] = compare_units(args.old_units, args.new_units)
    else:
        bounds = json.loads(args.bounds.read_text(encoding='utf-8')) if args.bounds else None
        flags = json.loads(args.boilerplate.read_text(encoding='utf-8'))['flags'] if args.boilerplate else ()
        stats = build(args.converted, args.out, args.rules, bounds, [f['text'] for f in flags])
        result = {k: v for k, v in stats.items() if k != 'documents'}
        result['peak_rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    print(json.dumps(result, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
