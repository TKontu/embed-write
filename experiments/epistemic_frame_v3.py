"""EP-22 body-sentence frame, rules version 3 (private output only). Builds on ``epistemic_frame`` (v2).

Caller: the command line ``python -m experiments.epistemic_frame_v3``
  words    --converted DIR --out FILE                        write the fixed word list, once
  build    --converted DIR --out DIR --words FILE [--bounds JSON] [--boilerplate JSON]
  compare  --old DIR --new DIR                               v2 build against v3 build, units included
  sample   --group NAME --seed N --old DIR --new DIR --words FILE --out FILE [--boilerplate JSON] [--exclude FILE ...]
  heldout  --converted DIR --cleaned DIR                     effect of the fixed list on an unseen document
The frame is read by ``python -m experiments.epistemic_corpus units --frame``. The dimension run does not
read it yet: that is EP-22 part 2.

Differences from v2 (the cleaning of lines is the same):
- Known words of the OCR rule come from a list file plus the words the document itself repeats, so the frame
  of a document depends on that document and the input files only.
- A lower-case start is kept if the sentence has its own main clause (``has_main_clause``).
- Under 40 characters, lead-ins that end in a colon and verbless "X of Y" labels are dropped.
- Source sentences are counted in the unchanged Markdown. Each step that cuts or joins sentences is measured,
  and the build stops if source + cuts - joins is not drops + kept.

Memory: one document at a time plus the word list. ``compare`` holds sentence ids of one document, or the text
digests of one unit type; ``sample`` holds its group.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
from itertools import groupby
import json
from pathlib import Path
import platform
import random
import re
import resource
from statistics import median

from experiments import annotation_sample, epistemic_frame as ef, epistemic_units as eu
from experiments.annotation_sample import _sections, document_sentences
from service import genre, segment, sentence_keys
from service.segment import segment_sentences

# every project file that reads, splits, names or judges a sentence here
CODE = {'experiments/epistemic_frame_v3.py': __file__, 'experiments/epistemic_frame.py': ef.__file__,
        'experiments/annotation_sample.py': annotation_sample.__file__,
        'experiments/epistemic_units.py': eu.__file__, 'service/segment.py': segment.__file__,
        'service/genre.py': genre.__file__, 'service/sentence_keys.py': sentence_keys.__file__}
UNIT_TYPES = ('sentence', 'window2', 'window3')
SHORT = 40


# --- word list ---------------------------------------------------------------------------------

def write_words(converted, out) -> int:
    """Words with three or more occurrences under ``converted``, one per line. Never overwrites a list."""
    found = sorted(ef.vocabulary(sorted(Path(converted).rglob('*.md'))))
    with open(out, 'x', encoding='utf-8') as fh:
        fh.write('\n'.join(found) + '\n')
    return len(found)


def read_words(path) -> set[str]:
    if path is None:
        raise ValueError('the build needs the fixed word list')
    found = set(Path(path).read_text(encoding='utf-8').split())
    if not found:
        raise ValueError('the word list is empty')
    return found


def own_words(markdown: str) -> set[str]:
    """Words the document itself uses three times or more (the limit of the list)."""
    return {w for w, n in Counter(w.lower() for w in ef.words(markdown)).items() if n >= ef._MIN_COUNT}


# --- sentence rules ----------------------------------------------------------------------------

_AUXILIARY = re.compile(r'\b(is|are|was|were|has|have|had|do|does|did|can|could|may|might|must|shall|should|will|'
                        r'would|cannot)\b')
_SUBORDINATE = re.compile(r'\b(which|that|who|whom|whose|when|where|whether|if|as|because|and|to|by|for|how|what|'
                          r'why)\b', re.I)
_CLOSED = re.compile(r'[.?!;]["”’)]*\d*$')
_PRONOUN = re.compile(r"\b(I|we|you|he|she|it|they)\b|n['’]t\b|['’](s|re|ve|ll|m)\b", re.I)
_LABEL = re.compile(r'\W*(?:[\w%-]+\s+){1,3}(of|on)\b')


def has_main_clause(text: str) -> bool:
    """One to six words, none of them a subordinator, then an auxiliary; and closing punctuation."""
    m = _AUXILIARY.search(text)
    lead = text[:m.start()] if m else ''
    return bool(0 < len(ef.words(lead)) <= 6 and not _SUBORDINATE.search(lead) and _CLOSED.search(text))


def is_fragment(text, vocab=None):
    """Starts with a lower-case letter and has no main clause of its own."""
    return ef.is_fragment(text) and not has_main_clause(text)


def is_short_lead_in(text, vocab=None):
    """Under 40 characters and ends in a colon: its content is in the next lines."""
    return len(text) < SHORT and text.endswith(':')


def is_short_label(text, vocab=None):
    """Under 40 characters, "X of Y" or "X on Y", with no finite-verb cue and no subject pronoun."""
    return (len(text) < SHORT and bool(_LABEL.match(text)) and not eu._has_finite(text)
            and not ef._FINITE.search(text) and not _PRONOUN.search(text))


V3_RULES = tuple((name, is_fragment if name == 'fragment' else rule) for name, rule in ef.V2_RULES) + (
    ('short_lead_in', is_short_lead_in), ('short_label', is_short_label))


def v3_reason(text: str, vocab) -> str | None:
    """Drop reason of one sentence of the cleaned document under v3, or None."""
    return ef._first(V3_RULES, text, vocab)


# --- counted cleaning --------------------------------------------------------------------------

def _n(text) -> int:
    return len(segment_sentences(text))


class _Steps(dict):
    """Per step the sentences it adds (cuts) and removes (joins)."""

    def add(self, step, change):
        entry = self.setdefault(step, {'cuts': 0, 'joins': 0})
        entry['cuts' if change > 0 else 'joins'] += abs(change)


def _count_blocks(lines, blocks, steps):
    """Measure what ``ef.clean_blocks`` did. Each block carries the number of the line that opened it; a line
    without a block was joined to the last prose block."""
    opened = {b.heading: b for b in blocks}
    texts, last = {}, None  # prose blocks before list markers are removed
    for i, _, raw in lines:
        raw = raw.strip()
        if not raw or (i in opened and opened[i].reason not in (None, 'list_fragment')):
            continue
        text = ef.unescape(raw)
        steps.add('unescape', _n(text) - _n(raw))
        if i in opened:
            texts[i], last = text, i
        else:
            joined = f'{texts[last]} {text}'
            steps.add('paragraph_join', _n(joined) - _n(texts[last]) - _n(text))
            texts[last] = joined
    for i, text in texts.items():
        if opened[i].text != text:
            steps.add('list_marker', _n(opened[i].text) - _n(text))


def clean_document(markdown: str, pair=None):
    """(cleaned Markdown, dropped sentences per reason, steps, source sentences) of one document.

    The same cleaning as ``ef.clean_document``; only the counting is new."""
    drops, steps, kept, bounds, source, expected = Counter(), _Steps(), [], ef._Bounds(pair), 0, 0
    for index, paragraphs in groupby(_sections(markdown, {}), key=lambda p: p[2]):
        paragraphs = list(paragraphs)
        heading, lines = paragraphs[0][1], []
        for *_, text in paragraphs:
            parts = text.split('\n')
            n = _n(text)
            source += n
            steps.add('line_break', sum(map(_n, parts)) - n)
            lines += [(len(lines) + k, index, part) for k, part in enumerate(parts)]
        reason = bounds.reason((heading or '').strip()) or ef.v2_section(heading)
        if reason and reason != 'contents_section':
            drops[reason] += sum(_n(line) for *_, line in lines)
            continue
        blocks = ef.clean_blocks(lines)  # line numbers travel in the heading field, which it only copies
        _count_blocks(lines, blocks, steps)
        for b in blocks:
            if b.reason:
                drops[b.reason] += _n(b.text)
                continue
            parts = ef.split_merged(b.text)
            steps.add('merged_split', sum(map(_n, parts)) - _n(b.text))
            for part in parts:
                if reason and not (len(ef.words(part)) > 7 and ef.is_full_sentence(part) and not ef.is_contents(part)):
                    drops[reason] += _n(part)
                else:
                    kept.append(b._replace(heading=heading, text=part))
                    expected += _n(part)
    cleaned = ef._markdown(kept)
    # the cleaned file is read again for the frame: what that changes is a step of its own
    steps.add('read_again', len(document_sentences('cleaned', cleaned, {})) - expected)
    return cleaned, drops, steps, source


def _changed(rows, source_texts) -> dict:
    """Kept sentences that are no sentence of the unchanged document (white space aside). ``characters``: the same
    sentence without escapes or list marker; ``boundaries``: cut or joined."""
    plain = {' '.join(t.split()) for t in source_texts}
    keys = {ef._key(t) for t in source_texts}
    changed = [r['text'] for r in rows if ' '.join(r['text'].split()) not in plain]
    same = sum(ef._key(t) in keys for t in changed)
    return {'characters': same, 'boundaries': len(changed) - same}


def rows_v3(doc_id, markdown, words, pair=None, boilerplate=frozenset()):
    """(rows, counts, cleaned Markdown) of one document; depends on this document and the inputs only."""
    cleaned, drops, steps, source = clean_document(markdown, pair)
    rows = ef._rows(doc_id, document_sentences(doc_id, cleaned, {}), lambda i, s: None, boilerplate,
                    words | own_words(markdown), v3_reason, drops, pair is not None)
    raw = [s['text'] for s in document_sentences(doc_id, markdown, {})]
    counts = {'source_sentences': len(raw), 'steps': dict(steps), 'dropped': dict(+drops), 'kept': len(rows),
              'kept_changed': _changed(rows, raw)}
    if source != len(raw) or (len(raw) + sum(s['cuts'] - s['joins'] for s in steps.values())
                              != sum(drops.values()) + len(rows)):
        raise RuntimeError('the sentence counts of a document do not add up')
    return rows, counts, cleaned


# --- building ----------------------------------------------------------------------------------

def _boilerplate(path) -> set[str]:
    flags = json.loads(Path(path).read_text(encoding='utf-8'))['flags'] if path else ()
    return {ef._squash(f['text']) for f in flags}


def build(converted, out, words, bounds=None, boilerplate=None) -> dict:
    """Write ``frame.jsonl``, ``converted/`` and ``stats.json`` under ``out``. All inputs are paths."""
    converted, out = Path(converted), Path(out)
    known, passages = read_words(words), _boilerplate(boilerplate)
    pairs = json.loads(Path(bounds).read_text(encoding='utf-8')) if bounds else {}
    paths = {str(p.relative_to(converted)): p for p in converted.rglob('*.md')}
    if not paths:
        raise ValueError(f'no .md file under {converted}')
    if missing := set(pairs) - set(paths):
        raise ValueError(f'{len(missing)} documents of the bounds map are not in the corpus')
    if (out / 'converted').resolve() == converted.resolve():
        raise ValueError('the build would overwrite its input')
    out.mkdir(parents=True, exist_ok=True)
    documents, dropped, steps, changed = {}, Counter(), {}, Counter()
    sources = hashlib.sha256()
    with open(out / 'frame.jsonl', 'w', encoding='utf-8') as fh:
        for doc_id in sorted(paths):
            sources.update(f'{doc_id}\0{ef.sha256(paths[doc_id])}\n'.encode())
            rows, counts, cleaned = rows_v3(doc_id, paths[doc_id].read_text(encoding='utf-8'), known,
                                            pairs.get(doc_id), passages)
            target = out / 'converted' / doc_id
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(cleaned, encoding='utf-8')
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + '\n')
            documents[doc_id] = counts
            dropped.update(counts['dropped'])
            changed.update(counts['kept_changed'])
            for step, change in counts['steps'].items():
                total = steps.setdefault(step, {'cuts': 0, 'joins': 0})
                for k in total:
                    total[k] += change[k]
    inputs = {'words': words, 'bounds': bounds, 'boilerplate': boilerplate}
    stats = {'rules': 'v3', 'code_sha256': ef.sha256(__file__), 'frame_sha256': ef.sha256(out / 'frame.jsonl'),
             'files_sha256': {name: ef.sha256(path) for name, path in CODE.items()},
             'inputs_sha256': {name: ef.sha256(path) if path else None for name, path in inputs.items()},
             'sources_sha256': sources.hexdigest(),
             'versions': {'python': platform.python_version(), 'pysbd': version('pysbd')},
             'source_sentences': sum(d['source_sentences'] for d in documents.values()), 'steps': steps,
             'dropped': dict(dropped.most_common()), 'kept': sum(d['kept'] for d in documents.values()),
             'kept_changed': dict(changed), 'documents': documents}
    (out / 'stats.json').write_text(json.dumps(stats, indent=1), encoding='utf-8')
    return stats


# --- comparison, samples, held-out documents ---------------------------------------------------

def _stats(folder) -> dict:
    return json.loads((Path(folder) / 'stats.json').read_text(encoding='utf-8'))


def _pairs(old, new):
    """(v2 rows, v3 rows) per document; a document without kept sentences has no rows in its frame."""
    documents = sorted(_stats(new)['documents'])
    if documents != sorted(_stats(old)['documents']):
        raise ValueError('the builds do not hold the same documents')
    frames = [ef._documents(Path(d) / 'frame.jsonl') for d in (old, new)]
    heads = [next(f, (None, [])) for f in frames]
    for doc_id in documents:
        yield tuple(rows if doc == doc_id else [] for doc, rows in heads)
        heads = [next(f, (None, [])) if head[0] == doc_id else head for f, head in zip(frames, heads)]


def compare(old, new) -> dict:
    """Counts by cause and kept sentences, v2 against v3. Both kept shares use the v3 source count."""
    before, after = _stats(old), _stats(new)
    kept = Counter(both=0, only_v2=0, only_v3=0)
    for a, b in _pairs(old, new):
        a, b = {r['sentence_id'] for r in a}, {r['sentence_id'] for r in b}
        kept.update(both=len(a & b), only_v2=len(a - b), only_v3=len(b - a))
    causes = sorted({*before['dropped'], *after['dropped']}, key=lambda c: -before['dropped'].get(c, 0))
    shares = {}
    for name, stats in (('v2', before), ('v3', after)):
        share = [d['kept'] / after['documents'][doc]['source_sentences'] for doc, d in stats['documents'].items()]
        shares[name] = {'min': min(share), 'median': median(share), 'max': max(share)}
    return {'source_sentences': {'v2': before['source_sentences'], 'v3': after['source_sentences']},
            'kept': {'v2': before['kept'], 'v3': after['kept'], **kept}, 'kept_share': shares,
            'dropped': {c: {'v2': before['dropped'].get(c, 0), 'v3': after['dropped'].get(c, 0)} for c in causes}}


def compare_units(old, new) -> dict:
    """Per unit type: v3 units whose text no v2 unit of that type has, in any document."""
    def digests(folder, kind):
        with open(Path(folder) / f'units-{kind}.jsonl', encoding='utf-8') as fh:
            for line in fh:
                yield hashlib.sha256(json.loads(line)['text'].encode()).digest()[:16]

    result = {}
    for kind in UNIT_TYPES:
        before, fresh, units, count = set(digests(old, kind)), set(), 0, 0
        for digest in digests(new, kind):
            units += 1
            if digest not in before:
                count += 1
                fresh.add(digest)
        result[kind] = {'units': units, 'without_equal_text': count, 'distinct_new_texts': len(fresh)}
    return result


def group(name, old, new=None, words=None, boilerplate=None) -> list[dict]:
    """Sentences ({sentence_id, text}) of one read, in frame order. ``ocr`` and ``fragment`` are the v2 drops of that
    cause, decided again from the cleaned v2 documents; the v2 word list is the corpus the list was made from."""
    if name in ('ocr', 'fragment'):
        known, passages, rows = read_words(words), _boilerplate(boilerplate), []
        for doc_id, d in sorted(_stats(old)['documents'].items()):
            sentences = document_sentences(doc_id, (Path(old) / 'converted' / doc_id).read_text(encoding='utf-8'), {})
            found = [s for s in sentences
                     if ef._squash(s['text']) not in passages and ef.v2_reason(s['text'], known) == name]
            if len(found) != d['dropped'].get(name, 0):
                raise ValueError('the drops differ from the version-2 record')
            rows += found
    elif name == 'new':
        rows = []
        for a, b in _pairs(old, new):
            ids = {r['sentence_id'] for r in a}
            rows += [r for r in b if r['sentence_id'] not in ids]
    else:  # kept sentences under 40 characters: short-old (v2), short-new (v3)
        rows = [r for _, doc in ef._documents(Path(old if name == 'short-old' else new) / 'frame.jsonl')
                for r in doc if len(r['text']) < SHORT]
    return [{'sentence_id': r['sentence_id'], 'text': r['text']} for r in rows]


def sample(rows, seed, exclude=(), n=100) -> list[dict]:
    """``n`` seeded rows outside ``exclude``; the whole group if fewer than ``n`` would remain."""
    left = [r for r in rows if r['sentence_id'] not in exclude]
    return random.Random(seed).sample(left, n) if len(left) >= n else rows


def heldout(converted, cleaned) -> dict:
    """OCR drops if each document had been added after the list was made from the others: with the fixed list
    only, and with the document's own repeated words. ``inside``: the list was made with the document."""
    converted, total, result = Path(converted), Counter(), Counter()
    paths = sorted(converted.rglob('*.md'))
    for path in paths:
        total.update(w.lower() for w in ef.words(path.read_text(encoding='utf-8')))
    for path in paths:
        markdown, doc_id = path.read_text(encoding='utf-8'), str(path.relative_to(converted))
        own = Counter(w.lower() for w in ef.words(markdown))
        inside = {w for w, n in total.items() if n >= ef._MIN_COUNT}
        others = inside - {w for w, n in own.items() if total[w] - n < ef._MIN_COUNT}
        lists = {'inside': inside, 'list_only': others, 'list_and_own': others | own_words(markdown)}
        for s in document_sentences(doc_id, (Path(cleaned) / doc_id).read_text(encoding='utf-8'), {}):
            result.update(name for name, known in lists.items() if v3_reason(s['text'], known) == 'ocr')
    return dict(result)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    w, b, c, s, h = (sub.add_parser(name) for name in ('words', 'build', 'compare', 'sample', 'heldout'))
    for p in (w, b, h):
        p.add_argument('--converted', type=Path, required=True)
    for p in (w, b, s):
        p.add_argument('--out', type=Path, required=True)
    for p in (b, s):
        p.add_argument('--words', type=Path, required=True, help='private fixed word list, one word per line')
        p.add_argument('--boilerplate', type=Path, help='intake boilerplate JSON (flags[].text)')
    b.add_argument('--bounds', type=Path, help='private JSON: doc_id -> [start, end] heading regex')
    for p in (c, s):
        p.add_argument('--old', type=Path, required=True, help='version-2 build')
        p.add_argument('--new', type=Path, required=p is c, help='version-3 build')
    s.add_argument('--group', choices=('ocr', 'fragment', 'short-old', 'new', 'short-new'), required=True)
    s.add_argument('--seed', type=int, required=True)
    s.add_argument('--exclude', type=Path, nargs='*', default=(), help='earlier samples')
    h.add_argument('--cleaned', type=Path, required=True, help='converted/ of a version-3 build')
    args = ap.parse_args(argv)
    if args.cmd == 'words':
        result = {'words': write_words(args.converted, args.out), 'sha256': ef.sha256(args.out)}
    elif args.cmd == 'build':
        stats = build(args.converted, args.out, args.words, args.bounds, args.boilerplate)
        result = {k: v for k, v in stats.items() if k != 'documents'}
    elif args.cmd == 'compare':
        result = compare(args.old, args.new)
        if (args.new / 'units').exists():
            result['units'] = compare_units(args.old / 'units', args.new / 'units')
    elif args.cmd == 'sample':
        rows = group(args.group, args.old, args.new, args.words, args.boilerplate)
        seen = {r['sentence_id'] for p in args.exclude for r in json.loads(p.read_text(encoding='utf-8'))}
        taken = sample(rows, args.seed, seen)
        args.out.write_text(json.dumps(taken, ensure_ascii=False), encoding='utf-8')
        result = {'group': len(rows), 'read_before': sum(r['sentence_id'] in seen for r in rows), 'sample': len(taken)}
    else:
        result = heldout(args.converted, args.cleaned)
    result['peak_rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    print(json.dumps(result, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
