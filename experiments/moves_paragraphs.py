"""MV-11: source-paragraph membership of the version-3 frame (private output only).

Caller: its own command line; unwired by design (the structure and placement rows read its output).
  python -m experiments.moves_paragraphs build --root OUTPUT --out DIR --converted SOURCES

MV-08 placed frame sentences in the paragraphs of the *cleaned* document, and the cleaning writes every kept block
as a paragraph of its own. Here a frame sentence is placed in the blank-line paragraph of the *raw* converted source,
before any cleaning: ``annotation_sample._sections(raw, {})`` gives the paragraphs and their section index.

Matching: each paragraph and each frame sentence is normalised by ``norm`` (Markdown backslash escapes removed with
``epistemic_frame.unescape``, then every run of white space made one space, ends stripped). The paragraphs of one
document are joined by one space into a stream; frame sentences are searched in frame order, each from the end of the
previous match, so a sentence is never mapped twice and order is kept. A sentence is mapped to the paragraph where
its match starts; ``spans`` counts the paragraph breaks the match crosses (a sentence split across a break). The
sha256 of the matched stream slice is checked against the sha256 of the normalised frame text.

Fields: ``section_key`` and ``section_level`` (MV-12, derived as ``experiments.membership`` states: ``<doc_id>#``
plus a hash of the own heading text and its occurrence; the same key as MV-08's file, so join on it, never on an index),
``source_section_index`` (section index of ``_sections`` in the *raw* source; numbered differently from MV-08's
``cleaned_section_index``) and ``source_section_path`` (indices of its enclosing sections), ``paragraph`` (index of
the raw paragraph in the document, all counted), ``ordinal`` and ``paragraph_size_frame`` (frame sentences only, the
meaning of MV-11's ``paragraph_size``), ``paragraph_size_source`` (every sentence ``segment_sentences`` finds in the
raw paragraph), ``spans``. A sentence not found gets ``paragraph: null`` and
``reason: not_found``.

Memory: one document at a time; the frame is streamed.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter
import hashlib
import json
from pathlib import Path
import resource
from statistics import quantiles
import time

from experiments import epistemic_frame as ef
from experiments.annotation_sample import _sections
from experiments.membership import norm, section_outline
from service.segment import segment_sentences

FRAME = 'epistemic-corpus-v3'
KILL_SHARE = 0.02


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def membership(doc_id: str, raw: str, frame_rows: list[dict]):
    """(rows, counts) for the frame rows of one document against its raw source Markdown."""
    source = list(_sections(raw, {}))
    paras = [(index, norm(text)) for _, _, index, text in source]
    source_sizes = [len(segment_sentences(text)) for *_, text in source]
    outline = section_outline(doc_id, raw)
    starts, pieces, at = [], [], 0
    for _, text in paras:
        starts.append(at)
        pieces.append(text)
        at += len(text) + 1
    stream = ' '.join(pieces)
    rows, cursor, hash_unequal, crossing = [], 0, 0, 0
    for r in frame_rows:
        row = {'sentence_id': r['sentence_id'], 'doc_id': doc_id, 'section_key': None, 'section_level': None,
               'source_section_index': None, 'source_section_path': None, 'paragraph': None,
               'ordinal': None, 'paragraph_size_frame': None, 'paragraph_size_source': None, 'spans': 0}
        want = norm(r['text'])
        k = stream.find(want, cursor) if want else -1
        if k < 0:
            row['reason'] = 'not_found'
        else:
            end = k + len(want)
            first, last = bisect_right(starts, k) - 1, bisect_right(starts, max(end - 1, k)) - 1
            hash_unequal += _digest(stream[k:end]) != _digest(want)
            index = paras[first][0]
            o = outline[index]
            row.update(section_key=o['section_key'], section_level=o['section_level'], source_section_index=index,
                       source_section_path=o['section_path'], paragraph=first, spans=last - first,
                       paragraph_size_source=source_sizes[first])
            crossing += last > first
            cursor = end
        rows.append(row)
    sizes = Counter(r['paragraph'] for r in rows if r['paragraph'] is not None)
    seen = Counter()
    for row in rows:
        if row['paragraph'] is not None:
            row['ordinal'], row['paragraph_size_frame'] = seen[row['paragraph']], sizes[row['paragraph']]
            seen[row['paragraph']] += 1
    ids = Counter(r['sentence_id'] for r in rows if r['paragraph'] is not None)
    counts = {'frame': len(frame_rows), 'mapped': sum(sizes.values()),
              'mapped_twice': sum(n - 1 for n in ids.values() if n > 1), 'hash_unequal': hash_unequal,
              'spanning': crossing, 'paragraphs_in_source': len(paras), 'paragraph_sizes': list(sizes.values()),
              'section_levels': Counter(o['section_level'] for o in outline.values()),
              'sizes_differ': sum(n != source_sizes[p] for p, n in sizes.items())}
    return rows, counts


def sources_manifest(converted) -> str:
    """sha256 over '<relative path>\\0<file sha256>\\n' per *.md file in order of relative path (the frame's
    ``sources_sha256``). Callers: ``build`` here; ``experiments.moves_zones.check_inputs`` (record input
    ``converted_sources``, its ``manifest_rule``)."""
    converted, sources = Path(converted), hashlib.sha256()
    for p in sorted(converted.rglob('*.md'), key=lambda p: str(p.relative_to(converted))):
        sources.update(f'{p.relative_to(converted)}\0{ef.sha256(p)}\n'.encode())
    return sources.hexdigest()


def build(root, out, converted) -> dict:
    root, out, converted, start = Path(root), Path(out), Path(converted), time.time()
    frame, stats = root / FRAME / 'frame.jsonl', json.loads((root / FRAME / 'stats.json').read_text('utf-8'))
    if ef.sha256(frame) != stats['frame_sha256']:
        raise ValueError('the frame differs from its build record')
    if sources_manifest(converted) != stats['sources_sha256']:
        raise ValueError('the source documents differ from the ones the frame was built from')
    out.mkdir(parents=True, exist_ok=True)
    total, sizes, documents, levels = Counter(), [], 0, Counter()
    with open(out / 'membership.jsonl', 'w', encoding='utf-8') as fh:
        for doc_id, frame_rows in ef._documents(frame):
            rows, c = membership(doc_id, (converted / doc_id).read_text('utf-8'), frame_rows)
            for row in rows:
                fh.write(json.dumps(row) + '\n')
            total.update({k: c[k] for k in ('frame', 'mapped', 'mapped_twice', 'hash_unequal', 'spanning',
                                            'paragraphs_in_source')})
            total['paragraphs'] += len(c['paragraph_sizes'])
            sizes += c['paragraph_sizes']
            levels.update(c['section_levels'])
            total['paragraphs_sizes_differ'] += c['sizes_differ']
            documents += 1
    total['documents'] = documents
    unmapped = total['frame'] - total['mapped']
    summary = {
        'counts': dict(total), 'sections_per_level': {str(k): v for k, v in sorted(levels.items())}, 'unmapped': unmapped, 'unmapped_share': unmapped / max(total['frame'], 1),
        'sentences_per_paragraph_quartiles': quantiles(sizes, n=4) if len(sizes) > 1 else sizes,
        'paragraphs_of_one_sentence': sum(s == 1 for s in sizes),
        'share_one_sentence': sum(s == 1 for s in sizes) / max(len(sizes), 1),
        'killed': (unmapped / max(total['frame'], 1) > KILL_SHARE or total['mapped_twice'] > 0
                   or total['hash_unequal'] > 0),
        'normalisation': 'epistemic_frame.unescape, white-space runs to one space, stripped',
        'frame_sha256': stats['frame_sha256'], 'membership_sha256': ef.sha256(out / 'membership.jsonl'),
        'script_sha256': ef.sha256(__file__), 'seconds': round(time.time() - start, 1),
        'peak_rss_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
        'time': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--root', type=Path, required=True, help='output folder holding epistemic-corpus-v3/')
    b.add_argument('--out', type=Path, required=True)
    b.add_argument('--converted', type=Path, required=True, help='source documents the frame was built from')
    args = ap.parse_args(argv)
    print(json.dumps(build(args.root, args.out, args.converted), indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
