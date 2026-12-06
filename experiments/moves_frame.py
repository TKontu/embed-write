"""MV-08: paragraph and section membership of the version-3 frame (private output only).

Caller: its own command line; unwired by design (MV-09 and the structure and placement rows read its output).
  python -m experiments.moves_frame build --root OUTPUT --out DIR --converted SOURCES [--bounds JSON]

Each document is cleaned again from its source with ``epistemic_frame_v3.clean_document`` (and the bounds the frame
used); the cleaned Markdown is segmented with ``annotation_sample._sections`` and ``document_sentences``, exactly as
the frame was. A frame sentence is matched by its id and the hash of its text.

Fields per frame sentence: ``section_key`` and ``section_level`` (MV-12, derived as ``experiments.membership``
states: ``<doc_id>#`` plus a hash of the own heading text and its occurrence; the same key as MV-11's file, so join on
it, never on an index); ``cleaned_section_index`` is the section index of ``_sections`` in the *cleaned* document (0
before the first heading, one more at every heading) and ``cleaned_section_path`` the indices of its enclosing
sections; ``paragraph`` is the index of the cleaned paragraph in the document (all paragraphs counted, so indices may
skip paragraphs without frame sentences); ``ordinal`` and ``paragraph_size_frame`` count frame sentences only
(sentences the frame dropped are not counted; the meaning of MV-08's ``paragraph_size``); ``paragraph_size_source``
counts every rebuilt sentence of the cleaned paragraph. Note: the cleaning writes every kept block, and
every part ``split_merged`` cuts, as a paragraph of its own; a paragraph here is that cleaned paragraph.

A sentence that does not align gets ``paragraph: null`` and ``reason``: ``id_not_rebuilt`` (no rebuilt sentence has
its id), ``text_differs`` (the id is rebuilt with another text), ``duplicate_id`` (the id was already written).

Memory: one document at a time; the frame is streamed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import resource
from statistics import quantiles
import time

from experiments import epistemic_frame as ef, epistemic_frame_v3 as v3
from experiments.annotation_sample import _sections, document_sentences
from experiments.membership import section_outline
from service.segment import segment_sentences

FRAME = 'epistemic-corpus-v3'


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def membership(doc_id: str, cleaned: str, frame_rows: list[dict]):
    """(rows, counts) for the frame rows of one document against its cleaned Markdown."""
    places = [(index, p) for p, (_, _, index, text) in enumerate(_sections(cleaned, {}))
              for _ in segment_sentences(text)]
    rebuilt = document_sentences(doc_id, cleaned, {})
    outline = section_outline(doc_id, cleaned)
    source_sizes = Counter(p for _, p in places)
    if len(places) != len(rebuilt):
        raise RuntimeError('the segmentation does not match document_sentences')
    by_id = {s['sentence_id']: (k, _digest(s['text'])) for k, s in enumerate(rebuilt)}
    rows, seen, taken, null = [], set(), set(), Counter()
    order_ok, last = True, -1
    for r in frame_rows:
        row = {'sentence_id': r['sentence_id'], 'doc_id': doc_id, 'section_key': None, 'section_level': None,
               'cleaned_section_index': None, 'cleaned_section_path': None, 'paragraph': None,
               'ordinal': None, 'paragraph_size_frame': None, 'paragraph_size_source': None}
        hit = by_id.get(r['sentence_id'])
        reason = ('duplicate_id' if r['sentence_id'] in seen else 'id_not_rebuilt' if hit is None
                  else 'text_differs' if hit[1] != _digest(r['text']) else None)
        seen.add(r['sentence_id'])
        if reason:
            row['reason'] = reason
            null[reason] += 1
        else:
            k = hit[0]
            order_ok &= k > last
            last = max(last, k)
            index, row['paragraph'] = places[k]
            o = outline[index]
            row.update(section_key=o['section_key'], section_level=o['section_level'],
                       cleaned_section_index=index, cleaned_section_path=o['section_path'],
                       paragraph_size_source=source_sizes[row['paragraph']])
            taken.add(k)
        rows.append(row)
    sizes = Counter(r['paragraph'] for r in rows if r['paragraph'] is not None)
    at = Counter()
    for row in rows:
        if row['paragraph'] is not None:
            row['ordinal'], row['paragraph_size_frame'] = at[row['paragraph']], sizes[row['paragraph']]
            at[row['paragraph']] += 1
    mapped = sum(sizes.values())
    counts = {'frame': len(frame_rows), 'mapped': mapped, 'null': dict(null), 'mapped_twice': mapped - len(taken),
              'in_order': order_ok, 'rebuilt': len(rebuilt), 'paragraph_sizes': list(sizes.values()),
              'sections': len({r['section_key'] for r in rows if r['section_key'] is not None}),
              'section_levels': Counter(o['section_level'] for o in outline.values()),
              'sizes_differ': sum(sizes[p] != source_sizes[p] for p in sizes),
              'has_heading': any(index > 0 for index, _ in places)}
    return rows, counts


def build(root, out, converted, bounds=None) -> dict:
    root, out, converted, start = Path(root), Path(out), Path(converted), time.time()
    frame, stats = root / FRAME / 'frame.jsonl', json.loads((root / FRAME / 'stats.json').read_text('utf-8'))
    if ef.sha256(frame) != stats['frame_sha256']:
        raise ValueError('the frame differs from its build record')
    bounds = Path(bounds) if bounds else root / 'epistemic-corpus-v2' / 'bounds.json'
    if ef.sha256(bounds) != stats['inputs_sha256']['bounds']:
        raise ValueError('the bounds differ from the ones the frame used')
    pairs = json.loads(bounds.read_text('utf-8'))
    sources = hashlib.sha256()
    for p in sorted(converted.rglob('*.md'), key=lambda p: str(p.relative_to(converted))):
        sources.update(f'{p.relative_to(converted)}\0{ef.sha256(p)}\n'.encode())
    if sources.hexdigest() != stats['sources_sha256']:
        raise ValueError('the source documents differ from the ones the frame was built from')
    out.mkdir(parents=True, exist_ok=True)
    total, null, sizes, documents, levels = Counter(), Counter(), [], {}, Counter()
    with open(out / 'membership.jsonl', 'w', encoding='utf-8') as fh:
        for doc_id, frame_rows in ef._documents(frame):
            cleaned, *_ = v3.clean_document((converted / doc_id).read_text('utf-8'), pairs.get(doc_id))
            stored = root / FRAME / 'converted' / doc_id
            rows, c = membership(doc_id, cleaned, frame_rows)
            for row in rows:
                fh.write(json.dumps(row) + '\n')
            total.update(frame=c['frame'], mapped=c['mapped'], mapped_twice=c['mapped_twice'],
                         paragraphs=len(c['paragraph_sizes']), sections=c['sections'],
                         no_heading=not c['has_heading'], out_of_order=not c['in_order'],
                         cleaned_differs=stored.read_text('utf-8') != cleaned)
            null.update(c['null'])
            sizes += c['paragraph_sizes']
            levels.update(c['section_levels'])
            total['paragraphs_sizes_differ'] += c['sizes_differ']
            documents[_digest(doc_id)[:12]] = {k: c[k] for k in ('frame', 'mapped', 'null', 'in_order')}
    total['documents'] = len(documents)
    unmapped = total['frame'] - total['mapped']
    summary = {
        'counts': dict(total), 'sections_per_level': {str(k): v for k, v in sorted(levels.items())}, 'unmapped': unmapped, 'null_reasons': dict(null),
        'unmapped_share': unmapped / total['frame'],
        'sentences_per_paragraph_quartiles': quantiles(sizes, n=4) if len(sizes) > 1 else sizes,
        'paragraphs_of_one_sentence': sum(s == 1 for s in sizes),
        'killed': unmapped / total['frame'] > 0.02 or total['mapped_twice'] > 0,
        'documents_by_id_hash': documents,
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
    b.add_argument('--bounds', type=Path, help='default: ROOT/epistemic-corpus-v2/bounds.json')
    args = ap.parse_args(argv)
    summary = build(args.root, args.out, args.converted, args.bounds)
    print(json.dumps({k: v for k, v in summary.items() if k != 'documents_by_id_hash'}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
