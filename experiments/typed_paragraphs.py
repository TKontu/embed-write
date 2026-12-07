"""MV-17: typed paragraph membership of the version-3 frame (D-047 item 5; private output only).

Caller: its own command line; unwired by design (MV-11's file is not changed).
  python -m experiments.typed_paragraphs build --root OUTPUT --out DIR --converted SOURCES

Blocks are MV-11's: ``annotation_sample._sections(raw, {})`` over the raw converted source (headings are consumed,
each block carries its heading and section index). Each block gets one type on its ``norm``-ed text, rules in order:
footnote (``review_placement._FOOTNOTE`` or starts ``[^``; limit: also a body block starting with a number), list
(``_LIST`` or starts ``- ``, ``* ``, ``+ ``), fragment (fewer than 8 words, or no letter), body otherwise.

Stitching: a body block not ending in sentence punctuation (``_END``) joins the next body block of the same section
when that block starts lowercase and one or more footnote blocks, and nothing else, lie between. Chains allowed,
never across a section. A chain's text is its body blocks joined by one space; its footnotes follow it as own rows.

Mapping: MV-11's method (normalised stream joined by one space, frame order, start-of-match row). Eligible share:
mapped frame sentences whose row is body and ``review_placement.eligible_flags``-eligible over all mapped sentences.
Typed arm: the typed sequence. MV-11 arm: the blocks typed the same way, no stitching.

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
from experiments.membership import norm
from experiments.moves_paragraphs import FRAME, membership, sources_manifest
from service.review_placement import _END, _FOOTNOTE, _LIST, eligible_flags

KILL_SHARE = 0.02
MARGIN = 0.05  # typed share must be at least 5 points above MV-11's (the planner's threshold)
TYPES = ('footnote', 'list', 'fragment', 'body')


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def classify(text: str) -> str:
    t = norm(text)
    if _FOOTNOTE.match(t) or t.startswith('[^'):
        return 'footnote'
    if _LIST.match(t) or t.startswith(('- ', '* ', '+ ')):
        return 'list'
    if len(t.split()) < 8 or not any(c.isalpha() for c in t):
        return 'fragment'
    return 'body'


def typed_sequence(blocks, stitch=True):
    """(rows, joins): rows ``{type, heading, index, text, chain, blocks}`` in reading order."""
    # (heading, index, raw text, norm-ed text, type); rows keep raw text so norm runs once (unescape is not idempotent)
    items = [(head, index, text, norm(text), classify(text)) for _, head, index, text in blocks]
    rows, joins, i = [], 0, 0
    while i < len(items):
        head, index, _, _, kind = items[i]
        members, notes = [i], []
        if stitch and kind == 'body':
            while not _END.search(items[members[-1]][3]):
                j = members[-1] + 1
                between = []
                while j < len(items) and items[j][4] == 'footnote' and items[j][1] == index:
                    between.append(j)
                    j += 1
                if (not between or j >= len(items) or items[j][1] != index or items[j][4] != 'body'
                        or not items[j][3][:1].islower()):
                    break
                notes += between
                members.append(j)
                joins += 1
        rows.append({'type': kind, 'heading': head, 'index': index, 'chain': len(members) > 1,
                     'text': ' '.join(items[m][2] for m in members), 'blocks': members})
        for n in notes:
            rows.append({'type': 'footnote', 'heading': items[n][0], 'index': items[n][1], 'chain': False,
                         'text': items[n][2], 'blocks': [n]})
        i = members[-1] + 1
    return rows, joins


def map_texts(texts, frame_rows):
    """MV-11's matching on ``texts``: (row index or None per frame sentence, counts)."""
    starts, pieces, at = [], [], 0
    for text in texts:
        t = norm(text)
        starts.append(at)
        pieces.append(t)
        at += len(t) + 1
    stream = ' '.join(pieces)
    out, cursor, hash_unequal = [], 0, 0
    for r in frame_rows:
        want = norm(r['text'])
        k = stream.find(want, cursor) if want else -1
        if k < 0:
            out.append(None)
            continue
        end = k + len(want)
        hash_unequal += _digest(stream[k:end]) != _digest(want)
        out.append(bisect_right(starts, k) - 1)
        cursor = end
    ids = Counter(r['sentence_id'] for r, o in zip(frame_rows, out) if o is not None)
    return out, {'frame': len(frame_rows), 'mapped': sum(o is not None for o in out),
                 'mapped_twice': sum(n - 1 for n in ids.values() if n > 1), 'hash_unequal': hash_unequal}


def arm_share(blocks, frame_rows, stitch):
    rows, joins = typed_sequence(blocks, stitch=stitch)
    flags = eligible_flags([(r['type'], r['heading'], r['index'], r['text']) for r in rows])
    for r, f in zip(rows, flags):
        r['eligible'] = f
    mapped, c = map_texts([r['text'] for r in rows], frame_rows)
    c.update(rows=rows, joins=joins, mapping=mapped,
             eligible=sum(m is not None and rows[m]['type'] == 'body' and rows[m]['eligible'] for m in mapped))
    return c


def build(root, out, converted) -> dict:
    root, out, converted, start = Path(root), Path(out), Path(converted), time.time()
    frame, stats = root / FRAME / 'frame.jsonl', json.loads((root / FRAME / 'stats.json').read_text('utf-8'))
    if ef.sha256(frame) != stats['frame_sha256']:
        raise ValueError('the frame differs from its build record')
    if sources_manifest(converted) != stats['sources_sha256']:
        raise ValueError('the source documents differ from the ones the frame was built from')
    out.mkdir(parents=True, exist_ok=True)
    total, arms = Counter(), {'typed': Counter(), 'mv11': Counter()}
    types, row_types, sizes = Counter(), Counter(), []
    with open(out / 'membership.jsonl', 'w', encoding='utf-8') as fh:
        for doc_id, frame_rows in ef._documents(frame):
            raw = (converted / doc_id).read_text('utf-8')
            blocks = list(_sections(raw, {}))
            typed = arm_share(blocks, frame_rows, stitch=True)
            plain = arm_share(blocks, frame_rows, stitch=False)
            mv11, _ = membership(doc_id, raw, frame_rows)
            total['mv11_method_disagree'] += sum(a != b['paragraph'] for a, b in zip(plain['mapping'], mv11))
            for name, c in (('typed', typed), ('mv11', plain)):
                arms[name].update({k: c[k] for k in ('frame', 'mapped', 'mapped_twice', 'hash_unequal', 'eligible')})
            total['joins'] += typed['joins']
            total['documents'] += 1
            types.update(r['type'] for r in plain['rows'])
            row_types.update(r['type'] for r in typed['rows'])
            per_row = Counter(m for m in typed['mapping'] if m is not None)
            sizes += [per_row[i] for i, r in enumerate(typed['rows']) if r['type'] == 'body' and per_row[i]]
            for r, m, p in zip(frame_rows, typed['mapping'], mv11):
                row = typed['rows'][m] if m is not None else None
                fh.write(json.dumps({'sentence_id': r['sentence_id'], 'doc_id': doc_id, 'typed_row': m,
                                     'type': row and row['type'], 'chain': row and row['chain'],
                                     'eligible': row and row['eligible'], 'mv11_paragraph': p['paragraph']}) + '\n')
    shares = {k: {'eligible': a['eligible'], 'mapped': a['mapped'], 'share': a['eligible'] / max(a['mapped'], 1)}
              for k, a in arms.items()}
    t = arms['typed']
    unmapped = t['frame'] - t['mapped']
    killed = {'unmapped_over_2_percent': unmapped / max(t['frame'], 1) > KILL_SHARE,
              'mapped_twice': t['mapped_twice'] > 0, 'hash_unequal': t['hash_unequal'] > 0,
              'share_not_5_points_above': not shares['typed']['share'] >= shares['mv11']['share'] + MARGIN}
    summary = {
        'reading': 'no repair shown' if any(killed.values()) else 'typed membership repairs paragraphs',
        'kill': killed, 'eligible_share': shares, 'arms': {k: dict(a) for k, a in arms.items()},
        'unmapped_typed': unmapped, 'unmapped_share_typed': unmapped / max(t['frame'], 1),
        'counts': dict(total), 'blocks_per_type': dict(types), 'typed_rows_per_type': dict(row_types),
        'sentences_per_body_row_quartiles': quantiles(sizes, n=4) if len(sizes) > 1 else sizes,
        'body_rows_mapped': len(sizes), 'body_rows_of_one_sentence': sum(s == 1 for s in sizes),
        'share_one_sentence_body': sum(s == 1 for s in sizes) / max(len(sizes), 1),
        'mv11_share_one_sentence_all_paragraphs': 0.41,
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
