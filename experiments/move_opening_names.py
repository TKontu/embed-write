"""SQ-07: which moves open sections more or less often than their later paragraphs?

Choices fixed before the single read. Names follow inventory order within each direction.
With both directions, append "and less often with <moves>" to reading (2). Keep a
section with an answered opening and any answered later start, counting 'other' in
both denominators. Each source and SQ-06 display beside the reading gets the same
document interval as the main figure, with its own eligible documents. Agreement is
raw exact agreement on jointly answered openings, including 'other'. The share table
pools answered positions of each kind, including those in sections missing the other
kind. SQ-06 sign agreement uses each reader/display's point estimate strictly in the
named direction. Omission figures are points, numbering the main documents in raw
sorted order. An undefined estimate is null. None of the beside figures decides a
reading. The only caller is the read command. No model or provider is called.
"""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from experiments import move_groups, move_line, move_openings, move_order
from experiments import moves_targets as mt, moves_zones as mz
from experiments.move_windows import MOVES

SOURCES = {'MV-27': move_line.OUT, 'MV-28': move_groups.OUT, 'SQ-06': move_openings.OUT}
HASHES = {
    'MV-27': {'freeze.json': 'c5a6d8b7c23d1c84166d63ef3b3f6167d498dec1448ab7d3ec2bdeffbc2c1510',
              'requests.jsonl': '4346f369a2210f4faf0be01b09ebdb216a3e1ccdfa09e9b2453a22b2082c35df',
              'results.json': '487295ad40cad20de5d8f6b2dba52c50585df154a512540dfee03652399b791a'},
    'MV-28': {'freeze.json': 'd9ebf5a4556f1865217048b30916b7afc914288640ad058c25cbb00755e8d50a',
              'requests.jsonl': '9d7fc7ce48897eaff7cf6da9f81414d967840cff365b8ddfad03fce600aa349d',
              'results.json': '1bbcadbe30911e75b9e4d21758bb2181940643e6bc48a95ebf322217c8a46ec9'},
    'SQ-06': {'freeze.json': move_line.SQ06_SHA256,
              'requests.jsonl': 'cf1052909bb6b6ead517177daf38da8bdd70ce47b1d6b5161734c92af8b69e60'},
}
EXPECTED = {
    'MV-27': dict(drawn=76, first=9, later=1, kept=66, later_starts=309),
    'MV-28': dict(drawn=88, first=30, later=1, kept=57, later_starts=197),
}
QUALIFIER = ('on labels of two language models, 123 sections of 32 documents, no expert or operator judgment; '
             'the readers saw the heading and where the section starts')
SEED, DRAWS = 20261219, 2000


def check_digests(folder, pins):
    for name, digest in pins.items():
        if mz.ec.sha256(folder / name) != digest:
            raise SystemExit(f'refused: {folder.name}/{name} digest differs')


def check_counts(counts, documents):
    move_openings._same('main population', counts, EXPECTED)
    move_openings._same('documents', documents, 32)


def starts(paragraphs, minimum):
    """Section-relative offsets, counted over all frame sentences, even in ineligible paragraphs."""
    offsets, at = [], 0
    for i, p in enumerate(paragraphs):
        n = len(p['frame'])
        if n >= minimum and move_openings.begins(p):
            offsets.append(at)
        elif i == 0:
            return 'first', []
        at += n
    if not offsets:
        return 'first', []
    return ('kept', offsets) if len(offsets) >= 2 else ('later', [])


def population(freezes):
    """Stream membership, then use section_views for one document at a time; retain only offsets."""
    record = mz.load_record(gate=mz.GATE_2)
    paths = mz.check_inputs(record, mt.ROOT, ['membership', 'frame.jsonl', 'converted_sources'])
    by_doc = defaultdict(list)
    assigned = {}
    for source, freeze in freezes.items():
        for row in freeze['draw' if source == 'SQ-06' else 'sections']:
            key = tuple(row['section'])
            if key in assigned:
                raise SystemExit('refused: repeated section')
            by_doc[key[0]].append(key)
            assigned[key] = source, row
    sections = mz.sections_of(row for row in mz.read_membership(paths['membership'])
                              if (row['doc_id'], row['section_key']) in assigned)
    if sections.keys() != assigned.keys():
        raise SystemExit('refused: membership is missing a section')
    places = {s: {} for s in freezes}
    counts = {s: dict.fromkeys(EXPECTED['MV-27'], 0) for s in freezes}
    for keys in by_doc.values():
        for key, view in mz.section_views(mt.ROOT, record, sections, keys).items():
            source, row = assigned[key]
            paragraphs = view['paragraphs']
            n = sum(len(p['frame']) for p in paragraphs)
            if source == 'MV-28':
                if move_groups.asked_paragraphs(view, n) != row['paragraphs']:
                    raise SystemExit('refused: asked paragraph offsets differ from the freeze')
            elif n != row['sentences']:
                raise SystemExit('refused: section length differs from the freeze')
            reason, offsets = starts(paragraphs, 2 if source == 'MV-28' else 1)
            count = counts[source]
            count['drawn'] += 1
            count[reason] += 1
            if reason == 'kept':
                places[source][key] = offsets
                count['later_starts'] += len(offsets) - 1
    docs = sorted({key[0] for s in EXPECTED for key in places[s]})
    check_counts({s: counts[s] for s in EXPECTED}, len(docs))
    return counts, places, docs


def job_chunks(row, freeze, source, reader, display):
    """Yield the section-relative offset, length and selection flag of each frozen job."""
    if source == 'SQ-06':
        lead = row['lead_sentences'] if display == 'hidden' else 0
        for a, b in mz.chunks(lead + row['sentences'], freeze['chunks'][reader]):
            yield a - lead, b - a, True
    else:
        for arm in row['order']:
            if source == 'MV-27':
                for a, b in mz.chunks(row['sentences'], freeze['chunks'][reader]):
                    yield a, b - a, arm == 'O'
            else:
                for p in row['paragraphs']:
                    yield p['start'], p['sentences'], arm == 'S'


def stored(freeze, outcomes, source, reader, display=None):
    """Replay frozen chunk boundaries, including unselected arms in the job numbering."""
    stream = f'{reader}_{display}' if display else reader
    job, by_section = 0, {}
    for row in freeze['draw' if source == 'SQ-06' else 'sections']:
        selected = {}
        for at, n, take in job_chunks(row, freeze, source, reader, display):
            got = outcomes.get((stream, job))
            if not isinstance(got, list) or len(got) != n:
                raise SystemExit('refused: missing outcome or label length differs from chunk')
            if take:
                for i, label in enumerate(got, at):
                    if label is not None and label not in move_order.MOVES:
                        raise SystemExit('refused: unknown label')
                    if i >= 0:
                        selected[i] = label
            job += 1
        by_section[tuple(row['section'])] = selected
    move_openings._same('jobs', job, freeze['jobs'][stream])
    return by_section


def section_rows(places, labels):
    return [(key[0], labels[key][start], [labels[key][i] for i in later])
            for key, (start, *later) in sorted(places.items())]


def section_values(rows):
    for doc, opening, later in rows:
        answered = Counter(x for x in later if x is not None)
        if opening is not None and answered:
            n = answered.total()
            yield doc, np.array([(opening == m) - answered[m] / n for m in MOVES])


def figure(rows):
    values = list(section_values(rows))
    by_doc = defaultdict(list)
    for doc, value in values:
        by_doc[doc].append(value)
    moves = {m: dict(F=None, low=None, high=None) for m in MOVES}
    if values:
        groups = [by_doc[doc] for doc in sorted(by_doc)]
        sums = np.array([np.sum(group, axis=0) for group in groups])
        sizes = np.array([len(group) for group in groups])
        weights = mz.resample_counts(len(groups), DRAWS, SEED)
        draws = (weights @ sums) / (weights @ sizes)[:, None]
        low, high = np.percentile(draws, [2.5, 97.5], axis=0, method='linear')
        point = sums.sum(axis=0) / sizes.sum()
        moves = {m: dict(F=float(f), low=float(lo), high=float(hi))
                 for m, f, lo, hi in zip(MOVES, point, low, high, strict=True)}
    return dict(moves=moves, documents=len(by_doc), kept=len(values), left_out=len(rows) - len(values),
                total=dict(opening=len(rows), later=sum(len(later) for _, _, later in rows)),
                unanswered=dict(opening=sum(o is None for _, o, _ in rows),
                                later=sum(later.count(None) for _, _, later in rows)))


def decide(figures):
    """Apply the five readings in frozen order at unrounded values, separately testing M and D."""
    both = [figures[r] for r in 'MD']
    more, less = [], []
    if any(f['unanswered'][kind] / f['total'][kind] > .10 for f in both for kind in ('opening', 'later')):
        number, text = 1, 'the readers do not answer steadily'
    else:
        for m in MOVES:
            pair = [f['moves'][m] for f in both]
            if all(p['F'] >= .10 and p['low'] > 0 for p in pair):
                more.append(m)
            if all(p['F'] <= -.10 and p['high'] < 0 for p in pair):
                less.append(m)
        if more:
            number, text = 2, f"sections open more often with {', '.join(more)} than their later paragraphs do"
            if less:
                text += f", and less often with {', '.join(less)}"
        elif less:
            number, text = 3, (f"sections open less often with {', '.join(less)} than their later paragraphs do, "
                               "and no move is shown to open them more often")
        elif all(-.20 < p['low'] and p['high'] < .20 for f in both for p in f['moves'].values()):
            number, text = 4, ("no move differs by 0.20 or more between a section's opening and its later "
                               "paragraph starts; a smaller difference is not excluded")
        else:
            number, text = 5, 'cannot tell at this size'
    return dict(number=number, text=text, qualifier=QUALIFIER, more=more, less=less)


def shares(rows):
    counts = {'opening': Counter(o for _, o, _ in rows if o is not None),
              'later': Counter(x for _, _, later in rows for x in later if x is not None)}
    return {kind: {m: c[m] / c.total() if c else None for m in move_order.MOVES} for kind, c in counts.items()}


def agreement(m_rows, d_rows):
    both = [(m, d) for (_, m, _), (_, d, _) in zip(m_rows, d_rows, strict=True) if m is not None and d is not None]
    same = sum(m == d for m, d in both)
    return dict(same=same, answered=len(both), share=same / len(both) if both else None)


def signs(moves, more, less):
    return {m: (None if moves[m]['F'] is None else moves[m]['F'] * direction > 0)
            for direction, names in [(1, more), (-1, less)] for m in names}


def leave_one_out(rows, named, documents):
    values = list(section_values(rows))
    out = []
    for doc in documents:
        kept = [v for d, v in values if d != doc]
        point = np.mean(kept, axis=0) if kept else None
        out.append({m: float(point[MOVES.index(m)]) if kept else None for m in named})
    return out


def read():
    out = mt.ROOT / 'moves/sq07-r313'
    if out.exists():
        raise SystemExit('refused: SQ-07 output folder exists')
    repo = Path(__file__).resolve().parents[1]
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=repo):
        raise SystemExit('refused: read requires a clean commit')
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    freezes = {}
    for source, folder in SOURCES.items():
        check_digests(folder, HASHES[source])
        freezes[source] = json.loads((folder / 'freeze.json').read_bytes())
    counts, places, docs = population(freezes)
    out.mkdir(mode=0o700)  # reserve the single read before any journal is opened
    main_rows = {r: [] for r in 'MD'}
    separate, displays = {}, {}
    for source, folder in SOURCES.items():
        events = mt._events(folder, HASHES[source]['freeze.json'])
        outcomes = {(e['arm'], e['job']): e['labels'] for e in events if e['event'] == 'outcome'}
        def rows_for(reader, display=None):
            return section_rows(places[source], stored(freezes[source], outcomes, source, reader, display))
        if source == 'SQ-06':
            for display in move_openings.DISPLAYS:
                displays[display] = {r: figure(rows_for(r, display)) for r in move_openings.READERS}
        else:
            separate[source] = {}
            for r in main_rows:
                rows = rows_for(r)
                main_rows[r].extend(rows)
                separate[source][r] = figure(rows)
    main = {r: figure(rows) for r, rows in main_rows.items()}
    reading = decide(main)
    more, less = reading['more'], reading['less']
    beside = dict(by_source=separate, sq06=displays,
                  sq06_sign_agrees={d: {r: signs(f['moves'], more, less) for r, f in both.items()}
                                    for d, both in displays.items()},
                  shares={r: shares(rows) for r, rows in main_rows.items()},
                  agreement=agreement(main_rows['M'], main_rows['D']),
                  without_document={r: leave_one_out(rows, more + less, docs) for r, rows in main_rows.items()
                                    if more or less})
    result = dict(row='SQ-07', head=head, module_sha256=mz.ec.sha256(__file__), inputs_sha256=HASHES,
                  lease=os.environ.get('GQ_LEASE'), thread_caps={k: os.environ.get(k) for k in
                  ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}, numpy=np.__version__,
                  counts=counts, main=main, reading=reading, beside_deciding_nothing=beside)
    mt._publish(out / 'results.json', result)
    print(reading['text'])
    print(QUALIFIER)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('stage', choices=['read'])
    parser.parse_args()
    read()
