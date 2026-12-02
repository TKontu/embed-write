"""Counts-only mechanical D-023 audit, called by the planner/auditor per draft.

Usage: python -m experiments.proposal_check GENRE.json --provenance FILE
       --corpus DIR [--split-seed 0 --test-fraction 0.5] [--json OUT]

Memory is O(proposal + provenance + document IDs + largest document): document
contents and segmented sentences are read one document at a time, never retained
across documents. No model or network calls. This checks mechanical consistency,
not the truth of evidence counts or the expert's judgment of the inventory.
Exit 0: all eight checks pass; 1: proposal fails; 2: input/output error.
Reports contain only fixed keys, statuses and numbers, never input strings.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

from experiments.annotation_sample import document_sentences
from experiments.splits import split_documents
from service.genre import GenreFileError, load_genre
from service.genre_scaffold import placeholders


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _norm(value):
    return ' '.join(value.split())


def _integer(value):
    return type(value) is int and value >= 0


def _todo(value):
    if isinstance(value, dict):
        return sum(_todo(k) + _todo(v) for k, v in value.items())
    if isinstance(value, list):
        return sum(map(_todo, value))
    return int(isinstance(value, str) and 'TODO' in value)


def _result(passed, **counts):
    return {'status': 'pass' if passed else 'fail', **counts}


def _proposal_comments(genre, moves):
    """Optional proposal commentary; fixed counts only, never expose input values."""
    ids = {m['id'] for m in moves if _text(m.get('id'))} | {'other'}
    reference = lambda value: isinstance(value, str) and value in ids
    valid = True
    if '_procedure' in genre:
        steps = genre['_procedure']
        valid = (isinstance(steps, list) and 2 <= len(steps) <= 12
                 and all(isinstance(s, dict) and _text(s.get('ask'))
                         and reference(s.get('then')) for s in steps))
    if '_supersedes' in genre:
        prior = genre['_supersedes']
        ok = (isinstance(prior, dict) and _text(prior.get('what'))
              and _text(prior.get('why')) and isinstance(prior.get('moves'), list))
        if ok:
            for row in prior['moves']:
                row_ok = (isinstance(row, dict) and _text(row.get('name'))
                          and _integer(row.get('of')) and isinstance(row.get('went_to'), list)
                          and ('note' not in row or _text(row['note'])))
                if row_ok:
                    row_ok = (all(isinstance(d, dict) and reference(d.get('move'))
                                  and _integer(d.get('count')) for d in row['went_to'])
                              and sum(d['count'] for d in row['went_to']) == row['of'])
                ok = ok and row_ok
        valid = valid and ok
    evidence = genre.get('_evidence')
    if isinstance(evidence, dict):
        if 'largest_share_note' in evidence:
            valid = valid and _text(evidence['largest_share_note'])
        reliability = evidence.get('reliability')
        if isinstance(reliability, dict):
            if 'labellers' in reliability:
                n = reliability['labellers']
                valid = valid and _integer(n) and n > 0
            if 'per_class' in reliability:
                rows = reliability['per_class']
                valid = valid and isinstance(rows, list) and all(
                    isinstance(r, dict) and reference(r.get('move'))
                    and _integer(r.get('agree')) and _integer(r.get('of'))
                    and r['agree'] <= r['of'] for r in rows)
    return bool(valid)


def _evidence(genre, moves, max_share=0.40):
    top = genre.get('_evidence')
    top = top if isinstance(top, dict) else {}
    total = top.get('sentences_labelled')
    documents = top.get('documents')
    other = top.get('other_count')
    valid_top = (all(_integer(x) for x in (total, documents, other))
                 and total > 0 and documents > 0 and other <= total
                 and _text(top.get('method')))
    invalid = 0
    counts = []
    for move in moves:
        e = move.get('_evidence')
        e = e if isinstance(e, dict) else {}
        count, of = e.get('count'), e.get('of')
        docs, of_docs = e.get('documents'), e.get('of_documents')
        bins = e.get('position_bins')
        ok = (all(_integer(x) for x in (count, of, docs, of_docs))
              and of > 0 and of == total and count <= of
              and docs <= of_docs and of_docs == documents and docs <= count
              and isinstance(bins, list) and len(bins) == 10
              and all(_integer(x) for x in bins) and sum(bins) == count
              and _text(e.get('basis')))
        invalid += not ok
        if _integer(count):
            counts.append(count)
    denominator = total if _integer(total) and total > 0 else None
    largest = max(counts, default=0) / denominator if denominator else 0
    other_share = other / denominator if denominator and _integer(other) else 0
    balanced = valid_top and len(counts) == len(moves) and sum(counts) + other == total
    return _result(valid_top and not invalid and balanced and bool(moves)
                   and largest <= max_share and other_share <= 0.15
                   and _proposal_comments(genre, moves),
                   invalid_moves=invalid, invalid_top=int(not valid_top),
                   unbalanced=int(not balanced), largest_move_share=largest,
                   other_share=other_share)


def _check(path, provenance_path, corpus, seed, fraction, max_share=0.40):
    genre = json.loads(path.read_text(encoding='utf-8'))
    provenance = json.loads(provenance_path.read_text(encoding='utf-8'))
    if not isinstance(provenance, dict) or not isinstance(provenance.get('examples'), list):
        raise ValueError
    if not corpus.is_dir():
        raise ValueError
    ids = sorted(p.relative_to(corpus).as_posix()
                 for p in corpus.rglob('*.md') if p.is_file())
    split = split_documents(ids, fraction, seed)
    schema_valid = True
    try:
        load_genre(path)
    except GenreFileError:
        schema_valid = False
    marker_count, todos = len(placeholders(genre)), _todo(genre)
    genre = genre if isinstance(genre, dict) else {}
    raw_moves = genre.get('moves', [])
    raw_moves = raw_moves if isinstance(raw_moves, list) else []
    moves = [m if isinstance(m, dict) else {} for m in raw_moves]
    result = {'schema': _result(schema_valid and not marker_count and not todos,
                               invalid_genre=int(not schema_valid),
                               placeholders=marker_count, todos=todos)}
    identity = _text(genre.get('description')) and _text(genre.get('genre'))
    identity = identity and genre['genre'].strip() != 'candidate-3'
    result['identity'] = _result(identity, invalid=int(not identity))
    mids = {m['id'] for m in moves if _text(m.get('id'))}
    invalid_moves = 0
    examples = []
    for i, move in enumerate(moves):
        differs = move.get('differs_from')
        positives = move.get('positive_examples')
        ok = (all(_text(move.get(k)) for k in ('when_to_use', 'near_miss_why', 'near_miss'))
              and isinstance(positives, list) and len(positives) >= 2
              and all(_text(s) for s in positives)
              and isinstance(differs, list) and bool(differs)
              and all(isinstance(d, dict) and _text(d.get('move'))
                      and d['move'] in mids | {'other'} and d['move'] != move.get('id')
                      and _text(d.get('how')) for d in differs))
        invalid_moves += not ok
        for text in positives if isinstance(positives, list) else []:
            if _text(text):
                examples.append((i, 'positive', _norm(text)))
        if _text(move.get('near_miss')):
            examples.append((i, 'near_miss', _norm(move['near_miss'])))
    result['moves'] = _result(bool(moves) and not invalid_moves,
                              total=len(moves), invalid=invalid_moves)

    # Resolve sidecar entries only through canonical, discovered corpus IDs.
    # Reject escapes and external symlinks before opening any document.
    entries = defaultdict(list)
    malformed = 0
    for entry in provenance['examples']:
        if (not isinstance(entry, dict)
                or not all(_text(entry.get(k)) for k in ('move', 'kind', 'text', 'doc_id'))
                or entry['kind'] not in ('positive', 'near_miss')):
            malformed += 1
            continue
        entries[(entry['move'], entry['kind'], _norm(entry['text']))].append(entry['doc_id'])
    corpus_matches = (_text(provenance.get('corpus'))
                      and Path(provenance['corpus']).is_absolute()
                      and Path(provenance['corpus']).resolve() == corpus.resolve())
    wanted = defaultdict(list)
    missing = 0
    leaks = 0
    unknown = 0
    known = set(ids)
    for n, (i, kind, text) in enumerate(examples):
        mid = moves[i].get('id')
        docs = entries.get((mid, kind, text), []) if isinstance(mid, str) else []
        missing += not docs
        for doc in set(docs):
            if doc not in known or not (corpus / doc).resolve().is_relative_to(corpus.resolve()):
                unknown += 1
                continue
            leaks += doc in split.test_ids
            wanted[doc].append((n, i, kind, text))
    exact = substring = absent = 0
    positive_docs = defaultdict(set)
    for doc, items in wanted.items():
        markdown = (corpus / doc).read_text(encoding='utf-8')
        sentences = {_norm(s['text']) for s in document_sentences(doc, markdown, {})}
        normal = _norm(markdown)
        for _, i, kind, text in items:
            if text in sentences:
                exact += 1
                if kind == 'positive':
                    positive_docs[i].add(doc)
            elif text in normal:
                substring += 1
            else:
                absent += 1
        del markdown, sentences, normal
    result['provenance'] = _result(
        bool(examples) and corpus_matches and not (missing or malformed or unknown or substring or absent),
        exact=exact, substring=substring, absent=absent, missing=missing,
        invalid_entries=malformed, invalid_documents=unknown, corpus_mismatch=int(not corpus_matches))
    owners = defaultdict(set)
    positives, near = set(), set()
    for i, kind, text in examples:
        owners[text].add(i)
        (positives if kind == 'positive' else near).add(text)
    shared = sum(len(indices) > 1 for indices in owners.values())
    overlap = len(positives & near)
    too_few = sum(len(positive_docs[i]) < 2 for i in range(len(moves)))
    result['diversity'] = _result(bool(moves) and not (shared or overlap or too_few),
                                  shared_sentences=shared, near_positive_overlap=overlap,
                                  insufficient_documents=too_few)
    result['leakage'] = _result(not (leaks or unknown or missing) and bool(examples),
                                test_examples=leaks, unknown_documents=unknown, missing=missing)
    result['evidence'] = _evidence(genre, moves, max_share)
    short = sum(len(t.split()) < 5 for _, _, t in examples)
    long = sum(len(t.split()) > 80 for _, _, t in examples)
    result['length'] = _result(bool(examples) and not (short or long),
                               total=len(examples), short=short, long=long)
    return {'checks': result}


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse's default error quotes user arguments and paths.
        raise ValueError


def main(argv=None):
    """Planner/auditor CLI entry point; all error details stay private."""
    parser = _Parser(description=__doc__)
    parser.add_argument('genre', type=Path)
    parser.add_argument('--provenance', required=True, type=Path)
    parser.add_argument('--corpus', required=True, type=Path)
    parser.add_argument('--split-seed', type=int, default=0)
    parser.add_argument('--test-fraction', type=float, default=0.5)
    parser.add_argument('--json', type=Path)
    parser.add_argument('--max-share', type=float, default=0.40)
    try:
        args = parser.parse_args(argv)
        if not 0 <= args.max_share <= 1:
            raise ValueError
        # An output may not overwrite inputs or any document in the corpus.
        if args.json and (args.json.resolve() in {args.genre.resolve(), args.provenance.resolve()}
                          or args.json.resolve().is_relative_to(args.corpus.resolve())):
            raise ValueError
        report = _check(args.genre, args.provenance, args.corpus,
                        args.split_seed, args.test_fraction, args.max_share)
        if args.json:
            args.json.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    except (OSError, ValueError, RecursionError):
        print('proposal_check: input_error', file=sys.stderr)
        return 2
    for name, check in report['checks'].items():
        counts = ' '.join(f'{key}={value}' for key, value in check.items() if key != 'status')
        print(f'{name}: {check["status"]} {counts}')
    return int(any(c['status'] != 'pass' for c in report['checks'].values()))


if __name__ == '__main__':
    sys.exit(main())
