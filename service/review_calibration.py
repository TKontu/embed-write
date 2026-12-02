"""Private fixed-list calibration; production callers are the build/compare CLIs.

Reuse review_pages' labels renderer and review_server's per-page saves. Never
copy model fields into a page. Lists are bounded at 1000 items / 4 MiB; model
files stream with only listed IDs retained (last record wins, like prelabel).
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import unicodedata

from service.genre import load_genre, version_key
from service.review_import import atomic_write
from service.review_pages import _check_root, _page, _register

LIMIT = 4 * 1024 * 1024


def _json_file(path):
    with Path(path).open('rb') as stream:
        raw = stream.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError('input too large')
    return json.loads(raw)


def _rows(path, total_bound=False):
    total = 0
    with Path(path).open('rb') as stream:
        while True:
            line = stream.readline(LIMIT + 1)
            if not line:
                break
            total += len(line)
            if len(line) > LIMIT or (total_bound and total > LIMIT):
                raise ValueError('input too large')
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError('expected object')
                yield row


def _string(value):
    return isinstance(value, str) and bool(value.strip())


def _items(path):
    items, seen = [], set()
    for row in _rows(path, total_bound=True):
        sid, text = row.get('sentence_id'), row.get('text')
        if not _string(sid) or not _string(text) or sid in seen:
            raise ValueError('invalid or duplicate item')
        if len(items) >= 1000:
            raise ValueError('too many items')
        context = row.get('context', {})
        if not isinstance(context, dict):
            raise ValueError('invalid context')
        context = {key: context.get(key, '') for key in ('heading', 'previous', 'next')}
        if any(not isinstance(value, str) for value in context.values()):
            raise ValueError('invalid context')
        # Whitelist, including context: extra fields can carry model suggestions.
        item = dict(sentence_id=sid, text=text, context=context)
        for key in ('doc_id', 'section_type'):
            value = row.get(key, '')
            if not isinstance(value, str):
                raise ValueError('invalid item metadata')
            item[key] = value
        items.append(item)
        seen.add(sid)
    if not items:
        raise ValueError('empty list')
    return items


def _page_name(page):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', page):
        raise ValueError('invalid page name')


def _not_words(heading):
    """Caller: build. True for extraction debris such as runs of single letters or digits."""
    tokens = heading.split()
    letters = [sum(c.isalpha() for c in token) for token in tokens]
    return bool(tokens) and (max(letters) < 3 or 2 * sum(n >= 2 for n in letters) < len(tokens))


def build(root, page, genre_path, items_path, seed=0, intro=None):
    """Build CLI implementation; no draw, genre editor or repeat page."""
    if intro is not None and (not isinstance(intro, str) or len(intro) > 600 or
                              any(unicodedata.category(c) == 'Cc' and c != '\n' for c in intro)):
        raise ValueError('invalid introduction')
    root = Path(root).resolve()
    _check_root(root)
    _page_name(page)
    answers = root / 'answers.json'
    if answers.exists():
        saved = _json_file(answers)
        if not isinstance(saved, dict) or page in saved:
            raise ValueError('saved answers exist or are unreadable')
    items = _items(items_path)
    genre = load_genre(genre_path)
    random.Random(seed).shuffle(items)
    hidden = 0
    for item in items:
        if _not_words(item['context']['heading']):
            item['context']['heading'] = ''
            hidden += 1
    data = dict(version_key=version_key(genre), annotator='OPERATOR',
                items=items, seed=seed, moves=[{key: move[key] for key in ('id', 'name', 'definition')}
                                             for move in genre['moves']])
    data['pass'] = 'first'
    data['kind'] = 'calibration'
    if intro is not None and intro.strip():
        data['intro'] = intro
    if '_procedure' in genre:
        data['_procedure'] = genre['_procedure']
    _register(root, {page: ('Sentence labels — calibration', _page(page, data, 'labels.js'))})
    return len(items), hidden


def _model(path, ids):
    labels = {}
    for row in _rows(path):
        sid = row.get('sentence_id')
        if not isinstance(sid, str) or sid not in ids:
            continue
        label = row.get('label')
        if not _string(label):
            raise ValueError('invalid model label')
        labels[sid] = label
    return labels


def _summary(ids, operator, model, no_majority=()):
    tied = set(no_majority)
    missing = [sid for sid in ids if sid not in model and sid not in tied]
    result = dict(labelled=len(operator), skipped=len(ids) - len(operator), agreements=0,
                  missing=sum(sid in operator for sid in missing), missing_ids=missing,
                  no_majority=sum(sid in operator for sid in tied),
                  no_majority_ids=[sid for sid in ids if sid in tied], table={}, disagreements=[])
    for sid, label in operator.items():
        if sid not in model:
            continue
        prediction = model[sid]
        row = result['table'].setdefault(label, {})
        row[prediction] = row.get(prediction, 0) + 1
        if label == prediction:
            result['agreements'] += 1
        else:
            result['disagreements'].append(dict(sentence_id=sid, operator=label, model=prediction))
    return result


def compare(answers_path, page, items_path, model_paths, out):
    """Compare CLI implementation; reports stay private and stdout is counts only."""
    _page_name(page)
    out = Path(out).resolve()
    _check_root(out)
    ids = [item['sentence_id'] for item in _items(items_path)]
    selected = set(ids)
    saved = _json_file(answers_path)
    answer = saved[page]
    if not isinstance(answer, dict) or not isinstance(answer.get('labels'), dict):
        raise ValueError('invalid saved answer')
    operator = {}
    for sid, record in answer['labels'].items():
        if sid not in selected or not isinstance(record, dict):
            raise ValueError('answer does not match list')
        label = record.get('label')
        if record.get('retracted') or label is None:
            continue
        if not _string(label):
            raise ValueError('invalid operator label')
        operator[sid] = label
    models = [_model(path, selected) for path in model_paths]
    if not models:
        raise ValueError('at least one model required')
    report = dict(items=len(ids), models=[_summary(ids, operator, model) for model in models])
    if len(models) >= 3:
        majority, tied = {}, []
        for sid in ids:
            # Complete-case majority: absent model output is missing, never a vote.
            if any(sid not in model for model in models):
                continue
            label, count = Counter(model[sid] for model in models).most_common(1)[0]
            if count > len(models) / 2:
                majority[sid] = label
            else:
                tied.append(sid)
        report['majority'] = _summary(ids, operator, majority, tied)
    lines = ['Sample is small; raw agreement only.',
             'Skipped includes unlabelled and undone items; neither is other.',
             'Agreement denominator is all operator-labelled items; missing and no-majority are not disagreements.',
             'Missing/no-majority counts concern labelled items; ID lists cover the whole list.',
             'Majority requires all model outputs and strictly more than half the votes.',
             'Models are numbered in command-line order; repeated records use the last label.']
    summaries = [(f'Model {i + 1}', summary) for i, summary in enumerate(report['models'])]
    if 'majority' in report:
        summaries.append(('Majority', report['majority']))
    for name, summary in summaries:
        lines.extend(['', name,
                      f"Labelled: {summary['labelled']}; skipped/unlabelled: {summary['skipped']}",
                      f"Agreement: {summary['agreements']} of {summary['labelled']}; "
                      f"missing: {summary['missing']}; no-majority: {summary['no_majority']}",
                      'Operator class | Model class | Count'])
        for label, row in sorted(summary['table'].items()):
            for prediction, count in sorted(row.items()):
                lines.append(f'{label} | {prediction} | {count}')
        lines.append('Disagreements (sentence ID | operator | model):')
        lines.extend(f"{r['sentence_id']} | {r['operator']} | {r['model']}"
                     for r in summary['disagreements'])
    targets = [out / 'comparison.json', out / 'comparison.txt']
    sources = {Path(p).resolve() for p in (answers_path, items_path, *model_paths)}
    if any(target.resolve() in sources for target in targets):
        raise ValueError('report would overwrite input')
    out.mkdir(parents=True, exist_ok=True)
    atomic_write(targets[0], json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    atomic_write(targets[1], '\n'.join(lines) + '\n')
    return len(models), len(ids), len(operator)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    build_parser = commands.add_parser('build')
    build_parser.add_argument('--root', required=True, type=Path)
    build_parser.add_argument('--page', required=True)
    build_parser.add_argument('--genre', required=True, type=Path)
    build_parser.add_argument('--items', required=True, type=Path)
    build_parser.add_argument('--seed', type=int, default=0)
    build_parser.add_argument('--intro', help='Plain-text introduction (at most 600 characters)')
    compare_parser = commands.add_parser('compare')
    compare_parser.add_argument('--answers', required=True, type=Path)
    compare_parser.add_argument('--page', required=True)
    compare_parser.add_argument('--items', required=True, type=Path)
    compare_parser.add_argument('--models', required=True, nargs='+', type=Path)
    compare_parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == 'build':
            count, hidden = build(args.root, args.page, args.genre, args.items, args.seed, args.intro)
            print(f'items: {count}; refused: 0')
            print(f'headings hidden: {hidden}')
        else:
            models, items, labelled = compare(args.answers, args.page, args.items, args.models, args.out)
            print(f'models: {models}; items: {items}; labelled: {labelled}; skipped: {items - labelled}')
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        parser.exit(2, 'calibration refused: check private inputs, bounds and saved answers\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
