"""Private fixed-list calibration; production callers are the build/compare CLIs.

Reuse review_pages' labels renderer and review_server's per-page saves. Never
copy model fields into a page. Lists are bounded at 1000 items / 4 MiB; model
files stream with only listed IDs retained (last record wins, like prelabel).
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import re
import stat
import tempfile
import unicodedata

from service.genre import GenreFileError, load_genre, version_key
from service.review_pages import _check_root, _page, _register

LIMIT = 4 * 1024 * 1024


class Refusal(ValueError):
    """A refusal whose message is safe to print: causes, paths and counts, never private content."""


def _os_reason(exc):
    where = f'{exc.filename}: ' if exc.filename else ''
    return Refusal(f'{where}{exc.strerror or type(exc).__name__}')


def _json_file(path, what='file'):
    try:
        with Path(path).open('rb') as stream:
            raw = stream.read(LIMIT + 1)
        if len(raw) > LIMIT:
            raise Refusal(f'{what} {path} is over the 4 MiB bound')
        return json.loads(raw)
    except OSError as exc:
        raise _os_reason(exc) from None
    except RecursionError:
        raise Refusal(f'{what} {path} is nested too deeply') from None
    except ValueError as exc:
        if isinstance(exc, Refusal):
            raise
        raise Refusal(f'{what} {path} is not valid JSON') from None


def _rows(path, what, total_bound=False):
    """Yield (line number, object); errors name the file and line, never the content."""
    total = 0
    try:
        with Path(path).open('rb') as stream:
            for number, line in enumerate(iter(lambda: stream.readline(LIMIT + 1), b''), 1):
                total += len(line)
                if len(line) > LIMIT or (total_bound and total > LIMIT):
                    raise Refusal(f'{what} {path} line {number}: over the 4 MiB bound')
                if line.strip():
                    try:
                        row = json.loads(line)
                    except RecursionError:
                        raise Refusal(f'{what} {path} line {number}: nested too deeply') from None
                    except ValueError:
                        raise Refusal(f'{what} {path} line {number}: not valid JSON') from None
                    if not isinstance(row, dict):
                        raise Refusal(f'{what} {path} line {number}: not a JSON object')
                    yield number, row
    except OSError as exc:
        raise _os_reason(exc) from None


def _string(value):
    return isinstance(value, str) and bool(value.strip())


def _items(path):
    items, seen = [], set()
    for number, row in _rows(path, 'list', total_bound=True):
        where = f'list {path} line {number}'
        sid, text = row.get('sentence_id'), row.get('text')
        if not _string(sid) or not _string(text):
            raise Refusal(f'{where}: missing sentence_id or text')
        if sid in seen:
            raise Refusal(f'{where}: duplicate sentence_id')
        if len(items) >= 1000:
            raise Refusal(f'list {path} has more than 1000 items')
        context = row.get('context', {})
        if not isinstance(context, dict):
            raise Refusal(f'{where}: context is not an object')
        context = {key: context.get(key, '') for key in ('heading', 'previous', 'next')}
        if any(not isinstance(value, str) for value in context.values()):
            raise Refusal(f'{where}: context fields are not text')
        # Whitelist, including context: extra fields can carry model suggestions.
        item = dict(sentence_id=sid, text=text, context=context)
        for key in ('doc_id', 'section_type'):
            value = row.get(key, '')
            if not isinstance(value, str):
                raise Refusal(f'{where}: {key} is not text')
            item[key] = value
        items.append(item)
        seen.add(sid)
    if not items:
        raise Refusal(f'list {path} has no items')
    return items


def _genre(path):
    try:
        return load_genre(path)
    except GenreFileError as exc:
        field = exc.field or ''
        if field == '<file>':
            raise Refusal(f'genre file {path} is unreadable or not valid JSON') from None
        # Colour fields end with a move id taken from the file; cut it.
        field = 'legend.colors' if field.startswith('legend.colors') else field
        raise Refusal(f'genre file {path} is invalid' + (f' at {field}' if field else '')) from None


def _root(root, what):
    try:
        _check_root(root)
    except ValueError:
        raise Refusal(f'{what} {root} is inside a git work tree and not gitignored') from None


def _page_name(page):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', page):
        raise Refusal('invalid page name (letters, digits, - and _; at most 64)')


def _not_words(heading):
    """Caller: build. True for extraction debris such as runs of single letters or digits."""
    tokens = heading.split()
    letters = [sum(c.isalpha() for c in token) for token in tokens]
    return bool(tokens) and (max(letters) < 3 or 2 * sum(n >= 2 for n in letters) < len(tokens))


def build(root, page, genre_path, items_path, seed=0, intro=None):
    """Build CLI implementation; no draw, genre editor or repeat page."""
    if intro is not None and (not isinstance(intro, str) or len(intro) > 600 or
                              any(unicodedata.category(c) == 'Cc' and c != '\n' for c in intro)):
        raise Refusal('invalid introduction (text of at most 600 characters, no control characters but newline)')
    root = Path(root).resolve()
    _root(root, 'review root')
    _page_name(page)
    answers = root / 'answers.json'
    if answers.exists():
        saved = _json_file(answers, 'answers file')
        if not isinstance(saved, dict):
            raise Refusal(f'answers file {answers} is not in the expected shape')
        if page in saved:
            raise Refusal(f'saved answers already exist for page {page}; use a new page name')
    items = _items(items_path)
    genre = _genre(genre_path)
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
    for number, row in _rows(path, 'model file'):
        sid = row.get('sentence_id')
        if not isinstance(sid, str) or sid not in ids:
            continue
        label = row.get('label')
        if not _string(label):
            raise Refusal(f'model file {path} line {number}: invalid label')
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


_replace = os.replace


def _stage(path, text):
    """Write text to a private temporary beside path; return its name."""
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else None
    fd, name = tempfile.mkstemp(dir=path.parent, prefix='.' + path.name)
    with os.fdopen(fd, 'w', encoding='utf-8') as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    if mode is not None:
        os.chmod(name, mode)
    return name


def _write_pair(targets, texts):
    """Publish both reports or neither: stage both, replace the text, then the json.

    comparison.json is the completion marker (replaced last). If the json replace fails the
    previous text is restored (or the new one removed). Remaining window: a process kill or
    power loss between the two replaces leaves a new text beside the previous json.
    """
    first, second = targets[1], targets[0]
    first.parent.mkdir(parents=True, exist_ok=True)
    staged = []
    try:
        names = {}
        for path, text in zip(targets, texts):
            names[path] = _stage(path, text)
            staged.append(names[path])
        previous = first.read_bytes() if first.exists() else None
        _replace(names[first], first)
        try:
            _replace(names[second], second)
        except BaseException:
            if previous is None:
                first.unlink(missing_ok=True)
            else:
                restore = first.parent / ('.' + first.name + '.restore')
                restore.write_bytes(previous)
                os.replace(restore, first)
            raise
    finally:
        for name in staged:
            if os.path.exists(name):
                os.unlink(name)


def compare(answers_path, page, items_path, model_paths, out):
    """Compare CLI implementation; reports stay private and stdout is counts only."""
    _page_name(page)
    out = Path(out).resolve()
    _root(out, 'output directory')
    if not model_paths:
        raise Refusal('no model files given')
    targets = [out / 'comparison.json', out / 'comparison.txt']
    sources = {Path(p).resolve() for p in (answers_path, items_path, *model_paths)}
    for target in targets:
        if target.resolve() in sources:
            raise Refusal(f'report {target} would overwrite an input file')
    ids = [item['sentence_id'] for item in _items(items_path)]
    selected = set(ids)
    saved = _json_file(answers_path, 'answers file')
    if not isinstance(saved, dict):
        raise Refusal(f'answers file {answers_path} is not in the expected shape')
    if page not in saved:
        raise Refusal(f'no saved answer for page {page} in {answers_path}')
    answer = saved[page]
    if (not isinstance(answer, dict) or not isinstance(answer.get('labels'), dict) or
            any(not isinstance(record, dict) for record in answer['labels'].values())):
        raise Refusal(f'saved answer for page {page} is not in the expected shape')
    unknown = sum(sid not in selected for sid in answer['labels'])
    if unknown:
        raise Refusal(f'saved answer for page {page} has {unknown} sentence ids not in the list '
                      f'({len(selected)} items)')
    operator, invalid = {}, 0
    for sid, record in answer['labels'].items():
        label = record.get('label')
        if record.get('retracted') or label is None:
            continue
        if not _string(label):
            invalid += 1
            continue
        operator[sid] = label
    if invalid:
        raise Refusal(f'saved answer for page {page} has {invalid} invalid operator labels')
    models = [_model(path, selected) for path in model_paths]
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
    try:
        _write_pair(targets, [json.dumps(report, ensure_ascii=False, indent=2) + '\n',
                              '\n'.join(lines) + '\n'])
    except OSError as exc:
        raise _os_reason(exc) from None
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
    except Refusal as exc:
        parser.exit(2, f'calibration refused: {exc}\n')
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as exc:
        # Unclassified: name the exception type only, never its text.
        parser.exit(2, f'calibration refused: unexpected {type(exc).__name__} while reading inputs\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
