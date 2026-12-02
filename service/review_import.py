"""Import D-021 browser answers into the existing genre and annotation readers.

Operator CLI: genre --root DIR --genre FILE [--out FILE], or labels with
--store FILE [--pass first|repeat]. Run imports serially for a given store.
Answers are snapshots; explicit retractions represent undo, absent ids do not.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import stat
import tempfile

from experiments.annotate import pass_ids
from service.annotation_store import AnnotationStore
from service.genre_scaffold import placeholders
from service.genre import (GenreFileError, load_genre, validate_genre, content_hash,
                           check_version_bump, version_key, labels_valid_for)


def atomic_write(path, text):
    """Replace a file using a private same-directory temporary file."""
    path = Path(path)
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else None
    fd, name = tempfile.mkstemp(dir=path.parent, prefix='.' + path.name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        if mode is not None:
            os.chmod(name, mode)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _comments(old, new):
    if isinstance(old, dict) and isinstance(new, dict):
        for key, value in old.items():
            if key.startswith('_'):
                new.setdefault(key, copy.deepcopy(value))
            elif key in new:
                _comments(value, new[key])
    elif isinstance(old, list) and isinstance(new, list):
        by_id = {v['id']: v for v in old if isinstance(v, dict) and 'id' in v}
        for value in new:
            if isinstance(value, dict) and value.get('id') in by_id:
                _comments(by_id[value['id']], value)


def import_genre(answer, path, out=None):
    """Validate and import a snapshot, bumping from the current destination once."""
    source = load_genre(path)
    target = Path(out or path)
    old = load_genre(target) if target.exists() else source
    new = copy.deepcopy(answer['genre'])
    for move in new.get('moves', []):
        if isinstance(move, dict) and isinstance(move.get('positive_examples'), list):
            move['positive_examples'] = [e for e in move['positive_examples']
                                         if not (isinstance(e, str) and not e.strip())]
    _comments(source, new)
    _comments(old, new)
    validate_genre(new)
    # Comments describe the original proposal; keep historical denominators, but
    # drop references to classes the expert removed (including changed ids).
    ids = {m['id'] for m in new.get('moves', []) if isinstance(m, dict) and 'id' in m} | {'other'}
    def keep(rows, key):
        return [r for r in rows if isinstance(r, dict)
                and isinstance(r.get(key), str) and r[key] in ids]
    if isinstance(new.get('_procedure'), list):
        new['_procedure'] = keep(new['_procedure'], 'then')
    previous = new.get('_supersedes')
    if isinstance(previous, dict) and isinstance(previous.get('moves'), list):
        for row in previous['moves']:
            if isinstance(row, dict) and isinstance(row.get('went_to'), list):
                row['went_to'] = keep(row['went_to'], 'move')
    evidence = new.get('_evidence')
    reliability = evidence.get('reliability') if isinstance(evidence, dict) else None
    if isinstance(reliability, dict) and isinstance(reliability.get('per_class'), list):
        reliability['per_class'] = keep(reliability['per_class'], 'move')
    new['version'] = old['version'] + (content_hash(old) != content_hash(new))
    check_version_bump(old, new)
    atomic_write(target, json.dumps(new, ensure_ascii=False, indent=2) + '\n')
    return new


def import_labels(answer, genre, store, pass_name, manifest=None):
    """Validate the entire bounded snapshot before appending changed records."""
    if answer.get('version_key') != version_key(genre):
        raise ValueError('answer genre version mismatch; rebuild the sample/pages')
    if answer.get('pass') != pass_name:
        raise ValueError('answer pass mismatch')
    annotator = answer.get('annotator')
    if not isinstance(annotator, str) or not annotator.strip():
        raise ValueError('annotator required')
    labels = answer['labels']
    if not isinstance(labels, dict):
        raise ValueError('labels must be an object')
    allowed = {m['id'] for m in genre['moves']} | {'other'}
    expected = None
    if manifest is not None:
        ids = pass_ids(manifest, pass_name)
        expected = {e['sentence_id']: e for e in manifest['entries']
                    if e['sentence_id'] in ids}
    records = []
    for sid, value in labels.items():
        if not isinstance(value, dict):
            raise ValueError('label must be an object')
        if expected is not None:
            entry = expected.get(sid)
            if (entry is None or value.get('doc_id') != entry.get('doc_id')
                    or value.get('section_type') != entry.get('section_type')):
                raise ValueError('label does not match the manifest')
        record = {'sentence_id': sid, 'annotator': annotator, 'pass': pass_name}
        for key in ('doc_id', 'section_type', 'timestamp'):
            record[key] = value[key]
        if any(not isinstance(v, str) or not v.strip() for v in record.values()):
            raise ValueError('record fields must be nonempty strings')
        if 'retracted' in value:
            if value['retracted'] is not True or 'label' in value:
                raise ValueError('invalid retraction')
            record['retracted'] = True
        else:
            if value.get('label') not in allowed:
                raise ValueError('unknown move')
            record['label'] = value['label']
        records.append(record)
    latest = {}
    for _, record in store.iter_records():
        if (record.get('genre') == genre['genre'] and labels_valid_for(genre, record)
                and record.get('pass') == pass_name and record.get('annotator') == annotator
                and record.get('sentence_id') in labels):
            latest[record['sentence_id']] = record
    count = 0
    for record in records:
        prior = latest.get(record['sentence_id'], {})
        fields = ('label', 'retracted', 'doc_id', 'section_type')
        if prior and all(prior.get(k) == record.get(k) for k in fields):
            continue
        store.append(genre, record)
        count += 1
    return count


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind', choices=('genre', 'labels'))
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--genre', required=True, type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--store', type=Path)
    p.add_argument('--manifest', type=Path)
    p.add_argument('--pass', dest='pass_name', choices=('first', 'repeat'), default='first')
    args = p.parse_args(argv)
    try:
        path = args.root / 'answers.json'
        if path.stat().st_size > 4 * 1024 * 1024:
            raise ValueError('answers exceed 4 MiB import bound')
        answers = json.loads(path.read_text(encoding='utf-8'))
        if args.kind == 'genre':
            new = import_genre(answers['genre-moves'], args.genre, args.out)
            print(f'imported genre version {new["version"]}; '
                  f'{len(placeholders(new))} placeholder field(s) remain')
        else:
            if args.store is None:
                raise ValueError('--store required for labels')
            manifest = None
            if args.manifest:
                # Bound bytes before decoding/indexing, including files that grow during reading.
                with args.manifest.open('rb') as stream:
                    raw = stream.read(4 * 1024 * 1024 + 1)
                if len(raw) > 4 * 1024 * 1024:
                    raise ValueError('manifest exceeds 4 MiB import bound')
                manifest = json.loads(raw)
            count = import_labels(answers['labels-' + args.pass_name], load_genre(args.genre),
                                  AnnotationStore(args.store), args.pass_name, manifest)
            print(f'imported {count} label record(s) appended')
    except GenreFileError as exc:
        field = exc.field or '<file>'
        for prefix in ('legend.colors', 'legend.dark.colors'):
            if field.startswith(prefix + '.'):
                field = prefix
        # Validator reasons may contain private ids/headings; expose only the field.
        reason = 'invalid genre field' if exc.field else 'unreadable genre file'
        p.exit(2, f'import refused: {field}: {reason}\n')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        # Avoid echoing private answer fields or corpus paths.
        p.exit(2, f'import refused ({type(exc).__name__}); check answer schema and genre version\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
