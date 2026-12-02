"""Advance the operator's first sitting (docs/expert-first-sitting.md).

The CLI is the production caller. Drawing delegates to annotation_sample: one
corpus document at a time, O(test sentences) candidate tuples without text.
Pages retain at most 1000 sampled items / 4 MiB; JSON snapshots here are bounded
at 4 MiB. Annotation history streams, retaining only this sample's latest labels.
No model calls. The persistent advisory lock serializes advances for one sitting;
manual imports must not run concurrently. A receipt records the imported genre
snapshot hash, so unrelated label saves do not reimport or version the genre.
`watch` reruns advance once per new answers.json content hash.
"""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import uuid
from pathlib import Path
import shutil
import signal
import sys
import threading

from experiments import annotation_sample
from experiments.annotate import pass_ids
from experiments.corpus import iter_documents
from experiments.splits import split_documents
from service import review_import, review_pages
from service.annotation_store import AnnotationStore
from service.genre import load_genre, labels_valid_for, version_key
from service.genre_scaffold import placeholders

BOUND = 4 * 1024 * 1024
BUSY = 75  # EX_TEMPFAIL: another advance holds the lock; watch retries the same save
EDIT = 'expert: edit and save Genre and moves'
CHANGED = ('genre changed after the labels page was built: no further labels will be collected; nothing already saved is lost; '
           'operator: start a new sitting folder for the edited genre (docs/expert-first-sitting.md)')
HELD = ('operator: genre page held; after the D-023 audit passes, build it with '
        '`review_pages build`, then tell the expert: edit and save Genre and moves')
ACCEPTED = ('operator: advance imports the saved genre and prepares labels; '
            'next expert: Sentence labels - first')
HELD_TITLE = 'In preparation'
COMPLETE = ('first pass complete; `advance --repeat` builds the repeat page '
            '(the expert chooses when, at least a week later)')


def _read(path, default=None):
    if not path.exists():
        return default
    with path.open('rb') as stream:
        raw = stream.read(BOUND + 1)
    if len(raw) > BOUND:
        raise ValueError('snapshot bound')
    return json.loads(raw)


def _hash(answer):
    return hashlib.sha256(json.dumps(answer, sort_keys=True).encode()).hexdigest()


FRAME_IDS = 1_000_000
FRAME_LINE = 1024 * 1024


class Refused(Exception):
    """A counts-only refusal reason naming the option and the bound; safe to print."""


def _bounded_lines(path, option='--documents'):
    """Yield stripped non-empty lines of a private list file (4 MiB bound)."""
    try:
        size = path.stat().st_size
    except OSError:
        raise Refused(f'{option}: file unreadable') from None
    if size > BOUND:
        raise Refused(f'{option}: file larger than {BOUND} bytes')
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield line.strip()


def _documents(path):
    """In-genre document ids (corpus-relative), one per line; None when not given."""
    if path is None:
        return None
    try:
        return set(_bounded_lines(path))
    except UnicodeDecodeError:
        raise Refused('--documents: not UTF-8 text') from None


def _frame(path):
    """Body-frame sentence ids from JSONL lines carrying ``sentence_id``; None when not given.

    The proposal's own frame (the rule its evidence was counted on) is reused as data, so the
    sitting samples exactly the body sentences the figures describe. The file streams line by
    line with no size bound (the full frame carries text per line); only the ids are kept,
    bounded by FRAME_IDS, and one line by FRAME_LINE bytes. Extra keys are ignored.
    """
    if path is None:
        return None
    ids = set()
    try:
        stream = path.open('rb')
    except OSError:
        raise Refused('--frame: file unreadable') from None
    with stream:
        number = 0
        while True:
            line = stream.readline(FRAME_LINE + 1)
            if not line:
                break
            number += 1
            if len(line) > FRAME_LINE:
                raise Refused(f'--frame: line {number} longer than {FRAME_LINE} bytes')
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except RecursionError:
                raise Refused(f'--frame: line {number} nested too deeply') from None
            except ValueError:
                raise Refused(f'--frame: line {number} is not JSON') from None
            sid = record.get('sentence_id') if isinstance(record, dict) else None
            if not isinstance(sid, str) or not sid:
                raise Refused(f'--frame: line {number} has no sentence_id')
            ids.add(sid)
            if len(ids) > FRAME_IDS:
                raise Refused(f'--frame: more than {FRAME_IDS} ids')
    return ids


def _restrictions(args):
    """Validate --documents and --frame once, before anything is written for this advance."""
    args.restrict = (_documents(getattr(args, 'documents', None)),
                     _frame(getattr(args, 'frame', None)))


def _draw(args, genre, path, freeze_short=True):
    ids = sorted(p.relative_to(args.corpus).as_posix()
                 for p in args.corpus.rglob('*.md') if p.is_file())
    # The split stays over the whole folder (planner decision R300); membership filters after.
    split = split_documents(ids, args.test_fraction, args.split_seed)
    if getattr(args, 'restrict', None) is None:
        _restrictions(args)
    members, keep = args.restrict
    pool = split.test_ids if members is None else split.test_ids & members
    restricted = members is not None or keep is not None
    cap = args.max_per_document
    while True:
        documents = ((d.path.relative_to(args.corpus).as_posix(), d.text)
                     for d in iter_documents(args.corpus))
        manifest = annotation_sample.build_manifest(
            ((name, text) for name, text in documents if name in pool),
            split, genre, n=args.n, max_per_document=cap,
            repeat_fraction=args.repeat_fraction, seed=args.seed, keep=keep)
        short = len(manifest['entries']) < args.n
        # In-genre draws raise the cap rather than pad (R300 decision); each retry streams again.
        if not (restricted and short and manifest['drawn_per_document_max'] >= cap < args.n):
            break
        cap = min(args.n, max(cap * 2, -(-args.n // max(1, manifest['documents_drawn']))))
    if cap != args.max_per_document:
        manifest['max_per_document_raised_from'] = args.max_per_document
        print(f'cap raised: {args.max_per_document} -> {cap} per document')
    if restricted:
        manifest['in_genre_documents'] = len(pool)
        manifest['exhausted'] = short
    # A short final draw is reported by the caller but never frozen on disk, unless it is
    # every in-genre body sentence there is (then it is what the sitting labels).
    if freeze_short or not short or manifest.get('exhausted'):
        annotation_sample.write_manifest(path, manifest)
    print(f'draw: {manifest["n_drawn"]} / {args.n} sentences; {len(manifest["repeat"])} repeat')
    if manifest.get('exhausted'):
        print(f'draw short: {manifest["n_drawn"]} / {args.n}; all in-genre body sentences '
              f'of {len(pool)} test-half documents drawn')
    return manifest


def _short(manifest, n):
    """True when a draw is short and not an exhausted in-genre draw (which is accepted)."""
    return len(manifest['entries']) < n and not manifest.get('exhausted')


def _file_hash(path):
    with path.open('rb') as stream:
        return hashlib.sha256(stream.read(BOUND + 1)).hexdigest()


def _count(store, genre, manifest, pass_name, annotator):
    expected = pass_ids(manifest, pass_name)
    latest = {}
    for _, record in store.iter_records():
        sid = record.get('sentence_id')
        if (sid in expected and record.get('annotator') == annotator
                and record.get('pass') == pass_name and record.get('genre') == genre['genre']
                and labels_valid_for(genre, record)):
            latest[sid] = not record.get('retracted', False)
    return sum(latest.values()), len(expected)


def _run(args, write):
    genre_path = args.sitting / 'genre.json'
    draft_path = args.sitting / 'manifest-draft.json'
    final_path = args.sitting / 'manifest.json'
    receipt_path = args.sitting / '.advance.json'
    receipt = _read(receipt_path, {})
    answers = _read(args.root / 'answers.json', {})
    pages = _read(args.root / 'pages.json', {})
    answer = answers.get('genre-moves')
    fingerprint = _hash(answer) if answer is not None else None
    new_sitting = not genre_path.exists()
    if new_sitting:
        if not write:
            print('operator: advance prepares the sitting; next ' + EDIT)
            return 0
        review_pages._check_root(args.sitting.resolve())
        shutil.copyfile(args.genre_draft, genre_path)
        print('copied genre draft')
    sidecar = Path(args.genre_draft).with_name('provenance.json')
    if write and sidecar.exists() and not genre_path.with_name('provenance.json').exists():
        # The page shows report titles only from a provenance.json beside the genre file.
        shutil.copyfile(sidecar, genre_path.with_name('provenance.json'))
        print('copied provenance')
    genre = load_genre(genre_path)
    final = _read(final_path)
    if final is None:
        draft = _read(draft_path)
        if draft is None and write:
            draft = _draw(args, genre, draft_path)
        if draft is not None and _short(draft, args.n):
            print(f'draw short: {len(draft["entries"])} / {args.n}; operator: resolve sample capacity')
            return 2
        page_hash = _file_hash(genre_path)
        if write and (new_sitting or 'genre-moves' not in pages
                      or receipt.get('genre_page', page_hash) != page_hash):
            # A fresh sitting replaces the retired proposal's hold. Within a sitting,
            # rebuild only on a changed genre file; build preserves saved answers.
            rebuilt = 'genre-moves' in pages
            review_pages.build(args.root, genre_path)
            print('rebuilt genre-moves: genre file changed' if rebuilt else 'built genre-moves')
        if write and receipt.get('genre_page') != page_hash:
            receipt['genre_page'] = page_hash
            review_import.atomic_write(receipt_path, json.dumps(receipt) + '\n')
        if answer is None:
            print(HELD if pages.get('genre-moves') == HELD_TITLE else EDIT)
            return 0
        if fingerprint != receipt.get('genre_answer'):
            if not write:
                print(ACCEPTED)
                return 0
            genre = review_import.import_genre(answer, genre_path)
            receipt['genre_answer'] = fingerprint
            receipt['genre_page'] = _file_hash(genre_path)  # the expert's own save: no rebuild
            review_import.atomic_write(receipt_path, json.dumps(receipt) + '\n')
            print(f'imported genre: version {genre["version"]}')
        remaining = len(placeholders(genre))
        if remaining:
            print(f'expert: {remaining} placeholder fields left')
            return 0
        if not write:
            print('operator: advance prepares labels; next expert: Sentence labels - first')
            return 0
        final = _draw(args, genre, final_path, freeze_short=False)
    elif answer is not None and fingerprint != receipt.get('genre_answer'):
        print(CHANGED)
        return 2
    if final['genre'] != version_key(genre):
        raise ValueError('frozen genre mismatch')
    if _short(final, final.get('n_requested', args.n)):
        print(f'draw short: {len(final["entries"])} / {final.get("n_requested", args.n)}; '
              'operator: resolve sample capacity in a separately prepared session')
        return 2
    if len(final['entries']) > 1000:
        raise ValueError('sample bound')
    store = AnnotationStore(args.sitting / 'annotations.jsonl')
    for pass_name in ('first', 'repeat'):
        page_id = 'labels-' + pass_name
        if pass_name == 'repeat' and page_id not in pages and not args.repeat:
            print(COMPLETE)
            return 0
        if page_id not in pages and write:
            review_pages.build(args.root, genre_path, final_path, args.corpus,
                               args.annotator, pass_name)
            print('built ' + page_id)
        label_answer = answers.get(page_id)
        if label_answer is not None and write:
            if label_answer.get('annotator') != args.annotator:
                raise ValueError('annotator mismatch')
            count = review_import.import_labels(label_answer, genre, store, pass_name, final)
            print(f'imported {pass_name}: {count} records')
        labelled, expected = _count(store, genre, final, pass_name, args.annotator)
        print(f'{pass_name}: {labelled} / {expected} labelled')
        if labelled < expected:
            print('expert: Sentence labels - ' + pass_name)
            return 0
    print('repeat complete; operator: preserve the sitting')
    return 0


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse's default diagnostics echo invalid values supplied by the caller.
        self.exit(2, 'arguments refused; check fixed options and required paths\n')


def main(argv=None):
    """Operator CLI; return a nonzero status on refusal without private diagnostics."""
    parser = _Parser(description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=('A fresh advance rebuilds the genre page; later advances rebuild only when\n'
                'SITTING/genre.json changed since its last build; saved answers are preserved.\n'
                'Hold the page until the D-023 audit passes. To rebuild by hand:\n'
                '  python3 -m service.review_pages build --root ROOT --genre SITTING/genre.json\n'
                'A provenance.json beside --genre-draft is copied beside SITTING/genre.json\n'
                'so the page shows report titles. --documents (in-genre ids, one per line) and\n'
                '--frame (body-frame JSONL with sentence_id; extra keys ignored; any file size,\n'
                'at most 1000000 ids) restrict the draw; the per-document cap is then raised as\n'
                'needed, and a short draw takes what exists and says so. Both are checked before\n'
                'anything is copied; a refusal names the option and the bound.\n'
                'supersede --as NAME previews retirement; --go archives the sitting and answers.\n'
                'Stop the watcher and pause browser submissions first; see the operator guide.'))
    parser.add_argument('command', choices=('status', 'advance', 'watch', 'supersede'))
    for name in ('root', 'sitting'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--corpus', type=Path)
    parser.add_argument('--as', dest='archive_name')
    parser.add_argument('--go', action='store_true')
    parser.add_argument('--genre-draft', type=Path, default=Path('examples/candidate-3/genre.json'))
    parser.add_argument('--documents', type=Path)
    parser.add_argument('--frame', type=Path)
    parser.add_argument('--annotator', default='EXPERT')
    parser.add_argument('--n', type=int, default=100)
    parser.add_argument('--max-per-document', type=int, default=20)
    parser.add_argument('--repeat-fraction', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--split-seed', type=int, default=0)
    parser.add_argument('--test-fraction', type=float, default=0.5)
    parser.add_argument('--repeat', action='store_true')
    parser.add_argument('--interval', type=float, default=5.0)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args(argv)
    if (not 1 <= args.n <= 1000 or args.max_per_document < 1
            or not 0 <= args.repeat_fraction <= 1 or not 0 < args.test_fraction < 1
            or not args.annotator.strip() or not 1 <= args.interval <= 3600):
        print(args.command + ' refused; check sitting inputs and saved answers', file=sys.stderr)
        return 2
    if args.command == 'supersede':
        return supersede(args)
    if args.corpus is None:
        parser.error('--corpus required')
    if args.command == 'watch':
        return watch(args)
    return _guarded(args, args.command == 'advance', args.command)


def _guarded(args, write, label):
    try:
        if not write:
            return _run(args, False)
        if not (args.sitting / 'manifest.json').exists():
            # Refuse bad restriction inputs before the sitting folder is created or copied into.
            _restrictions(args)
        if not (args.sitting / 'genre.json').exists() and not args.genre_draft.is_file():
            raise Refused('--genre-draft: file unreadable')
        args.sitting.mkdir(parents=True, exist_ok=True)
        # Never unlink the lock: waiters must continue to refer to the same inode.
        with (args.sitting / '.advance.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print('advance already running', file=sys.stderr)
                return BUSY
            return _run(args, True)
    except Refused as refusal:
        print(f'{label} refused: {refusal}', file=sys.stderr)
        return 2
    except Exception:  # noqa: BLE001 - one-shot commands never print a traceback
        print(label + ' refused; check sitting inputs and saved answers', file=sys.stderr)
        return 2


def _history_copy(root, raw):
    """Fsynced byte copy of the original answers; reuse an identical earlier copy."""
    history = root / 'history'
    history.mkdir(exist_ok=True)
    for old in history.glob('answers-superseded-*.json'):
        if old.is_file() and old.read_bytes() == raw:
            return old
    # Exclusive creation; copy bytes, including whitespace, before replacement.
    copy = history / ('answers-superseded-' + uuid.uuid4().hex + '.json')
    with copy.open('xb') as out:
        out.write(raw)
        out.flush()
        os.fsync(out.fileno())
    return copy


def _strip_answers(path, remaining):
    review_import.atomic_write(path, json.dumps(remaining, ensure_ascii=False) + '\n')


def _unregister_labels(root, labels):
    pages = _read(root / 'pages.json', {})
    if any(key in pages for key in labels):
        for key in labels:
            pages.pop(key, None)
        review_import.atomic_write(root / 'pages.json', json.dumps(pages, ensure_ascii=False) + '\n')


def _move_aside(sitting, target):
    if not sitting.exists():  # already moved by an earlier, interrupted run
        return
    sitting.rename(target)


def supersede(args):
    """Operator CLI: archive one sitting and its saved answers; dry-run by default.

    Stop the watcher and pause browser submissions first: the sitting lock
    excludes advances, but the server's answer lock is process-local.
    Order: history copy, answers rewrite, labels unregistered, genre page held,
    sitting renamed last. A rerun with the same --as completes remaining steps.
    """
    try:
        if not args.archive_name or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', args.archive_name):
            raise ValueError
        sitting = args.sitting.resolve()
        target = sitting.with_name(args.archive_name)
        root = args.root.resolve()
        if sitting.is_dir():
            if target.exists() or target.is_symlink() or root == sitting or root.is_relative_to(sitting):
                raise ValueError
        elif sitting.exists() or sitting.is_symlink() or target.is_symlink() or not target.is_dir():
            raise ValueError  # resume only when the sitting is already at the target
        review_pages._check_root(root)
        review_pages._check_root(target)
        # Existing lock only for a dry run: it must not create even a lock file.
        lock_path = sitting / '.advance.lock'
        if not sitting.is_dir():
            lock = None
        elif lock_path.exists():
            # NFS exclusive locks require write access; r+ neither creates nor truncates.
            lock = lock_path.open('r+')
        elif args.go:
            lock = lock_path.open('a')
        else:
            lock = None
        with contextlib.ExitStack() as stack:
            if lock is not None:
                stack.enter_context(lock)
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    print('supersede busy: 1', file=sys.stderr)
                    return BUSY
            path = root / 'answers.json'
            raw = path.read_bytes() if path.exists() else b'{}'
            answers = json.loads(raw)
            pages = _read(root / 'pages.json', {})
            if (not isinstance(answers, dict) or not isinstance(pages, dict)
                    or any(not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', k)
                           or not isinstance(v, str) for k, v in pages.items())):
                raise ValueError
            retired = lambda key: key == 'genre-moves' or key.startswith('labels-')
            remaining = {k: v for k, v in answers.items() if not retired(k)}
            labels = [k for k in pages if k.startswith('labels-')]
            if args.go:
                if len(remaining) != len(answers):  # an already-stripped file is not the original
                    _history_copy(root, raw)
                    _strip_answers(path, remaining)
                _unregister_labels(root, labels)
                review_pages.hold(root)
                _move_aside(sitting, target)
            print(f'supersede: applied={int(args.go)} sittings=1 '
                  f'answers={len(answers) - len(remaining)} pages={len(labels)}')
            return 0
    except OSError:
        print('supersede refused: io_errors=1', file=sys.stderr)
        return 2
    except Exception:
        print('supersede refused: 1', file=sys.stderr)
        return 2


def _answers_hash(root):
    """Content hash of answers.json (bounded read); None when absent or unreadable."""
    try:
        with (root / 'answers.json').open('rb') as stream:
            raw = stream.read(BOUND + 1)
    except OSError:
        return None
    return hashlib.sha256(raw).hexdigest()


def watch(args, stop=None):
    """Run advance once per new answers.json content hash until SIGINT/SIGTERM.

    Production caller: the operator's own Herdr tab (docs/expert-first-sitting.md).
    Each content hash is advanced at most once, failed or not, so a refused save
    is reported once and waits for the next save; a save met by a busy lock
    (another advance running) is retried on the next poll. Only the last hash is held.
    """
    stop = stop or threading.Event()
    previous = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, lambda *_: stop.set())
    try:
        seen = object()
        while not stop.is_set():
            current = _answers_hash(args.root)
            if current != seen:
                try:
                    code = _guarded(args, True, 'watch: advance')
                except Exception:  # noqa: BLE001 - one advance must not end the watcher
                    print('watch: advance refused; check sitting inputs and saved answers',
                          file=sys.stderr)
                    code = 2
                print(f'watch: advance exit {code}', flush=True)
                if code != BUSY:
                    seen = current
                if args.once:
                    return code
            elif args.once:
                return 0
            stop.wait(args.interval)
        print('watch: stopped', flush=True)
        return 0
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    raise SystemExit(main())
