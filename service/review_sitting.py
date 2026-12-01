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
import fcntl
import hashlib
import json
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
CHANGED = 'genre changed after labelling was prepared; needs a separately prepared session'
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


def _draw(args, genre, path, freeze_short=True):
    ids = sorted(p.relative_to(args.corpus).as_posix()
                 for p in args.corpus.rglob('*.md') if p.is_file())
    split = split_documents(ids, args.test_fraction, args.split_seed)
    documents = ((d.path.relative_to(args.corpus).as_posix(), d.text)
                 for d in iter_documents(args.corpus))
    manifest = annotation_sample.build_manifest(
        ((name, text) for name, text in documents if name in split.test_ids),
        split, genre, n=args.n, max_per_document=args.max_per_document,
        repeat_fraction=args.repeat_fraction, seed=args.seed)
    # A short final draw is reported by the caller but never frozen on disk.
    if freeze_short or len(manifest['entries']) >= args.n:
        annotation_sample.write_manifest(path, manifest)
    print(f'draw: {manifest["n_drawn"]} / {args.n} sentences; {len(manifest["repeat"])} repeat')
    return manifest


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
    if not genre_path.exists():
        if not write:
            print('operator: advance prepares the sitting; next ' + EDIT)
            return 0
        review_pages._check_root(args.sitting.resolve())
        shutil.copyfile(args.genre_draft, genre_path)
        print('copied genre draft')
    genre = load_genre(genre_path)
    final = _read(final_path)
    if final is None:
        draft = _read(draft_path)
        if draft is None and write:
            draft = _draw(args, genre, draft_path)
        if draft is not None and len(draft['entries']) < args.n:
            print(f'draw short: {len(draft["entries"])} / {args.n}; operator: resolve sample capacity')
            return 2
        if 'genre-moves' not in pages and write:
            review_pages.build(args.root, genre_path)
            print('built genre-moves')
        if answer is None:
            print(EDIT)
            return 0
        if fingerprint != receipt.get('genre_answer'):
            if not write:
                print('operator: advance imports saved genre; next ' + EDIT)
                return 0
            genre = review_import.import_genre(answer, genre_path)
            receipt['genre_answer'] = fingerprint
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
    if len(final['entries']) < final.get('n_requested', args.n):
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
        epilog=('Registered genre pages, including held pages, are not rebuilt by advance/watch.\n'
                'After the D-023 audit passes, rebuild explicitly (saved answers are preserved):\n'
                '  python3 -m service.review_pages build --root ROOT --genre SITTING/genre.json\n'
                'Keep the private provenance.json beside that genre file to show report titles.'))
    parser.add_argument('command', choices=('status', 'advance', 'watch'))
    for name in ('root', 'sitting', 'corpus'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--genre-draft', type=Path, default=Path('examples/candidate-3/genre.json'))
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
    if args.command == 'watch':
        return watch(args)
    return _guarded(args, args.command == 'advance', args.command)


def _guarded(args, write, label):
    try:
        if not write:
            return _run(args, False)
        args.sitting.mkdir(parents=True, exist_ok=True)
        # Never unlink the lock: waiters must continue to refer to the same inode.
        with (args.sitting / '.advance.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print('advance already running', file=sys.stderr)
                return BUSY
            return _run(args, True)
    except Exception:  # noqa: BLE001 - one-shot commands never print a traceback
        print(label + ' refused; check sitting inputs and saved answers', file=sys.stderr)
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
