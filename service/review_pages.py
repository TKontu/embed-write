"""Build private, self-contained D-021 review pages for the operator CLI.

Only the manifest sample is embedded (at most 1000 items / 4 MiB); documents
are streamed through annotate.resolve_items one document at a time. No model
labels or first-pass answers are read. Serve the root with review_server.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

from experiments.annotate import resolve_items, load_documents, pass_ids
from service.genre import load_genre, version_key
from service.genre_scaffold import _MARKER
from service.review_import import atomic_write

ASSETS = Path(__file__).with_name('review_pages_assets')


def _page(page_id, data, script):
    blob = json.dumps(data, ensure_ascii=False).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    # Export the scaffold/importer's marker rule to the browser counter.
    rule = json.dumps({'pattern': _MARKER.pattern, 'commentPrefix': '_'})
    return (ASSETS / 'shell.html').read_text(encoding='utf-8').replace(
        '/*PAGE*/', (ASSETS / script).read_text(encoding='utf-8'), 1).replace(
        '/*DATA*/', f'const pageId={json.dumps(page_id)}; const initial={blob}; '
        f'const placeholderRule={rule};', 1)


def _check_root(root):
    """Private outputs must be outside any git work tree or inside a gitignored path."""
    if not any((parent / '.git').exists() for parent in (root, *root.parents)):
        return
    base = next(p for p in (root, *root.parents) if p.exists())
    ignored = subprocess.run(['git', '-C', str(base), 'check-ignore', '-q', str(root)],
                             capture_output=True).returncode == 0
    if not ignored:
        raise ValueError('review root is inside a git work tree and not gitignored; '
                         'use a path outside git or add it to .gitignore')


def _example_titles(genre_path, genre):
    """Bound the private sidecar; embed only exact-match titles, never file IDs."""
    path = Path(genre_path).with_name('provenance.json')
    if not path.exists():
        return []
    with path.open('rb') as stream:
        raw = stream.read(4 * 1024 * 1024 + 1)
    if len(raw) > 4 * 1024 * 1024:
        raise ValueError('provenance exceeds 4 MiB')
    data = json.loads(raw)
    if not isinstance(data, dict) or not isinstance(data.get('examples'), list):
        raise ValueError('invalid provenance')
    expected = {(m['id'], kind, text) for m in genre['moves']
                for kind, texts in (('positive', m['positive_examples']),
                                    ('near_miss', [m['near_miss']])) for text in texts}
    titles = {}
    for entry in data['examples']:
        if not isinstance(entry, dict):
            continue
        values = [entry.get(k) for k in ('move', 'kind', 'text', 'doc_title')]
        if not all(isinstance(v, str) and v.strip() for v in values):
            continue
        move, kind, text, title = values
        if (move, kind, text) in expected:
            titles.setdefault((move, kind, text), []).append(title)
    return [dict(move=move, kind=kind, text=text, titles=list(dict.fromkeys(names)))
            for (move, kind, text), names in titles.items()]


def build(root, genre_path, manifest=None, corpus=None, annotator='EXPERT', pass_name='first'):
    """CLI production entry; register generated pages, preserving other ids."""
    root = Path(root).resolve()
    _check_root(root)
    if pass_name not in ('first', 'repeat') or not annotator.strip():
        raise ValueError('invalid pass or annotator')
    if bool(manifest) != bool(corpus):
        raise ValueError('manifest and corpus must be supplied together')
    genre = load_genre(genre_path)
    data = {'genre': genre, 'example_titles': _example_titles(genre_path, genre)}
    pages = {'genre-moves': ('Genre and moves', _page('genre-moves', data, 'genre.js'))}
    if manifest:
        manifest = json.loads(Path(manifest).read_text(encoding='utf-8'))
        if len(manifest['entries']) > 1000:
            raise ValueError('sample exceeds 1000 items')
        corpus = Path(corpus).resolve()
        for entry in manifest['entries']:
            if not (corpus / entry['doc_id']).resolve().is_relative_to(corpus):
                raise ValueError('manifest document escapes corpus')
        items = list(resolve_items(manifest, load_documents(corpus, manifest), genre,
                                   only=pass_ids(manifest, pass_name)))
        data = {'version_key': version_key(genre), 'annotator': annotator, 'pass': pass_name,
                'items': items, 'moves': [{'id': m['id'], 'name': m['name'],
                'definition': m['definition']} for m in genre['moves']]}
        if '_procedure' in genre:
            data['_procedure'] = genre['_procedure']
        page_id = 'labels-' + pass_name
        pages[page_id] = ('Sentence labels — ' + pass_name, _page(page_id, data, 'labels.js'))
    return _register(root, pages)


def hold(root, page='genre-moves'):
    """Operator/planner CLI: replace a proposal until the D-023 audit passes."""
    root = Path(root).resolve()
    _check_root(root)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', page):
        raise ValueError('invalid page id')
    html = ('<!doctype html><html lang="en"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width">'
            '<title>In preparation</title><h1>In preparation</h1>'
            '<p>The proposal is being prepared for review.</p></html>')
    return _register(root, {page: ('In preparation', html)})


def _register(root, pages):
    if any(len(html.encode('utf-8')) > 4 * 1024 * 1024 for _, html in pages.values()):
        raise ValueError('page exceeds 4 MiB')
    root.mkdir(parents=True, exist_ok=True)
    registry_path = root / 'pages.json'
    registry = json.loads(registry_path.read_text(encoding='utf-8')) if registry_path.exists() else {}
    if not isinstance(registry, dict) or any(not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', k)
                                            or not isinstance(v, str) for k, v in registry.items()):
        raise ValueError('invalid page registry')
    (root / 'pages').mkdir(exist_ok=True)
    for page_id, (title, html) in pages.items():
        atomic_write(root / 'pages' / (page_id + '.html'), html)
        registry[page_id] = title
    atomic_write(registry_path, json.dumps(registry, ensure_ascii=False) + '\n')
    return registry


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('build', 'hold'))
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--genre', type=Path)
    p.add_argument('--page', default='genre-moves')
    p.add_argument('--manifest', type=Path)
    p.add_argument('--corpus', type=Path)
    p.add_argument('--annotator', default='EXPERT')
    p.add_argument('--pass', dest='pass_name', choices=('first', 'repeat'), default='first')
    args = p.parse_args(argv)
    try:
        if args.command == 'hold':
            hold(args.root, args.page)
        else:
            if args.genre is None:
                p.error('--genre is required for build')
            build(args.root, args.genre, args.manifest, args.corpus, args.annotator, args.pass_name)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        reason = str(exc) if isinstance(exc, ValueError) and str(exc).startswith('review root') else None
        p.exit(2, f'build refused: {reason}\n' if reason else
               f'build refused ({type(exc).__name__}); check root, genre and sample inputs\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
