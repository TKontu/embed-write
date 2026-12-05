"""EP-29 (EP-22 part 2): vectors of the frame version 3 units, copied from the version-2 vectors where the text is identical.

Callers, both with ``--units NEW --old-units OLD --old-vectors OLDVEC --out VEC --model-dir M [--threads N]``::

    python -m experiments.epistemic_vectors_v3 embed ... [--minutes N]   # exit 3: stopped, run it again
    python -m experiments.epistemic_vectors_v3 check ...                 # exit 1: a check failed

The vectors are read by ``python -m experiments.epistemic_dims freeze --units NEW --vectors VEC``. ``NEW`` and
``OLD`` are unit folders of ``experiments.epistemic_corpus``; ``OLDVEC`` holds the version-2 vectors, which live
apart from their units (unlike the folders ``experiments.epistemic_reuse`` reads, which carry a freeze.json).
All three are only read. Every text is looked up by the hash of its exact text among the old units of the
three embedded types; found, the old vector is copied byte for byte, otherwise it is embedded, each distinct
new text of a type once. Clause units are not embedded (the clause split failed its read). Refused: a unit
file that differs from its record, old vectors that are incomplete, of other units, differ from their own
recorded hash, or come from another model id or other model files. ``VEC`` gets ``vectors-<type>.npy`` and
``.json`` with the keys ``experiments.epistemic_dims`` checks, and ``vectors.json`` with the counts of reused,
embedded and repeated units and the hashes of the set. Experiment code, no flag; the output is private.

It resumes after the last finished chunk (the chunking of ``experiments.epistemic_reuse``): at most ``ROWS``
units with at most ``FRESH`` texts to embed, embedded in batches of ``epistemic_corpus.BATCH``. Memory: unit
texts are streamed; held are one hash and row number per distinct old text and per distinct new text of the
type at hand, one chunk of texts, and at most ``ROWS`` copied plus ``FRESH`` embedded vectors (``check``: two
blocks of ``ROWS``). Old vectors are memory-mapped.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import epistemic_reuse as er

KINDS = ('sentence', 'window2', 'window3')
ROWS, FRESH = er.ROWS, er.FRESH


def _model(model_dir) -> dict[str, str]:
    return {p.name: ec.sha256(p) for p in sorted(Path(model_dir).iterdir()) if p.is_file()}


def _sources(old_units, old_vectors, embedder, model_dir):
    """(old vector files, memory-mapped in ``KINDS`` order; their identity) after checking them."""
    old_units, old_vectors = Path(old_units), Path(old_vectors)
    meta, model, stores = er._units(old_units, KINDS), _model(model_dir), []
    for t in KINDS:
        path = old_vectors / f'vectors-{t}.npy'
        mark = json.loads((old_vectors / f'vectors-{t}.json').read_text(encoding='utf-8'))
        stores.append(np.load(path, mmap_mode='r'))
        if mark['model'] != embedder.model_id:
            raise SystemExit('refused: the old vectors have another model id')
        if mark.get('model_sha256') != model:
            raise SystemExit('refused: the model files are not those of the old vectors')
        if (mark['units_sha256'] != meta['units_sha256'][t] or mark['done'] != meta['units'][t]
                or stores[-1].shape != (meta['units'][t], embedder.dims) or mark.get('vectors_sha256') != ec.sha256(path)):
            raise SystemExit(f'refused: old vectors of {t} are incomplete, of other units or differ from their mark')
    # source numbers follow ``epistemic_reuse`` (its own rows are number SELF); unused numbers hold no rows
    stores += [np.empty((0, embedder.dims), np.float32)] * (er.SELF - len(stores))
    return stores, {'model_sha256': model, 'reused_sha256': {
        'units.json': ec.sha256(old_units / 'units.json'),
        **{f'vectors-{t}.npy': ec.sha256(old_vectors / f'vectors-{t}.npy') for t in KINDS}}}


def _old_rows(old_units) -> dict[bytes, tuple[int, int]]:
    """Text hash -> (source number, row) of the first old unit with that text, sentences first."""
    where = {}
    for s, t in enumerate(KINDS):
        for row, text in enumerate(er._texts(old_units, t)):
            where.setdefault(er._digest(text), (s, row))
    return where


def embed_units(units, old_units, old_vectors, out, embedder, model_dir, minutes=None) -> dict:
    """Write the vectors of ``KINDS``; stops after the chunk in which ``minutes`` have passed."""
    began, out = time.monotonic(), Path(out)
    meta = er._units(units, KINDS)
    stores, identity = _sources(old_units, old_vectors, embedder, model_dir)
    old, marks, worked = _old_rows(old_units), {}, False
    out.mkdir(parents=True, exist_ok=True)
    for kind in KINDS:
        path, mark_path = out / f'vectors-{kind}.npy', out / f'vectors-{kind}.json'
        key = {'units_sha256': meta['units_sha256'][kind], 'model': embedder.model_id, **identity}
        mark = json.loads(mark_path.read_text()) if mark_path.exists() and path.exists() else {}
        if {k: mark.get(k) for k in key} != key:
            mark = {**key, 'done': 0, 'seconds': 0.0, 'reused': 0, 'embedded': 0, 'repeated': 0}
            np.lib.format.open_memmap(path, 'w+', np.float32, (meta['units'][kind], embedder.dims)).flush()
            er._write(mark_path, mark)
        marks[kind] = mark
        store = np.lib.format.open_memmap(path, 'r+')
        for chunk in er._chunks(er._origins(units, kind, old)):
            if chunk[-1][0] < mark['done']:
                continue
            if minutes is not None and worked and time.monotonic() - began >= 60 * minutes:
                return marks
            start, worked = time.perf_counter(), True
            fresh = [(row, text) for row, text, s, r in chunk if (s, r) == (er.SELF, row)]
            if fresh:
                store[[row for row, _ in fresh]] = ec.vectors(embedder, [text for _, text in fresh])
            copied = {}
            for row, _, s, r in chunk:
                if (s, r) != (er.SELF, row):
                    copied.setdefault(s, []).append((row, r))
            for s, pairs in copied.items():
                rows, source = map(list, zip(*pairs))
                store[rows] = (store if s == er.SELF else stores[s])[source]
            store.flush()
            mark['done'] = chunk[-1][0] + 1
            mark['seconds'] += time.perf_counter() - start
            mark['embedded'] += len(fresh)
            mark['repeated'] += len(copied.get(er.SELF, ()))
            mark['reused'] += sum(len(p) for s, p in copied.items() if s != er.SELF)
            er._write(mark_path, mark)
            print(kind, mark['done'], mark['embedded'], round(mark['seconds']), flush=True)
        if 'vectors_sha256' not in mark:
            mark['vectors_sha256'] = ec.sha256(path)
            er._write(mark_path, mark)
    er._write(out / 'vectors.json', {
        'units_sha256': meta['units_sha256'], **identity,
        'counts': {t: {'units': m['done'], **{k: m[k] for k in ('reused', 'embedded', 'repeated')}} for t, m in marks.items()},
        'vectors_sha256': {t: m['vectors_sha256'] for t, m in marks.items()}, 'batch': ec.BATCH, 'rows': ROWS, 'fresh': FRESH})
    return marks


def check(units, old_units, old_vectors, out, embedder, model_dir) -> dict:
    """Per type: complete, finite unit rows, reused rows equal to their source, samples embedded again."""
    meta = er._units(units, KINDS)
    stores, identity = _sources(old_units, old_vectors, embedder, model_dir)
    old = _old_rows(old_units)
    return {t: er._check_type(units, t, out, embedder, stores, old, {
        'units_sha256': meta['units_sha256'][t], 'model': embedder.model_id, **identity}, meta['units'][t]) for t in KINDS}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=('embed', 'check'))
    for name in ('--units', '--old-units', '--old-vectors', '--out', '--model-dir'):
        ap.add_argument(name, type=Path, required=True)
    ap.add_argument('--threads', type=int, default=3)
    ap.add_argument('--minutes', type=float, help='embed: stop after the chunk in which this time has passed')
    args = ap.parse_args(argv)
    os.environ.setdefault('RAYON_NUM_THREADS', str(args.threads))  # the tokenizer's own threads
    model = ec.bge_m3(args.model_dir, args.threads)
    common = (args.units, args.old_units, args.old_vectors, args.out, model, args.model_dir)
    if args.cmd == 'check':
        result = check(*common)
        print(json.dumps(result, indent=1))
        return 0 if all(r['passed'] for r in result.values()) else 1
    marks = embed_units(*common, minutes=args.minutes)
    print(json.dumps({t: {k: m[k] for k in ('done', 'reused', 'embedded', 'repeated', 'seconds')} for t, m in marks.items()}, indent=1))
    return 0 if all('vectors_sha256' in marks.get(t, ()) for t in KINDS) else 3


if __name__ == '__main__':
    raise SystemExit(main())
