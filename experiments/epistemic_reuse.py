"""EP-11: vectors for a new unit folder, copied from a finished run where the text is identical.

Callers, both with ``--units NEW --reuse OLD --out VEC --model-dir M [--types ...] [--threads N]``::

    python -m experiments.epistemic_reuse embed ... [--minutes N]   # exit 3: stopped, run it again
    python -m experiments.epistemic_reuse check ...                 # exit 1: a check failed

``NEW`` and ``OLD`` are unit folders of ``experiments.epistemic_corpus``; both are only read. ``embed``
looks every text up by the hash of its exact text among the old units of all types, copies the old
vector when found and embeds the rest, each distinct text of a type once. It refuses when a unit file
differs from its recorded hash, when the old vectors are incomplete or of other units, or when the model
id or model files are not those of the old run. ``VEC`` gets ``vectors-<type>.npy`` and ``.json``, the
same keys as ``epistemic_corpus embed`` writes, plus the counts and hashes. Unwired by design until
EP-11's freeze and run read them. Experiment code, no flag; the output is private.

It resumes after the last finished chunk: at most ``ROWS`` units with at most ``FRESH`` texts to embed.
Chunk borders depend on the unit texts only, so an interrupted run writes the same vectors.

Memory: unit texts are streamed. Held are one hash and row number per distinct old text and per distinct
new text of the type at hand, one chunk of texts, and at most ``ROWS`` vectors being copied plus ``FRESH``
being embedded (``check``: two blocks of ``ROWS``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from experiments import epistemic_corpus as ec

TYPES = ec.eu.TYPES
ROWS, FRESH = 2048, 256  # 256 new texts of three sentences: about two minutes on 4 threads
FLOOR = 0.9999  # a stored vector with a lower cosine to a fresh one of the same text is rejected
SAMPLE = 64  # rows embedded again per type, reused and embedded each
SELF = len(TYPES)  # source number of this file; 0 .. SELF - 1 are the old vector files


def _units(folder, types) -> dict:
    """``units.json`` of a unit folder whose files of ``types`` match it."""
    folder = Path(folder)
    meta = json.loads((folder / 'units.json').read_text(encoding='utf-8'))
    if any(ec.sha256(folder / f'units-{t}.jsonl') != meta['units_sha256'][t] for t in types):
        raise SystemExit('refused: unit files differ from their recorded hash')
    return meta


def _sources(reuse, embedder, model_dir):
    """(old vector files, memory-mapped in ``TYPES`` order; their identity) after checking the old run."""
    reuse = Path(reuse)
    frozen = json.loads((reuse / 'freeze.json').read_text(encoding='utf-8'))
    meta = _units(reuse, TYPES)
    if meta != frozen['units']:
        raise SystemExit('refused: unit files differ from the freeze.json of the run to reuse')
    stores = []
    for t in TYPES:
        mark = json.loads((reuse / f'vectors-{t}.json').read_text(encoding='utf-8'))
        stores.append(np.load(reuse / f'vectors-{t}.npy', mmap_mode='r'))
        if mark['model'] != embedder.model_id:
            raise SystemExit('refused: the old vectors have another model id')
        if (mark['units_sha256'] != meta['units_sha256'][t] or mark['done'] != meta['units'][t]
                or stores[-1].shape != (meta['units'][t], embedder.dims)):
            raise SystemExit(f'refused: old vectors of {t} are incomplete or of other units')
    model = {p.name: ec.sha256(p) for p in sorted(Path(model_dir).iterdir()) if p.is_file()}
    if model != frozen.get('model_sha256'):
        raise SystemExit('refused: the model files are not those of the run to reuse')
    return stores, {'model_sha256': model, 'reused_sha256': {
        'freeze.json': ec.sha256(reuse / 'freeze.json'),
        **{f'vectors-{t}.npy': ec.sha256(reuse / f'vectors-{t}.npy') for t in TYPES}}}


def _texts(folder, kind):
    return (u['text'] for u in ec.read_jsonl(Path(folder) / f'units-{kind}.jsonl'))


def _digest(text: str) -> bytes:
    return hashlib.sha256(text.encode('utf-8')).digest()


def _old_rows(reuse) -> dict[bytes, tuple[int, int]]:
    """Text hash -> (source number, row) of the first old unit with that text."""
    where = {}
    for s, t in enumerate(TYPES):
        for row, text in enumerate(_texts(reuse, t)):
            where.setdefault(_digest(text), (s, row))
    return where


def _origins(units, kind, old):
    """Yield (row, text, source, source row) per new unit. A row that is its own source is embedded."""
    own = {}
    for row, text in enumerate(_texts(units, kind)):
        key = _digest(text)
        yield (row, text, *(old.get(key) or (SELF, own.setdefault(key, row))))


def _chunks(origins):
    chunk, fresh = [], 0
    for item in origins:
        chunk.append(item)
        fresh += item[2:] == (SELF, item[0])
        if len(chunk) == ROWS or fresh == FRESH:
            yield chunk
            chunk, fresh = [], 0
    if chunk:
        yield chunk


def _write(path, mark) -> None:
    part = path.with_suffix('.part')
    part.write_text(json.dumps(mark), encoding='utf-8')
    part.replace(path)


def embed_units(units, reuse, out, embedder, model_dir, types=TYPES, minutes=None) -> dict:
    """Write the vectors of ``types``; stops after the chunk in which ``minutes`` have passed."""
    began, out = time.monotonic(), Path(out)
    meta = _units(units, types)
    stores, identity = _sources(reuse, embedder, model_dir)
    old, marks, worked = _old_rows(reuse), {}, False
    out.mkdir(parents=True, exist_ok=True)
    for kind in types:
        path, mark_path = out / f'vectors-{kind}.npy', out / f'vectors-{kind}.json'
        key = {'units_sha256': meta['units_sha256'][kind], 'model': embedder.model_id, **identity}
        mark = json.loads(mark_path.read_text()) if mark_path.exists() and path.exists() else {}
        if {k: mark.get(k) for k in key} != key:
            mark = {**key, 'done': 0, 'seconds': 0.0, 'reused': 0, 'embedded': 0, 'repeated': 0}
            np.lib.format.open_memmap(path, 'w+', np.float32,
                                      (meta['units'][kind], embedder.dims)).flush()
            _write(mark_path, mark)
        marks[kind] = mark
        store = np.lib.format.open_memmap(path, 'r+')
        for chunk in _chunks(_origins(units, kind, old)):
            if chunk[-1][0] < mark['done']:
                continue
            if minutes is not None and worked and time.monotonic() - began >= 60 * minutes:
                return marks
            start, worked = time.perf_counter(), True
            fresh = [(row, text) for row, text, s, r in chunk if (s, r) == (SELF, row)]
            if fresh:
                store[[row for row, _ in fresh]] = ec.vectors(embedder, [text for _, text in fresh])
            copied = {}
            for row, _, s, r in chunk:
                if (s, r) != (SELF, row):
                    copied.setdefault(s, []).append((row, r))
            for s, pairs in copied.items():
                rows, source = map(list, zip(*pairs))
                store[rows] = (store if s == SELF else stores[s])[source]
            store.flush()
            mark['done'] = chunk[-1][0] + 1
            mark['seconds'] += time.perf_counter() - start
            mark['embedded'] += len(fresh)
            mark['repeated'] += len(copied.get(SELF, ()))
            mark['reused'] += sum(len(p) for s, p in copied.items() if s != SELF)
            _write(mark_path, mark)
            print(kind, mark['done'], mark['embedded'], round(mark['seconds']), flush=True)
        if 'vectors_sha256' not in mark:
            mark['vectors_sha256'] = ec.sha256(path)
            _write(mark_path, mark)
    return marks


def _spaced(rows) -> list[int]:
    """At most ``SAMPLE`` evenly spaced members, first and last included."""
    return [int(rows[i]) for i in np.unique(np.linspace(0, len(rows) - 1, SAMPLE).round().astype(int))] \
        if len(rows) else []


def _check_type(units, kind, out, embedder, stores, old, want, count) -> dict:
    path, mark_path = Path(out) / f'vectors-{kind}.npy', Path(out) / f'vectors-{kind}.json'
    if not (path.exists() and mark_path.exists()):
        return {'passed': False, 'reason': 'no vectors'}
    mark, store = json.loads(mark_path.read_text()), np.load(path, mmap_mode='r')
    if {k: mark.get(k) for k in want} != want or store.shape != (count, embedder.dims) or mark['done'] != count:
        return {'passed': False, 'reason': 'incomplete, or of other units, model or old vectors'}
    origin = np.array([(s, r) for _, _, s, r in _origins(units, kind, old)], np.int64).reshape(-1, 2)
    bad = differing = repeated = 0
    for a in range(0, count, ROWS):
        block = np.asarray(store[a:a + ROWS])
        norms = np.sqrt(np.einsum('ij,ij->i', block, block, dtype=np.float64))
        bad += int((~(np.abs(norms - 1) < 1e-4)).sum())  # true for a zero row and for NaN as well
        for s in range(SELF + 1):
            at = np.flatnonzero(origin[a:a + ROWS, 0] == s)
            same = (block[at] == (store if s == SELF else stores[s])[origin[a + at, 1]]).all(1)
            if s == SELF:
                repeated += int((~same).sum())  # an embedded row is compared with itself
            else:
                differing += int((~same).sum())
    own = origin[:, 1] == np.arange(count)
    samples = {'reused': _spaced(np.flatnonzero(origin[:, 0] != SELF)),
               'embedded': _spaced(np.flatnonzero((origin[:, 0] == SELF) & own))}
    wanted = {row for rows in samples.values() for row in rows}
    texts = {row: text for row, text in enumerate(_texts(units, kind)) if row in wanted}
    result = {'rows': count, 'bad_rows': bad, 'reused_rows_differing': differing,
              'repeated_rows_differing': repeated,
              'hash_matches': ec.sha256(path) == mark.get('vectors_sha256')}
    lowest = 1.0
    for name, rows in samples.items():
        result[f'{name}_sampled'] = len(rows)
        if rows:
            fresh = ec.vectors(embedder, [texts[r] for r in rows]).astype(np.float64)
            stored = np.asarray(store[rows], np.float64)
            scale = np.linalg.norm(fresh, axis=1) * np.linalg.norm(stored, axis=1)
            with np.errstate(invalid='ignore', divide='ignore'):
                cosine = np.nan_to_num((fresh * stored).sum(1) / scale, nan=-1.0)
            result[f'{name}_lowest_cosine'] = float(cosine.min())
            lowest = min(lowest, float(cosine.min()))
    result['passed'] = not (bad or differing or repeated) and result['hash_matches'] and lowest >= FLOOR
    return result


def check(units, reuse, out, embedder, model_dir, types=TYPES) -> dict:
    """Per type: complete, finite unit rows, reused rows equal to their source, samples embedded again."""
    meta = _units(units, types)
    stores, identity = _sources(reuse, embedder, model_dir)
    old = _old_rows(reuse)
    return {t: _check_type(units, t, out, embedder, stores, old, {
        'units_sha256': meta['units_sha256'][t], 'model': embedder.model_id, **identity}, meta['units'][t])
        for t in types}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=('embed', 'check'))
    for name in ('--units', '--reuse', '--out', '--model-dir'):
        ap.add_argument(name, type=Path, required=True)
    ap.add_argument('--types', nargs='+', choices=TYPES, default=TYPES)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--minutes', type=float, help='embed: stop after the chunk in which this time has passed')
    args = ap.parse_args(argv)
    os.environ.setdefault('RAYON_NUM_THREADS', str(args.threads))  # the tokenizer's own threads
    model = ec.bge_m3(args.model_dir, args.threads)
    common = (args.units, args.reuse, args.out, model, args.model_dir, args.types)
    if args.cmd == 'check':
        result = check(*common)
        print(json.dumps(result, indent=1))
        return 0 if all(r['passed'] for r in result.values()) else 1
    marks = embed_units(*common, minutes=args.minutes)
    print(json.dumps({t: {k: m[k] for k in ('done', 'reused', 'embedded', 'repeated', 'seconds')}
                      for t, m in marks.items()}, indent=1))
    return 0 if all('vectors_sha256' in marks.get(t, ()) for t in args.types) else 3


if __name__ == '__main__':
    raise SystemExit(main())
