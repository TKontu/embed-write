"""EP-01 pilot corpus side: build unit files and embed them to disk (private output only).

Callers: ``python -m experiments.epistemic_corpus units|throughput|embed``. Reads the body frame and
the converted documents, writes ``units-<type>.jsonl``, ``units.json`` and ``vectors-<type>.npy``
under ``--out``. Nothing here knows a dimension, a marker or a direction.

Memory: ``units`` holds one document at a time; ``embed`` holds at most ``CHUNK`` unit texts (sorted
by length to cut padding) and ``BATCH`` vectors, and writes each batch to a memory-mapped file. It
resumes after the last finished chunk.
"""
from __future__ import annotations

import argparse
import hashlib
from itertools import groupby, islice
import json
from pathlib import Path
import time

import numpy as np

from experiments import epistemic_units as eu
from service.candidates import CANDIDATES, OnnxEmbedder
from service.embedder import embed
from service.vectors import Level

CHUNK, BATCH, THREADS = 2048, 32, 6  # two embed processes (--types) use 12 threads
SAMPLE_SEED = 312


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path):
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            yield json.loads(line)


def build_units(frame, converted, out, clause_share: float = 1.0) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = {t: (out / f'units-{t}.jsonl').open('w', encoding='utf-8') for t in eu.TYPES}
    counts, docs, sentences, sampled = dict.fromkeys(eu.TYPES, 0), [], 0, 0
    try:
        for doc_id, rows in groupby(read_jsonl(frame), key=lambda r: r['doc_id']):
            if doc_id in docs:
                raise ValueError('frame documents are not contiguous')
            rows = list(rows)
            index = eu.source_index(doc_id, (Path(converted) / doc_id).read_text(encoding='utf-8'))
            chosen = (set(range(len(rows))) if clause_share >= 1 else
                      eu.clause_sample(doc_id, len(rows), clause_share, SAMPLE_SEED))
            sampled += len(chosen)
            for u in eu.document_units(rows, index, chosen):
                u['doc'] = len(docs)
                files[u['type']].write(json.dumps(u, ensure_ascii=False) + '\n')
                counts[u['type']] += 1
            docs.append(doc_id)
            sentences += len(rows)
    finally:
        for fh in files.values():
            fh.close()
    meta = {'documents': len(docs), 'sentences': sentences, 'units': counts,
            'clause_sample': {'share': clause_share, 'seed': SAMPLE_SEED, 'sentences': sampled},
            'frame_sha256': sha256(frame), 'units_code_sha256': sha256(eu.__file__),
            'units_sha256': {t: sha256(out / f'units-{t}.jsonl') for t in eu.TYPES}}
    (out / 'units.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
    return meta


class _ClsSession:
    """onnxruntime session limited to ``threads``; returns the [CLS] position only.

    BGE-M3 pools [CLS], so dropping the other positions here changes no vector; it spares
    OnnxEmbedder from turning every token vector into Python floats."""

    def __init__(self, model_dir, threads):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
        # the host is shared: spinning threads burn cores without speeding this up
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        self._session = ort.InferenceSession(str(Path(model_dir) / 'model.onnx'), options,
                                             providers=['CPUExecutionProvider'])

    def run(self, names, feeds):
        arrays = {k: np.asarray(v, dtype=np.int64) for k, v in feeds.items()}
        return [self._session.run(names, arrays)[0][:, :1, :]]


def bge_m3(model_dir, threads: int = THREADS) -> OnnxEmbedder:
    candidate = {c.model_id: c for c in CANDIDATES}['BAAI/bge-m3']
    return OnnxEmbedder(candidate, model_dir, session=_ClsSession(model_dir, threads))


def vectors(embedder, texts) -> np.ndarray:
    """Vectors of a bounded list of texts, in input order, embedded shortest first."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = np.empty((len(texts), embedder.dims), np.float32)
    for start in range(0, len(order), BATCH):
        take = order[start:start + BATCH]
        got = embed(embedder, [texts[i] for i in take], Level.SENTENCE, batch_size=BATCH)
        out[take] = [v.values for v in got]
    return out


def throughput(out, embedder, n: int = 500) -> dict:
    """Seconds per unit type from evenly spaced units, n in total, scaled to all units."""
    counts = json.loads((Path(out) / 'units.json').read_text())['units']
    embedder.embed(['Warm up.'], Level.SENTENCE)
    result, each = {}, n // len(eu.TYPES)
    for kind in eu.TYPES:
        step = max(1, counts[kind] // each)
        texts = [u['text'] for u in islice(read_jsonl(Path(out) / f'units-{kind}.jsonl'),
                                           0, step * each, step)]
        wall, cpu = time.perf_counter(), time.process_time()
        vectors(embedder, texts)
        wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
        scale = counts[kind] / len(texts)
        result[kind] = {'measured': len(texts), 'units': counts[kind],
                        'projected_wall_hours': wall * scale / 3600,
                        'projected_core_hours': cpu * scale / 3600}
    result['total_wall_hours'] = sum(result[k]['projected_wall_hours'] for k in eu.TYPES)
    result['total_core_hours'] = sum(result[k]['projected_core_hours'] for k in eu.TYPES)
    (Path(out) / 'throughput.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    return result


def embed_units(out, embedder, types=eu.TYPES) -> dict:
    out = Path(out)
    meta = json.loads((out / 'units.json').read_text())
    times = {}
    for kind in types:
        path, mark = out / f'vectors-{kind}.npy', out / f'vectors-{kind}.json'
        key = {'units_sha256': meta['units_sha256'][kind], 'model': embedder.model_id}
        state = json.loads(mark.read_text()) if mark.exists() and path.exists() else {}
        if {k: state.get(k) for k in key} != key:
            state = {**key, 'done': 0, 'seconds': 0.0}
            np.lib.format.open_memmap(path, 'w+', np.float32,
                                      (meta['units'][kind], embedder.dims)).flush()
        store = np.lib.format.open_memmap(path, 'r+')
        rows = islice(read_jsonl(out / f'units-{kind}.jsonl'), state['done'], None)
        while texts := [u['text'] for u in islice(rows, CHUNK)]:
            began = time.perf_counter()
            store[state['done']:state['done'] + len(texts)] = vectors(embedder, texts)
            store.flush()
            state['done'] += len(texts)
            state['seconds'] += time.perf_counter() - began
            mark.write_text(json.dumps(state), encoding='utf-8')
            print(kind, state['done'], round(state['seconds']), flush=True)
        times[kind] = state['seconds']
    return times


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('cmd', choices=('units', 'throughput', 'embed'))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--frame', type=Path)
    ap.add_argument('--converted', type=Path)
    ap.add_argument('--model-dir', type=Path)
    ap.add_argument('--clause-share', type=float, default=1.0,
                    help='units: share of 10-sentence blocks per document that yield clauses')
    ap.add_argument('--types', nargs='+', choices=eu.TYPES, default=eu.TYPES, help='embed only these')
    args = ap.parse_args(argv)
    if args.cmd == 'units':
        if not (args.frame and args.converted):
            ap.error('units needs --frame and --converted')
        result = build_units(args.frame, args.converted, args.out, args.clause_share)
        result = {k: result[k] for k in ('documents', 'sentences', 'units', 'clause_sample')}
    else:
        if not args.model_dir:
            ap.error(f'{args.cmd} needs --model-dir')
        model = bge_m3(args.model_dir)
        result = (throughput(args.out, model) if args.cmd == 'throughput'
                  else embed_units(args.out, model, args.types))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
