"""SV-02 live embedding service handler tests.

Offline unit and loopback HTTP integration tests run with HashEmbedder and a
temporary LMDB VectorStore (zero network calls, invariant I9).
RealEmbeddingServiceTests runs against EMBED_WRITE_MODEL_DIR when model.onnx
and tokenizer.json exist.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
import subprocess
import sys
import tempfile
import unittest

from service.candidates import CANDIDATES, OnnxEmbedder, WarmStartResult
from service.client import AnalysisClient
from service.contract import node_hash
from service.debug_panel import LatencyTracker, snapshot_cache
from service.embed_handler import (
    LATENCY_OPERATION,
    EmbeddingHandlerError,
    EmbeddingServiceHandler,
    create_embedding_service,
)
from service.embedder import HashEmbedder
from service.network_guard import NetworkGuardError
from service.segcache import CacheStats
from service.vector_store import PutManyResult, VectorKey, VectorStore
from service.vectors import Level, LevelVector


MODEL_DIR = os.environ.get('EMBED_WRITE_MODEL_DIR', '')
HAVE_MODEL = (
    bool(MODEL_DIR)
    and os.path.isfile(os.path.join(MODEL_DIR, 'model.onnx'))
    and os.path.isfile(os.path.join(MODEL_DIR, 'tokenizer.json'))
)


class _CountingEmbedder:
    """Wraps HashEmbedder to count backend embed() calls and texts."""

    def __init__(self, inner: HashEmbedder | None = None):
        self._inner = inner or HashEmbedder(dims=16)
        self.model_id = self._inner.model_id
        self.model_version = self._inner.model_version
        self.dims = self._inner.dims
        self.calls: list[tuple[list[str], Level]] = []

    def embed(self, texts, level: Level) -> list[LevelVector]:
        batch = list(texts)
        self.calls.append((batch, level))
        return self._inner.embed(batch, level)


class _WarmStartEmbedder(_CountingEmbedder):
    """Fake embedder exposing warm_start() returning a WarmStartResult."""

    def __init__(self):
        super().__init__()
        self.warm_calls: list[tuple[str, Level]] = []

    def warm_start(self, sample_text: str = 'Warm start probe.', *, level: Level = Level.SENTENCE):
        self.warm_calls.append((sample_text, level))
        return WarmStartResult(
            model_id=self.model_id,
            model_version=self.model_version,
            device_requested='cpu',
            active_providers=('CPUExecutionProvider',),
            fell_back_to_cpu=False,
            fallback_reason=None,
            load_ms=1.2,
            warmup_ms=0.5,
            already_warm=False,
        )


class _SpyBatchStore:
    """Wraps VectorStore and records get/get_many/put/put_many invocations."""

    def __init__(self, inner: VectorStore):
        self._inner = inner
        self.get_calls: list[VectorKey] = []
        self.get_many_calls: list[list[VectorKey]] = []
        self.put_calls: list[tuple[VectorKey, LevelVector]] = []
        self.put_many_calls: list[tuple[list[tuple[VectorKey, LevelVector]], bool]] = []

    def __len__(self) -> int:
        return len(self._inner)

    def get(self, key: VectorKey):
        self.get_calls.append(key)
        return self._inner.get(key)

    def get_many(self, keys):
        key_list = list(keys)
        self.get_many_calls.append(key_list)
        return self._inner.get_many(key_list)

    def put(self, key: VectorKey, vector: LevelVector) -> None:
        self.put_calls.append((key, vector))
        self._inner.put(key, vector)

    def put_many(self, items, *, skip_existing: bool = False, chunk_size: int = 512) -> PutManyResult:
        entry_list = list(items)
        self.put_many_calls.append((entry_list, skip_existing))
        return self._inner.put_many(entry_list, skip_existing=skip_existing, chunk_size=chunk_size)


class _MinimalStore:
    """Minimal store exposing only get and put (no get_many, put_many, or __len__)."""

    def __init__(self):
        self._data: dict[VectorKey, LevelVector] = {}
        self.get_count = 0
        self.put_count = 0

    def get(self, key: VectorKey):
        self.get_count += 1
        return self._data.get(key)

    def put(self, key: VectorKey, vector: LevelVector) -> None:
        self.put_count += 1
        self._data[key] = vector


class EmbeddingHandlerUnitTests(unittest.TestCase):
    def test_validation_errors(self):
        embedder = HashEmbedder(dims=8)
        with self.assertRaises(EmbeddingHandlerError):
            EmbeddingServiceHandler(embedder, level='block')  # type: ignore[arg-type]
        with self.assertRaises(EmbeddingHandlerError):
            EmbeddingServiceHandler(embedder, batch_size=0)
        with self.assertRaises(EmbeddingHandlerError):
            EmbeddingServiceHandler(embedder, batch_size=-4)
        with self.assertRaises(EmbeddingHandlerError):
            EmbeddingServiceHandler(embedder, batch_size=True)
        with self.assertRaises(EmbeddingHandlerError):
            EmbeddingServiceHandler(embedder, batch_size=False)
        with self.assertRaises(EmbeddingHandlerError):
            EmbeddingServiceHandler(embedder, batch_size=1.5)  # type: ignore[arg-type]
        with self.assertRaises(EmbeddingHandlerError):
            EmbeddingServiceHandler(object())
        with self.assertRaises(EmbeddingHandlerError):
            EmbeddingServiceHandler(embedder, store=object())
        with self.assertRaises(EmbeddingHandlerError):
            EmbeddingServiceHandler(embedder, latency_tracker=object())
        with self.assertRaises(EmbeddingHandlerError):
            EmbeddingServiceHandler(embedder, latency_operation='   ')

        handler = EmbeddingServiceHandler(embedder)
        with self.assertRaises(EmbeddingHandlerError):
            handler('not-a-sequence')  # type: ignore[arg-type]
        with self.assertRaises(EmbeddingHandlerError):
            handler([{'id': 'n1', 'text': 123}])  # type: ignore[list-item]
        with self.assertRaises(EmbeddingHandlerError):
            handler([{'id': 'n1', 'text': 'hello', 'hash': 'deadbeef'}])
        with self.assertRaises(EmbeddingHandlerError):
            handler([{'id': 'n1', 'text': 'hello', 'level': 'invalid-level'}])
        with self.assertRaises(EmbeddingHandlerError):
            handler.warm_start('   ')
        with self.assertRaises(EmbeddingHandlerError):
            handler.warm_start('probe', level='block')  # type: ignore[arg-type]

    def test_order_preservation_cache_hits_and_debug_panel_snapshot(self):
        embedder = _CountingEmbedder(HashEmbedder(dims=16))
        with tempfile.TemporaryDirectory() as tmpdir, VectorStore(tmpdir) as store:
            handler = EmbeddingServiceHandler(embedder, store=store, level=Level.BLOCK)
            items = [
                {'id': 'p1', 'text': 'First paragraph.'},
                {'id': 'p2', 'text': 'Second paragraph.'},
                {'id': 'p3', 'text': 'Third paragraph.'},
            ]

            first = handler(items)
            self.assertEqual(len(first), 3)
            self.assertEqual(len(embedder.calls), 1)
            self.assertEqual(
                embedder.calls[0][0],
                ['First paragraph.', 'Second paragraph.', 'Third paragraph.'],
            )
            self.assertEqual(embedder.calls[0][1], Level.BLOCK)

            for item, out in zip(items, first):
                self.assertEqual(out['model_id'], embedder.model_id)
                self.assertEqual(out['model_version'], embedder.model_version)
                self.assertEqual(out['level'], Level.BLOCK.value)
                self.assertEqual(out['dims'], 16)
                self.assertEqual(out['content_hash'], node_hash(item['text']))
                self.assertFalse(out['cached'])
                self.assertIsInstance(out['vector'], list)
                self.assertEqual(len(out['vector']), 16)
                self.assertNotIn('score', out)
                self.assertNotIn('aggregate_score', out)

            stats_after_first = handler.stats
            self.assertIsInstance(stats_after_first, CacheStats)
            self.assertEqual(stats_after_first.hits, 0)
            self.assertEqual(stats_after_first.misses, 3)
            self.assertEqual(stats_after_first.size, 3)

            # Second call in reversed order: all cache hits, zero backend embed calls.
            reversed_items = list(reversed(items))
            second = handler(reversed_items)
            self.assertEqual(len(embedder.calls), 1)
            self.assertEqual([o['content_hash'] for o in second], [node_hash(i['text']) for i in reversed_items])
            for out, orig in zip(second, reversed(first)):
                self.assertTrue(out['cached'])
                self.assertEqual(out['vector'], orig['vector'])

            stats_after_second = handler.stats
            self.assertEqual(stats_after_second.hits, 3)
            self.assertEqual(stats_after_second.misses, 3)
            self.assertEqual(stats_after_second.size, 3)

            # Compatible with service.debug_panel.snapshot_cache directly.
            snap = snapshot_cache('embeddings', handler.stats)
            self.assertEqual(snap.name, 'embeddings')
            self.assertEqual(snap.hits, 3)
            self.assertEqual(snap.misses, 3)
            self.assertEqual(snap.size, 3)
            self.assertEqual(snap.lookups, 6)
            self.assertAlmostEqual(snap.hit_rate, 0.5)

    def test_in_batch_deduplication_and_per_item_level(self):
        embedder = _CountingEmbedder(HashEmbedder(dims=12))
        with tempfile.TemporaryDirectory() as tmpdir, VectorStore(tmpdir) as store:
            handler = EmbeddingServiceHandler(embedder, store=store, level=Level.BLOCK)
            items = [
                {'id': 'a', 'text': 'Repeated text.'},
                {'id': 'b', 'text': 'Unique text.'},
                {'id': 'c', 'text': 'Repeated text.'},
            ]
            out = handler(items)
            self.assertEqual(len(embedder.calls), 1)
            self.assertEqual(embedder.calls[0][0], ['Repeated text.', 'Unique text.'])
            self.assertEqual(len(out), 3)
            self.assertEqual(out[0]['vector'], out[2]['vector'])
            self.assertNotEqual(out[0]['vector'], out[1]['vector'])
            self.assertFalse(out[0]['cached'])
            self.assertFalse(out[2]['cached'])

            # Optional explicit level separates levels cleanly (invariant I2).
            sent_out = handler([{'id': 's1', 'text': 'Repeated text.', 'level': 'sentence'}])
            self.assertEqual(len(embedder.calls), 2)
            self.assertEqual(embedder.calls[1], (['Repeated text.'], Level.SENTENCE))
            self.assertEqual(sent_out[0]['level'], Level.SENTENCE.value)
            self.assertFalse(sent_out[0]['cached'])

    def test_warm_start_delegation_and_fallback(self):
        warm_embedder = _WarmStartEmbedder()
        handler_warm = EmbeddingServiceHandler(warm_embedder, level=Level.BLOCK)
        res = handler_warm.warm_start('Probe text.')
        self.assertIsInstance(res, WarmStartResult)
        self.assertEqual(warm_embedder.warm_calls, [('Probe text.', Level.BLOCK)])
        self.assertEqual(warm_embedder.calls, [])

        res_sent = handler_warm.warm_start('Sentence probe.', level=Level.SENTENCE)
        self.assertIsInstance(res_sent, WarmStartResult)
        self.assertEqual(warm_embedder.warm_calls[-1], ('Sentence probe.', Level.SENTENCE))

        # Fallback on HashEmbedder (no warm_start method) runs one embed() call and returns None.
        plain = _CountingEmbedder(HashEmbedder(dims=8))
        handler_plain = EmbeddingServiceHandler(plain, level=Level.BLOCK)
        fallback_res = handler_plain.warm_start('Fallback probe.')
        self.assertIsNone(fallback_res)
        self.assertEqual(plain.calls, [(['Fallback probe.'], Level.BLOCK)])

    def test_latency_tracker_integration(self):
        tracker = LatencyTracker(window_size=16)
        handler = EmbeddingServiceHandler(HashEmbedder(dims=8), latency_tracker=tracker)
        self.assertIsNone(tracker.summary(LATENCY_OPERATION))

        handler([{'id': 'n1', 'text': 'Alpha.'}])
        s1 = tracker.summary(LATENCY_OPERATION)
        self.assertIsNotNone(s1)
        self.assertEqual(s1.count, 1)
        self.assertEqual(s1.total_recorded, 1)

        handler([{'id': 'n2', 'text': 'Beta.'}, {'id': 'n3', 'text': 'Gamma.'}])
        s2 = tracker.summary(LATENCY_OPERATION)
        self.assertIsNotNone(s2)
        self.assertEqual(s2.count, 2)
        self.assertEqual(s2.total_recorded, 2)

        # Empty batch also records latency cleanly without calling backend.
        self.assertEqual(handler([]), [])
        s3 = tracker.summary(LATENCY_OPERATION)
        self.assertIsNotNone(s3)
        self.assertEqual(s3.count, 3)

    def test_loopback_http_service_caching_and_concurrency(self):
        embedder = _CountingEmbedder(HashEmbedder(dims=16))
        tracker = LatencyTracker(window_size=64)
        with tempfile.TemporaryDirectory() as tmpdir, VectorStore(tmpdir) as store:
            svc, handler = create_embedding_service(
                embedder,
                store=store,
                level=Level.BLOCK,
                latency_tracker=tracker,
                warm_start=True,
            )
            # warm_start ran once before serving.
            self.assertEqual(len(embedder.calls), 1)
            with svc:
                host, port = svc.address
                base_url = f'http://{host}:{port}'
                with AnalysisClient(base_url) as client:
                    doc = {'p1': 'First block.', 'p2': 'Second block.'}
                    r1 = client.analyze(doc, {})
                    self.assertEqual(set(r1.keys()), {'p1', 'p2'})
                    self.assertFalse(r1['p1']['cached'])
                    self.assertFalse(r1['p2']['cached'])
                    self.assertEqual(len(r1['p1']['vector']), 16)

                    # Repeated text under a new node id hits the VectorStore cache.
                    r2 = client.analyze({'p3': 'First block.'}, {})
                    self.assertTrue(r2['p3']['cached'])
                    self.assertEqual(r2['p3']['vector'], r1['p1']['vector'])
                    self.assertGreaterEqual(handler.stats.hits, 1)

                    # Concurrent requests from multiple threads succeed cleanly.
                    def _worker(idx: int):
                        with AnalysisClient(base_url) as c:
                            text = f'Shared block {idx % 4}.'
                            return idx, text, c.analyze({f'n{idx}': text}, {})

                    with ThreadPoolExecutor(max_workers=6) as pool:
                        futures = [pool.submit(_worker, i) for i in range(24)]
                        outputs = [f.result() for f in futures]

                    by_text: dict[str, list[float]] = {}
                    for idx, text, res in outputs:
                        item = res[f'n{idx}']
                        self.assertEqual(item['content_hash'], node_hash(text))
                        self.assertEqual(len(item['vector']), 16)
                        if text in by_text:
                            self.assertEqual(item['vector'], by_text[text])
                        else:
                            by_text[text] = item['vector']

                summary = tracker.summary(LATENCY_OPERATION)
                self.assertIsNotNone(summary)
                self.assertGreaterEqual(summary.total_recorded, 26)

    def test_offline_invariant_refuses_non_loopback_and_guards_sockets(self):
        with self.assertRaises(NetworkGuardError):
            create_embedding_service(HashEmbedder(dims=8), host='0.0.0.0')
        with self.assertRaises(NetworkGuardError):
            create_embedding_service(HashEmbedder(dims=8), host='example.com')

        # While the service runs, guard_sockets blocks outbound non-loopback connects.
        import socket

        svc, _ = create_embedding_service(HashEmbedder(dims=8))
        with svc:
            with self.assertRaises(NetworkGuardError):
                socket.create_connection(('93.184.216.34', 80), timeout=0.1)

    def test_import_remains_stdlib_only(self):
        code = (
            'import sys, service.embed_handler; '
            'bad = [m for m in ("onnxruntime", "tokenizers", "numpy", "lmdb") if m in sys.modules]; '
            'sys.exit(len(bad))'
        )
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.assertEqual(subprocess.run([sys.executable, '-c', code], cwd=root).returncode, 0)

    def test_batched_get_many_and_put_many_called_once_per_batch(self):
        embedder = _CountingEmbedder(HashEmbedder(dims=16))
        with tempfile.TemporaryDirectory() as tmpdir, VectorStore(tmpdir) as raw_store:
            spy = _SpyBatchStore(raw_store)
            handler = EmbeddingServiceHandler(embedder, store=spy, level=Level.BLOCK)

            items = [
                {'id': 'b1', 'text': 'Shared text.'},
                {'id': 'b2', 'text': 'Unique block.'},
                {'id': 'b3', 'text': 'Shared text.'},
                {'id': 's1', 'text': 'Shared text.', 'level': 'sentence'},
                {'id': 's2', 'text': 'Sentence two.', 'level': 'sentence'},
                {'id': 's3', 'text': 'Shared text.', 'level': 'sentence'},
            ]
            first = handler(items)
            self.assertEqual(len(first), 6)
            # Single batched read and single batched write (never per-key get/put).
            self.assertEqual(len(spy.get_calls), 0)
            self.assertEqual(len(spy.put_calls), 0)
            self.assertEqual(len(spy.get_many_calls), 1)
            self.assertEqual(len(spy.put_many_calls), 1)

            # Unique keys in first-seen order (4 unique (level, hash) pairs).
            queried_keys = spy.get_many_calls[0]
            self.assertEqual(len(queried_keys), 4)
            self.assertEqual(
                [(k.level, k.content_hash) for k in queried_keys],
                [
                    (Level.BLOCK, node_hash('Shared text.')),
                    (Level.BLOCK, node_hash('Unique block.')),
                    (Level.SENTENCE, node_hash('Shared text.')),
                    (Level.SENTENCE, node_hash('Sentence two.')),
                ],
            )
            written_entries, skip_existing_flag = spy.put_many_calls[0]
            self.assertTrue(skip_existing_flag)
            self.assertEqual(len(written_entries), 4)

            # Within-batch duplicate miss/cached semantics preserved.
            self.assertFalse(first[0]['cached'])
            self.assertFalse(first[2]['cached'])
            self.assertEqual(first[0]['vector'], first[2]['vector'])
            self.assertEqual(first[3]['vector'], first[5]['vector'])
            self.assertEqual(handler.stats.hits, 0)
            self.assertEqual(handler.stats.misses, 6)
            self.assertEqual(handler.stats.size, 4)
            self.assertEqual(handler.stats.evictions, 0)

            # Second call with same items: 1 get_many call, 0 put_many calls, all hits.
            second = handler(items)
            self.assertEqual(len(spy.get_many_calls), 2)
            self.assertEqual(len(spy.put_many_calls), 1)
            self.assertEqual(len(spy.get_calls), 0)
            self.assertEqual(len(spy.put_calls), 0)
            self.assertTrue(all(o['cached'] for o in second))
            self.assertEqual(
                [o['vector'] for o in second],
                [o['vector'] for o in first],
            )
            self.assertEqual(handler.stats.hits, 6)
            self.assertEqual(handler.stats.misses, 6)

    def test_minimal_store_fallback_without_batch_methods(self):
        embedder = _CountingEmbedder(HashEmbedder(dims=12))
        store = _MinimalStore()
        handler = EmbeddingServiceHandler(embedder, store=store, level=Level.BLOCK)

        items = [
            {'id': 'a', 'text': 'Alpha.'},
            {'id': 'b', 'text': 'Beta.'},
            {'id': 'c', 'text': 'Alpha.'},
            {'id': 'd', 'text': 'Alpha.', 'level': 'sentence'},
        ]
        first = handler(items)
        self.assertEqual(len(first), 4)
        # 3 unique (level, hash) keys queried and persisted via per-key get/put.
        self.assertEqual(store.get_count, 3)
        self.assertEqual(store.put_count, 3)
        self.assertEqual(handler.stats.hits, 0)
        self.assertEqual(handler.stats.misses, 4)
        self.assertEqual(handler.stats.size, 0)
        self.assertEqual(handler.stats.evictions, 0)

        second = handler(items)
        self.assertEqual(store.get_count, 6)
        self.assertEqual(store.put_count, 3)
        self.assertTrue(all(o['cached'] for o in second))
        self.assertEqual([o['vector'] for o in second], [o['vector'] for o in first])
        self.assertEqual(handler.stats.hits, 4)
        self.assertEqual(handler.stats.misses, 4)
        self.assertEqual(handler.stats.evictions, 0)

    def test_size_capped_vector_store_exact_eviction_accounting(self):
        embedder = HashEmbedder(dims=16)
        # Measure exact encoded byte size of one entry so max_bytes holds exactly 2 entries.
        with tempfile.TemporaryDirectory() as probe_dir, VectorStore(probe_dir) as probe_store:
            probe_handler = EmbeddingServiceHandler(embedder, store=probe_store, level=Level.BLOCK)
            probe_handler([{'id': 'p0', 'text': 'Probe entry 0.'}])
            one_entry_bytes = probe_store.size_bytes()

        cap_bytes = one_entry_bytes * 2
        with tempfile.TemporaryDirectory() as tmpdir, VectorStore(tmpdir, max_bytes=cap_bytes) as store:
            handler = EmbeddingServiceHandler(embedder, store=store, level=Level.BLOCK)

            # Batch 1: insert 2 entries -> fits cap exactly, 0 evictions.
            size_before_1 = len(store)
            handler([
                {'id': 'n1', 'text': 'Entry one.'},
                {'id': 'n2', 'text': 'Entry two.'},
            ])
            size_after_1 = len(store)
            expected_evictions = max(0, size_before_1 + 2 - size_after_1)
            self.assertEqual(size_after_1, 2)
            self.assertEqual(expected_evictions, 0)
            self.assertEqual(handler.stats.evictions, 0)

            # Batch 2: insert 3 new entries -> store holds 2, so 3 entries evicted.
            size_before_2 = len(store)
            handler([
                {'id': 'n3', 'text': 'Entry three.'},
                {'id': 'n4', 'text': 'Entry four.'},
                {'id': 'n5', 'text': 'Entry five.'},
            ])
            size_after_2 = len(store)
            expected_evictions += max(0, size_before_2 + 3 - size_after_2)
            self.assertEqual(size_after_2, 2)
            self.assertEqual(expected_evictions, 3)
            self.assertGreater(handler.stats.evictions, 0)
            self.assertEqual(handler.stats.evictions, expected_evictions)

            # Batch 3: 1 cache hit + 2 new entries -> 2 more evictions (total 5).
            size_before_3 = len(store)
            handler([
                {'id': 'n5_hit', 'text': 'Entry five.'},
                {'id': 'n6', 'text': 'Entry six.'},
                {'id': 'n7', 'text': 'Entry seven.'},
            ])
            size_after_3 = len(store)
            expected_evictions += max(0, size_before_3 + 2 - size_after_3)
            self.assertEqual(size_after_3, 2)
            self.assertEqual(expected_evictions, 5)
            self.assertEqual(handler.stats.evictions, expected_evictions)
            self.assertEqual(snapshot_cache('embeddings', handler.stats).evictions, expected_evictions)

    def test_put_many_skip_existing_prevents_append_only_drift_error(self):
        base_embedder = HashEmbedder(dims=8)

        with tempfile.TemporaryDirectory() as tmpdir, VectorStore(tmpdir) as store:
            text_existing = 'Drifting pre-existing text.'
            text_fresh = 'Brand new text.'
            existing_vk = VectorKey(
                model_id=base_embedder.model_id,
                model_version=base_embedder.model_version,
                level=Level.BLOCK,
                content_hash=node_hash(text_existing),
                dims=base_embedder.dims,
            )
            # Slightly drifted vector written concurrently between read and write.
            drifted_vec = LevelVector(
                Level.BLOCK,
                tuple(v + 1e-3 for v in base_embedder.embed([text_existing], Level.BLOCK)[0].values),
            )

            class _ConcurrentWriterEmbedder:
                model_id = base_embedder.model_id
                model_version = base_embedder.model_version
                dims = base_embedder.dims

                def embed(self, texts, level: Level) -> list[LevelVector]:
                    # Simulate another writer committing a drifted bf16 vector before put_many.
                    store.put(existing_vk, drifted_vec)
                    return base_embedder.embed(texts, level)

            handler = EmbeddingServiceHandler(_ConcurrentWriterEmbedder(), store=store, level=Level.BLOCK)
            # Must not raise AppendOnlyError; skip_existing=True preserves the stored vector.
            out = handler([
                {'id': 'e1', 'text': text_existing},
                {'id': 'e2', 'text': text_fresh},
            ])
            self.assertEqual(len(out), 2)
            self.assertEqual(len(store), 2)
            # Stored vector for text_existing remains the first-written drifted_vec.
            self.assertEqual(store.get(existing_vk), drifted_vec)
            # Eviction accounting uses PutManyResult.inserted (1), not len(entries) (2).
            self.assertEqual(handler.stats.evictions, 0)


@unittest.skipUnless(
    HAVE_MODEL,
    'EMBED_WRITE_MODEL_DIR does not hold model.onnx and tokenizer.json',
)
class RealEmbeddingServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bge = {c.model_id: c for c in CANDIDATES}['BAAI/bge-m3']

    def test_real_bge_m3_loopback_service_and_cache(self):
        embedder = OnnxEmbedder(
            self.bge,
            MODEL_DIR,
            device='cpu',
            intra_op_num_threads=2,
        )
        tracker = LatencyTracker(window_size=16)
        with tempfile.TemporaryDirectory() as tmpdir, VectorStore(tmpdir) as store:
            svc, handler = create_embedding_service(
                embedder,
                store=store,
                level=Level.BLOCK,
                latency_tracker=tracker,
                warm_start=True,
            )
            self.assertTrue(embedder.is_warm)
            with svc:
                host, port = svc.address
                base_url = f'http://{host}:{port}'
                with AnalysisClient(base_url, timeout=60) as client:
                    text = 'Local BGE-M3 embedding service loopback verification paragraph.'
                    first = client.analyze({'b1': text}, {})
                    out1 = first['b1']
                    self.assertFalse(out1['cached'])
                    self.assertEqual(out1['model_id'], 'BAAI/bge-m3')
                    self.assertEqual(out1['level'], Level.BLOCK.value)
                    self.assertEqual(out1['dims'], 1024)
                    self.assertEqual(out1['content_hash'], node_hash(text))
                    self.assertEqual(len(out1['vector']), 1024)
                    norm = math.sqrt(math.fsum(x * x for x in out1['vector']))
                    self.assertAlmostEqual(norm, 1.0, places=5)

                    # Second call with identical text returns cached byte-identical vector.
                    second = client.analyze({'b2': text}, {})
                    out2 = second['b2']
                    self.assertTrue(out2['cached'])
                    self.assertEqual(out2['vector'], out1['vector'])
                    self.assertGreaterEqual(handler.stats.hits, 1)

            summary = tracker.summary(LATENCY_OPERATION)
            self.assertIsNotNone(summary)
            self.assertEqual(summary.count, 2)


if __name__ == '__main__':
    unittest.main()
