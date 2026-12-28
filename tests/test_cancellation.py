"""SV-04 interleaved edits over real loopback HTTP, without timing sleeps."""

import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

from service.client import AnalysisClient
from service.contract import node_hash
from service.server import AnalysisService


class CancellationTest(unittest.TestCase):
    def setUp(self):
        self.started = threading.Event()
        self.release = threading.Event()

        def handler(items):
            if any(item['text'] == 'old' for item in items):
                self.started.set()
                if not self.release.wait(5):
                    raise RuntimeError('test handler release timed out')
            return [item['text'].upper() for item in items]

        self.service = AnalysisService(handler).start()
        host, port = self.service.address
        self.client = AnalysisClient(f'http://{host}:{port}', timeout=5)
        self.addCleanup(self.service.stop)
        self.addCleanup(lambda: getattr(self.client, 'close', lambda: None)())
        self.addCleanup(self.release.set)

    def test_sync_edit_drops_stale_node_but_preserves_other_results(self):
        with ThreadPoolExecutor(max_workers=1) as executor:
            old = executor.submit(self.client.analyze, {'a': 'old', 'b': 'stable'}, {})
            try:
                self.assertTrue(self.started.wait(3))
                self.assertEqual(self.client.analyze({'a': 'new'}, {}), {'a': 'NEW'})
            finally:
                self.release.set()
            self.assertEqual(old.result(3), {'b': 'STABLE'})

    def test_new_submit_supersedes_even_identical_text(self):
        self.assertTrue(callable(getattr(self.client, 'submit', None)))
        old = self.client.submit({'a': 'old'}, {})
        self.assertTrue(self.started.wait(3))
        new = self.client.submit({'a': 'old'}, {})
        self.release.set()
        self.assertEqual(old.result(3), {})
        self.assertEqual(new.result(3), {'a': 'OLD'})

    def test_clean_edit_invalidates_pending_result_without_http(self):
        self.assertTrue(callable(getattr(self.client, 'submit', None)))
        old = self.client.submit({'a': 'old', 'b': 'stable'}, {})
        self.assertTrue(self.started.wait(3))
        self.assertEqual(self.client.analyze({'a': 'cached'}, {'a': node_hash('cached')}), {})
        self.release.set()
        self.assertEqual(old.result(3), {'b': 'STABLE'})

    def test_unchanged_results_and_close_joins_workers(self):
        self.assertTrue(callable(getattr(self.client, 'submit', None)))
        before = set(threading.enumerate())
        self.assertEqual(self.client.submit({'a': 'stable'}, {}).result(3), {'a': 'STABLE'})
        workers = set(threading.enumerate()) - before
        self.client.close()
        self.assertFalse(any(t.is_alive() for t in workers if t.name.startswith('analysis-client')))
        with self.assertRaises(RuntimeError):
            self.client.submit({'a': 'closed'}, {})

    def test_queued_superseded_request_is_cancelled(self):
        # Occupy both workers before queuing the node that will be superseded.
        second_started = threading.Event()
        original = self.service._handler

        def handler(items):
            if items[0]['id'] == 'block2':
                second_started.set()
            return original(items)

        self.service._handler = handler
        first = self.client.submit({'block1': 'old'}, {})
        second = self.client.submit({'block2': 'old'}, {})
        self.assertTrue(self.started.wait(3))
        self.assertTrue(second_started.wait(3))
        queued = self.client.submit({'a': 'obsolete'}, {})
        latest = self.client.submit({'a': 'fresh'}, {})
        self.assertTrue(queued.cancelled())
        self.release.set()
        self.assertEqual(latest.result(3), {'a': 'FRESH'})
        first.result(3)
        second.result(3)
        self.assertEqual(self.client._latest, {})
        self.assertEqual(self.client._pending, {})

    def test_submit_snapshots_input_and_does_not_retain_finished_nodes(self):
        current = {'a': 'old'}
        future = self.client.submit(current, {})
        self.assertTrue(self.started.wait(3))
        current['a'] = 'mutated without notification'
        self.release.set()
        self.assertEqual(future.result(3), {'a': 'OLD'})
        self.assertEqual(self.client._latest, {})
        self.assertEqual(self.client._pending, {})

    def test_http_failure_cleans_tracking(self):
        from service.contract import ContractError

        with self.assertRaises(ContractError):
            self.client.submit({'a': 'x' * 20001}, {}).result(3)
        self.assertEqual(self.client._latest, {})
        self.assertEqual(self.client._pending, {})

    def test_close_discards_running_results_and_joins(self):
        future = self.client.submit({'a': 'old'}, {})
        self.assertTrue(self.started.wait(3))
        # Observe shutdown starting before allowing the HTTP exchange to finish.
        shutdown_started = threading.Event()
        shutdown = self.client._executor.shutdown

        def observed_shutdown(*args, **kwargs):
            shutdown_started.set()
            return shutdown(*args, **kwargs)

        self.client._executor.shutdown = observed_shutdown
        closer = threading.Thread(target=self.client.close)
        closer.start()
        try:
            self.assertTrue(shutdown_started.wait(3))
        finally:
            self.release.set()
            closer.join(3)
        self.assertFalse(closer.is_alive())
        self.assertEqual(future.result(3), {})
        self.assertEqual(self.client._pending, {})


class ChunkedBatchingTest(unittest.TestCase):
    def test_max_batch_validation(self):
        service = AnalysisService(lambda items: [i['text'].upper() for i in items]).start()
        self.addCleanup(service.stop)
        host, port = service.address
        base_url = f'http://{host}:{port}'

        for bad in (0, -1, True, False, '2', 1.5):
            with self.assertRaises(ValueError):
                AnalysisClient(base_url, timeout=5, max_batch=bad)

        with AnalysisClient(base_url, timeout=5) as default_client:
            self.assertEqual(default_client.analyze({'a': 'hi'}, {}), {'a': 'HI'})
        with AnalysisClient(base_url, timeout=5, max_batch=None) as explicit_none_client:
            self.assertEqual(explicit_none_client.analyze({'a': 'hi'}, {}), {'a': 'HI'})

    def test_oversized_dirty_set_chunked_succeeds_while_default_rejects(self):
        from service.contract import ContractError

        batches_seen = []

        def handler(items):
            batches_seen.append([item['id'] for item in items])
            return [item['text'].upper() for item in items]

        service = AnalysisService(handler, max_batch=2).start()
        self.addCleanup(service.stop)
        host, port = service.address
        base_url = f'http://{host}:{port}'

        nodes = {'n1': 'one', 'n2': 'two', 'n3': 'three', 'n4': 'four', 'n5': 'five'}
        expected = {k: v.upper() for k, v in nodes.items()}

        with AnalysisClient(base_url, timeout=5) as default_client:
            with self.assertRaises(ContractError):
                default_client.analyze(nodes, {})

        batches_seen.clear()
        with AnalysisClient(base_url, timeout=5, max_batch=2) as chunked_client:
            result = chunked_client.analyze(nodes, {})

        self.assertEqual(result, expected)
        self.assertEqual(batches_seen, [['n1', 'n2'], ['n3', 'n4'], ['n5']])

    def test_inter_chunk_cancellation_skips_fully_superseded_chunk(self):
        chunk1_started = threading.Event()
        chunk1_release = threading.Event()
        batches_seen = []
        batches_lock = threading.Lock()

        def handler(items):
            ids = [item['id'] for item in items]
            with batches_lock:
                batches_seen.append((ids, [item['text'] for item in items]))
            if any(item['text'] == 'old1' for item in items):
                chunk1_started.set()
                if not chunk1_release.wait(5):
                    raise RuntimeError('chunk1 release timed out')
            return [item['text'].upper() for item in items]

        service = AnalysisService(handler, max_batch=2).start()
        self.addCleanup(service.stop)
        self.addCleanup(chunk1_release.set)
        host, port = service.address

        with AnalysisClient(f'http://{host}:{port}', timeout=5, max_batch=2) as client:
            old_future = client.submit(
                {'n1': 'old1', 'n2': 'old2', 'n3': 'old3', 'n4': 'old4'}, {}
            )
            self.assertTrue(chunk1_started.wait(3))
            # Supersede every item in chunk 2 while chunk 1 is still in flight.
            new_result = client.analyze({'n3': 'fresh3', 'n4': 'fresh4'}, {})
            self.assertEqual(new_result, {'n3': 'FRESH3', 'n4': 'FRESH4'})
            chunk1_release.set()
            old_result = old_future.result(3)

        self.assertEqual(old_result, {'n1': 'OLD1', 'n2': 'OLD2'})
        old_gen_batches = [
            ids for ids, texts in batches_seen if any(t.startswith('old') for t in texts)
        ]
        self.assertEqual(old_gen_batches, [['n1', 'n2']])

    def test_partial_inter_chunk_superseding_sends_only_current_items(self):
        chunk1_started = threading.Event()
        chunk1_release = threading.Event()
        batches_seen = []
        batches_lock = threading.Lock()

        def handler(items):
            ids = [item['id'] for item in items]
            with batches_lock:
                batches_seen.append((ids, [item['text'] for item in items]))
            if any(item['text'] == 'old1' for item in items):
                chunk1_started.set()
                if not chunk1_release.wait(5):
                    raise RuntimeError('chunk1 release timed out')
            return [item['text'].upper() for item in items]

        service = AnalysisService(handler, max_batch=2).start()
        self.addCleanup(service.stop)
        self.addCleanup(chunk1_release.set)
        host, port = service.address

        with AnalysisClient(f'http://{host}:{port}', timeout=5, max_batch=2) as client:
            old_future = client.submit(
                {'n1': 'old1', 'n2': 'old2', 'n3': 'old3', 'n4': 'old4'}, {}
            )
            self.assertTrue(chunk1_started.wait(3))
            # Supersede only n3 from chunk 2; n4 remains current.
            new_result = client.analyze({'n3': 'fresh3'}, {})
            self.assertEqual(new_result, {'n3': 'FRESH3'})
            chunk1_release.set()
            old_result = old_future.result(3)

        self.assertEqual(old_result, {'n1': 'OLD1', 'n2': 'OLD2', 'n4': 'OLD4'})
        old_gen_batches = [
            ids for ids, texts in batches_seen if any(t.startswith('old') for t in texts)
        ]
        self.assertEqual(old_gen_batches, [['n1', 'n2'], ['n4']])

    def test_close_during_chunk1_prevents_chunk2(self):
        chunk1_started = threading.Event()
        chunk1_release = threading.Event()
        batches_seen = []
        batches_lock = threading.Lock()

        def handler(items):
            with batches_lock:
                batches_seen.append([item['id'] for item in items])
            if any(item['text'] == 'old1' for item in items):
                chunk1_started.set()
                if not chunk1_release.wait(5):
                    raise RuntimeError('chunk1 release timed out')
            return [item['text'].upper() for item in items]

        service = AnalysisService(handler, max_batch=2).start()
        self.addCleanup(service.stop)
        self.addCleanup(chunk1_release.set)
        host, port = service.address

        client = AnalysisClient(f'http://{host}:{port}', timeout=5, max_batch=2)
        self.addCleanup(client.close)
        future = client.submit({'n1': 'old1', 'n2': 'old2', 'n3': 'old3', 'n4': 'old4'}, {})
        self.assertTrue(chunk1_started.wait(3))

        shutdown_started = threading.Event()
        shutdown = client._executor.shutdown

        def observed_shutdown(*args, **kwargs):
            shutdown_started.set()
            return shutdown(*args, **kwargs)

        client._executor.shutdown = observed_shutdown
        closer = threading.Thread(target=client.close)
        closer.start()
        try:
            self.assertTrue(shutdown_started.wait(3))
        finally:
            chunk1_release.set()
            closer.join(3)

        self.assertFalse(closer.is_alive())
        self.assertEqual(future.result(3), {})
        self.assertEqual(batches_seen, [['n1', 'n2']])
