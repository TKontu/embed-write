import fcntl
import json
import multiprocessing
import os
import stat
import tempfile
import threading
import unittest
from unittest import mock

from analysis.redundancy import RedundantPair
from analysis.redundancy_suppression import SuppressionStore, filter_suppressed


def _pair(a, b):
    return RedundantPair(first=a, second=b, first_section='s1', second_section='s2', score=0.95)


def _mp_worker(path, worker_id, n_pairs):
    store = SuppressionStore(path)
    for i in range(n_pairs):
        a = f'p{worker_id}_a{i}'
        b = f'p{worker_id}_b{i}'
        store.mark('doc-mp', a, b)
        if i % 3 == 0:
            store.unmark('doc-mp', b, a)
        if i % 5 == 0:
            store.suppressed('doc-mp')


class SuppressionStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, 'suppressions.jsonl')

    def tearDown(self):
        self.tmp.cleanup()

    def test_mark_is_per_document(self):
        store = SuppressionStore(self.path)
        store.mark('doc-a', 'n1', 'n2')
        self.assertEqual(store.suppressed('doc-a'), frozenset({frozenset({'n1', 'n2'})}))
        self.assertEqual(store.suppressed('doc-b'), frozenset())

    def test_record_shape(self):
        SuppressionStore(self.path).mark('doc-a', 'n1', 'n2')
        with open(self.path, encoding='utf-8') as fh:
            lines = fh.readlines()
        self.assertEqual([json.loads(l) for l in lines],
                         [{'document': 'doc-a', 'first': 'n1', 'second': 'n2'}])

    def test_duplicate_and_reversed_marks_idempotent(self):
        store = SuppressionStore(self.path)
        store.mark('doc-a', 'n1', 'n2')
        store.mark('doc-a', 'n1', 'n2')
        store.mark('doc-a', 'n2', 'n1')
        self.assertEqual(store.suppressed('doc-a'), frozenset({frozenset({'n1', 'n2'})}))

    def test_malformed_input_raises_and_writes_nothing(self):
        store = SuppressionStore(self.path)
        bad = [('', 'n1', 'n2'), ('d', '', 'n2'), ('d', 'n1', ''), (None, 'n1', 'n2'),
               ('d', 1, 'n2'), ('d', 'n1', ['n2']), ('d', 'n1', 'n1')]
        for args in bad:
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    store.mark(*args)
        self.assertFalse(os.path.exists(self.path))

    def test_missing_file_is_empty(self):
        self.assertEqual(SuppressionStore(self.path).suppressed('doc-a'), frozenset())

    def test_corrupt_line_names_line_number(self):
        store = SuppressionStore(self.path)
        store.mark('doc-a', 'n1', 'n2')
        with open(self.path, 'a', encoding='utf-8') as fh:
            fh.write('{not json\n')
        with self.assertRaisesRegex(ValueError, 'line 2'):
            store.suppressed('doc-a')

    def test_invalid_record_fields_rejected(self):
        with open(self.path, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'document': 'doc-a', 'first': 'n1', 'second': 'n1'}) + '\n')
        with self.assertRaisesRegex(ValueError, 'line 1'):
            SuppressionStore(self.path).suppressed('doc-a')

    def test_truncated_line_rejected(self):
        with open(self.path, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'document': 'doc-a', 'first': 'n1', 'second': 'n2'}))
        with self.assertRaisesRegex(ValueError, 'line 1'):
            SuppressionStore(self.path).suppressed('doc-a')

    def test_new_instance_reads_earlier_marks(self):
        SuppressionStore(self.path).mark('doc-a', 'n1', 'n2')
        self.assertEqual(SuppressionStore(self.path).suppressed('doc-a'),
                         frozenset({frozenset({'n1', 'n2'})}))

    def test_legacy_three_key_records_without_action_load_identically(self):
        with open(self.path, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'document': 'doc-a', 'first': 'n1', 'second': 'n2'}) + '\n')
            fh.write(json.dumps({'document': 'doc-a', 'first': 'n3', 'second': 'n4', 'action': 'mark'}) + '\n')
        self.assertEqual(
            SuppressionStore(self.path).suppressed('doc-a'),
            frozenset({frozenset({'n1', 'n2'}), frozenset({'n3', 'n4'})}),
        )

    def test_unmark_removes_pair_regardless_of_order_and_remark_restores(self):
        store = SuppressionStore(self.path)
        store.mark('doc-a', 'n1', 'n2')
        store.mark('doc-a', 'n3', 'n4')
        store.unmark('doc-a', 'n2', 'n1')
        self.assertEqual(store.suppressed('doc-a'), frozenset({frozenset({'n3', 'n4'})}))
        # Unmarking an already unmarked pair is idempotent.
        store.unmark('doc-a', 'n1', 'n2')
        store.unmark('doc-a', 'n9', 'n8')
        self.assertEqual(store.suppressed('doc-a'), frozenset({frozenset({'n3', 'n4'})}))
        # Re-marking restores the pair.
        store.mark('doc-a', 'n1', 'n2')
        self.assertEqual(
            store.suppressed('doc-a'),
            frozenset({frozenset({'n1', 'n2'}), frozenset({'n3', 'n4'})}),
        )
        with open(self.path, encoding='utf-8') as fh:
            records = [json.loads(line) for line in fh]
        self.assertEqual(
            records[2],
            {'document': 'doc-a', 'first': 'n2', 'second': 'n1', 'action': 'unmark'},
        )

    def test_unmark_is_per_document_isolated(self):
        store = SuppressionStore(self.path)
        store.mark('doc-a', 'n1', 'n2')
        store.mark('doc-b', 'n1', 'n2')
        store.unmark('doc-a', 'n1', 'n2')
        self.assertEqual(store.suppressed('doc-a'), frozenset())
        self.assertEqual(store.suppressed('doc-b'), frozenset({frozenset({'n1', 'n2'})}))

    def test_invalid_action_raises_line_numbered_value_error(self):
        for bad_action in ('delete', '', None, 123, ['unmark']):
            with self.subTest(bad_action=bad_action):
                path = os.path.join(self.tmp.name, f'bad_{type(bad_action).__name__}_{bad_action}.jsonl')
                with open(path, 'w', encoding='utf-8') as fh:
                    fh.write(json.dumps({'document': 'doc-a', 'first': 'n1', 'second': 'n2'}) + '\n')
                    fh.write(json.dumps({
                        'document': 'doc-a', 'first': 'n1', 'second': 'n2', 'action': bad_action,
                    }) + '\n')
                with self.assertRaisesRegex(ValueError, 'line 2'):
                    SuppressionStore(path).suppressed('doc-a')

    def test_unmark_malformed_input_raises_and_writes_nothing(self):
        store = SuppressionStore(self.path)
        bad = [('', 'n1', 'n2'), ('d', '', 'n2'), ('d', 'n1', ''), (None, 'n1', 'n2'),
               ('d', 1, 'n2'), ('d', 'n1', ['n2']), ('d', 'n1', 'n1')]
        for args in bad:
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    store.unmark(*args)
        self.assertFalse(os.path.exists(self.path))

    def test_created_files_have_0600_permissions(self):
        store = SuppressionStore(self.path)
        store.mark('doc-a', 'n1', 'n2')
        self.assertEqual(stat.S_IMODE(os.lstat(self.path).st_mode), 0o600)
        unmark_path = os.path.join(self.tmp.name, 'unmark_only.jsonl')
        SuppressionStore(unmark_path).unmark('doc-a', 'n1', 'n2')
        self.assertEqual(stat.S_IMODE(os.lstat(unmark_path).st_mode), 0o600)

    def test_symlink_target_is_refused_for_mark_unmark_and_suppressed(self):
        target = os.path.join(self.tmp.name, 'target.jsonl')
        with open(target, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps({'document': 'doc-a', 'first': 'n1', 'second': 'n2'}) + '\n')
        link = os.path.join(self.tmp.name, 'link.jsonl')
        os.symlink(target, link)
        store = SuppressionStore(link)
        with self.assertRaises((OSError, ValueError)):
            store.mark('doc-a', 'n3', 'n4')
        with self.assertRaises((OSError, ValueError)):
            store.unmark('doc-a', 'n1', 'n2')
        with self.assertRaises((OSError, ValueError)):
            store.suppressed('doc-a')
        with open(target, encoding='utf-8') as fh:
            self.assertEqual(len(fh.readlines()), 1)

    def test_write_lock_is_name_mangled_for_subclass_safety(self):
        class SubclassStore(SuppressionStore):
            def __init__(self, path):
                super().__init__(path)
                self._lock = threading.Lock()

            def mark(self, document, first, second):
                with self._lock:
                    return super().mark(document, first, second)

        store = SubclassStore(self.path)
        self.assertTrue(hasattr(store, '_SuppressionStore__write_lock'))
        store.mark('doc-a', 'n1', 'n2')
        self.assertEqual(store.suppressed('doc-a'), frozenset({frozenset({'n1', 'n2'})}))

    def test_fstat_rejects_non_regular_file_after_open(self):
        store = SuppressionStore(self.path)
        store.mark('doc-a', 'n1', 'n2')
        fake_st = mock.Mock(st_mode=stat.S_IFIFO | 0o600)
        with mock.patch('analysis.redundancy_suppression.os.fstat', return_value=fake_st):
            with self.assertRaises(OSError):
                store.mark('doc-a', 'n3', 'n4')
            with self.assertRaises(OSError):
                store.suppressed('doc-a')

    def test_flock_acquired_on_write_and_read(self):
        store = SuppressionStore(self.path)
        ops = []
        real_flock = fcntl.flock

        def _spy_flock(fd, op):
            ops.append(op)
            return real_flock(fd, op)

        with mock.patch('analysis.redundancy_suppression.fcntl.flock', side_effect=_spy_flock):
            store.mark('doc-a', 'n1', 'n2')
            store.unmark('doc-a', 'n1', 'n2')
            result = store.suppressed('doc-a')

        self.assertEqual(result, frozenset())
        self.assertEqual(
            ops,
            [
                fcntl.LOCK_EX, fcntl.LOCK_UN,
                fcntl.LOCK_EX, fcntl.LOCK_UN,
                fcntl.LOCK_SH, fcntl.LOCK_UN,
            ],
        )

    def test_concurrent_multithread_mark_unmark_and_suppressed(self):
        store = SuppressionStore(self.path)
        n_threads = 8
        n_pairs = 25
        errors = []
        barrier = threading.Barrier(n_threads)

        def _worker(tid):
            try:
                barrier.wait()
                for i in range(n_pairs):
                    a = f't{tid}_a{i}'
                    b = f't{tid}_b{i}'
                    store.mark('doc-mt', a, b)
                    if i % 2 == 0:
                        store.unmark('doc-mt', b, a)
                    if i % 4 == 0:
                        store.suppressed('doc-mt')
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(tid,)) for tid in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        self.assertEqual(stat.S_IMODE(os.lstat(self.path).st_mode), 0o600)
        expected = frozenset(
            frozenset((f't{tid}_a{i}', f't{tid}_b{i}'))
            for tid in range(n_threads)
            for i in range(n_pairs)
            if i % 2 != 0
        )
        self.assertEqual(store.suppressed('doc-mt'), expected)

    def test_concurrent_multiprocess_mark_unmark_and_suppressed(self):
        n_procs = 4
        n_pairs = 20
        ctx = multiprocessing.get_context('spawn')
        procs = [
            ctx.Process(target=_mp_worker, args=(self.path, pid, n_pairs))
            for pid in range(n_procs)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=30)
            self.assertEqual(p.exitcode, 0)

        self.assertEqual(stat.S_IMODE(os.lstat(self.path).st_mode), 0o600)
        expected = frozenset(
            frozenset((f'p{pid}_a{i}', f'p{pid}_b{i}'))
            for pid in range(n_procs)
            for i in range(n_pairs)
            if i % 3 != 0
        )
        self.assertEqual(SuppressionStore(self.path).suppressed('doc-mp'), expected)


class FilterSuppressedTests(unittest.TestCase):
    def test_drops_reversed_pair_and_keeps_order(self):
        pairs = (_pair('a', 'b'), _pair('c', 'd'), _pair('e', 'f'), _pair('g', 'h'))
        result = filter_suppressed(pairs, frozenset({frozenset({'b', 'a'}), frozenset({'f', 'e'})}))
        self.assertIsInstance(result, tuple)
        self.assertEqual(result, (_pair('c', 'd'), _pair('g', 'h')))

    def test_empty_suppression_keeps_all(self):
        pairs = [_pair('a', 'b'), _pair('c', 'd')]
        self.assertEqual(filter_suppressed(pairs, frozenset()), tuple(pairs))


if __name__ == '__main__':
    unittest.main()
