"""Offline orchestration checks with synthetic LLM-built signals."""
import importlib.util
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from threading import Event
from unittest.mock import Mock

from analysis.label_precedence import resolve_labels
from analysis.label_store import CandidateLabelStore
from analysis.reconcile_layers import LayerReconciler
from analysis.signals import Signal

if importlib.util.find_spec('analysis.slow_path'):
    from analysis.slow_path import SlowPath
else:
    SlowPath = None


def signals(text, context):
    return [Signal('s', 'section', 'move', text, .8, 'synthetic',
                   'provisional', '2026-11-25T00:00:00Z')]


class SlowPathTests(unittest.TestCase):
    def make(self, review=signals, **kwargs):
        self.assertIsNotNone(SlowPath, 'SlowPath orchestration is missing')
        path = SlowPath(review, **kwargs)
        self.addCleanup(path.shutdown)
        return path

    def blocked(self, **kwargs):
        started, release = Event(), Event()
        def review(text, context):
            started.set()
            if not release.wait(3):
                raise TimeoutError('test did not release review')
            return signals(text, context)
        path = self.make(review, **kwargs)
        self.addCleanup(release.set)
        return path, started, release

    def test_submit_returns_before_review_finishes(self):
        path, started, release = self.blocked()
        with ThreadPoolExecutor(1) as caller:
            submitted = caller.submit(path.submit, 's', 'old', {})
            try:
                future = submitted.result(timeout=1)
                self.assertTrue(started.wait(1))
                self.assertFalse(future.done())
            finally:
                release.set()
        self.assertEqual(future.result(1), 'accepted')

    def test_result_is_reconciled_as_confirmed(self):
        path = self.make()
        self.assertEqual(path.submit('s', 'text', {}).result(1), 'accepted')
        self.assertEqual(path.current('s', 'section', 'move').layer, 'confirmed')

    def test_edit_discards_inflight_result(self):
        path, started, release = self.blocked()
        future = path.submit('s', 'old', {})
        self.assertTrue(started.wait(1))
        path.note_edit('s', 'new', {})
        release.set()
        self.assertEqual(future.result(1), 'stale')
        self.assertIsNone(path.current('s', 'section', 'move'))
        self.assertEqual(path.discard_count, 1)

    def test_cache_hit_skips_review(self):
        review = Mock(side_effect=signals)
        path = self.make(review)
        path.submit('s', 'text', {'b': 2, 'a': 1}).result(1)
        self.assertEqual(path.submit('s', 'text', {'a': 1, 'b': 2}).result(1), 'cached')
        self.assertEqual(review.call_count, 1)

    def test_context_change_misses_cache(self):
        review = Mock(side_effect=signals)
        path = self.make(review)
        path.submit('s', 'text', {'a': 1}).result(1)
        path.submit('s', 'text', {'a': 2}).result(1)
        self.assertEqual(review.call_count, 2)

    def test_context_change_discards_inflight_result(self):
        path, started, release = self.blocked()
        future = path.submit('s', 'text', {'a': 1})
        self.assertTrue(started.wait(1))
        path.note_edit('s', 'text', {'a': 2})
        release.set()
        self.assertEqual(future.result(1), 'stale')

    def test_exception_reported_and_worker_recovers(self):
        review = Mock(side_effect=[ValueError('review failed'), signals('ok', {})])
        path = self.make(review, max_workers=1)
        future = path.submit('s', 'text', {})
        with self.assertRaisesRegex(ValueError, 'review failed'):
            future.result(1)
        self.assertEqual(path.submit('s', 'ok', {}).result(1), 'accepted')

    def test_capacity_rejection_is_immediate_and_stales_old_work(self):
        path, started, release = self.blocked(max_workers=1, max_pending=1)
        old = path.submit('s', 'old', {})
        self.assertTrue(started.wait(1))
        self.assertEqual(path.submit('s', 'new', {}).result(1), 'busy')
        release.set()
        self.assertEqual(old.result(1), 'stale')

    def test_context_is_snapshotted(self):
        started, release = Event(), Event()
        def review(text, context):
            started.set()
            release.wait(3)
            return signals(str(context['nested']), {})
        path = self.make(review)
        self.addCleanup(release.set)
        context = {'nested': [1]}
        future = path.submit('s', 'text', context)
        self.assertTrue(started.wait(1))
        context['nested'].append(2)
        release.set()
        future.result(1)
        self.assertEqual(path.current('s', 'section', 'move').value, '[1]')

    def test_empty_result_is_cached(self):
        review = Mock(return_value=[])
        path = self.make(review)
        path.submit('s', 'text', {}).result(1)
        self.assertEqual(path.submit('s', 'text', {}).result(1), 'cached')
        self.assertEqual(review.call_count, 1)

    def test_invalid_signals_do_not_partially_publish(self):
        path = self.make(lambda text, context: signals(text, context) + [None])
        with self.assertRaises(TypeError):
            path.submit('s', 'text', {}).result(1)
        self.assertIsNone(path.current('s', 'section', 'move'))

    def test_confirmed_review_replaces_existing_provisional(self):
        from hashlib import sha256
        from analysis.reconcile_layers import LayerReconciler
        reconciler = LayerReconciler()
        reconciler.offer(signals('text', {})[0], sha256(b'text').hexdigest())
        path = self.make(reconciler=reconciler)
        path.submit('s', 'text', {}).result(1)
        self.assertEqual(path.current('s', 'section', 'move').layer, 'confirmed')

    def test_section_identity_prevents_cross_section_cache_hit(self):
        review = Mock(side_effect=signals)
        path = self.make(review)
        path.submit('s', 'text', {}).result(1)
        self.assertEqual(path.submit('other', 'text', {}).result(1), 'accepted')
        self.assertEqual(review.call_count, 2)

    def test_shutdown_rejects_submissions(self):
        path = self.make()
        path.shutdown()
        with self.assertRaises(RuntimeError):
            path.submit('s', 'text', {})


def two_signals(text, context):
    return [Signal('n1', 'section', 'move', text, .8, 'synthetic',
                   'provisional', '2026-11-25T00:00:00Z'),
            Signal('n2', 'section', 'move', 'ö', .7, 'synthetic',
                   'provisional', '2026-11-25T00:00:00Z')]


class SlowPathLabelStoreTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(SlowPath, 'SlowPath orchestration is missing')
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = os.path.join(tmp.name, 'labels.jsonl')
        self.store = CandidateLabelStore(self.file)

    def make(self, review=two_signals, **kwargs):
        kwargs.setdefault('label_store', self.store)
        kwargs.setdefault('model_version', 'synthetic-v1')
        kwargs.setdefault('clock', lambda: 1234.5)
        path = SlowPath(review, **kwargs)
        self.addCleanup(path.shutdown)
        return path

    def records(self):
        return list(self.store.iter_candidates())

    def test_accepted_review_stores_one_record_per_signal(self):
        path = self.make()
        self.assertEqual(path.submit('s', 'text', {}).result(1), 'accepted')
        self.assertEqual(self.records(), [
            {'node_id': 'n1', 'label': '["section","move","text"]', 'source': 'slow_layer',
             'model_version': 'synthetic-v1', 'timestamp': 1234.5},
            {'node_id': 'n2', 'label': '["section","move","ö"]', 'source': 'slow_layer',
             'model_version': 'synthetic-v1', 'timestamp': 1234.5},
        ])

    def test_stored_records_resolve(self):
        path = self.make()
        path.submit('s', 'text', {}).result(1)
        resolved = resolve_labels(self.records())
        self.assertEqual(sorted(resolved), ['n1', 'n2'])
        self.assertEqual(resolved['n1']['source'], 'slow_layer')

    def test_stale_result_stores_nothing(self):
        started, release = Event(), Event()
        def review(text, context):
            started.set()
            release.wait(3)
            return two_signals(text, context)
        path = self.make(review)
        self.addCleanup(release.set)
        future = path.submit('s', 'old', {})
        self.assertTrue(started.wait(1))
        path.note_edit('s', 'new', {})
        release.set()
        self.assertEqual(future.result(1), 'stale')
        self.assertFalse(os.path.exists(self.file))

    def test_cached_resubmission_stores_nothing_new(self):
        path = self.make()
        path.submit('s', 'text', {}).result(1)
        self.assertEqual(path.submit('s', 'text', {}).result(1), 'cached')
        self.assertEqual(len(self.records()), 2)

    def test_append_failure_surfaces_and_releases_capacity(self):
        store = Mock()
        store.append.side_effect = OSError('disk full')
        path = self.make(label_store=store, max_pending=1)
        future = path.submit('s', 'text', {})
        self.assertIsInstance(future.exception(1), OSError)
        store.append.side_effect = None
        self.assertEqual(path.submit('s', 'other', {}).result(1), 'accepted')

    def test_store_requires_model_version(self):
        for bad in (None, '', 3):
            with self.assertRaises(ValueError):
                SlowPath(two_signals, label_store=self.store, model_version=bad)

    def test_no_store_writes_no_file(self):
        path = SlowPath(two_signals)
        self.addCleanup(path.shutdown)
        self.assertEqual(path.submit('s', 'text', {}).result(1), 'accepted')
        self.assertFalse(os.path.exists(self.file))


WAIT = 5  # seconds; the limit of every wait below


def word_signals(text, context):
    """One sentence signal per word: 'a' or 'a=value'."""
    return [Signal(word.split('=')[0], 'sentence', 'move', word, .8, 'synthetic',
                   'provisional', '2026-12-13T00:00:00Z') for word in text.split()]


class FailingReconciler(LayerReconciler):
    """Refuse to take signals of the nodes in ``refused``."""

    def __init__(self):
        super().__init__()
        self.refused = set()

    def offer(self, signal, content_hash):
        if signal.node_id in self.refused:
            raise RuntimeError('offer failed')
        return super().offer(signal, content_hash)


class ForgetCase(unittest.TestCase):
    def make(self, review=word_signals, **kwargs):
        self.reconciler = kwargs.setdefault('reconciler', LayerReconciler())
        path = SlowPath(review, **kwargs)
        self.addCleanup(path.shutdown)
        return path

    def held(self, **kwargs):
        """A path whose reviews with context {'hold': True} wait for release."""
        started, release = Event(), Event()
        def review(text, context):
            if context.get('hold'):
                started.set()
                if not release.wait(WAIT):
                    raise TimeoutError('test did not release review')
            return word_signals(text, context)
        path = self.make(review, **kwargs)
        self.addCleanup(release.set)
        return path, started, release

    def review(self, path, section, text, expected='accepted'):
        self.assertEqual(path.submit(section, text, {}).result(WAIT), expected)

    def get(self, path, node):
        return path.current(node, 'sentence', 'move')

    def assert_live(self, path, expected):
        """Exactly these nodes have an entry (white box), each readable."""
        self.assertEqual(sorted(key[0] for key in self.reconciler._entries),
                         sorted(expected.split()))
        for node in expected.split():
            self.assertIsNotNone(self.get(path, node))


class SlowPathRemovalTests(ForgetCase):
    """LY-09: an accepted result replaces what its section published before."""

    def test_deleted_sentence_is_gone_after_accepted_review(self):
        path = self.make()
        self.review(path, 's', 'a b c')
        self.review(path, 's', 'a b')
        self.assertIsNone(self.get(path, 'c'))
        self.assert_live(path, 'a b')

    def test_deleted_sentence_is_gone_after_cached_review(self):
        path = self.make()
        self.review(path, 's', 'a b')
        self.review(path, 's', 'a b c')
        self.review(path, 's', 'a b', 'cached')
        self.assert_live(path, 'a b')

    def test_empty_result_clears(self):
        path = self.make()
        self.review(path, 's', 'a b')
        self.review(path, 's', '')
        self.assert_live(path, '')

    def test_live_entries_do_not_grow_with_edits(self):
        path = self.make()
        self.review(path, 's', 'a b c')
        for number in range(2000):
            self.review(path, 's', f'a x{number}')
        self.assertEqual(len(self.reconciler._entries), 2)

    def test_other_reconciler_types_are_refused(self):
        for other in (object(), {}, Mock(), LayerReconciler):
            with self.subTest(other=other), self.assertRaises(TypeError):
                SlowPath(word_signals, reconciler=other).shutdown()

    def test_owner_removes_key_an_earlier_owner_still_lists(self):
        path = self.make()
        self.review(path, 's1', 'a m')
        self.review(path, 's2', 'b m')
        self.review(path, 's2', 'b')
        self.assert_live(path, 'a b')

    def test_moved_sentence_survives_its_old_section(self):
        path = self.make()
        self.review(path, 's1', 'a m')
        self.review(path, 's2', 'b m')
        self.review(path, 's1', 'a')
        self.assert_live(path, 'a b m')

    def test_ownership_moves_back_when_published_again(self):
        path = self.make()
        self.review(path, 's1', 'a m')
        self.review(path, 's2', 'b m')
        self.review(path, 's1', 'a m', 'cached')
        self.review(path, 's2', 'b')
        self.assert_live(path, 'a b m')
        self.review(path, 's1', 'a')
        self.assert_live(path, 'a b')

    def test_sentence_reviewed_by_itself_survives_its_section(self):
        path = self.make()
        self.review(path, 's', 'a b')
        self.review(path, 'a', 'a')
        self.review(path, 's', 'b')
        self.assert_live(path, 'a b')

    def test_later_entry_of_another_source_survives(self):
        for layer in ('provisional', 'confirmed'):
            with self.subTest(layer=layer):
                path = self.make()
                self.review(path, 's', 'a b')
                later = replace(word_signals('b=later', {})[0], layer=layer)
                self.reconciler.offer(later, 'another hash')
                self.review(path, 's', 'a')
                self.assertEqual(self.get(path, 'b'), later)

    def test_omitted_key_leaves_the_list_though_its_entry_stays(self):
        path = self.make()
        self.review(path, 's', 'a b')
        published, content = self.reconciler._entries[('b', 'sentence', 'move')]
        self.reconciler.offer(word_signals('b=later', {})[0], 'another hash')
        self.review(path, 's', 'a')
        self.reconciler.offer(published, content)
        self.review(path, 's', 'a x')
        self.assert_live(path, 'a b x')

    def test_stale_failed_invalid_and_busy_reviews_remove_nothing(self):
        started, release = Event(), Event()
        def review(text, context):
            if text == 'fail':
                raise ValueError('review failed')
            if text == 'invalid':
                return word_signals('a', context) + [None]
            if text == 'hold':
                started.set()
                if not release.wait(WAIT):
                    raise TimeoutError('test did not release review')
            return word_signals(text, context)
        path = self.make(review, max_pending=1)
        self.addCleanup(release.set)
        self.review(path, 's', 'a b c')
        for text, error in (('fail', ValueError), ('invalid', TypeError)):
            with self.assertRaises(error):
                path.submit('s', text, {}).result(WAIT)
            self.assert_live(path, 'a b c')
        stale = path.submit('s', 'hold', {})
        self.assertTrue(started.wait(WAIT))
        self.review(path, 's', 'a', 'busy')
        self.assert_live(path, 'a b c')
        release.set()
        self.assertEqual(stale.result(WAIT), 'stale')
        self.assert_live(path, 'a b c')

    def test_failed_offer_removes_nothing(self):
        path = self.make(reconciler=FailingReconciler())
        self.review(path, 's', 'a b')
        self.review(path, 's', 'a c')
        self.reconciler.refused = {'b'}
        with self.assertRaisesRegex(RuntimeError, 'offer failed'):
            path.submit('s', 'a=new b', {}).result(WAIT)
        with self.assertRaisesRegex(RuntimeError, 'offer failed'):
            path.submit('s', 'a b', {})  # from the cache: raised by submit itself
        self.assertIsNotNone(self.get(path, 'c'))

    def test_failed_offer_keeps_the_list_and_owns_nothing_new(self):
        path = self.make(reconciler=FailingReconciler())
        self.review(path, 's', 'a b c')
        self.reconciler.refused = {'b'}
        with self.assertRaisesRegex(RuntimeError, 'offer failed'):
            path.submit('s', 'a=new x b', {}).result(WAIT)
        self.assert_live(path, 'a b c x')
        self.assertEqual(self.get(path, 'a').value, 'a=new')
        self.review(path, 's', 'd')
        # b and c were still listed; a=new and x belong to no identity.
        self.assert_live(path, 'a d x')

    def test_entries_of_an_injected_reconciler_stay(self):
        reconciler = LayerReconciler()
        for layer, node in (('confirmed', 'y'), ('provisional', 'z')):
            reconciler.offer(replace(word_signals(node, {})[0], layer=layer), 'hash')
        path = self.make(reconciler=reconciler)
        self.review(path, 's', 'a b')
        self.review(path, 's', '')
        self.assertIsNotNone(self.get(path, 'y'))
        self.assertIsNotNone(self.get(path, 'z'))

    def test_last_of_two_accepted_reviews_of_one_revision_decides(self):
        started, release = Event(), Event()
        calls = iter((('a b', True), ('a c', False)))
        def review(text, context):
            result, hold = next(calls)
            if hold:
                started.set()
                if not release.wait(WAIT):
                    raise TimeoutError('test did not release review')
            return word_signals(result, context)
        path = self.make(review)
        self.addCleanup(release.set)
        first = path.submit('s', 'text', {})
        self.assertTrue(started.wait(WAIT))
        self.review(path, 's', 'text')
        self.assert_live(path, 'a c')
        release.set()
        self.assertEqual(first.result(WAIT), 'accepted')
        self.assert_live(path, 'a b')

    def test_reader_waits_for_the_whole_publication(self):
        entered, release = Event(), Event()
        class Slow(LayerReconciler):
            def offer(self, signal, content_hash):
                if signal.value == 'a=new':
                    entered.set()
                    if not release.wait(WAIT):
                        raise TimeoutError('test did not release offer')
                return super().offer(signal, content_hash)
        path = self.make(reconciler=Slow())
        self.addCleanup(release.set)
        self.review(path, 's', 'a b')
        future = path.submit('s', 'a=new', {})
        self.assertTrue(entered.wait(WAIT))
        with ThreadPoolExecutor(1) as pool:
            reader = pool.submit(self.get, path, 'b')
            try:
                with self.assertRaises(TimeoutError):
                    reader.result(.1)
            finally:
                release.set()
            self.assertIsNone(reader.result(WAIT))
        self.assertEqual(future.result(WAIT), 'accepted')


class SlowPathForgetTests(ForgetCase):
    """LY-09: a removed section is dropped whole."""

    def test_forget_removes_what_the_identity_owns_and_nothing_else(self):
        reconciler = LayerReconciler()
        reconciler.offer(replace(word_signals('z', {})[0], layer='confirmed'), 'hash')
        path = self.make(reconciler=reconciler)
        self.review(path, 's1', 'a m p')
        self.review(path, 's2', 'b m')
        later = word_signals('p=later', {})[0]
        self.reconciler.offer(later, 'another hash')
        path.forget('s1')
        self.assert_live(path, 'b m p z')
        self.assertEqual(self.get(path, 'p'), later)
        path.forget('s1')
        self.assert_live(path, 'b m p z')
        path.forget('s2')
        self.assert_live(path, 'p z')

    def test_forget_releases_all_state_of_the_identity(self):
        path = self.make()
        for number in range(50):
            self.review(path, f's{number}', f'a{number} shared')
            path.forget(f's{number}')
        # White-box check of the memory bound.
        self.assertEqual((self.reconciler._entries, path._held, path._owner,
                          path._guard._current, path._guard._tickets),
                         ({}, {}, {}, {}, {}))

    def test_forget_during_review_ends_stale_and_releases_the_slot(self):
        with tempfile.TemporaryDirectory() as folder:
            file = os.path.join(folder, 'labels.jsonl')
            path, started, release = self.held(
                max_pending=1, label_store=CandidateLabelStore(file),
                model_version='synthetic-v1')
            future = path.submit('s', 'a b', {'hold': True})
            self.assertTrue(started.wait(WAIT))
            path.forget('s')
            release.set()
            self.assertEqual(future.result(WAIT), 'stale')
            self.assertEqual(path.discard_count, 1)
            self.assert_live(path, '')
            self.assertFalse(os.path.exists(file))
            # Not cached either: the same submission is reviewed, in the freed slot.
            self.assertEqual(path.submit('s', 'a b', {'hold': True}).result(WAIT),
                             'accepted')
            self.assertEqual(path.discard_count, 1)
            self.assert_live(path, 'a b')

    def test_same_input_reported_again_keeps_the_running_review(self):
        for again in ('note_edit', 'submit'):
            with self.subTest(again=again):
                path, started, release = self.held()
                future = path.submit('s', 'a b', {'hold': True})
                self.assertTrue(started.wait(WAIT))
                path.forget('s')
                second = getattr(path, again)('s', 'a b', {'hold': True})
                release.set()
                self.assertEqual(future.result(WAIT), 'accepted')
                if second is not None:
                    self.assertEqual(second.result(WAIT), 'accepted')
                self.assertEqual(path.discard_count, 0)
                self.assert_live(path, 'a b')

    def test_same_submission_after_forget_is_served_from_the_cache(self):
        path = self.make()
        self.review(path, 's', 'a b')
        path.forget('s')
        self.assert_live(path, '')
        self.review(path, 's', 'a b', 'cached')
        self.assert_live(path, 'a b')
        self.review(path, 's', 'a')
        self.assert_live(path, 'a')

    def test_unknown_identity_is_a_no_op_also_after_shutdown(self):
        path = self.make()
        self.review(path, 's', 'a')
        path.forget('unknown')
        path.shutdown()
        path.forget('unknown')
        self.assert_live(path, 'a')
        path.forget('s')
        self.assert_live(path, '')

    def test_invalid_identity_raises(self):
        path = self.make()
        for invalid in ('', None, 1, ['s']):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                path.forget(invalid)


class SlowPathRemovalLabelTests(unittest.TestCase):
    """Removals write no label record; LY-09 changes nothing in DS-01."""
    setUp = SlowPathLabelStoreTests.setUp
    make = SlowPathLabelStoreTests.make
    records = SlowPathLabelStoreTests.records

    def test_removal_stores_nothing(self):
        path = self.make(word_signals)
        for text, expected in (('a b c', 3), ('a', 4), ('a b c', 4), ('', 4)):
            path.submit('s', text, {}).result(WAIT)
            self.assertEqual(len(self.records()), expected)

    def test_forget_stores_nothing(self):
        path = self.make(word_signals)
        path.submit('s', 'a b', {}).result(WAIT)
        path.forget('s')
        self.assertEqual(len(self.records()), 2)


class SlowPathNodeHashTests(ForgetCase):
    """LY-11 (D-154): a result is stored under the text of the unit it speaks about."""

    def submit(self, path, text, hashes, expected='accepted', section='s'):
        future = path.submit(section, text, {}, node_hashes=hashes)
        self.assertEqual(future.result(WAIT), expected)

    def stored_hash(self, node):
        return self.reconciler._entries[node, 'sentence', 'move'][1]

    def offer_again(self, node, content_hash):
        return self.reconciler.offer(word_signals(node, {})[0], content_hash)

    def test_unchanged_sentence_keeps_its_confirmed_result(self):
        hashes = {'a': 'hash a', 'b': 'hash b'}
        path = self.make()
        self.submit(path, 'a b', hashes)
        self.assertEqual(self.offer_again('a', 'hash a'), 'ignored_provisional')
        self.assertEqual(self.get(path, 'a').layer, 'confirmed')
        self.submit(path, 'a', {'a': 'hash a'})
        self.submit(path, 'a b', hashes, 'cached')
        for node in 'ab':
            self.assertEqual(self.offer_again(node, 'hash ' + node), 'ignored_provisional')

    def test_changed_sentence_is_replaced(self):
        path = self.make()
        self.submit(path, 'a b', {'a': 'hash a', 'b': 'hash b'})
        self.assertEqual(self.offer_again('a', 'new hash'), 'set_provisional')
        self.assertEqual(self.get(path, 'a').layer, 'provisional')
        self.assertEqual(self.get(path, 'b').layer, 'confirmed')

    def test_a_node_not_named_stays_under_the_reviewed_text(self):
        reviewed = sha256(b'a b').hexdigest()
        path = self.make()
        self.submit(path, 'a b', {'b': 'hash b', 'absent': 'hash c'})
        self.assertEqual((self.stored_hash('a'), self.stored_hash('b')), (reviewed, 'hash b'))
        self.assert_live(path, 'a b')
        for hashes in (None, {}):
            with self.subTest(hashes=hashes):
                self.submit(path, 'a b', hashes, 'cached')
                self.assertEqual((self.stored_hash('a'), self.stored_hash('b')),
                                 (reviewed, reviewed))

    def test_without_hashes_nothing_changes(self):
        path = self.make()
        self.review(path, 's', 'a b')
        for expected in ('accepted', 'cached'):
            with self.subTest(expected=expected):
                self.assertEqual(self.stored_hash('a'), sha256(b'a b').hexdigest())
                self.assertEqual(self.offer_again('a', 'hash a'), 'set_provisional')
                self.review(path, 's', 'a b', 'cached')

    def test_cached_answer_is_stored_under_the_hashes_of_its_own_submission(self):
        review = Mock(side_effect=word_signals)
        path = self.make(review)
        self.submit(path, 'a b', {'a': 'first'})
        self.submit(path, 'a b', {'a': 'second'}, 'cached')
        self.assertEqual(self.stored_hash('a'), 'second')
        self.assertEqual(review.call_count, 1)

    def test_each_running_review_keeps_its_own_hashes(self):
        # Same revision, other hashes: neither review makes the other one stale.
        started, release = Event(), Event()
        hold = iter((True, False))
        def review(text, context):
            if next(hold):
                started.set()
                if not release.wait(WAIT):
                    raise TimeoutError('test did not release review')
            return word_signals(text, context)
        path = self.make(review)
        self.addCleanup(release.set)
        first = path.submit('s', 'a', {}, node_hashes={'a': 'first'})
        self.assertTrue(started.wait(WAIT))
        self.submit(path, 'a', {'a': 'second'})
        self.assertEqual(self.stored_hash('a'), 'second')
        release.set()
        self.assertEqual(first.result(WAIT), 'accepted')
        self.assertEqual(self.stored_hash('a'), 'first')
        self.assertEqual(path.discard_count, 0)

    def test_hashes_are_copied_at_submission(self):
        path, started, release = self.held()
        hashes = {'a': 'hash a'}
        future = path.submit('s', 'a b', {'hold': True}, node_hashes=hashes)
        self.assertTrue(started.wait(WAIT))
        hashes.update(a='later', b='later')
        release.set()
        self.assertEqual(future.result(WAIT), 'accepted')
        self.assertEqual(self.stored_hash('a'), 'hash a')
        self.assertEqual(self.stored_hash('b'), sha256(b'a b').hexdigest())

    def test_invalid_hashes_raise_before_the_edit_is_recorded(self):
        path = self.make()
        for hashes, error in (([('a', 'hash')], TypeError), ('a', TypeError),
                              ({1: 'hash'}, TypeError), ({'a': None}, TypeError),
                              ({'': 'hash'}, ValueError), ({'a': ''}, ValueError)):
            with self.subTest(hashes=hashes):
                with self.assertRaises(error):
                    path.submit('s', 'a', {}, node_hashes=hashes)
                self.assertEqual(path._guard._current, {})
        self.assert_live(path, '')

    def test_review_of_older_text_still_ends_stale(self):
        path, started, release = self.held()
        future = path.submit('s', 'a b', {'hold': True}, node_hashes={'a': 'hash a'})
        self.assertTrue(started.wait(WAIT))
        path.note_edit('s', 'a b c', {'hold': True})
        release.set()
        self.assertEqual(future.result(WAIT), 'stale')
        self.assert_live(path, '')

    def test_removal_ownership_and_forget_find_named_sentences(self):
        path = self.make()
        self.submit(path, 'a m x', {'a': 'hash a', 'm': 'hash m', 'x': 'hash x'}, section='s1')
        self.submit(path, 'b m', {'b': 'hash b', 'm': 'hash m'}, section='s2')
        self.submit(path, 'a', {'a': 'hash a'}, section='s1')
        self.assert_live(path, 'a b m')
        path.forget('s2')
        self.assert_live(path, 'a')
        path.forget('s1')
        self.assert_live(path, '')
        self.assertEqual((path._held, path._owner), ({}, {}))
