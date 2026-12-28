import itertools
import time
import unittest

from analysis.invalidation import DirtyRequest, affected_signals, iter_affected_signals
from analysis.signals import Signal
from service.dirty import Hierarchy, NodeRef
from service.vectors import Level

S, B, X = Level.SENTENCE, Level.BLOCK, Level.SECTION


def _hierarchy():
    return Hierarchy.from_nodes([
        NodeRef('x1', X, None), NodeRef('x2', X, None),
        NodeRef('b1', B, 'x1'), NodeRef('b2', B, 'x1'), NodeRef('b3', B, 'x2'),
        NodeRef('s1', S, 'b1'), NodeRef('s2', S, 'b1'), NodeRef('s3', S, 'b2'),
        NodeRef('s4', S, 'b3'),
    ])


def _sig(node_id, level):
    return Signal(node_id, level, 'move', 'm', 0.5, 'ref', 'provisional', 't0')


OLD = {k: 'h-' + k for k in ('x1', 'x2', 'b1', 'b2', 'b3', 's1', 's2', 's3', 's4')}


def _signals():
    return [_sig('s1', 'sentence'), _sig('s2', 'sentence'), _sig('b1', 'block'),
            _sig('b2', 'block'), _sig('x1', 'section'), _sig('x2', 'section'),
            _sig('s4', 'sentence')]


def _ids(sigs):
    return [s.node_id for s in sigs]


class AffectedSignalsTest(unittest.TestCase):
    def setUp(self):
        self.h = _hierarchy()

    def test_sentence_change_marks_ancestors_keeps_siblings(self):
        r = affected_signals(self.h, OLD, DirtyRequest(frozenset({'s1'}), {'s1': 'new'}),
                             _signals())
        self.assertEqual(_ids(r.affected), ['s1', 'b1', 'x1'])
        self.assertEqual(_ids(r.kept), ['s2', 'b2', 'x2', 's4'])
        self.assertEqual(r.dirty[S], frozenset({'s1'}))
        self.assertEqual(r.hashes['s1'], 'new')

    def test_unchanged_hash_is_noop(self):
        r = affected_signals(self.h, OLD, DirtyRequest(frozenset({'s1'}), {'s1': 'h-s1'}),
                             _signals())
        self.assertEqual(r.affected, ())
        self.assertEqual(len(r.kept), 7)
        self.assertTrue(all(not ids for ids in r.dirty.values()))
        self.assertEqual(dict(r.hashes), OLD)

    def test_mixed_changed_and_noop(self):
        req = DirtyRequest(frozenset({'s1', 's4'}), {'s1': 'h-s1', 's4': 'new'})
        r = affected_signals(self.h, OLD, req, _signals())
        self.assertEqual(_ids(r.affected), ['x2', 's4'])
        self.assertEqual(r.hashes['s4'], 'new')
        self.assertEqual(r.hashes['s1'], 'h-s1')

    def test_new_node_without_old_hash_is_dirty(self):
        old = {k: v for k, v in OLD.items() if k != 's3'}
        r = affected_signals(self.h, old, DirtyRequest(frozenset({'s3'}), {'s3': 'n'}), [])
        self.assertEqual(r.dirty[B], frozenset({'b2'}))
        self.assertEqual(r.hashes['s3'], 'n')

    def test_request_validation(self):
        with self.assertRaises(ValueError):
            DirtyRequest(frozenset({'s1'}), {})
        with self.assertRaises(ValueError):
            DirtyRequest(frozenset({'s1'}), {'s1': 'a', 's2': 'b'})
        with self.assertRaises(ValueError):
            DirtyRequest(frozenset({'s1'}), {'s1': ''})
        with self.assertRaises(ValueError):
            DirtyRequest(frozenset({'s1'}), {'s1': 3})

    def test_request_hashes_immutable_copy(self):
        src = {'s1': 'a'}
        req = DirtyRequest(frozenset({'s1'}), src)
        src['s1'] = 'b'
        self.assertEqual(req.new_hashes['s1'], 'a')
        with self.assertRaises(TypeError):
            req.new_hashes['s1'] = 'c'

    def test_unknown_id_keyerror(self):
        with self.assertRaises(KeyError):
            affected_signals(self.h, OLD, DirtyRequest(frozenset({'zz'}), {'zz': 'n'}), [])

    def test_order_preserved(self):
        sigs = list(reversed(_signals()))
        r = affected_signals(self.h, OLD, DirtyRequest(frozenset({'s1'}), {'s1': 'n'}), sigs)
        self.assertEqual(_ids(r.affected), ['x1', 'b1', 's1'])
        self.assertEqual(_ids(r.kept), ['s4', 'x2', 'b2', 's2'])

    def test_inputs_not_mutated(self):
        old = dict(OLD)
        sigs = _signals()
        r = affected_signals(self.h, old, DirtyRequest(frozenset({'s1'}), {'s1': 'n'}), sigs)
        self.assertEqual(old, OLD)
        self.assertEqual(len(sigs), 7)
        with self.assertRaises(TypeError):
            r.hashes['s1'] = 'x'

    def test_generator_consumed_once(self):
        calls = []

        def gen():
            calls.append(1)
            yield from _signals()

        r = affected_signals(self.h, OLD, DirtyRequest(frozenset({'s1'}), {'s1': 'n'}), gen())
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(r.affected) + len(r.kept), 7)

    def test_level_mismatch_kept(self):
        sigs = [_sig('b1', 'sentence'), _sig('s1', 'block')]
        r = affected_signals(self.h, OLD, DirtyRequest(frozenset({'s1'}), {'s1': 'n'}), sigs)
        self.assertEqual(r.affected, ())
        self.assertEqual(len(r.kept), 2)


def _build_100k_word_corpus():
    """Deterministic ~100k-word hierarchy (6,050 nodes) and ~15,000 signal spec."""
    nodes = []
    old_hashes = {}
    block_idx = 0
    sent_idx = 0
    for sec in range(50):
        sec_id = f'x{sec}'
        nodes.append(NodeRef(sec_id, X, None))
        old_hashes[sec_id] = f'h-{sec_id}'
        for _ in range(20):
            blk_id = f'b{block_idx}'
            nodes.append(NodeRef(blk_id, B, sec_id))
            old_hashes[blk_id] = f'h-{blk_id}'
            for _ in range(5):
                sent_id = f's{sent_idx}'
                nodes.append(NodeRef(sent_id, S, blk_id))
                old_hashes[sent_id] = f'h-{sent_id}'
                sent_idx += 1
            block_idx += 1
    return Hierarchy.from_nodes(nodes), old_hashes


def _iter_15k_signals(counter: list[int] | None = None):
    """Yield 15,000 deterministic signals lazily across sentences, blocks, and sections."""
    # 2 signals per sentence (10,000) + 4 signals per block (4,000) + 20 signals per section (1,000) = 15,000
    for i in range(5000):
        for k in range(2):
            if counter is not None:
                counter[0] += 1
            yield Signal(f's{i}', 'sentence', 'move', f'm{k}', 0.5, 'ref', 'provisional', 't0')
    for i in range(1000):
        for k in range(4):
            if counter is not None:
                counter[0] += 1
            yield Signal(f'b{i}', 'block', 'move', f'm{k}', 0.5, 'ref', 'provisional', 't0')
    for i in range(50):
        for k in range(20):
            if counter is not None:
                counter[0] += 1
            yield Signal(f'x{i}', 'section', 'move', f'm{k}', 0.5, 'ref', 'provisional', 't0')


class IterAffectedSignalsTest(unittest.TestCase):
    def setUp(self):
        self.h = _hierarchy()

    def test_lazy_streaming_does_not_exhaust_generator(self):
        produced = [0]

        def gen():
            for sig in _signals():
                produced[0] += 1
                yield sig

        req = DirtyRequest(frozenset({'s1'}), {'s1': 'new'})
        stream = iter_affected_signals(self.h, OLD, req, gen())
        # Eager validation ran, but generator has not been pulled yet
        self.assertEqual(produced[0], 0)

        first_sig, first_aff = next(stream)
        self.assertEqual((first_sig.node_id, first_aff), ('s1', True))
        self.assertEqual(produced[0], 1)

        second_sig, second_aff = next(stream)
        self.assertEqual((second_sig.node_id, second_aff), ('s2', False))
        self.assertEqual(produced[0], 2)

    def test_eager_keyerror_before_iterating_signals(self):
        pulled = [0]

        def gen():
            pulled[0] += 1
            yield _sig('s1', 'sentence')

        req = DirtyRequest(frozenset({'zz'}), {'zz': 'n'})
        with self.assertRaises(KeyError):
            iter_affected_signals(self.h, OLD, req, gen())
        self.assertEqual(pulled[0], 0)

    def test_parity_with_affected_signals_small(self):
        req = DirtyRequest(frozenset({'s1', 's4'}), {'s1': 'h-s1', 's4': 'new'})
        expected = affected_signals(self.h, OLD, req, _signals())
        streamed = list(iter_affected_signals(self.h, OLD, req, _signals()))
        self.assertEqual(
            tuple(s for s, aff in streamed if aff),
            expected.affected,
        )
        self.assertEqual(
            tuple(s for s, aff in streamed if not aff),
            expected.kept,
        )

    def test_100k_word_scale_lazy_streaming_and_parity(self):
        h, old_hashes = _build_100k_word_corpus()
        self.assertEqual(len(h), 6050)
        # s2500 -> b500 -> x25
        req = DirtyRequest(frozenset({'s2500'}), {'s2500': 'updated-hash'})

        produced = [0]
        t0 = time.perf_counter()
        stream = iter_affected_signals(h, old_hashes, req, _iter_15k_signals(produced))
        first_five = list(itertools.islice(stream, 5))
        self.assertEqual(len(first_five), 5)
        self.assertEqual(produced[0], 5)

        aff_stream = [s for s, is_aff in first_five if is_aff]
        kept_stream = [s for s, is_aff in first_five if not is_aff]
        for s, is_aff in stream:
            if is_aff:
                aff_stream.append(s)
            else:
                kept_stream.append(s)
        elapsed_stream = time.perf_counter() - t0

        self.assertEqual(produced[0], 15000)
        # 2 signals on s2500 + 4 on b500 + 20 on x25 = 26 affected signals
        self.assertEqual(len(aff_stream), 26)
        self.assertEqual(len(kept_stream), 15000 - 26)
        self.assertEqual({s.node_id for s in aff_stream}, {'s2500', 'b500', 'x25'})
        self.assertLess(elapsed_stream, 2.0)

        # Exact parity with affected_signals
        res = affected_signals(h, old_hashes, req, _iter_15k_signals())
        self.assertEqual(tuple(aff_stream), res.affected)
        self.assertEqual(tuple(kept_stream), res.kept)


if __name__ == '__main__':
    unittest.main()
