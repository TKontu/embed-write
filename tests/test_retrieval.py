import ast
from pathlib import Path
import random
import time
import unittest

import analysis.retrieval as retrieval_mod
from analysis.retrieval import Candidate, EvidenceItem, retrieve_candidates, to_support_links
from analysis.support_signals import SupportLink
from service.vectors import CrossLevelError, Level, LevelVector


def v(*values, level=Level.SENTENCE):
    return LevelVector(level, values)


def ev(node_id, *values, source='document', level=Level.SENTENCE):
    return EvidenceItem(node_id, v(*values, level=level), source)


class RetrievalTests(unittest.TestCase):
    def test_top_k_ordering_by_cosine(self):
        result = retrieve_candidates(
            {'c': v(1, 0)},
            [ev('far', 0, 1), ev('near', 1, 0.1), ev('mid', 1, 1)], k=2)
        self.assertEqual([x.evidence_id for x in result['c']], ['near', 'mid'])
        self.assertEqual([x.rank for x in result['c']], [1, 2])
        self.assertGreater(result['c'][0].score, result['c'][1].score)

    def test_k_larger_than_evidence(self):
        result = retrieve_candidates({'c': v(1, 0)}, [ev('a', 1, 0), ev('b', 0, 1)], k=10)
        self.assertEqual([x.evidence_id for x in result['c']], ['a', 'b'])

    def test_self_exclusion(self):
        result = retrieve_candidates({'s1': v(1, 0)}, [ev('s1', 1, 0), ev('s2', 1, 1)])
        self.assertEqual([x.evidence_id for x in result['s1']], ['s2'])

    def test_negative_cosine_clipped(self):
        result = retrieve_candidates({'c': v(1, 0)}, [ev('neg', -1, 0)])
        self.assertEqual(result['c'][0].score, 0.0)

    def test_tie_broken_by_input_order(self):
        evidence = [ev('first', 1, 1), ev('second', 2, 2), ev('third', 3, 3)]
        result = retrieve_candidates({'c': v(1, 1)}, evidence, k=2)
        self.assertEqual([x.evidence_id for x in result['c']], ['first', 'second'])

    def test_generator_consumed_once(self):
        calls = []

        def gen():
            calls.append(1)
            yield ev('a', 1, 0)
            yield ev('b', 0, 1)

        result = retrieve_candidates({'c1': v(1, 0), 'c2': v(0, 1)}, gen())
        self.assertEqual(len(calls), 1)
        self.assertEqual(result['c1'][0].evidence_id, 'a')
        self.assertEqual(result['c2'][0].evidence_id, 'b')

    def test_claims_without_evidence(self):
        self.assertEqual(retrieve_candidates({'c': v(1, 0)}, []), {'c': []})
        self.assertEqual(retrieve_candidates({}, [ev('a', 1)]), {})

    def test_mixed_level_raises(self):
        with self.assertRaises(CrossLevelError):
            retrieve_candidates({'c': v(1, 0)}, [ev('a', 1, 0, level=Level.BLOCK)])
        with self.assertRaises(CrossLevelError):
            retrieve_candidates({'c': v(1, 0), 'd': v(1, 0, level=Level.BLOCK)}, [])
        with self.assertRaises(CrossLevelError):
            retrieve_candidates({}, [ev('a', 1), ev('b', 1, level=Level.SECTION)])

    def test_duplicate_evidence_id(self):
        with self.assertRaises(ValueError):
            retrieve_candidates({'c': v(1, 0)}, [ev('a', 1, 0), ev('a', 0, 1, source='src')])

    def test_bad_k(self):
        for k in (0, -1, True, 2.5):
            with self.subTest(k=k), self.assertRaises(ValueError):
                retrieve_candidates({'c': v(1)}, [], k=k)

    def test_bad_evidence_item(self):
        for args in (('', v(1), 'document'), ('a', v(1), ''), (None, v(1), 'document')):
            with self.subTest(args=args), self.assertRaises(ValueError):
                EvidenceItem(*args)
        with self.assertRaises((TypeError, ValueError)):
            EvidenceItem('a', (1.0,), 'document')
        with self.assertRaises(TypeError):
            retrieve_candidates({'c': v(1)}, [('a', v(1), 'document')])

    def test_to_support_links_order(self):
        result = retrieve_candidates(
            {'c2': v(0, 1), 'c1': v(1, 0)}, [ev('a', 1, 0), ev('b', 0, 1)])
        links = to_support_links(result)
        self.assertTrue(all(isinstance(x, SupportLink) for x in links))
        self.assertEqual([(x.claim_id, x.evidence_id) for x in links],
                         [('c2', 'b'), ('c2', 'a'), ('c1', 'a'), ('c1', 'b')])
        self.assertEqual(links[0].score, result['c2'][0].score)

    def test_document_and_linked_source_retrievable(self):
        result = retrieve_candidates(
            {'c': v(1, 0)},
            [ev('s2', 1, 0.2), ev('src1#3', 1, 0.1, source='src1')], k=2)
        self.assertEqual([(x.evidence_id, x.source) for x in result['c']],
                         [('src1#3', 'src1'), ('s2', 'document')])
        self.assertIsInstance(result['c'][0], Candidate)

    def test_zero_top_level_numpy_import_invariant_i9(self):
        src_path = Path(retrieval_mod.__file__).resolve()
        tree = ast.parse(src_path.read_text(encoding='utf-8'), filename=str(src_path))
        forbidden = {'numpy', 'torch', 'transformers', 'scipy', 'sklearn'}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split('.')[0], forbidden)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split('.')[0], forbidden)

    def test_vectorized_and_stdlib_exact_parity_varied_sizes_and_ties(self):
        rng = random.Random(12345)
        for n_claims, n_ev, dim, k in (
            (1, 5, 4, 3),
            (3, 15, 16, 5),
            (8, 60, 64, 5),
            (5, 3, 8, 10),
        ):
            claims = {
                f'c{i}': v(*(rng.uniform(-1.0, 1.0) for _ in range(dim)))
                for i in range(n_claims)
            }
            # Include self-id, exact ties (scaled duplicates), and negative vectors.
            evidence = [ev('c0', *claims['c0'].values)]
            base = tuple(rng.uniform(-1.0, 1.0) for _ in range(dim))
            evidence.append(ev('tie_1', *base))
            evidence.append(ev('tie_2', *(x * 2.0 for x in base)))
            evidence.append(ev('tie_3', *(x * 3.0 for x in base)))
            evidence.append(ev('neg_0', *(-x for x in claims['c0'].values)))
            for j in range(n_ev):
                evidence.append(
                    ev(f'e{j}', *(rng.uniform(-1.0, 1.0) for _ in range(dim)),
                       source='document' if j % 2 == 0 else f'src{j % 3}')
                )
            with self.subTest(n_claims=n_claims, n_ev=n_ev, dim=dim, k=k):
                std = retrieve_candidates(claims, evidence, k=k, _use_numpy=False)
                vec = retrieve_candidates(claims, evidence, k=k, _use_numpy=True)
                self.assertEqual(list(std.keys()), list(vec.keys()))
                for cid in claims:
                    self.assertEqual(
                        [(c.evidence_id, c.source, c.rank) for c in std[cid]],
                        [(c.evidence_id, c.source, c.rank) for c in vec[cid]],
                    )
                    for sc, vc in zip(std[cid], vec[cid]):
                        self.assertLessEqual(abs(sc.score - vc.score), 1e-12)

    def test_vectorized_and_stdlib_edge_cases_and_errors(self):
        for use_numpy in (False, True):
            with self.subTest(use_numpy=use_numpy):
                # Mixed levels -> CrossLevelError (I2)
                with self.assertRaises(CrossLevelError):
                    retrieve_candidates(
                        {'c': v(1, 0)},
                        [ev('a', 1, 0, level=Level.BLOCK)],
                        _use_numpy=use_numpy,
                    )
                with self.assertRaises(CrossLevelError):
                    retrieve_candidates(
                        {'c': v(1, 0), 'd': v(1, 0, level=Level.BLOCK)},
                        [],
                        _use_numpy=use_numpy,
                    )
                with self.assertRaises(CrossLevelError):
                    retrieve_candidates(
                        {},
                        [ev('a', 1), ev('b', 1, level=Level.SECTION)],
                        _use_numpy=use_numpy,
                    )
                # Dimension mismatch -> ValueError
                with self.assertRaises(ValueError):
                    retrieve_candidates(
                        {'c': v(1, 0)},
                        [ev('a', 1, 0, 0)],
                        _use_numpy=use_numpy,
                    )
                with self.assertRaises(ValueError):
                    retrieve_candidates(
                        {'c1': v(1, 0), 'c2': v(1, 0, 0)},
                        [ev('a', 1, 0)],
                        _use_numpy=use_numpy,
                    )
                # Zero-norm vectors -> ValueError (NormalizationError)
                with self.assertRaises(ValueError):
                    retrieve_candidates(
                        {'c': v(0, 0)},
                        [ev('a', 1, 0)],
                        _use_numpy=use_numpy,
                    )
                with self.assertRaises(ValueError):
                    retrieve_candidates(
                        {'c': v(1, 0)},
                        [ev('a', 0, 0)],
                        _use_numpy=use_numpy,
                    )
                # Self-exclusion
                res_self = retrieve_candidates(
                    {'s1': v(1, 0)},
                    [ev('s1', 1, 0), ev('s2', 1, 1)],
                    _use_numpy=use_numpy,
                )
                self.assertEqual([x.evidence_id for x in res_self['s1']], ['s2'])
                # min_score filtering and clipping
                res_min = retrieve_candidates(
                    {'c': v(1, 0)},
                    [ev('high', 1, 0), ev('mid', 1, 1), ev('neg', -1, 0)],
                    k=5,
                    min_score=0.5,
                    _use_numpy=use_numpy,
                )
                self.assertEqual([x.evidence_id for x in res_min['c']], ['high', 'mid'])
                # Tie breaking by input order
                res_tie = retrieve_candidates(
                    {'c': v(1, 1)},
                    [ev('first', 1, 1), ev('second', 2, 2), ev('third', 3, 3)],
                    k=2,
                    _use_numpy=use_numpy,
                )
                self.assertEqual([x.evidence_id for x in res_tie['c']], ['first', 'second'])
                # Large-magnitude vectors do not overflow
                res_big = retrieve_candidates(
                    {'c': v(1e200, 0.0)},
                    [ev('a', 1e200, 0.0), ev('b', 0.0, 1e200)],
                    k=2,
                    _use_numpy=use_numpy,
                )
                self.assertEqual([x.evidence_id for x in res_big['c']], ['a', 'b'])
                self.assertAlmostEqual(res_big['c'][0].score, 1.0, places=12)
                self.assertAlmostEqual(res_big['c'][1].score, 0.0, places=12)

    def test_multichunk_cross_chunk_tie_parity(self):
        # 5,000 items span 3 chunks of _CHUNK_SIZE = 2048 (0..2047, 2048..4095, 4096..4999).
        n_total = 5000
        self.assertGreater(n_total, retrieval_mod._CHUNK_SIZE * 2)

        c0_vec = (0.3, 0.7, 1.1, -0.5, 0.9, -1.3, 0.2, 0.6)
        c1_vec = (-0.4, 0.8, -0.6, 1.2, 0.3, 0.5, -0.9, 0.7)
        claims = {
            'c0': v(*c0_vec),
            'c1': v(*c1_vec),
        }

        # Exact mathematical ties (positive scalar multiples) and near-ties across chunks 1, 2, 3.
        # Use oblique vectors (cosine < 1.0, not clipped at 1.0) so different positive scales
        # produce 1-ULP float64 differences between NumPy BLAS and stdlib cosine across chunks.
        tie_base_c0 = (0.3, 0.7, 1.1, -0.5, 0.9, -1.3, 0.2, 1.4)
        # Near-tie within tie_tol (1e-11) of tie_base_c0, strictly slightly lower cosine.
        near_tie_c0 = (0.3, 0.7, 1.1, -0.5, 0.9, -1.3, 0.2, 1.4 + 1e-11)
        tie_base_c1 = (-0.4, 0.8, -0.6, 1.2, 0.3, 0.5, -0.9, 1.5)

        special: dict[int, EvidenceItem] = {
            # Chunk 1 (0..2047)
            100: ev('c0_tie_chunk1', *(x * 1.0 for x in tie_base_c0), source='document'),
            900: ev('c1_tie_chunk1', *(x * 1.0 for x in tie_base_c1), source='srcA'),
            # Chunk 2 (2048..4095)
            2200: ev('c0', *c0_vec, source='document'),  # self-exclusion in chunk 2
            2500: ev('c0_tie_chunk2', *(x * 3.7 for x in tie_base_c0), source='srcB'),
            3000: ev('c0_near_chunk2', *near_tie_c0, source='srcB'),
            3500: ev('c1_tie_chunk2', *(x * 2.0 for x in tie_base_c1), source='document'),
            # Chunk 3 (4096..4999)
            4200: ev('c0_tie_chunk3', *(x * 0.13 for x in tie_base_c0), source='srcC'),
            4500: ev('c1_tie_chunk3', *(x * 4.0 for x in tie_base_c1), source='srcC'),
        }

        rng = random.Random(20261228)
        evidence: list[EvidenceItem] = []
        for idx in range(n_total):
            if idx in special:
                evidence.append(special[idx])
            else:
                # Background items with bounded lower similarity to both claims.
                vec = tuple(rng.uniform(-0.5, 0.5) for _ in range(8))
                evidence.append(
                    ev(
                        f'bg_{idx}',
                        *vec,
                        source='document' if idx % 2 == 0 else f'src{idx % 4}',
                    )
                )

        for k in (2, 5):
            with self.subTest(k=k):
                std = retrieve_candidates(claims, evidence, k=k, _use_numpy=False)
                vec = retrieve_candidates(claims, evidence, k=k, _use_numpy=True)
                self.assertEqual(list(std.keys()), list(vec.keys()))
                for cid in claims:
                    self.assertEqual(
                        [(c.evidence_id, c.source, c.rank) for c in std[cid]],
                        [(c.evidence_id, c.source, c.rank) for c in vec[cid]],
                    )
                    for sc, vc in zip(std[cid], vec[cid]):
                        self.assertEqual(sc.score, vc.score)
                    self.assertNotIn(cid, [c.evidence_id for c in vec[cid]])

                # Verify earliest-input-index tie-breaking across chunks 1, 2, 3 for exact ties.
                c1_ids = [c.evidence_id for c in vec['c1']]
                expected_c1_prefix = ['c1_tie_chunk1', 'c1_tie_chunk2', 'c1_tie_chunk3'][:k]
                self.assertEqual(c1_ids[: len(expected_c1_prefix)], expected_c1_prefix)

    def test_streaming_scale_100k_sentences(self):
        n_total = 100_000
        # Claims live in dimensions 5..7; background vectors live in dimensions 0..4 (orthogonal).
        claims = {
            'claim_a': v(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
            'claim_b': v(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0),
            'claim_c': v(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        }

        # Planted winners and self-exclusion entries spread across the 100k stream.
        planted: dict[int, EvidenceItem] = {
            123: ev('a_rank2', 0.0, 0.0, 0.0, 0.0, 0.0, 0.9, 0.1, 0.0, source='src1'),
            1_000: ev('claim_a', 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, source='document'),
            15_000: ev('b_rank1', 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, source='src2'),
            33_333: ev('a_rank1', 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, source='document'),
            50_000: ev('claim_b', 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, source='document'),
            66_666: ev('a_rank3', 0.0, 0.0, 0.0, 0.0, 0.0, 0.8, 0.2, 0.0, source='src3'),
            75_000: ev('b_rank2', 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9, 0.2, source='document'),
            88_888: ev('c_rank1', 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, source='src4'),
            95_000: ev('claim_c', 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, source='document'),
            99_999: ev('c_rank2', 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.9, source='src5'),
        }

        bg_vectors = (
            v(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            v(0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            v(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            v(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
            v(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
        )
        yielded = 0

        def evidence_stream():
            nonlocal yielded
            for idx in range(n_total):
                yielded += 1
                item = planted.get(idx)
                if item is not None:
                    yield item
                else:
                    yield EvidenceItem(
                        f's_{idx}',
                        bg_vectors[idx % 5],
                        'document',
                    )

        start = time.monotonic()
        result = retrieve_candidates(claims, evidence_stream(), k=5, _use_numpy=True)
        elapsed = time.monotonic() - start

        self.assertEqual(yielded, n_total)
        self.assertLess(elapsed, 10.0)

        for cid, cands in result.items():
            self.assertEqual(len(cands), 5)
            ids = [c.evidence_id for c in cands]
            self.assertNotIn(cid, ids)
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual([c.rank for c in cands], [1, 2, 3, 4, 5])

        self.assertEqual(
            [c.evidence_id for c in result['claim_a'][:3]],
            ['a_rank1', 'a_rank2', 'a_rank3'],
        )
        self.assertEqual(
            [c.evidence_id for c in result['claim_b'][:2]],
            ['b_rank1', 'b_rank2'],
        )
        self.assertEqual(
            [c.evidence_id for c in result['claim_c'][:2]],
            ['c_rank1', 'c_rank2'],
        )


if __name__ == '__main__':
    unittest.main()
