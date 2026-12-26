import ast
from pathlib import Path
import random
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


if __name__ == '__main__':
    unittest.main()
