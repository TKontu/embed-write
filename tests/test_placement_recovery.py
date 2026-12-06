"""PL-01: synthetic tests for the leave-one-out centroid, the neighbour set and the document split."""
import unittest

import numpy as np

from experiments import placement_recovery as pr


class LeaveOneOut(unittest.TestCase):
    def test_home_centroid_excludes_the_sentence(self):
        X = np.array([[1., 0.], [0., 1.], [0., 3.]])
        np.testing.assert_allclose(pr.loo_centroids(X), [[0., 2.], [.5, 1.5], [.5, .5]])

    def test_sentence_identical_to_others_scores_home_without_itself(self):
        # a sentence far from its two paragraph mates must not win home through its own vector
        home = np.array([[1., 0.], [0., 1.], [0., 1.]])
        other = np.array([[1., 0.], [1., 0.], [1., 0.]])
        hits = pr.top1_paragraph([home, other], 0, pr.cosine_scorer)
        self.assertEqual(list(hits), [False, True, True])


class Neighbours(unittest.TestCase):
    def test_interior_and_edges(self):
        self.assertEqual(pr.neighbours(0, 4), [1])
        self.assertEqual(pr.neighbours(2, 4), [1, 3])
        self.assertEqual(pr.neighbours(3, 4), [2])
        self.assertEqual(pr.neighbours(0, 1), [])

    def test_position_labels(self):
        self.assertEqual([pr.edge_kind(i, 3) for i in range(3)], ['first', 'interior', 'last'])

    def test_section_set_is_same_section_only(self):
        self.assertEqual(pr.section_set(1, [0, 0, 1, 0]), [0, 3])


class DocumentSplit(unittest.TestCase):
    def test_no_document_in_two_folds(self):
        doc = np.repeat(np.arange(11), 3)
        folds = pr.document_folds(doc, k=5, seed=1)
        self.assertEqual(len(folds), len(doc))
        for d in range(11):
            self.assertEqual(len(set(folds[doc == d])), 1)
        self.assertEqual(len(set(folds)), 5)

    def test_third_of_document(self):
        self.assertEqual([pr.third(p) for p in (0.0, 0.32, 0.34, 0.66, 0.67, 1.0)], [0, 0, 1, 1, 2, 2])

    def test_classifier_learns_separable_thirds(self):
        rng = np.random.default_rng(0)
        y = np.tile([0, 1, 2], 40)
        X = np.eye(3)[y] * 3 + rng.normal(0, .3, (120, 3))
        doc = np.repeat(np.arange(40), 3)
        pred = pr.cross_predict(X, y, doc, k=5, seed=0)
        self.assertGreater((pred == y).mean(), .9)


class Bootstrap(unittest.TestCase):
    def test_interval_brackets_point_and_difference_paired(self):
        hits = {'a': np.array([5, 6, 7, 8.]), 'b': np.array([4, 5, 6, 7.])}
        n = np.array([10, 10, 10, 10.])
        ci = pr.boot_share(hits['a'], n, draws=200, seed=0)
        self.assertLessEqual(ci[0], .65)
        self.assertGreaterEqual(ci[1], .65)
        d = pr.boot_diff(hits['a'], hits['b'], n, draws=200, seed=0)
        self.assertAlmostEqual(d[0], .1)
        self.assertAlmostEqual(d[1], .1)


class Tfidf(unittest.TestCase):
    def test_leave_one_out_counts(self):
        idf = {'a': 1.0, 'b': 2.0}
        paras = [[['a'], ['a', 'b']], [['b'], ['b']]]
        hits = pr.tfidf_top1(paras, 0, idf)
        self.assertEqual(list(hits), [True, False])


class Reading(unittest.TestCase):
    def test_rule(self):
        self.assertEqual(pr.reading(.6, (.04, .1), .06), 'placement signal')
        self.assertEqual(pr.reading(.49, (.04, .1), .06), 'no placement signal')
        self.assertEqual(pr.reading(.6, (-.01, .1), .06), 'no placement signal')
        self.assertEqual(pr.reading(.6, (.01, .1), .04), 'no placement signal')




class MembershipReportTest(unittest.TestCase):
    def test_unmapped_rows_counted_not_dropped_silently(self):
        import json
        import tempfile
        from pathlib import Path
        rows = [{'sentence_id': 'a', 'paragraph': 0, 'section_key': 'd#k', 'paragraph_size_frame': 3},
                {'sentence_id': 'b', 'paragraph': 1, 'section_key': 'd#k', 'paragraph_size_frame': 1},
                {'sentence_id': 'c', 'paragraph': None, 'section_key': None, 'reason': 'not_found'}]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'm.jsonl'
            p.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            report = {}
            keep = pr._membership(p, report)
        self.assertEqual(keep, {'a': ('d#k', 0)})
        self.assertEqual(report, {'rows': 3, 'unmapped': {'paragraph:not_found': 1}, 'unmapped_total': 1})


class TieIsMissTest(unittest.TestCase):
    def test_tie_with_a_rival_counts_as_a_miss(self):
        v = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
        paras = [v.copy(), v.copy()]
        self.assertFalse(pr.top1_paragraph(paras, 0).any())
        toks = [[['a'], ['a']], [['a'], ['a']]]
        self.assertFalse(pr.tfidf_top1(toks, 0, {'a': 1.0}).any())


class RunTest(unittest.TestCase):
    def test_run_on_a_tiny_synthetic_input(self):
        import json
        import tempfile
        from pathlib import Path
        rng = np.random.default_rng(0)
        frame, member, vecs = [], [], []
        for d in range(6):
            doc = f'area/d{d}.md'
            for par in range(3):
                centre = rng.normal(size=8)
                for o in range(3):
                    sid = f'{doc}:{par}{o}'
                    frame.append({'sentence_id': sid, 'doc_id': doc, 'area': 'area', 'text': f'w{par} x{o} y{d}',
                                  'context': {}, 'pos': (par * 3 + o) / 9})
                    member.append({'sentence_id': sid, 'doc_id': doc, 'section_key': f'{doc}#s', 'paragraph': par,
                                   'ordinal': o, 'paragraph_size_frame': 3})
                    vecs.append(centre + 0.01 * rng.normal(size=8))
        member.append({'sentence_id': 'gone', 'doc_id': 'area/d0.md', 'paragraph': None, 'reason': 'not_found'})
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            c = root / 'epistemic-corpus-v3'
            v = root / 'epistemic-dims' / 'v3-vectors'
            c.mkdir(parents=True)
            v.mkdir(parents=True)
            (c / 'frame.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in frame))
            (root / 'm.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in member))
            np.save(v / 'vectors-sentence.npy', np.array(vecs, np.float32))
            res = pr.run(root, root / 'm.jsonl', root / 'out')
            self.assertTrue((root / 'out' / 'results.json').exists())
        self.assertEqual(res['population']['population_sentences'], 54)
        self.assertEqual(res['population']['population_paragraphs'], 18)
        self.assertEqual(res['population']['membership']['unmapped'], {'paragraph:not_found': 1})
        # well separated paragraphs: every interior sentence finds its own paragraph
        self.assertEqual(res['readings']['a_interior']['arms']['raw']['top1'], 1.0)
        self.assertEqual(res['readings']['a_interior']['sentences'], 18)
        self.assertIn(res['reading'], ('placement signal', 'no placement signal'))


if __name__ == '__main__':
    unittest.main()
