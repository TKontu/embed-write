"""EP-26: the variant table of audit 6 on the stored ep21 run (synthetic numbers and invented text; offline)."""
import unittest

import numpy as np

from experiments import epistemic_dims as dims
from experiments import epistemic_ep21_variants as ev
from experiments import epistemic_stats as es

A, B = 'dim_a', 'dim_b'


def planted(seed=0, n_docs=12, per_doc=200):
    """Two dimensions. B's marked group sits high on A's direction, and A's own reference leaves out a block of
    sentences that also sit high on A's direction (as the past auxiliaries left general's reference)."""
    rng = np.random.default_rng(seed)
    n = n_docs * per_doc
    doc = np.repeat(np.arange(n_docs), per_doc)
    words = rng.integers(5, 60, n)
    a_high, b_high, hidden = (rng.random(n) < p for p in (0.15, 0.15, 0.2))
    b_high &= ~a_high
    hidden &= ~a_high & ~b_high
    score_a = rng.normal(size=n) + 1.0 * a_high + 0.6 * b_high + 0.9 * hidden
    score_b = rng.normal(size=n) + 1.0 * b_high + 0.02 * words
    none = np.zeros(n, bool)
    axes = {A: {'high': a_high, 'low': none, 'free': ~a_high & ~hidden},
            B: {'high': b_high, 'low': none, 'free': ~b_high}}
    return axes, {A: score_a, B: score_b}, doc, words, es.document_draws(n_docs, 50, 1)


class VariantTests(unittest.TestCase):
    def test_common_reference_is_free_of_every_rival(self):
        axes, *_ = planted()
        got = ev.common_free(axes, (A, B))
        np.testing.assert_array_equal(got, axes[A]['free'] & axes[B]['free'])

    def test_frozen_variant_equals_the_run_table(self):
        axes, scores, doc, words, draws = planted()
        mine = dims.coverage_margins(ev.variant_table(axes, scores, doc, draws, (A, B), 'frozen', words), (A, B), least=100)
        run = dims.coverage_margins(dims.group_table(axes, scores, doc, draws), (A, B), least=100)
        self.assertEqual(mine, run)

    def test_each_variant_uses_its_own_reference(self):
        axes, scores, doc, words, draws = planted()
        common = axes[A]['free'] & axes[B]['free']
        want = {'one_reference': es.within_auc(scores[A], axes[B]['high'], common, doc, draws)[0],
                'direction_reference': es.within_auc(scores[A], axes[B]['high'], axes[A]['free'], doc, draws)[0],
                'frozen': es.within_auc(scores[A], axes[B]['high'], axes[B]['free'], doc, draws)[0],
                'length_matched': es.within_auc(scores[A], axes[B]['high'], axes[B]['free'], doc, draws,
                                                dims.length_class(words))[0]}
        for variant, value in want.items():
            got = ev.variant_table(axes, scores, doc, draws, (A, B), variant, words)
            self.assertAlmostEqual(got[A][B, 'high']['auc'], value, msg=variant)

    def test_removed_variant_takes_length_and_document_out(self):
        axes, scores, doc, words, draws = planted()
        got = ev.variant_table(axes, scores, doc, draws, (A, B), 'removed', words)
        left = es.residual(scores[B], np.log(words)[:, None], doc)
        self.assertAlmostEqual(got[B][B, 'high']['auc'], es.within_auc(left, axes[B]['high'], axes[B]['free'], doc, draws)[0])

    def test_reference_choice_can_flip_a_column_margin(self):
        """The planted hidden block lifts A's own reference; with one reference for all, A's own group stands less far out."""
        axes, scores, doc, words, draws = planted()
        frozen, one = (dims.coverage_margins(ev.variant_table(axes, scores, doc, draws, (A, B), v, words), (A, B), least=100)
                       for v in ('frozen', 'one_reference'))
        self.assertNotEqual(frozen[A]['margin']['value'], one[A]['margin']['value'])

    def test_unknown_variant_is_refused(self):
        axes, scores, doc, words, draws = planted()
        with self.assertRaises(ValueError):
            ev.variant_table(axes, scores, doc, draws, (A, B), 'other', words)


class FeatureTests(unittest.TestCase):
    def test_feature_reference_keeps_the_wide_words_of_one_dimension(self):
        marked = np.array([True, False, False, False])
        wide = np.array([False, True, False, False])  # neither marked nor marker-free, as a past auxiliary
        axes = {A: {'marked': marked, 'free': ~marked & ~wide},
                B: {'marked': np.array([False, False, True, False]), 'free': np.array([True, True, False, True])}}
        np.testing.assert_array_equal(ev.feature_reference(axes, (A, B), A), [False, True, False, True])


    def test_feature_figures_compare_inside_the_reference_only(self):
        rng = np.random.default_rng(3)
        n = 3000
        doc, feature = np.repeat(np.arange(10), 300), rng.random(n) < 0.3
        score = rng.normal(size=n) + 2.0 * feature
        reference = rng.random(n) < 0.8
        draws = es.document_draws(10, 40, 2)
        got = ev.feature_figures(score, {'planted': feature}, reference, doc, draws)
        want = es.within_auc(score, reference & feature, reference & ~feature, doc, draws)[0]
        self.assertAlmostEqual(got['planted']['auc'], want)
        self.assertEqual(got['planted']['n'], int((reference & feature).sum()))
        self.assertGreater(got['planted']['auc'], 0.8)

    def test_text_features(self):
        self.assertEqual(ev.text_features('The gate is not shut, but it rusts.'),
                         {'negation': True, 'contrast': True})
        self.assertEqual(ev.text_features("It isn't shut."), {'negation': True, 'contrast': False})
        self.assertEqual(ev.text_features('Nothing rusts here.'), {'negation': False, 'contrast': False})


class WordingTests(unittest.TestCase):
    def test_share_of_the_commonest_wording_and_of_three_documents(self):
        hits = [('gate', 0)] * 6 + [('door', 1), ('door', 2), ('wall', 3), ('roof', 4)]
        got = ev.wording_concentration(hits)
        self.assertEqual(got['hits'], 10)
        self.assertAlmostEqual(got['top_share'], 0.6)
        self.assertAlmostEqual(got['three_documents_share'], 0.8)
        self.assertNotIn('gate', str(got))  # the wording itself is not reported

    def test_no_hits(self):
        self.assertEqual(ev.wording_concentration([])['hits'], 0)


class FiguresTests(unittest.TestCase):
    def test_every_old_figure_is_still_there(self):
        old = 'margin 0.019 (-0.047 to 0.051); 3,624 sentences; 12 %'
        self.assertEqual(ev.figures_missing(old, old + '\nnew 0.070'), [])
        self.assertEqual(ev.figures_missing(old, old.replace('0.051', '0.052')), ['0.051'])
        self.assertEqual(ev.figures_missing(old + ' 0.019', old), ['0.019'])  # counted, not only present


if __name__ == '__main__':
    unittest.main()
