"""Synthetic LLM-built label fixtures only; no corpus, store or expert data."""
import random
import tempfile
import unittest
from unittest.mock import Mock

from experiments.gates import g01
from experiments.preregistration import PreregistrationError
from experiments.runner import run_gate, serialize
from experiments.splits import DocumentSplit, SplitLeakError

LABELS = ['claim', 'evidence', 'other']
# Synthetic fixture: 10 sentences. Hand-computed expert-vs-LLM kappa:
# matrix rows expert, cols llm (claim, evidence, other):
#   claim    [3, 1, 0]   row 4
#   evidence [0, 3, 1]   row 4
#   other    [0, 0, 2]   row 2
# cols 3, 4, 3; po = 8/10; pe = (4*3 + 4*4 + 2*3)/100 = 0.34
# kappa = (0.8 - 0.34) / 0.66 = 0.696969...
EXPERT = {f's{i}': lab for i, lab in enumerate(
    ['claim'] * 4 + ['evidence'] * 4 + ['other'] * 2)}
LLM = {f's{i}': lab for i, lab in enumerate(
    ['claim', 'claim', 'claim', 'evidence',
     'evidence', 'evidence', 'evidence', 'other',
     'other', 'other'])}
CONFIG = {'expert': EXPERT, 'llm': LLM, 'labels': LABELS, 'n_resamples': 200}


def rows(out):
    return {r['metric']: r for r in out['metrics']}


class G01Tests(unittest.TestCase):
    def test_clustered_document_intervals_are_wider_for_both_pairings(self):
        # LLM-built: ten balanced documents, half agreeing and half reversing labels.
        expert, second, doc_of = {}, {}, {}
        for d in range(10):
            for i in range(40):
                sid = f'{d}:{i}'
                expert[sid] = LABELS[i % 2]
                second[sid] = LABELS[(i + (d >= 5)) % 2]
                doc_of[sid] = f'd{d}'
        cfg = dict(CONFIG, expert=expert, llm=second, expert_repeat=second,
                   doc_of=doc_of, n_resamples=400)
        out = g01.run(random.Random(7), cfg)
        for name in ('kappa_expert_llm', 'kappa_expert_self'):
            r = rows(out)[name]
            self.assertIn('document_interval', r)
            lo, hi = r['document_interval']
            a, b = r['interval']
            self.assertGreater(hi - lo, 3 * (b - a))
            self.assertEqual(r['document_count'], 10)
            self.assertIsNone(r['document_interval_reason'])
        self.assertEqual(out, g01.run(random.Random(7), cfg))
        # Adding document uncertainty must not consume the legacy sentence RNG stream.
        old = g01.run(random.Random(7), {k: v for k, v in cfg.items() if k != 'doc_of'})
        for before, after in zip(old['metrics'], out['metrics']):
            self.assertEqual({k: v for k, v in before.items() if not k.startswith('document_')},
                             {k: v for k, v in after.items() if not k.startswith('document_')})

    def test_unequal_document_sizes_pool_sentences_and_retain_repeated_draws(self):
        # One perfect two-sentence document, one reversed four-sentence document.
        ids = list('abcdef')
        x = ['claim', 'other'] * 3
        y = ['claim', 'other', 'other', 'claim', 'other', 'claim']
        docs = dict(zip(ids, ['small'] * 2 + ['large'] * 4))
        for draws, expected in (([0, 1], -1 / 3), ([0, 0], 1), ([1, 1], -1)):
            with self.subTest(draws=draws):
                rng = Mock()
                rng.randrange.side_effect = draws
                result = g01._document_interval(ids, x, y, docs, rng, 1)
                self.assertEqual(result['document_interval'], [round(expected, 6)] * 2)
                self.assertEqual(rng.randrange.call_count, 2)

    def test_document_interval_unavailable_reasons(self):
        docs = {s: 'd' + str(i % 2) for i, s in enumerate(EXPERT)}
        cases = [({}, 'missing_doc_of'),
                 ({'doc_of': {'s0': 'd'}}, 'missing_document_ids'),
                 ({'doc_of': {s: 'd' for s in EXPERT}}, 'single_document'),
                 ({'doc_of': docs, 'n_resamples': 0}, 'no_resamples')]
        for extra, reason in cases:
            with self.subTest(reason=reason):
                r = rows(g01.run(random.Random(0), dict(CONFIG, **extra)))['kappa_expert_llm']
                self.assertIn('document_interval', r)
                self.assertIsNone(r['document_interval'])
                self.assertEqual(r['document_interval_reason'], reason)
                if reason == 'single_document':
                    self.assertTrue(r['document_degenerate'])

    def test_document_pairing_uses_only_shared_ids(self):
        cfg = dict(CONFIG, doc_of={s: 'd' + str(i % 2) for i, s in enumerate(EXPERT)},
                   expert=dict(EXPERT, extra='other'), expert_repeat={'s0': 'claim', 's2': 'other'})
        r = rows(g01.run(random.Random(0), cfg))
        self.assertEqual(r['kappa_expert_llm'].get('document_count'), 2)
        self.assertEqual(r['kappa_expert_self'].get('document_count'), 1)
        self.assertEqual(r['kappa_expert_self']['document_interval_reason'], 'single_document')

    def test_document_interval_no_repeat_and_empty_repeat(self):
        for extra in ({}, {'expert_repeat': {}}, {'expert_repeat': {'absent': 'claim'}}):
            r = rows(g01.run(random.Random(0), dict(CONFIG, **extra)))['kappa_expert_self']
            self.assertEqual(r.get('document_interval_reason'), 'no_paired_sentences')
            self.assertIsNone(r['document_interval'])

    def test_document_degenerate_resamples_excluded(self):
        cfg = dict(CONFIG, expert={'a': 'claim', 'b': 'other'},
                   llm={'a': 'claim', 'b': 'claim'}, doc_of={'a': 'one', 'b': 'two'})
        r = rows(g01.run(random.Random(0), cfg))['kappa_expert_llm']
        self.assertIn('document_interval', r)
        self.assertEqual(r['document_interval'], [0.0, 0.0])
        self.assertGreater(r['document_degenerate_resamples'], 0)
        cfg['expert'] = cfg['llm']
        r = rows(g01.run(random.Random(0), cfg))['kappa_expert_llm']
        self.assertEqual(r['document_degenerate_resamples'], 200)
        self.assertIsNone(r['document_interval'])
        self.assertEqual(r['document_interval_reason'], 'all_resamples_degenerate')

    def test_hand_computed_kappa_and_confusion(self):
        out = g01.run(random.Random(1), CONFIG)
        k = rows(out)['kappa_expert_llm']
        self.assertAlmostEqual(k['value'], 0.46 / 0.66, places=6)
        self.assertEqual(k['n'], 10)
        self.assertIn('method', k)
        lo, hi = k['interval']
        self.assertLessEqual(lo, hi)
        cm = out['confusion']
        self.assertEqual(cm['labels'], LABELS)
        self.assertEqual(cm['matrix'], [[3, 1, 0], [0, 3, 1], [0, 0, 2]])
        claim = cm['per_move']['claim']
        self.assertAlmostEqual(claim['precision'], 1.0)
        self.assertAlmostEqual(claim['recall'], 0.75)
        self.assertAlmostEqual(cm['per_move']['other']['precision'], 2 / 3, places=6)

    def test_perfect_agreement(self):
        out = g01.run(random.Random(0), {'expert': EXPERT, 'llm': EXPERT, 'labels': LABELS,
                                         'n_resamples': 20})
        self.assertEqual(rows(out)['kappa_expert_llm']['value'], 1.0)

    def test_self_kappa_null_without_repeat(self):
        r = rows(g01.run(random.Random(0), CONFIG))['kappa_expert_self']
        self.assertIsNone(r['value'])
        self.assertEqual(r['n'], 0)
        self.assertEqual(r['verdict_hint'], 'n/a')

    def test_self_kappa_with_repeat(self):
        out = g01.run(random.Random(0), dict(CONFIG, expert_repeat=EXPERT))
        r = rows(out)['kappa_expert_self']
        self.assertEqual((r['value'], r['n'], r['verdict_hint']), (1.0, 10, 'meets'))

    def test_other_share(self):
        r = rows(g01.run(random.Random(0), CONFIG))
        self.assertAlmostEqual(r['other_share_expert']['value'], 0.2)
        self.assertAlmostEqual(r['other_share_llm']['value'], 0.3)
        self.assertEqual(r['other_share_expert']['verdict_hint'], 'misses')

    def test_unknown_label_raises(self):
        bad = dict(LLM, s0='rebuttal')
        with self.assertRaisesRegex(ValueError, 'rebuttal'):
            g01.run(random.Random(0), dict(CONFIG, llm=bad))

    def test_missing_ids_reported(self):
        llm = {k: v for k, v in LLM.items() if k != 's9'}
        llm['x1'] = 'claim'
        out = g01.run(random.Random(0), dict(CONFIG, llm=llm))
        self.assertEqual(out['pairing']['expert_llm'],
                         {'paired': 9, 'only_expert': 1, 'only_llm': 1})
        self.assertEqual(rows(out)['kappa_expert_llm']['n'], 9)

    def test_training_split_sentence_raises(self):
        split = DocumentSplit(train_ids=['dtrain'], test_ids=['dtest'])
        doc_of = {s: 'dtest' for s in EXPERT}
        g01.run(random.Random(0), dict(CONFIG, split=split, doc_of=doc_of, n_resamples=10))
        doc_of['s3'] = 'dtrain'
        with self.assertRaises(SplitLeakError):
            g01.run(random.Random(0), dict(CONFIG, split=split, doc_of=doc_of))

    def test_deterministic(self):
        a = serialize(g01.run(random.Random(5), CONFIG))
        self.assertEqual(a, serialize(g01.run(random.Random(5), CONFIG)))

    def test_threshold_hints_both_sides(self):
        out = g01.run(random.Random(0), CONFIG)
        self.assertEqual(out['thresholds_source'], 'proposed')
        self.assertEqual(rows(out)['kappa_expert_llm']['verdict_hint'], 'meets')  # 0.697 >= 0.6
        strict = dict(CONFIG, thresholds={'kappa_expert_llm': 0.7, 'kappa_expert_self': 0.7,
                                          'other_share': 0.3})
        out = g01.run(random.Random(0), strict)
        self.assertEqual(out['thresholds_source'], 'config')
        r = rows(out)
        self.assertEqual(r['kappa_expert_llm']['verdict_hint'], 'misses')
        self.assertEqual(r['other_share_llm']['verdict_hint'], 'meets')  # 0.3 <= 0.3
        self.assertNotIn('status', out)

    def test_run_gate_refuses_without_preregistration(self):
        with tempfile.TemporaryDirectory() as root, self.assertRaises(PreregistrationError):
            run_gate(g01.run, seed=0, config=CONFIG, preregistration_root=root)

    def test_thresholds_none_gives_no_hint(self):
        out = g01.run(random.Random(0), dict(CONFIG, thresholds=None))
        self.assertEqual(out['thresholds_source'], 'none')
        self.assertIsNone(out['thresholds'])
        self.assertEqual({r['verdict_hint'] for r in out['metrics']}, {'n/a'})

    def test_other_share_over_paired_ids(self):
        # extra expert-only 'other' sentences must not move the paired share
        expert = dict(EXPERT, x1='other', x2='other')
        llm = dict(LLM, y1='claim')
        r = rows(g01.run(random.Random(0), dict(CONFIG, expert=expert, llm=llm)))
        self.assertAlmostEqual(r['other_share_expert']['value'], 0.2)
        self.assertEqual(r['other_share_expert']['n'], 10)
        self.assertEqual(r['other_share_expert']['method'], 'proportion_paired')
        self.assertAlmostEqual(r['other_share_expert']['value_all_labelled'], 4 / 12, places=6)
        self.assertEqual(r['other_share_expert']['n_all_labelled'], 12)
        self.assertAlmostEqual(r['other_share_llm']['value'], 0.3)
        self.assertAlmostEqual(r['other_share_llm']['value_all_labelled'], 3 / 11, places=6)

    def test_no_bootstrap_method_without_resamples(self):
        r = rows(g01.run(random.Random(0), dict(CONFIG, n_resamples=0)))['kappa_expert_llm']
        self.assertIsNone(r['interval'])
        self.assertNotIn('bootstrap', r['method'])
        self.assertEqual(r['degenerate_resamples'], 0)

    def test_degenerate_resamples_excluded_and_counted(self):
        # expert has one 'other'; llm is all 'claim'. Resamples missing s19 are single-class
        # on both sides (kappa 0/0); all others have kappa 0.
        expert = {f's{i}': 'claim' for i in range(20)}
        expert['s19'] = 'other'
        llm = {f's{i}': 'claim' for i in range(20)}
        r = rows(g01.run(random.Random(3), dict(CONFIG, expert=expert, llm=llm,
                                                n_resamples=200)))['kappa_expert_llm']
        self.assertGreater(r['degenerate_resamples'], 0)
        self.assertEqual(r['interval'], [0.0, 0.0])

    def test_full_sample_single_class_kappa_is_degenerate(self):
        # Every rater uses only 'claim': p_e = 1, kappa undefined (not 1.0 / meets).
        same = {f's{i}': 'claim' for i in range(8)}
        out = g01.run(random.Random(0), dict(CONFIG, expert=same, llm=same,
                                             expert_repeat=same, n_resamples=50))
        for name in ('kappa_expert_llm', 'kappa_expert_self'):
            r = rows(out)[name]
            self.assertIsNone(r['value'], name)
            self.assertIs(r['degenerate'], True, name)
            self.assertEqual(r['degenerate_reason'], 'single_label_expected_agreement_1')
            self.assertIsNone(r['interval'], name)
            self.assertEqual(r['verdict_hint'], 'n/a', name)
            self.assertEqual(r['n'], 8)

    def test_non_degenerate_row_has_no_degenerate_marker(self):
        r = rows(g01.run(random.Random(1), CONFIG))['kappa_expert_llm']
        self.assertNotIn('degenerate', r)
        self.assertNotIn('degenerate_reason', r)

    def test_interval_percentiles_bracket_estimate(self):
        r = rows(g01.run(random.Random(1), CONFIG))['kappa_expert_llm']
        lo, hi = r['interval']
        self.assertLess(lo, r['value'])
        self.assertGreater(hi, r['value'])
        self.assertLessEqual(hi, 1.0)


if __name__ == '__main__':
    unittest.main()
