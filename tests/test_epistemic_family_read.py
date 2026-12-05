"""EP-34 citation-family read: synthetic data and a fake provider only; no network, no corpus."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments import epistemic_family_read as fr
from experiments import epistemic_stats as es
from experiments import trial_provider as tp


class FakeModel:
    def __init__(self, answers, model_id='fake', fail=0, fatal=False):
        self.answers, self.model_id, self.fail, self.fatal, self.prompts = answers, model_id, fail, fatal, []

    def __call__(self, prompt, temperature=None):
        assert temperature == 0
        self.prompts.append(prompt)
        if self.fail:
            self.fail -= 1
            raise tp.TrialProviderError('fake failure', retryable=not self.fatal)
        return self.answers(prompt) if callable(self.answers) else self.answers


def _units(path, rows):
    with open(path, 'w', encoding='utf-8') as fh:
        for doc, text in rows:
            fh.write(json.dumps({'doc': doc, 'text': text}) + '\n')


class GroupTests(unittest.TestCase):
    def test_group_of(self):
        self.assertEqual(fr.group_of(frozenset({'citations'}), True, True), 'citations_only')
        self.assertEqual(fr.group_of(frozenset({'reporting_verbs'}), True, True), 'reporting_verbs_only')
        self.assertIsNone(fr.group_of(frozenset({'citations', 'reporting_verbs'}), True, True))
        self.assertIsNone(fr.group_of(frozenset({'citations'}), False, True))  # not on the frame's marked group
        self.assertEqual(fr.group_of(frozenset(), False, False), 'unmarked')
        self.assertIsNone(fr.group_of(frozenset(), False, True))  # another dimension's marker or a wide family

    def test_pick_caps_documents_and_is_seeded(self):
        groups = np.array(['citations_only'] * 300 + ['unmarked'] * 60 + [None] * 5, dtype=object)
        doc = np.arange(365) % 20
        a, b = fr.pick(groups, doc, {'citations_only': 100, 'unmarked': 30}), fr.pick(groups, doc, {'citations_only': 100, 'unmarked': 30})
        self.assertEqual({k: v.tolist() for k, v in a.items()}, {k: v.tolist() for k, v in b.items()})
        self.assertEqual(len(a['citations_only']), 100)
        self.assertLessEqual(np.bincount(doc[a['citations_only']]).max(), 10)
        self.assertLessEqual(np.bincount(doc[a['unmarked']]).max(), 3)
        self.assertTrue(all(groups[r] == 'unmarked' for r in a['unmarked']))

    def test_pick_refuses_when_cap_cannot_hold(self):
        groups = np.array(['unmarked'] * 40, dtype=object)
        with self.assertRaises(SystemExit):
            fr.pick(groups, np.zeros(40, int), {'unmarked': 30})


class ItemTests(unittest.TestCase):
    def test_items_blind_shuffled_with_context_of_same_document(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'u.jsonl'
            _units(p, [(0, 'a0'), (0, 'a1'), (1, 'b0'), (1, 'b1'), (1, 'b2')])
            items = fr.make_items(p, {'citations_only': np.array([1]), 'unmarked': np.array([2, 3])})
        by_row = {it['row']: it for it in items}
        self.assertEqual((by_row[1]['before'], by_row[1]['sentence'], by_row[1]['after']), ('a0', 'a1', ''))
        self.assertEqual(by_row[2]['before'], '')  # previous row is another document
        self.assertEqual(by_row[3]['after'], 'b2')
        for it in items:
            self.assertNotIn(it['group'], fr.prompt(it))
            self.assertNotIn('citation', fr.prompt(it).lower())
        self.assertEqual(sorted(it['item'] for it in items), ['i000', 'i001', 'i002'])

    def test_parse(self):
        self.assertEqual(fr.parse('Yes.'), 'yes')
        self.assertEqual(fr.parse('**No**'), 'no')
        self.assertEqual(fr.parse('unsure'), 'unsure')
        self.assertIsNone(fr.parse('yes or no'))
        self.assertIsNone(fr.parse('maybe'))


class LabelTests(unittest.TestCase):
    def setUp(self):
        self._backoff, fr.BACKOFF = fr.BACKOFF, 0

    def tearDown(self):
        fr.BACKOFF = self._backoff

    def _items(self, n):
        return [{'item': f'i{k:03d}', 'before': '', 'sentence': f's{k}', 'after': '', 'group': 'unmarked'} for k in range(n)]

    def test_one_answered_call_per_item_and_model_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / 'labels.jsonl'
            models = {'minimax': FakeModel('yes'), 'deepseek': FakeModel('no')}
            got = fr.label_items(self._items(5), models, log, 'h', max_calls=6, prior_calls=2)
            self.assertTrue(got['stopped_at_cap'])
            self.assertEqual(got['calls'], 6)
            got = fr.label_items(self._items(5), models, log, 'h', max_calls=100, prior_calls=2)
            self.assertEqual(got['answered'], 10)
            self.assertEqual(got['calls'], 12)
            self.assertEqual(len(models['minimax'].prompts) + len(models['deepseek'].prompts), 10)
            got = fr.label_items(self._items(5), models, log, 'h', max_calls=100, prior_calls=2)
            self.assertEqual(got['new_calls'], 0)

    def test_retries_bounded_and_counted(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / 'labels.jsonl'
            models = {'minimax': FakeModel('yes', fail=2), 'deepseek': FakeModel('no', fail=5, fatal=True)}
            got = fr.label_items(self._items(1), models, log, 'h', max_calls=50, attempts=3)
            self.assertEqual(got['calls'], 3 + 1)
            self.assertEqual(got['failed'], 1)
            self.assertEqual(got['answered'], 1)
            text = log.read_text()
            self.assertNotIn('s0', text.replace('"s0"', ''))  # no prompt text in the log

    def test_torn_last_line_is_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / 'labels.jsonl'
            log.write_text('{"event": "sent", "item": "i000"\n')
            got = fr.label_items(self._items(1), {'minimax': FakeModel('yes')}, log, 'h', max_calls=10)
            self.assertEqual(got['answered'], 1)


class ReportTests(unittest.TestCase):
    def test_kappa(self):
        self.assertAlmostEqual(fr.kappa(['yes', 'no'] * 5, ['yes', 'no'] * 5), 1.0)
        self.assertAlmostEqual(fr.kappa(['yes', 'no', 'yes', 'no'], ['yes', 'yes', 'no', 'no']), 0.0)

    def _summary(self, cit, rep, unm, n_cit=100):
        def group(rate, n):
            k = round(rate * n)
            return ['yes'] * k + ['no'] * (n - k)
        items, got = [], {}
        for g, labels in (('citations_only', group(cit, n_cit)), ('reporting_verbs_only', group(rep, 30)),
                          ('unmarked', group(unm, 30))):
            for x in labels:
                it = {'item': f'i{len(items):03d}', 'group': g, 'doc': 0}
                items.append(it)
                got[(it['item'], 'minimax')] = got[(it['item'], 'deepseek')] = x
        return fr.summarise(items, got)

    def test_decide_keep_drop_and_not_decided(self):
        self.assertEqual(fr.decide(self._summary(0.8, 0.9, 0.1))['recommendation'], 'keep')
        self.assertEqual(fr.decide(self._summary(0.4, 0.9, 0.1))['recommendation'], 'drop')
        self.assertEqual(fr.decide(self._summary(0.69, 0.9, 0.1))['recommendation'], 'drop')
        self.assertEqual(fr.decide(self._summary(0.7, 0.7, 0.3))['recommendation'], 'keep')
        r = fr.decide(self._summary(0.4, 0.6, 0.1))
        self.assertEqual((r['recommendation'], r['reading']), (None, fr.NOT_SEPARATE))
        self.assertIsNone(fr.decide(self._summary(0.4, 0.9, 0.4))['recommendation'])
        r = fr.decide(self._summary(0.4, 0.9, 0.1, n_cit=49))
        self.assertEqual((r['recommendation'], r['reading']), (None, fr.TOO_FEW))

    def test_summarise_counts_agreement_only_on_same_yes_or_no(self):
        items = [{'item': f'i{k}', 'group': 'citations_only', 'doc': k % 3} for k in range(4)]
        got = {('i0', 'minimax'): 'yes', ('i0', 'deepseek'): 'yes', ('i1', 'minimax'): 'yes', ('i1', 'deepseek'): 'no',
               ('i2', 'minimax'): 'unsure', ('i2', 'deepseek'): 'unsure', ('i3', 'minimax'): None}
        s = fr.summarise(items, got)
        g = s['groups']['citations_only']
        self.assertEqual(g['minimax'], {'yes': 2, 'no': 0, 'unsure': 1, 'unparsed': 1, 'no reply': 0})
        self.assertEqual(g['deepseek']['no reply'], 1)
        self.assertEqual((g['agreed'], g['agreed_yes']), (1, 1))
        self.assertEqual(s['agreement']['items'], 3)
        self.assertAlmostEqual(s['agreement']['raw'], 2 / 3)


class T1Tests(unittest.TestCase):
    def test_three_figures_use_within_auc_unchanged(self):
        rng = np.random.default_rng(0)
        n = 600
        doc = np.repeat(np.arange(6), 100)
        group = rng.random(n) < 0.3
        reference = ~group & (rng.random(n) < 0.8)
        only = group & (rng.random(n) < 0.3)
        any_ = only | (group & (rng.random(n) < 0.1))
        score = rng.normal(size=n) + group * 1.0 - only * 1.0
        draws = es.document_draws(6, 50, 1)
        got = fr.t1_figures(score, group, reference, doc, draws, only, any_)
        a, _ = es.within_auc(score, group, reference, doc, draws)
        self.assertAlmostEqual(got['a_frozen']['auc'], a)
        self.assertEqual(got['b_without_citation_only']['n'], int((group & ~only).sum()))
        self.assertEqual(got['c_without_any_citation']['n'], int((group & ~any_).sum()))
        self.assertGreater(got['b_without_citation_only']['auc'], got['a_frozen']['auc'])


class FreezeTests(unittest.TestCase):
    def test_freeze_once_and_before_labels(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / 'sample.jsonl').write_text('{"item": "i000"}\n')
            (out / 'sample.json').write_text(json.dumps({'sample_sha256': fr.file_sha(out / 'sample.jsonl')}))
            with self.assertRaises(SystemExit):
                fr.check_frozen(out)
            rec = fr.freeze(out, prior_calls=2)
            for key in ('sample_sha256', 'question', 'prompt_version', 'models', 'rule', 'expected', 'removal_plan'):
                self.assertIn(key, rec)
            self.assertEqual(rec['models'], {'minimax': 'MiniMax-M3', 'deepseek': 'deepseek-v4-flash'})
            with self.assertRaises(SystemExit):
                fr.freeze(out, prior_calls=2)
            fr.check_frozen(out)
            (out / 'sample.jsonl').write_text('{"item": "i001"}\n')
            with self.assertRaises(SystemExit):
                fr.check_frozen(out)


if __name__ == '__main__':
    unittest.main()
