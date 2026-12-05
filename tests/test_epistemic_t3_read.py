"""EP-39 T3 and level read: synthetic data and a fake provider only; no network, no corpus."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments import epistemic_t3_read as t3
from experiments import trial_provider as tp

G, F = t3.GENERAL, t3.FRAME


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


def _row(rate, usable, yes=None):
    return {'usable': usable, 'rate': rate}


def _pair(a, b, ua=30, ub=30):
    return {'minimax': _row(a, ua), 'deepseek': _row(b, ub)}


class SampleTests(unittest.TestCase):
    def test_top_mask_is_the_top_fiftieth(self):
        score = np.arange(200.0)[::-1]
        top = t3.top_mask(score)
        self.assertEqual(int(top.sum()), 4)
        self.assertTrue(top[:4].all())

    def test_choose_takes_all_when_few(self):
        rows, how = t3.choose(np.array([5, 3]), np.array([0, 0]), 30, 1)
        self.assertEqual((rows.tolist(), how), ([3, 5], 'all'))

    def test_choose_capped_then_uncapped(self):
        rows, how = t3.choose(np.arange(100), np.arange(100), 30, 1)
        self.assertEqual((len(rows), how), (30, 'capped'))
        rows, how = t3.choose(np.arange(100), np.zeros(100, int), 30, 1)  # one document cannot fill under the cap
        self.assertEqual((len(set(rows.tolist())), how), (30, 'uncapped'))
        self.assertEqual(rows.tolist(), t3.choose(np.arange(100), np.zeros(100, int), 30, 1)[0].tolist())

    def test_pools(self):
        n = 100
        score = {G: np.arange(n, dtype=float), F: -np.arange(n, dtype=float)}
        free = np.zeros(n, bool)
        free[[0, 1, 98, 99]] = True
        group = np.zeros(n, bool)
        group[10:20] = True
        agree = np.zeros(n, bool)
        agree[10:15] = True
        p = t3.pools(score, free, group, agree)
        self.assertEqual(p[f'{G}/top'].tolist(), [98, 99])
        self.assertEqual(p[f'{G}/control'].tolist(), [0, 1])
        self.assertEqual(p[f'{F}/top'].tolist(), [0, 1])
        self.assertEqual(p['level/kept'].tolist(), list(range(10, 15)))
        self.assertEqual(p['level/removed'].tolist(), list(range(15, 20)))

    def test_items_keep_a_row_in_two_groups_and_never_send_the_group(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / 'u.jsonl'
            with f.open('w') as fh:
                for i, doc in enumerate([0, 0, 0, 1]):
                    fh.write(json.dumps({'doc': doc, 'text': f's{i}'}) + '\n')
            items = t3.make_items(f, {f'{G}/control': [2], f'{F}/control': [2], 'level/kept': [3]})
        self.assertEqual(len(items), 3)
        two = [it for it in items if it['row'] == 2]
        self.assertEqual({it['detector'] for it in two}, {G, F})
        self.assertEqual((two[0]['before'], two[0]['after']), ('s1', ''))  # row 3 is another document
        lvl = next(it for it in items if it['row'] == 3)
        self.assertEqual(lvl['detector'], G)
        for it in items:
            text = t3.prompt(it)
            self.assertIn('>>> s', text)
            self.assertNotIn('control', text)
            self.assertNotIn('level', text)
            self.assertIn(t3.QUESTIONS[it['detector']], text)


class RuleTests(unittest.TestCase):
    def test_t3(self):
        self.assertEqual(t3.decide_t3(_pair(0.9, 0.9), _pair(0.1, 0.1), 19)['reading'], 'CANNOT BE READ')
        self.assertEqual(t3.decide_t3(_pair(0.7, 0.8), _pair(0.1, 0.1), 300)['reading'], 'PASS')
        self.assertEqual(t3.decide_t3(_pair(0.6, 0.9), _pair(0.1, 0.1), 300)['reading'], 'FAIL')
        self.assertEqual(t3.decide_t3(_pair(0.7, 0.8), _pair(0.8, 0.1), 300)['reading'], 'NOT DECIDED')
        self.assertEqual(t3.decide_t3(_pair(0.9, 0.9, ub=19), _pair(0.1, 0.1), 300)['reading'], 'NOT DECIDED')
        self.assertEqual(t3.decide_t3(_pair(0.5, 0.9, ub=19), _pair(0.1, 0.1), 300)['reading'], 'FAIL')
        self.assertEqual(t3.decide_t3(_pair(2 / 3, 2 / 3), _pair(0.1, 0.1), 300)['reading'], 'PASS')

    def _items(self, kept_yes, removed_yes, n=60):
        items, got = [], {}
        for g, yes in (('level/kept', kept_yes), ('level/removed', removed_yes)):
            for k in range(n):
                it = {'item': f'{g}{k}', 'group': g, 'doc': k}
                items.append(it)
                for p in t3.MODELS:
                    got[(it['item'], p)] = 'yes' if k < yes else 'no'
        return items, got

    def test_level_median_when_kept_read_clearly_more_general(self):
        items, got = self._items(50, 25)
        s = t3.summarise(items, got, {f'{G}/top': 0, f'{F}/top': 0})
        self.assertEqual(s['level']['reading'], 'MEDIAN')
        self.assertAlmostEqual(s['level']['gaps']['minimax'], 25 / 60)
        self.assertGreater(s['level']['pooled']['ci'][0], 0)
        self.assertEqual(s['t3'][G]['reading'], 'CANNOT BE READ')

    def test_level_marker_alone_when_gap_small(self):
        items, got = self._items(45, 40)
        self.assertEqual(t3.summarise(items, got, {f'{G}/top': 0, f'{F}/top': 0})['level']['reading'], 'MARKER ALONE')

    def test_tally_counts_unsure_as_not_usable(self):
        items = [{'item': 'a', 'group': 'x'}, {'item': 'b', 'group': 'x'}]
        got = {('a', 'minimax'): 'yes', ('a', 'deepseek'): 'yes', ('b', 'minimax'): 'unsure', ('b', 'deepseek'): 'no'}
        row = t3.tally(items, got, 'x')
        self.assertEqual((row['minimax']['usable'], row['minimax']['rate']), (1, 1.0))
        self.assertEqual((row['deepseek']['usable'], row['deepseek']['rate']), (2, 0.5))
        self.assertEqual((row['agreed'], row['agreed_yes'], row['raw_agreement']), (1, 1, 0.5))


class FlowTests(unittest.TestCase):
    def _out(self, d):
        out = Path(d)
        items = [{'item': f'i{k:03d}', 'row': k, 'doc': 0, 'group': g, 'detector': t3.detector_of(g), 'before': '',
                  'sentence': f's{k}', 'after': ''} for k, g in enumerate(t3.GROUPS)]
        with (out / 'sample.jsonl').open('w') as fh:
            for it in items:
                fh.write(json.dumps(it) + '\n')
        from experiments import epistemic_corpus as ec
        (out / 'sample.json').write_text(json.dumps({'sample_sha256': ec.sha256(out / 'sample.jsonl'), 'inputs': {},
                                                     'population': {g: 1 for g in t3.GROUPS}}))
        return out, items

    def test_label_before_freeze_refused_and_one_freeze(self):
        with tempfile.TemporaryDirectory() as d:
            out, _ = self._out(d)
            with self.assertRaises(SystemExit):
                t3.check_frozen(out)
            frozen = t3.freeze(None, out, 0)
            self.assertIn('t3', frozen['rules'])
            self.assertIn('level', frozen['rules'])
            with self.assertRaises(SystemExit):
                t3.freeze(None, out, 0)
            (out / 'sample.jsonl').write_text('changed\n')
            with self.assertRaises(SystemExit):
                t3.check_frozen(out)

    def test_label_cap_resume_and_report(self):
        with tempfile.TemporaryDirectory() as d:
            out, items = self._out(d)
            t3.freeze(None, out, 0)
            log = out / 'labels.jsonl'
            models = {'minimax': FakeModel('Yes.'), 'deepseek': FakeModel('no', fail=1)}
            got = t3.label_items(items, models, log, t3.PROMPTS_SHA256, max_calls=5, backoff=0)
            self.assertTrue(got['stopped_at_cap'])
            self.assertEqual(got['calls'], 5)
            got = t3.label_items(items, models, log, t3.PROMPTS_SHA256, max_calls=100, backoff=0)
            self.assertEqual(got['answered'], 2 * len(items))
            self.assertEqual(got['calls'], 2 * len(items) + 1)  # the failed attempt counts
            self.assertTrue(any(t3.QUESTIONS[F] in p for p in models['minimax'].prompts))
            res = t3.report(out)
            self.assertEqual(res['calls']['sent'], 2 * len(items) + 1)
            self.assertEqual(res['groups']['level/kept']['minimax']['rate'], 1.0)
            self.assertEqual(res['groups']['level/kept']['deepseek']['rate'], 0.0)
            self.assertEqual(res['t3'][G]['reading'], 'CANNOT BE READ')


if __name__ == '__main__':
    unittest.main()
