"""EP-05 critic pilot: sample, freeze, label, report on synthetic data and a fake provider; offline."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments import epistemic_critic as ec
from experiments.trial_provider import TrialProviderError


class Draw(unittest.TestCase):
    def test_cap_per_document_and_seeded(self):
        doc = np.repeat(np.arange(30), [200] + [10] * 29)
        rows = np.arange(len(doc))
        got = ec.draw(rows, doc, 100, 0.05, 7)
        self.assertEqual(len(got), 100)
        self.assertEqual(len(set(got.tolist())), 100)
        self.assertLessEqual(np.bincount(doc[got]).max(), 5)
        self.assertTrue(np.array_equal(got, ec.draw(rows, doc, 100, 0.05, 7)))
        self.assertFalse(np.array_equal(got, ec.draw(rows, doc, 100, 0.05, 8)))

    def test_refuses_when_cap_cannot_be_met(self):
        doc = np.repeat(np.arange(3), 50)
        with self.assertRaises(SystemExit):
            ec.draw(np.arange(150), doc, 100, 0.05, 7)


class Neighbourhood(unittest.TestCase):
    def test_same_document_and_heading_up_to_three(self):
        place = {i: ('d1', 'h1') for i in range(0, 10)} | {i: ('d1', 'h2') for i in range(10, 14)} | {
            i: ('d2', 'h1') for i in range(14, 20)}
        self.assertEqual(ec.neighbourhood(5, place, 3), [2, 3, 4, 5, 6, 7, 8])
        self.assertEqual(ec.neighbourhood(9, place, 3), [6, 7, 8, 9])
        self.assertEqual(ec.neighbourhood(13, place, 3), [10, 11, 12, 13])
        self.assertEqual(ec.neighbourhood(14, place, 3), [14, 15, 16, 17])

    def test_passage_marks_the_claim(self):
        text = ec.passage(['a.', 'b.', 'c.'], 1)
        self.assertIn('>>> b. <<<', text)
        self.assertEqual(text.count('>>>'), 1)


class Parse(unittest.TestCase):
    def test_labels(self):
        self.assertEqual(ec.parse('grounds_not_given'), 'grounds_not_given')
        self.assertEqual(ec.parse('Answer: Grounds_Given.'), 'grounds_given')
        self.assertEqual(ec.parse('not_a_claim'), 'not_a_claim')
        self.assertIsNone(ec.parse('grounds_given or grounds_not_given'))
        self.assertIsNone(ec.parse('no idea'))


def items(n=6):
    return [{'item': f'u{i}', 'doc': i % 3, 'passage': f'synthetic {i}'} for i in range(n)]


class FakeModel:
    def __init__(self, provider, replies, fail=0, retryable=True):
        self.provider, self.model_id, self.replies = provider, provider + '-id', replies
        self.fail, self.retryable, self.calls = fail, retryable, 0

    def __call__(self, prompt, temperature=None):
        assert temperature == 0
        self.calls += 1
        if self.fail:
            self.fail -= 1
            raise TrialProviderError('fake failure', retryable=self.retryable)
        return self.replies(prompt)


class Label(unittest.TestCase):
    def test_one_call_per_item_and_model_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / 'labels.jsonl'
            a = FakeModel('minimax', lambda p: 'grounds_given')
            b = FakeModel('deepseek', lambda p: 'not_a_claim')
            got = ec.label_items(items(), {'minimax': a, 'deepseek': b}, log, 'h', max_calls=900)
            self.assertEqual((a.calls, b.calls, got['calls']), (6, 6, 12))
            again = ec.label_items(items(), {'minimax': a, 'deepseek': b}, log, 'h', max_calls=900)
            self.assertEqual((a.calls, b.calls, again['new_calls'], again['calls']), (6, 6, 0, 12))
            done = ec.read_labels(log, 'h')
            self.assertEqual(done[('u0', 'minimax')], 'grounds_given')

    def test_cap_counts_every_attempt(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / 'labels.jsonl'
            a = FakeModel('minimax', lambda p: 'grounds_given')
            b = FakeModel('deepseek', lambda p: 'grounds_given')
            got = ec.label_items(items(), {'minimax': a, 'deepseek': b}, log, 'h', max_calls=7, prior_calls=2)
            self.assertEqual(a.calls + b.calls, 5)
            self.assertTrue(got['stopped_at_cap'])

    def test_retries_bounded_and_failure_kept(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / 'labels.jsonl'
            a = FakeModel('minimax', lambda p: 'grounds_given', fail=100)
            b = FakeModel('deepseek', lambda p: 'grounds_given', fail=1)
            got = ec.label_items(items(2), {'minimax': a, 'deepseek': b}, log, 'h', max_calls=900)
            self.assertEqual(a.calls, 2 * ec.ATTEMPTS)
            self.assertEqual(b.calls, 3)
            self.assertEqual(got['failed'], 2)
            # a resume tries the failed items again, within the same bound
            a.fail = 0
            ec.label_items(items(2), {'minimax': a, 'deepseek': b}, log, 'h', max_calls=900)
            self.assertEqual(ec.read_labels(log, 'h')[('u1', 'minimax')], 'grounds_given')

    def test_not_retryable_stops_at_once(self):
        with tempfile.TemporaryDirectory() as d:
            a = FakeModel('minimax', lambda p: 'x', fail=100, retryable=False)
            b = FakeModel('deepseek', lambda p: 'grounds_given')
            ec.label_items(items(1), {'minimax': a, 'deepseek': b}, Path(d) / 'l.jsonl', 'h', max_calls=900)
            self.assertEqual(a.calls, 1)

    def test_other_prompt_hash_is_not_reused(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / 'labels.jsonl'
            a, b = FakeModel('minimax', lambda p: 'grounds_given'), FakeModel('deepseek', lambda p: 'grounds_given')
            ec.label_items(items(2), {'minimax': a, 'deepseek': b}, log, 'h1', max_calls=900)
            self.assertEqual(ec.read_labels(log, 'h2'), {})


class Agreement(unittest.TestCase):
    def test_kappa(self):
        a = ['grounds_given', 'grounds_given', 'grounds_not_given', 'not_a_claim']
        self.assertAlmostEqual(ec.kappa(a, a), 1.0)
        b = ['grounds_not_given', 'grounds_given', 'grounds_given', 'not_a_claim']
        # observed 0.5; expected (2*2 + 1*1 + 1*1) / 16 = 0.375
        self.assertAlmostEqual(ec.kappa(a, b), (0.5 - 0.375) / 0.625)

    def test_agreement_with_interval(self):
        rng = np.random.default_rng(1)
        a = rng.choice(ec.LABELS, 300).tolist()
        b = [x if rng.random() < 0.8 else rng.choice(ec.LABELS) for x in a]
        doc = rng.integers(0, 20, 300)
        got = ec.agreement(a, b, doc)
        self.assertGreater(got['kappa'], 0.5)
        self.assertLess(got['kappa_ci'][0], got['kappa'])
        self.assertGreater(got['kappa_ci'][1], got['kappa'])
        self.assertEqual(got, ec.agreement(a, b, doc))  # seeded bootstrap


class Reading(unittest.TestCase):
    def synthetic(self, n=400, docs=20, strength=2.0):
        rng = np.random.default_rng(3)
        doc = np.repeat(np.arange(docs), n // docs)
        y = rng.random(n) < 0.4
        X = rng.normal(size=(n, 8))
        X[:, 0] += strength * y
        base, cues = rng.normal(size=(n, 2)), rng.normal(size=(n, 3))
        rows = {'surface': (X[:, 1:2], None), 'planted': (X[:, :1], None)}
        return y, doc, base, X, cues, rows, rng.normal(size=(8, 40)), rng.normal(size=(n, 2))

    def test_too_few_agreed_items_stops(self):
        y, doc, base, X, cues, rows, rnd, markers = self.synthetic()
        y[:] = False
        y[:10] = True
        got = ec.ep23(y, doc, base, X, cues, rows, rnd, markers, seeds=((201, 301),))
        self.assertEqual(got['reading'], 'not decided, too few agreed items')
        self.assertNotIn('rows', got)

    def test_reads_rows_after_the_ceiling(self):
        y, doc, base, X, cues, rows, rnd, markers = self.synthetic()
        got = ec.ep23(y, doc, base, X, cues, rows, rnd, markers, seeds=((201, 301), (202, 302)))
        self.assertEqual(list(got['rows']), ['surface', 'planted'])
        self.assertIn(got['ceiling']['reading'], ('helps', 'no gain', 'not decided'))
        self.assertEqual(got['rows']['planted']['reading'], 'helps')
        self.assertTrue(got['rows']['surface']['reading'].startswith(('no gain', 'not decided')))


class Freeze(unittest.TestCase):
    def test_second_freeze_refused_and_plan_inside(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / 'sample.jsonl').write_text('{"item": "u1"}\n')
            (out / 'sample.json').write_text(json.dumps({'sample_sha256': ec.file_sha(out / 'sample.jsonl')}))
            rec = ec.freeze(out, prior_calls=2, inputs={})
            for k in ('sample_sha256', 'prompt', 'prompt_version', 'prompt_sha256', 'models', 'labels',
                      'expected_agreement', 'plan', 'seed', 'frozen_at'):
                self.assertIn(k, rec)
            self.assertTrue(rec['expected_agreement']['reason'])
            self.assertEqual(rec['plan']['fold_seeds'], [list(p) for p in ec.esu.FOLD_SEEDS])
            self.assertEqual(rec['plan']['cues'], list(ec.ea.CUES))
            self.assertEqual(rec['plan']['rows_read'], len(ec.ROWS))
            with self.assertRaises(SystemExit):
                ec.freeze(out, prior_calls=2, inputs={})

    def test_label_refused_without_freeze(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                ec.check_frozen(Path(d))


if __name__ == '__main__':
    unittest.main()
