"""EP-32: tests T1 and T2 of D-029 under the fixed rival list (synthetic data only; no corpus)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from experiments import epistemic_rivals as er
from experiments import epistemic_stats as es


def synthetic(seed=0, planted=False, n=8000, docs=20):
    """One judged group, a reference and the rival cues. ``planted``: the group's sentences all carry quotation marks and
    the score follows the quotation marks alone; otherwise the score follows the group and the cues are independent."""
    rng = np.random.default_rng(seed)
    doc = rng.integers(0, docs, n)
    words = rng.integers(8, 40, n)
    group = rng.random(n) < .15
    reference = ~group & (rng.random(n) < .7)
    cues = {name: rng.random(n) < .2 for name in er.BINARY}
    cues['determiner share'] = rng.random(n) * .3
    if planted:
        cues['quotation marks'] = group | (rng.random(n) < .2)
        score = rng.normal(size=n) + 1.5 * cues['quotation marks']
    else:
        score = rng.normal(size=n) + 1.2 * group
    return {'score': score, 'group': group, 'reference': reference, 'doc': doc, 'words': words, 'cues': cues,
            'marked': group}


class CueTest(unittest.TestCase):
    def test_rules_from_text(self):
        got = er.cues('We stated that “this must not” happen to the cat.')
        self.assertTrue(got['first person'] and got['quotation marks'] and got['negation'] and got['past tense'])
        self.assertTrue(got['modal word'])
        self.assertAlmostEqual(got['determiner share'], 3 / 10)
        plain = er.cues('A cat sits on mats.')
        self.assertFalse(any(plain[k] for k in er.BINARY))

    def test_apostrophe_is_not_a_quotation_mark(self):
        self.assertFalse(er.cues('It’s the writer’s view.')['quotation marks'])
        self.assertTrue(er.cues('He wrote "so".')['quotation marks'])

    def test_past_tense_stoplist(self):
        self.assertFalse(er.cues('We need speed indeed.')['past tense'])
        self.assertTrue(er.cues('They tested it.')['past tense'])


class T1Test(unittest.TestCase):
    draws = es.document_draws(20, 200, 1)

    def table(self, data):
        return er.t1_table(data['score'], data['group'], data['reference'], data['marked'], data['doc'], data['words'],
                           data['cues'], self.draws)

    def test_rival_list_is_fixed(self):
        got = self.table(synthetic())
        self.assertEqual(tuple(got['rivals']), er.RIVALS)

    def test_planted_cue_fails_under_rivals(self):
        got = self.table(synthetic(planted=True))
        self.assertGreaterEqual(got['raw']['auc'], .65)  # the raw figure alone would pass
        q = got['rivals']['quotation marks']
        self.assertLess(q['matched']['auc'], .6)
        self.assertFalse(got['pass'])
        self.assertIn('quotation marks', got['failed'])

    def test_real_signal_passes(self):
        got = self.table(synthetic())
        self.assertTrue(got['pass'], got['failed'])
        for name, r in got['rivals'].items():
            with self.subTest(rival=name):
                self.assertFalse(r['reopens'])
                self.assertGreaterEqual(r['matched']['auc'], .6)

    def test_rival_further_than_own_group_reopens(self):
        data = synthetic()
        data['score'] = data['score'] + 2.5 * data['cues']['negation']
        got = self.table(data)
        self.assertTrue(got['rivals']['negation']['reopens'])
        self.assertIn('negation', got['reopened_by'])
        self.assertFalse(got['rivals']['modal word']['reopens'])

    def test_removed_and_matched_reported(self):
        got = self.table(synthetic())
        for name in er.RIVALS:
            r = got['rivals'][name]
            self.assertIn('matched', r)
            self.assertIn('removed', r)
            self.assertIn('ci', r['removed'])

    def test_too_few_is_not_tested_and_never_a_pass_alone(self):
        data = synthetic()
        data['cues']['negation'] = data['group'].copy()  # every group sentence negated: removal empties the group
        got = self.table(data)
        self.assertIsNone(got['rivals']['negation']['removed']['auc'])

    def test_floor_on_raw_interval(self):
        data = synthetic()
        data['score'] = np.random.default_rng(3).normal(size=len(data['score'])) + .1 * data['group']
        got = self.table(data)
        self.assertFalse(got['pass'])
        self.assertIn('raw', got['failed'])


class T2Test(unittest.TestCase):
    def test_read(self):
        ok = {'frozen': 'distinct', 'a': 'distinct', 'b': 'undecided'}
        self.assertTrue(er.t2_read(ok)['pass'])
        self.assertFalse(er.t2_read(ok | {'c': 'undecided'})['pass'])
        self.assertFalse(er.t2_read(ok | {'c': 'not distinct'})['pass'])
        self.assertFalse(er.t2_read({'frozen': 'undecided'})['pass'])


def sha(path):
    return er.ec.sha256(path)


class FreezeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        t = self.tmp
        for d in ('units', 'vectors', 'ep17', 'ep30', 'out'):
            (t / d).mkdir()
        files = {'units/units.json': '{}', 'units/units-sentence.jsonl': '', 'vectors/vectors-sentence.npy': 'v',
                 'vectors/vectors-sentence.json': '{}', 'frame.jsonl': 'f', 'ep17/pair-vectors.npy': 'p',
                 'ep17/pair-vectors.json': '{}', 'ep30/run.json': '{}'}
        for n, text in files.items():
            (t / n).write_text(text)
        (t / 'ep30' / 'freeze.json').write_text(json.dumps({
            'vectors': {'sentence': sha(t / 'vectors/vectors-sentence.npy')},
            'unit_files': {'sentence': sha(t / 'units/units-sentence.jsonl')},
            'frame_sha256': sha(t / 'frame.jsonl'),
            'pair_vectors': {n: sha(t / 'ep17' / n) for n in ('pair-vectors.npy', 'pair-vectors.json')},
            'pairs': {'ep21': 'k', 'all_writers': 'k'}, 'rule': json.loads(json.dumps(er.distinct.RULE))}))
        self.paths = {'out': t / 'out', 'units': t / 'units', 'vectors': t / 'vectors', 'frame': t / 'frame.jsonl',
                      'ep17': t / 'ep17', 'ep30': t / 'ep30'}
        for target, value in (('code_files', lambda: {'code.py': 'x'}), ('_pairs_key', lambda: {'ep21': 'k', 'all_writers': 'k'})):
            p = mock.patch.object(er, target, value)
            p.start()
            self.addCleanup(p.stop)

    def test_run_refuses_without_freeze(self):
        with self.assertRaises(SystemExit) as e:
            er.run(self.paths)
        self.assertIn('freeze', str(e.exception))

    def test_freeze_then_check(self):
        rec = er.freeze(self.paths)
        self.assertIn('floors', rec)
        self.assertIn('cue_rules', rec['rule'])
        self.assertEqual(er.check_freeze(self.paths)['rule'], rec['rule'])

    def test_second_freeze_refused(self):
        er.freeze(self.paths)
        (self.paths['out'] / 'run.json').write_text('{}')
        with self.assertRaises(SystemExit) as e:
            er.freeze(self.paths)
        self.assertIn('refused', str(e.exception))

    def test_run_refused_after_a_finished_run(self):
        er.freeze(self.paths)
        (self.paths['out'] / 'run.json').write_text('{}')
        with self.assertRaises(SystemExit) as e:
            er.run(self.paths)
        self.assertIn('run.json', str(e.exception))

    def test_freeze_refuses_vectors_other_than_ep30(self):
        (self.paths['vectors'] / 'vectors-sentence.npy').write_text('other')
        with self.assertRaises(SystemExit):
            er.freeze(self.paths)
        self.assertFalse((self.paths['out'] / 'freeze.json').exists())

    def test_check_refuses_changed_code(self):
        er.freeze(self.paths)
        with mock.patch.object(er, 'code_files', lambda: {'code.py': 'y'}), self.assertRaises(SystemExit):
            er.check_freeze(self.paths)


if __name__ == '__main__':
    unittest.main()
