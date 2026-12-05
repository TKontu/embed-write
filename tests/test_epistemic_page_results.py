"""The page results of EP-33 (experiments.epistemic_page_results). LLM-built synthetic data only; no corpus."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments import epistemic_page_results as pr


def rival(matched, removed=None):
    return {'matched': {'auc': matched, 'ci': [None, None], 'n': 400},
            'removed': {'auc': removed, 'ci': [None, None], 'n': 400}}


def run32():
    t1 = {'raw': {'auc': 0.7262, 'ci': [0.7036, 0.7406], 'n': 1443, 'n_reference': 17134}, 'pass': True, 'failed': [],
          'rivals': {'length': rival(0.7148, 0.7124), 'modal word': rival(0.7059, 0.7062), 'past tense': rival(0.72, None)}}
    obl = {'raw': {'auc': 0.6892, 'ci': [0.66, 0.71], 'n': 912, 'n_reference': 17134}, 'pass': True, 'failed': [],
           'rivals': {'length': rival(0.68, 0.67)}}
    t2 = {'pass': True, 'frozen': 'distinct', 'not_distinct': [], 'undecided_or_too_few': ['all_writers']}
    return {'freeze_sha256': 'b' * 64, 't1': {'general_particular': t1, 'prescriptive_descriptive': obl},
            't2': {'general_particular': t2, 'prescriptive_descriptive': {'pass': False, 'frozen': 'not distinct',
                                                                           'not_distinct': ['x'], 'undecided_or_too_few': []}}}


class FiguresTests(unittest.TestCase):
    def test_figures_are_copied_with_the_lowest_rival_named(self):
        got = pr.copy_figures(run32(), 'general_particular')
        self.assertEqual(got['t1']['raw'], {'auc': 0.7262, 'ci': [0.7036, 0.7406], 'n': 1443, 'n_reference': 17134})
        self.assertEqual(got['t1']['lowest_rival'], {'auc': 0.7059, 'rival': 'modal word', 'form': 'matched'})
        self.assertTrue(got['t1']['pass'])
        self.assertEqual(got['t2'], {'pass': True, 'answer': 'distinct', 'not_distinct_in': [], 'undecided_in': ['all_writers']})

    def test_outcome_follows_the_stopping_rule(self):
        self.assertEqual(pr.outcome(True, True, 'open'), 'detector')
        self.assertEqual(pr.outcome(True, True, 'failed'), 'detector')
        self.assertEqual(pr.outcome(True, True, 'passed'), 'score')
        self.assertEqual(pr.outcome(False, True, 'passed'), 'parked')
        self.assertEqual(pr.outcome(True, False, 'open'), 'marker score only (word list)')


class LevelTests(unittest.TestCase):
    def test_level_is_the_median_of_the_documents_own_reference(self):
        score = np.array([1., 2., 3., 10., 0., 5., 4.])
        reference = np.array([True, True, True, False, False, False, False])
        doc = np.array([5, 5, 5, 5, 5, 8, 8])
        agree, level = pr.agrees(score, reference, doc)
        self.assertEqual(level[3], 2.0)
        self.assertEqual(agree.tolist(), [False, True, True, True, False, False, False])
        self.assertTrue(np.isnan(level[5]))  # no reference sentence in document 8: never in the detector's set

    def test_family_table_counts_marked_and_removed(self):
        fam = np.array([[1, 0], [1, 1], [0, 1], [0, 1], [0, 0]], bool)
        group = np.array([True, True, True, True, False])
        agree = np.array([True, False, True, False, True])
        got = pr.family_table(fam, ('a', 'b'), group, agree)
        self.assertEqual(got['families'][0], {'family': 'a', 'marked': 2, 'removed': 1, 'removed_share': 0.5})
        self.assertEqual(got['families'][1], {'family': 'b', 'marked': 3, 'removed': 2, 'removed_share': 0.6667})
        self.assertEqual(got['all'], {'marked': 4, 'removed': 2, 'removed_share': 0.5})


class SampleTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.n = 400
        self.fam = np.zeros((self.n, 3), bool)
        self.fam[np.arange(self.n), rng.integers(0, 3, self.n)] = True
        self.doc = rng.integers(0, 30, self.n)
        self.pool = rng.random(self.n) < 0.6

    def test_seeded_spread_and_capped(self):
        taken = set()
        rows = pr.draw(self.pool, self.fam, self.doc, 12, 7, taken)
        self.assertEqual(rows, pr.draw(self.pool, self.fam, self.doc, 12, 7, set()))
        self.assertEqual(len(rows), 12)
        self.assertTrue(all(self.pool[rows]))
        self.assertLessEqual(max(np.bincount(self.doc[rows])), 2)
        per = self.fam[rows].sum(axis=0)
        self.assertTrue(all(per >= 3), per)
        self.assertEqual(taken, set(rows))
        again = pr.draw(self.pool, self.fam, self.doc, 6, 8, taken)
        self.assertFalse(set(again) & set(rows))

    def test_too_few_returns_what_there_is(self):
        pool = np.zeros(self.n, bool)
        pool[:3] = True
        self.assertLessEqual(len(pr.draw(pool, self.fam, self.doc, 12, 7, set())), 3)


class FreezeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.inputs = {}
        for name in ('a.json', 'b.npy'):
            p = self.root / name
            p.write_bytes(name.encode())
            self.inputs[name] = p
        self.out = self.root / 'out'

    def test_freeze_once_and_write_refused_without_or_against_it(self):
        with self.assertRaises(SystemExit):
            pr.check_freeze(self.out, self.inputs)
        record = pr.freeze_inputs(self.out, self.inputs)
        self.assertIn('level', record)
        self.assertIn('sample', record)
        self.assertEqual(record['sample']['seed'], pr.SEED)
        with self.assertRaises(SystemExit):
            pr.freeze_inputs(self.out, self.inputs)
        pr.check_freeze(self.out, self.inputs)
        self.inputs['a.json'].write_text('changed')
        with self.assertRaises(SystemExit):
            pr.check_freeze(self.out, self.inputs)


class TestsInputTests(unittest.TestCase):
    def test_tracked_t3_t4_input(self):
        got = pr.tests_input()
        self.assertEqual(got['general_particular']['t3']['state'], 'open')
        self.assertEqual(got['attribution_frame']['t3']['state'], 'failed')
        self.assertEqual({got[d]['t4']['state'] for d in got}, {'not decided'})

    def test_t4_carries_the_ep31_reading_without_a_position_figure(self):
        got = pr.tests_input()
        g, f = got['general_particular']['t4']['basis'], got['attribution_frame']['t4']['basis']
        for basis in (g, f):
            for s in ('EP-31', 'frame version 2', 'LLM-built', '10 of 10', 'sixteen surface cues', 'full vectors',
                      'provisional', 'at least 8 of 10', 'description rows are not read'):
                self.assertIn(s, basis)
            self.assertNotIn('still running', basis)
            self.assertNotIn('Spearman', basis)
        self.assertIn('0.009 to 0.014', g); self.assertIn('0.001 to 0.002', g)
        self.assertIn('0.010 to 0.016', f); self.assertIn('-0.002 to 0.001', f)
        self.assertEqual(g.replace('0.009 to 0.014', 'X').replace('0.001 to 0.002', 'Y'),
                         f.replace('0.010 to 0.016', 'X').replace('-0.002 to 0.001', 'Y'))

    def test_frame_t3_says_who_read_and_on_which_frame(self):
        basis = pr.tests_input()['attribution_frame']['t3']['basis']
        self.assertIn('LLM readers', basis); self.assertIn('not the expert', basis); self.assertIn('frame version 2', basis)

    def test_not_decided_is_an_allowed_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = json.loads(pr.TESTS.read_text())
            data['general_particular']['t4']['state'] = 'unknown'
            path = Path(tmp) / 't.json'; path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                pr.tests_input(path)


class SecondWriteTextTests(unittest.TestCase):
    def test_version_and_run(self):
        self.assertEqual((pr.VERSION, pr.RUN), (4, 'page-r313-2'))

    def test_reason_names_t3_and_t4_as_they_stand(self):
        t = pr.tests_input()
        g = pr.outcome_reason('detector', t['general_particular'])
        f = pr.outcome_reason('detector', t['attribution_frame'])
        self.assertIn('T3 is open', g); self.assertIn('T3 failed', f)
        for r in (g, f):
            self.assertIn('T4 is not decided', r); self.assertIn('T1 and T2 pass', r)
            self.assertIn('only where a marker fires and the direction agrees', r)

    def test_reference_named_in_full(self):
        full = 'marker-free and without a past auxiliary or a negation'
        self.assertIn(full, pr.LEVEL['rule'])
        self.assertTrue(any(full in c for c in pr.CAVEATS))
        self.assertFalse(any('marker-free sentences' in c for c in pr.CAVEATS))


class ExampleFileTests(unittest.TestCase):
    def test_tracked_example_is_accepted_by_the_module_and_the_page(self):
        data = json.loads(pr.EXAMPLE.read_text())
        pr.check(data)
        from service.review_dimensions import _results
        self.assertEqual(_results(pr.EXAMPLE)['version'], 3)
        v4 = json.loads(json.dumps(data)); v4['version'] = 4
        for d in v4['dimensions']:
            d['t4']['state'] = 'not decided'
        pr.check(v4)
        self.assertIn('synthetic', data['basis']['built_by'].lower())

    def test_check_refuses_window_figures_repeats_and_pole_measured(self):
        base = json.loads(pr.EXAMPLE.read_text())
        bad = []
        x = json.loads(json.dumps(base)); x['dimensions'][0]['window_figures'] = {}; bad.append(x)
        x = json.loads(json.dumps(base)); x['dimensions'][1]['examples'][0]['text'] = x['dimensions'][0]['examples'][0]['text']; bad.append(x)
        x = json.loads(json.dumps(base)); x['dimensions'][0]['examples'][0]['pole_measured'] = True; bad.append(x)
        x = json.loads(json.dumps(base)); x['level']['provisional'] = False; bad.append(x)
        x = json.loads(json.dumps(base)); x['dimensions'][0]['examples'][0]['kind'] = 'free_high'; bad.append(x)
        for i, data in enumerate(bad):
            with self.subTest(i=i), self.assertRaises(ValueError):
                pr.check(data)


if __name__ == '__main__':
    unittest.main()
