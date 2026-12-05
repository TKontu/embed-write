"""The level table of EP-06 (experiments.epistemic_level_table). LLM-built synthetic data only; no corpus."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments import epistemic_level_table as lt
from experiments import epistemic_page_results as pr


def two_documents():
    # document 0: reference scores 0, 1, 2, 3, 4 (25th 1, median 2, 75th 3); document 1 has no reference sentence
    score = np.array([0, 1, 2, 3, 4, 0.5, 1.5, 2.5, 3.5, 9.0])
    reference = np.arange(10) < 5
    doc = (np.arange(10) == 9).astype(int)
    group = ~reference
    fam = np.zeros((10, 2), bool)
    fam[[5, 6], 0] = True
    fam[[7, 8, 9], 1] = True
    return score, reference, doc, group, fam


class CandidatesTests(unittest.TestCase):
    def test_the_four_candidates_are_fixed(self):
        self.assertEqual([c['id'] for c in lt.CANDIDATES], ['none', 'p25', 'median', 'p75'])
        self.assertEqual([c['percentile'] for c in lt.CANDIDATES], [None, 25, 50, 75])

    def test_no_level_removes_nothing(self):
        score, reference, doc, group, fam = two_documents()
        agree, level = lt.levels(score, reference, doc, None)
        self.assertTrue(agree.all())
        self.assertTrue(np.isnan(level).all())

    def test_percentile_levels_per_document(self):
        score, reference, doc, _, _ = two_documents()
        for q, want in ((25, 1.0), (50, 2.0), (75, 3.0)):
            agree, level = lt.levels(score, reference, doc, q)
            self.assertEqual(level[5], want)
            self.assertTrue(np.isnan(level[9]))
            self.assertFalse(agree[9])  # no reference in its document: removed, as on the page

    def test_median_equals_the_page_rule(self):
        rng = np.random.default_rng(3)
        score = rng.normal(size=500)
        reference = rng.random(500) < 0.4
        doc = rng.integers(0, 7, 500)
        a, la = lt.levels(score, reference, doc, 50)
        b, lb = pr.agrees(score, reference, doc)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(np.nan_to_num(la, nan=-99), np.nan_to_num(lb, nan=-99))

    def test_table_counts_per_family_and_candidate(self):
        score, reference, doc, group, fam = two_documents()
        got = lt.table(score, reference, doc, group, fam, ['a', 'b'])
        self.assertEqual(got['none']['all'], {'marked': 5, 'removed': 0, 'removed_share': 0.0})
        # p25 (level 1): removed 0.5 and the no-reference row; median (2): 0.5, 1.5, no-ref; p75 (3): 0.5, 1.5, 2.5, no-ref
        self.assertEqual([got[c]['all']['removed'] for c in ('p25', 'median', 'p75')], [2, 3, 4])
        self.assertEqual(got['median']['families'][0], {'family': 'a', 'marked': 2, 'removed': 2, 'removed_share': 1.0})
        self.assertEqual(got['median']['families'][1], {'family': 'b', 'marked': 3, 'removed': 1, 'removed_share': 0.3333})
        self.assertEqual(got['median']['no_level'], 1)
        self.assertEqual(got['p75']['kept_after'], 1)

    def test_removed_never_falls_as_the_level_rises(self):
        rng = np.random.default_rng(5)
        score = rng.normal(size=800)
        reference = rng.random(800) < 0.5
        doc = rng.integers(0, 9, 800)
        group = ~reference & (rng.random(800) < 0.5)
        fam = rng.random((800, 3)) < 0.5
        got = lt.table(score, reference, doc, group, fam & group[:, None], ['x', 'y', 'z'])
        removed = [got[c['id']]['all']['removed'] for c in lt.CANDIDATES]
        self.assertEqual(removed, sorted(removed))


class FreezeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        d = Path(self.tmp.name)
        (d / 'a.txt').write_text('a')
        self.inputs = {'a': d / 'a.txt'}
        self.out = d / 'out'

    def test_freeze_holds_the_candidates_and_no_share(self):
        rec = lt.freeze(self.out, self.inputs)
        on_disk = json.loads((self.out / 'freeze.json').read_text())
        self.assertEqual(on_disk['candidates'], lt.CANDIDATES)
        self.assertEqual(on_disk['expected_median'], lt.EXPECTED_MEDIAN)
        self.assertNotIn('removed', json.dumps(on_disk['candidates']))
        self.assertIn('frozen_at', rec)

    def test_second_freeze_is_refused(self):
        lt.freeze(self.out, self.inputs)
        with self.assertRaises(SystemExit):
            lt.freeze(self.out, self.inputs)

    def test_run_without_freeze_is_refused(self):
        with self.assertRaises(SystemExit):
            lt.check_freeze(self.out, self.inputs)

    def test_changed_input_is_refused(self):
        lt.freeze(self.out, self.inputs)
        self.inputs['a'].write_text('b')
        with self.assertRaises(SystemExit):
            lt.check_freeze(self.out, self.inputs)

    def test_median_mismatch_is_refused(self):
        tab = {'median': {'all': {'marked': 1443, 'removed': 301}}}
        with self.assertRaises(SystemExit):
            lt.check_median({'general_particular': tab}, {'general_particular': {'marked': 1443, 'removed': 302}})
        lt.check_median({'general_particular': {'median': {'all': {'marked': 1443, 'removed': 302}}}},
                        {'general_particular': {'marked': 1443, 'removed': 302}})


if __name__ == '__main__':
    unittest.main()
