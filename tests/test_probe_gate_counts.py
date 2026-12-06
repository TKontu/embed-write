"""Arithmetic the EP-50 note quotes (D-035 item 5): AUC half-width and expected positives."""
import math
import unittest

from experiments.probe_gate_counts import auc_half_width, expected_positives, per_document


class ProbeGateCountsTests(unittest.TestCase):
    def test_half_width_hanley_mcneil(self):
        # AUC 0.5: q1 = 1/3, q2 = 1/3, var = (0.25 + (p-1)/12 + (n-1)/12) / (p n)
        p, n = 100, 100
        var = (0.25 + 99 / 12 + 99 / 12) / (p * n)
        self.assertAlmostEqual(auc_half_width(0.5, p, n), 1.959964 * math.sqrt(var), places=9)

    def test_half_width_shrinks_with_more_positives(self):
        self.assertLess(auc_half_width(0.856, 98, 1188), auc_half_width(0.856, 78, 950))

    def test_half_width_empty_class(self):
        self.assertTrue(math.isnan(auc_half_width(0.8, 0, 10)))

    def test_expected_positives(self):
        self.assertAlmostEqual(expected_positives(78 / 1200, 1500), 97.5)

    def test_per_document_ignores_empty(self):
        self.assertEqual(per_document([0, 3, 1, 0, 5]), {'documents': 3, 'min': 1, 'median': 3.0, 'max': 5})


if __name__ == '__main__':
    unittest.main()
