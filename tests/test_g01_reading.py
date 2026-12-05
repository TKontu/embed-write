"""D-030 item 12: G-01 reads "provisionally passed" while T3 or T4 is not met for a detector."""
import unittest

from experiments.gates import g01


def det(t1=True, t2=True, t3=True, t4='helps'):
    return {'t1': t1, 't2': t2, 't3': t3, 't4': t4}


class GateReading(unittest.TestCase):
    def test_passed_needs_t3_and_t4_for_every_detector(self):
        self.assertEqual(g01.gate_reading({'general': det(), 'frame': det()}), 'passed')

    def test_t3_or_t4_unmet_reads_provisionally_passed(self):
        for bad in (det(t3=False), det(t4='not decided'), det(t4='no gain'), det(t3=False, t4='not decided')):
            self.assertEqual(g01.gate_reading({'general': det(), 'frame': bad}), 'provisionally passed')

    def test_t1_or_t2_unmet_fails(self):
        for bad in (det(t1=False), det(t2=False)):
            self.assertEqual(g01.gate_reading({'general': bad, 'frame': det(t4='not decided')}), 'failed')

    def test_refuses_empty_or_malformed(self):
        with self.assertRaises(ValueError):
            g01.gate_reading({})
        with self.assertRaises(ValueError):
            g01.gate_reading({'general': {'t1': True}})
        with self.assertRaises(ValueError):
            g01.gate_reading({'general': det(t4='maybe')})

    def test_ep31_records_read_provisionally_passed(self):
        """EP-31: T4 not decided for both detectors, so at best provisionally passed."""
        self.assertEqual(g01.gate_reading({'general': det(t4='not decided'), 'frame': det(t4='not decided')}),
                         'provisionally passed')


if __name__ == '__main__':
    unittest.main()
