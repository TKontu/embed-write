"""D-030 item 12: G-01 reads "provisionally passed" while T3 or T4 is not met for a detector."""
import unittest

from experiments.gates import g01


def det(t1=True, t2=True, t3=True, t4='helps'):
    return {'t1': t1, 't2': t2, 't3': t3, 't4': t4}


G, F = 'general_particular', 'attribution_frame'


def read(general, frame, ceiling='not decided'):
    return g01.gate_reading({G: general, F: frame}, ceiling=ceiling)


class GateReading(unittest.TestCase):
    def test_passed_needs_t3_and_t4_for_every_detector(self):
        self.assertEqual(read(det(), det()), 'passed')

    def test_t3_or_t4_unmet_reads_provisionally_passed(self):
        for bad in (det(t3=False), det(t4='not decided'), det(t4='no gain'), det(t3=False, t4='not decided')):
            self.assertEqual(read(det(), bad), 'provisionally passed')

    def test_t1_or_t2_unmet_fails(self):
        for bad in (det(t1=False), det(t2=False)):
            self.assertEqual(read(bad, det(t4='not decided')), 'failed')

    def test_refuses_empty_or_malformed(self):
        with self.assertRaises(ValueError):
            g01.gate_reading({}, ceiling='helps')
        with self.assertRaises(ValueError):
            read({'t1': True}, det())
        with self.assertRaises(ValueError):
            read(det(t4='maybe'), det())

    def test_detectors_are_exactly_the_two(self):
        """M1: D-030 item 1 fixes the claim to the two detectors, every test met or not."""
        self.assertEqual(g01.DETECTORS, frozenset({G, F}))
        for bad in ({G: det()}, {G: det(), 'frame': det()}, {G: det(), F: det(), 'stance': det()}):
            with self.assertRaises(ValueError):
                g01.gate_reading(bad, ceiling='helps')

    def test_non_mapping_entry_refused(self):
        for bad in (None, ['t1'], 'helps'):
            with self.assertRaises(ValueError):
                read(bad, det())

    def test_ceiling_required_and_validated(self):
        with self.assertRaises(TypeError):
            g01.gate_reading({G: det(), F: det()})
        for bad in (None, 'maybe', True):
            with self.assertRaises(ValueError):
                read(det(), det(), ceiling=bad)

    def test_no_gain_beside_a_helping_ceiling_parks_the_detector(self):
        """M2: D-029 parks a no-gain dimension whose ceiling helps; the two-detector claim fails."""
        self.assertEqual(read(det(), det(t4='no gain'), ceiling='helps'), 'failed')
        self.assertEqual(read(det(t4='no gain'), det(t3=False, t4='not decided'), ceiling='helps'), 'failed')

    def test_no_gain_without_a_helping_ceiling_stays_provisional(self):
        for ceiling in ('no gain', 'not decided'):
            self.assertEqual(read(det(), det(t4='no gain'), ceiling=ceiling), 'provisionally passed')
        self.assertEqual(read(det(), det(t4='not decided'), ceiling='helps'), 'provisionally passed')
        self.assertEqual(read(det(), det(), ceiling='helps'), 'passed')

    def test_ep31_records_read_provisionally_passed(self):
        """EP-31: T4 not decided for both detectors, so at best provisionally passed."""
        self.assertEqual(read(det(t4='not decided'), det(t4='not decided')),
                         'provisionally passed')


if __name__ == '__main__':
    unittest.main()
