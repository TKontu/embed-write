"""EP-49 spike 2: the draw's exclusions, the usable rule, both kills and the reading. Synthetic, no calls."""
import unittest

from experiments import g02_spike2 as s2


def sec(doc, index=0, units=10, words=200):
    return {'doc': doc, 'index': index, 'units': units, 'words': words}


class DrawTest(unittest.TestCase):
    def test_excludes_heldout_and_ep47_sections_and_bounds(self):
        secs = [sec(f'd{i}') for i in range(40)] + [sec('d0', 1), sec('short', words=100),
                                                    sec('few', units=7), sec('long', words=601)]
        got = s2.draw2(secs, heldout={'d1', 'd2'}, exclude={'d3#0', 'd4#0'}, n=20)
        docs = [s['doc'] for s in got]
        self.assertEqual(len(docs), 20)
        self.assertEqual(len(set(docs)), 20)
        self.assertFalse(set(docs) & {'d1', 'd2', 'd3', 'd4', 'short', 'few', 'long'})

    def test_ep47_documents_allowed_with_other_sections(self):
        secs = [sec('a', 0), sec('a', 1), sec('b', 0), sec('b', 1), sec('c', 0)]
        got = s2.draw2(secs, heldout=set(), exclude={'a#0', 'b#1', 'c#0'}, n=20)
        self.assertEqual(sorted(f"{s['doc']}#{s['index']}" for s in got), ['a#1', 'b#0'])

    def test_seeded(self):
        secs = [sec(f'd{i}') for i in range(40)]
        self.assertEqual(s2.draw2(secs, set(), set()), s2.draw2(secs, set(), set()))


class RulesTest(unittest.TestCase):
    def test_usable_at_26(self):
        self.assertTrue(s2.usable(['H'] * 26 + ['B'] * 14)['usable'])
        self.assertFalse(s2.usable(['H'] * 25 + ['B'] * 14 + [None])['usable'])

    def test_kill1_needs_drop_of_015(self):
        self.assertFalse(s2.kill_1([0.5, 0.5], [0.35, 0.35])['kill'])
        self.assertTrue(s2.kill_1([0.5, 0.5], [0.36, 0.36])['kill'])

    def test_kill2_at_22_unanswered_and_ties_against_r(self):
        self.assertTrue(s2.kill_2(['R'] * 22 + ['B'] * 18)['kill'])
        self.assertFalse(s2.kill_2(['R'] * 23 + ['B'] * 17)['kill'])
        r = s2.kill_2(['R'] * 22 + [None, 'tie'] + ['B'] * 16)
        self.assertTrue(r['kill'])
        self.assertEqual((r['unanswered'], r['ties']), (1, 1))


class ReadingTest(unittest.TestCase):
    def test_order(self):
        k = {'kill': True}
        n = {'kill': False}
        u, nu = {'usable': True}, {'usable': False}
        self.assertTrue(s2.reading(k, u, k).startswith('KILLED by kill 1'))
        self.assertIn('kill 2 also fired', s2.reading(k, u, k))
        self.assertIn('kill 2 did not fire', s2.reading(k, u, n))
        self.assertTrue(s2.reading(k, nu, k).startswith('KILLED by kill 1'))
        self.assertEqual(s2.reading(n, nu, k), 'NO READING')
        self.assertEqual(s2.reading(n, u, k), 'KILLED by kill 2')
        self.assertEqual(s2.reading(n, u, n), 'PASS')


class NumeralTest(unittest.TestCase):
    def test_new_numerals(self):
        self.assertEqual(s2.new_numerals('in 2019 about 3.5 and 7', 'notes 2019', 'draft 7'), 1)


if __name__ == '__main__':
    unittest.main()
