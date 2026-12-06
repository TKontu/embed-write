"""EP-47 spike: score, the two kill rules and the section draw. Synthetic data only, no calls."""
import unittest

from experiments import g02_spike as gs

G, N, X = 'grounds_given', 'grounds_not_given', 'not_a_claim'


class ScoreTest(unittest.TestCase):
    def test_share_of_claims_not_grounded_not_claims_leave(self):
        self.assertEqual(gs.score([G, N, X, N, None]), (2 / 3, 3))

    def test_no_claim_scores_zero_with_zero_claims(self):
        self.assertEqual(gs.score([X, None]), (0.0, 0))

    def test_choose_lowest_earliest_on_tie(self):
        self.assertEqual(gs.choose([0.5, 0.2, 0.2, 0.9]), 1)


class KillTest(unittest.TestCase):
    def test_stability_pass(self):
        first = [[0.0, 0.5, 1.0, 0.5]] * 10
        second = [[0.1, 0.5, 0.9, 0.5]] * 10
        r = gs.kill_stability(first, second)
        self.assertEqual(r['same_choice'], 10)
        self.assertAlmostEqual(r['mean_abs_diff'], 0.05)
        self.assertAlmostEqual(r['mean_spread'], 1.0)
        self.assertFalse(r['kill'])

    def test_stability_kill_by_choice(self):
        first = [[0.0, 0.5]] * 10
        second = [[0.0, 0.5]] * 6 + [[0.6, 0.5]] * 4
        r = gs.kill_stability(first, second)
        self.assertEqual(r['same_choice'], 6)
        self.assertTrue(r['kill'])

    def test_stability_kill_by_noise_equal_to_spread(self):
        first = [[0.0, 0.2]] * 10
        second = [[0.0, 0.6]] * 10  # choice kept, but mean diff 0.2 >= spread 0.2
        r = gs.kill_stability(first, second)
        self.assertEqual(r['same_choice'], 10)
        self.assertTrue(r['kill'])

    def test_preference(self):
        r = gs.kill_preference(['C'] * 12 + ['B'] * 7 + ['tie'])
        self.assertEqual((r['c'], r['decided']), (12, 19))
        self.assertAlmostEqual(r['preference'], 12 / 19)
        self.assertFalse(r['kill'])
        self.assertTrue(gs.kill_preference(['C'] * 11 + ['B'] * 9)['kill'])  # 0.55 kills
        self.assertTrue(gs.kill_preference([None, 'tie'])['kill'])  # nothing decided


class DrawTest(unittest.TestCase):
    def rows(self):
        out = []
        for d in range(30):
            for h in range(3):
                n = 10 if h < 2 else 4
                for i in range(n):
                    out.append((f'doc{d}', f'h{h}', ' '.join(['word'] * (20 if d % 5 else 70))))
        return out

    def test_sections_group_consecutive_rows(self):
        secs = list(gs.sections_of([('a', 'x', 'one two'), ('a', 'x', 'three'), ('a', 'y', 'four'),
                                    ('b', 'y', 'five')]))
        self.assertEqual([(s['doc'], s['units'], s['words']) for s in secs],
                         [('a', 2, 3), ('a', 1, 1), ('b', 1, 1)])

    def test_draw_rules(self):
        held = {f'doc{d}' for d in range(0, 30, 2)}
        secs = list(gs.sections_of(self.rows()))
        chosen = gs.draw(secs, held, seed=7308, n=10)
        self.assertEqual(len(chosen), 10)
        self.assertEqual(len({s['doc'] for s in chosen}), 10)
        for s in chosen:
            self.assertNotIn(s['doc'], held)
            self.assertGreaterEqual(s['units'], 8)
            self.assertTrue(120 <= s['words'] <= 600)
        self.assertEqual(chosen, gs.draw(secs, held, seed=7308, n=10))

    def test_draw_never_short_sections(self):
        secs = list(gs.sections_of([('d', 'h', 'w ' * 20)] * 7))
        self.assertEqual(gs.draw(secs, set(), seed=1, n=10), [])


if __name__ == '__main__':
    unittest.main()
