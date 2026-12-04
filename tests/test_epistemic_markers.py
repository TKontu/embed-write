"""EP-01 marker scores. Every sentence is LLM-built synthetic text."""
import unittest

from experiments import epistemic_markers as em

# family: (fires, does not fire)
CASES = {
    'reporting_verbs': ('Marlow claims that the bridge is safe.', 'The bridge is safe.'),
    'source_phrases': ('According to the mayor, the bridge is safe.', 'The bridge accords with the plan.'),
    'citations': ('The bridge is safe (Marlow, 1987).', 'The bridge is safe (and cheap).'),
    'quotations': ('He called it "a very fine bridge" that day.', 'He called it a "fine" bridge.'),
    'first_person': ('We built the bridge.', 'They built the bridge.'),
    'inferential_connectives': ('Therefore the bridge is safe.', 'The bridge is there.'),
    'epistemic_must': ('The bridge must have moved.', 'Visitors must sign the book.'),
    'evidential_verbs': ('The crack suggests that the beam moved.', 'The crack was wide.'),
    'perception_record_verbs': ('The crew observed a crack.', 'The crew obeyed.'),
    'measurements': ('The crack was 12 mm wide.', 'The crack was wide.'),
    'dates_times': ('It opened on 4 March 1987.', 'It opened quietly.'),
    'quantificational_adverbs': ('A bridge always moves.', 'All of the bridges moved.'),
    'generic_plurals': ('Bridges expand in heat.', 'The bridge expanded.'),
    'present_habitual': ('A bridge usually moves.', 'The bridge moved.'),
    'proper_names': ('The bridge at Marlow moved.', 'The bridge moved.'),
    'numerals': ('The bridge has 14 spans.', 'The bridge has spans.'),
    'past_events': ('The bridge was closed.', 'The bridge is closed.'),
    'deontic_modals': ('Crews should check the beam.', 'Crews check the beam.'),
    'directive_phrases': ('We recommend a new beam.', 'We like the beam.'),
    'imperatives': ('Check the beam.', 'The check is done.'),
    'descriptive_predicates': ('The bridge consists of six spans.', 'Build six spans.'),
    'hedges': ('Perhaps the bridge moved.', 'The bridge moved.'),
    'factive_certainty': ('The test showed that the bridge moved.', 'The bridge clearly moved.'),
}


class MarkerTests(unittest.TestCase):
    def test_every_family_has_a_case_a_source_and_a_known_dimension(self):
        families = em.lexicon()['families']
        self.assertEqual({f['id'] for f in families}, set(CASES))
        for f in families:
            self.assertTrue(f['source'].strip())
            self.assertIn(f['dimension'], em.DIMENSIONS)
            self.assertIn(f['pole'], ('high', 'low'))
        for d in em.DIMENSIONS:
            self.assertEqual({f['pole'] for f in families if f['dimension'] == d}, {'high', 'low'})

    def test_each_family_fires_on_its_positive_only(self):
        family = {f['id']: f for f in em.lexicon()['families']}
        for name, (yes, no) in CASES.items():
            with self.subTest(name):
                d = family[name]['dimension']
                fired = [h for h in em.score(yes)[d]['hits'] if h.startswith(name + ': ')]
                self.assertTrue(fired)
                self.assertFalse([h for h in em.score(no)[d]['hits'] if h.startswith(name + ': ')])

    def test_score_is_signed_graded_and_zero_without_markers(self):
        d = 'hedged_asserted'
        one, two = (em.score(t)[d]['score'] for t in
                    ('Perhaps it moved.', 'Perhaps it possibly moved.'))
        self.assertAlmostEqual(one, 1 / 2)
        self.assertAlmostEqual(two, 2 / 3)
        self.assertAlmostEqual(em.score('We know that it moved.')[d]['score'], -1 / 2)
        self.assertEqual(em.score('It moved.')[d], {'score': 0.0, 'high': 0.0, 'low': 0.0, 'hits': []})

    def test_each_pole_is_scored_alone(self):
        got = em.score('Perhaps it possibly moved, and we know that it fell.')['hedged_asserted']
        self.assertAlmostEqual(got['high'], 2 / 3)
        self.assertAlmostEqual(got['low'], 1 / 2)
        self.assertAlmostEqual(got['score'], 1 / 4)
        balanced = em.score('Perhaps we know that it fell.')['hedged_asserted']
        self.assertEqual(balanced['score'], 0)
        self.assertGreater(min(balanced['high'], balanced['low']), 0)  # not the same as marker-free

    def test_retired_families_fire_in_version_1_only_and_give_a_reason(self):
        retired = em.lexicon()['retired']
        self.assertEqual({f['id'] for f in retired}, {'universal_quantifiers', 'boosters'})
        self.assertTrue(all(f['reason'].strip() and f['source'].strip() for f in retired))
        for text, d in (('All bridges moved.', 'general_particular'), ('It clearly moved.', 'hedged_asserted')):
            self.assertNotEqual(em.score(text, 1)[d]['score'], em.score(text)[d]['score'])
        self.assertNotIn('factive_certainty', {f['id'] for f in em.families(1)})

    def test_first_person_reporting_is_own_not_attributed(self):
        got = em.score('We argue that the bridge is safe.')['attributed_own']
        self.assertLess(got['score'], 0)
        self.assertFalse(any(h.startswith('reporting_verbs') for h in got['hits']))


if __name__ == '__main__':
    unittest.main()
