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


# version 3 (EP-15): family: (fires, does not fire)
CASES_3 = {
    'reporting_verbs': ('Marlow reported that the bridge is safe.', 'The bridge is safe.'),
    'source_phrases': ('According to the mayor, the bridge is safe.', 'The bridge accords with the plan.'),
    'citations': ('The bridge is safe (Marlow, 1987).', 'The bridge is safe (and cheap).'),
    'quotations': ('The note has "a very fine bridge" in it.', 'The note has a "fine" bridge in it.'),
    'others_stance': ('Critics claim that the bridge is safe.', 'We claim that the bridge is safe.'),
    'own_stance': ('In our view the bridge is safe.', 'Our lamp hangs over the bridge.'),
    'inferential_connectives': ('It follows that the bridge is safe.', 'Therefore we closed the bridge.'),
    'epistemic_must': ('The bridge must have moved.', 'Visitors must sign the book.'),
    'evidential_verbs': ('The crack suggests that the beam moved.', 'We suggest a new beam.'),
    'perception_record_verbs': ('The crew observed a crack.', 'The observed crack must be measured.'),
    'measurements': ('The crack is 12 mm wide.', 'The crack is wide.'),
    'quantificational_adverbs': ('A bridge always moves.', 'All of the bridges moved.'),
    'bare_plural_subject': ('Bridges expand in heat.', 'The bridge expanded.'),
    'indefinite_subject': ('A bridge is a structure.', 'A bridge was closed.'),
    'habitual_adverbs': ('The bridge usually moves.', 'The bridge usually moved and was shut.'),
    'restrictive_when': ('When a gate is open, it rattles.', 'When the gate was open, it rattled.'),
    'kind_expressions': ('This type of bridge moves.', 'This bridge moves.'),
    'past_events': ('The bridge was closed.', 'The bridge is closed.'),
    'single_occasions': ('On that day the gate is shut.', 'The gate is shut by day.'),
    'dates_times': ('It opens on 4 March 1987.', 'It opens quietly.'),
    'deontic_modals': ('Crews should check the beam.', 'Crews check the beam.'),
    'directive_phrases': ('Inspectors recommend that the beam be replaced.', 'The recommendation is old.'),
    'imperatives': ('Inspect the beam.', 'Consider the beam.'),
    'descriptive_predicates': ('The bridge consists of six spans.', 'Build six spans.'),
    'hedges': ('Perhaps the bridge moved.', 'The bridge moved.'),
    'epistemic_adverbs': ('Perhaps the bridge moved.', 'The possible routes are few.'),
    'appearance_verbs': ('The bridge seems old.', 'The bridge is old.'),
    'epistemic_modals': ('The bridge may have moved.', 'Visitors may cross the bridge.'),
}


class Version3Tests(unittest.TestCase):
    def test_cases_cover_every_family_written(self):
        lex = em.lexicon()['version_3']
        written = lex['families'] + lex['dropped']
        self.assertEqual({f['id'] for f in written}, set(CASES_3))
        for f in lex['families']:
            self.assertIn(f['dimension'], em.AXES)
            self.assertIn(f['pole'], ('high', 'low'))
            self.assertTrue(f['source'].strip())
            hits = [h for h in em.score(CASES_3[f['id']][0], 3)[f['dimension']]['hits']
                    if h.startswith(f['id'] + ': ')]
            self.assertTrue(hits, f['id'])
            self.assertFalse([h for h in em.score(CASES_3[f['id']][1], 3)[f['dimension']]['hits']
                              if h.startswith(f['id'] + ': ')], f['id'])

    def test_every_kept_family_passed_the_precision_floor(self):
        lex = em.lexicon()['version_3']
        for f, keep in [(f, True) for f in lex['families']] + [(f, False) for f in lex['dropped']]:
            got = f['read']
            share = got['right'] / (got['right'] + got['wrong'] + got['unclear'])
            self.assertEqual(share >= lex['read_rule']['floor'], keep, f['id'])

    def test_a_text_span_counts_for_one_dimension_only(self):
        text = ('According to Marlow (Hill, March 1987) the gate was observed at 12:30 and must have been '
                'moved 12 mm, which suggests that it should usually be shut; "it was never seen here" he wrote.')
        spans = em.matches(text, 3)
        for i, a in enumerate(spans):
            for b in spans[i + 1:]:
                self.assertTrue(a['end'] <= b['start'] or b['end'] <= a['start'], (a, b))
        self.assertEqual(sum(len(v['hits']) for v in em.score(text, 3).values()), len(spans))

    def test_longer_span_wins_and_ties_go_to_the_earlier_family(self):
        made = [{'start': 0, 'end': 4, 'order': 1}, {'start': 2, 'end': 9, 'order': 5},
                {'start': 9, 'end': 12, 'order': 7}, {'start': 9, 'end': 12, 'order': 3}]
        self.assertEqual(em.exclusive(made), [made[1], made[3]])

    def test_names_and_numerals_alone_do_not_mark_a_sentence(self):
        for text in ('The bridge at Marlow has 14 spans.', 'See the Hill Street plan, item 7.'):
            self.assertEqual(em.score(text, 3)['general_particular']['hits'], [], text)
            self.assertNotEqual(em.score(text, 2)['general_particular']['hits'], [], text)

    def test_hedged_has_no_low_markers_and_the_frame_no_low_pole(self):
        low = {f['dimension'] for f in em.families(3) if f['pole'] == 'low'}
        self.assertFalse({'hedged_asserted', 'attribution_frame'} & low)

    def test_older_versions_keep_the_five_dimensions_and_overlapping_spans(self):
        self.assertEqual(tuple(em.score('x')), em.DIMENSIONS)
        self.assertEqual(tuple(em.score('x', 3)), em.AXES)
        got = em.score('It was 12 mm long.', 2)
        self.assertTrue(got['inferred_observed']['hits'] and got['general_particular']['hits'])


if __name__ == '__main__':
    unittest.main()
