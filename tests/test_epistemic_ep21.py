"""EP-21: lexicon 6, length, the judged set, the rule from the coverage-free table (LLM-built synthetic text; offline)."""
import hashlib
import json
import unittest

from experiments import epistemic_markers as em
from experiments import epistemic_pairs as ep

# what ``families`` and ``wide`` gave at the start commit of EP-21, so that earlier runs can be scored again
PINNED = {1: 'c28d1b0bfdd0565d', 2: '6ae15a8394a1aec9', 3: '0f99ceabe585359e', 4: 'a07bb19dc7367b00', 5: 'b5da7bc91e840844'}


class Version6Tests(unittest.TestCase):
    def hits(self, name, text, version=6):
        return [h for v in em.score(text, version).values() for h in v['hits'] if h.startswith(name + ': ')]

    def test_versions_1_to_5_are_what_they_were(self):
        for v, want in PINNED.items():
            got = json.dumps([em.families(v), em.lexicon().get(f'version_{v}', {}).get('wide')], sort_keys=True)
            self.assertEqual(hashlib.sha256(got.encode()).hexdigest()[:16], want, v)

    def test_the_particular_pole_is_no_past_auxiliary(self):
        low = {f['id'] for f in em.families(6) if f['dimension'] == ep.GENERAL and f['pole'] == 'low'}
        self.assertNotIn('past_events', low)
        self.assertTrue(self.hits('past_events', 'The gate was shut.', 5))
        self.assertEqual(em.score('The gate was shut.', 6)[ep.GENERAL]['hits'], [])
        self.assertTrue(em.wide('The gate was shut.', 6)[ep.GENERAL])  # neither marked nor marker-free
        self.assertFalse(em.wide('The gate is shut.', 6)[ep.GENERAL])
        self.assertEqual({d: p for d, p in em.lexicon()['version_6']['wide'].items() if d != ep.GENERAL},
                         em.lexicon()['version_5']['wide'])

    def test_families_read_for_version_6_follow_the_floor(self):
        new = em.lexicon()['version_6']
        kept = {f['id'] for f in em.families(6)}
        rule = new['read_rule']
        self.assertEqual({f['id'] for f in new['families'] + new['dropped']}, {'quotations', 'reporting_verbs', 'definite_occasions'})
        for f, keep in [(f, True) for f in new['families']] + [(f, False) for f in new['dropped']]:
            got = f['read']
            self.assertEqual(got['right'] + got['wrong'] + got['unclear'], rule['hits'], f['id'])
            self.assertEqual(got['right'] / rule['hits'] >= rule['floor'], keep, f['id'])
            self.assertEqual(f['id'] in kept, keep)
            earlier = f.get('earlier_reads_of_wider_versions', [])
            self.assertEqual([x['seed'] for x in [*earlier, got]], rule['seeds'][:len(earlier) + 1], f['id'])
            self.assertTrue(all(x['right'] / rule['hits'] < rule['floor'] for x in earlier))

    def test_hits_cancelled_by_an_unless_pattern_are_counted_per_family(self):
        self.assertEqual(em.cancelled('The gate often rusts and is usually shut.', 6), {})
        self.assertEqual(em.cancelled('The gate often rusted and was usually shut.', 6), {'habitual_adverbs': 2})
        self.assertEqual(em.cancelled('The gate was shut.', 6), {})  # the cancelling word alone cancels nothing
        self.assertEqual(self.hits('habitual_adverbs', 'The gate often rusted and was usually shut.'), [])


if __name__ == '__main__':
    unittest.main()
