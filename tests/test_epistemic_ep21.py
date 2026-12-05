"""EP-21: lexicon 6, length, the judged set, the rule from the coverage-free table (LLM-built synthetic text; offline)."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import epistemic_dims as dims
from experiments import epistemic_markers as em
from experiments import epistemic_pairs as ep
from experiments import epistemic_stats as es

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


def pair(high, low, dim=ep.GENERAL, **more):
    return {'set': 'ep17', 'dimension': dim, 'pole_high': high, 'pole_low': low, 'writer': 'claude', 'seed': 1, 'seed_topic': 't'} | more


class LengthTests(unittest.TestCase):
    def test_a_pair_outside_the_length_bounds_is_counted_and_left_out(self):
        fits, short, long = ('lamp ' * n for n in (15, 14, 31))
        rows = [pair(fits, 'lamp ' * 30), pair(fits, short), pair(long, fits), pair(long, short, writer='minimax')]
        self.assertEqual([ep.within_length(r) for r in rows], [True, False, False, False])
        got = ep.length_account(rows)
        self.assertEqual(got['claude'], {'pairs': 3, 'inside': 1, 'outside': 2, 'a_pole_under': 1, 'a_pole_over': 1})
        self.assertEqual(got['minimax'], {'pairs': 1, 'inside': 0, 'outside': 1, 'a_pole_under': 1, 'a_pole_over': 1})
        self.assertTrue(ep.within_length(pair('lamp ' * 15 + '- .', fits)))  # a lone mark is no word

    def test_the_run_uses_only_pairs_inside_the_bounds(self):
        every, inside = dims.pair_rows('ep17', writers='all'), dims.pair_rows('ep17', writers='all', length=True)
        for d in em.AXES:
            self.assertEqual(every[d], ep.load_pairs(d, 'ep17'))
            self.assertEqual(inside[d], [r for r in every[d] if ep.within_length(r)])
        self.assertLess(len(inside[ep.HEDGED]), len(every[ep.HEDGED]))

    def test_prescriptive_pairs_are_split_by_the_perfect_in_the_low_pole(self):
        self.assertEqual([ep.low_kind(pair('x', t)) for t in (
            'The porter should have trimmed the wick.', 'The porter ought never to have been told.',
            'The wick must shorten as it burns.', 'The hall has to have a lamp.')], ['perfect', 'perfect', 'necessity', 'necessity'])
        parts = [dims.pair_rows('ep17', low=k) for k in ('perfect', 'necessity')]
        self.assertEqual([len(p[ep.PRESCRIPTIVE]) for p in parts], [143, 141])  # as audit 5 counted the headline pairs
        self.assertEqual(parts[0][ep.HEDGED], dims.pair_rows('ep17')[ep.HEDGED])

    def test_length_matching_removes_a_planted_length_effect(self):
        rng = np.random.default_rng(7)
        doc, words = np.repeat(np.arange(30), 300), rng.integers(5, 60, 9000)
        marked = rng.random(9000) < words / 100
        draws, planted = es.document_draws(30, 100, 1), rng.normal(size=9000) * .3
        nums = {'doc': doc, 'words': words, 'keep': np.ones(9000, bool)}
        axis = {'high': marked, 'low': marked & False, 'free': ~marked}
        plain = es.within_auc(np.log(words) + planted, marked, ~marked, doc, draws)[0]
        got = dims.length_matched(axis, np.log(words) + planted, nums, draws)
        self.assertGreater(plain, .6)
        self.assertLess(abs(got['high_vs_free']['auc'] - .5), .03)
        self.assertGreater(got['high_vs_free']['matched'], .9)
        self.assertIsNone(got['free_vs_low'])
        real = dims.length_matched(axis, np.log(words) + planted + marked * .5, nums, draws)
        self.assertGreater(real['high_vs_free']['ci'][0], .7)  # a difference beside length stays

    def test_the_neutral_frame_phrase_may_not_be_longer_than_allowed(self):
        plain = 'The old red lamp in the long hall is dim.'
        high = 'The old red lamp in the long hall, in the eyes of the night porter, is dim.'
        low = 'The old red lamp in the long hall, at the foot of the wide main stair {}, is dim.'
        drops = lambda text: ep.filter_pairs([pair(high, text, ep.FRAME, plain=plain)])[1]
        self.assertEqual(drops(low.format('')), {})
        self.assertEqual(drops(low.format('beside two tall doors')), {'control_length': 1})


class WindowPipelineTests(unittest.TestCase):
    def test_a_start_anchored_marker_counts_in_the_second_sentence_of_a_window(self):
        """Through the files: frame, unit builder, sentence numbers, window numbers."""
        with tempfile.TemporaryDirectory() as tmp:
            root, body = Path(tmp), ['Is the old lamp in the hall on?', 'Inspect the beam near the gate.', 'The lamp is grey.']
            (root / 'converted').mkdir()
            (root / 'converted' / 'd.md').write_text('# One\n\n' + ' '.join(body) + '\n')
            rows = dims.ec.eu.document_sentences('d.md', (root / 'converted' / 'd.md').read_text(), {})
            rows = [r for r in rows if r['text'] in body]
            self.assertEqual([r['text'] for r in rows], body)
            (root / 'frame.jsonl').write_text(''.join(json.dumps(
                {'sentence_id': r['sentence_id'], 'doc_id': 'd.md', 'area': 'a', 'text': r['text'], 'pos': 0.}) + '\n' for r in rows))
            ec.build_units(root / 'frame.jsonl', root / 'converted', root / 'units')
            nums = dims.load_numbers(root / 'units')
            got = dims.load_windows(root / 'units', 'window2', nums)
            texts = [u['text'] for u in ec.read_jsonl(root / 'units' / 'units-window2.jsonl')]
        at = em.AXES.index(ep.PRESCRIPTIVE)
        self.assertIn(body[0], texts[0])
        self.assertEqual(em.tally(texts[0], dims.LEXICON)[ep.PRESCRIPTIVE], [0, 0])  # joined text loses the marker
        self.assertEqual(got['counts'][dims.LEXICON][0, :, at].tolist(), [1, 1])


class NewRuleTests(unittest.TestCase):
    """Marked sentences are seeded draws from sentences in which the dimension is present."""

    def planted(self, share, reads):
        """``share``: marked share per dimension; ``reads``: {dimension: {latent: weight}} of its direction."""
        rng, n = np.random.default_rng(11), 24000
        doc, latent = np.repeat(np.arange(40), 600), {k: rng.random(n) < .3 for k in 'abcdx'}
        axes, full, diffs = {}, {}, {}
        for d, mix in reads.items():
            own = max(mix, key=mix.get)
            high = latent[own] & (rng.random(n) < share[d] / .3)
            axes[d] = {'m': high / 2, 'high': high, 'low': high & False, 'free': ~high}
            full[d] = sum(w * latent[k] for k, w in mix.items()) + rng.normal(size=n) * .5
            diffs[d] = np.tile([mix.get(k, 0.) for k in 'abcdx'], (9, 1))
        return axes, full, diffs, doc, es.document_draws(40, 80, 1)

    def answers(self, judged, share, reads):
        axes, full, diffs, doc, draws = self.planted(share, reads)
        reports, _ = dims.cross_report(axes, full, diffs, doc, draws, (), judged)
        table = dims.group_table(axes, full, doc, draws)
        steady = {'between_writers': {'min': .9}, 'single_generations': {'min': .9, 'median': .9}}
        nums = {'doc': doc, 'words': np.full(len(doc), 20), 'keep': np.ones(len(doc), bool), 'area': np.zeros(40, int)}
        for d in reports:
            reports[d] |= {'stability': steady, 'poles': dims.pole_report(axes[d], full[d], nums, draws)}
        return dims.answers(reports, table, judged=judged)

    def test_separate_dimensions_of_very_unequal_coverage_are_distinct(self):
        reads = {k: {k: 1.} | {o: .23 for o in 'abcd' if o != k} for k in 'abcd'}
        got = self.answers(tuple('abcd'), {'a': .28, 'b': .1, 'c': .03, 'd': .02}, reads)
        self.assertEqual({d: v['shape'] for d, v in got['new_judged'].items()}, dict.fromkeys('abcd', 'one_sided_high'))
        self.assertIn('column', got['old_judged']['d']['failed'])  # rank correlation follows the coverage

    def test_two_names_of_one_dimension_are_not_distinct(self):
        reads = {'a': {'a': 1.}, 'b': {'a': 1.}, 'c': {'c': 1.}}
        got = self.answers(tuple('abc'), {'a': .2, 'b': .03, 'c': .03}, reads)['new_judged']
        for d in 'ab':
            self.assertEqual(got[d]['shape'], 'not_distinct')
            self.assertIn('row', got[d]['failed'])  # by a new margin, not only by the pairs
        self.assertIn('column', got['b']['failed'])  # the rarer name; the commoner one passes its column margin
        self.assertEqual(got['c']['shape'], 'one_sided_high')

    def test_a_dimension_that_is_not_judged_changes_no_judged_answer(self):
        share = {'a': .2, 'b': .05, 'x': .02}
        apart = {'a': {'a': 1.}, 'b': {'b': 1.}, 'x': {'x': 1.}}
        double = apart | {'x': {'a': 1.}}  # the one that is not judged is a second name of a
        one, two = (self.answers(('a', 'b'), share, r) for r in (apart, double))
        for rule in ('old_judged', 'new_judged'):
            self.assertEqual(one[rule], two[rule])
            self.assertEqual(set(one[rule]), {'a', 'b'})
            self.assertEqual(two[rule]['a']['shape'], 'one_sided_high')
        self.assertEqual(two['old_six']['a']['shape'], 'not_distinct')  # the old answer holds it against every other
        self.assertEqual(two['new_six']['a']['shape'], 'not_distinct')

    def test_a_group_under_the_least_size_neither_passes_nor_fails_another(self):
        share, reads = {'a': .2, 'b': .05, 'c': .005}, {k: {k: 1.} for k in 'abc'}
        axes, full, _, doc, draws = self.planted(share, reads)
        self.assertLess(axes['c']['high'].sum(), dims.LEAST_GROUP)
        got = dims.coverage_margins(dims.group_table(axes, full, doc, draws), tuple('abc'))
        self.assertIsNone(got['c'])
        self.assertEqual({got[d]['margin']['other'] for d in 'ab'}, {'a', 'b'})

    def test_every_pole_is_measured_or_declared_absent(self):
        pole = lambda low: {'n': 400, 'ci': (low, .9), 'within_document_ci': (low, .9)}
        empty = {'n': 0, 'ci': (float('nan'),) * 2, 'within_document_ci': (float('nan'),) * 2}
        got = dims.pole_states({ep.GENERAL: {'high_vs_free': pole(.6), 'free_vs_low': pole(.4)},
                                ep.HEDGED: {'high_vs_free': pole(.6), 'free_vs_low': empty}})
        self.assertEqual({d: (v['high']['state'], v['low']['state']) for d, v in got.items()},
                         {ep.GENERAL: ('measured', 'not measured'), ep.HEDGED: ('measured', 'declared absent')})
        self.assertIn('definite_occasions', got[ep.GENERAL]['low']['families'])


if __name__ == '__main__':
    unittest.main()
