"""EP-19 support ceiling, label split and marks in reach, on synthetic data and a stub embedder; offline."""
import contextlib
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import epistemic_anchor as ea
from experiments import epistemic_support as sup
from tests.test_epistemic_anchor import StubEmbedder, world


SEEDS = ((31, 41), (32, 42), (33, 43))


def cue_columns(n, seed=11):
    return np.random.default_rng(seed).normal(size=(n, 3))


def expected(*names):
    return {n: {'reading': 'not decided', 'reason': 'Synthetic.'} for n in (sup.TOGETHER, *names)}


def planted(strength, docs=30, n=80, dims=40, seed=5):
    rng = np.random.default_rng(seed)
    doc, base = np.repeat(np.arange(docs), n), rng.normal(size=(docs * n, 2))
    # a baseline that knows something, as in the corpus: one of pure noise falls below 0.5 when held out
    y = rng.random(docs * n) < 1 / (1 + np.exp(1 - 0.4 * base[:, 0]))
    X = rng.normal(size=(docs * n, dims))
    X[:, 0] = 3 * X[:, 0] + strength * y
    noise = rng.normal(size=(docs * n, sup.ea.RANDOM_SEEDS, 2))
    return X, y, doc, base, noise, rng.normal(size=(docs * n, 2))


class Ceiling(unittest.TestCase):
    def ceiling(self, strength):
        X, y, doc, base, noise, markers = planted(strength)
        return sup.predict(y, doc, base, X, noise, markers, cue_columns(len(y)))

    def test_a_planted_signal_passes_the_rule_and_noise_does_not(self):
        good = self.ceiling(4.0)
        self.assertEqual(list(good), [*map(str, sup.COMPONENTS), sup.MAIN])
        for name in (str(sup.OLD), sup.MAIN):
            self.assertTrue(good[name]['helps'], name)
            self.assertGreater(good[name]['gain']['baseline']['value'], 0.05)
        self.assertEqual(len(good[sup.MAIN]['penalties']), ea.FOLDS)
        passed = {'old': 0, 'main': 0}
        for seed in range(10):
            X, y, doc, base, noise, markers = planted(0.0, seed=seed)
            cues = cue_columns(len(y))
            rivals, both = sup.others(y, doc, base, noise, markers, cues), np.column_stack([base, cues])
            passed['old'] += sup.judge(y, doc, sup.probe(X, y, doc, sup.OLD, base),
                                       sup.probe(X, y, doc, sup.OLD, both), rivals)['helps']
            if seed < 5:
                passed['main'] += sup.judge(y, doc, sup.full_probe(X, y, doc, base)[0],
                                            sup.full_probe(X, y, doc, both)[0], rivals)['helps']
        self.assertEqual(passed, {'old': 0, 'main': 0})

    def test_the_main_ceiling_finds_a_signal_on_other_seeds(self):
        for seed in range(3):
            X, y, doc, base, noise, markers = planted(4.0, seed=seed)
            cues = cue_columns(len(y))
            got = sup.judge(y, doc, sup.full_probe(X, y, doc, base)[0],
                            sup.full_probe(X, y, doc, np.column_stack([base, cues]))[0],
                            sup.others(y, doc, base, noise, markers, cues))
            self.assertTrue(got['helps'], seed)

    def test_a_very_strong_penalty_leads_back_to_the_baseline(self):
        X, y, doc, base, *_ = planted(2.0)
        with mock.patch.object(sup, 'PENALTIES', (1e12,)):
            got = sup.full_probe(X, y, doc, base)[0]
        np.testing.assert_allclose(got, ea.out_of_fold(base, y, doc), atol=1e-4)

    def test_penalty_and_weights_are_chosen_without_the_held_out_documents(self):
        X, y, doc, base, *_ = planted(2.0)
        train, test = next(ea.folds(doc))
        before, chosen = sup.full_probe(X, y, doc, base)
        # the held-out documents turned into noise: every choice for this fold must stay
        rng = np.random.default_rng(1)
        changed, labels = X.copy(), y.copy()
        odd = doc == np.unique(doc[test])[0]
        changed[odd] = 400 * rng.normal(size=(odd.sum(), X.shape[1]))
        labels[odd] = ~labels[odd]
        after, again = sup.full_probe(changed, labels, doc, base)
        rest = test & ~odd
        self.assertEqual(chosen[0], again[0])
        np.testing.assert_allclose(after[rest], before[rest])
        self.assertNotEqual(chosen[1:], again[1:])  # there it is training data

    def test_the_inner_folds_are_whole_documents_of_the_training_part(self):
        doc, seen = np.repeat(np.arange(23), 7), []
        for train, test in ea.folds(doc, sup.INNER, sup.INNER_SEED):
            self.assertFalse(set(doc[train]) & set(doc[test]))
            seen += list(np.flatnonzero(test))
        self.assertEqual(sorted(seen), list(range(len(doc))))

    def test_the_matched_figure_finds_the_signal_and_not_the_noise(self):
        for strength, low, high in ((4.0, 0.7, 1.0), (0.0, 0.42, 0.58)):
            X, y, doc, *_ = planted(strength)
            pairs = [(a, b) for d in range(30) for a, b in zip(
                np.flatnonzero((doc == d) & y), np.flatnonzero((doc == d) & ~y))]
            a, b = np.array(pairs).T
            for name in (str(sup.OLD), sup.MAIN):
                got = sup.matched_ceiling(X[a], X[b], doc[a])[name]
                self.assertTrue(low < got['auc'] < high, got)
                self.assertLess(got['ci'][0], got['auc'])

    def test_components_are_fitted_without_the_held_out_documents(self):
        X, y, doc, base, *_ = planted(2.0)
        train, test = next(ea.folds(doc))
        before = sup.probe(X, y, doc, 5, base)
        changed = X.copy()
        odd = doc == np.unique(doc[test])[0]
        changed[odd] = changed[odd] * 50 + 400 * np.random.default_rng(1).normal(size=X.shape[1])
        flipped = np.where(odd, ~y, y)
        after = sup.probe(changed, flipped, doc, 5, base)
        rest = test & ~odd
        self.assertTrue(rest.any())
        np.testing.assert_allclose(after[rest], before[rest])
        self.assertFalse(np.allclose(after[train], before[train]))  # there it is training data

    def test_the_rule_is_the_one_of_the_anchor_run(self):
        _, y, doc, base, noise, markers = planted(0.0)
        heads = np.random.default_rng(9).normal(size=(len(y), 2)) + 0.5 * y[:, None]
        cues = cue_columns(len(y))
        theirs = ea.helps(y, doc, base, heads, [noise[:, s] for s in range(noise.shape[1])], markers, cues)
        ours = sup.judge_score(y, doc, base, heads, cues, sup.others(y, doc, base, noise, markers, cues))
        self.assertEqual(ours['helps'], theirs['helps'])
        self.assertEqual(ours['gain'], theirs['gain'])
        self.assertEqual(ours['model']['auc'], theirs['models']['headline']['auc'])


class SurfaceCue(unittest.TestCase):
    """A label that follows a surface cue; a score that only knows the cue, and one that knows more."""

    def reading(self, own, n_docs=40, each=80, seed=3):
        rng = np.random.default_rng(seed)
        n = n_docs * each
        doc, base, cues = np.repeat(np.arange(n_docs), each), rng.normal(size=(n, 2)), rng.normal(size=(n, 3))
        more = rng.normal(size=n)
        y = rng.random(n) < 1 / (1 + np.exp(1 - 0.4 * base[:, 0] - 1.0 * cues[:, 0] - own * more))
        score = (cues[:, 0] + 0.2 * rng.normal(size=n) + own * more)[:, None]
        noise, markers = rng.normal(size=(n, ea.RANDOM_SEEDS, 1)), rng.normal(size=(n, 1))
        return sup.judge_score(y, doc, base, score, cues, sup.others(y, doc, base, noise, markers, cues))

    def test_a_surface_cue_alone_does_not_read_helps(self):
        got = self.reading(0.0)
        self.assertTrue(got['without_cues'])  # the rule of before EP-23 is met
        self.assertGreater(got['gain']['baseline']['value'], 0.05)
        self.assertFalse(got['helps'])
        self.assertEqual(got['reading'], 'not decided')

    def test_a_signal_beyond_the_cues_reads_helps(self):
        got = self.reading(1.0)
        self.assertEqual((got['helps'], got['reading']), (True, 'helps'))

    def test_the_full_vectors_are_held_to_the_cues_too(self):
        for beyond in (False, True):
            rng = np.random.default_rng(8)
            doc, base, cues = np.repeat(np.arange(30), 80), rng.normal(size=(2400, 2)), rng.normal(size=(2400, 3))
            X = rng.normal(size=(2400, 20))
            X[:, 0] += 5 * cues[:, 0]
            signal = cues[:, 0] + beyond * X[:, 1]
            y = rng.random(2400) < 1 / (1 + np.exp(1 - 0.4 * base[:, 0] - signal))
            got = sup.predict(y, doc, base, X, rng.normal(size=(2400, ea.RANDOM_SEEDS, 2)),
                              rng.normal(size=(2400, 2)), cues)[sup.MAIN]
            self.assertTrue(got['without_cues'])
            self.assertEqual(got['helps'], beyond)

    def test_an_interval_that_is_wide_or_narrow_is_read_as_such(self):
        for docs, each, want in ((8, 40, 'not decided'), (40, 100, 'no gain')):
            rng = np.random.default_rng(6)
            n = docs * each
            doc, base, cues = np.repeat(np.arange(docs), each), rng.normal(size=(n, 2)), rng.normal(size=(n, 3))
            y = rng.random(n) < 1 / (1 + np.exp(1 - 0.5 * base[:, 0]))
            # the small sample: a score that goes with the label in some documents and against it in others
            sign = np.where(doc % 2 == 0, 1, -1) if docs == 8 else 0
            score = rng.normal(size=(n, 1)) + (0.8 * sign * (y - y.mean()) + 0.35 * (docs == 8) * y)[:, None]
            rivals = sup.others(y, doc, base, rng.normal(size=(n, ea.RANDOM_SEEDS, 1)), rng.normal(size=(n, 1)), cues)
            got = sup.judge_score(y, doc, base, score, cues, rivals)
            self.assertEqual(got['reading'], want, got['gain']['baseline'])


class FoldSeeds(unittest.TestCase):
    def test_the_share_decides_and_the_rest_is_not_decided(self):
        for readings, want in ((['helps'] * 8 + ['not decided'] * 2, 'helps'),
                               (['helps'] * 7 + ['not decided'] * 3, 'not decided'),
                               (['no gain'] * 9 + ['not decided'], 'no gain'),
                               (['helps'] * 5 + ['no gain'] * 5, 'not decided')):
            got = sup.over_seeds([{'reading': r} for r in readings])
            self.assertEqual(got['reading'], want)
            self.assertEqual(got['share'], readings.count('helps') / 10)

    def test_t4_reads_helps_at_least_once(self):
        """D-030 item 11: T4 uses D-029's wording, not the 8-of-10 share."""
        for readings, want in ((['helps'] + ['not decided'] * 9, 'helps'),
                               (['helps'] + ['no gain'] * 9, 'helps'),
                               (['helps'] * 7 + ['not decided'] * 3, 'helps'),
                               (['not decided'] * 10, 'not decided'),
                               (['no gain'] * 10, 'no gain'),
                               (['no gain'] * 7 + ['not decided'] * 3, 'not decided')):
            each = [{'reading': r} for r in readings]
            self.assertEqual(sup.t4_reading(each), want)
            self.assertEqual(sup.over_seeds(each)['t4'], want)

    def test_t4_refuses_empty_or_unknown_readings(self):
        for bad in ([], [{'reading': 'maybe'}], [{'reading': 'helps'}, {'reading': 'great'}]):
            with self.assertRaises(ValueError):
                sup.t4_reading(bad)

    def test_the_known_split_is_not_in_the_set(self):
        """Its figure was known before the recipe, so it stands beside the set and decides nothing."""
        self.assertNotIn(ea.SEED, [outer for outer, _ in sup.FOLD_SEEDS])
        self.assertNotIn(sup.INNER_SEED, [inner for _, inner in sup.FOLD_SEEDS])
        self.assertEqual(len({s for pair in sup.FOLD_SEEDS for s in pair}), 2 * len(sup.FOLD_SEEDS))

    def test_the_seeds_change_the_folds_of_probe_and_penalty(self):
        X, y, doc, base, *_ = planted(1.0)
        with mock.patch.object(sup, 'PENALTIES', (10.0, 100.0)):
            one, other, inner = (sup.full_probe(X, y, doc, base, *s)[0] for s in ((1, 2), (3, 2), (1, 2)))
        np.testing.assert_array_equal(one, inner)
        self.assertFalse(np.allclose(one, other))
        with mock.patch.object(ea, 'folds', wraps=ea.folds) as folds, mock.patch.object(sup, 'PENALTIES', (10.0,)):
            sup.full_probe(X, y, doc, base, 5, 7)
        self.assertEqual({c.args[1:] for c in folds.call_args_list}, {(ea.FOLDS, 5), (sup.INNER, 7)})

    def test_a_stopped_run_goes_on_after_the_last_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, calls = Path(tmp) / 'fits.json', []

            def make():
                calls.append(1)
                return np.array([0.1, 1 / 3]), [10.0]
            first = sup.Fits(path, 'a')('x', make)
            again = sup.Fits(path, 'a')('x', make)
            np.testing.assert_array_equal(first[0], again[0])
            self.assertEqual((again[1], len(calls)), ([10.0], 1))
            sup.Fits(path, 'another freeze')('x', make)
            self.assertEqual(len(calls), 2)


class Plan(unittest.TestCase):
    """What has to be written before the run."""

    def test_the_rows_and_the_missing_correction_are_stated(self):
        got = sup.plan(['b', 'a'], expected('a', 'b'))
        self.assertEqual(got['rows_read']['count'], 3)
        self.assertEqual(got['rows_read']['rows'], [sup.TOGETHER, 'b', 'a'])
        self.assertIn('no correction', got['rows_read']['correction'])
        self.assertEqual(got['fold_seeds']['pairs'], [list(p) for p in sup.FOLD_SEEDS])
        self.assertIn('share', got['fold_seeds']['decides'])

    def test_expected_readings_must_be_complete(self):
        good = expected('a')
        for bad in (None, {}, {'a': good['a']}, good | {'other': good['a']}, good | {'a': {'reading': 'helps'}},
                    good | {'a': {'reading': 'maybe', 'reason': 'x'}}, good | {'a': {'reading': 'helps', 'reason': ' '}}):
            with self.assertRaisesRegex(SystemExit, 'refused.*expected reading'):
                sup.plan(['a'], bad)

    def test_no_fold_seeds_or_repeated_ones_are_refused(self):
        for bad in ((), ((1, 2), (1, 2))):
            with mock.patch.object(sup, 'FOLD_SEEDS', bad), self.assertRaisesRegex(SystemExit, 'refused.*fold seed'):
                sup.plan(['a'], expected('a'))


class Reading(unittest.TestCase):
    def setUp(self):
        small = mock.patch.object(sup, 'FOLD_SEEDS', SEEDS)
        small.start()
        self.addCleanup(small.stop)

    def test_a_no_gain_names_a_ceiling_that_does_not_pass(self):
        self.assertEqual(sup.with_ceiling('no gain', 'helps'), 'no gain')
        self.assertEqual(sup.with_ceiling('no gain', 'not decided'), 'no gain (ceiling: not decided)')
        for ceiling in ea.READINGS:
            self.assertEqual(sup.with_ceiling('helps', ceiling), 'helps')
            self.assertEqual(sup.with_ceiling('not decided', ceiling), 'not decided')

    def test_only_citations_and_notes_are_read_for_help(self):
        for group in ('all', 'pointer', 'reach'):
            got = self.run_of().prediction(self.part, True, group)
            self.assertNotIn('seeds', got)
            for row in got['dimensions'].values():
                self.assertIn('description', row['reading'])
                self.assertNotIn('help', row['reading'])

    def test_the_seed_set_decides_and_not_the_frozen_split(self):
        for frozen in (True, False):
            made = {str(k): {'helps': frozen} for k in sup.COMPONENTS} | {sup.MAIN: {'helps': frozen}}
            with mock.patch.object(sup, 'predict', return_value=made):
                got = self.run_of().prediction(self.part, True, sup.READ_FOR_HELP)
            self.assertFalse(got['ceiling_passes'])  # the vectors are noise on every seed pair
            self.assertEqual([s['seeds'] for s in got['seeds']['ceiling']['each']], [list(p) for p in SEEDS])
            for name, row in got['dimensions'].items():
                self.assertEqual(len(got['seeds']['dimensions'][name]['each']), len(SEEDS))
                self.assertIn(row['reading'].split(' (')[0], ('no gain', 'not decided'))

    def test_a_dimension_without_a_marker_score_says_so(self):
        got = self.run_of().prediction(self.part, True, sup.READ_FOR_HELP)['dimensions']
        self.assertIsNone(got['extra']['gain']['markers'])
        self.assertIn('no marker score', got['extra']['reading'])
        self.assertIsNotNone(got['attribution_frame']['gain']['markers'])
        self.assertNotIn('no marker score', got['attribution_frame']['reading'])

    def run_of(self):
        """A run on noise with lexicon 4: one headline dimension of the new names, one without markers."""
        rng, n = np.random.default_rng(4), 600
        doc = np.repeat(np.arange(20), 30)
        rows = {'label': np.where(rng.random(n) < 0.3, S, P), 'doc': doc, 'pos': np.tile(np.linspace(0, 1, 30), 20),
                'words': rng.integers(8, 40, n), 'area': np.arange(20) % 2}
        self.part = rows, None, np.arange(n)
        r = sup._Run.__new__(sup._Run)
        r.heads, r.names, r.lexicon = ['attribution_frame'], ['attribution_frame', 'extra'], 4
        r.texts = {i: rng.choice(['According to Reed, it rained.', 'It rained.']) for i in range(n)}
        r.scores, r.noise = rng.normal(size=(n, 2)), rng.normal(size=(n, ea.RANDOM_SEEDS))
        r.at, r.store = lambda rows: np.arange(len(rows)), mock.Mock()
        r.store.take.return_value = rng.normal(size=(n, 6)).astype(np.float32)
        r.fits = lambda name, make: make()
        return r


class Split(unittest.TestCase):
    def test_outside_sources_and_own_parts_are_told_apart(self):
        texts = {'The wall is dry [3].': sup.READ_FOR_HELP, 'The wall is dry (Marlow, 1999).': sup.READ_FOR_HELP,
                 'The gate was closed before dawn.12': sup.READ_FOR_HELP, 'The wall is dry (see Table 2).': 'pointer',
                 'As shown in Table 4, the wall is dry.': 'pointer',
                 'The wall is dry (see Table 2) [3].': sup.READ_FOR_HELP, 'The wall is dry.': None}
        bits = np.array([sum(1 << ea.FAMILIES.index(f) for f in ea.label(t)[2]) for t in texts])
        got = sup.mark_groups(bits)
        self.assertEqual([sup.READ_FOR_HELP if o else 'pointer' if p else None
                          for o, p in zip(got[sup.READ_FOR_HELP], got['pointer'])], list(texts.values()))


S, P, X = ea.SUPPORTED, ea.PLAIN, ea.EXCLUDED


class InReach(unittest.TestCase):
    def reach(self, label, doc, region, ordinal=None, near=None):
        n = len(label)
        return sup.in_reach({'label': np.array(label), 'doc': np.array(doc)}, np.array(region),
                            np.arange(n) if ordinal is None else np.array(ordinal), near)[0].tolist()

    def test_the_same_paragraph_is_in_reach_the_next_one_and_another_document_are_not(self):
        self.assertEqual(self.reach([P, P, S, P, P, P, P], [0] * 5 + [1] * 2, [0, 0, 0, 1, 1, 1, 1]),
                         [1, 1, -1, 0, 0, 0, 0])

    def test_a_sentence_with_its_own_mark_is_in_neither_group(self):
        self.assertEqual(self.reach([S, S, X, P], [0] * 4, [0] * 4), [-1, -1, -1, 1])

    def test_a_lone_sentence_and_one_beside_only_an_unclear_mark_are_in_neither_group(self):
        self.assertEqual(self.reach([P, P, X, P, S], [0] * 5, [0, 1, 1, 2, 2]), [-1, -1, -1, 1, -1])

    def test_neighbours_are_counted_in_the_source_and_inside_the_section(self):
        label, doc = [P, P, P, S, P, P], [0] * 6
        self.assertEqual(self.reach(label, doc, [0] * 6, near=2), [0, 1, 1, -1, 1, 1])
        self.assertEqual(self.reach(label, doc, [0] * 6, [0, 1, 2, 5, 6, 9], near=2), [0, 0, 0, -1, 1, -1])
        self.assertEqual(self.reach(label, doc, [0, 0, 0, 0, 1, 1], near=2), [0, 1, 1, -1, 0, 0])

    def test_size_counts_the_sentence_and_what_it_can_reach(self):
        rows = {'label': np.array([P, P, P, P]), 'doc': np.zeros(4, int)}
        self.assertEqual(sup.in_reach(rows, np.array([0, 0, 0, 1]), np.arange(4), None)[1].tolist(), [3, 3, 3, 1])
        self.assertEqual(sup.in_reach(rows, np.zeros(4, int), np.arange(4), 1)[1].tolist(), [2, 3, 3, 2])

    def test_pairs_keep_document_length_place_and_size(self):
        rng = np.random.default_rng(3)
        rows = {'doc': np.repeat(np.arange(6), 200), 'pos': np.tile(np.linspace(0, 1, 200), 6),
                'words': rng.integers(8, 40, 1200), 'keep': np.ones(1200, bool), 'size': rng.integers(2, 6, 1200),
                'label': np.where(rng.random(1200) < 0.2, S, P)}
        a, b = sup.match_reach(rows)[0].T
        self.assertGreater(len(a), 50)
        self.assertTrue((rows['doc'][a] == rows['doc'][b]).all() and (rows['size'][a] == rows['size'][b]).all())
        self.assertLessEqual(np.abs(np.log(rows['words'][a] / rows['words'][b])).max(), ea.LENGTH_CALIPER + 1e-9)
        self.assertLessEqual(np.abs(rows['pos'][a] - rows['pos'][b]).max(), ea.POSITION_CALIPER + 1e-9)
        self.assertEqual(len(set(b.tolist())), len(b))

    def test_paragraphs_are_read_from_the_document_and_a_cut_document_is_noticed(self):
        whole = '# A\n\nThe wall is dry. The gate was shut.\n\nThe lamp was lit.\n\n# B\n\nThe roof is old.\n'
        cut = '# A\n\nThe wall is dry.\n\nThe gate was shut.\n\nThe lamp was lit.\n\n# B\n\nThe roof is old.\n'
        a, b = sup.places('d', whole), sup.places('d', cut)
        self.assertEqual([p['paragraph'] for p in a.values()], [0, 0, 1, 2])
        self.assertEqual([p['known'] for p in a.values()], [True] * 4)
        self.assertEqual([p['known'] for p in b.values()], [False, False, False, True])
        self.assertEqual(len({p['section'] for p in b.values()}), 2)


def world_with_documents(root, reach_word):
    """The anchor's synthetic world, with the sentences in paragraphs of five and real sentence ids.

    ``reach_word``: sentences without a mark say it more often when their paragraph holds a mark."""
    paths = world(root, docs=40, n=100)
    rows = [json.loads(x) for x in paths['frame'].read_text().splitlines()]
    units = [json.loads(x) for x in paths['units'].read_text().splitlines()]
    texts, converted = [], root / 'converted'
    for d in range(40):
        rng, mine = random.Random(100 + d), range(d * 100, d * 100 + 100)
        marked = [ea.label(rows[i]['text'])[0] == 'supported' and rng.random() < 0.5 for i in mine]
        parts = []
        for p in range(20):
            here = list(mine)[p * 5:p * 5 + 5]
            near = any(marked[i - mine[0]] for i in here)
            for i in here:
                text = rows[i]['text']
                if not marked[i - mine[0]]:
                    text = ea.mask(text)[0]
                    if reach_word and rng.random() < (0.9 if near else 0.1):
                        text = text[:-1] + ' ought ought.'
                rows[i]['text'] = units[i]['text'] = text
            parts.append(' '.join(rows[i]['text'] for i in here))
        path = converted / rows[mine[0]]['doc_id']
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('# Part\n\n' + '\n\n'.join(parts) + '\n')
        found = list(sup.places(rows[mine[0]]['doc_id'], path.read_text()))
        assert len(found) == 100, len(found)
        for i, sid in zip(mine, found):
            rows[i]['sentence_id'], units[i]['members'] = sid, [sid]
    for key, data in (('frame', rows), ('units', units)):
        paths[key].write_text(''.join(json.dumps(r) + '\n' for r in data))
    texts = [u['text'] for u in units]
    np.save(paths['vectors'], ea.ec.vectors(StubEmbedder(), texts))
    sha = ea.ec.sha256
    paths['vectors'].with_suffix('.json').write_text(json.dumps({
        'units_sha256': sha(paths['units']), 'done': len(units), 'vectors_sha256': sha(paths['vectors']),
        'model_sha256': {'model.onnx': sha(paths['model_dir'] / 'model.onnx')}}))
    anchor = root / 'anchor'
    ea.read_sample(paths, anchor)
    sample = [json.loads(x) for x in (anchor / 'read-sample.jsonl').read_text().splitlines()]
    verdicts = root / 'verdicts.jsonl'
    verdicts.write_text(''.join(json.dumps({'key': r['key'], 'ok': True}) + '\n' for r in sample))
    ea.freeze(paths | {'verdicts': verdicts}, anchor, StubEmbedder(), 2)
    ea.run(anchor, StubEmbedder())
    return paths, anchor, converted


EXPECT = expected('prescriptive_descriptive', 'hedged_asserted', 'extra')


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.made = {}
        small = mock.patch.multiple(sup, COMPONENTS=(2, 4, 6), OLD=4, INNER=3, PENALTIES=(10.0, 1000.0), FOLD_SEEDS=SEEDS)
        small.start()
        cls.addClassCleanup(small.stop)
        for name, word in (('planted', True), ('noise', False)):
            root = Path(cls.tmp.name) / name
            root.mkdir()
            paths, anchor, converted = world_with_documents(root, word)
            out = root / 'out'
            frozen = sup.freeze(anchor, paths['pairs'], converted, out, StubEmbedder(), EXPECT)
            cls.made[name] = (paths, anchor, converted, out, frozen, sup.run(out, StubEmbedder()))

    def test_paragraphs_are_used_when_they_can_be_recovered(self):
        counts = self.made['planted'][4]['samples']['reach']
        self.assertEqual((counts['paragraphs_known'], counts['near']), (1.0, None))

    def test_part_four_gives_dimension_figures_only_when_the_ceiling_passes(self):
        good, bad = (self.made[n][5]['reach'] for n in ('planted', 'noise'))
        self.assertFalse(good['stopped'])
        self.assertIn('prescriptive_descriptive', good['prediction']['dimensions'])
        self.assertTrue(bad['stopped'])
        self.assertIn('ceiling', bad['prediction'])
        self.assertNotIn('dimensions', bad['prediction'])
        self.assertNotIn('dimensions', bad['matched'])

    def test_the_anchor_figures_come_back_for_the_whole_label(self):
        _, anchor, *_, result = self.made['planted']
        before = json.loads((anchor / 'results.json').read_text())
        mine = result['groups']['all']
        for name, d in mine['matched']['dimensions'].items():
            self.assertEqual(d['auc'], before['support']['dimensions'][name]['all']['auc'])
        head = mine['prediction']['dimensions'][sup.TOGETHER]
        self.assertEqual(head['gain']['baseline']['value'], before['prediction']['gain']['baseline']['value'])
        self.assertEqual(result['difference_from_anchor'], 0)

    def test_the_lexicon_of_the_anchor_is_recorded_and_printed(self):
        _, anchor, _, out, frozen, result = self.made['planted']
        self.assertEqual(frozen['lexicon'], json.loads((anchor / 'freeze.json').read_text())['lexicon'])
        self.assertEqual(result['lexicon'], frozen['lexicon'])
        self.assertIn('Lexicon version 2', (out / 'tables.md').read_text())

    def test_an_anchor_without_a_lexicon_version_is_refused(self):
        paths, anchor, converted, *_ = self.made['noise']
        path = anchor / 'freeze.json'
        before = path.read_text()
        path.write_text(json.dumps({k: v for k, v in json.loads(before).items() if k != 'lexicon'}))
        try:
            with self.assertRaisesRegex(SystemExit, 'names no lexicon version'):
                sup.freeze(anchor, paths['pairs'], converted, Path(self.tmp.name) / 'old', StubEmbedder(), EXPECT)
        finally:
            path.write_text(before)

    def test_the_grid_and_the_inner_folds_stand_in_the_freeze(self):
        settings = self.made['planted'][4]['settings']
        self.assertEqual((settings['PENALTIES'], settings['INNER']), ([10.0, 1000.0], 3))
        self.assertLessEqual({'INNER_SEED', 'MAIN', 'OLD', 'READ_FOR_HELP'}, set(settings))
        definitions = self.made['planted'][4]['definitions']
        self.assertIn('no regularisation', definitions['probe_old'])
        self.assertIn('upper bound', definitions['not_a_bound'])
        self.assertIn('no longer', definitions['read_for_help'])

    def test_what_was_written_before_the_run_stands_in_the_freeze_and_beside_the_figures(self):
        *_, out, frozen, result = self.made['planted']
        self.assertEqual(frozen['expected_readings'], EXPECT)
        self.assertEqual(frozen['rows_read']['count'], 4)
        self.assertEqual(frozen['fold_seeds']['pairs'], [list(p) for p in SEEDS])
        self.assertEqual(frozen['cues'], ea.CUES)
        self.assertIn('lexicon', frozen['known'])
        got = result['groups'][sup.READ_FOR_HELP]['prediction']
        self.assertEqual(len(got['seeds']['ceiling']['each']), len(SEEDS))
        tables = (out / 'tables.md').read_text()
        self.assertIn('4 rows are read', tables)
        self.assertIn('Expected before the run', tables)
        self.assertIn('31 / 41', tables)

    def test_a_planted_word_is_read_beside_the_cues_on_every_seed(self):
        # the word that goes with a mark in this world; in the other one it also goes with a mark nearby
        got = self.made['noise'][5]['groups'][sup.READ_FOR_HELP]['prediction']['seeds']['dimensions']
        self.assertEqual(got['prescriptive_descriptive']['reading'], 'helps')
        self.assertNotEqual(got['extra']['reading'], 'helps')

    def test_a_freeze_without_seeds_expected_readings_or_rows_is_refused(self):
        paths, anchor, converted, out, frozen, _ = self.made['noise']
        with self.assertRaises(TypeError):
            sup.freeze(anchor, paths['pairs'], converted, out, StubEmbedder())
        path = out / 'freeze.json'
        before = path.read_text()
        try:
            for key in ('fold_seeds', 'expected_readings', 'rows_read', 'cues'):
                path.write_text(json.dumps({k: v for k, v in json.loads(before).items() if k != key}))
                with self.assertRaisesRegex(SystemExit, f'refused.*{key}'):
                    sup.run(out, StubEmbedder())
            path.write_text(before)
            with mock.patch.object(sup, 'FOLD_SEEDS', SEEDS[:2]), self.assertRaisesRegex(SystemExit, 'refused.*fold_seeds'):
                sup.run(out, StubEmbedder())
            with mock.patch.dict(ea.CUES, {'question marks': r'[?]'}), self.assertRaisesRegex(SystemExit, 'refused.*cues'):
                sup.run(out, StubEmbedder())
        finally:
            path.write_text(before)

    def test_the_command_needs_expected_readings(self):
        err = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(err):
            sup.main(['freeze', '--out', 'x', '--anchor', 'a', '--pairs', 'p', '--converted', 'c'])
        self.assertIn('--expect-readings', err.getvalue())

    def test_every_figure_carries_the_caution(self):
        for name in self.made:
            tables = (self.made[name][3] / 'tables.md').read_text()
            for block in tables.split('### ')[1:]:
                if 'AUC' in block:
                    self.assertIn('not proof of an unsupported claim', block)

    def test_only_new_masked_texts_are_embedded_and_a_finished_run_embeds_nothing(self):
        out, result = self.made['planted'][3], self.made['planted'][5]
        self.assertGreater(result['vectors']['reused'], 0)
        self.assertEqual(result['vectors']['reused'] + result['vectors']['embedded'], result['vectors']['texts'])

        class Refusing(StubEmbedder):
            def embed(self, texts, level):
                raise AssertionError('embedded again')
        self.assertEqual(sup.run(out, Refusing())['reach'], result['reach'])

    def test_a_changed_input_is_refused(self):
        paths, anchor, converted, out, *_ = self.made['noise']
        for path in (paths['frame'], paths['units'], paths['vectors'], paths['pair_vectors'],
                     paths['pairs'] / 'extra.jsonl', anchor / 'masked-vectors.npy', anchor / 'freeze.json',
                     next(converted.rglob('*.md')), paths['model_dir'] / 'model.onnx'):
            before = path.read_bytes()
            path.write_bytes(before + b' ')
            try:
                with self.assertRaisesRegex(SystemExit, 'refused'):
                    sup.run(out, StubEmbedder())
            finally:
                path.write_bytes(before)

    def test_masked_vectors_that_the_model_does_not_give_are_refused(self):
        paths, anchor, converted, *_ = self.made['noise']
        path = anchor / 'masked-vectors.npy'
        before = path.read_bytes()
        np.save(path, np.roll(np.load(path), 1, axis=0))
        try:
            with self.assertRaisesRegex(SystemExit, 'refused'):
                sup.freeze(anchor, paths['pairs'], converted, Path(self.tmp.name) / 'other', StubEmbedder(), EXPECT)
        finally:
            path.write_bytes(before)


if __name__ == '__main__':
    unittest.main()
