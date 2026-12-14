"""MV-49 and MV-50 on invented sections, labels and losses, with a stand-in for the training library."""
import contextlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import move_tagger as t
from experiments import move_tagger_spread as s
from experiments import move_tagger_wide as w
from experiments import moves_zones as mz
from experiments.moves_inventory import kappa
from tests.test_move_tagger import NAMES, material, small_tokenizer

ROOT = Path(s.__file__).parents[1]
CHOSEN = [(1e-4, 12), (1e-4, 11), (1e-4, 10), (1e-4, 12), (1e-4, 12)]


def row_text(row):
    return next(x for x in (ROOT/'docs/todo-09-corpus.md').read_text().split('\n- [') if f'**{row}**' in x[:20])


class DrawTests(unittest.TestCase):
    def setUp(self):
        self.plan = t.assemble(*material(documents=30)[:3], small_tokenizer())

    def docs(self, *cell):
        return {self.plan.sections[u['section']]['doc'] for u in s.subset(self.plan, *cell).units}

    def test_shares_are_nested_drawn_by_whole_document_and_never_hold_the_test_fold(self):
        for test in range(5):
            training = {d for d, f in self.plan.fold.items() if f != test}
            for draw in range(5):
                quarter, half, most = (self.docs(test, draw, x) for x in (.25, .5, .75))
                self.assertTrue(quarter < half < most < training)
                self.assertEqual([len(x) for x in (quarter, half, most)],
                                 [math.floor(x * len(training) + .5) for x in (.25, .5, .75)])
                units = s.subset(self.plan, test, draw, .5).units
                self.assertEqual(len(units), sum(x['doc'] in half for x in self.plan.sections))

    def test_the_draws_are_fixed_and_differ(self):
        self.assertEqual(self.docs(0, 1, .5), self.docs(0, 1, .5))
        self.assertGreater(len({frozenset(self.docs(0, k, .5)) for k in range(5)}), 1)

    def test_a_smaller_share_gets_the_updates_of_the_whole(self):
        self.assertEqual(s.scaled(12, 158, 158), 12)
        self.assertEqual(s.scaled(12, 160, 40), 48)
        self.assertEqual(s.scaled(3, 160, 40), 12)
        self.assertEqual(s.scaled(10, 159, 79), 20)  # 80 updates an epoch against 40
        before = dict(s.own.SETTINGS)
        with s.schedule(48):
            self.assertEqual(s.own.updates(40), 960)
        self.assertEqual((s.own.SETTINGS, s.own.updates(160)), (before, 960))
        with self.assertRaises(KeyError), s.schedule(48):
            raise KeyError
        self.assertEqual(s.own.SETTINGS, before)


class SpreadTests(unittest.TestCase):
    def test_a_side_takes_the_first_models_that_did_not_stall(self):
        stalled = np.zeros((5, 15), bool)
        stalled[1, 3] = stalled[1, 5] = True
        self.assertEqual(s.side([3, 4, 5, 6], stalled, 2), [[3, 4], [4, 6], [3, 4], [3, 4], [3, 4]])
        self.assertEqual(s.side([3, 4, 5, 6], None, 2), [[3, 4]] * 5)
        stalled[2, [3, 4, 5]] = True
        self.assertIsNone(s.side([3, 4, 5, 6], stalled, 2))

    def given(self, noise, stall=()):
        rng = np.random.default_rng(3)
        truth = rng.integers(0, 3, 600)
        fold = np.arange(600) % 5
        p = np.full((15, 600, 9), .01)
        for i in range(15):
            said = np.where(rng.random(600) < noise, rng.integers(0, 3, 600), truth)
            p[i, np.arange(600), said] = 1
        stalled = np.zeros((5, 15), bool)
        for test, i in stall:
            stalled[test, i] = True
            p[i, fold == test] = 1 / 9
        return p, [t.CLASSES[i] for i in truth], fold, stalled

    def test_no_seed_noise_gives_no_spread_and_noise_gives_some(self):
        with mock.patch.object(s, 'SPLITS', 60):
            still = s.spread(*self.given(0))
            moved = s.spread(*self.given(.4))
            late = s.spread(*self.given(.0, [(k, 0) for k in range(5)]))
        self.assertEqual((still['rule'][2]['Z'], still['rule'][2]['without_one_seed']), (0, [0, 0]))
        self.assertGreater(moved['rule'][1]['Z'], moved['rule'][3]['Z'])
        self.assertGreater(moved['rule'][2]['Z'], .005)
        self.assertEqual(late['rule'][1]['Z'], 0)      # the rule replaces the stalled seed
        self.assertGreater(late['as_trained'][1]['Z'], .5)

    def test_a_difference_is_that_of_two_disjoint_means_over_the_same_sentences(self):
        p, truth, fold, stalled = self.given(.4)
        with mock.patch.object(s, 'SPLITS', 1):
            got = s.spread(p, truth, fold, stalled)
        order = np.random.default_rng(49000).permutation(15)
        one = lambda seeds: kappa(t.classes(p[seeds].mean(0)), truth)
        self.assertAlmostEqual(got['rule'][2]['Z'], abs(one(order[:2]) - one(order[7:9])), 12)

    def test_a_seed_is_left_out_with_the_splits_in_which_its_model_enters_a_mean(self):
        p, truth, fold, stalled = self.given(.4, [(1, 4), (3, 9)])
        with mock.patch.object(s, 'SPLITS', 60):
            got = s.spread(p, truth, fold, stalled)['rule'][2]
        rng, splits = np.random.default_rng(49000), []
        for _ in range(60):
            order = rng.permutation(15)
            sides, kappas = [s.side(x, stalled, 2) for x in (order[:7], order[7:14])], []
            for chosen in sides:
                mean = np.array([p[chosen[k], i].mean(0) for i, k in enumerate(fold)])
                kappas.append(kappa(t.classes(mean), truth))
            splits.append((abs(kappas[0] - kappas[1]), set(np.ravel(sides)), set(order[:14])))
        def values(at):
            return [np.percentile([x[0] for x in splits if i not in x[at]], 95) for i in range(15)
                    if any(i not in x[at] for x in splits)]
        entered, drawn = values(1), values(2)
        np.testing.assert_allclose(got['without_one_seed'], [min(entered), max(entered)])
        self.assertFalse(np.allclose([min(entered), max(entered)], [min(drawn), max(drawn)]))

    def test_the_share_of_stalled_starts_resamples_whole_seeds(self):
        stalled = np.zeros((5, 15), bool)
        stalled[:, 2] = True
        got = s.stall_share(stalled)
        self.assertEqual((got['models'], got['stalled'], got['by_fold']), (75, 5, [1] * 5))
        self.assertAlmostEqual(got['share'], 1 / 15)
        draws = np.random.default_rng(49001).integers(0, 15, size=(2000, 15))
        np.testing.assert_allclose(got['interval'], np.percentile((draws == 2).mean(1), [2.5, 97.5]))


class ReadingTests(unittest.TestCase):
    below, above = math.nextafter(.02, 0), math.nextafter(.02, 1)

    def test_mv49s_readings_in_order(self):
        def read(Z, low, high, why=()):
            return s.decide_spread(list(why), dict(Z=Z, without_one_seed=[low, high]))['number']
        self.assertEqual(read(.01, .01, .01, ['x']), 1)
        self.assertEqual(s.decide_spread(['x'], None)['number'], 1)
        self.assertEqual(read(self.below, .01, self.below), 2)
        self.assertEqual(read(.02, .02, .03), 3)
        self.assertEqual(read(.019, .01, .02), 4)
        self.assertEqual(read(.021, self.below, .03), 4)

    def test_the_floor_holds_for_a_model_that_did_not_stall(self):
        line = lambda **other: dict(name='m', finite=True, stalled=False, agreement=.6) | other
        self.assertEqual(s._untrained([line(), line(stalled=True, agreement=.1)]), [])
        for low in (math.nextafter(.6, 0), None):
            self.assertEqual(len(s._untrained([line(agreement=low)])), 1)

    def test_mv50s_readings_in_order(self):
        def read(figure, low, high, why=()):
            return s.decide_sizes(list(why), dict(figure=figure, interval=[low, high]))['number']
        self.assertEqual(read(.1, .05, .2, ['x']), 1)
        self.assertEqual(s.decide_sizes(['x'], None)['number'], 1)
        self.assertEqual(read(.02, math.nextafter(0, 1), .1), 2)
        self.assertEqual(read(self.below, .001, self.below), 3)
        self.assertEqual(read(-.1, -.2, 0), 3)
        for case in ((.02, 0, .1), (self.below, .001, .02), (None, None, None)):
            self.assertEqual(read(*case), 4)

    def test_the_readings_in_the_rows_words(self):
        for row, readings in s.READINGS.items():
            for text, _ in readings.values():
                self.assertIn(f'"{text}"', row_text(row))


class SizeFigureTests(unittest.TestCase):
    def test_each_gain_is_the_whole_less_the_share_with_draws_and_documents_resampled(self):
        rng = np.random.default_rng(1)
        truth = [NAMES[i] for i in rng.integers(0, 3, 90)]
        docs = [f'd{i % 6}' for i in range(90)]
        wrong = lambda share: [NAMES[rng.integers(3)] if rng.random() < share else x for x in truth]
        given = {q: [wrong(x) for _ in range(5)] for q, x in ((.25, .6), (.5, .4), (.75, .2), (1., .1))}
        with mock.patch.object(s.own, 'DRAWS', 40):
            got = s.sizes(given, truth, docs)
        mean = lambda q: np.mean([kappa(x, truth) for x in given[q]])
        for q in (.25, .5, .75):
            self.assertAlmostEqual(got['gain'][q]['figure'], mean(1.) - mean(q), 12)
        self.assertAlmostEqual(got['kappa'][.5]['figure'], mean(.5), 12)
        weights = mz.resample_counts(6, 40, 36100)[:, [i % 6 for i in range(90)]]
        picks = np.random.default_rng(50200).integers(0, 5, size=(40, 4, 5))
        k = lambda q, at: np.array([np.mean([kappa(given[q][j], truth, weights[b]) for j in picks[b, at]])
                                    for b in range(40)])
        np.testing.assert_allclose(got['gain'][.5]['interval'], np.percentile(k(1., 3) - k(.5, 1), [2.5, 97.5]))


class Stand:
    """In place of the training library: a model knows its own errors by its seed and by how much it has read."""
    precision, card = '32-bit', 'invented card'

    def __init__(self, plan):
        self.plan, self.stall, self.broken, self.log = plan, set(), set(), []

    def train(self, units, kind, rate, seed, stop, after=None):
        folds = {self.plan.sections[u['section']]['fold'] for u in units}
        self.log.append(dict(what='train', seed=seed, rate=rate, stop=stop, sections=len(units), kind=kind,
                             epochs=s.own.SETTINGS['epochs'], folds=folds))
        base, late = w.class_share_loss(units), seed in self.stall
        model = dict(seed=seed, sections=len(units), folds=sorted(folds))
        if seed in self.broken:
            return model, dict(finite=False, losses=[base], updates=1)
        return model, dict(finite=True, losses=[base if late and i < stop / 2 else base * .4 for i in range(stop)],
                           updates=stop * math.ceil(len(units) / 2))

    def probabilities(self, model, units):
        folds = {self.plan.sections[u['section']]['fold'] for u in units}
        self.log.append(dict(what='probabilities', outside=sorted(folds - set(model['folds']))))
        rng, out = np.random.default_rng([model['seed'], model['sections']]), []
        for u in units:
            p = u['soft'] + 1e-3
            miss = rng.random(len(p)) < 1.5 / model['sections']
            p[miss] = rng.random((int(miss.sum()), 9))
            out.append(p / p.sum(1, keepdims=True))
        return out

    def save(self, model, path):
        path.write_text(json.dumps(model))

    def load(self, path):
        return json.loads(path.read_text())


class StageTests(unittest.TestCase):
    """Both rows on files, from the freeze to the read; MV-36's output, the weights and training are invented."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        model, self.before, self.extra = self.root/'model', self.root/'mv36', self.root/'extra'
        self.out = {'MV-49': self.root/'mv49', 'MV-50': self.root/'mv50'}
        for x in (model, self.before, self.extra):
            x.mkdir()
        small_tokenizer().save(str(model/'tokenizer.json'))
        for name in ('config.json', 'model.safetensors', 'tokenizer_config.json', 'special_tokens_map.json'):
            (model/name).write_text('{}')
        patch = lambda *a, **k: self.enterContext(mock.patch.object(*a, **k))
        rows, texts, L = material(documents=15)
        patch(s.own, '_load', side_effect=lambda: ([dict(r) for r in rows], texts, L, {'invented': 'x'}))
        patch(s.own, 'MODEL_DIR', model)
        patch(s.own, 'PYTHON', Path(sys.executable))
        patch(s.own, 'FILES', {p.name: mz.ec.sha256(p) for p in sorted(model.iterdir())})
        patch(s.own, 'EXPECTED', s.own.counts_of(s.own.assemble(rows, texts, L, small_tokenizer())))
        patch(s.own, 'DRAWS', 20)
        patch(s, 'SPLITS', 40)
        patch(s, 'MV36', self.before)
        patch(s, 'EXTRA', self.extra)
        patch(s, 'OUT', self.out)
        (self.before/'freeze.json').write_text(json.dumps(s.own._build().snapshot))
        self.digest36 = mz.ec.sha256(self.before/'freeze.json')
        patch(s, 'MV36_FREEZE', self.digest36)
        for test, (rate, epochs) in enumerate(CHOSEN):
            for seed in t.SETTINGS['final_seeds']:
                (self.before/f'final-{test}-{seed}.json').write_text(json.dumps(
                    dict(test_fold=test, seed=seed, rate=rate, epochs=epochs, freeze_sha256=self.digest36)))
        self.plan = s.own.assemble(*s.own._load()[:3], small_tokenizer())
        self.merged = patch(s.own.ms, 'on_main', return_value=True)
        self.enterContext(mock.patch.dict(os.environ, GQ_LEASE='lease-1'))
        self.stand = Stand(self.plan)
        patch(s.own, '_engine', side_effect=lambda: self.stand)
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))

    def prepare(self):
        for row in s.GATES:
            s.freeze(row)
            self.confirm(row)

    def confirm(self, row, **other):
        (self.root/f'{s.GATES[row]}.json').write_text(json.dumps(dict(
            gate=s.GATES[row], threshold='test', metric='test', confirmed_by='fixture',
            confirmed_at='2026-12-14T00:00:00Z', freeze_sha256=mz.ec.sha256(self.out[row]/'freeze.json'),
            module_sha256=mz.ec.sha256(s.__file__)) | other))

    def stage(self, row, name, numbers=()):
        return s.run(row, name, list(numbers), self.root)

    def results(self, row):
        self.stage(row, 'read')
        return json.loads((self.out[row]/'results.json').read_bytes())

    def tests_read(self):
        return [e for e in self.stand.log if e['what'] == 'probabilities' and e['outside']]

    def test_the_freezes_repeat_mv36_and_hold_no_private_key(self):
        self.prepare()
        for row, out in self.out.items():
            got = json.loads((out/'freeze.json').read_bytes())
            self.assertEqual((got['row'], got['module_sha256']), (row, mz.ec.sha256(s.__file__)))
            self.assertEqual([tuple(x) for x in got['chosen']], CHOSEN)
            self.assertEqual(got['reused_sha256']['move_tagger_wide.py'], mz.ec.sha256(w.__file__))
            self.assertNotIn('doc0', json.dumps(got))
            with self.assertRaisesRegex(SystemExit, 'exists'):
                s.freeze(row)

    def test_freeze_stops_on_another_plan_and_after_a_prediction(self):
        with mock.patch.object(s, 'MV36_FREEZE', 'x'), self.assertRaisesRegex(SystemExit, 'freeze.json'):
            s.freeze('MV-49')
        (self.extra/'predictions.npz').write_text('')
        with self.assertRaisesRegex(SystemExit, 'prediction'):
            s.freeze('MV-49')

    def test_every_later_stage_refuses_until_the_record_is_on_main(self):
        self.prepare()
        for row, name, numbers in (('MV-49', 'extra', [36004]), ('MV-49', 'predict', []), ('MV-49', 'read', []),
                                   ('MV-50', 'fit', [0]), ('MV-50', 'predict', []), ('MV-50', 'read', [])):
            with self.subTest(row=row, stage=name):
                for wrong in (dict(freeze_sha256='x'), dict(module_sha256='x'), dict(confirmed_by='')):
                    self.confirm(row, **wrong)
                    with self.assertRaisesRegex(SystemExit, 'refused'):
                        self.stage(row, name, numbers)
                self.confirm(row)
                self.merged.return_value = False
                with self.assertRaisesRegex(SystemExit, 'not merged'):
                    self.stage(row, name, numbers)
                self.merged.return_value = True
                with mock.patch.dict(os.environ, GQ_LEASE=' '), self.assertRaisesRegex(SystemExit, 'lease'):
                    self.stage(row, name, numbers)
        self.assertEqual(self.stand.log, [])

    def test_the_extra_seeds_are_trained_as_mv36_froze_its_final_models(self):
        self.prepare()
        for wrong in ([], [36003], [36019]):
            with self.assertRaisesRegex(SystemExit, 'seeds'):
                self.stage('MV-49', 'extra', wrong)
        self.stage('MV-49', 'extra', [36004, 36005])
        made = [e for e in self.stand.log if e['what'] == 'train']
        self.assertEqual([(e['rate'], e['stop']) for e in made], CHOSEN * 2)
        self.assertEqual({(e['epochs'], e['kind'], len(e['folds'])) for e in made}, {(12, 'soft', 4)})
        line = json.loads((self.extra/'final-1-36005.json').read_bytes())
        self.assertEqual((line['freeze_sha256'], line['seed'], line['test_fold']), (self.digest36, 36005, 1))
        self.stand.log.clear()
        self.stage('MV-49', 'extra', [36004, 36005])
        self.assertEqual(self.stand.log, [])
        with self.assertRaisesRegex(SystemExit, 'final-0-36006'):
            self.stage('MV-49', 'predict')
        self.assertEqual(self.tests_read(), [])

    def test_mv49_from_the_models_to_its_one_read(self):
        self.prepare()
        self.stand.stall = {36007}
        self.stage('MV-49', 'extra', s.SEEDS)
        with self.assertRaisesRegex(SystemExit, 'not complete'):
            self.stage('MV-49', 'read')
        self.stage('MV-49', 'predict')
        self.assertEqual(len(self.tests_read()), 75)
        got = self.results('MV-49')
        self.assertIn(got['reading']['number'], (2, 3, 4))
        self.assertEqual((got['stalled']['stalled'], got['stalled']['by_seed']['36007']), (5, 5))
        self.assertEqual(len(got['beside_deciding_nothing']['each_model']), 75)
        self.assertNotIn('doc0', json.dumps(got))
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.stage('MV-49', 'read')

    def test_a_model_that_lost_its_numbers_reads_one(self):
        self.prepare()
        self.stand.broken = {36010}
        self.stage('MV-49', 'extra', s.SEEDS)
        self.stage('MV-49', 'predict')
        got = self.results('MV-49')['reading']
        self.assertEqual((got['number'], len(got['why'])), (1, 5))

    def test_a_model_under_the_floor_reads_one(self):
        self.prepare()
        self.stage('MV-49', 'extra', s.SEEDS)
        path = self.extra/'final-2-36009.json'
        path.write_text(json.dumps(json.loads(path.read_bytes()) | dict(agreement=math.nextafter(.6, 0))))
        self.stage('MV-49', 'predict')
        got = self.results('MV-49')['reading']
        self.assertEqual((got['number'], len(got['why'])), (1, 1))
        self.assertIn('final-2-36009: under the floor', got['why'][0])

    def test_more_than_a_tenth_of_the_splits_left_out_reads_one(self):
        self.prepare()
        self.stage('MV-49', 'extra', s.SEEDS)
        self.stage('MV-49', 'predict')
        figures = s.spread
        for left_out, not_decided in ((4, False), (5, True)):  # of 40
            def changed(*given):
                out = figures(*given)
                out['rule'][2]['left_out'] = left_out
                return out
            with self.subTest(left_out), mock.patch.object(s, 'spread', side_effect=changed):
                got = self.results('MV-49')['reading']
                self.assertEqual((got['number'] == 1, len(got['why'])), (not_decided, int(not_decided)))
                (self.out['MV-49']/'results.json').unlink()

    def test_another_models_weights_or_pair_refuse(self):
        self.prepare()
        self.stage('MV-49', 'extra', s.SEEDS)
        path = self.extra/'final-2-36009.json'
        line = json.loads(path.read_bytes())
        path.write_text(json.dumps(line | dict(epochs=9)))
        with self.assertRaisesRegex(SystemExit, 'final-2-36009'):
            self.stage('MV-49', 'predict')
        path.write_text(json.dumps(line))
        (self.extra/'final-2-36009.safetensors').write_text('other')
        with self.assertRaisesRegex(SystemExit, 'final-2-36009'):
            self.stage('MV-49', 'predict')
        self.assertEqual(self.tests_read(), [])

    def fit_all(self):
        for draw in range(5):
            self.stage('MV-50', 'fit', [draw])

    def test_mv50_fits_one_draw_a_job_goes_on_where_it_stopped_and_replaces_a_stall(self):
        self.prepare()
        with self.assertRaisesRegex(SystemExit, 'draw'):
            self.stage('MV-50', 'fit', [5])
        self.stand.stall = {50110}
        self.stage('MV-50', 'fit', [1])
        made = [e for e in self.stand.log if e['what'] == 'train']
        self.assertEqual([e['seed'] for e in made], [50110, 50111] * 15)
        whole = 24  # sections of four training folds of three documents
        for e in made:
            self.assertEqual(e['epochs'], s.scaled(12, whole, e['sections']))
        self.assertEqual([p.name for p in self.out['MV-50'].glob('draw-*')], ['draw-1'])
        gone = self.out['MV-50']/'draw-1'/'share-50-3-50111.json'
        gone.unlink()
        self.stand.log.clear()
        self.stage('MV-50', 'fit', [1])
        self.assertEqual([e['seed'] for e in self.stand.log if e['what'] == 'train'], [50111])
        self.assertEqual(self.tests_read(), [])

    def test_a_smaller_share_is_judged_at_the_same_place_of_its_longer_schedule(self):
        self.prepare()
        trained = self.stand.train

        def slow(units, *rest):  # no better than the class shares through epoch 3, well trained after it
            model, info = trained(units, *rest)
            base = w.class_share_loss(units)
            return model, info | dict(losses=[base] * 3 + info['losses'][3:])
        with mock.patch.object(self.stand, 'train', side_effect=slow):
            self.stage('MV-50', 'fit', [0])
        self.assertEqual([e['seed'] for e in self.stand.log if e['what'] == 'train'], [50100] * 15)

    def test_another_models_weights_refuse_mv50s_predict(self):
        self.prepare()
        self.fit_all()
        (self.out['MV-50']/'draw-3'/'share-75-4-50130.safetensors').write_text('other')
        with self.assertRaisesRegex(SystemExit, 'share-75-4-50130'):
            self.stage('MV-50', 'predict')
        self.assertEqual(self.tests_read(), [])

    def test_mv50_from_the_fits_to_its_one_read(self):
        self.prepare()
        self.stand.stall = {36005}
        self.stage('MV-49', 'extra', s.SEEDS)
        self.stage('MV-50', 'fit', [0])
        with self.assertRaisesRegex(SystemExit, 'absent'):
            self.stage('MV-50', 'predict')
        self.assertEqual(self.tests_read(), [])
        self.fit_all()
        self.stage('MV-50', 'predict')
        self.assertEqual(len(self.tests_read()), 75)
        with self.assertRaisesRegex(SystemExit, 'MV-49'):
            self.stage('MV-50', 'read')
        self.stage('MV-49', 'predict')
        got = self.results('MV-50')
        self.assertIn(got['reading']['number'], (2, 3, 4))
        self.assertEqual(got['whole_seeds'], [[36004, 36006, 36007, 36008, 36009]] * 5)
        self.assertEqual(set(got['figures']['gain']), {'0.25', '0.5', '0.75'})
        self.assertEqual([x['models'] for x in got['stalled']], [25, 25, 25])
        self.assertNotIn('doc0', json.dumps(got))

    def test_a_cell_with_five_stalls_reads_one_and_no_test_fold_is_read_for_it(self):
        self.prepare()
        self.stand.stall = {50120 + i for i in range(5)}
        self.stage('MV-49', 'extra', s.SEEDS)
        self.stage('MV-49', 'predict')
        self.stand.log.clear()
        self.fit_all()
        self.stage('MV-50', 'predict')
        self.assertEqual(self.tests_read(), [])
        got = self.results('MV-50')
        self.assertEqual((got['reading']['number'], got['figures']), (1, None))


class RecordTests(unittest.TestCase):
    def test_the_records_stand_for_this_module_and_repeat_the_rows_rules(self):
        for row, gate in s.GATES.items():
            record = json.loads((ROOT/f'experiments/preregistration/{gate}.json').read_bytes())
            with self.subTest(row):
                self.assertEqual((record['row'], record['module_sha256']), (row, mz.ec.sha256(s.__file__)))
                self.assertEqual((record['settings'], record['counts']), (s.SETTINGS[row], t.EXPECTED))
                self.assertNotIn('.md#', json.dumps(record))
                for key in ('population', 'metric', 'threshold', 'consequences', 'beside', 'limits'):
                    self.assertIn(record[key], row_text(row), key)


if __name__ == '__main__':
    unittest.main()
