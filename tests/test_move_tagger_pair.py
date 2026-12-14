"""MV-54 on invented sections, labels and losses, with a stand-in for the training library."""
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
from experiments import move_tagger_pair as p
from experiments import moves_zones as mz
from experiments.moves_inventory import kappa
from tests.test_move_tagger import material, small_tokenizer
from tests.test_move_tagger_spread import CHOSEN, row_text

ROOT = Path(p.__file__).parents[1]


def zones_for(rows, seed=5):
    """{sentence id: both readers' zones}, invented: one per paragraph of four and six, none in every fifth
    section."""
    rng, out, drawn = np.random.default_rng(seed), {}, {}
    sections = list(dict.fromkeys(r['section'] for r in rows))
    for r in rows:
        if sections.index(r['section']) % 5 == 4:
            continue
        paragraph = r['section'], r['at'] >= 4
        if paragraph not in drawn:
            m = int(rng.integers(3))
            drawn[paragraph] = p.ZONES[m], p.ZONES[(m + (len(drawn) % 6 == 5)) % 3]
        out[r['sid']] = drawn[paragraph]
    return out


def plan_of(documents=15):
    rows, texts, L = material(documents=documents)
    return p.join(t.assemble(rows, texts, L, small_tokenizer()), zones_for(rows))


class TargetTests(unittest.TestCase):
    def test_a_zone_is_joined_by_the_sentences_id_and_a_sentence_without_one_has_no_target(self):
        rows, texts, L = material()
        zones = zones_for(rows)
        zones[rows[0]['sid']] = 'frame', 'method'
        zones[rows[1]['sid']] = 'other', 'other'
        plan = p.join(t.assemble(rows, texts, L, small_tokenizer()), zones)
        shared = np.concatenate([u['shared'] for u in plan.units])
        at = p.HEADS['zones'].start
        for r in plan.rows:
            got, pair = shared[r['n'], at:], zones.get(r['sid'])
            self.assertAlmostEqual(got.sum(), float(pair is not None))
            for zone in pair or ():
                self.assertGreaterEqual(got[p.ZONES.index(zone)], .5)
        self.assertEqual(plan.truth['zones'][0], None)      # the readers differ
        self.assertEqual(plan.truth['zones'][1], None)      # ``other`` is no zone
        agreed = [r for r in plan.rows if (z := zones.get(r['sid'])) and z[0] == z[1] != 'other']
        self.assertEqual([i for i, x in enumerate(plan.truth['zones']) if x], [r['n'] for r in agreed])
        self.assertEqual([plan.truth['moves'][r['n']] for r in plan.rows], plan.labels)

    def test_a_zone_of_a_sentence_the_plan_does_not_hold_refuses(self):
        rows, texts, L = material()
        with self.assertRaisesRegex(SystemExit, 'sentence'):
            p.join(t.assemble(rows, texts, L, small_tokenizer()), {'elsewhere': ('frame', 'frame')})

    def test_an_arm_holds_the_targets_of_its_own_heads_and_the_shared_one_holds_both(self):
        for u in plan_of().units:
            np.testing.assert_array_equal(u['shared'][:, p.HEADS['moves']], u['soft'])
            np.testing.assert_array_equal(u['shared'], u['moves'] + u['zones'])
            self.assertEqual(u['moves'][:, p.HEADS['zones']].any(), False)
            self.assertEqual(u['zones'][:, p.HEADS['moves']].any(), False)


class ReadingTests(unittest.TestCase):
    below = math.nextafter(.03, 0)

    none_stalled = {arm: {head: dict(models=15, stalled=0) for head in heads} for arm, heads in p.ARMS.items()}

    def read(self, moves, zones, why=(), **other):
        """``other``: {a value's name: (moves, zones)} where it is not as D."""
        given = {name: other.get(name, (moves, zones)) for name in p.DECIDING}
        return p.decide(list(why), {h: {name: dict(figure=x[i][0], interval=[*x[i][1:]]) for name, x in given.items()}
                                    for i, h in enumerate(p.HEADS)}, self.none_stalled)

    def test_the_readings_in_order(self):
        fine, none = (0., -.01, .01), (None, None, None)
        number = lambda *a, **k: self.read(*a, **k)['number']
        self.assertEqual(number((-.2, -.3, -.1), fine, why=['x']), 1)
        self.assertEqual(p.decide(['x'], None, self.none_stalled)['number'], 1)
        self.assertEqual(number((-.03, -.05, -1e-9), fine), 2)
        self.assertEqual(number(fine, (-.05, -.09, -1e-9)), 2)
        self.assertEqual(number(fine, fine), 3)
        self.assertEqual(number((-self.below, -self.below, .1), (0, -.049, .1)), 3)
        for moves, zones in (((-.03, -.05, 0), fine), ((-self.below, -.05, -.001), fine), ((0, -.03, .1), fine),
                             (fine, (0, -.05, .1)), (none, fine), (fine, none)):
            self.assertEqual(number(moves, zones), 4)

    def test_two_and_three_hold_only_with_each_place_left_out_too(self):
        fine, bad, none = (0., -.01, .01), (-.2, -.3, -.1), (None, None, None)
        self.assertEqual(p.DECIDING, ('D', 'D_without_1', 'D_without_2', 'D_without_3'))
        for name in p.DECIDING:
            with self.subTest(name):
                for one in (fine, (-self.below, -.3, -.1), (-.2, -.3, 0), none):
                    self.assertEqual(self.read(bad, fine, **{name: (one, fine)})['number'], 4)
                for one in ((0, -.05, .01), bad, none):
                    self.assertEqual(self.read(fine, fine, **{name: (fine, one)})['number'], 4)
                # one head that meets (2) whole is enough, and it alone is named
                got = self.read(bad, bad, **{name: (bad, fine)})
                self.assertEqual((got['number'], got['heads']), (2, ['moves']))

    def test_every_reading_says_in_its_text_how_many_starts_stalled(self):
        stalled = dict(moves=dict(moves=dict(models=15, stalled=0)), zones=dict(zones=dict(models=16, stalled=1)),
                       shared=dict(moves=dict(models=17, stalled=2), zones=dict(models=25, stalled=10)))
        fine = {h: {name: dict(figure=0., interval=[-.01, .01]) for name in p.DECIDING} for h in p.HEADS}
        for why in ([], ['x']):
            text = p.decide(why, fine, stalled)['text']
            self.assertTrue(text.startswith(p.READINGS[1 if why else 3][0]))
            for part in ('moves arm, head moves 0 of 15', 'zones arm, head zones 1 of 16',
                         'shared arm, head moves 2 of 17', 'shared arm, head zones 10 of 25'):
                self.assertIn(part, text)

    def test_a_disturbed_head_is_named(self):
        bad = (-.2, -.3, -.1)
        self.assertEqual(self.read(bad, (0, 0, 0))['heads'], ['moves'])
        self.assertEqual(self.read(bad, bad)['heads'], ['moves', 'zones'])
        self.assertEqual(self.read((0, 0, 0), (0, 0, 0))['heads'], [])

    def test_the_readings_in_the_rows_words(self):
        for text, _ in p.READINGS.values():
            self.assertIn(f'"{text}"', row_text('MV-54'))
        self.assertIn(p.READINGS[3][1], row_text('MV-54'))


class FigureTests(unittest.TestCase):
    """What a second task does to the first is planted in the predictions."""

    def given(self, worse):
        plan, rng = plan_of(30), np.random.default_rng(2)
        total = len(plan.truth['moves'])
        final = np.full((len(p.SIDES), p.COUNTED, total, p.WIDTH), .01)
        for i, (arm, head) in enumerate(p.SIDES):
            names = p.NAMES[head]
            wrong = np.random.default_rng(1).random(total) < .2     # the same sentences on both sides
            if arm == 'shared' and head in worse:
                wrong |= rng.random(total) < .3
            for n, x in enumerate(plan.truth[head]):
                right = names.index(x or names[0])
                final[i, :, n, p.HEADS[head].start + (right + wrong[n]) % 3] = 1
        with mock.patch.object(p.own, 'DRAWS', 200):
            return plan, final, p.figures(plan, final)

    def test_a_planted_conflict_shows_as_disturbance_and_an_unrelated_task_does_not(self):
        for worse in ([], ['moves'], ['zones'], ['moves', 'zones']):
            with self.subTest(worse=worse):
                got = p.decide([], self.given(worse)[2], ReadingTests.none_stalled)
                self.assertEqual((got['number'], got['heads']), (2 if worse else 3, worse))

    def test_d_is_the_shared_models_kappa_less_that_of_the_head_alone(self):
        plan, final, got = self.given(['moves'])
        at = [i for i, x in enumerate(plan.truth['moves']) if x]
        k = lambda side: kappa([t.CLASSES[i] for i in final[side].mean(0)[at, :9].argmax(1)],
                               [plan.truth['moves'][i] for i in at])
        alone, shared = p.SIDES.index(('moves', 'moves')), p.SIDES.index(('shared', 'moves'))
        self.assertAlmostEqual(got['moves']['D']['figure'], k(shared) - k(alone), 12)
        self.assertEqual(got['moves']['D']['sentences'], len(at))

    def test_each_place_is_left_out_on_both_sides_under_the_same_resamples(self):
        plan = plan_of(30)
        final = np.random.default_rng(4).random((len(p.SIDES), p.COUNTED, len(plan.doc), p.WIDTH))
        with mock.patch.object(p.own, 'DRAWS', 50):
            got = p.figures(plan, final)
            for head, names in p.NAMES.items():
                at = [i for i, x in enumerate(plan.truth[head]) if x]
                truth = [plan.truth[head][i] for i in at]
                for left in range(p.COUNTED):
                    two = [j for j in range(p.COUNTED) if j != left]
                    alone, shared = ([names[i] for i in final[p.SIDES.index((arm, head))][two][:, at][
                        :, :, p.HEADS[head]].mean(0).argmax(1)] for arm in (head, 'shared'))
                    want = p.own.resampled([plan.doc[i] for i in at], p.SETTINGS['interval_seeds'][head],
                                           lambda w: dict(D=kappa(shared, truth, w) - kappa(alone, truth, w)))['D']
                    mine = got[head][f'D_without_{left + 1}']
                    self.assertAlmostEqual(mine['figure'], want['figure'], 12)
                    np.testing.assert_allclose(mine['interval'], want['interval'], atol=1e-12)

    def test_a_loss_that_one_place_alone_carries_is_not_told_from_the_seeds(self):
        plan, hit = plan_of(30), np.random.default_rng(2)
        final = np.zeros((len(p.SIDES), p.COUNTED, len(plan.doc), p.WIDTH))
        wrong = hit.random(len(plan.doc)) < .3
        for i, (arm, head) in enumerate(p.SIDES):
            first, names = p.HEADS[head].start, p.NAMES[head]
            for n, x in enumerate(plan.truth[head]):
                right = names.index(x or names[0])
                final[i, :, n, first + right], final[i, :, n, first + (right + 1) % 3] = .4, .3
                if arm == 'shared' and head == 'moves' and wrong[n]:
                    final[i, 1, n, p.HEADS[head]] = np.eye(len(names))[(right + 1) % 3]
        with mock.patch.object(p.own, 'DRAWS', 200):
            got = p.figures(plan, final)
        self.assertLess(got['moves']['D']['interval'][1], -p.BARS['moves'])
        self.assertEqual(got['moves']['D_without_2']['figure'], 0)
        self.assertEqual(p.decide([], got, ReadingTests.none_stalled)['number'], 4)


class LossTests(unittest.TestCase):
    def test_a_partly_labelled_sections_loss_is_the_mean_of_its_labelled_sentences(self):
        """MV-36's loss on numpy arrays; the training tests ask the same of the real one."""
        def one(logits, target):
            has = target.sum(1) > 0
            return -(target*(logits - np.log(np.exp(logits).sum(1, keepdims=True)))).sum(1)[has].mean()
        logits, target = np.random.default_rng(3).normal(size=(8, p.WIDTH)), np.zeros((8, p.WIDTH))
        target[:, 2] = target[:2, p.HEADS['zones'].start + 1] = 1
        seen = []
        with mock.patch.object(p.own, 'loss_of', one), p.two_heads(seen):
            got = p.own.loss_of(logits, target)
        want = one(logits[:, p.HEADS['moves']], target[:, p.HEADS['moves']]), one(
            logits[:2, p.HEADS['zones']], target[:2, p.HEADS['zones']])
        np.testing.assert_allclose(seen, [want])
        self.assertAlmostEqual(got, sum(want), 12)


class Stand:
    """In place of the training library: what a model gets wrong hangs on its seed and its arm."""
    precision, card = '32-bit', 'invented card'

    def __init__(self, plan):
        self.plan, self.stall, self.broken, self.weak, self.log = plan, set(), set(), set(), []
        self.attempt = 1

    def folds(self, units):
        return sorted({self.plan.sections[u['section']]['fold'] for u in units})

    def fit(self, units, arm, rate, seed, epochs):
        self.log.append(dict(what='fit', arm=arm, seed=seed, rate=rate, epochs=epochs, folds=self.folds(units)))
        model = dict(seed=seed, arm=arm, folds=self.folds(units), attempt=self.attempt)
        base = {h: p.share_loss(units, h) for h in p.ARMS[arm]}
        if (arm, seed) in self.broken:
            return model, dict(finite=False, losses={h: [x] for h, x in base.items()}, updates=1)
        return model, dict(finite=True, updates=1, losses={
            h: [x if (arm, h, seed) in self.stall else .4 * x] * epochs for h, x in base.items()})

    def probabilities(self, model, units):
        outside = sorted(set(self.folds(units)) - set(model['folds']))
        self.log.append(dict(what='probabilities', outside=outside))
        rng, out = np.random.default_rng(model['seed']), []
        for u in units:
            q = u['shared'] + 1e-3
            miss = rng.random(len(q)) < (.9 if model['arm'] in self.weak else .05)
            q[miss] = rng.random((int(miss.sum()), p.WIDTH))
            for at in p.HEADS.values():
                q[:, at] /= q[:, at].sum(1, keepdims=True)
            out.append(q)
        return out

    def save(self, model, path):
        path.write_text(json.dumps(model))

    def load(self, path):
        return json.loads(path.read_text())


class StageTests(unittest.TestCase):
    """From the freeze to the read on files; MV-36's output, the weights, the zones and training are invented."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        model, before, self.out = self.root/'model', self.root/'mv36', self.root/'mv54'
        model.mkdir()
        before.mkdir()
        small_tokenizer().save(str(model/'tokenizer.json'))
        for name in ('config.json', 'model.safetensors', 'tokenizer_config.json', 'special_tokens_map.json'):
            (model/name).write_text('{}')
        patch = lambda *a, **k: self.enterContext(mock.patch.object(*a, **k))
        rows, texts, L = material(documents=15)
        patch(p.own, '_load', side_effect=lambda: ([dict(r) for r in rows], texts, L, {'invented': 'x'}))
        patch(p.own, 'MODEL_DIR', model)
        patch(p.own, 'PYTHON', Path(sys.executable))
        patch(p.own, 'FILES', {x.name: mz.ec.sha256(x) for x in sorted(model.iterdir())})
        patch(p.own, 'EXPECTED', p.own.counts_of(p.own.assemble(rows, texts, L, small_tokenizer())))
        patch(p.own, 'DRAWS', 20)
        patch(p.spread, 'MV36', before)
        patch(p, 'OUT', self.out)
        patch(p, 'stored_zones', side_effect=lambda: (zones_for(rows), {'invented zones': 'x'}))
        patch(p, 'EXPECTED', p.counts_of(plan_of()))
        (before/'freeze.json').write_text(json.dumps(p.own._build().snapshot))
        digest = mz.ec.sha256(before/'freeze.json')
        patch(p.spread, 'MV36_FREEZE', digest)
        for test, (rate, epochs) in enumerate(CHOSEN):
            (before/f'final-{test}-36001.json').write_text(json.dumps(
                dict(test_fold=test, seed=36001, rate=rate, epochs=epochs, freeze_sha256=digest)))
        self.merged = patch(p.own.ms, 'on_main', return_value=True)
        self.enterContext(mock.patch.dict(os.environ, GQ_LEASE='lease-1'))
        self.stand = Stand(plan_of())
        patch(p, '_engine', side_effect=lambda: self.stand)
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))
        self.snapshot = p.freeze()
        self.confirm()

    def confirm(self, **other):
        (self.root/f'{p.GATE}.json').write_text(json.dumps(dict(
            gate=p.GATE, threshold='test', metric='test', confirmed_by='fixture',
            confirmed_at='2026-12-14T00:00:00Z', freeze_sha256=mz.ec.sha256(self.out/'freeze.json'),
            module_sha256=mz.ec.sha256(p.__file__)) | other))

    def stage(self, name, folds=()):
        return p.run(name, list(folds), self.root)

    def results(self):
        self.stage('fit', [0, 1, 2])
        self.stage('fit', [3, 4])
        self.stage('predict')
        self.stage('read')
        return json.loads((self.out/'results.json').read_bytes())

    def made(self):
        return [(e['folds'], e['arm'], e['seed']) for e in self.stand.log if e['what'] == 'fit']

    def tests_read(self):
        return [e for e in self.stand.log if e['what'] == 'probabilities' and e['outside']]

    def test_the_freeze_rebuilds_holds_no_private_key_and_is_made_once(self):
        self.assertNotIn('doc0', json.dumps(self.snapshot))
        self.assertEqual(self.snapshot['module_sha256'], mz.ec.sha256(p.__file__))
        self.assertEqual(json.loads(json.dumps(p._build().snapshot)), json.loads((self.out/'freeze.json').read_bytes()))
        with self.assertRaisesRegex(SystemExit, 'exists'):
            p.freeze()
        with mock.patch.object(p, 'EXPECTED', {}), self.assertRaises(SystemExit):
            p._build()

    def test_every_later_stage_refuses_until_the_record_is_on_main(self):
        for name, folds in (('fit', [0]), ('predict', []), ('read', [])):
            with self.subTest(name):
                for wrong in (dict(freeze_sha256='x'), dict(module_sha256='x'), dict(confirmed_by='')):
                    self.confirm(**wrong)
                    with self.assertRaisesRegex(SystemExit, 'refused'):
                        self.stage(name, folds)
                self.confirm()
                self.merged.return_value = False
                with self.assertRaisesRegex(SystemExit, 'not merged'):
                    self.stage(name, folds)
                self.merged.return_value = True
                with mock.patch.dict(os.environ, GQ_LEASE=' '), self.assertRaisesRegex(SystemExit, 'lease'):
                    self.stage(name, folds)
        self.assertEqual(self.stand.log, [])

    def test_each_arm_is_trained_alike_and_a_stopped_job_goes_on_where_it_stopped(self):
        for wrong in ([], [5]):
            with self.assertRaisesRegex(SystemExit, 'fold'):
                self.stage('fit', wrong)
        self.stage('fit', [1])
        self.assertEqual(self.made(), [([0, 2, 3, 4], arm, seed) for arm in ('moves', 'shared', 'zones')
                                       for seed in (54001, 54002, 54003)])
        self.assertEqual({(e['rate'], e['epochs']) for e in self.stand.log if e['what'] == 'fit'}, {CHOSEN[1]})
        (self.out/'fold-1'/'shared-54002.json').unlink()
        self.stand.log.clear()
        self.stage('fit', [1])
        self.assertEqual(self.made(), [([0, 2, 3, 4], 'shared', 54002)])
        with self.assertRaisesRegex(SystemExit, 'absent'):
            self.stage('predict')
        self.assertEqual(self.tests_read(), [])

    def test_a_stall_is_replaced_for_the_head_that_stalled_alone(self):
        self.stand.stall = {('shared', 'zones', 54002)}
        self.stage('fit', [0])
        self.assertEqual([seed for _, arm, seed in self.made() if arm == 'shared'], [54001, 54002, 54003, 54004])
        lines = p.sides(p._build(), self.snapshot and mz.ec.sha256(self.out/'freeze.json'), 0)
        counted = {side: [x['seed'] for x in p.counted(x)] for side, x in lines.items()}
        self.assertEqual(counted['shared', 'zones'], [54001, 54003, 54004])
        self.assertEqual(counted['shared', 'moves'], [54001, 54002, 54003])

    def test_from_the_fits_to_the_one_read(self):
        got = self.results()
        self.assertEqual(got['reading']['number'] in (2, 3, 4), True)
        self.assertEqual(len(self.tests_read()), 60)    # four sides, five folds, three models
        self.assertEqual(got['stalled']['shared']['zones'], dict(models=15, stalled=0))
        self.assertNotIn('doc0', json.dumps(got))
        for head in p.HEADS:        # the values that decided are stored, each with its interval
            for name in p.DECIDING:
                self.assertEqual(len(got['figures'][head][name]['interval']), 2)
        self.assertIn('shared arm, head zones 0 of 15', got['reading']['text'])
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.stage('read')

    def test_predictions_of_other_models_or_changed_ones_are_not_read(self):
        self.stage('fit', range(5))
        with self.assertRaisesRegex(SystemExit, 'predictions'):
            self.stage('read')
        self.stage('predict')
        path = self.out/'predictions.npz'
        kept = path.read_bytes()
        path.write_bytes(kept + b'x')
        with self.assertRaisesRegex(SystemExit, 'predictions'):
            self.stage('read')
        path.write_bytes(kept)
        for end in ('json', 'safetensors'):
            (self.out/f'fold-1/shared-54002.{end}').unlink()
        self.stand.attempt = 2
        self.stage('fit', [1])
        with self.assertRaisesRegex(SystemExit, 'predictions'):
            self.stage('read')
        self.assertFalse((self.out/'results.json').exists())

    def test_a_shared_encoder_that_learns_badly_is_disturbance_and_not_a_fault(self):
        self.stand.weak = {'shared'}
        got = self.results()['reading']
        self.assertEqual((got['number'], got['heads']), (2, ['moves', 'zones']))

    def test_a_head_alone_under_the_floor_or_a_loss_that_is_no_number_reads_one(self):
        self.stand.weak = {'zones'}
        self.stand.broken = {('shared', 54003)}
        got = self.results()['reading']
        self.assertEqual(got['number'], 1)
        self.assertTrue(any('floor' in x and 'zones' in x for x in got['why']))
        self.assertTrue(any('no number' in x and 'shared' in x for x in got['why']))

    def test_a_side_short_of_models_reads_one_and_no_test_fold_is_read(self):
        self.stand.stall = {('zones', 'zones', seed) for seed in (54001, 54002, 54003)}
        got = self.results()
        self.assertEqual((got['reading']['number'], got['figures']), (1, None))
        self.assertEqual(self.tests_read(), [])

    def test_another_models_weights_refuse(self):
        self.stage('fit', range(5))
        (self.out/'fold-2'/'zones-54001.safetensors').write_text('other')
        with self.assertRaisesRegex(SystemExit, 'zones-54001'):
            self.stage('predict')
        self.assertEqual(self.tests_read(), [])


class RecordTests(unittest.TestCase):
    def test_the_record_stands_for_this_module_and_repeats_the_rows_rules(self):
        record = json.loads((ROOT/f'experiments/preregistration/{p.GATE}.json').read_bytes())
        self.assertEqual((record['row'], record['module_sha256']), ('MV-54', mz.ec.sha256(p.__file__)))
        self.assertEqual((record['settings'], record['counts'], record['zone_counts']),
                         (p.SETTINGS, t.EXPECTED, p.EXPECTED))
        self.assertIn(p.READINGS[3][1], record['consequences'])
        for key in ('population', 'training', 'metric', 'threshold', 'consequences', 'beside', 'limits'):
            self.assertIn(record[key], row_text('MV-54'), key)


if __name__ == '__main__':
    unittest.main()
