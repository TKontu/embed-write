"""MV-52 and MV-53 on invented sections, labels and losses, with a stand-in for the training library."""
import json
import math
import os
from pathlib import Path
import unittest
from unittest import mock

import numpy as np
import tokenizers

from experiments import move_tagger as t
from experiments import move_tagger_arms as a
from experiments import move_tagger_spread as s
from experiments import move_tagger_wide as w
from experiments import moves_zones as mz
from experiments.moves_inventory import kappa
from tests import test_move_tagger_spread as spread_tests
from tests.test_move_tagger import NAMES, small_tokenizer

ROOT = Path(a.__file__).parents[1]
ROWS = ('MV-52', 'MV-53')


def tokenizer():
    """The small one, with a token of its own for an empty line."""
    made = small_tokenizer()
    made.add_tokens([tokenizers.AddedToken('\n\n', normalized=False)])
    return made


class SettingTests(unittest.TestCase):
    def test_everything_but_the_seeds_and_the_stalled_rule_is_mv36s(self):
        new = {'search_seed', 'final_seeds', 'agreed_only_seed'}
        for row in ROWS:
            ours = a.SETTINGS[row]
            absent = new | ({'rates'} if row == 'MV-53' else set())
            self.assertEqual({k: v for k, v in t.SETTINGS.items() if k not in absent},
                             {k: ours[k] for k in t.SETTINGS if k not in absent})
            self.assertEqual((ours['stalled_epoch'], ours['stalled_share'], len(ours['final_seeds']),
                              len(ours['final_replacement_seeds'])), (3, .95, 3, 2))
            self.assertIs(a.ARMS[row].tagger.SETTINGS, ours)
            self.assertIs(a.ARMS[row].SETTINGS, ours)
        self.assertNotIn('search_seed', a.SETTINGS['MV-53'])
        used = [x for row in ROWS for k, v in a.SETTINGS[row].items() if 'seed' in k and 'interval' not in k
                for x in (v if isinstance(v, list) else [v])]
        self.assertEqual(len(used), len(set(used)))
        self.assertFalse(set(used) & {*s.SEEDS, *t.SETTINGS['final_seeds'], *w.SETTINGS['final_seeds']})

    def test_only_mv52_reads_other_weights_and_the_modules_it_uses_keep_theirs(self):
        self.assertEqual(a.ARMS['MV-52'].tagger.MODEL_DIR, a.LARGE_DIR)
        self.assertEqual((a.ARMS['MV-53'].tagger.MODEL_DIR, t.MODEL_DIR, w.tagger.MODEL_DIR), (t.MODEL_DIR,) * 3)
        self.assertEqual(w.SETTINGS['epochs'], 24)
        for name in ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json'):
            self.assertEqual(a.LARGE_FILES[name], t.FILES[name])


class InputTests(unittest.TestCase):
    def test_the_heading_stands_first_and_a_mark_before_each_paragraph(self):
        got = a.marked(tokenizer(), ' lid \n is ', [['the kettle', 'warm'], ['lid is warm']])
        mark = tokenizer().encode('\n\n', add_special_tokens=False).ids
        self.assertEqual(len(mark), 1)
        self.assertEqual(got['ids'], [0, 4, 7, 1, *mark, 8, 3, 1, 5, 1, *mark, 4, 7, 5, 1])
        self.assertEqual(got['marks'], [7, 9, 14])

    def test_without_heading_and_marks_it_is_mv36s_input(self):
        text = [['the kettle', 'warm'], ['lid [SEP] warm']]
        got, plain = a.marked(tokenizer(), 'glaze', text), t.inputs(tokenizer(), text)[0]
        mark, = tokenizer().encode('\n\n', add_special_tokens=False).ids
        self.assertEqual([got['ids'][0], *(x for x in got['ids'][3:] if x != mark)], plain['ids'])
        self.assertEqual([got['ids'][i] for i in got['marks']], [1, 1, 1])

    def test_what_cannot_be_written_refuses(self):
        with self.assertRaisesRegex(SystemExit, 'heading'):
            a.marked(tokenizer(), ' ', [['warm']])
        with self.assertRaisesRegex(SystemExit, 'mark'):
            a.marked(small_tokenizer(), 'lid', [['warm']])
        with self.assertRaisesRegex(SystemExit, 'limit'):
            a.marked(tokenizer(), 'lid', [['warm'] * 4000])


class BaselineTests(unittest.TestCase):
    def test_disjoint_threes_by_seed_number_without_the_stalled(self):
        stalled = np.zeros((5, 15), bool)
        self.assertEqual(a.threes(stalled), [[[3 * g, 3 * g + 1, 3 * g + 2]] * 5 for g in range(5)])
        stalled[2, 1] = True
        got = a.threes(stalled)
        self.assertEqual(len(got), 4)  # fold 2 fills four
        self.assertEqual((got[0][2], got[0][0], got[3][2]), ([0, 2, 3], [0, 1, 2], [10, 11, 12]))
        stalled[4, 2:] = True
        self.assertEqual(a.threes(stalled), [])

    def test_the_gain_is_over_the_mean_of_the_baselines_kappas_by_mv36s_matrix(self):
        rng = np.random.default_rng(1)
        truth = [NAMES[i] for i in rng.integers(0, 3, 90)]
        docs = [f'd{i % 6}' for i in range(90)]
        wrong = lambda share: [NAMES[rng.integers(3)] if rng.random() < share else x for x in truth]
        new, base = wrong(.2), [wrong(.4), wrong(.5)]
        with mock.patch.object(a.own, 'DRAWS', 40):
            got = a.figures(new, base, truth, docs)
        k = lambda x, v=None: kappa(x, truth, v)
        self.assertAlmostEqual(got['R']['figure'], k(new) - (k(base[0]) + k(base[1])) / 2, 12)
        self.assertAlmostEqual(got['a']['figure'], k(new), 12)
        weights = mz.resample_counts(6, 40, 36100)[:, [i % 6 for i in range(90)]]
        np.testing.assert_allclose(got['R']['interval'], np.percentile(
            [k(new, v) - (k(base[0], v) + k(base[1], v)) / 2 for v in weights], [2.5, 97.5]))


class ReadingTests(unittest.TestCase):
    def read(self, R, low, high, bar=.02, why=()):
        return a.decide('MV-52', list(why), dict(R=dict(figure=R, interval=[low, high])), bar)['number']

    def test_every_reading_in_order(self):
        below, above_0 = math.nextafter(.02, 0), math.nextafter(0, 1)
        self.assertEqual(self.read(.1, .05, .2, why=['x']), 1)
        self.assertEqual(a.decide('MV-53', ['x'], None, None)['number'], 1)
        self.assertEqual(self.read(.02, above_0, .1), 2)
        self.assertEqual(self.read(below, .001, below), 3)
        for case in ((.02, 0, .1), (below, .001, .02), (None, None, None)):
            self.assertEqual(self.read(*case), 4)

    def test_a_raised_bar_makes_a_gain_harder_and_no_gain_no_easier(self):
        self.assertEqual(self.read(.03, .01, .05, bar=.03), 2)
        self.assertEqual(self.read(.025, .01, .05, bar=.03), 4)
        self.assertEqual(self.read(.015, .001, .025, bar=.03), 4)
        self.assertEqual((a.bar_of(.011), a.bar_of(.02), a.bar_of(.03)), (.02, .02, .03))

    def test_the_readings_in_the_rows_words(self):
        for row in ROWS:
            for text, _ in a.READINGS[row].values():
                self.assertIn(f'"{text}"', spread_tests.row_text(row))


class Stand(spread_tests.Stand):
    """MV-49's stand-in, which also runs what follows an epoch and tells a search model from a final one."""

    def train(self, units, kind, rate, seed, stop, after=None):
        model, info = super().train(units, kind, rate, seed, stop, after)
        if 'ids' in units[0]:
            self.log[-1]['ids'] = len(units[0]['ids'])
        for _ in info['losses'] if after else ():
            after(model)
        return model, info

    def probabilities(self, model, units):
        out = super().probabilities(model, units)
        self.log[-1]['trained_on'] = model['folds']
        return out


class StageTests(unittest.TestCase):
    """Both rows on files, after MV-49's on the same invented material."""
    confirm_49, stage_49 = spread_tests.StageTests.confirm, spread_tests.StageTests.stage

    def setUp(self):
        with mock.patch.object(spread_tests, 'Stand', Stand), \
                mock.patch.object(spread_tests, 'small_tokenizer', tokenizer):
            spread_tests.StageTests.setUp(self)
        patch = lambda *x, **k: self.enterContext(mock.patch.object(*x, **k))
        s.freeze('MV-49')
        self.confirm_49('MV-49')
        patch(a, 'MV49_FREEZE', mz.ec.sha256(self.out['MV-49']/'freeze.json'))
        self.arms = {row: self.root/row for row in ROWS}
        patch(a, 'OUT', self.arms)
        large = self.root/'large'
        large.mkdir()
        for name in a.LARGE_FILES:
            (large/name).write_bytes((self.root/'model'/name).read_bytes())
        patch(a, 'LARGE_DIR', large)
        patch(a, 'LARGE_FILES', {p.name: mz.ec.sha256(p) for p in sorted(large.iterdir())})
        patch(a, '_headings', side_effect=lambda plan: [f'lid {"warm " * (i % 3)}' for i in range(len(plan.sections))])
        for arm in a.ARMS.values():
            patch(arm.tagger, '_engine', side_effect=lambda: self.stand)

    def prepare(self):
        for row in ROWS:
            a.freeze(row)
            self.confirm(row)

    def confirm(self, row, **other):
        (self.root/f'{a.GATES[row]}.json').write_text(json.dumps(dict(
            gate=a.GATES[row], threshold='test', metric='test', confirmed_by='fixture',
            confirmed_at='2026-12-14T00:00:00Z', freeze_sha256=mz.ec.sha256(self.arms[row]/'freeze.json'),
            module_sha256=mz.ec.sha256(a.__file__)) | other))

    def stage(self, row, name, folds=()):
        return a.run(row, name, list(folds), self.root)

    def mv49(self):
        self.stage_49('MV-49', 'extra', s.SEEDS)
        self.stage_49('MV-49', 'predict')
        self.stage_49('MV-49', 'read')

    def trained(self):
        return [e for e in self.stand.log if e['what'] == 'train']

    def test_the_freezes_say_what_differs_and_hold_no_private_text(self):
        self.prepare()
        got = {row: json.loads((self.arms[row]/'freeze.json').read_bytes()) for row in ROWS}
        mv49 = json.loads((self.out['MV-49']/'freeze.json').read_bytes())
        for row, x in got.items():
            self.assertEqual((x['row'], x['module_sha256']), (row, mz.ec.sha256(a.__file__)))
            self.assertEqual((x['counts'], x['labels_sha256'], x['class_share_loss']),
                             (mv49['counts'], mv49['labels_sha256'], mv49['class_share_loss']))
            self.assertNotIn('doc0', json.dumps(x))
            self.assertNotIn('lid ', json.dumps(x))
            with self.assertRaisesRegex(SystemExit, 'exists'):
                a.freeze(row)
        self.assertEqual(got['MV-52']['token_ids_sha256'], mv49['token_ids_sha256'])
        self.assertEqual(got['MV-52']['model']['revision'], a.LARGE_REVISION)
        self.assertNotIn('chosen', got['MV-52'])
        self.assertNotEqual(got['MV-53']['token_ids_sha256'], mv49['token_ids_sha256'])
        self.assertEqual((got['MV-53']['model'], got['MV-53']['chosen']), (mv49['model'], mv49['chosen']))

    def test_freeze_refuses_other_weights_another_mv49_and_after_its_predictions(self):
        with mock.patch.dict(a.LARGE_FILES, {'config.json': 'x'}), self.assertRaisesRegex(SystemExit, 'config.json'):
            a.freeze('MV-52')
        with mock.patch.object(a, 'MV49_FREEZE', 'x'), self.assertRaisesRegex(SystemExit, 'freeze.json'):
            a.freeze('MV-53')
        (self.out['MV-49']/'predictions.npz').write_text('')
        with self.assertRaisesRegex(SystemExit, 'prediction'):
            a.freeze('MV-52')

    def test_every_later_stage_refuses_until_the_record_is_on_main(self):
        self.prepare()
        for row in ROWS:
            for name, folds in (('fit', [0]), ('predict', []), ('read', [])):
                with self.subTest(row=row, stage=name):
                    for wrong in (dict(freeze_sha256='x'), dict(module_sha256='x'), dict(confirmed_by='')):
                        self.confirm(row, **wrong)
                        with self.assertRaisesRegex(SystemExit, 'refused'):
                            self.stage(row, name, folds)
                    self.confirm(row)
                    self.merged.return_value = False
                    with self.assertRaisesRegex(SystemExit, 'not merged'):
                        self.stage(row, name, folds)
                    self.merged.return_value = True
                    with mock.patch.dict(os.environ, GQ_LEASE=' '), self.assertRaisesRegex(SystemExit, 'lease'):
                        self.stage(row, name, folds)
        self.assertEqual(self.stand.log, [])

    def test_mv52_searches_inside_the_training_folds_and_goes_on_where_it_stopped(self):
        self.prepare()
        for wrong in ([], [5]):
            with self.assertRaisesRegex(SystemExit, 'folds'):
                self.stage('MV-52', 'fit', wrong)
        self.stand.stall = {52000, 52002}
        self.stage('MV-52', 'fit', [1])
        made = self.trained()
        self.assertEqual([(e['rate'], e['seed']) for e in made[:6]],
                         [(r, x) for r in t.SETTINGS['rates'] for x in (52000, 52100)])
        self.assertEqual([e['seed'] for e in made[6:]], [52001, 52002, 52003, 52004])
        self.assertEqual([e['folds'] for e in made], [{0, 3, 4}] * 6 + [{0, 2, 3, 4}] * 4)
        self.assertEqual({e['epochs'] for e in made}, {12})
        outside = [e['outside'] for e in self.stand.log if e['what'] == 'probabilities']
        self.assertEqual({tuple(x) for x in outside}, {(2,), ()})  # fold 1, the test fold, is never read
        (self.arms['MV-52']/'final-1-52003.json').unlink()
        self.stand.log.clear()
        self.stage('MV-52', 'fit', [1])
        self.assertEqual([e['seed'] for e in self.trained()], [52003])
        with self.assertRaisesRegex(SystemExit, 'absent'):
            self.stage('MV-52', 'predict')
        self.assertFalse([e for e in self.stand.log if 1 in e.get('outside', ())])

    def test_mv53_trains_at_mv36s_pairs_on_the_marked_input(self):
        self.prepare()
        self.stage('MV-53', 'fit', [0, 1])
        self.stage('MV-53', 'fit', [2, 3, 4])
        made = self.trained()
        self.assertEqual([(e['rate'], e['stop']) for e in made], [x for x in spread_tests.CHOSEN for _ in range(3)])
        self.assertEqual([e['seed'] for e in made], [53001, 53002, 53003] * 5)
        plain = {len(u['ids']) for u in self.plan.units if self.plan.sections[u['section']]['fold'] != 0}
        first = next(u for u in self.plan.units if self.plan.sections[u['section']]['fold'] != 0)
        self.assertTrue(plain)
        self.assertGreater(made[0]['ids'], len(first['ids']) + 2)

    def test_each_row_to_its_one_read_after_mv49s(self):
        self.prepare()
        for row in ROWS:
            self.stage(row, 'fit', range(5))
            with self.assertRaisesRegex(SystemExit, 'MV-49'):
                self.stage(row, 'read')
        self.stand.stall = {36005}
        self.mv49()
        for row in ROWS:
            with self.subTest(row):
                with self.assertRaisesRegex(SystemExit, 'not complete'):
                    self.stage(row, 'read')
                self.stand.log.clear()
                self.stage(row, 'predict')
                read = [e for e in self.stand.log if e['what'] == 'probabilities']
                self.assertEqual([len(e['trained_on']) for e in read], [4] * 15)
                self.assertEqual([e['outside'] for e in read], [[k] for k in range(5) for _ in range(3)])
                self.stage(row, 'read')
                got = json.loads((self.arms[row]/'results.json').read_bytes())
                self.assertIn(got['reading']['number'], (2, 3, 4))
                self.assertEqual(got['baseline']['seeds'][0], [[36004, 36006, 36007]] * 5)
                self.assertEqual(len(got['baseline']['kappa']), 4)
                self.assertEqual(got['bar'], max(.02, got['baseline']['Z_means_of_three']))
                self.assertEqual(got['baseline']['mv49_results_sha256'],
                                 mz.ec.sha256(self.out['MV-49']/'results.json'))
                self.assertNotIn('doc0', json.dumps(got))
                with self.assertRaisesRegex(SystemExit, 'exists'):
                    self.stage(row, 'read')

    def test_a_short_fold_reads_one_and_opens_no_test_fold(self):
        self.prepare()
        self.mv49()
        self.stand.stall = {53001, 53002, 53003}
        self.stage('MV-53', 'fit', range(5))
        self.stand.log.clear()
        self.stage('MV-53', 'predict')
        self.assertEqual(self.stand.log, [])
        self.stage('MV-53', 'read')
        got = json.loads((self.arms['MV-53']/'results.json').read_bytes())
        self.assertEqual((got['reading']['number'], got['figures'], len(got['reading']['why'])), (1, None, 5))

    def test_a_broken_model_or_an_undecided_mv49_reads_one(self):
        self.prepare()
        self.stand.broken = {36010, 53002}
        self.mv49()
        self.stage('MV-53', 'fit', range(5))
        self.stage('MV-53', 'predict')
        self.stage('MV-53', 'read')
        got = json.loads((self.arms['MV-53']/'results.json').read_bytes())['reading']
        self.assertEqual((got['number'], len(got['why'])), (1, 6))


class RecordTests(unittest.TestCase):
    def test_the_records_stand_for_this_module_and_repeat_the_rows_rules(self):
        for row, gate in a.GATES.items():
            record = json.loads((ROOT/f'experiments/preregistration/{gate}.json').read_bytes())
            with self.subTest(row):
                self.assertEqual((record['row'], record['module_sha256']), (row, mz.ec.sha256(a.__file__)))
                self.assertEqual((record['settings'], record['counts']), (a.SETTINGS[row], t.EXPECTED))
                self.assertNotIn('.md#', json.dumps(record))
                for key in ('population', 'training', 'metric', 'threshold', 'bars', 'consequences', 'beside',
                            'limits'):
                    self.assertIn(record[key], spread_tests.row_text(row), key)


if __name__ == '__main__':
    unittest.main()
