"""MV-47 on invented sections, labels and losses, with a stand-in for the training library the gate's Python lacks."""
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
from experiments import move_tagger_wide as w
from experiments import moves_zones as mz
from experiments.moves_inventory import kappa
from tests.test_move_tagger import NAMES, material, small_tokenizer

ROOT = Path(w.__file__).parents[1]
SEEDS_36 = (36001, 36002, 36003)


def unit(*labels, kind='soft'):
    """A section whose sentences have these classes; None is a sentence without a target."""
    target = np.zeros((len(labels), len(t.CLASSES)))
    for i, x in enumerate(labels):
        if x is not None:
            target[i, t.CLASSES.index(x)] = 1
    return {kind: target}


class SettingTests(unittest.TestCase):
    def test_only_the_rows_settings_differ_from_mv36(self):
        ours, theirs = w.SETTINGS, t.SETTINGS
        self.assertEqual((ours['rates'], ours['epochs'], ours['search_seed'], ours['final_seeds']),
                         ([1e-4, 2e-4, 3e-4], 24, 47000, [47001, 47002, 47003]))
        self.assertEqual((ours['search_refit_seeds'], ours['final_replacement_seeds']),
                         ([47100, 47101], [47004, 47005]))
        self.assertEqual((ours['stalled_epoch'], ours['stalled_share']), (3, .95))
        self.assertNotIn('agreed_only_seed', ours)
        changed = {'rates', 'epochs', 'search_seed', 'final_seeds', 'agreed_only_seed'}
        self.assertEqual({k: v for k, v in theirs.items() if k not in changed},
                         {k: ours[k] for k in theirs if k not in changed})

    def test_mv36s_module_keeps_its_own_settings(self):
        self.assertEqual((t.SETTINGS['epochs'], t.updates(160), t.GATE), (12, 960, 'move_tagger'))
        self.assertEqual(w.tagger.updates(160), 1920)  # the schedule is computed for 24 epochs
        self.assertEqual(w.tagger.factor(191, 1920), 1)
        self.assertEqual(w.tagger.factor(1920, 1920), 0)


class StalledTests(unittest.TestCase):
    def test_the_class_share_loss_is_taken_as_the_stored_epoch_loss_is(self):
        # shares over all sentences with a target: describe 3/4, report 1/4; then a mean per section, then over them
        units = [unit('describe', 'describe', 'describe'), unit('report', None)]
        want = (-math.log(3 / 4) - math.log(1 / 4)) / 2
        self.assertAlmostEqual(w.class_share_loss(units), want, 12)
        self.assertNotAlmostEqual(w.class_share_loss(units), -(3 * math.log(3 / 4) + math.log(1 / 4)) / 4, 3)

    def test_soft_targets_count_by_their_shares(self):
        soft, _ = t.targets(['describe', 'report'], ['report', 'report'])
        want = -(.25 * math.log(.25) + .75 * math.log(.75)) * 1
        self.assertAlmostEqual(w.class_share_loss([dict(soft=soft)]), want, 12)

    def test_the_rule_at_its_edge(self):
        line = lambda *losses, finite=True: dict(losses=list(losses), finite=finite)
        edge = .95 * 2.
        self.assertTrue(w.stalled(line(2, 2, edge, 0), 2.))
        self.assertFalse(w.stalled(line(2, 2, math.nextafter(edge, 0), 2), 2.))  # epoch 3 alone decides
        self.assertTrue(w.stalled(line(2, 1, 1.95, .1), 2.))

    def test_a_model_stopped_early_is_judged_on_its_last_epoch(self):
        self.assertTrue(w.stalled(dict(losses=[1., 1.95], finite=True), 2.))
        self.assertFalse(w.stalled(dict(losses=[1.95, 1.], finite=True), 2.))
        self.assertTrue(w.stalled(dict(losses=[1.95], finite=True), 2.))

    def test_a_loss_that_stops_being_a_number_by_epoch_three_is_no_stall(self):
        for losses in ([], [1.95], [1.95, 1.95]):
            self.assertFalse(w.stalled(dict(losses=losses, finite=False), 2.))
        self.assertTrue(w.stalled(dict(losses=[2., 2., 2.], finite=False), 2.))  # epoch 3 was finished

    def test_the_chain_takes_the_next_seed_only_for_a_stalled_model(self):
        def run(seeds, wanted, bad):
            lines = w.chain(seeds, wanted, lambda seed: dict(seed=seed, stalled=seed in bad))
            return [x['seed'] for x in lines], [x['seed'] for x in lines if not x['stalled']]
        search, final = [47000, 47100, 47101], [47001, 47002, 47003, 47004, 47005]
        self.assertEqual(run(search, 1, ()), ([47000], [47000]))
        self.assertEqual(run(search, 1, (47000,)), ([47000, 47100], [47100]))
        self.assertEqual(run(search, 1, search), (search, []))
        self.assertEqual(run(final, 3, ()), (final[:3], final[:3]))
        self.assertEqual(run(final, 3, (47002,)), (final[:4], [47001, 47003, 47004]))
        self.assertEqual(run(final, 3, (47001, 47004)), (final, [47002, 47003, 47005]))
        self.assertEqual(run(final, 3, (47001, 47002, 47004)), (final, [47003, 47005]))


class FigureTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.docs = [f'd{i}' for i in rng.integers(0, 6, 120)]
        self.truth = [NAMES[i] for i in rng.integers(0, 3, 120)]
        wrong = lambda share: [NAMES[rng.integers(3)] if rng.random() < share else x for x in self.truth]
        self.given = dict(T2=wrong(.1), two=wrong(.15), T0=wrong(.3), three=wrong(.35))
        self.L = wrong(.3)
        self.L[4] = None
        self.mv20 = [i % 2 == 0 for i in range(120)]

    def by_hand(self, docs, seed, a, b, truth):
        ids = sorted(set(docs))
        column = np.array([ids.index(d) for d in docs])
        draws = np.random.default_rng(seed).integers(0, len(ids), size=(2000, len(ids)))
        weights = [np.bincount(d, minlength=len(ids))[column] for d in draws]
        return np.percentile([kappa(a, truth, x) - (kappa(b, truth, x) if b else 0) for x in weights], [2.5, 97.5])

    def test_each_figure_compares_what_the_row_names(self):
        got, g = w.figures(self.given, self.L, self.truth, self.docs, self.mv20), self.given
        self.assertEqual(set(got), {'a', 'R', 'R3', 'R0', 'Q'})
        for name, a, b in (('a', 'T2', None), ('R', 'two', 'T0'), ('R3', 'T2', 'T0'), ('R0', 'T2', 'three')):
            with self.subTest(name):
                want = kappa(g[a], self.truth) - (kappa(g[b], self.truth) if b else 0)
                self.assertAlmostEqual(got[name]['figure'], want, 12)
                np.testing.assert_allclose(got[name]['interval'], self.by_hand(
                    self.docs, 36100, g[a], b and g[b], self.truth), atol=1e-12)
        at = [i for i in range(0, 120, 2) if i != 4]
        of = lambda x: [x[i] for i in at]
        self.assertEqual(got['Q']['sentences'], 59)
        np.testing.assert_allclose(got['Q']['interval'], self.by_hand(
            of(self.docs), 36101, of(g['T2']), of(self.L), of(self.truth)), atol=1e-12)


class ReadingTests(unittest.TestCase):
    def read(self, figure=.01, interval=(-.1, .1), folds=None, figs=True, **model):
        models = [dict(finite=True, agreement=.9, test_fold=0, seed=47001)] * 14 + [
            dict(finite=True, agreement=.9, test_fold=4, seed=47003) | model]
        return w.decide(models, folds or [], dict(R=dict(figure=figure, interval=list(interval))) if figs else None)

    def test_every_reading_in_order_with_its_bars(self):
        above, below = (lambda x: math.nextafter(x, 9)), (lambda x: math.nextafter(x, -9))
        good = dict(figure=.02, interval=(above(0), .1))
        for number, case in [
                (1, good | dict(finite=False)), (1, good | dict(agreement=below(.6))), (1, good | dict(agreement=None)),
                (1, good | dict(folds=['fold 2: no rate left in its search'])), (1, dict(figs=False, folds=['x'])),
                (2, good), (2, good | dict(agreement=.6)),
                (3, dict(figure=-.1, interval=(-.2, below(.02)))), (3, dict(figure=below(.02), interval=(.001, .0199))),
                (4, good | dict(figure=below(.02))), (4, good | dict(interval=(0., .1))),
                (4, dict(figure=0., interval=(-.1, .02))), (4, dict()),
                (4, dict(figure=None, interval=(None, None)))]:
            with self.subTest(case=case):
                got = self.read(**case)
                self.assertEqual((got['number'], got['text']), (number, w.READINGS[number][0]))
                self.assertEqual(got['qualifier'], t.QUALIFIER)
                self.assertEqual(bool(got['why']), number == 1)

    def test_the_readings_in_the_rows_words(self):
        row = next(x for x in (ROOT/'docs/todo-09-corpus.md').read_text().split('\n- [') if '**MV-47**' in x[:20])
        for text, _ in w.READINGS.values():
            self.assertIn(f'"{text}"', row)


class Stand:
    """In place of the training library. ``stall`` and ``broken`` hold (test fold, rate or None, seed): such a model
    starts late, or loses its numbers in epoch 2. It remembers which sections were read and what stood by then."""
    precision, card = '32-bit', 'invented card'

    def __init__(self, out, plan, stall=(), broken=(), best=2e-4, noise=.15):
        self.out, self.plan, self.stall, self.broken = out, plan, set(stall), set(broken)
        self.best, self.noise, self.log = best, noise, []

    def _folds(self, units):
        return {self.plan.sections[u['section']]['fold'] for u in units}

    def _is(self, which, test, rate, seed):
        return bool(which & {(test, rate, seed), (test, None, seed)})

    def train(self, units, kind, rate, seed, stop, after=None):
        if 'section' not in units[0]:  # the smoke's invented ones
            self.log.append(dict(what='smoke', kind=kind, rate=rate, stop=stop))
            return None, dict(finite=True, losses=[1.], updates=1)
        away = set(range(5)) - self._folds(units)
        test = next(k for k in away if away <= {k, (k + 1) % 5})
        self.log.append(dict(what='train', test=test, kind=kind, rate=rate, seed=seed, stop=stop,
                             folds=self._folds(units), read=(self.out/'predictions.json').exists()))
        model = dict(rate=rate, seed=seed, test=test, epoch=0, broken=self._is(self.broken, test, rate, seed))
        base = w.class_share_loss(units)
        low = 1. if self._is(self.stall, test, rate, seed) else .5
        losses = []
        for epoch in range(1, stop + 1):
            if model['broken'] and epoch == 2:
                return model, dict(finite=False, losses=losses, updates=1)
            losses.append(base * (1. if epoch < 3 else low))
            model['epoch'] = epoch
            if after:
                after(model)
        return model, dict(finite=True, losses=losses, updates=stop)

    def probabilities(self, model, units):
        self.log.append(dict(what='probabilities', model=dict(model), folds=self._folds(units),
                             stored=len(list(self.out.glob('final-*.json')))))
        rng = np.random.default_rng([model['seed'], model['epoch'], int(model['rate'] * 1e6)])
        worse = .1 * abs(model['epoch'] - 20) + 1000 * abs(model['rate'] - self.best)
        worse += self.noise * (model['seed'] in range(47001, 47006))
        out = []
        for u in units:
            p = u['soft'] + 1e-3
            miss = rng.random(len(p)) < worse
            p[miss] = rng.random((int(miss.sum()), 9))
            p = p / p.sum(1, keepdims=True)
            out.append(np.full_like(p, np.nan) if model['broken'] else p)
        return out

    def save(self, model, path):
        path.write_text(json.dumps(model))

    def load(self, path):
        return json.loads(path.read_text())

    def memory(self):
        return 1


class StageTests(unittest.TestCase):
    """The real freeze, orchestration and reading on files; MV-36's output, the weights and training are invented."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out, self.model, self.before = self.root/'mv47', self.root/'model', self.root/'mv36'
        self.model.mkdir()
        self.before.mkdir()
        small_tokenizer().save(str(self.model/'tokenizer.json'))
        for name in ('config.json', 'model.safetensors', 'tokenizer_config.json', 'special_tokens_map.json'):
            (self.model/name).write_text('{}')
        patch = lambda *a, **k: self.enterContext(mock.patch.object(*a, **k))
        own = w.tagger
        rows, texts, L = material(documents=15)
        patch(own, '_load', side_effect=lambda: ([dict(r) for r in rows], texts, L, {'invented': 'x'}))
        patch(own, 'MODEL_DIR', self.model)
        patch(own, 'PYTHON', Path(sys.executable))
        patch(own, 'FILES', {p.name: mz.ec.sha256(p) for p in sorted(self.model.iterdir())})
        patch(own, 'EXPECTED', own.counts_of(own.assemble(rows, texts, L, small_tokenizer())))
        patch(own, 'DRAWS', 50)
        self.plan = own.assemble(*own._load()[:3], small_tokenizer())
        self.invent_mv36(patch)
        self.merged = patch(own.ms, 'on_main', return_value=True)
        self.enterContext(mock.patch.dict(os.environ, GQ_LEASE='lease-1'))
        self.stand = Stand(self.out, self.plan)
        patch(own, '_engine', side_effect=lambda: self.stand)
        self.said = io.StringIO()
        self.enterContext(contextlib.redirect_stderr(self.said))

    def invent_mv36(self, patch):
        """MV-36's freeze of this invented plan, its fifteen lines (36001 starts late), predictions and result."""
        own, rng = w.tagger, np.random.default_rng(8)
        with mock.patch.object(own, 'SETTINGS', w.MV36_SETTINGS):
            (self.before/'freeze.json').write_text(json.dumps(own._build().snapshot))
        digest = mz.ec.sha256(self.before/'freeze.json')
        final = np.full((3, sum(s['sentences'] for s in self.plan.sections), 9), np.nan)
        for u in self.plan.units:
            for i, share in enumerate((.9, .4, .4)):
                p = u['soft'] + 1e-3
                miss = rng.random(len(p)) < share
                p[miss] = rng.random((int(miss.sum()), 9))
                final[i, slice(*u['span'])] = p / p.sum(1, keepdims=True)
        np.savez(self.before/'predictions.npz', final=final, agreed_only=final[0])
        self.final36, at = final, [r['n'] for r in self.plan.rows]
        self.truth = [x for x in self.plan.labels if x is not None]
        kept = [i for i, x in enumerate(self.plan.labels) if x is not None]
        self.kappa36 = lambda which: kappa([own.classes(final[which][:, at].mean(0))[i] for i in kept], self.truth)
        (self.before/'results.json').write_text(json.dumps(dict(
            figures=dict(a=dict(figure=self.kappa36([0, 1, 2]))),
            predictions_sha256=mz.ec.sha256(self.before/'predictions.npz'))))
        for test in range(5):
            base = w.class_share_loss(own.split(self.plan, test)[2])
            for seed in SEEDS_36:
                late = seed == 36001
                losses = [base, base * (.99 if late else .7), base * (.96 if late and test < 2 else .5)]
                (self.before/f'final-{test}-{seed}.json').write_text(json.dumps(
                    dict(test_fold=test, seed=seed, finite=True, losses=losses, freeze_sha256=digest)))
        patch(w, 'MV36', self.before)
        patch(w, 'MV36_SHA256', {name: mz.ec.sha256(self.before/name) for name in w.MV36_SHA256})
        patch(w, 'T0_KAPPA', round(self.kappa36([1, 2]), 3))

    def confirm(self, **other):
        (self.root/'move_tagger_wide.json').write_text(json.dumps(dict(
            gate='move_tagger_wide', threshold='test', metric='test', confirmed_by='fixture',
            confirmed_at='2026-12-14T00:00:00Z', freeze_sha256=mz.ec.sha256(self.out/'freeze.json'),
            module_sha256=mz.ec.sha256(w.__file__)) | other))

    def prepare(self, smoke=True):
        frozen = w.freeze(self.out)
        self.confirm()
        if smoke:
            t._publish(self.out/'smoke.json', dict(finite=True, freeze_sha256=mz.ec.sha256(self.out/'freeze.json')))
        return frozen

    def stage(self, name):
        return w.run(name, self.out, self.root)

    def results(self):
        self.stage('read')
        return json.loads((self.out/'results.json').read_bytes())

    def trained(self, final):
        return [(e['test'], e['rate'], e['seed']) for e in self.stand.log
                if e['what'] == 'train' and (e['seed'] in range(47001, 47006)) == final]

    # --- freeze

    def test_freeze_repeats_mv36s_plan_and_holds_no_private_key(self):
        got = self.prepare()
        theirs = json.loads((self.before/'freeze.json').read_bytes())
        self.assertEqual((got['row'], got['settings'], got['bars']), ('MV-47', w.SETTINGS, w.BARS))
        for key in ('counts', 'token_ids_sha256', 'labels_sha256', 'model', 'environment', 'inputs_sha256'):
            self.assertEqual(got[key], theirs[key])
        self.assertEqual(got['module_sha256'], mz.ec.sha256(w.__file__))
        self.assertEqual(got['reused_sha256']['move_tagger.py'], mz.ec.sha256(t.__file__))
        self.assertEqual(got['T0'], dict(seeds=[36002, 36003], kappa=w.T0_KAPPA))
        text = (self.out/'freeze.json').read_text()
        self.assertFalse([x for x in ('kettle', 'glaze', 'doc0', '"s0"') if x in text])
        with self.assertRaisesRegex(SystemExit, 'exists'):
            w.freeze(self.out)

    def test_freeze_counts_mv36s_stalled_models_at_both_epochs(self):
        got = self.prepare()['mv36_stalled']
        self.assertEqual((got['epoch_2']['stalled'], got['epoch_2']['by_seed']),
                         (5, {'36001': 5, '36002': 0, '36003': 0}))
        self.assertEqual((got['epoch_3']['stalled'], got['epoch_3']['by_seed']['36001'], got['models']), (2, 2, 15))
        self.assertAlmostEqual(got['epoch_2']['lowest_share_of_a_stalled_model'], .99)
        self.assertAlmostEqual(got['epoch_2']['highest_share_of_another'], .7)

    def test_freeze_stops_on_another_plan_or_another_t0(self):
        with mock.patch.object(w, 'T0_KAPPA', .5), self.assertRaisesRegex(SystemExit, 'T0'):
            w.freeze(self.out)
        for name in w.MV36_SHA256:
            with self.subTest(name), mock.patch.dict(w.MV36_SHA256, {name: 'x'}), \
                    self.assertRaisesRegex(SystemExit, name):
                w.freeze(self.out)
        rows, texts, L, digests = w.tagger._load()
        rows[0]['M'] = rows[0]['D'] = next(x for x in NAMES if x != rows[0]['M'])
        with mock.patch.object(w.tagger, '_load', return_value=(rows, texts, L, digests)), \
                mock.patch.object(w.tagger, 'EXPECTED', w.tagger.counts_of(
                    w.tagger.assemble(rows, texts, L, small_tokenizer()))), \
                self.assertRaisesRegex(SystemExit, "MV-36's"):
            w.freeze(self.out)
        self.assertFalse(self.out.exists())

    # --- refusals

    def test_every_later_stage_refuses_without_a_reviewed_freeze(self):
        self.prepare()
        for stage in ('smoke', 'fit', 'read'):
            for wrong in (dict(freeze_sha256='x'), dict(module_sha256='x'), dict(confirmed_by='')):
                self.confirm(**wrong)
                with self.subTest(stage, **wrong), self.assertRaisesRegex(SystemExit, 'refused'):
                    self.stage(stage)
            self.confirm()
            self.merged.return_value = False
            with self.assertRaisesRegex(SystemExit, 'not merged'):
                self.stage(stage)
            self.merged.return_value = True
            with mock.patch.object(w, 'SETTINGS', w.SETTINGS | dict(stalled_share=.9)), \
                    self.assertRaisesRegex(SystemExit, 'rebuilt'):
                self.stage(stage)
            with mock.patch.dict(os.environ, GQ_LEASE=' '), self.assertRaisesRegex(SystemExit, 'lease'):
                self.stage(stage)
        self.assertEqual(self.stand.log, [])

    def test_fit_needs_the_smoke(self):
        self.prepare(smoke=False)
        with self.assertRaisesRegex(SystemExit, 'smoke'):
            self.stage('fit')
        self.assertEqual(self.stand.log, [])
        self.stage('smoke')
        self.assertEqual(self.stand.log, [dict(what='smoke', kind='soft', rate=1e-4, stop=1)])

    # --- fit

    def test_no_test_fold_is_touched_before_the_final_models_stand(self):
        self.prepare()
        self.stage('fit')
        self.assertEqual(self.trained(False), [(k, r, 47000) for k in range(5) for r in (1e-4, 2e-4, 3e-4)])
        self.assertEqual(self.trained(True), [(k, 2e-4, s) for k in range(5) for s in (47001, 47002, 47003)])
        for e in (x for x in self.stand.log if x['what'] == 'train'):
            self.assertEqual(e['kind'], 'soft')
            self.assertNotIn(e['test'], e['folds'])
            self.assertEqual(len(e['folds']), 3 if e['seed'] == 47000 else 4)
            self.assertEqual(e['stop'], 24 if e['seed'] == 47000 else 20)
        for e in (x for x in self.stand.log if x['what'] == 'probabilities'):
            test = e['model']['test']
            if e['model']['seed'] == 47000:
                self.assertEqual((e['folds'], e['stored']), ({(test + 1) % 5}, 0))
            elif test in e['folds']:
                self.assertEqual((e['folds'], e['stored']), ({test}, 15))
        with np.load(self.out/'predictions.npz') as got:
            self.assertEqual(got['final'].shape, (3, 300, 9))
            self.assertTrue(np.isfinite(got['final']).all())

    def test_a_stalled_search_model_is_fitted_again_and_the_first_sound_one_gives_the_curve(self):
        self.prepare()
        self.stand.stall = {(1, 2e-4, 47000), (3, 3e-4, 47000), (3, 3e-4, 47100)}
        self.stage('fit')
        self.assertEqual([x for x in self.trained(False) if x[2] != 47000],
                         [(1, 2e-4, 47100), (3, 3e-4, 47100), (3, 3e-4, 47101)])
        got = self.results()
        chosen = got['beside_deciding_nothing']['search']
        self.assertEqual(chosen[1]['rates'][1]['seed_of_the_curve'], 47100)
        line = json.loads((self.out/'search-1-1-47100.json').read_bytes())
        self.assertEqual(chosen[1]['rates'][1]['kappa'], line['kappa'])
        self.assertEqual(got['stalled']['search'], dict(models=18, stalled=3))
        self.assertEqual(got['rates_out'], [])

    def test_a_rate_with_three_stalls_is_out_of_its_fold_only(self):
        self.prepare()
        self.stand.stall = {(2, 2e-4, s) for s in (47000, 47100, 47101)}
        self.stage('fit')
        rate = {test: r for test, r, _ in self.trained(True)}
        self.assertEqual([rate[k] == 2e-4 for k in range(5)], [True, True, False, True, True])
        got = self.results()
        self.assertEqual(got['rates_out'], [dict(test_fold=2, rate=2e-4)])
        self.assertIsNone(got['beside_deciding_nothing']['search'][2]['rates'][1]['kappa'])
        self.assertNotEqual(got['reading']['number'], 1)

    def test_a_fold_with_no_rate_left_reads_one_and_no_test_fold_is_read(self):
        self.prepare()
        self.stand.stall = {(4, None, s) for s in (47000, 47100, 47101)}
        self.stage('fit')
        self.assertEqual({test for test, *_ in self.trained(True)}, {0, 1, 2, 3})
        self.assertFalse((self.out/'predictions.npz').exists())
        self.assertFalse([e for e in self.stand.log if e['what'] == 'probabilities'
                          and e['model']['test'] in e['folds']])
        got = self.results()
        self.assertEqual((got['reading']['number'], got['reading']['why']),
                         (1, ['fold 4: no rate left in its search']))
        self.assertIsNone(got['figures'])

    def test_a_stalled_final_model_is_replaced_and_takes_no_part(self):
        self.prepare()
        self.stand.stall = {(0, None, 47001), (3, None, 47002), (3, None, 47004)}
        self.stage('fit')
        seeds = lambda k: [s for test, _, s in self.trained(True) if test == k]
        self.assertEqual([seeds(k) for k in (0, 1, 3)], [
            [47001, 47002, 47003, 47004], [47001, 47002, 47003], [47001, 47002, 47003, 47004, 47005]])
        self.assertFalse([e for e in self.stand.log if e['what'] == 'probabilities' and e['folds'] == {0}
                          and (e['model']['test'], e['model']['seed']) == (0, 47001)])
        got = self.results()
        self.assertEqual(got['stalled']['final'], dict(models=18, stalled=3))
        self.assertEqual([x['seeds_that_count'] for x in got['folds']], [
            [47002, 47003, 47004], *[[47001, 47002, 47003]] * 2, [47001, 47003, 47005], [47001, 47002, 47003]])
        # T2' is the mean of the two lowest seeds that count
        with np.load(self.out/'predictions.npz') as stored:
            final = stored['final']
        units = w.tagger.split(self.plan, 0)[3]
        want = np.concatenate(self.stand.probabilities(self.stand.load(self.out/'final-0-47002.safetensors'), units))
        np.testing.assert_array_equal(np.concatenate([final[0, slice(*u['span'])] for u in units]), want)
        rows = [r['n'] for r, x in zip(self.plan.rows, self.plan.labels) if x is not None]
        two = kappa(t.classes(final[:2, rows].mean(0)), self.truth)
        self.assertAlmostEqual(got['figures']['R']['figure'], two - self.kappa36([1, 2]), 12)
        three = kappa(t.classes(final[:, rows].mean(0)), self.truth)
        self.assertAlmostEqual(got['figures']['R3']['figure'], three - self.kappa36([1, 2]), 12)
        self.assertAlmostEqual(got['figures']['R0']['figure'], three - self.kappa36([0, 1, 2]), 12)

    def test_a_fold_left_with_two_models_reads_one(self):
        self.prepare()
        self.stand.stall = {(1, None, s) for s in (47001, 47002, 47005)}
        self.stage('fit')
        self.assertFalse((self.out/'predictions.npz').exists())
        got = self.results()
        self.assertEqual((got['reading']['number'], got['reading']['why']),
                         (1, ['fold 1: 2 models that did not stall']))

    def test_a_model_whose_loss_is_not_a_number_counts_and_reads_one(self):
        self.prepare()
        self.stand.broken = {(2, None, 47002)}
        self.stage('fit')
        self.assertEqual(len(self.trained(True)), 15)
        got = self.results()
        self.assertEqual(got['reading']['number'], 1)
        self.assertEqual(got['reading']['why'], ['fold 2, seed 47002: a loss that is no number'])

    def test_a_stopped_fit_goes_on_and_refits_nothing_that_is_stored(self):
        self.prepare()
        self.stand.stall = {(0, 1e-4, 47000), (3, None, 47002)}
        self.stage('fit')
        for name in ('final-3-47004.json', 'search-0-0-47100.json', 'predictions.json', 'predictions.npz'):
            (self.out/name).unlink()
        self.stand.log.clear()
        self.stage('fit')
        self.assertEqual(self.trained(False) + self.trained(True), [(0, 1e-4, 47100), (3, 2e-4, 47004)])
        self.stand.log.clear()
        self.stage('fit')
        self.assertEqual(self.stand.log, [])
        (self.out/'final-0-47001.json').write_text(json.dumps(dict(freeze_sha256='x')))
        with self.assertRaisesRegex(SystemExit, 'another freeze'):
            self.stage('fit')

    def test_the_pace_is_told_after_every_fit_that_was_made(self):
        self.prepare()
        self.stage('fit')
        lines = self.said.getvalue().splitlines()
        self.assertEqual(len(lines), 30)
        self.assertRegex(lines[0], r'^search-0-0-47000: \d+ s, .* gq revise lease-1 --remaining \d+m')
        self.assertNotIn('doc0', self.said.getvalue())

    def test_what_is_left_is_counted_in_sections_read_for_training(self):
        self.prepare()
        sizes = [w.tagger.split(self.plan, k) for k in range(5)]
        search, final = (sum(24 * len(s[i]) for s in sizes) for i in (0, 2))
        self.assertEqual(w.left(self.plan, self.out, {}), 3 * search + 3 * final)
        (self.out/'search-0-0-47000.json').write_text('{}')
        self.assertEqual(w.left(self.plan, self.out, {1: (2e-4, 10)}),
                         3 * search - 24 * len(sizes[0][0]) + 3 * final - 3 * 14 * len(sizes[1][2]))

    # --- read

    def test_read_refuses_without_every_model_the_rule_asks_for(self):
        self.prepare()
        with self.assertRaisesRegex(SystemExit, 'search-0-0-47000'):
            self.stage('read')
        self.stand.stall = {(3, None, 47002)}
        self.stage('fit')
        for name in ('search-2-1-47000.json', 'final-3-47002.json', 'final-3-47002.safetensors', 'final-3-47004.json',
                     'predictions.json', 'predictions.npz'):
            kept = (self.out/name).read_bytes()
            (self.out/name).unlink()
            with self.subTest(name), self.assertRaisesRegex(SystemExit, 'refused'):
                self.stage('read')
            (self.out/name).write_bytes(kept)
        (self.out/'final-2-47001.safetensors').write_text('other')
        with self.assertRaisesRegex(SystemExit, 'final-2-47001'):
            self.stage('read')
        self.assertFalse((self.out/'results.json').exists())

    def test_the_one_read(self):
        self.prepare()
        self.stage('fit')
        with mock.patch.object(w, '_mv36', return_value=(self.final36, .1)), \
                self.assertRaisesRegex(SystemExit, 'MV-36'):
            self.stage('read')
        got = self.results()
        self.assertEqual((got['row'], got['reading']['number'], got['reading']['why']), ('MV-47', 2, []))
        self.assertEqual(set(got['figures']), {'a', 'R', 'R3', 'R0', 'Q'})
        beside = got['beside_deciding_nothing']
        self.assertEqual(len(beside['each_model_alone']), 15)
        self.assertEqual(len(beside['each_seed_alone']), 3)
        self.assertEqual(set(beside['per_move']['recall']), set(t.MOVES))
        for fold in beside['search']:
            self.assertEqual((fold['chosen'], fold['edge']),
                             (dict(rate=2e-4, epochs=20), dict(lowest_rate=False, highest_rate=False,
                                                               last_epoch=False)))
        self.assertEqual({len(r['kappa']) for f in beside['search'] for r in f['rates']}, {24})
        self.assertEqual(len(beside['seconds_per_fit']['final']), 15)
        self.assertNotIn('doc0', json.dumps(got))
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.stage('read')

    def test_an_edge_of_the_grid_is_told(self):
        self.prepare()
        self.stand.best = 3e-4
        self.stage('fit')
        edges = [f['edge'] for f in self.results()['beside_deciding_nothing']['search']]
        self.assertEqual([e['highest_rate'] for e in edges], [True] * 5)


class RecordTests(unittest.TestCase):
    def setUp(self):
        self.record = json.loads((ROOT/'experiments/preregistration/move_tagger_wide.json').read_bytes())

    def test_the_record_stands_for_this_module_and_repeats_no_private_key(self):
        record = self.record
        self.assertEqual(record['module_sha256'], mz.ec.sha256(w.__file__))
        self.assertEqual(record['reused_sha256']['move_tagger.py'], mz.ec.sha256(t.__file__))
        self.assertEqual((record['settings'], record['bars'], record['counts']), (w.SETTINGS, w.BARS, t.EXPECTED))
        self.assertEqual({k: v for k, v in record['mv36_sha256'].items() if k in w.MV36_SHA256}, w.MV36_SHA256)
        self.assertEqual(record['T0'], dict(seeds=[36002, 36003], kappa=.711))
        self.assertNotIn('.md#', json.dumps(record))
        self.assertFalse({'sections', 'fold_of_document'} & set(record))

    def test_the_record_repeats_the_rows_rules(self):
        row = next(x for x in (ROOT/'docs/todo-09-corpus.md').read_text().split('\n- [') if '**MV-47**' in x[:20])
        for key in ('changed', 'stalled_start', 'metric', 'threshold', 'consequences', 'beside', 'limits'):
            with self.subTest(key):
                self.assertIn(self.record[key], row)


if __name__ == '__main__':
    unittest.main()
