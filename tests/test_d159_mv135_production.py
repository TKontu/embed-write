"""Offline tests for experiments.d159_mv135_production (MV-135 step 3, part 1: the production checkpoint's freeze).

Invented tables and fake engines only. No socket connects, and the gateway's address and key are dead. A small MV-135 run is
made once for each case and copied; no model is loaded and nothing is fitted.
"""
from __future__ import annotations

import contextlib
import copy
import inspect
import io
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from experiments import d116_public_ood_eval as d116
from experiments import d119_mv122_production_checkpoint as mv122
from experiments import d119_mv126_topup_effect as t126
from experiments import d159_mv135_production as exp
from experiments import d159_mv135_retrain as mv135
from experiments import move_tagger_multi as mtm
from tests import test_d119_mv122_production_checkpoint as fx122
from tests import test_d119_mv126_topup_effect as fx126
from tests import test_d159_mv135_retrain as fx

REPO = Path(__file__).resolve().parents[1]
KEPT, OWN, LIMITS, CLASSES, ADDED, DROPPED = fx.KEPT, fx.OWN, fx.LIMITS, fx.CLASSES, fx.ADDED, fx.DROPPED
SEEDS = (135101, 135102, 135103)
RECORD, FILES = 'discovery/mv135-retrain-results-r313.md', ('results.json', 'score/score.json', 'score/predictions.npz')
NAN, INF = float('nan'), float('inf')
FINISHED = {}


class Engine(fx122.FakeEngine):
    """MV-122's fake engine, with seeds whose fit is not finite."""

    def __init__(self, plan, *, broken_seeds=(), poor=False, **kw):
        super().__init__(plan, **kw)
        self.broken_seeds, self.poor, self.seen = set(broken_seeds), poor, []

    def fit(self, units, arm, heads, fold, seed, config):
        net, info = super().fit(units, arm, heads, fold, seed, config)
        self.seen.append({'units': units, 'arm': arm, 'heads': heads, 'fold': fold, 'config': copy.deepcopy(config)})
        return net, {**info, 'finite': seed not in self.broken_seeds}

    def probabilities(self, net, units):
        out = super().probabilities(net, units)
        return {h: [np.roll(p, 1, axis=1) for p in x] for h, x in out.items()} if self.poor else out


def rebased(w, root):
    """The world ``w`` after its folder was copied to ``root``."""
    def move(x):
        return root / x.relative_to(w.root) if isinstance(x, Path) else x
    new = copy.copy(w)
    new.data = t126.Inputs(**{k: move(v) for k, v in w.data.__dict__.items()})
    new.at = mv135.At(**{**{k: move(v) for k, v in w.at._asdict().items()}, 'data': new.data})
    new.tables, new.limits, new.rng, new.root = copy.deepcopy(w.tables), copy.deepcopy(w.limits), copy.deepcopy(w.rng), root
    return new


class Base(fx.Base):
    def finished(self, decision=DROPPED, **kw):
        """A world in which MV-135 has ended with its small invented labels."""
        key = (decision, *sorted(kw.items()))
        if key not in FINISHED:
            w = fx.World(Path(tempfile.mkdtemp(dir=fx.TEMPLATES.name, prefix='finished-')), **kw)
            w.write()
            mv135.freeze(w.at)
            w.merge(decision=decision)
            with mock.patch.object(mv135, 'DRAWS', 25):
                for k in range(5):
                    mv135.fit(k, w.at, engine_factory=lambda plan, device=None: fx.Engine(plan))
                mv135.score(w.at, engine_factory=lambda plan, device=None: fx.Engine(plan))
                mv135.evaluate(w.at)
            self.restate(w, good)
            FINISHED[key] = w
        held = FINISHED[key]
        root = self.tmp / f'p{next(self.n)}'
        shutil.copytree(held.root, root)
        w = rebased(held, root)
        w.decision = decision
        return w

    def stand(self, decision=DROPPED, *, results=None, predictions=None, record=None, own=True, merge=True, **kw):
        """Everything as step 2 of the production checkpoint finds it. ``results``: an edit of MV-135's results.json;
        ``predictions``: an edit of its arrays; ``record``: another text for its results record."""
        w = self.finished(decision, **kw)
        at = exp.At(out=w.root / 'prod', record=w.root / 'repo/rec/mv135p.json', mv135=w.at)
        exp.freeze(at)
        self.restate(w, results, predictions)
        if merge:
            self.publish(w, at, record, own)
        return w, at

    def restate(self, w, results=None, predictions=None):
        """Change what MV-135 stored, with its digests kept in step."""
        npz, meta, res = (w.at.out / n for n in ('score/predictions.npz', 'score/score.json', 'results.json'))
        if predictions:
            with np.load(npz) as held:
                arrays = {k: held[k] for k in held.files}
            predictions(arrays)
            np.savez(npz, **arrays)
            for path in (meta, res):
                path.write_text(json.dumps({**json.loads(path.read_text()), 'predictions_sha256': mtm._sha256_file(npz)}))
        if results:
            held = json.loads(res.read_text())
            results(held)
            res.write_text(json.dumps(held))

    def publish(self, w, at, record=None, own=True):
        path = w.at.docs / RECORD
        path.unlink(missing_ok=True)
        text = '# Results\n\n```text\n' + w.lines(w.at.out, FILES) + '```\n' if record is None else record
        if text:
            path.write_text(text, encoding='utf-8')
        held = at.record.read_bytes()
        if not own:
            at.record.write_bytes(held + b' ')
        w.merge(decision=w.decision)
        at.record.write_bytes(held)

    def train(self, at, **engine):
        def factory(plan, device=None):
            self.engines.append(Engine(plan, **engine))
            return self.engines[-1]
        return exp.train(at, engine_factory=factory)

    def verify(self, at, **engine):
        return exp.verify_bundle(at, engine_factory=lambda shim, bundle, device=None: Engine(shim, **engine))

    def every(self, at):
        return {'train': lambda: self.train(at), 'calibrate': lambda: exp.calibrate(at),
                'export': lambda: exp.export_bundle(at), 'verify': lambda: self.verify(at)}

    def all_refuse(self, words, at):
        """Each of the four commands refuses, before any sentence is read, and writes nothing."""
        with mock.patch.object(mtm, '_read_sections', side_effect=AssertionError('text read')):
            for name, run in self.every(at).items():
                with self.subTest(command=name):
                    self.refuses(words, run)
        self.assertFalse(self.engines)
        self.assertEqual([p.name for p in at.out.iterdir()], ['freeze.json'])


def good(results):
    """A reading that leads to a checkpoint; that of the invented run hangs on its noise."""
    results['role']['private']['difference_interval'], results['role']['public']['difference_interval'] = [.01, .03], [-.01, .02]
    for its in results['marks'].values():
        for x in its.values():
            x['difference_interval'] = [-.01, .01]
    for x in results['new_heads'].values():
        x['private'].update(new=.8, new_interval=[.7, .9])
    results['readings'] = {'role': 'better', 'marks': 'safe', 'new_heads': dict.fromkeys(results['new_heads'], 'usable'),
                           'leads_to': 'production_checkpoint'}


def weak(results):
    results['new_heads'][OWN]['private'].update(new=.55, new_interval=[.45, .65])
    results['readings']['new_heads'][OWN] = 'weak'


def worse(results):
    results['role']['public']['difference_interval'] = [-.05, -.01]
    results['readings'].update(role='worse', leads_to='planner_decides')


def harmed(results):
    results['marks']['public']['evaluative']['difference_interval'] = [-.09, -.03]
    results['readings'].update(marks='harmed', leads_to='planner_decides')


def uncertain(results):
    for part in ('private', 'public'):
        for m in KEPT:
            results['marks'][part][m]['difference_interval'] = [-.03, .01]
    results['readings'].update(marks='uncertain', leads_to='production_checkpoint')


class MayRun(Base):
    """When a checkpoint may be made."""

    def test_the_conditions_in_ready(self):
        _, at = self.stand()
        got = exp.ready(at)
        self.assertEqual(set(got), {'freeze', 'mv135_freeze', 'own_record', 'labels', 'mv135_result'})
        self.assertTrue(all(x is True for x in got.values()), got)
        _, at = self.stand(record='')
        got = exp.ready(at)
        self.assertIn(RECORD, got.pop('mv135_result'))
        self.assertTrue(all(x is True for x in got.values()), got)
        w, at = self.stand(own=False)
        self.assertIn('own record', exp.ready(at)['own_record'])
        w, at = self.stand()
        w.merge(decision=w.decision, record=False)
        self.assertIn('own record', exp.ready(at)['own_record'])
        for folder, name in ((at.out, 'freeze'), (w.at.out, 'mv135_freeze')):
            (folder / 'stray').write_text('x')
            self.assertIn('stray', exp.ready(at)[name])
            (folder / 'stray').unlink()
        self.assertEqual([p.name for p in at.out.iterdir()], ['freeze.json'])

    def test_no_record_of_the_results_on_main(self):
        _, at = self.stand(record='')
        self.all_refuse(RECORD, at)

    def test_the_record_must_hold_the_three_lines(self):
        for name in FILES:
            w, at = self.stand()
            good = '# Results\n\n' + w.lines(w.at.out, FILES)
            line = w.lines(w.at.out, [name])
            for bad in (good.replace(line, ''), good.replace(line, f'- {line}'), good + f'{"0" * 64}  {name}\n',
                        good.replace(line, f'not-measured  {name}\n')):
                self.publish(w, at, bad)
                with self.subTest(name=name, bad=bad[-90:]):
                    self.refuses(re.escape(name), exp.calibrate, at)

    def test_the_files_must_be_the_ones_of_the_record(self):
        for name in FILES:
            w, at = self.stand()
            path = w.at.out / name
            path.write_bytes(path.read_bytes() + b' ')
            with self.subTest(name=name):
                self.all_refuse(re.escape(name), at)
            path.unlink()
            self.refuses(re.escape(name), exp.calibrate, at)

    def test_worse_or_harmed_is_the_planners(self):
        for edit in (worse, harmed):
            _, at = self.stand(results=edit)
            with self.subTest(edit=edit.__name__):
                self.all_refuse('planner decides', at)
                self.assertIn('planner decides', exp.ready(at)['mv135_result'])

    def test_uncertain_marks_and_a_weak_head_do_not_stop_it(self):
        for edit in (uncertain, weak):
            _, at = self.stand(results=edit)
            with self.subTest(edit=edit.__name__):
                self.assertEqual(self.train(at)['seed'], SEEDS[0])

    def test_the_stored_reading_must_follow_from_the_stored_figures(self):
        def only(key, value):
            return lambda r: r['readings'].update({key: value})
        edits = [only('role', 'no such reading'), only('marks', None), only('leads_to', 'planner_decides'),
                 lambda r: r['readings']['new_heads'].update({OWN: 'weak'}), lambda r: r['readings']['new_heads'].clear(),
                 lambda r: r['role']['private'].update(difference_interval=[-.05, -.01]),
                 lambda r: r['marks']['private']['hedged'].update(difference_interval=[-.09, -.03]),
                 lambda r: r['new_heads'][OWN]['private'].update(new=.3, new_interval=[.2, .4]),
                 lambda r: r['role']['private'].update(difference_interval=None), lambda r: r.pop('readings'),
                 lambda r: r['role'].pop('public'), lambda r: r.update(new_heads=None)]
        for k, edit in enumerate(edits):
            _, at = self.stand(results=edit)
            with self.subTest(k=k):
                self.refuses('refused', exp.calibrate, at)

    def test_results_of_other_labels_another_freeze_or_other_predictions(self):
        for key, value, words in (('freeze_sha256', '0' * 64, 'another freeze'), ('predictions_sha256', '0' * 64, 'predictions'),
                                  ('labels', {'heads': ['role']}, 'other labels')):
            for name in ('results.json', 'score/score.json'):
                w, at = self.stand(merge=False)
                path = w.at.out / name
                path.write_text(json.dumps({**json.loads(path.read_text()), key: value}))
                self.publish(w, at)
                with self.subTest(key=key, name=name):
                    self.refuses(words, exp.calibrate, at)

    def test_labels_that_changed_on_main_after_mv135(self):
        w, at = self.stand()
        w.tables['discovery'][0]['role'] = fx.cell('role', CLASSES[5], CLASSES[6])
        w.write()
        self.publish(w, at)
        self.all_refuse('other labels', at)

    def test_both_freezes_must_stand(self):
        w, at = self.stand(own=False)
        self.all_refuse('own record', at)
        w, at = self.stand()
        (w.at.out / 'stray').write_text('x')
        self.all_refuse('stray', at)
        (w.at.out / 'stray').unlink()
        (at.out / 'stray').write_text('x')
        self.refuses('stray', self.train, at)
        (at.out / 'stray').unlink()
        with (w.data.mv84_dir / 'config.json').open('a') as fh:
            fh.write(' ')
        self.refuses('config.json', self.train, at)

    def test_a_document_of_test_half_stops_before_any_text(self):
        w, at = self.stand(merge=False)
        path = w.data.mv40_dir / 'freeze.json'
        held = json.loads(path.read_text())
        held['test']['order'][3]['section'][0] = w.tables['discovery'][0]['doc']
        path.write_text(json.dumps(held))
        for folder, freeze in ((w.at.out, lambda: mv135.freeze(w.at)), (at.out, lambda: exp.freeze(at))):
            aside = folder.with_name(folder.name + '-aside')  # both freezes made again over the changed list
            folder.rename(aside)
            freeze()
            for p in aside.iterdir():
                if p.name != 'freeze.json':
                    shutil.move(p, folder / p.name)
        self.publish(w, at)
        with mock.patch.object(mv135, 'load_labels', side_effect=AssertionError('labels read')):
            self.all_refuse('test_half', at)

    def test_an_earlier_step_on_another_result_is_refused(self):
        w, at = self.stand()
        exp.calibrate(at)
        self.restate(w, uncertain)
        self.publish(w, at)
        self.refuses('earlier step', self.train, at)
        self.assertFalse((at.out / 'checkpoint').exists())


class Train(Base):
    def test_one_fit_on_every_discovery_document(self):
        for decision, marks in ((DROPPED, [*KEPT, OWN]), (ADDED, [*KEPT, OWN, LIMITS])):
            w, at = self.stand(decision)
            with self.subTest(decision=decision):
                got, heads = self.train(at), ['role', *marks]
                seen, base = self.engines[-1].seen, t126.baseline_plan(w.data)
                self.assertEqual(len(seen), 1)
                self.assertEqual((seen[0]['arm'], seen[0]['heads'], seen[0]['fold']), ('shared', heads, None))
                units = seen[0]['units']
                self.assertEqual([(u['doc'], u['ids'], u['fold']) for u in units], [(u['doc'], u['ids'], u['fold']) for u in base.units])
                self.assertEqual({u['doc'] for u in units}, {r['doc'] for r in w.tables['discovery']})
                self.assertFalse({u['doc'] for u in units} & {r['doc'] for r in w.tables['public']})
                cfg, want = seen[0]['config'], mv135.recipe(base.config, marks)
                want['training'].update(seeds=[SEEDS[0]], replacement_seeds=list(SEEDS[1:]))
                for h in heads:
                    want['stall'][h]['max_replacements'] = 2
                self.assertEqual(cfg, want)
                self.assertEqual(cfg['heads']['loss_weights'], {'role': 1.0, **{m: 1 / len(marks) for m in marks}})
                self.assertEqual((cfg['heads']['mark_pos_weights'], cfg['top_up_in_train']), ({}, False))
                target = {h: np.concatenate([u['targets']['shared'][h] for u in units]) for h in heads}
                for k, r in enumerate(w.tables['discovery']):
                    soft = r['role']['soft'] or {}
                    self.assertEqual(target['role'][k].tolist(), [soft.get(c, 0.0) for c in CLASSES])
                    yes = (w.limits['discovery'][k] if decision == ADDED else r)['marks'][marks[-1]]['soft']
                    self.assertEqual(target[marks[-1]][k].tolist(), [0.0, 0.0] if yes is None else [1 - yes, yes])
                self.assertEqual((got['row'], got['seed'], got['topup']), ('MV-135', SEEDS[0], None))
                self.assertEqual(list(got['train_agreement']), heads)
                self.assertEqual(got['class_share_loss'], {h: mtm.class_share_loss_of(units, h) for h in heads})  # no mark weighs more
                self.assertNotIn('epistemic_certainty', heads)

    def test_replacement_seeds(self):
        for engine, seeds in (({'stall_seeds': SEEDS[:1]}, SEEDS[:2]), ({'broken_seeds': SEEDS[:1]}, SEEDS[:2]),
                              ({'stall_seeds': SEEDS[:1], 'broken_seeds': SEEDS[1:2]}, SEEDS)):
            _, at = self.stand()
            with self.subTest(engine=engine):
                got = self.train(at, **engine)
                self.assertEqual([a['seed'] for a in got['attempts']], list(seeds))
                self.assertEqual(got['seed'], seeds[-1])
        _, at = self.stand()
        self.refuses('every seed', self.train, at, stall_seeds=SEEDS)
        self.assertEqual([f['seed'] for f in self.engines[-1].fits], list(SEEDS))
        self.assertFalse((at.out / 'checkpoint').exists())
        self.assertEqual(self.train(at)['seed'], SEEDS[0])  # nothing was left that stops a second run
        self.refuses('exists', self.train, at)

    def test_the_plan_is_checked_before_the_fit(self):
        _, at = self.stand()
        real = mv135.training_rows

        def altered(labels):
            rows = real(labels)
            k = next(i for i, r in enumerate(rows) if r['role']['soft'])
            return [{**r, 'role': fx.cell('role', 'other', None)} if i == k else r for i, r in enumerate(rows)]
        with mock.patch.object(mv135, 'training_rows', altered):
            self.refuses('targets of role', self.train, at)
        self.assertFalse([f for e in self.engines for f in e.fits])

    def test_only_nine_or_ten_heads(self):
        for marks in (KEPT, [*KEPT, LIMITS], [*KEPT, LIMITS, OWN], [*KEPT, OWN, 'epistemic_certainty'], [*KEPT, 'scope_or_limitation']):
            self.refuses('heads', exp._kit, marks)
        self.assertEqual(exp._kit([*KEPT, OWN]).HEADS, ('role', *KEPT, OWN))

    def test_mv122_itself_is_not_changed(self):
        before = (mv122.HEADS, mv122.MARKS, mv122.SEEDS, mv122.ROW, mv122._start_step2, mv122._mv84_oof)
        self.run_all()
        self.assertEqual((mv122.HEADS, mv122.MARKS, mv122.SEEDS, mv122.ROW, mv122._start_step2, mv122._mv84_oof), before)
        self.assertEqual((mv135.GATE, mv135.STEP2_NAMES & {'basis.json', 'bundle'}), ('d159_mv135_retrain', set()))

    def run_all(self):
        _, at = self.stand()
        self.train(at)
        exp.calibrate(at)


def nll(p, y, t):
    z = np.log(np.clip(p, 1e-12, 1)) / t
    z = z - z.max(1, keepdims=True)
    return float(np.mean(np.log(np.exp(z).sum(1)) - z[np.arange(len(y)), y]))


def warmed(p, t):
    q = np.clip(p, 1e-12, 1) ** (1 / t)
    return q / q.sum(1, keepdims=True)


def plain_cutoff(conf, wrong):
    """The smallest confidence from which on at most one in ten is wrong, or None."""
    return next((c for c in sorted(set(conf)) if np.mean(wrong[conf >= c]) <= .10), None)


class Noisy(Base):
    def noisy(self, w, *, wrong=False, seed=4):
        """Overconfident predictions around the agreed labels, in the order of the plan; ``wrong``: around other labels."""
        rng, rows = np.random.default_rng(seed), sorted(w.tables['discovery'], key=lambda r: (r['doc'], r['sentence']))

        def edit(arrays):
            for h in ('role', *KEPT, OWN):
                names = CLASSES if h == 'role' else ['no', 'yes']
                cells = [r['role'] if h == 'role' else r['marks'][h] for r in rows]
                y = np.array([names.index(c['A']) if c['A'] in names else 0 for c in cells])
                z = rng.normal(0, 2.2, size=(3, len(y), len(names)))
                z[:, np.arange(len(y)), (y + 1) % len(names) if wrong and h == 'role' else y] += 4.0
                p = np.exp(1.8 * (z - z.max(-1, keepdims=True)))
                arrays[f'private__{h}'] = p / p.sum(-1, keepdims=True)
        return edit

    def stand_noisy(self, **kw):
        w, at = self.stand(merge=False, **{k: v for k, v in kw.items() if k != 'wrong'})
        self.restate(w, predictions=self.noisy(w, wrong=kw.get('wrong', False)))
        self.publish(w, at)
        return w, at

    def pooled(self, w, h):
        names = CLASSES if h == 'role' else ['no', 'yes']
        rows = sorted(w.tables['discovery'], key=lambda r: (r['doc'], r['sentence']))
        cells = [r['role'] if h == 'role' else r['marks'][h] for r in rows]
        at = [i for i, c in enumerate(cells) if c['A'] == c['B'] and c['A'] in names]
        with np.load(w.at.out / 'score/predictions.npz') as held:
            p = np.concatenate([held[f'private__{h}'][s][at] for s in range(3)])
        y = np.tile([names.index(cells[i]['A']) for i in at], 3)
        return p, y, np.tile([rows[i]['fold'] for i in at], 3)


class Calibrate(Noisy):
    def test_against_a_small_reference(self):
        for reverse in (False, True):  # True: the label table stands in another order than the predictions
            w, at = self.stand_noisy(**({'reverse': True} if reverse else {}))
            with mock.patch.object(np, 'load', wraps=np.load) as loads:
                cal = exp.calibrate(at)
            self.assertEqual([Path(c.args[0]) for c in loads.call_args_list], [w.at.out / 'score/predictions.npz'])
            self.assertEqual(json.loads((at.out / 'calibration.json').read_text()), cal)
            self.assertEqual(list(cal['temperatures']), ['role', *KEPT, OWN])
            self.assertEqual(list(cal['mark_thresholds']), [*KEPT, OWN])
            for h in ('role', 'hedged', OWN):
                with self.subTest(reverse=reverse, head=h):
                    p, y, f = self.pooled(w, h)
                    report, t = cal['heads'][h], cal['temperatures'][h]
                    self.assertEqual((report['n_predictions'], report['source_head']), (len(y), h))
                    self.assertTrue(all(nll(p, y, t) <= nll(p, y, t * k) for k in (.999, 1.001)))
                    scaled = np.empty_like(p)
                    for k, t_k in enumerate(report['fold_temperatures']):  # fitted without fold k, used on fold k
                        self.assertTrue(all(nll(p[f != k], y[f != k], t_k) <= nll(p[f != k], y[f != k], t_k * x) for x in (.999, 1.001)))
                        scaled[f == k] = warmed(p[f == k], t_k)
                    self.assertAlmostEqual(report['nested_scaled']['nll'], float(-np.log(scaled[np.arange(len(y)), y]).mean()), places=9)
                    self.assertAlmostEqual(report['delta_nll'], report['nested_scaled']['nll'] - nll(p, y, 1), places=9)
            p, y, f = self.pooled(w, 'role')
            wrong = (p.argmax(1) != y).astype(float)
            self.assertAlmostEqual(cal['role_accept_tau'], plain_cutoff(warmed(p, cal['temperatures']['role']).max(1), wrong), places=9)
            self.assertNotIn('disc-', json.dumps(cal))

    def test_predictions_of_a_wrong_shape_are_refused(self):
        for key, cut in (('private__role', np.s_[:2]), (f'private__{OWN}', np.s_[:, :-1]), ('private__hedged', np.s_[:, :, :1])):
            def edit(arrays, key=key, cut=cut):
                arrays[key] = arrays[key][cut]
            _, at = self.stand(predictions=edit)
            with self.subTest(key=key):
                self.refuses('line up', exp.calibrate, at)
        _, at = self.stand(predictions=lambda a: a.pop(f'private__{OWN}'))
        self.refuses('line up', exp.calibrate, at)
        self.assertFalse((at.out / 'calibration.json').exists())


class Bundle(Noisy):
    """From the fit to the checked bundle. ``small``: the invented run has 10 documents and not 24."""

    def small(self):
        real = exp._kit

        def kit(marks):
            k = real(marks)
            k.EXPECTED_DISCOVERY_DOCS = fx122.N_DOCS
            return k
        return mock.patch.object(exp, '_kit', kit)

    def made(self, **kw):
        w, at = self.stand(**kw)
        self.train(at)
        exp.calibrate(at)
        return w, at, exp.export_bundle(at)

    def test_the_whole_way(self):
        for decision in (DROPPED, ADDED):
            w, at = self.stand(decision)
            before = fx126.tree(w.at.out)
            self.train(at)
            exp.calibrate(at)
            made = exp.export_bundle(at)
            with self.small():
                got = self.verify(at)
            with self.subTest(decision=decision):
                self.assertEqual(got['verdicts'], {
                    'isolation_verdict': 'isolated', 'training_verdict': 'trained_ok',
                    'calibration_verdict': got['verdicts']['calibration_verdict'], 'role_cutoff_verdict': 'role_cutoff_set',
                    'serve_verdict': 'serve_ready', 'production_bundle_verdict': 'production_bundle_ready'})
                self.assertEqual((got['metrics']['parity_max_abs_diff'], got['metrics']['reload_max_abs_diff']), (0.0, 0.0))
                self.assertEqual(got['bundle_sha256'], made['bundle_sha256'])
                self.assertEqual(json.loads((at.out / 'results.json').read_text()), got)
                self.assertEqual(fx126.tree(w.at.out), before)  # nothing is written into MV-135's folder
                self.assertTrue(exp.own.verify_freeze(at, allow_step2=True)['ok'])
                self.refuses('exists', self.verify, at)
                self.refuses('exists', exp.export_bundle, at)
                for name in ('bundle/bundle_manifest.json', 'calibration.json', 'basis.json', 'results.json', 'checkpoint/train_summary.json'):
                    text = (at.out / name).read_text()
                    self.assertFalse([s for s in ('disc-', 'pub-', 'locked-', 'kettle', 'meadow') if s in text], name)

    def test_the_flag_comes_with_the_head(self):
        for edit, shown in ((None, True), (weak, False)):
            _, at, _ = self.made(results=edit)
            got = exp.load_bundle(at.out / 'bundle')
            with self.subTest(shown=shown):
                self.assertEqual(list(got.heads), ['role', *KEPT, OWN])
                self.assertIs(got.heads[OWN]['shown'], shown)
                self.assertEqual(got.heads[OWN]['reading'], 'usable' if shown else 'weak')
                self.assertTrue(all(got.heads[h]['shown'] is True for h in ('role', *KEPT)))
                for h in got.heads:
                    self.assertEqual(got.heads[h]['temperature'], got.calibration['temperatures'][h])
                self.assertEqual(got.heads[OWN]['threshold'], got.calibration['mark_thresholds'][OWN])
                self.assertEqual(got.heads['role']['threshold'], got.calibration['role_accept_tau'])

    def test_what_the_manifest_says(self):
        w, at, _ = self.made()
        m = exp.load_bundle(at.out / 'bundle').manifest
        self.assertEqual((m['row'], m['schema'], m['seed']), ('MV-135', 'mv135-production-bundle/1', SEEDS[0]))
        self.assertIs(m['topup_used'], False)
        self.assertIn('word list', m['no_head']['epistemic_certainty'])
        self.assertIn('scope_or_limitation', m['no_head'])
        self.assertIn(LIMITS, m['no_head'])
        self.assertEqual(m['basis']['mv135']['sha256'], {n: mtm._sha256_file(w.at.out / n) for n in FILES})
        self.assertEqual(m['basis']['labels']['heads'], ['role', *KEPT, OWN])
        for words in ('fold', 'one seed', 'new text'):
            self.assertTrue(any(words in x for x in m['limits']), words)
        _, at, _ = self.made(decision=ADDED)
        self.assertNotIn(LIMITS, exp.load_bundle(at.out / 'bundle').manifest['no_head'])

    def test_the_manifest_names_the_seed_that_was_kept(self):
        _, at = self.stand()
        self.train(at, stall_seeds=SEEDS[:1])
        exp.calibrate(at)
        exp.export_bundle(at)
        self.assertEqual(exp.load_bundle(at.out / 'bundle').manifest['seed'], SEEDS[1])

    def test_a_real_encoder_brings_its_files_and_no_path(self):
        _, at = self.stand()
        self.train(at)
        exp.calibrate(at)
        path = at.out / 'inputs/config.json'
        config = json.loads(path.read_text())
        config['encoder'].update(kind='hf', model_dir='/private/model', files_sha256={})
        path.write_text(json.dumps(config))
        exp.export_bundle(at)
        m = exp.load_bundle(at.out / 'bundle').manifest
        self.assertLessEqual(set(mv122.BUNDLE_MODEL_FILES), set(m['files']))
        self.assertNotIn('/private/model', json.dumps(m))

    def test_a_changed_bundle_is_refused(self):
        _, at, _ = self.made(results=weak)
        bundle = at.out / 'bundle'
        path = bundle / 'bundle_manifest.json'
        good = path.read_bytes()

        def signed(edit):
            m = json.loads(good)
            edit(m)
            m['bundle_sha256'] = mtm._sha256_obj({k: v for k, v in m.items() if k != 'bundle_sha256'})
            path.write_text(json.dumps(m))
        path.write_text(json.dumps({**json.loads(good), 'seed': 1}))
        self.refuses('bundle_sha256', exp.load_bundle, bundle)
        for edit in (lambda m: m['heads_read'][OWN].update(shown=True), lambda m: m['heads_read'].pop(OWN),
                     lambda m: m.pop('heads_read'), lambda m: m['heads_read'][OWN].update(shown=0),
                     lambda m: m['heads_read'][OWN].update(reading='fine'), lambda m: m['heads_read']['role'].update(reading='usable')):
            signed(edit)
            self.refuses('shown', exp.load_bundle, bundle)
        signed(lambda m: m.update(marks=KEPT))
        self.refuses('heads', exp.load_bundle, bundle)
        signed(lambda m: m.update(schema=mv122.BUNDLE_SCHEMA))
        self.refuses('schema', exp.load_bundle, bundle)
        path.write_bytes(good)
        (bundle / 'extra').write_text('x')
        self.refuses('file set', exp.load_bundle, bundle)
        (bundle / 'extra').unlink()
        with (bundle / 'model.safetensors').open('a') as fh:
            fh.write(' ')
        self.refuses('model.safetensors', exp.load_bundle, bundle)

    def test_export_needs_both_parts_of_this_freeze(self):
        _, at = self.stand()
        self.refuses('train_summary', exp.export_bundle, at)
        self.train(at)
        self.refuses('calibration', exp.export_bundle, at)
        exp.calibrate(at)
        summary = at.out / 'checkpoint/train_summary.json'
        good = summary.read_bytes()
        summary.write_text(json.dumps({**json.loads(good), 'freeze_sha256': '0' * 64}))
        self.refuses('another freeze', exp.export_bundle, at)
        summary.write_bytes(good)
        with (at.out / 'checkpoint/model.safetensors').open('a') as fh:
            fh.write(' ')
        self.refuses('model.safetensors', exp.export_bundle, at)

    def test_a_null_cutoff_is_an_end_of_its_own(self):
        w, at = self.stand_noisy(wrong=True)
        self.train(at)
        self.assertIsNone(exp.calibrate(at)['role_accept_tau'])
        exp.export_bundle(at)
        self.assertIsNone(exp.load_bundle(at.out / 'bundle').heads['role']['threshold'])
        with self.small():
            got = self.verify(at)
        self.assertEqual(got['verdicts']['role_cutoff_verdict'], 'role_cutoff_null')
        self.assertEqual(got['verdicts']['production_bundle_verdict'], 'production_bundle_without_role_cutoff')
        self.assertEqual(got['verdicts']['serve_verdict'], 'serve_ready')

    def test_drift_and_a_poor_fit_are_not_ready(self):
        _, at, _ = self.made()
        with self.small():
            got = self.verify(at, drift=1e-4)
        self.assertEqual((got['verdicts']['serve_verdict'], got['verdicts']['production_bundle_verdict']),
                         ('serve_not_ready', 'production_bundle_not_ready'))
        _, at = self.stand()
        self.train(at, poor=True)
        exp.calibrate(at)
        exp.export_bundle(at)
        with self.small():
            got = self.verify(at, poor=True)
        self.assertEqual((got['verdicts']['training_verdict'], got['verdicts']['production_bundle_verdict']),
                         ('training_failed', 'production_bundle_not_ready'))


class Verdicts(fx.Offline):
    GOOD = fx122.Verdicts.GOOD

    def of(self, tau=.7, **change):
        return exp.verdicts({**self.GOOD, **change}, tau)

    def test_mv122s_and_the_cutoff(self):
        self.assertEqual(self.of(), {**mv122.evaluate_verdicts(self.GOOD), 'role_cutoff_verdict': 'role_cutoff_set'})
        self.assertEqual(self.of()['production_bundle_verdict'], 'production_bundle_ready')
        self.assertEqual(self.of(None)['production_bundle_verdict'], 'production_bundle_without_role_cutoff')
        self.assertEqual(self.of(None)['role_cutoff_verdict'], 'role_cutoff_null')
        self.assertEqual(self.of(1.0)['production_bundle_verdict'], 'production_bundle_ready')
        for bad in (NAN, INF, True, False, '0.7', 0, 0.0, -.1, 1.01):
            got = self.of(bad)
            self.assertEqual((got['role_cutoff_verdict'], got['production_bundle_verdict']),
                             ('role_cutoff_invalid', 'production_bundle_not_ready'), bad)
        self.assertEqual(self.of(None, latency_p95_ms=101)['production_bundle_verdict'], 'production_bundle_not_ready')

    def test_every_metric_fails_closed(self):
        for key in self.GOOD:
            for bad in (None, NAN, math.inf, 'x', 0 if key == 'train_finite' else False):
                for tau in (.7, None):
                    with self.subTest(key=key, bad=bad, tau=tau):
                        self.assertEqual(self.of(tau, **{key: bad})['production_bundle_verdict'], 'production_bundle_not_ready')


class Step1(Base):
    def test_freeze_reads_bytes_only_and_is_repeatable(self):
        w = fx.World(self.tmp / 'w')
        mv135.freeze(w.at)
        at = exp.At(out=w.root / 'prod', record=w.root / 'repo/rec/mv135p.json', mv135=w.at)
        files = [Path(p) for x in exp.upstream(at).values() for p in x.values()]
        self.assertFalse([p for p in files if not p.resolve().is_relative_to(self.tmp.resolve())])
        self.assertTrue({w.at.out / 'freeze.json', w.at.record} <= set(files))
        for p in files:
            p.write_bytes(b'\xff\x00 unparseable ' + str(p).encode())
        real, mine = mtm._load_json, (at.out / 'freeze.json', at.record)

        def guarded(path, name):
            self.assertIn(Path(path), mine)
            return real(path, name)
        with mock.patch.object(np, 'load', side_effect=AssertionError('np.load')), \
                mock.patch.object(mtm, '_load_json', guarded), \
                mock.patch.object(d116, '_read_jsonl', side_effect=AssertionError('jsonl')), \
                mock.patch.object(mv135, 'load_labels', side_effect=AssertionError('labels')), \
                mock.patch.object(mtm, 'build_plan', side_effect=AssertionError('plan')):
            exp.freeze(at)
            first = [p.read_bytes() for p in mine]
            exp.freeze(at)
            got = exp.verify_freeze(at)
        self.assertEqual([p.read_bytes() for p in mine], first)
        self.assertTrue(got['ok'])
        self.assertEqual([p.name for p in at.out.iterdir()], ['freeze.json'])
        self.assertEqual([p.name for p in w.at.out.iterdir()], ['freeze.json'])
        held = json.loads(at.record.read_text())
        self.assertEqual((held['gpu_fits_run'], held['requests_sent'], held['step2_run'], held['row']), (0, 0, False, 'MV-135'))
        self.assertEqual((held['seed'], held['replacement_seeds']), (SEEDS[0], list(SEEDS[1:])))
        (at.out / 'checkpoint').mkdir()
        self.refuses('refused', exp.freeze, at)

    def test_verify_refuses_every_changed_byte(self):
        _, at = self.stand(merge=False)
        for group, files in exp.upstream(at).items():
            for name, path in files.items():
                path = Path(path).resolve()
                self.assertTrue(path.is_relative_to(self.tmp.resolve()))
                before = path.read_bytes()
                path.write_bytes(before + b' ')
                with self.subTest(file=f'{group}/{name}'):
                    self.refuses(re.escape(name), exp.verify_freeze, at)
                path.write_bytes(before)
        with mock.patch.dict(exp.RULES, role_cutoff_verdict='other'):
            self.refuses('rules', exp.verify_freeze, at)
        code = exp.own.code_hashes()
        for name in ('experiments/d159_mv135_production.py', 'experiments/d119_mv122_production_checkpoint.py'):
            with mock.patch.object(exp.own, 'code_hashes', return_value={**code, name: '0' * 64}):
                self.refuses(re.escape(name), exp.verify_freeze, at)
        (at.out / 'basis.json').write_text('{}')
        self.refuses('strictly', exp.verify_freeze, at)
        (at.out / 'basis.json').unlink()
        self.assertTrue(exp.verify_freeze(at)['ok'])

    def test_published_digests_are_enforced(self):
        w, at = self.stand(merge=False)
        pins = mv135.upstream_hashes(w.at)
        at = at._replace(mv135=w.at._replace(data=t126.Inputs(**{**w.data.__dict__, 'expected_sha256': pins})))
        self.refuses('mv135/freeze.json', exp.upstream_hashes, at)
        with mock.patch.dict(exp.MV135_SHA256, {'freeze.json': mtm._sha256_file(w.at.out / 'freeze.json')}):
            self.refuses('mv135/d159_mv135_retrain.json', exp.upstream_hashes, at)
        self.assertEqual(exp.MV135_SHA256['d159_mv135_retrain.json'], mtm._sha256_file(mv135.PRODUCTION.record))
        self.assertEqual(exp.MV135_SHA256['freeze.json'], json.loads(mv135.PRODUCTION.record.read_text())['freeze_sha256'])
        self.assertIs(exp.PRODUCTION.mv135, mv135.PRODUCTION)
        self.assertEqual(exp.PRODUCTION.out, Path('/work/embed-write/output/moves/mv135p-r313'))

    def test_no_running_file_is_missing_from_the_pins(self):
        self.assertEqual(sorted(exp.own.code_hashes()), fx126.imported_files(REPO, 'experiments.d159_mv135_production'))
        self.assertIn('experiments/d159_mv135_production.py', exp.own.code_hashes())
        loaded = {'d': types.SimpleNamespace(__file__=str(REPO / 'experiments/runner.py'))}
        with mock.patch.object(exp.own, 'sys', types.SimpleNamespace(modules=loaded, prefix='/usr', exec_prefix='/usr')):
            self.refuses('experiments/runner.py', exp.own.check_modules)

    def test_commands(self):
        commands = exp.step2_commands()
        self.assertEqual(list(commands), ['ready', 'verify_freeze', 'train', 'calibrate', 'export_bundle', 'verify_bundle'])
        for name, text in commands.items():
            with self.subTest(name=name):
                subprocess.run(['bash', '-n', '-c', text], check=True)
                claims, gpu = re.findall(r' -c (\S+)', text), name in ('train', 'verify_bundle')
                self.assertTrue(claims and all(fx126.CLAIM_RE.match(c) for c in claims), claims)
                cpus = [c.split(':')[1] for c in claims if c.startswith('cpu:')]
                self.assertEqual((len(cpus), 'gpu.3090:1' in claims, len(claims)), (1, gpu, 1 + gpu))
                for cap in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
                    self.assertIn(f'{cap}={cpus[0]} ', text)
                self.assertIn('-n "embed-write MV-135 production ', text)
                self.assertIn('LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none ', text)
                self.assertIn((mv122.TRAIN_PYTHON if gpu else mv122.GATE_PYTHON) + ' -m experiments.d159_mv135_production ', text)
                self.assertEqual('HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1' in text, gpu)
        self.assertTrue(commands['ready'].startswith('git fetch -q origin main && '))

    def test_the_command_line(self):
        def main(*argv):
            with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(exp.own, 'check_modules') as check:
                code = exp.main(list(argv))
            self.assertEqual(check.call_count, 2)  # before the command and after it
            return code
        for run in (exp.freeze, exp.verify_freeze, exp.ready, exp.train, exp.calibrate, exp.export_bundle, exp.verify_bundle):
            self.assertIs(inspect.signature(run).parameters['at'].default, exp.PRODUCTION)
        for name in ('freeze', 'verify-freeze', 'train', 'calibrate', 'export-bundle', 'verify-bundle'):
            with mock.patch.object(exp, name.replace('-', '_'), return_value={'ok': True}) as run:
                self.assertEqual(main(name), 0)
            run.assert_called_once()
        for got, code in (({'a': True}, 0), ({'a': True, 'b': 'not yet'}, 1)):
            with mock.patch.object(exp, 'ready', return_value=got):
                self.assertEqual(main('ready'), code)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main('train', '--topup-dir', 'x')

    def test_the_tracked_files(self):
        names = ('experiments/d159_mv135_production.py', 'tests/test_d159_mv135_production.py',
                 'experiments/preregistration/d159_mv135_production.json', 'docs/discovery/mv135-production-r313.md')
        texts = {n: (REPO / n).read_text(encoding='utf-8') for n in names}
        for name, text in texts.items():
            self.assertFalse({x.strip() for x in text.splitlines()} & {ADDED, DROPPED}, name)
        held, doc = json.loads(texts[names[2]]), texts[names[3]]
        for text in (*exp.step2_commands().values(), held['freeze_sha256'], mtm._sha256_file(REPO / names[2]), RECORD, *FILES):
            self.assertIn(text, doc)
        self.assertEqual(held['step2_commands'], exp.step2_commands())
        self.assertEqual((exp.RESULT_RECORD, tuple(exp.RESULT_FILES)), (RECORD, FILES))


class Discovery(unittest.TestCase):
    def test_single_process_dual_import_with_d166_has_no_finished_dir_collision(self):
        code = (
            'import io, sys, unittest; '
            'sys.path.insert(0, "tests"); '
            'import test_d159_mv135_production as a, test_d166_role_cutoff_public as b; '
            'from tests import test_d159_mv135_production as c; '
            'assert a is not c and a.fx is c.fx; '
            'suite = unittest.TestSuite(['
            'a.MayRun("test_the_conditions_in_ready"), '
            'b.MayRun("test_ready")'
            ']); '
            'res = unittest.TextTestRunner(stream=io.StringIO()).run(suite); '
            'assert res.wasSuccessful(), (res.errors, res.failures)'
        )
        proc = subprocess.run([sys.executable, '-c', code], cwd=REPO, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)


if __name__ == '__main__':
    unittest.main()
