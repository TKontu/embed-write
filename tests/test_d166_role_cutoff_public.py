"""Offline tests for experiments.d166_role_cutoff_public (MV-138 step 1).

Invented tables and predictions only. No socket connects, and the gateway's address and key are dead. The worlds are those of
MV-135's production checkpoint: a small MV-135 run with a git checkout whose origin/main can be set.
"""
from __future__ import annotations

import contextlib
import inspect
import io
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import types
import unittest
from unittest import mock

import numpy as np

from experiments import d116_public_ood_eval as d116
from experiments import d119_mv122_production_checkpoint as mv122
from experiments import d159_mv135_production as prod
from experiments import d159_mv135_retrain as mv135
from experiments import d166_role_cutoff_public as exp
from experiments import move_tagger_multi as mtm
from tests import test_d119_mv126_topup_effect as fx126
from tests import test_d159_mv135_production as fxp
from tests import test_d159_mv135_retrain as fx

REPO = Path(__file__).resolve().parents[1]
KEPT, OWN, LIMITS, CLASSES, ADDED, DROPPED = fx.KEPT, fx.OWN, fx.LIMITS, fx.CLASSES, fx.ADDED, fx.DROPPED
NAN, INF = float('nan'), float('inf')
NONE, YES, NO, OPEN = ('no cut-off to test', 'the promise carries over', 'the promise does not carry over', 'not decided')
SMALL = 25  # draws in a test


def plain_share(part, whole, docs, draws=SMALL, seed=138001):
    """The figure written out: one model at a time, one document at a time."""
    names = sorted(set(docs))

    def value(chosen):
        each = []
        for p, w in zip(part, whole):
            top = sum(int((p & w)[docs == d].sum()) for d in chosen)
            low = sum(int(w[docs == d].sum()) for d in chosen)
            each.append(top / low if low else NAN)
        return each
    rng = np.random.default_rng(seed)
    drawn = [np.mean(value([names[k] for k in rng.integers(0, len(names), size=len(names))])) for _ in range(draws)]
    each = value(names)
    return float(np.mean(each)), [float(np.quantile(drawn, q)) for q in (.025, .975)], each


class Base(fxp.Noisy):
    def public(self, w, *, strength=4.0, astray=0.0, flat=(), seed=8):
        """Public predictions of 15 models around the agreed role; ``astray``: the share of sentences around another role;
        ``flat``: models that are sure of nothing."""
        def edit(arrays):
            rng, rows = np.random.default_rng(seed), w.tables['public']
            y = np.array([CLASSES.index(r['role']['A']) if r['role']['A'] in CLASSES else 0 for r in rows])
            y = np.where(rng.random(len(y)) < astray, (y + 1) % 9, y)
            z = rng.normal(0, 2.2, size=(5, 3, len(y), 9))
            z[:, :, np.arange(len(y)), y] += strength
            p = np.exp(1.8 * (z - z.max(-1, keepdims=True)))
            for k, s in flat:
                p[k, s] = 1.0
            arrays['public__role'] = p / p.sum(-1, keepdims=True)
        return edit

    def world138(self, decision=DROPPED, *, wrong=False, public=None, results=None, record=None, own=True, merge=True, **kw):
        w, before = self.stand(decision, merge=False, **kw)
        private, mine = self.noisy(w, wrong=wrong), self.public(w, **(public or {}))

        def edit(arrays):
            private(arrays)
            mine(arrays)
        self.restate(w, results, edit)
        at = exp.At(out=w.root / 'cutoff', record=w.root / 'repo/rec/mv138.json', prod=before, mv122=w.root / 'mv122')
        at.mv122.mkdir()
        (at.mv122 / 'calibration.json').write_text(json.dumps({
            'temperatures': dict.fromkeys(mv122.HEADS, 1.5), 'role_accept_tau': .4, 'mark_thresholds': dict.fromkeys(mv122.MARKS, .3)}))
        exp.freeze(at)
        if merge:
            self.publish(w, at, record, own)
        return w, at

    def evaluate(self, at):
        with mock.patch.object(exp, 'DRAWS', SMALL):
            return exp.evaluate(at)

    def stops(self, words, at):
        """``evaluate`` refuses before any sentence text or prediction is read, and writes nothing."""
        with mock.patch.object(mtm, '_read_sections', side_effect=AssertionError('text read')), \
                mock.patch.object(np, 'load', side_effect=AssertionError('predictions read')):
            self.refuses(words, self.evaluate, at)
        self.assertEqual([p.name for p in at.out.iterdir()], ['freeze.json'])


class Reading(fx.Offline):
    def test_the_four_in_their_order(self):
        for cutoff, interval, want in (
                (None, None, NONE), (None, [.01, .02], NONE), (None, [.2, .3], NONE),
                (.7, [.05, .1299999], YES), (.7, [.11, .12], YES), (.7, [0, 0], YES), (1.0, [.05, .12], YES),
                (.7, [.05, .13], OPEN), (.7, [.10, .13], OPEN), (.7, [.10, .20], OPEN), (.7, [.02, .30], OPEN), (.7, None, OPEN),
                (.7, [.1000001, .13], NO), (.7, [.12, .30], NO)):
            with self.subTest(cutoff=cutoff, interval=interval):
                self.assertEqual(exp.reading(cutoff, interval), want)

    def test_a_bad_number_gives_no_reading(self):
        for interval in ([.2, .1], [NAN, .1], [.1, INF], [.1], [.1, None], [True, True], 'ab', [-.1, .1], [.1, 1.1]):
            with self.subTest(interval=interval):
                self.refuses('interval', exp.reading, .7, interval)
        for cutoff in (NAN, INF, 0, 0.0, -.1, 1.01, True, False, '0.7'):
            with self.subTest(cutoff=cutoff):
                self.refuses('cut-off', exp.reading, cutoff, [.05, .1])

    def test_each_reading_leads_somewhere(self):
        self.assertEqual(list(exp.LEADS_TO), [NONE, YES, NO, OPEN])
        self.assertIn('LY-03 and LY-07', exp.LEADS_TO[YES])
        self.assertIn('slow layer', exp.LEADS_TO[NO])
        self.assertIn('G-04', exp.LEADS_TO[NO])
        for x in (NONE, OPEN):
            self.assertIn('stays as it is', exp.LEADS_TO[x])


class Share(fx.Offline):
    def test_the_mean_over_models_not_over_sentences(self):
        docs = np.array(['a', 'a', 'b', 'b'])
        whole = np.array([[1, 1, 1, 1], [1, 0, 0, 0]], bool)
        part = np.array([[0, 0, 0, 1], [1, 1, 1, 1]], bool)
        got = exp.share(part, whole, docs)
        self.assertEqual((got['value'], got['each_model'], got['sentences']), (.625, [.25, 1.0], 2.5))

    def test_whole_documents_and_the_same_draw_for_every_model(self):
        rng = np.random.default_rng(1)
        docs = rng.permutation(np.repeat([f'd{k}' for k in range(8)], [3, 9, 20, 4, 7, 12, 2, 30]))
        whole, part = rng.random((15, len(docs))) < .9, rng.random((15, len(docs))) < .3
        with mock.patch.object(exp, 'DRAWS', SMALL):
            got = exp.share(part, whole, docs)
        value, ends, each = plain_share(part, whole, docs)
        self.assertAlmostEqual(got['value'], value, places=12)
        np.testing.assert_allclose(got['interval'], ends, atol=1e-12)
        np.testing.assert_allclose(got['each_model'], each, atol=1e-12)
        self.assertEqual(got['finite_draws'], SMALL)

    def test_no_sentence_is_no_figure_and_not_zero(self):
        docs = np.array(['a', 'a', 'b', 'b'])
        nothing = exp.share(np.ones((2, 4), bool), np.array([[1, 1, 1, 1], [0, 0, 0, 0]], bool), docs)
        self.assertEqual((nothing['value'], nothing['interval'], nothing['each_model']), (None, None, [1.0, None]))
        self.assertEqual(nothing['finite_draws'], 0)
        one = exp.share(np.ones((1, 4), bool), np.array([[1, 1, 0, 0]], bool), docs)  # some draws hold document b alone
        self.assertEqual((one['value'], one['interval']), (1.0, None))
        self.assertTrue(0 < one['finite_draws'] < exp.DRAWS)

    def test_the_settings(self):
        self.assertEqual((exp.DRAWS, exp.PROMISE, exp.CARRIES), (2000, .10, .13))
        self.assertEqual(exp.SEED, 138001)


class Served(fx.Offline):
    def test_as_the_product_serves_it(self):
        rng, kit = np.random.default_rng(2), prod._kit((*KEPT, OWN))
        raw = {h: rng.dirichlet(np.ones(9 if h == 'role' else 2) * .4, size=200) for h in kit.HEADS}
        cal = {'temperatures': dict.fromkeys(kit.HEADS, 1.7), 'role_accept_tau': None, 'mark_thresholds': dict.fromkeys(kit.MARKS, .35)}
        for cutoff in (.55, None):
            cal['role_accept_tau'] = cutoff
            rows = kit.apply_calibration(cal, raw)
            said, shown = exp.served(np.stack([raw['role']] * 2), 1.7, cutoff)
            for m in (0, 1):
                self.assertEqual([CLASSES[k] for k in said[m]], [r['role']['label'] for r in rows])
                self.assertEqual(shown[m].tolist(), [r['role']['decision'] == 'accept' for r in rows])
            self.assertEqual(bool(shown.any()), cutoff is not None)
        yes = exp.says_yes(np.stack([raw['hedged']] * 2), 1.7, .35)
        self.assertEqual(yes[1].tolist(), [r['marks']['hedged']['positive'] for r in rows])

    def test_a_confidence_equal_to_the_cutoff_is_shown(self):
        p = np.full((1, 1, 9), .05)
        p[0, 0, 3] = .6
        top = float(mv122.mv89.apply_temperature(p[0], 1.0).max())
        self.assertTrue(exp.served(p, 1.0, top)[1][0, 0])
        self.assertFalse(exp.served(p, 1.0, np.nextafter(top, 1))[1][0, 0])


class TwoNumbers(Base):
    def test_those_of_the_production_checkpoint(self):
        for kw in ({}, {'decision': ADDED}, {'reverse': True}):
            w, at = self.world138(**kw)
            with self.subTest(kw=kw):
                labels = mv135.load_labels(w.at, set())
                with mock.patch.object(prod, 'calibrate', side_effect=AssertionError('calibrate')):
                    mine, nested = exp.two_numbers(at, labels)
                self.assertEqual([p.name for p in at.prod.out.iterdir()], ['freeze.json'])
                self.assertFalse(exp.same_as_production(at, mine))  # nothing to compare with yet
                theirs = prod.calibrate(at.prod)
                self.assertEqual(mine, {k: theirs[k] for k in ('temperatures', 'role_accept_tau', 'mark_thresholds')})
                self.assertEqual(nested, theirs['heads']['role']['nested_triage'])
                self.assertIsNotNone(mine['role_accept_tau'])
                self.assertTrue(exp.same_as_production(at, mine))

    def test_a_difference_is_refused(self):
        w, at = self.world138()
        good = prod.calibrate(at.prod)
        path = at.prod.out / 'calibration.json'
        up = lambda x: float(np.nextafter(x, 2))
        edits = [lambda c: c.update(role_accept_tau=up(c['role_accept_tau'])), lambda c: c.update(role_accept_tau=None),
                 lambda c: c['temperatures'].update(role=up(c['temperatures']['role'])), lambda c: c.pop('role_accept_tau'),
                 lambda c: c['temperatures'].pop('role'), lambda c: c['mark_thresholds'].update(hedged=.999)]
        for k, edit in enumerate(edits):
            cal = json.loads(json.dumps(good))
            edit(cal)
            path.write_text(json.dumps(cal))
            with self.subTest(k=k):
                self.refuses('calibration.json', self.evaluate, at)
                self.assertFalse((at.out / 'results.json').exists())
        path.write_text(json.dumps(good))
        self.assertTrue(self.evaluate(at)['calibration']['equal_to_the_production_checkpoint'])


class Evaluate(Base):
    def test_every_figure_against_a_plain_count(self):
        w, at = self.world138()
        before = {f: fx126.tree(f) for f in (w.at.out, at.prod.out, at.mv122, w.data.ood_dir, w.data.mv84_dir)}
        got = self.evaluate(at)
        self.assertEqual({f: fx126.tree(f) for f in before}, before)
        self.assertEqual(sorted(p.name for p in at.out.iterdir()), ['freeze.json', 'results.json'])
        self.assertEqual(json.loads((at.out / 'results.json').read_text()), got)

        rows, cal = w.tables['public'], got['calibration']
        docs = np.array([r['doc'] for r in rows])
        with np.load(w.at.out / 'score/predictions.npz') as held:
            new = {h: held[f'public__{h}'].reshape(15, len(rows), -1) for h in ('role', *KEPT, OWN)}
        with np.load(w.data.ood_dir / 'mv84_predictions.npz') as held:
            old = held['shared__role'].reshape(15, len(rows), 9)

        def codes(side):
            return np.array([CLASSES.index(r['role'][side]) if r['role'][side] in CLASSES else -1 for r in rows])
        a, b = codes('A'), codes('B')
        truth = np.where(a == b, a, -1)
        agreed, every = np.tile(truth >= 0, (15, 1)), np.ones((15, len(rows)), bool)
        both = np.tile((a >= 0) & (b >= 0), (15, 1))

        def serve(p, t, cut):
            q = np.stack([fxp.warmed(x, t) for x in p])
            return q.argmax(2), q.max(2) >= cut
        said, shown = serve(new['role'], cal['temperatures']['role'], cal['role_accept_tau'])
        wrong = said != truth

        def same(figure, part, whole, keep=slice(None)):
            value, ends, each = plain_share(part[:, keep], whole[:, keep], docs[keep])
            if math.isnan(value):
                self.assertIsNone(figure['value'])
                return
            self.assertAlmostEqual(figure['value'], value, places=12)
            self.assertAlmostEqual(figure['sentences'], whole[:, keep].sum() / 15, places=9)
            np.testing.assert_allclose(figure['each_model'], each, atol=1e-12)
            if np.isfinite(ends).all():
                np.testing.assert_allclose(figure['interval'], ends, atol=1e-12)
            else:
                self.assertIsNone(figure['interval'])
        self.assertTrue(shown.any() and not shown.all() and (wrong & shown & agreed).any())
        same(got['E'], wrong, shown & agreed)
        beside = got['beside']
        same(beside['shown_of_agreed'], shown, agreed)
        same(beside['shown_of_all'], shown, every)
        same(beside['wrong_without_a_cutoff'], wrong, agreed)
        stem = np.array([int(d[-2:]) < fx126.STEM_DOCS for d in docs])
        for name, keep in (('arxiv', stem), ('books', ~stem)):
            same(beside['by_source'][name]['E'], wrong, shown & agreed, keep)
            same(beside['by_source'][name]['shown_of_agreed'], shown, agreed, keep)
            same(beside['by_source'][name]['wrong_without_a_cutoff'], wrong, agreed, keep)
        self.assertEqual(list(beside['each_role']), CLASSES)
        for k, r in enumerate(CLASSES):
            same(beside['each_role'][r]['wrong_when_shown_as_it'], wrong, shown & agreed & (said == k))
            same(beside['each_role'][r]['wrong_when_agreed_as_it'], wrong, shown & agreed & (truth == k))
            same(beside['each_role'][r]['shown_when_agreed_as_it'], shown, agreed & (truth == k))
        readers = beside['each_reader_alone']
        self.assertEqual((readers['sentences'], readers['both_answered']), (len(rows), int(both[0].sum())))
        self.assertLess(readers['both_answered'], len(rows))
        for name, among in (('shown', shown & both), ('all', both)):
            same(readers[name]['model_against_gemma'], said != a, among)
            same(readers[name]['model_against_qwen'], said != b, among)
            same(readers[name]['gemma_against_qwen'], np.tile(a != b, (15, 1)), among)
        for m in (*KEPT, OWN):
            cells = [r['marks'][m] for r in rows]
            t = np.array([('no', 'yes').index(c['A']) if c['A'] == c['B'] and c['A'] in ('no', 'yes') else -1 for c in cells])
            yes = np.stack([fxp.warmed(x, cal['temperatures'][m])[:, 1] for x in new[m]]) >= cal['mark_thresholds'][m]
            figure = beside['each_mark'][m]
            same(figure['wrong_when_yes'], yes != t, np.tile(t >= 0, (15, 1)) & yes)
            same(figure['missed'], ~yes, np.tile(t == 1, (15, 1)))
            kappas = [d116._cohen_kappa(t[t >= 0], x[t >= 0].astype(int), 2) for x in yes]
            self.assertAlmostEqual(figure['kappa'], float(np.mean(kappas)), places=12)
        said, shown = serve(old, 1.5, .4)
        wrong = said != truth
        same(beside['old_model']['E'], wrong, shown & agreed)
        same(beside['old_model']['shown_of_agreed'], shown, agreed)
        self.assertEqual((beside['old_model']['temperature'], beside['old_model']['cutoff']), (1.5, .4))
        self.assertEqual(beside['private_nested'], prod.calibrate(at.prod)['heads']['role']['nested_triage'])

        self.assertEqual(got['reading'], exp.reading(cal['role_accept_tau'], got['E']['interval']))
        self.assertEqual(got['leads_to'], exp.LEADS_TO[got['reading']])
        self.assertEqual(got['read_by_the_reading'], ['calibration/role_accept_tau', 'E/interval'])
        self.assertFalse(cal['equal_to_the_production_checkpoint'])
        self.assertEqual((got['models'], got['population']), (15, {
            'sentences': len(rows), 'documents': 12, 'agreed_role': int((truth >= 0).sum())}))
        text = (at.out / 'results.json').read_text()
        self.assertFalse([s for s in ('disc-', 'pub-', 'locked-', 'kettle', 'meadow') if s in text])
        self.refuses('exists', self.evaluate, at)
        self.assertTrue(exp.verify_freeze(at, allow_step2=True)['ok'])

    def test_the_reading_takes_the_interval_and_not_the_value(self):
        _, at = self.world138()
        with mock.patch.object(exp, 'reading', return_value=OPEN) as read:
            got = self.evaluate(at)
        read.assert_called_once_with(got['calibration']['role_accept_tau'], got['E']['interval'])

    def test_each_reading_can_be_reached(self):
        for kw, want in (({'public': {'strength': 14.0}}, YES), ({'public': {'strength': 14.0, 'astray': .5}}, NO),
                         ({'wrong': True}, NONE), ({'public': {'strength': 14.0, 'flat': [(2, 1)]}}, OPEN)):
            _, at = self.world138(**kw)
            got = self.evaluate(at)
            with self.subTest(want=want):
                self.assertEqual((got['reading'], got['leads_to']), (want, exp.LEADS_TO[want]))
                if want in (NONE, OPEN):
                    self.assertEqual((got['E']['value'], got['E']['interval']), (None, None))
                self.assertIsNotNone(got['beside']['wrong_without_a_cutoff']['interval'])
                self.assertEqual(got['beside']['shown_of_agreed']['value'] == 0, want == NONE)

    def test_it_does_not_depend_on_how_mv135_ends(self):
        _, at = self.world138()
        plain = self.evaluate(at)
        self.assertTrue(plain['mv135']['checkpoint_follows'])
        for edit in (fxp.worse, fxp.harmed):
            _, at = self.world138(results=edit)
            got = self.evaluate(at)
            with self.subTest(edit=edit.__name__):
                self.assertEqual((got['E'], got['reading'], got['beside']), (plain['E'], plain['reading'], plain['beside']))
                self.assertFalse(got['mv135']['checkpoint_follows'])
                self.assertIn('no checkpoint follows', got['mv135']['said'])
                self.assertEqual(got['mv135']['readings']['leads_to'], 'planner_decides')

    def test_broken_predictions_stop_it(self):
        def edit(arrays):
            arrays['public__role'][1, 1, 4, 2] = NAN
        w, at = self.world138(merge=False)
        self.restate(w, predictions=edit)
        self.publish(w, at)
        with self.assertRaises((SystemExit, ValueError)):
            self.evaluate(at)
        self.assertFalse((at.out / 'results.json').exists())


class MayRun(Base):
    def test_ready(self):
        _, at = self.world138()
        got = exp.ready(at)
        self.assertEqual(set(got), {'freeze', 'mv135_freeze', 'own_record', 'isolation', 'labels', 'mv135_result'})
        self.assertTrue(all(x is True for x in got.values()), got)
        _, at = self.world138(record='', own=False)
        got = exp.ready(at)
        self.assertIn(fxp.RECORD, got.pop('mv135_result'))
        self.assertIn('own record', got.pop('own_record'))
        self.assertTrue(all(x is True for x in got.values()), got)
        self.assertEqual([p.name for p in at.out.iterdir()], ['freeze.json'])

    def test_no_result_of_mv135_on_main(self):
        _, at = self.world138(record='')
        self.stops(fxp.RECORD, at)

    def test_the_three_lines(self):
        w, at = self.world138()
        good = '# Results\n\n' + w.lines(w.at.out, fxp.FILES)
        for name in fxp.FILES:
            line = w.lines(w.at.out, [name])
            for bad in (good.replace(line, ''), good.replace(line, f'- {line}'), good + f'{"0" * 64}  {name}\n'):
                self.publish(w, at, bad)
                with self.subTest(name=name, bad=bad[-90:]):
                    self.stops(re.escape(name), at)

    def test_the_files_must_be_those_of_the_lines(self):
        w, at = self.world138()
        for name in fxp.FILES:
            path = w.at.out / name
            held = path.read_bytes()
            path.write_bytes(held + b' ')
            with self.subTest(name=name):
                self.stops(re.escape(name), at)
                path.unlink()
                self.stops(re.escape(name), at)
            path.write_bytes(held)

    def test_results_that_do_not_belong_together(self):
        for key, value, words in (('freeze_sha256', '0' * 64, 'another freeze'), ('predictions_sha256', '0' * 64, 'predictions'),
                                  ('labels', {'heads': ['role']}, 'other labels')):
            for name in ('results.json', 'score/score.json'):
                w, at = self.world138(merge=False)
                path = w.at.out / name
                path.write_text(json.dumps({**json.loads(path.read_text()), key: value}))
                self.publish(w, at)
                with self.subTest(key=key, name=name):
                    self.stops(words, at)
        for edit in (lambda r: r['readings'].update(role='no such reading'), lambda r: r.pop('readings'),
                     lambda r: r['role']['private'].update(difference_interval=[-.05, -.01]), lambda r: r.update(new_heads=None)):
            _, at = self.world138(results=edit)
            self.stops('reading', at)

    def test_labels_that_changed_on_main(self):
        w, at = self.world138()
        w.tables['public'][0]['role'] = fx.cell('role', CLASSES[5], CLASSES[6])
        w.write()
        self.publish(w, at)
        self.stops('other labels', at)

    def test_the_freezes_and_the_records_must_stand(self):
        w, at = self.world138(own=False)
        self.stops('own record', at)
        w, at = self.world138()
        w.merge(decision=w.decision, record=False)  # this row's record stands there, MV-135's differs
        self.stops('own record', at)
        self.assertIn('own record', exp.ready(at)['own_record'])
        w.merge(decision=w.decision)
        self.assertIs(exp.ready(at)['own_record'], True)
        (w.at.out / 'stray').write_text('x')
        self.stops('stray', at)
        (w.at.out / 'stray').unlink()
        (at.out / 'stray').write_text('x')
        self.refuses('stray', self.evaluate, at)
        (at.out / 'stray').unlink()
        held = w.at.record.read_bytes()
        w.at.record.write_bytes(held + b' ')
        self.stops('d159_mv135_retrain.json', at)
        w.at.record.write_bytes(held)
        with (at.mv122 / 'calibration.json').open('a') as fh:
            fh.write(' ')
        self.stops('calibration.json', at)

    def test_a_locked_document_stops_before_any_label(self):
        for place, doc in (('public', 'pub-03'), ('discovery', 'disc-04')):
            w, at = self.world138(merge=False)
            self.assertIn(doc, {r['doc'] for r in w.tables[place]})
            path = w.data.mv40_dir / 'freeze.json'
            held = json.loads(path.read_text())
            held['test']['order'][3]['section'][0] = doc
            path.write_text(json.dumps(held))
            for folder, freeze in ((w.at.out, lambda: mv135.freeze(w.at)), (at.prod.out, lambda: prod.freeze(at.prod)),
                                   (at.out, lambda: exp.freeze(at))):
                aside = folder.with_name(folder.name + '-aside')  # every freeze made again over the changed list
                folder.rename(aside)
                freeze()
                for p in aside.iterdir():
                    if p.name != 'freeze.json':
                        shutil.move(p, folder / p.name)
            self.publish(w, at)
            with self.subTest(place=place), mock.patch.object(mv135, 'load_labels', side_effect=AssertionError('labels read')):
                self.stops('test_half', at)
                self.assertIn('test_half', exp.ready(at)['isolation'])

    def test_a_public_document_the_models_were_trained_on(self):
        w, at = self.world138()
        with mock.patch.object(exp, '_public_docs', return_value={'pub-00', 'disc-04'}), \
                mock.patch.object(mv135, 'load_labels', side_effect=AssertionError('labels read')):
            self.stops('trained', at)


class Step1(Base):
    def test_freeze_reads_bytes_only_and_is_repeatable(self):
        _, at = self.world138(merge=False)
        files = [Path(p) for group in exp.upstream(at).values() for p in group.values()]
        self.assertFalse([p for p in files if not p.resolve().is_relative_to(self.tmp.resolve())])
        self.assertTrue({at.prod.out / 'freeze.json', at.prod.record, at.prod.mv135.record, at.mv122 / 'calibration.json'} <= set(files))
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
            self.assertTrue(exp.verify_freeze(at)['ok'])
        self.assertEqual([p.read_bytes() for p in mine], first)
        self.assertEqual([p.name for p in at.out.iterdir()], ['freeze.json'])
        held = json.loads(at.record.read_text())
        self.assertEqual((held['row'], held['step2_run'], held['predictions_read'], held['labels_read']), ('MV-138', False, False, False))
        (at.out / 'results.json').write_text('{}')
        self.refuses('refused', exp.freeze, at)
        self.refuses('strictly', exp.verify_freeze, at)

    def test_verify_refuses_every_changed_byte(self):
        _, at = self.world138(merge=False)
        for group, files in exp.upstream(at).items():
            for name, path in files.items():
                before = Path(path).read_bytes()
                Path(path).write_bytes(before + b' ')
                with self.subTest(file=f'{group}/{name}'):
                    self.refuses(re.escape(name), exp.verify_freeze, at)
                Path(path).write_bytes(before)
        with mock.patch.dict(exp.SPEC, figure_E='other'):
            self.refuses('figure_E', exp.verify_freeze, at)
        name = 'experiments/d166_role_cutoff_public.py'
        with mock.patch.object(exp.own, 'code_hashes', return_value={**exp.own.code_hashes(), name: '0' * 64}):
            self.refuses(re.escape(name), exp.verify_freeze, at)
        at.record.write_text(at.record.read_text().replace('"row": "MV-138"', '"row": "MV-139"'))
        self.refuses('record', exp.verify_freeze, at)

    def test_published_digests(self):
        _, at = self.world138(merge=False)
        strict = at._replace(prod=at.prod._replace(mv135=at.prod.mv135._replace(data=fxp.t126.Inputs(**{
            **at.prod.mv135.data.__dict__, 'expected_sha256': mv135.upstream_hashes(at.prod.mv135)}))))
        theirs = {n: mtm._sha256_file(p) for n, p in prod.upstream(at.prod)['mv135'].items()}
        mine = {n: mtm._sha256_file(p) for group in ('mv135_production', 'mv122') for n, p in exp.upstream(at)[group].items()}
        with mock.patch.dict(prod.MV135_SHA256, theirs):
            self.refuses('published', exp.upstream_hashes, strict)
            with mock.patch.dict(exp.PUBLISHED_SHA256, mine):
                self.assertTrue(exp.upstream_hashes(strict))
                for name in mine:
                    with mock.patch.dict(exp.PUBLISHED_SHA256, {name: '0' * 64}):
                        self.refuses(re.escape(name), exp.upstream_hashes, strict)
        self.assertEqual(exp.PUBLISHED_SHA256['d159_mv135_production.json'], mtm._sha256_file(prod.PRODUCTION.record))
        self.assertEqual(exp.PUBLISHED_SHA256['freeze.json'], json.loads(prod.PRODUCTION.record.read_text())['freeze_sha256'])
        self.assertIn(exp.PUBLISHED_SHA256['calibration.json'],
                      (REPO / 'docs/discovery/d119-mv122-production-checkpoint-results-r313.md').read_text())
        self.assertIs(exp.PRODUCTION.prod, prod.PRODUCTION)
        self.assertEqual(exp.PRODUCTION.out, Path('/work/embed-write/output/moves/mv138-r313'))

    def test_no_running_file_is_missing_from_the_pins(self):
        self.assertEqual(sorted(exp.own.code_hashes()), fx126.imported_files(REPO, 'experiments.d166_role_cutoff_public'))
        self.assertIn('experiments/d166_role_cutoff_public.py', exp.own.code_hashes())
        loaded = {'d': types.SimpleNamespace(__file__=str(REPO / 'experiments/runner.py'))}
        with mock.patch.object(exp.own, 'sys', types.SimpleNamespace(modules=loaded, prefix='/usr', exec_prefix='/usr')):
            self.refuses('experiments/runner.py', exp.own.check_modules)
        self.assertEqual((mv135.GATE, prod.own.GATE), ('d159_mv135_retrain', 'd159_mv135_production'))

    def test_what_can_be_detected(self):
        got = exp.detectable()
        half = got['expected_half_width']
        self.assertTrue(.015 < half < .03)
        self.assertAlmostEqual(got['usually_carries_over_below'], .13 - half * 2.8016 / 1.96, places=3)
        self.assertAlmostEqual(got['usually_does_not_carry_over_above'], .10 + half * 2.8016 / 1.96, places=3)

    def test_commands(self):
        commands = exp.step2_commands()
        self.assertEqual(list(commands), ['ready', 'verify_freeze', 'evaluate'])
        for name, text in commands.items():
            with self.subTest(name=name):
                subprocess.run(['bash', '-n', '-c', text], check=True)
                claims = re.findall(r' -c (\S+)', text)
                self.assertEqual(claims, ['cpu:1'])
                for cap in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
                    self.assertIn(f'{cap}=1 ', text)
                self.assertIn('-n "embed-write MV-138 ', text)
                self.assertIn('LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none ', text)
                self.assertIn(f'{mv122.GATE_PYTHON} -m experiments.d166_role_cutoff_public {name.replace("_", "-")}', text)
        self.assertTrue(commands['ready'].startswith('git fetch -q origin main && '))

    def test_the_command_line(self):
        def main(*argv):
            with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(exp.own, 'check_modules') as check:
                code = exp.main(list(argv))
            self.assertEqual(check.call_count, 2)
            return code
        for run in (exp.freeze, exp.verify_freeze, exp.ready, exp.evaluate):
            self.assertIs(inspect.signature(run).parameters['at'].default, exp.PRODUCTION)
        for name in ('freeze', 'verify-freeze', 'evaluate'):
            with mock.patch.object(exp, name.replace('-', '_'), return_value={'ok': True}) as run:
                self.assertEqual(main(name), 0)
            run.assert_called_once()
        with mock.patch.object(exp, 'verify_freeze', return_value={'ok': True}) as run:
            main('verify-freeze', '--allow-step2')
        run.assert_called_once_with(allow_step2=True)
        for got, code in (({'a': True}, 0), ({'a': True, 'b': 'not yet'}, 1)):
            with mock.patch.object(exp, 'ready', return_value=got):
                self.assertEqual(main('ready'), code)

    def test_the_tracked_files(self):
        names = ('experiments/d166_role_cutoff_public.py', 'tests/test_d166_role_cutoff_public.py',
                 'experiments/preregistration/d166_role_cutoff_public.json', 'docs/discovery/mv138-role-cutoff-public-r313.md')
        texts = {n: (REPO / n).read_text(encoding='utf-8') for n in names}
        for name, text in texts.items():
            self.assertFalse({x.strip() for x in text.splitlines()} & {ADDED, DROPPED}, name)
        held, doc = json.loads(texts[names[2]]), texts[names[3]]
        for text in (*exp.step2_commands().values(), held['freeze_sha256'], mtm._sha256_file(REPO / names[2]),
                     *exp.PUBLISHED_SHA256.values(), NONE, YES, NO, OPEN, '138001'):
            self.assertIn(text, doc)
        self.assertEqual(held['step2_commands'], exp.step2_commands())
        self.assertEqual(held['readings'], json.loads(json.dumps(exp.RULES)))


if __name__ == '__main__':
    unittest.main()
