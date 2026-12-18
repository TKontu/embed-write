"""Tests for MV-122 Step 1 (D-119): production checkpoint freeze, isolation, top-up gate, calibration, serve bundle.

Every fixture is synthetic. A deterministic fake engine stands in for PyTorch, so nothing is skipped in the gate's
Python; the real PyTorch path runs in Step 2.
"""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import d119_mv122_production_checkpoint as mod
from experiments import move_tagger_multi as mtm

OLD_MARKS = [
    'hedged', 'boosted', 'cites_source', 'quantified', 'evaluative', 'comparative_or_contrastive',
    'scope_or_limitation', 'causal_or_explanatory', 'signposting_or_metadiscourse',
]
OLD_HEADS = ['role', *OLD_MARKS]
N_DOCS, SENTS = 10, 18


class FakeEngine:
    """Memorizes unit targets; saves and loads them as JSON bytes; deterministic probabilities."""

    precision = '32-bit'
    card = 'NVIDIA GeForce RTX 3090'
    device = 'cpu'

    def __init__(self, plan, *, stall_seeds=(), drift=0.0):
        self.plan, self.stall_seeds, self.drift, self.fits = plan, set(stall_seeds), drift, []

    @staticmethod
    def _key(unit):
        return mtm._sha256_obj(unit['ids'])

    def fit(self, units, arm, heads, fold, seed, config):
        self.fits.append({'seed': seed, 'docs': {u['doc'] for u in units}, 'units': len(units)})
        net = {h: {self._key(u): u['targets'][arm][h].tolist() for u in units} for h in heads}
        loss = 50.0 if seed in self.stall_seeds else 0.001
        epochs = config['training']['epochs']
        return net, {'finite': True, 'losses': {h: [loss] * epochs for h in heads}, 'updates': len(units),
                     'peak_vram_mb': 11.0}

    def probabilities(self, net, units):
        out = {h: [] for h in self.plan.active_heads}
        for h in self.plan.active_heads:
            k = len(self.plan.head_classes[h])
            for u in units:
                target = np.asarray(net[h][self._key(u)], dtype=np.float64)
                out[h].append(0.9 * np.where(target.sum(1, keepdims=True) > 0, target, 1 / k) + 0.1 / k + self.drift)
        return out

    def save(self, net, path):
        Path(path).write_text(json.dumps(net, sort_keys=True), encoding='utf-8')

    def load(self, path):
        return json.loads(Path(path).read_text(encoding='utf-8'))

    def peak_vram_mb(self):
        return 12.5


def _jsonl(path, rows):
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')


def _mv84_config():
    marks = OLD_MARKS
    return {
        'encoder': {'kind': 'tiny', 'precision': 'fp32', 'vocab_size': 5000, 'hidden_size': 8, 'num_layers': 1,
                    'num_heads': 2},
        'input': {'max_tokens': 512, 'include_heading_and_para_marks': False},
        'heads': {'active': OLD_HEADS, 'skip_marks': [],
                  'loss_weights': {'role': 1.0, **{m: 1 / 9 for m in marks}}, 'mark_pos_weights': {'boosted': 10.0}},
        'top_up_in_train': False,
        'arms': ['shared'],
        'training': {'learning_rate': 5e-5, 'epochs': 24, 'warmup_share': 0.1, 'sections_per_update': 1,
                     'weight_decay': 0.01, 'betas': [0.9, 0.999], 'epsilon': 1e-8, 'clip_grad_norm': 1.0,
                     'dropout': 0.1, 'seeds': [84001, 84002, 84003], 'replacement_seeds': [84004, 84005, 84006]},
        'stall': {h: {'epoch_share': 0.5, 'threshold': 0.95, 'max_replacements': 3} for h in OLD_HEADS},
        'evaluation': {'role_other_is_miss': False, 'bars': {h: 0.6 for h in OLD_HEADS},
                       'margins': {h: 0.02 for h in OLD_HEADS}, 'min_train_floor': 0.6, 'bootstrap_draws': 10,
                       'bootstrap_seed': 1},
    }


def build_fixture(root: Path, *, test_doc_in_discovery=False) -> mod.Inputs:
    rng = np.random.default_rng(5)
    dirs = {n: root / n for n in ('mv84', 'mv89', 'mv40', 'mv33', 'model')}
    for d in dirs.values():
        d.mkdir(parents=True)
    mv84 = dirs['mv84']
    sections, table = [], []
    for d in range(N_DOCS):
        doc = f'disc-{d:02d}'
        sections.append({'doc': doc, 'section': 's0', 'area': 'synthetic', 'use': 'main', 'heading': None,
                         'paragraphs': [{'text': f'p{d}', 'frame': [f'kettle{d}x{i} timber lantern'
                                                                    for i in range(SENTS)]}]})
        for i in range(SENTS):
            role = mod.ROLE_CLASSES[(i + d) % 9]
            marks = {}
            for j, m in enumerate(OLD_MARKS):
                v = 'yes' if (i + d + j) % 4 == 0 else 'no'
                marks[m] = {'A': v, 'B': v, 'soft': float(v == 'yes')}
            table.append({'doc': doc, 'section': 's0', 'sentence': i, 'area': 'synthetic', 'use': 'main',
                          'counts': True, 'top_up': [], 'fold': d % 5,
                          'role': {'A': role, 'B': role, 'soft': {role: 1.0}}, 'marks': marks})
    _jsonl(mv84 / 'sections_compat.jsonl', sections)
    _jsonl(mv84 / 'table_compat.jsonl', table)
    (mv84 / 'report_compat.json').write_text(json.dumps({'roles': list(mod.ROLE_CLASSES), 'marks': OLD_MARKS}))
    (mv84 / 'config.json').write_text(json.dumps(_mv84_config()))
    files = {'table': mv84 / 'table_compat.jsonl', 'sections': mv84 / 'sections_compat.jsonl',
             'report': mv84 / 'report_compat.json', 'config': mv84 / 'config.json'}
    plan = mtm.build_plan(files)
    mtm._atomic_json(mv84 / 'plan.json', plan.snapshot)
    arrays = {}
    for h in OLD_HEADS:
        classes = plan.head_classes[h]
        y = np.array([classes.index(t) for t in plan.truth[h]])
        z = rng.normal(0, 2.2, size=(3, len(y), len(classes)))
        z[:, np.arange(len(y)), y] += 4.0
        z *= 1.8  # overconfident
        p = np.exp(z - z.max(-1, keepdims=True))
        arrays[f'shared__{h}'] = p / p.sum(-1, keepdims=True)
    np.savez(mv84 / 'predictions.npz', **arrays)
    (mv84 / 'predictions.json').write_text(json.dumps({
        'complete': True, 'plan_sha256': mtm._sha256_file(mv84 / 'plan.json'),
        'predictions_sha256': mtm._sha256_file(mv84 / 'predictions.npz')}))
    for name in ('freeze.json', 'results.json', 'slice_map.json'):
        (mv84 / name).write_text('{}')
    for name in mod.MV89_FILES:
        (dirs['mv89'] / name).write_text('{}')
    test_docs = [f'locked-{i:02d}' for i in range(mod.EXPECTED_TEST_HALF_DOCS)]
    if test_doc_in_discovery:
        test_docs[3] = 'disc-04'
    (dirs['mv40'] / 'freeze.json').write_text(json.dumps(
        {'test': {'order': [{'section': [d, 'x'], 'start': 0, 'end': 5} for d in test_docs]}}))
    (dirs['mv33'] / 'freeze.json').write_text(json.dumps({'sections': [{'key': ['gold-1', 'x']}]}))
    for name in mod.MODEL_FILES:
        blob = root / f'blob-{name}'
        blob.write_bytes(b'\x00not json' + name.encode())
        os.symlink(blob, dirs['model'] / name)
    return mod.Inputs(mv84_dir=mv84, mv89_dir=dirs['mv89'], mv40_dir=dirs['mv40'], mv33_dir=dirs['mv33'],
                      model_dir=dirs['model'], expected_sha256=None,
                      mv33_freeze_sha256=mtm._sha256_file(dirs['mv33'] / 'freeze.json'), expected_docs=N_DOCS)


def build_topup(root: Path, *, verdict='topup_gate_passed', i9=0, tamper=False, doc='public-1', mark=None,
                source='arxiv_cc_by'):
    d = root / 'topup'
    d.mkdir(exist_ok=True)
    marks = mark or {'epistemic_certainty': 'yes'}
    _jsonl(d / 'topup_dataset.jsonl', [{
        'doc': doc, 'section': 'a', 'area': 'public', 'source': source, 'heading': None,
        'paragraphs': [{'text': 'x', 'frame': ['meadow harbor one', 'meadow harbor two']}],
        'labels': [{'sentence': 1, 'role': 'define_or_classify', 'marks': marks}]}])
    (d / 'results.json').write_text(json.dumps({
        'topup_gate_verdict': verdict, 'i9_violations': i9,
        'topup_dataset_sha256': '0' * 64 if tamper else mtm._sha256_file(d / 'topup_dataset.jsonl')}))
    return d


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out, self.record = self.root / 'out', self.root / 'record.json'

    def frozen(self, **kw):
        inputs = build_fixture(self.root / 'in', **kw)
        mod.freeze(inputs, out=self.out, record_path=self.record)
        return inputs

    def trained(self, inputs, *, engine=None, **kw):
        engines = []

        def factory(plan, device=None):
            engines.append(FakeEngine(plan, **(engine or {})))
            return engines[-1]
        summary = mod.train(inputs, out=self.out, record_path=self.record, engine_factory=factory, **kw)
        return summary, engines[0]


class Step1Freeze(Base):
    def test_freeze_is_blind_and_writes_one_file(self):
        inputs = build_fixture(self.root / 'in')
        for d in (inputs.mv84_dir, inputs.mv89_dir, inputs.mv40_dir):
            for p in d.iterdir():
                p.write_bytes(b'\xff\x00 unparseable ' + p.name.encode())
        real = mtm._load_json

        def guarded(path, name):
            self.assertIn(Path(path), (self.out / 'freeze.json', self.record))
            return real(path, name)
        with mock.patch.object(np, 'load', side_effect=AssertionError('np.load')), \
                mock.patch.object(mtm, '_load_json', guarded), \
                mock.patch.object(mtm, 'build_plan', side_effect=AssertionError('plan')):
            mod.freeze(inputs, out=self.out, record_path=self.record)
            got = mod.verify_freeze(inputs, out=self.out, record_path=self.record)
        self.assertTrue(got['ok'])
        self.assertEqual(got['files'], ['freeze.json'])
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ['freeze.json'])
        # MV-33 is checked by its pinned digest in Step 2, and is not among Step 1's hashed inputs.
        self.assertEqual(set(json.loads(self.record.read_text())['upstream_sha256']),
                         {'mv84', 'mv89', 'mv40', 'modernbert_large'})

    def test_verify_refuses_bool_extra_file_and_changed_upstream(self):
        inputs = self.frozen()
        held = json.loads((self.out / 'freeze.json').read_text())
        for key, bad in (('gpu_fits_run', False), ('requests_sent', False), ('cloud_spend_usd', False),
                         ('cloud_spend_usd', 0), ('step2_run', 0), ('np_load_called', 0)):
            with self.subTest(key=key, bad=bad):
                body = {**held, key: bad}
                mtm._atomic_json(self.out / 'freeze.json', body)
                mtm._atomic_json(self.record, {'status': 'frozen', 'freeze_sha256':
                                               mtm._sha256_file(self.out / 'freeze.json'), **body})
                with self.assertRaisesRegex(SystemExit, key):
                    mod.verify_freeze(inputs, out=self.out, record_path=self.record)
        body = copy.deepcopy(held)
        body['schema']['marks'].append('scope_or_limitation')
        mtm._atomic_json(self.out / 'freeze.json', body)
        with self.assertRaises(SystemExit):
            mod.verify_freeze(inputs, out=self.out, record_path=None)
        mtm._atomic_json(self.out / 'freeze.json', held)
        (self.out / 'stray.txt').write_text('x')
        with self.assertRaisesRegex(SystemExit, 'strictly'):
            mod.verify_freeze(inputs, out=self.out, record_path=None)
        (self.out / 'stray.txt').unlink()
        (inputs.mv84_dir / 'predictions.npz').write_bytes(b'changed')
        with self.assertRaisesRegex(SystemExit, 'predictions.npz'):
            mod.verify_freeze(inputs, out=self.out, record_path=None)

    def test_schema_is_option_i(self):
        mod.validate_schema(mod.ROLES, mod.MARKS)
        self.assertEqual((len(mod.ROLES), len(mod.MARKS)), (8, 8))
        self.assertEqual(mod.HEADS.index('epistemic_certainty'), 2)
        for roles, marks in ((mod.ROLES, (*mod.MARKS, 'scope_or_limitation')),
                             (mod.ROLES, ('scope_or_limitation', *mod.MARKS[1:])),
                             (mod.ROLES, mod.MARKS[:-1]), (mod.ROLES[:-1], mod.MARKS),
                             (mod.ROLES, ('hedged', 'boosted', *mod.MARKS[2:]))):
            with self.assertRaises(SystemExit):
                mod.validate_schema(roles, marks)


class Isolation(Base):
    def test_test_half_overlap_refused_before_any_text_is_read(self):
        inputs = self.frozen(test_doc_in_discovery=True)
        with mock.patch.object(mtm, '_read_sections', side_effect=AssertionError('text read')):
            for call in (lambda: self.trained(inputs),
                         lambda: mod.calibrate(inputs, out=self.out, record_path=self.record),
                         lambda: mod.export_bundle(inputs, out=self.out, record_path=self.record),
                         lambda: mod.verify_bundle(inputs, out=self.out, record_path=self.record)):
                with self.assertRaisesRegex(SystemExit, 'test_half'):
                    call()
        self.assertEqual([p.name for p in self.out.iterdir()], ['freeze.json'])

    def test_mv33_overlap_and_wrong_counts_refused(self):
        inputs = self.frozen()
        with self.assertRaisesRegex(SystemExit, 'mv33'):
            mod.assert_isolation({'gold-1'}, {'t'}, {'gold-1'})
        (inputs.mv33_dir / 'freeze.json').write_text(json.dumps({'sections': [{'key': ['other', 'x']}]}))
        with self.assertRaisesRegex(SystemExit, 'mv33'):
            mod.load_isolation(inputs)


class TopUp(Base):
    def test_gate_refusals(self):
        blocked = {'locked-01', 'disc-01', 'gold-1'}
        cases = [dict(verdict='topup_gate_failed'), dict(verdict=None), dict(i9=1), dict(i9=False), dict(tamper=True),
                 dict(doc='locked-01'), dict(mark={'scope_or_limitation': 'yes'}), dict(source='private')]
        for kw in cases:
            with self.subTest(kw=kw), self.assertRaises(SystemExit):
                mod.load_topup(build_topup(self.root, **kw), blocked)
        with self.assertRaises(SystemExit):
            mod.load_topup(self.root / 'absent', blocked)
        self.assertEqual(mod.load_topup(build_topup(self.root), blocked)['sentences'], 1)

    def test_discovery_only_by_default_and_optional_topup(self):
        inputs = self.frozen()
        summary, engine = self.trained(inputs)
        self.assertIsNone(summary['topup'])
        self.assertEqual(engine.fits[0]['docs'], {f'disc-{d:02d}' for d in range(N_DOCS)})
        out2 = self.root / 'out2'
        mod.freeze(inputs, out=out2, record_path=None)
        engines = []
        got = mod.train(inputs, out=out2, record_path=None, topup_dir=build_topup(self.root),
                        engine_factory=lambda plan, device=None: engines.append(FakeEngine(plan)) or engines[-1])
        self.assertEqual(got['topup']['sentences'], 1)
        self.assertIn('public-1', engines[0].fits[0]['docs'])


class TrainCalibrateServe(Base):
    def test_train_replaces_stalled_seed_then_gives_up(self):
        inputs = self.frozen()
        summary, engine = self.trained(inputs, engine={'stall_seeds': [mod.SEEDS[0]]})
        self.assertEqual([f['seed'] for f in engine.fits], list(mod.SEEDS[:2]))
        self.assertEqual(summary['seed'], mod.SEEDS[1])
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.trained(inputs)
        out2 = self.root / 'out2'
        mod.freeze(inputs, out=out2, record_path=None)
        with self.assertRaisesRegex(SystemExit, 'stalled'):
            mod.train(inputs, out=out2, record_path=None,
                      engine_factory=lambda plan, device=None: FakeEngine(plan, stall_seeds=mod.SEEDS))

    def test_calibration_uses_mv84_oof_and_alias(self):
        inputs = self.frozen()
        cal = mod.calibrate(inputs, out=self.out, record_path=self.record)
        self.assertEqual(list(cal['temperatures']), list(mod.HEADS))
        self.assertTrue(all(t > 1.0 for t in cal['temperatures'].values()), cal['temperatures'])
        self.assertLess(cal['heads']['role']['delta_nll'], 0)
        self.assertEqual(list(cal['mark_thresholds']), list(mod.MARKS))
        self.assertTrue(all(0 < t < 1 for t in cal['mark_thresholds'].values()))
        self.assertEqual(cal['heads']['epistemic_certainty']['source_head'], 'boosted')
        self.assertEqual(cal['heads']['role']['n_predictions'], 3 * N_DOCS * SENTS)
        self.assertNotIn('disc-', json.dumps(cal))

    def run_all(self, **verify):
        inputs = self.frozen()
        self.trained(inputs)
        mod.calibrate(inputs, out=self.out, record_path=self.record)
        exported = mod.export_bundle(inputs, out=self.out, record_path=self.record)
        result = mod.verify_bundle(
            inputs, out=self.out, record_path=self.record,
            engine_factory=lambda shim, bundle, device=None: FakeEngine(shim, **verify))
        return inputs, exported, result

    def test_bundle_round_trip(self):
        _, exported, result = self.run_all()
        bundle = self.out / 'bundle'
        self.assertEqual({p.name for p in bundle.iterdir()},
                         {'model.safetensors', 'calibration.json', 'bundle_manifest.json'})
        self.assertLessEqual(result['metrics']['parity_max_abs_diff'], 1e-6)
        self.assertEqual(result['metrics']['reload_max_abs_diff'], 0.0)
        self.assertEqual(result['metrics']['peak_vram_mb'], 12.5)
        self.assertEqual(result['verdicts']['serve_verdict'], 'serve_ready')
        self.assertNotIn('disc-', (bundle / 'bundle_manifest.json').read_text())
        manifest, cal = mod.load_bundle(bundle)
        self.assertEqual(manifest['bundle_sha256'], exported['bundle_sha256'])
        raw = {'role': np.array([[0.92] + [0.01] * 8, [0.2] + [0.1] * 8]),
               **{m: np.array([[0.02, 0.98], [0.98, 0.02]]) for m in mod.MARKS}}
        cal = {**cal, 'temperatures': dict.fromkeys(mod.HEADS, 1.0), 'role_accept_tau': 0.5}
        rows = mod.apply_calibration(cal, raw)
        self.assertEqual([r['role']['decision'] for r in rows], ['accept', 'abstain'])
        self.assertTrue(rows[0]['marks']['hedged']['positive'])
        self.assertFalse(rows[1]['marks']['hedged']['positive'])
        self.assertEqual(mod.apply_calibration({**cal, 'role_accept_tau': None}, raw)[0]['role']['decision'],
                         'abstain')

    def test_bundle_drift_and_tampering(self):
        _, _, result = self.run_all(drift=1e-4)
        self.assertEqual(result['verdicts']['serve_verdict'], 'serve_not_ready')
        self.assertEqual(result['verdicts']['production_bundle_verdict'], 'production_bundle_not_ready')
        bundle = self.out / 'bundle'
        (bundle / 'extra').write_text('x')
        with self.assertRaisesRegex(SystemExit, 'file set'):
            mod.load_bundle(bundle)
        (bundle / 'extra').unlink()
        with (bundle / 'model.safetensors').open('a') as fh:
            fh.write(' ')
        with self.assertRaisesRegex(SystemExit, 'model.safetensors'):
            mod.load_bundle(bundle)


class Verdicts(unittest.TestCase):
    GOOD = {
        'test_half_docs_overlap': 0, 'mv33_docs_overlap': 0, 'i9_violations': 0, 'discovery_docs': 24,
        'test_half_docs_checked': 29, 'train_finite': True, 'stalled_heads': 0, 'min_train_agreement': 0.99,
        'role_delta_nll': -0.04, 'max_mark_delta_nll': -0.001, 'parity_max_abs_diff': 1e-8,
        'reload_max_abs_diff': 0.0, 'latency_p95_ms': 40.0, 'peak_vram_mb': 2000.0,
        'card': 'NVIDIA GeForce RTX 3090',
    }

    def test_good_mixed_and_boundaries(self):
        v = mod.evaluate_verdicts(self.GOOD)
        self.assertEqual(v, {'isolation_verdict': 'isolated', 'training_verdict': 'trained_ok',
                             'calibration_verdict': 'calibration_improves', 'serve_verdict': 'serve_ready',
                             'production_bundle_verdict': 'production_bundle_ready'})
        mixed = mod.evaluate_verdicts({**self.GOOD, 'max_mark_delta_nll': 0.01})
        self.assertEqual(mixed['calibration_verdict'], 'calibration_neutral_or_mixed')
        self.assertEqual(mixed['production_bundle_verdict'], 'production_bundle_ready')
        edge = {**self.GOOD, 'latency_p95_ms': 100.0, 'parity_max_abs_diff': 1e-6}
        self.assertEqual(mod.evaluate_verdicts(edge)['serve_verdict'], 'serve_ready')

    def test_every_metric_fails_closed(self):
        for key in self.GOOD:
            for bad in (None, float('nan'), math.inf, 'x', 0 if key == 'train_finite' else False):
                with self.subTest(key=key, bad=bad):
                    v = mod.evaluate_verdicts({**self.GOOD, key: bad})
                    self.assertEqual(v['production_bundle_verdict'], 'production_bundle_not_ready')
            missing = {k: x for k, x in self.GOOD.items() if k != key}
            self.assertEqual(mod.evaluate_verdicts(missing)['production_bundle_verdict'],
                             'production_bundle_not_ready')


if __name__ == '__main__':
    unittest.main()
