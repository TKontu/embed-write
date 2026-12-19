"""Tests for MV-126 Step 1: the paired comparison of MV-84's recipe with and without OOD-05's role rows.

Every fixture is synthetic. A deterministic fake engine stands in for PyTorch, so nothing is skipped in the gate's
Python; the real training path runs in Step 2.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock
import venv

import numpy as np

from experiments import d116_public_ood_eval as d116
from experiments import d119_mv122_production_checkpoint as mv122
from experiments import d119_mv126_topup_effect as mod
from experiments import move_tagger_multi as mtm
from tests import test_d119_mv122_production_checkpoint as fx

# The claim syntax of /work/gpuqueue/gpuqueue/core.py (CLAIM_RE), copied because a fresh checkout has no gpuqueue.
CLAIM_RE = re.compile(r'^(?P<name>[a-z0-9._-]+)(?:#(?P<dev>\d+))?(?:=(?P<key>[A-Za-z0-9._:/@+-]+))?'
                      r'(?::(?P<amt>\d+(?:\.\d+)?)(?P<unit>GB|gb|G)?)?$')
PUBLIC_DOCS, STEM_DOCS, SECTION_SENTS = 12, 8, 10
STRETCHES = {'s0': (0, 8), 's1': (2, 10)}  # evaluated sentences; s2 holds none
TOPUP_SECTIONS = [*((d, 's1') for d in range(6)), *((d, 's2') for d in range(3, 9))]
N_CLEAN = (PUBLIC_DOCS * 2 - 6) * 8


class FakeEngine:
    """Predictions depend on the unit's tokens and a little on the seed; weights are a small JSON file."""

    precision, card, device = 'bfloat16 autocast', 'NVIDIA GeForce RTX 3090', 'cpu'

    def __init__(self, plan, *, stall_seeds=(), crash_seed=None, agree=True):
        self.plan, self.stall_seeds, self.crash_seed, self.agree = plan, set(stall_seeds), crash_seed, agree
        self.fits = []

    def fit(self, units, arm, heads, fold, seed, config):
        if seed == self.crash_seed:
            raise RuntimeError('card fell off the bus')
        self.fits.append({'fold': fold, 'seed': seed, 'docs': [u['doc'] for u in units]})
        loss = 50.0 if seed in self.stall_seeds else 0.001
        epochs = config['training']['epochs']
        return {'seed': seed}, {'finite': True, 'losses': {h: [loss] * epochs for h in heads},
                                'updates': len(units) * epochs, 'peak_vram_mb': 11.0}

    def probabilities(self, net, units):
        out = {h: [] for h in self.plan.active_heads}
        for h in out:
            k = len(self.plan.head_classes[h])
            for u in units:
                z = 2.0 * self.draw(u, h, k) + 0.4 * self.draw(u, h, k, net['seed'])
                if self.agree and 'targets' in u:
                    z = z + 9.0 * u['targets']['shared'][h]
                p = np.exp(z)
                out[h].append(p / p.sum(axis=1, keepdims=True))
        return out

    @staticmethod
    def draw(unit, *key):
        digest = hashlib.sha256(repr((unit['ids'], key)).encode()).digest()
        return np.random.default_rng(int.from_bytes(digest[:8], 'little')).normal(size=(len(unit['marks']), key[1]))

    def save(self, net, path):
        Path(path).write_text(json.dumps(net), encoding='utf-8')

    def load(self, path):
        return json.loads(Path(path).read_text(encoding='utf-8'))


def imported_files(repo, module, python=sys.executable):
    """The files of ``repo`` that a fresh Python in ``repo`` has loaded once it imported ``module``.

    The files of an installed environment do not count: what lies below the prefix of that Python, when the prefix is a
    folder inside ``repo``, and what lies in a ``site-packages`` or ``dist-packages`` folder of any other environment."""
    probe = ('import importlib, sys; from pathlib import Path\n'
             'repo = Path.cwd().resolve()\n'
             'importlib.import_module(sys.argv[1])\n'
             'fs = {Path(x.__file__).resolve() for x in list(sys.modules.values()) if getattr(x, "__file__", None)}\n'
             'envs = {Path(p).resolve() for p in (sys.prefix, sys.exec_prefix)}\n'
             'envs = {e for e in envs if repo in e.parents}\n'
             'own = {f.relative_to(repo) for f in fs if f.is_relative_to(repo) and not envs & set(f.parents)}\n'
             'own = {f for f in own if not {"site-packages", "dist-packages"} & set(f.parts)}\n'
             'print("\\n".join(sorted(map(str, own))))')
    done = subprocess.run([python, '-c', probe, module], cwd=repo, capture_output=True, text=True, check=True)
    return done.stdout.split()


def public_sections():
    return [{'doc': f'pub-{d:02d}', 'section': s, 'domain': 'arxiv_cs' if d < STEM_DOCS else 'gutenberg_social_treatises',
             'super_domain': 'stem_arxiv' if d < STEM_DOCS else 'gutenberg_prose', 'source': 'synthetic',
             'heading': None, 'paragraphs': [
                 {'text': f'{d}{s}{p}', 'frame': [f'meadow{d}{s} harbor{p}x{i} willow' for i in range(5)]}
                 for p in range(2)]}
            for d in range(PUBLIC_DOCS) for s in ('s0', 's1', 's2')]


def topup_dataset(sections, *, mark=None, role='define_or_classify', doc=None, keys=TOPUP_SECTIONS):
    by_key = {(s['doc'], s['section']): s for s in sections}
    rows = []
    for d, s in keys:
        sec = by_key[(f'pub-{d:02d}', s)]
        rows.append({'doc': doc or sec['doc'], 'section': s, 'area': sec['domain'], 'source': 'arxiv_cc_by',
                     'heading': None, 'paragraphs': sec['paragraphs'],
                     'labels': [{'sentence': 0, 'role': role, 'marks': {} if mark is None else mark},
                                {'sentence': 1, 'role': mod.ROLES[d % 8], 'marks': {}}]})
    return rows


def write_topup(folder, rows):
    folder.mkdir(exist_ok=True)
    fx._jsonl(folder / 'topup_dataset.jsonl', rows)
    (folder / 'results.json').write_text(json.dumps({
        'topup_gate_verdict': 'topup_gate_passed', 'i9_violations': 0,
        'topup_dataset_sha256': mtm._sha256_file(folder / 'topup_dataset.jsonl')}))


def build_fixture(root: Path, **kw) -> mod.Inputs:
    private = fx.build_fixture(root / 'private', **kw)
    mv84, ood = private.mv84_dir, root / 'ood01'
    plan = mtm.build_plan({'table': mv84 / 'table_compat.jsonl', 'sections': mv84 / 'sections_compat.jsonl',
                           'report': mv84 / 'report_compat.json', 'config': mv84 / 'config.json'})
    with np.load(mv84 / 'predictions.npz') as held:
        heads = {}
        for h in plan.active_heads:
            guess = held[f'shared__{h}'].mean(axis=0).argmax(1)
            truth = np.array([plan.head_classes[h].index(t) for t in plan.truth[h]])
            heads[h] = {'arms': {'shared': {'figure': d116._cohen_kappa(truth, guess, len(plan.head_classes[h]))}}}
    (mv84 / 'results.json').write_text(json.dumps({'heads': heads}))
    engine = FakeEngine(plan)
    (mv84 / 'fold-0').mkdir()
    engine.save({'seed': 84001}, mv84 / 'fold-0' / 'shared-s84001.safetensors')

    ood.mkdir()
    sections = public_sections()
    fx._jsonl(ood / 'sections.jsonl', sections)
    stretches = [{'doc': s['doc'], 'section': s['section'], 'start': STRETCHES[s['section']][0],
                  'end': STRETCHES[s['section']][1]} for s in sections if s['section'] in STRETCHES]
    (ood / 'eval_plan.json').write_text(json.dumps({'stretches': stretches}))
    units, index, keys = mod.public_units(ood, plan.config, None)
    arrays = {f'shared__{h}': np.stack([np.stack([
        np.concatenate(engine.probabilities({'seed': seed + 10 * f}, units)[h])[index] for seed in (84001, 84002, 84003)])
        for f in range(5)]) for h in plan.active_heads}
    np.savez(ood / 'mv84_predictions.npz', **arrays)
    rng = np.random.default_rng(3)
    by_key = {(s['doc'], s['section']): s for s in sections}
    mean = {h: arrays[f'shared__{h}'].mean(axis=(0, 1)) for h in plan.active_heads}
    rows = []
    for n, (doc, section, i) in enumerate(keys):
        role = None if n % 4 == 3 else d116.ROLE_CLASSES[
            int(mean['role'][n].argmax()) if rng.random() < 0.7 else int(rng.integers(9))]
        marks = {}
        for m in d116.D112_V3_MARKS:
            marks[m] = ('yes' if mean[m][n, 1] >= 0.5 else 'no') if rng.random() < 0.8 else 'no'
        rows.append({'doc': doc, 'section': section, 'index': i, 'domain': by_key[(doc, section)]['domain'],
                     'super_domain': by_key[(doc, section)]['super_domain'],
                     'role': {'A': role or 'other', 'B': role or 'define_or_classify'}, 'agreed_role': role,
                     'marks': {m: {'A': v, 'B': v} for m, v in marks.items()}, 'agreed_marks': marks,
                     'teacher_complete': True})
    fx._jsonl(ood / 'table_compat.jsonl', rows)
    agreed = [n for n, r in enumerate(rows) if r['agreed_role']]
    truth = np.array([d116.ROLE_CLASSES.index(rows[n]['agreed_role']) for n in agreed])
    (ood / 'results.json').write_text(json.dumps({'mv84_zero_shot': {
        'overall_role_kappa': d116._cohen_kappa(truth, mean['role'][agreed].argmax(1), 9),
        'marks': {m: {'kappa_050': d116._cohen_kappa(
            np.array([int(r['agreed_marks'][m] == 'yes') for r in rows]), (mean[m][:, 1] >= 0.5).astype(int), 2)}
            for m in d116.D112_V3_MARKS}}}))
    write_topup(root / 'topup', topup_dataset(sections))
    return mod.Inputs(mv84_dir=mv84, topup_dir=root / 'topup', ood_dir=ood, mv40_dir=private.mv40_dir,
                      mv33_dir=private.mv33_dir, model_dir=private.model_dir, expected_sha256=None,
                      mv33_freeze_sha256=private.mv33_freeze_sha256, expected_docs=fx.N_DOCS)


def tree(folder: Path) -> dict:
    return {str(p.relative_to(folder)): mtm._sha256_file(p) for p in sorted(folder.rglob('*')) if p.is_file()}


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out, self.record = self.root / 'out', self.root / 'record.json'
        self.engines, self.probes = [], []

    def frozen(self, **kw) -> mod.Inputs:
        inputs = build_fixture(self.root / 'in', **kw)
        mod.freeze(inputs, out=self.out, record_path=self.record)
        return inputs

    def fit(self, inputs, fold, **engine):
        def factory(plan, device=None):
            self.engines.append(FakeEngine(plan, **engine))
            return self.engines[-1]
        return mod.fit(fold, inputs, out=self.out, record_path=self.record, engine_factory=factory,
                       loss_probe=lambda: self.probes.append(fold) or {'loss': 0.0, 'gradient': 0.0})

    def score(self, inputs, **engine):
        return mod.score(inputs, out=self.out, record_path=self.record,
                         engine_factory=lambda plan, device=None: FakeEngine(plan, **engine))

    def verify(self, inputs, **kw):
        return mod.verify_freeze(inputs, out=self.out, record_path=self.record, **kw)


class Step1Freeze(Base):
    def test_freeze_parses_no_upstream_file_and_writes_one_file(self):
        inputs = build_fixture(self.root / 'in')
        for label, folder, names in mod.upstream_groups(inputs):
            for name in names:
                (folder / name).write_bytes(b'\xff\x00 unparseable ' + name.encode())
        mine = (self.out / 'freeze.json', self.record)
        real = mtm._load_json

        def guarded(path, name):
            self.assertIn(Path(path), mine)
            return real(path, name)
        with mock.patch.object(np, 'load', side_effect=AssertionError('np.load')), \
                mock.patch.object(mtm, '_load_json', guarded), \
                mock.patch.object(d116, '_read_jsonl', side_effect=AssertionError('jsonl')), \
                mock.patch.object(mv122, 'load_topup', side_effect=AssertionError('top-up')), \
                mock.patch.object(mv122, 'load_isolation', side_effect=AssertionError('ids')), \
                mock.patch.object(mtm, 'build_plan', side_effect=AssertionError('plan')):
            mod.freeze(inputs, out=self.out, record_path=self.record)
            got = self.verify(inputs)
        self.assertTrue(got['ok'])
        self.assertEqual(got['files'], ['freeze.json'])
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ['freeze.json'])
        held = json.loads(self.record.read_text())
        for key, want in mod.STEP1_COUNTERS.items():
            self.assertIs(type(held[key]), type(want))
            self.assertEqual(held[key], want)

    def test_verify_refuses_every_change(self):
        inputs = self.frozen()
        good = (self.out / 'freeze.json').read_bytes()
        code = mod.code_hashes()
        changed = {**code, 'experiments/move_tagger_multi.py': '0' * 64}
        with mock.patch.object(mod, 'code_hashes', return_value=changed), \
                self.assertRaisesRegex(SystemExit, 'experiments/move_tagger_multi.py'):
            self.verify(inputs)
        for label, folder, names in mod.upstream_groups(inputs):
            for name in names:
                path = Path(folder / name).resolve()
                before = path.read_bytes()
                path.write_bytes(before + b' ')
                with self.subTest(upstream=f'{label}/{name}'), self.assertRaisesRegex(SystemExit, re.escape(name)):
                    self.verify(inputs)
                path.write_bytes(before)
        for extra in ('stray.txt', 'results.json', 'fold-0'):
            (self.out / extra).write_text('x')
            with self.subTest(extra=extra), self.assertRaisesRegex(SystemExit, 'strictly'):
                self.verify(inputs)
            (self.out / extra).unlink()
        (self.out / 'stray.txt').write_text('x')
        with self.assertRaisesRegex(SystemExit, 'stray.txt'):
            self.verify(inputs, allow_step2=True)
        (self.out / 'stray.txt').unlink()
        record = json.loads(self.record.read_text())
        for edit in ({'margin': 0.05}, {'gpu_fits_run': False}, {'status': 'run'}):
            mtm._atomic_json(self.record, {**record, **edit})
            with self.subTest(edit=edit), self.assertRaisesRegex(SystemExit, 'record'):
                self.verify(inputs)
        mtm._atomic_json(self.record, record)
        for key, bad in (('gpu_fits_run', False), ('cloud_spend_usd', 0), ('np_load_called', 0)):
            mtm._atomic_json(self.out / 'freeze.json', {**json.loads(good), key: bad})
            with self.subTest(key=key), self.assertRaisesRegex(SystemExit, key):
                self.verify(inputs)
        (self.out / 'freeze.json').write_bytes(good)
        self.assertTrue(self.verify(inputs)['ok'])

    def test_freeze_refuses_a_folder_with_results(self):
        inputs = self.frozen()
        (self.out / 'score').mkdir()
        with self.assertRaisesRegex(SystemExit, 'refused'):
            mod.freeze(inputs, out=self.out, record_path=self.record)

    def test_expected_digest_is_enforced(self):
        inputs = build_fixture(self.root / 'in')
        pins = mod.upstream_hashes(inputs)
        pins['ood05']['topup_dataset.jsonl'] = '0' * 64
        with self.assertRaisesRegex(SystemExit, 'topup_dataset.jsonl'):
            mod.upstream_hashes(mod.Inputs(**{**inputs.__dict__, 'expected_sha256': pins}))
        self.assertEqual({k: set(v) for k, v in mod.EXPECTED_SHA256.items()}, {k: set(v) for k, v in pins.items()})
        self.assertTrue(all(re.fullmatch('[0-9a-f]{64}', d) for v in mod.EXPECTED_SHA256.values() for d in v.values()))

    def test_code_pins_are_what_python_really_imports(self):
        self.assertEqual(list(mod.code_files()), imported_files(mod.REPO, f'experiments.{mod.GATE}'))
        self.assertIn('experiments/d119_mv126_topup_effect.py', mod.code_files())
        self.assertIn('service/network_guard.py', mod.code_files())
        self.assertFalse([f for f in mod.code_files() if f.startswith('tests/')])

    def test_an_environment_inside_the_checkout_is_not_repository_code(self):
        # LP-26: a checkout may hold its own environment under any folder name. Its packages do not count as code of
        # the repository; a module of the repository that only the running program asks for still does.
        for name in ('.venv', 'env-of-another-name'):
            with self.subTest(name=name):
                repo = self.root / name.strip('.') / 'repo'
                (repo / 'pkg').mkdir(parents=True)
                for file, text in {'__init__.py': '', 'a.py': 'import installed\nfrom pkg import b\n', 'b.py': '',
                                   'unpinned.py': ''}.items():
                    (repo / 'pkg' / file).write_text(text)
                venv.create(repo / name, symlinks=True, with_pip=False)
                python = repo / name / 'bin' / 'python'
                site_packages = subprocess.run(
                    [python, '-c', 'import sysconfig; print(sysconfig.get_path("purelib"))'],
                    capture_output=True, text=True, check=True).stdout.strip()
                (Path(site_packages) / 'installed.py').write_text('')
                pins = ['pkg/__init__.py', 'pkg/a.py', 'pkg/b.py']
                self.assertEqual(list(mod.code_files(repo, 'pkg/a.py')), pins)
                self.assertEqual(imported_files(repo, 'pkg.a', python), pins)
                with (repo / 'pkg' / 'b.py').open('a') as f:
                    f.write('import importlib\nimportlib.import_module("pkg.unpinned")\n')
                self.assertEqual(imported_files(repo, 'pkg.a', python), [*pins, 'pkg/unpinned.py'])

    def test_unpinned_repository_module_is_named_and_a_bare_name_is_not(self):
        def module(name, file):
            m = types.ModuleType(name)
            m.__file__ = str(file)
            return m
        pinned = module('a', mod.REPO / 'experiments/move_tagger_multi.py')
        loaded = {'a': pinned, 'torch._ops': module('torch._ops', '_ops.py')}
        with mock.patch.object(mod, 'sys', types.SimpleNamespace(modules=loaded)):
            self.assertEqual(mod._unpinned_modules(), [])
            loaded['b'] = module('b', mod.REPO / 'experiments/runner.py')
            self.assertEqual(mod._unpinned_modules(), ['experiments/runner.py'])

    def test_import_closure_follows_packages_and_relative_imports(self):
        repo = self.root / 'repo'
        (repo / 'pkg' / 'sub').mkdir(parents=True)
        for name, text in {'pkg/__init__.py': '', 'pkg/a.py': 'import json\nfrom pkg import b\n',
                           'pkg/b.py': 'try:\n    from .sub import c\nexcept ImportError:\n    c = None\n',
                           'pkg/sub/__init__.py': 'from .. import d\n', 'pkg/sub/c.py': '', 'pkg/d.py': '',
                           'pkg/unused.py': ''}.items():
            (repo / name).write_text(text)
        got = mod.code_files(repo, 'pkg/a.py')
        self.assertEqual(got, ('pkg/__init__.py', 'pkg/a.py', 'pkg/b.py', 'pkg/d.py', 'pkg/sub/__init__.py',
                               'pkg/sub/c.py'))


class Commands(unittest.TestCase):
    def test_claims_caps_and_notes(self):
        commands = mod.step2_commands(mod.OUT, mod.RECORD)
        self.assertEqual(list(commands), ['verify_freeze', *(f'fit_fold_{k}' for k in range(5)), 'score', 'evaluate'])
        for name, text in commands.items():
            with self.subTest(name=name):
                claims = re.findall(r' -c (\S+)', text)
                self.assertTrue(claims and all(CLAIM_RE.match(c) for c in claims), claims)
                self.assertNotIn('#', text)
                cpus = [c.split(':')[1] for c in claims if c.startswith('cpu:')]
                self.assertEqual(len(cpus), 1)
                for cap in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
                    self.assertIn(f'{cap}={cpus[0]} ', text)
                self.assertIn('-n "embed-write MV-126 ', text)
                gpu = name.startswith('fit') or name == 'score'
                self.assertEqual('gpu.3090:1' in claims, gpu)
                self.assertEqual('HF_HUB_OFFLINE=1' in text, gpu)

    def test_runbook_carries_the_frozen_commands(self):
        runbook = (mod.REPO / 'docs/discovery/d119-mv126-topup-effect-r313.md').read_text(encoding='utf-8')
        for name, text in json.loads(mod.RECORD.read_text(encoding='utf-8'))['step2_commands'].items():
            self.assertIn(text, runbook, name)


class TopUpRows(Base):
    def test_rows_join_the_training_part_of_every_fold_only(self):
        inputs = self.frozen()
        base = mod.baseline_plan(inputs)
        public = {f'pub-{d:02d}' for d, _ in TOPUP_SECTIONS}
        for fold in range(5):
            with self.subTest(fold=fold):
                summary = self.fit(inputs, fold)
                plan, _ = mtm._planned(self.out / f'fold-{fold}')
                held_out = [u for u in plan.units if u['fold'] == fold]
                self.assertEqual([u['ids'] for u in held_out], [u['ids'] for u in base.units if u['fold'] == fold])
                self.assertFalse({u['doc'] for u in held_out} & public)
                for seen in self.engines[-1].fits:
                    self.assertEqual(set(seen['docs']) & public, public)
                    self.assertEqual(len([d for d in seen['docs'] if d in public]), len(TOPUP_SECTIONS))
                    self.assertFalse(set(seen['docs']) & {u['doc'] for u in held_out})
                self.assertEqual(sum(plan.eval_mask), sum(base.eval_mask))
                self.assertFalse({d for d, e in zip(plan.doc_of_sent, plan.eval_mask) if e} & public)
                self.assertEqual(summary['topup_role_labels'], 2 * len(TOPUP_SECTIONS))
        self.assertEqual(self.probes, list(range(5)))

    def test_no_mark_loss_from_topup_rows(self):
        inputs = self.frozen()
        self.fit(inputs, 1)
        plan, _ = mtm._planned(self.out / 'fold-1')
        units = [u for u in plan.units if u['doc'].startswith('pub-')]
        self.assertEqual(len(units), len(TOPUP_SECTIONS))
        for h in plan.active_heads:
            total = sum(float(u['targets']['shared'][h].sum()) for u in units)
            self.assertEqual(total, 2.0 * len(TOPUP_SECTIONS) if h == 'role' else 0.0)
            if h != 'role':
                self.assertEqual(mtm.class_share_loss_of(units, h), 0.0)

    def test_adapter_bridges_the_two_schemas_and_refuses_labels_it_must_not_train_on(self):
        inputs = self.frozen()
        marks = list(fx.OLD_MARKS)
        rows = mod.topup_rows(inputs, {'disc-00'}, marks, fold=3)['table']
        self.assertEqual({r['fold'] for r in rows}, {3})
        self.assertTrue(all(list(r['marks']) == marks and r['top_up'] == ['role'] and r['counts'] is False
                            and all(c == {'A': None, 'B': None, 'soft': None} for c in r['marks'].values())
                            for r in rows))
        for kw in (dict(mark={'hedged': 'no'}), dict(mark={'epistemic_certainty': 'yes'}), dict(role='other'),
                   dict(role=None), dict(doc='locked-03'), dict(doc='disc-00')):
            write_topup(inputs.topup_dir, topup_dataset(public_sections(), **kw))
            with self.subTest(kw=kw), self.assertRaisesRegex(SystemExit, 'refused'):
                mod.topup_rows(inputs, {'locked-03', 'disc-00'}, marks, fold=3)

    def test_check_plan_refuses_a_leaking_plan(self):
        inputs = self.frozen()
        self.fit(inputs, 2)
        base = mod.baseline_plan(inputs)

        def broken(edit):
            plan, _ = mtm._planned(self.out / 'fold-2')
            edit(plan)
            with self.assertRaisesRegex(SystemExit, 'refused'):
                mod.check_plan(plan, base, 2, 2 * len(TOPUP_SECTIONS))
        broken(lambda p: p.units[-1].update(fold=2))
        broken(lambda p: p.units[-1]['targets']['shared']['hedged'].__setitem__((0, 1), 1.0))
        broken(lambda p: p.units[0]['targets']['shared']['role'].__setitem__((0, 0), 0.5))
        broken(lambda p: p.units[0]['ids'].append(9))
        broken(lambda p: p.eval_mask.__setitem__(-1, True))
        broken(lambda p: p.units.pop())
        broken(lambda p: p.config['training'].update(epochs=12))
        broken(lambda p: p.config.update(top_up_in_train=False))
        plan, _ = mtm._planned(self.out / 'fold-2')
        mod.check_plan(plan, base, 2, 2 * len(TOPUP_SECTIONS))

    def test_test_half_overlap_stops_before_the_first_fit(self):
        inputs = self.frozen(test_doc_in_discovery=True)
        with mock.patch.object(mtm, '_read_sections', side_effect=AssertionError('text read')), \
                self.assertRaisesRegex(SystemExit, 'test_half'):
            self.fit(inputs, 0)
        self.assertEqual(self.engines, [])
        self.assertEqual([p.name for p in self.out.iterdir()], ['freeze.json'])

    def test_labelled_evaluation_sentence_or_foreign_section_is_refused(self):
        inputs = build_fixture(self.root / 'in')
        sections = public_sections()
        overlap = topup_dataset(sections)
        overlap[0]['labels'][0]['sentence'] = 4
        foreign = topup_dataset(sections)
        foreign[0]['section'] = 'elsewhere'
        edited = copy.deepcopy(topup_dataset(sections))
        edited[0]['paragraphs'][0]['frame'][0] = 'another sentence'
        for name, rows in (('overlap', overlap), ('foreign', foreign), ('edited', edited)):
            write_topup(inputs.topup_dir, rows)
            got = mod.topup_rows(inputs, {'x'}, list(fx.OLD_MARKS), fold=1)
            with self.subTest(name=name), self.assertRaisesRegex(SystemExit, 'refused'):
                mod.check_public_overlap(inputs, got)


class FoldIsolation(Base):
    def test_finished_fold_is_not_overwritten_and_others_stay_untouched(self):
        inputs = self.frozen()
        self.fit(inputs, 1)
        one = tree(self.out / 'fold-1')
        self.assertIn('fold_summary.json', one)
        with self.assertRaisesRegex(SystemExit, 'finished'):
            self.fit(inputs, 1)
        self.fit(inputs, 3)
        self.assertEqual(tree(self.out / 'fold-1'), one)
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ['fold-1', 'fold-3', 'freeze.json'])
        for bad in (5, -1, True, '1', None):
            with self.subTest(bad=bad), self.assertRaisesRegex(SystemExit, 'fold'):
                self.fit(inputs, bad)

    def test_crashed_fold_resumes_and_keeps_finished_seeds(self):
        inputs = self.frozen()
        self.fit(inputs, 0)
        zero = tree(self.out / 'fold-0')
        with self.assertRaisesRegex(RuntimeError, 'bus'):
            self.fit(inputs, 4, crash_seed=84002)
        self.assertFalse((self.out / 'fold-4' / 'fold_summary.json').exists())
        with self.assertRaisesRegex(SystemExit, 'fold-1'):
            self.score(inputs)
        summary = self.fit(inputs, 4)
        self.assertEqual([f['seed'] for f in self.engines[-1].fits], [84002, 84003])
        self.assertEqual(summary['seeds_trained'], [84001, 84002, 84003])
        self.assertEqual(tree(self.out / 'fold-0'), zero)

    def test_mv84_replacement_rule(self):
        inputs = self.frozen()
        summary = self.fit(inputs, 2, stall_seeds=[84002])
        self.assertEqual(summary['seeds_trained'], [84001, 84002, 84003, 84004])
        self.assertEqual(summary['selected_seeds']['role'], [84001, 84003, 84004])
        with self.assertRaisesRegex(SystemExit, 'non-stalled'):
            self.fit(inputs, 3, stall_seeds=range(84001, 84007))
        self.assertFalse((self.out / 'fold-3' / 'fold_summary.json').exists())


class PublicPopulation(unittest.TestCase):
    def test_exclusion_rule(self):
        rows = [{'doc': 'a', 'section': 's0'}, {'doc': 'a', 'section': 's1'}, {'doc': 'b', 'section': 's0'},
                {'doc': 'b', 'section': 's1'}]
        self.assertEqual(mod.clean_mask(rows, {('a', 's1'), ('c', 's0')}).tolist(), [True, False, True, True])
        with self.assertRaisesRegex(SystemExit, 'refused'):
            mod.clean_mask(rows, set())
        with self.assertRaisesRegex(SystemExit, 'refused'):
            mod.clean_mask(rows, {('zzz', 's1')})


class Verdicts(unittest.TestCase):
    MARKS = {m: [-0.01, 0.01] for m in d116.PASSING_MARKS}
    BASE = {'n_public_agreed': 886, 'role': {'private': [-0.01, 0.02], 'public_clean': [0.005, 0.05]},
            'marks': {'private': MARKS, 'public_clean': MARKS}}

    def read(self, *, n=886, private=(-0.01, 0.02), public=(0.005, 0.05), marks=None):
        m = copy.deepcopy(self.BASE)
        m['n_public_agreed'] = n
        m['role'] = {'private': list(private), 'public_clean': list(public)}
        for (population, mark), interval in (marks or {}).items():
            m['marks'][population][mark] = list(interval)
        got = mod.evaluate_verdicts(m)
        return got['topup_effect_verdict'], got['topup_marks_verdict']

    def test_role_branches(self):
        helps, harms, none = ('topup_helps_public_without_private_harm', 'topup_harms', 'no_clear_difference')
        for want, kw in (
                (helps, {}), (none, dict(public=(0.0, 0.05))), (none, dict(private=(-0.02, 0.02))),
                (helps, dict(private=(-0.0199, 0.02))), (harms, dict(public=(-0.05, -0.001))),
                (none, dict(public=(-0.05, 0.0))), (harms, dict(private=(-0.06, -0.0201))),
                (none, dict(private=(-0.06, -0.02))), (harms, dict(public=(-0.05, -0.001), private=(0.01, 0.02))),
                (none, dict(public=(-0.02, 0.03))), (helps, dict(n=500)), ('underpowered', dict(n=499)),
                ('underpowered', dict(n=0)), ('underpowered', dict(n=499, public=(-0.05, -0.001)))):
            with self.subTest(kw=kw):
                self.assertEqual(self.read(**kw)[0], want)

    def test_marks_branches_are_separate(self):
        self.assertEqual(self.read()[1], 'marks_safe')
        wide, harmed = {('public_clean', 'hedged'): (-0.05, 0.04)}, {('private', 'quantified'): (-0.09, -0.03)}
        self.assertEqual(self.read(marks=wide)[1], 'marks_uncertain')
        self.assertEqual(self.read(marks={**wide, **harmed}), ('topup_helps_public_without_private_harm', 'marks_harmed'))
        self.assertEqual(self.read(marks={('private', 'hedged'): (-0.02, 0.01)})[1], 'marks_uncertain')
        self.assertEqual(self.read(marks={('private', 'hedged'): (-0.03, -0.02)})[1], 'marks_uncertain')

    def test_fail_closed_no_verdict_from_a_bad_figure(self):
        for bad in (None, float('nan'), math.inf, -math.inf, True, False, '0.1'):
            for population in ('private', 'public_clean'):
                for end in (0, 1):
                    m = copy.deepcopy(self.BASE)
                    m['role'][population][end] = bad
                    with self.subTest(bad=bad, where=population, end=end), self.assertRaisesRegex(SystemExit, 'refused'):
                        mod.evaluate_verdicts(m)
                    m = copy.deepcopy(self.BASE)
                    m['marks'][population]['evaluative'][end] = bad
                    with self.assertRaisesRegex(SystemExit, 'refused'):
                        mod.evaluate_verdicts(m)
        for bad in (None, True, 886.0, float('nan'), -1):
            with self.subTest(n=bad), self.assertRaisesRegex(SystemExit, 'refused'):
                mod.evaluate_verdicts({**self.BASE, 'n_public_agreed': bad})
        m = copy.deepcopy(self.BASE)
        m['role']['private'] = [0.02, -0.01]
        with self.assertRaisesRegex(SystemExit, 'refused'):
            mod.evaluate_verdicts(m)
        m = copy.deepcopy(self.BASE)
        del m['marks']['private']['hedged']
        with self.assertRaisesRegex(SystemExit, 'refused'):
            mod.evaluate_verdicts(m)

    def test_detectable_difference_follows_from_the_tracked_figures(self):
        got = mod.detectable_difference()
        n = 1372 * 2171 / 3360
        self.assertEqual(got['expected_agreed_public_sentences'], round(n))
        want = [(0.0372 - 0.0068) / 3.92 * math.sqrt(2408 / n), (0.0421 + 0.0108) / 3.92 * math.sqrt(1694 / n)]
        for ref, se in zip(got['references'], want, strict=True):
            self.assertAlmostEqual(ref['expected_se'], se, places=4)
            self.assertAlmostEqual(ref['detectable_at_80_percent_power'], 2.8016 * se, places=3)


class ScoreAndEvaluate(Base):
    def run_all(self):
        inputs = self.frozen()
        for fold in range(5):
            self.fit(inputs, fold)
        self.score(inputs)
        return inputs

    def evaluate(self, inputs):
        return mod.evaluate(inputs, out=self.out, record_path=self.record)

    def test_end_to_end_pairs_like_with_like(self):
        with mock.patch.object(mod, 'BOOTSTRAP_DRAWS', 40), mock.patch.object(mod, 'MIN_PUBLIC_AGREED', 50):
            inputs = self.run_all()
            meta = json.loads((self.out / 'score' / 'score.json').read_text())
            self.assertEqual(meta['parity']['role_label_differences'], 0)
            self.assertEqual(meta['models'], 15)
            with np.load(self.out / 'score' / 'predictions.npz') as got:
                self.assertEqual(got['private__role'].shape, (3, fx.N_DOCS * fx.SENTS, 9))
                self.assertEqual(got['public__role'].shape, (5, 3, PUBLIC_DOCS * 16, 9))
                self.assertTrue(all(np.isfinite(got[k]).all() for k in got.files))
            with self.assertRaisesRegex(SystemExit, 'exists'):
                self.score(inputs)
            results = self.evaluate(inputs)
            with self.assertRaisesRegex(SystemExit, 'exists'):
                self.evaluate(inputs)
        pop = results['populations']
        self.assertEqual(pop['public_all']['sentences'], PUBLIC_DOCS * 16)
        self.assertEqual(pop['public_clean']['sentences'], N_CLEAN)
        self.assertEqual(pop['private']['agreed_role_sentences'], fx.N_DOCS * fx.SENTS)
        role = results['role']
        self.assertEqual(set(role), {'private', 'public_clean', 'public_clean_stem', 'public_clean_prose',
                                     'public_all_context_exposed'})
        for name, r in role.items():
            with self.subTest(reading=name):
                self.assertAlmostEqual(r['difference'], r['with_topup'] - r['mv84'], places=12)
                self.assertLessEqual(r['difference_interval'][0], r['difference_interval'][1])
        self.assertEqual(role['public_clean']['sentences'],
                         role['public_clean_stem']['sentences'] + role['public_clean_prose']['sentences'])
        self.assertEqual(set(results['roles_one_against_rest']['private']), set(mod.ROLES))
        self.assertEqual({k: set(v) for k, v in results['marks'].items()},
                         {k: set(d116.PASSING_MARKS) for k in ('private', 'public_clean')})
        self.assertIn(results['verdicts']['topup_effect_verdict'], mod.ROLE_VERDICTS)
        self.assertIn(results['verdicts']['topup_marks_verdict'], mod.MARK_VERDICTS)
        text = json.dumps(results)
        self.assertFalse([s for s in ('disc-', 'pub-', 'locked-', 'kettle', 'meadow') if s in text])

    def test_refusals_of_score_and_evaluate(self):
        inputs = self.frozen()
        for fold in range(4):
            self.fit(inputs, fold)
        with self.assertRaisesRegex(SystemExit, 'fold-4'):
            self.score(inputs)
        with self.assertRaisesRegex(SystemExit, 'refused'):
            self.evaluate(inputs)
        self.fit(inputs, 4)
        with mock.patch.object(FakeEngine, 'probabilities', lambda self, net, units: {
                h: [np.roll(np.eye(len(self.plan.head_classes[h]))[np.zeros(len(u['marks']), int)], 1, 1)
                    for u in units] for h in self.plan.active_heads}), \
                self.assertRaisesRegex(SystemExit, 'like with like'):
            self.score(inputs)
        weights = self.out / 'fold-2' / 'fold-2' / 'shared-s84003.safetensors'
        before = weights.read_bytes()
        weights.write_bytes(before + b' ')
        with self.assertRaisesRegex(SystemExit, 'sha256'):
            self.score(inputs)
        weights.write_bytes(before)
        self.score(inputs)
        with mock.patch.object(mod, 'BASELINE_ATOL', -1.0), self.assertRaisesRegex(SystemExit, 'reproduce'):
            self.evaluate(inputs)
        with (self.out / 'score' / 'predictions.npz').open('ab') as fh:
            fh.write(b' ')
        with self.assertRaisesRegex(SystemExit, 'predictions.npz'):
            self.evaluate(inputs)

    def test_train_floor_is_enforced(self):
        inputs = self.frozen()
        with self.assertRaisesRegex(SystemExit, 'floor'):
            self.fit(inputs, 0, agree=False)
        self.assertFalse((self.out / 'fold-0' / 'fold_summary.json').exists())

    def test_interval_is_the_paired_document_bootstrap(self):
        rng = np.random.default_rng(0)
        docs = [f'd{i // 20}' for i in range(200)]
        y = rng.integers(0, 3, 200)
        base, new = (np.where(rng.random(200) < p, y, rng.integers(0, 3, 200)) for p in (0.6, 0.9))
        with mock.patch.object(mod, 'BOOTSTRAP_DRAWS', 60):
            got = mod.paired_reading(docs, y, base, new, 3)
            same = mod.paired_reading(docs, y, base, base, 3)
            want = d116._cluster_bootstrap_ci(
                docs, lambda i: d116._cohen_kappa(y[i], new[i], 3) - d116._cohen_kappa(y[i], base[i], 3),
                draws=60, seed=mod.BOOTSTRAP_SEED)
        self.assertEqual(got['difference_interval'], [want['lo'], want['hi']])
        self.assertEqual((same['difference'], same['difference_interval']), (0.0, [0.0, 0.0]))
        self.assertEqual((got['sentences'], got['documents']), (200, 10))


if __name__ == '__main__':
    unittest.main()
