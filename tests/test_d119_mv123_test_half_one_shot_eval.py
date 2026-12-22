"""Tests for MV-123 Step 1 (D-119): the frozen, locked one-shot evaluation harness. Synthetic fixtures only.

No test opens a private file. A fake text source, a fake engine and a fake local reader stand in for the corpus, the
GPU and the gateway; the prompts, parser, planner, agreement rule and verdict rules are the pinned ones.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import d119_mv123_test_half_one_shot_eval as mod
from experiments import candidate_test as ct
from experiments import d112_v3_runner as v3run
from experiments import d112_v3_scheme as v3
from experiments import d116_public_ood_eval as ood
from experiments import d119_mv122_production_checkpoint as mv122
from experiments import d132_definition_round as d132
from experiments import d135_own_conclusion as d135
from experiments import d159_mv135_production as prod
from experiments import move_tagger_multi as mtm
from experiments import move_tagger_serve as mts
from experiments import moves_paragraphs
from experiments import moves_zones as mz

N_DOCS, SECTIONS, SENTS = 29, 2, 45
BREAKS = 'a reply that breaks the parser'
BAD = (None, math.nan, math.inf, -math.inf, True, False, '0.9')


def test_doc(i):
    return f'locked-{i:02d}'


test_doc.__test__ = False


def role_at(i):
    return mod.ROLE_CLASSES[i % 9]


def section(doc, name, n=SENTS, area='area-a'):
    return {'doc': doc, 'section': name, 'area': area, 'use': 'main', 'heading': None, 'n_sentences': n,
            'domain': area, 'super_domain': 'private', 'source': 'private',
            'paragraphs': [{'paragraph': 0, 'text': f'{doc} {name}',
                            'frame': [f'{doc} {name} kettle @{i}@ lantern' for i in range(n)]}]}


def breaking_parser(error):
    """The pinned parsers, except that they raise ``error`` on one reply."""
    def wrap(real):
        def parse(reply, *rest):
            if reply == BREAKS:
                raise error
            return real(reply, *rest)
        return parse
    stack = contextlib.ExitStack()
    for module, name in ((v3, 'parse_roles'), (v3, 'parse_marks')):
        stack.enter_context(mock.patch.object(module, name, wrap(getattr(module, name))))
    return stack


def git(repo, *args):
    subprocess.run(['git', '-C', str(repo), '-c', 'user.name=t', '-c', 'user.email=t@example.invalid',
                    '-c', 'commit.gpgsign=false', *args], check=True, capture_output=True)


def write_bundle(folder, *, role_tau=0.5, shown_own=True):
    folder.mkdir(parents=True)
    (folder / 'model.safetensors').write_text('weights')
    marks = (*ood.PASSING_MARKS, d135.CANDIDATE)
    heads = ('role', *marks)
    calibration = {
        'temperatures': {h: 1.5 for h in heads}, 'role_accept_tau': role_tau,
        'mark_thresholds': {m: 0.4 for m in marks},
        'heads': {'role': {'nested_triage': {'coverage': 0.52, 'error_all': 0.2569, 'error_accepted': 0.1032}}}}
    (folder / 'calibration.json').write_text(json.dumps(calibration))
    heads_read = {h: {'reading': 'kept', 'shown': True} for h in ('role', *ood.PASSING_MARKS)}
    heads_read[d135.CANDIDATE] = {'reading': 'usable' if shown_own else 'weak', 'shown': shown_own}
    manifest = {
        'schema': prod.BUNDLE_SCHEMA, 'roles': list(mv122.ROLES), 'marks': list(marks), 'heads': list(heads),
        'heads_read': heads_read,
        'encoder': {'kind': 'tiny', 'precision': 'fp32', 'vocab_size': 5000, 'hidden_size': 8, 'num_layers': 1,
                    'num_heads': 2},
        'input': {'max_tokens': 4096, 'include_heading_and_para_marks': False}, 'dropout': 0.1,
        'files': {n: mtm._sha256_file(folder / n) for n in ('model.safetensors', 'calibration.json')}}
    manifest['bundle_sha256'] = mtm._sha256_obj(manifest)
    (folder / 'bundle_manifest.json').write_text(json.dumps(manifest))
    return manifest


class FakeText:
    """Stands in for the corpus; notes whether the marker stood before the first read."""

    def __init__(self, out, sections):
        self.out, self.by_key, self.events = Path(out), {(s['doc'], s['section']): s for s in sections}, []

    def check(self):
        self.events.append(('check', (self.out / 'opened.json').exists()))

    def sections(self, keys):
        self.events.append(('read', (self.out / 'opened.json').exists()))
        return [self.by_key[k] for k in keys]


class FakeEngine:
    precision, card = '32-bit', 'fake'

    def __init__(self, shim, bundle, device=None):
        self.shim = shim

    def load(self, path):
        return 'net'

    def probabilities(self, net, units):
        out = {h: [] for h in mod.HEADS}
        for u in units:
            n = len(u['marks'])
            at = np.arange(u['local_span'][0], u['local_span'][0] + n)
            for h in mod.HEADS:
                k = 9 if h == 'role' else 2
                y = at % 9 if h == 'role' else (at % 4 == 0).astype(int)
                p = np.full((n, k), 0.2 / (k - 1))
                p[np.arange(n), y] = 0.8
                out[h].append(p)
        return out


class FakeReader:
    """Answers the pinned prompts from the number each invented sentence carries."""
    prompts: list = []
    break_at = None
    down = False
    failing: dict = {}  # a sentence as asked -> how every request that asks for it fails
    down_after = None  # the gateway goes away after so many requests
    silent = False  # the last labelling request fell into an outage, so the control question does too
    key = 'k'
    listing = json.dumps({'data': [{'id': f'{card}.{name}', 'root': 'some/served-file'}
                                   for card in ('c0', 'c2') for name in mod.READERS.values()]}).encode()

    def __init__(self, base_url=None):
        self.ep = {'v1': 'http://127.0.0.1:1/v1', 'root': 'http://127.0.0.1:1'}

    def _request(self, url, data, timeout):
        if isinstance(FakeReader.listing, Exception):
            raise FakeReader.listing
        return 200, FakeReader.listing

    def chat(self, alias, prompt, *, max_tokens, timeout):
        FakeReader.prompts.append(prompt)
        if FakeReader.down or (FakeReader.down_after is not None and len(FakeReader.prompts) > FakeReader.down_after):
            raise v3run._TransientError('connection')
        if 'SENTENCE:' not in prompt:
            if FakeReader.silent:
                raise v3run._TransientError('connection')
            return {'text': 'yes', 'finish_reason': 'stop', 'cut': False}
        is_role = 'Sentences to label:' in prompt
        asked = prompt.split('Sentences to label:')[-1] if is_role else prompt
        at = [int(x) for x in re.findall(r'SENTENCE: \S+ \S+ kettle @(\d+)@', asked)]
        FakeReader.silent = False
        for words, how in FakeReader.failing.items():
            if f'SENTENCE: {words}' in asked:
                if isinstance(how, BaseException):
                    raise how
                if how == 'outage':
                    FakeReader.silent = True
                    raise v3run._TransientError('connection')
                if how == 'breaks the parser':
                    return {'text': BREAKS, 'finish_reason': 'stop', 'cut': False}
                if how == 'malformed':  # what LocalClient makes of {"data": null}
                    return {'text': None, 'finish_reason': None, 'cut': False}
                if how == 'digits':  # int() refuses more than 4,300 digits, and the pinned parser calls it
                    return {'text': '1' * 5000 + '. yes', 'finish_reason': 'length', 'cut': True}
                raise v3run._TransientError(how)
        if FakeReader.break_at is not None and FakeReader.break_at in at:
            return {'text': 'no answer', 'finish_reason': 'stop', 'cut': False}
        said = [role_at(i) if is_role else ('yes' if i % 4 == 0 else 'no') for i in at]
        return {'text': '\n'.join(f'{k}. {x}' for k, x in enumerate(said, 1)), 'finish_reason': 'stop', 'cut': False}


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out, self.record = self.root / 'out', self.root / 'record.json'
        fresh = {'prompts': [], 'break_at': None, 'down': False, 'failing': {}, 'down_after': None,
                 'silent': False}
        for name, value in fresh.items():
            self.enterContext(mock.patch.object(FakeReader, name, value))
        self.enterContext(mock.patch.object(v3run, 'LocalClient', FakeReader))
        self.enterContext(mock.patch.object(mod, '_ask_training_venv', self.training_venv))

    def training_venv(self):
        return {'reference_units_sha256': self.units_sha256, 'scored_sentences': 1, 'finite': True}

    def fixture(self, *, role_tau=0.5, leak=False, shown_own=True):
        r = self.root / 'in'
        dirs = {k: r / k for k in mod.UPSTREAM}
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        dirs['mv135_bundle'] = r / 'bundle'
        (r / 'mv135_bundle').rmdir()
        manifest = write_bundle(r / 'bundle', role_tau=role_tau, shown_own=shown_own)
        training = [section(f'disc-{i}', 's0') for i in range(3)]
        rows = [{'doc': s['doc'], 'section': s['section'], 'sentence': 0, 'use': 'main', 'counts': True}
                for s in training]
        if leak:
            rows.append({'doc': test_doc(3), 'section': 's0', 'sentence': 0, 'use': 'main', 'counts': True})
        for path, its in ((dirs['mv84'] / 'sections_compat.jsonl', training),
                          (dirs['mv84'] / 'table_compat.jsonl', rows[:3]),
                          (dirs['mv135p'] / 'inputs/table.jsonl', rows)):
            path.parent.mkdir(exist_ok=True)
            path.write_text(''.join(json.dumps(x) + '\n' for x in its))
        units = [u for s in mv122._discovery_units(mv122.Inputs(mv84_dir=dirs['mv84']), manifest, dirs['mv135_bundle'])
                 for u in s]
        (dirs['mv135p'] / 'checkpoint').mkdir()
        self.units_sha256 = mv122._units_digest(units)
        (dirs['mv135p'] / 'checkpoint/train_summary.json').write_text(json.dumps(
            {'reference_units_sha256': self.units_sha256}))
        order = [{'section': [test_doc(i), f's{k}'], 'start': 0, 'end': 20}
                 for i in range(N_DOCS) for k in range(SECTIONS)]
        (dirs['mv40'] / 'freeze.json').write_text(json.dumps({'test': {'order': order}, 'discovery': {'order': []}}))
        (dirs['mv42'] / 'freeze.json').write_text(json.dumps(
            {'inputs_sha256': {'mv40_freeze': mtm._sha256_file(dirs['mv40'] / 'freeze.json')}}))
        (dirs['mv33'] / 'freeze.json').write_text(json.dumps(
            {'sections': [{'key': [test_doc(i), 'gold']} for i in range(3)] + [{'key': ['gold-only', 'x']}]}))
        for group, names in mod.UPSTREAM.items():
            for name in names:
                path = dirs[group] / name
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists() and group != 'mv135_bundle':
                    path.write_bytes(b'\xff\x00 unparseable')
        self.repo = r / 'repo'
        if not self.repo.exists():
            (self.repo / 'docs').mkdir(parents=True)
            (self.repo / 'docs/decisions.md').write_text('## D-899 — an older one (2026-12-01, planner)\n- words\n')
            git(self.repo, 'init', '-q')
            self.commit()
        self.enterContext(mock.patch.object(mod, '_lock_root', lambda: self.repo))
        names = {g: tuple(n for n in ns if (dirs[g] / n).exists()) for g, ns in mod.UPSTREAM.items()}
        self.enterContext(mock.patch.object(mod, 'UPSTREAM', names))
        return mod.Inputs(dirs=dirs, expected_sha256=None, bundle_sha256=manifest['bundle_sha256'],
                          expected_training_docs=4 if leak else 3)

    def frozen(self, **kw):
        inputs = self.fixture(**kw)
        mod.freeze(inputs, out=self.out, record_path=self.record)
        return inputs

    def commit(self, *, pushed=True):
        git(self.repo, 'add', '-A')
        git(self.repo, 'commit', '-qm', 'x', '--allow-empty')
        if pushed:
            git(self.repo, 'update-ref', 'refs/remotes/origin/main', 'HEAD')

    def decide(self, text, number='D-900', heading='MV-123 may run (2026-12-20, operator ruling via loop-manager)'):
        path = self.repo / 'docs/decisions.md'
        path.write_text(path.read_text() + f'\n## {number} — {heading}\n\n{text}\n')

    def digest(self):
        return mtm._sha256_file(self.out / 'freeze.json')

    def sentence(self, sha=None):
        return f'MV-123 Step 2 is authorized for freeze {sha or self.digest()}.'

    def authorize(self, inputs=None, *, sha=None, decision='D-900', decided=True, pushed=True, **more):
        if decided and '## D-900 ' not in (self.repo / 'docs/decisions.md').read_text():
            self.decide(f'- **Operator\'s words:** "yes"\n- {self.sentence()}')
        path = self.repo / mod.AUTHORIZATION
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'row': 'MV-123', 'authorizes': 'step2', 'decision': decision,
                                    'freeze_sha256': sha or self.digest(), **more}))
        self.commit(pushed=pushed)

    def kw(self):
        return {'out': self.out, 'record_path': self.record}

    def text(self):
        return FakeText(self.out, [section(test_doc(i), f's{k}', area=f'area-{i % 7}')
                                   for i in range(N_DOCS) for k in range(SECTIONS)])

    def sets(self):
        read = [((test_doc(i), 's0'), 0, 10) for i in range(N_DOCS)]
        return mock.patch.object(ct, 'sets_of', return_value={1: read, 2: []})

    def opened(self, **kw):
        inputs = self.frozen(**kw)
        self.authorize(inputs)
        source = self.text()
        with self.sets():
            summary = mod.open_test_half(inputs, text_source=source, **self.kw())
        return inputs, source, summary

    def predicted(self):
        inputs, _, _ = self.opened()
        with contextlib.redirect_stdout(io.StringIO()) as said:
            meta = mod.predict(inputs, engine_factory=FakeEngine, **self.kw())
        return inputs, meta, said.getvalue()

    def label_all(self, inputs, stages=mod.LABEL_STAGES):
        for stage, reader in stages:
            self.one_pass(inputs, stage, reader)

    def one_pass(self, inputs, stage, reader):
        kw = dict(reader=reader, model=f'c0.{mod.READERS[reader]}', backoff_base=0, **self.kw())
        return mod.label(inputs, relabel=stage == 'relabel', **kw)

    def open_as_it_is(self, source, **patches):
        inputs = self.frozen()
        self.authorize(inputs)
        with self.sets():
            return inputs, mod.open_test_half(inputs, text_source=source, **self.kw())


class Freeze(Base):
    def test_freeze_and_verify_parse_no_upstream_file(self):
        inputs = self.fixture()
        for group, names in mod.UPSTREAM.items():
            for name in names:
                (inputs.dirs[group] / name).write_bytes(b'\xff\x00 unparseable ' + name.encode())
        real = mtm._load_json

        def only_own(path, name):
            self.assertIn(Path(path), (self.out / 'freeze.json', self.record))
            return real(path, name)
        with mock.patch.object(mtm, '_load_json', only_own), \
                mock.patch.object(np, 'load', side_effect=AssertionError('np.load')), \
                mock.patch.object(prod, 'load_bundle', side_effect=AssertionError('bundle')), \
                mock.patch.object(mod, 'CorpusText', side_effect=AssertionError('text')):
            mod.freeze(inputs, **self.kw())
            got = mod.verify_freeze(inputs, **self.kw())
        self.assertIs(got['ok'], True)
        self.assertEqual(got['files'], ['freeze.json'])
        self.assertEqual([p.name for p in self.out.iterdir()], ['freeze.json'])
        self.assertIs(got['test_half_read'], False)

    def test_verify_refuses_changed_code_upstream_record_and_extra_file(self):
        inputs = self.frozen()
        verify = lambda: mod.verify_freeze(inputs, **self.kw())
        self.assertIs(verify()['ok'], True)
        changed = {**mod._code_hashes(), 'service/segment.py': '0' * 64}
        with mock.patch.object(mod, '_code_hashes', return_value=changed), \
                self.assertRaisesRegex(SystemExit, 'code_sha256'):
            verify()
        path = inputs.dirs['mv40'] / 'freeze.json'
        held = path.read_bytes()
        path.write_bytes(held + b' ')
        with self.assertRaisesRegex(SystemExit, 'mv40/freeze.json'):
            verify()
        path.write_bytes(held)
        (self.out / 'extra').write_text('x')
        with self.assertRaisesRegex(SystemExit, 'strictly freeze.json'):
            verify()
        (self.out / 'extra').unlink()
        record = json.loads(self.record.read_text())
        self.record.write_text(json.dumps({**record, 'disclaimer': 'other'}))
        with self.assertRaisesRegex(SystemExit, 'record'):
            verify()

    def test_freeze_refuses_a_wrong_pin_and_a_used_folder(self):
        inputs = self.fixture()
        pins = {g: {n: '0' * 64 for n in names} for g, names in mod.UPSTREAM.items()}
        with self.assertRaisesRegex(SystemExit, 'sha256'):
            mod.freeze(mod.replace(inputs, expected_sha256=pins), **self.kw())
        self.out.mkdir(exist_ok=True)
        (self.out / 'opened.json').write_text('{}')
        with self.assertRaisesRegex(SystemExit, 'other than freeze.json'):
            mod.freeze(inputs, **self.kw())

    def test_every_loaded_repository_module_is_pinned(self):
        code = ('import sys; from experiments import d119_mv123_test_half_one_shot_eval as m; '
                'print("\\n".join(sorted(m.loaded_modules())))')
        got = subprocess.run([sys.executable, '-c', code], cwd=mod.REPO, capture_output=True, text=True, check=True)
        self.assertEqual(got.stdout.split(), sorted(mod.CODE_FILES))
        self.assertEqual(set(mod._code_hashes()), set(mod.CODE_FILES))

    def test_production_pins_are_the_published_ones(self):
        pins = mod.PRODUCTION.expected_sha256
        self.assertEqual(mod.OUT, mod.MOVES / 'mv123b-r313')
        self.assertEqual((mod.VERSION, mod.SUPERSEDES),
                         (4, '59f99a4abb9af0cbe31a8c9e6af4c898e9a598f819cacde6f623dd42f05dfa6b'))
        self.assertEqual(mod.PRODUCTION.bundle_sha256,
                         '0ac18493de0589100b3ffea8b30e9424ccc74eea4a8e65e337c671c47910454c')
        self.assertEqual(mod.HEADS, ('role', *ood.PASSING_MARKS, d135.CANDIDATE))
        self.assertEqual(len(mod.HEADS), 9)
        self.assertEqual(len(mod.MARKS), 8)
        self.assertTrue(pins['mv135_bundle']['bundle_manifest.json'].startswith('c7718bf3'))
        self.assertEqual(pins['mv40'], mv122.EXPECTED_SHA256['mv40'])
        self.assertEqual({g: set(n) for g, n in pins.items()}, {g: set(n) for g, n in mod.UPSTREAM.items()})
        self.assertFalse(hasattr(mod, 'label_certainty'))
        self.assertEqual(mod.LABEL_STAGES, tuple((s, r) for r in mod.READERS for s in ('label', 'relabel')))

    def test_spec_says_what_the_row_asks(self):
        spec = json.dumps(mod.SPEC)
        for words in ('D-172', 'D-161', 'MV-134', 'MV-135', 'MV-141', '0.0781', '0.7301686230853879',
                      '1.7187544612595582', '10.32', '2,502', 'OOD-01', 'weight hash', 'states_own_conclusion'):
            self.assertIn(words, spec)
        for key in ('ood_teacher_agreement_verdict', 'ood_role_generalization_verdict',
                    'ood_marks_generalization_verdict'):
            self.assertEqual(mod.SPEC['verdict_rules'][key], ood.VERDICT_RULES[key])
        self.assertNotIn('untouched', mod.DISCLAIMER)
        for words in ('20,000', '1,530', '65.35', 'D-126 item 2', 'D-129', 'about 0.06', 'whole sections'):
            self.assertIn(words, spec)
        after = mod.SPEC['one_shot']['refusals_still_possible_after_the_marker']
        self.assertTrue(after and all({'stage', 'refusal', 'why_not_earlier'} <= set(x) for x in after))

    def test_every_planned_sentence_is_primary_wherever_it_is_named(self):
        self.assertEqual(mod.POPULATIONS, (
            'primary', 'unread_by_mv42', 'read_by_mv42', 'primary_without_mv33_documents',
            'unread_by_mv42_without_mv33_documents'))
        self.assertEqual((mod.STRETCH_SEED, mod.RELABEL_SEED, mod.CONTRAST_SEEDS, mod.BOOTSTRAP_DRAWS),
                         (123000, 123050, (123170, 123171), 2000))
        populations = mod.SPEC['populations']
        self.assertTrue(populations['primary'].startswith('every planned sentence'))
        self.assertTrue(set(mod.POPULATIONS) <= set(populations))
        contrast = json.dumps(mod.SPEC['contrast'])
        for words in ('read minus unread', '123170', '123171', 'skipped and counted', 'read_sentences_score_higher',
                      'about 0.06', 'whole sections'):
            self.assertIn(words, contrast)
        record = json.loads(mod.RECORD.read_text())
        self.assertEqual((record['version'], record['supersedes_freeze_sha256']), (4, mod.SUPERSEDES))
        text = (mod.REPO / 'docs/discovery/d119-mv123-test-half-one-shot-eval-r313.md').read_text()
        for words in ('| `primary` | every planned sentence', 'unread_verdicts', 'read_sentences_score_higher',
                      'about `0.06`', 'D-129', 'D-172', 'D-161', 'MV-141', '0.0781', 'mv123b-r313'):
            self.assertIn(words, text)
        for held in (text, json.dumps(record), Path(mod.__file__).read_text()):
            self.assertNotIn('all_planned', held)
            self.assertNotIn('primary_in_sections', held)

    def test_the_runbook_gives_the_exact_form_of_the_decision(self):
        record = json.loads(mod.RECORD.read_text())
        text = (mod.REPO / 'docs/discovery/d119-mv123-test-half-one-shot-eval-r313.md').read_text()
        self.assertIn(f"- {mod.AUTHORIZING_SENTENCE.format(record['freeze_sha256'])}\n", text)
        self.assertIn('operator ruling via', text)
        self.assertRegex(text, r'[Ww]ithdraw[^\n]*delet[^\n]*origin/main')
        for line in record['step2_commands'].values():
            self.assertIn(line, text)


class Lock(Base):
    def stages(self, inputs):
        kw = self.kw()
        return {
            'open': lambda: mod.open_test_half(inputs, text_source=self.source, **kw),
            'predict': lambda: mod.predict(inputs, engine_factory=FakeEngine, **kw),
            'label': lambda: mod.label(inputs, reader='A', model='c0.gemma-26b', **kw),
            'evaluate': lambda: mod.evaluate(inputs, **kw)}

    def refused(self, inputs, pattern):
        self.source = self.text()
        for name, stage in self.stages(inputs).items():
            with self.subTest(stage=name), self.assertRaisesRegex(SystemExit, pattern):
                stage()
        self.assertEqual(self.source.events, [])
        self.assertEqual([p.name for p in self.out.iterdir()], ['freeze.json'])

    def test_refused_without_the_file(self):
        self.refused(self.frozen(), 'operator')

    def test_flag_environment_or_untracked_file_alone_does_not_open(self):
        inputs = self.frozen()
        path = self.repo / mod.AUTHORIZATION
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({'row': 'MV-123', 'authorizes': 'step2', 'decision': 'D-900',
                                    'freeze_sha256': mtm._sha256_file(self.out / 'freeze.json')}))
        with mock.patch.dict('os.environ', {'MV123_AUTHORIZED': '1', 'OPERATOR_AUTHORIZATION': 'yes'}):
            self.refused(inputs, 'operator')
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            mod.main(['open', '--authorized'])

    def test_refused_with_a_wrong_hash_decision_or_row(self):
        inputs = self.frozen()
        for change, pattern in (({'sha': '0' * 64}, 'freeze'), ({'decision': 'D-999'}, 'decision'),
                                ({'decision': 'D-899'}, 'operator ruling'), ({'row': 'MV-124'}, 'MV-123'),
                                ({'authorizes': True}, 'MV-123')):
            self.authorize(inputs, **change)
            self.refused(inputs, pattern)

    def test_a_decision_that_only_mentions_the_row_does_not_open_it(self):
        inputs = self.frozen()
        ruling = 'x (2026-12-20, operator ruling via loop-manager)'
        for number, heading, text in (
                # as D-126 on main: names the row, the half and the operator, and is the planner's
                ('D-126', 'what the one-shot `test_half` evaluation is measured against (MV-123) (2026-12-19, planner; '
                          'delegated, D-031)', f'- Step 2 stays the operator\'s.\n- {self.sentence()}'),
                ('D-910', ruling, '- MV-123 Step 2 is not to run before January.'),
                ('D-911', ruling, f'- {self.sentence("0" * 64)}'),
                ('D-912', ruling, f'- {self.sentence()[:-1]} once the page has been read.'),
                ('D-913', ruling, f'- The operator was asked to say "{self.sentence()}" and said no.'),
                ('D-914', ruling, f'- {self.sentence().lower()}'),
                ('D-915', 'MV-123: no operator ruling yet (2026-12-20, planner)', f'- {self.sentence()}')):
            self.decide(text, number, heading)
            self.authorize(inputs, decision=number, decided=False)
            with self.subTest(decision=number):
                self.refused(inputs, 'operator ruling via')

    def test_the_sentence_does_not_count_in_code_comment_or_quote(self):
        inputs = self.frozen()
        said = self.sentence()
        for n, (name, text) in enumerate({
                'fence': f'Not given yet:\n\n```text\n- {said}\n```',
                'tilde fence': f'~~~\n- {said}\n~~~',
                'fence with a shorter one in it': f'````\n```\n- {said}\n```\n````',
                'fence with a line that does not close it': f'```\n```text\n- {said}\n```',
                'fence with an indented line that does not close it': f'```\n    ```\n- {said}\n```',
                'fence with a line after a tab that does not close it': f'```\n\t```\n- {said}\n```',
                'fence in a bullet, closed at the margin': f'- x\n\n  ```\n  y\n```\n- {said}\n```',
                'fence left open': f'```\n- {said}',
                'fence behind a carriage return': f'x\r```\n- {said}\n```',
                'under another heading, indented': f'No.\n\n  ## D-1 — x\n- {said}',
                'indented code': f'Not given yet:\n\n    - {said}',
                'inline code': f'- `{said}`',
                'comment': f'<!--\n- {said}\n-->',
                'comment on one line': f'<!-- \n\n- {said} -->',
                'comment opened behind text': f'Wait. <!-- not yet\n- {said}\n-->',
                'comment opened again': f'<!-- a --> <!-- b\n- {said}\n-->',
                'quote': f'> - {said}',
                'quote of plain text': f'> {said}',
                'quote that runs on': f'> He was asked to say\n{said}',
                'quote in a bullet': f'- > {said}'}.items()):
            number = f'D-9{n + 30}'
            path = self.repo / 'docs/decisions.md'
            held = path.read_text()
            self.decide(text, number)
            self.authorize(inputs, decision=number, decided=False)
            with self.subTest(form=name), self.assertRaisesRegex(SystemExit, 'operator ruling via'):
                mod.authorization(self.digest())
            path.write_text(held)

    def test_a_whole_decision_in_code_or_comment_does_not_count(self):
        inputs = self.frozen()
        path = self.repo / 'docs/decisions.md'
        held = path.read_text()
        whole = (f'## D-960 — MV-123 may run (2026-12-20, operator ruling via loop-manager)\n\n'
                 f'- {self.sentence()}\n')
        for before, after in (('```text\n', '```\n'), ('<!--\n', '-->\n')):
            path.write_text(f'{held}\n## D-959 — what it would look like\n\n{before}{whole}{after}')
            self.authorize(inputs, decision='D-960', decided=False)
            with self.subTest(before=before), self.assertRaisesRegex(SystemExit, 'decision'):
                mod.authorization(self.digest())

    def test_code_comment_and_quote_beside_the_sentence_do_no_harm(self):
        inputs = self.frozen()
        self.decide(f'```sh\necho x\n```\n\n<!-- a note -->\n\n> "yes"\n\n- {self.sentence()}\n\n'
                    '~~~\nmore\n~~~', 'D-961')
        self.authorize(inputs, decision='D-961', decided=False)
        self.assertEqual(mod.authorization(self.digest())['decision'], 'D-961')

    def test_deleting_the_file_on_origin_main_withdraws_the_authorization(self):
        inputs = self.frozen()
        self.authorize(inputs)
        self.assertEqual(mod.authorization(self.digest())['decision'], 'D-900')
        head = subprocess.run(['git', '-C', str(self.repo), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              check=True).stdout.strip()
        git(self.repo, 'rm', '-q', mod.AUTHORIZATION)
        self.commit()
        git(self.repo, 'checkout', '-q', '--detach', head)  # the checkout that runs Step 2 still holds it
        self.refused(inputs, 'origin/main')

    def test_file_and_decision_must_stand_on_origin_main_too(self):
        inputs = self.frozen()
        self.authorize(inputs, pushed=False)
        self.refused(inputs, 'origin/main')
        git(self.repo, 'update-ref', 'refs/remotes/origin/main', 'HEAD')
        self.assertEqual(mod.authorization(self.digest())['decision'], 'D-900')
        self.authorize(inputs, note='reworded', pushed=False)
        self.refused(inputs, 'origin/main')
        # the file on main, its decision only here
        git(self.repo, 'update-ref', 'refs/remotes/origin/main', 'HEAD')
        self.decide(f'- {self.sentence()}', 'D-920')
        self.authorize(inputs, decision='D-920', pushed=False)
        head = subprocess.run(['git', '-C', str(self.repo), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              check=True).stdout.strip()
        git(self.repo, 'checkout', '-q', 'HEAD~1', '--', 'docs/decisions.md')
        git(self.repo, 'commit', '-qm', 'main has the file, not the decision')
        git(self.repo, 'update-ref', 'refs/remotes/origin/main', 'HEAD')
        git(self.repo, 'checkout', '-q', '--detach', head)
        self.refused(inputs, 'decision')

    def test_git_variables_do_not_point_the_lock_at_another_clone(self):
        inputs = self.frozen()
        self.authorize(inputs)
        opened = self.repo
        self.repo = self.root / 'plain'
        (self.repo / 'docs').mkdir(parents=True)
        (self.repo / 'docs/decisions.md').write_text('## D-1 — nothing\n')
        git(self.repo, 'init', '-q')
        self.commit()
        with mock.patch.dict(os.environ, {'GIT_DIR': str(opened / '.git'), 'GIT_WORK_TREE': str(opened)}):
            self.refused(inputs, 'operator')

    def test_the_text_reader_checks_the_lock_itself(self):
        inputs = self.frozen()
        with mock.patch.object(mz, 'read_membership', side_effect=AssertionError('the store was read')):
            for prepare, pattern in ((lambda: None, 'operator'), (lambda: self.authorize(inputs), 'marker')):
                prepare()
                reader = mod.CorpusText(self.root, self.out)
                reader.record, reader.paths = {}, {'membership': 'm', 'frame.jsonl': 'f'}
                with self.assertRaisesRegex(SystemExit, pattern):
                    reader.sections([(test_doc(0), 's0')])

    def test_after_the_run_the_text_reader_reads_nothing_more(self):
        self.opened()
        reader = mod.CorpusText(self.root, self.out)
        reader.record, reader.paths = {}, {'membership': 'm', 'frame.jsonl': 'f'}
        with self.assertRaisesRegex(SystemExit, 'marker'):
            reader.sections([(test_doc(0), 's0')])

    def test_another_output_folder_is_refused_by_every_stage(self):
        inputs, _, _ = self.opened()
        other = self.root / 'other'
        other.mkdir()
        (other / 'freeze.json').write_bytes((self.out / 'freeze.json').read_bytes())
        self.out = other
        self.refused(inputs, 'output folder')

    def test_a_null_role_cutoff_is_refused_before_the_marker(self):
        inputs = self.frozen(role_tau=None)
        self.authorize(inputs)
        self.refused_open(inputs, 'role cutoff')

    def test_an_unshown_head_is_refused_before_the_marker(self):
        inputs = self.frozen(shown_own=False)
        self.authorize(inputs)
        self.refused_open(inputs, 'shown')

    def test_another_bundle_is_refused_before_the_marker(self):
        inputs = mod.replace(self.frozen(), bundle_sha256='0' * 64)
        self.authorize(inputs)
        self.refused_open(inputs, 'bundle')

    def refused_open(self, inputs, pattern):
        source = self.text()
        with self.sets(), self.assertRaisesRegex(SystemExit, pattern):
            mod.open_test_half(inputs, text_source=source, **self.kw())
        self.assertFalse((self.out / 'opened.json').exists())
        self.assertNotIn('read', [e[0] for e in source.events])


class OneShot(Base):
    def test_marker_stands_before_the_first_read(self):
        inputs, source, summary = self.opened()
        self.assertEqual(source.events, [('check', False), ('read', True)])
        self.assertEqual(json.loads((self.out / 'freeze.json').read_text())['output_folder'], str(self.out))
        marker = json.loads((self.out / 'opened.json').read_text())
        self.assertEqual(marker['freeze_sha256'], mtm._sha256_file(self.out / 'freeze.json'))
        self.assertTrue(marker['opened_at'] and marker['tree'])
        self.assertEqual(summary['counts']['documents'], N_DOCS)
        self.assertEqual(summary['counts']['planned_sentences'], 84 * N_DOCS)
        self.assertEqual(summary['counts']['mv33_documents'], 3)
        counts = summary['counts']
        self.assertGreater(counts['read_by_mv42_sentences'], 0)
        self.assertEqual(counts['read_by_mv42_sentences'] + counts['unread_by_mv42_sentences'],
                         counts['planned_sentences'])
        self.assertIn('unread_in_sections_shown_to_mv42', counts)
        self.assertFalse([k for k in counts if 'primary' in k])

    def test_second_attempt_and_a_crash_after_the_marker_are_refused(self):
        inputs, _, _ = self.opened()
        with self.sets(), self.assertRaisesRegex(SystemExit, 'spent'):
            mod.open_test_half(inputs, text_source=self.text(), **self.kw())
        (self.out / 'run/open.json').unlink()
        with self.assertRaisesRegex(SystemExit, 'spent'):
            mod.predict(inputs, engine_factory=FakeEngine, **self.kw())

    def test_a_crash_while_reading_spends_the_shot(self):
        inputs = self.frozen()
        self.authorize(inputs)
        source = self.text()
        source.sections = mock.Mock(side_effect=OSError('disk'))
        with self.sets(), self.assertRaises(OSError):
            mod.open_test_half(inputs, text_source=source, **self.kw())
        with self.sets(), self.assertRaisesRegex(SystemExit, 'spent'):
            mod.open_test_half(inputs, text_source=self.text(), **self.kw())

    def test_a_marker_of_another_attempt_is_refused(self):
        inputs, _, _ = self.opened()
        path = self.out / 'opened.json'
        marker = json.loads(path.read_text())
        for key in ('freeze_sha256', 'tree'):
            path.write_text(json.dumps({**marker, key: 'f' * 40}))
            with self.subTest(key=key), self.assertRaisesRegex(SystemExit, 'another attempt'):
                mod.predict(inputs, engine_factory=FakeEngine, **self.kw())

    def test_a_training_document_in_test_half_is_refused_before_text(self):
        inputs = self.frozen(leak=True)
        self.authorize(inputs)
        source = self.text()
        with self.sets(), self.assertRaisesRegex(SystemExit, 'overlap'):
            mod.open_test_half(inputs, text_source=source, **self.kw())
        self.assertNotIn('read', [e[0] for e in source.events])
        self.assertFalse((self.out / 'opened.json').exists())

    def test_what_pinned_files_show_is_refused_before_the_marker(self):
        def order(change):
            def apply(inputs):
                path = inputs.dirs['mv40'] / 'freeze.json'
                held = json.loads(path.read_text())
                change(held['test']['order'])
                path.write_text(json.dumps(held))
            return apply

        def other_mv42(inputs):
            (inputs.dirs['mv42'] / 'freeze.json').write_text(json.dumps({'inputs_sha256': {'mv40_freeze': '0' * 64}}))

        def other_training(inputs):
            (inputs.dirs['mv135p'] / 'checkpoint/train_summary.json').write_text(
                json.dumps({'reference_units_sha256': '0' * 64}))
        for change, pattern in ((order(lambda its: its.__delitem__(slice(0, 2))), '28 documents'),
                                (other_mv42, 'MV-42'), (other_training, 'training units')):
            with self.subTest(pattern=pattern):
                inputs = self.fixture()
                change(inputs)
                mod.freeze(inputs, **self.kw())
                path = self.repo / 'docs/decisions.md'
                path.write_text('')
                self.authorize(inputs)
                source = self.text()
                with self.sets(), self.assertRaisesRegex(SystemExit, pattern):
                    mod.open_test_half(inputs, text_source=source, **self.kw())
                self.assertFalse((self.out / 'opened.json').exists())
                for folder in ('in', 'out'):
                    shutil.rmtree(self.root / folder)

    def test_a_section_equal_to_a_training_unit_is_left_out_before_the_plan(self):
        source = self.text()
        source.by_key[(test_doc(3), 's0')]['paragraphs'] = section('disc-0', 's0')['paragraphs']
        inputs, got = self.open_as_it_is(source)
        self.assertEqual(got['counts']['sections_left_out_for_training_text'], 1)
        plan = json.loads((self.out / 'run/eval_plan.json').read_text())
        self.assertNotIn((test_doc(3), 's0'), {(s['doc'], s['section']) for s in plan['stretches']})
        with contextlib.redirect_stdout(io.StringIO()):
            meta = mod.predict(inputs, engine_factory=FakeEngine, **self.kw())
        self.assertEqual(meta['isolation']['unit_overlap'], 0)

    def test_a_section_the_tokenizer_refuses_is_left_out_and_counted_by_reason(self):
        for error, reason, only_one in (
                (SystemExit('refused: a paragraph exceeds max_tokens'), 'encoder', False),
                (SystemExit('refused: a section cannot be cut within max_tokens'), 'encoder', False),
                (SystemExit('refused: tokenizer does not provide distinct start and separator tokens'), 'tokenizer',
                 False),
                (SystemExit('refused: section has no frame sentences'), 'tokenizer', True),
                (RuntimeError('odd text'), 'tokenizer', True)):
            with self.subTest(error=error):
                inputs = self.frozen()
                self.authorize(inputs)
                real, one = mts._tokenize_checked, (test_doc(0), 's0')

                def tokenize(sec, *rest):
                    if sec['doc'].startswith('locked') and ((sec['doc'], sec['section']) == one) is only_one:
                        raise error
                    return real(sec, *rest)
                with self.sets(), mock.patch.object(mts, '_tokenize_checked', tokenize):
                    got = mod.open_test_half(inputs, text_source=self.text(), **self.kw())
                n = 1 if only_one else 2 * N_DOCS - 1
                for name in ('encoder', 'tokenizer'):
                    self.assertEqual(got['counts'][f'sections_left_out_for_{name}'], n if name == reason else 0)
                self.assertEqual(got['cautions'], {
                    'share_of_sections_left_out': n / (2 * N_DOCS),
                    'over_10_percent_of_sections_left_out': not only_one,
                    'documents_without_a_section': 0 if only_one else N_DOCS - 1})
                for folder in ('in', 'out'):
                    shutil.rmtree(self.root / folder)

    def test_open_refuses_if_the_tokenizer_refuses_every_section(self):
        inputs = self.frozen()
        self.authorize(inputs)
        real = mts._tokenize_checked

        def tokenize(sec, *rest):
            if sec['doc'].startswith('locked'):
                raise SystemExit('refused: section has no frame sentences')
            return real(sec, *rest)
        with self.sets(), mock.patch.object(mts, '_tokenize_checked', tokenize), \
                self.assertRaisesRegex(SystemExit, 'no section'):
            mod.open_test_half(inputs, text_source=self.text(), **self.kw())

    def test_an_empty_plan_is_refused_by_name(self):
        source = self.text()
        for s in source.by_key.values():
            s['paragraphs'][0]['text'] = 'x' * (mod.MAX_ROLE_PROMPT_BYTES + 1)
        with self.assertRaisesRegex(SystemExit, 'no section'):
            self.open_as_it_is(source)

    def test_short_and_overlong_text_is_planned_by_rule(self):
        inputs = self.frozen()
        self.authorize(inputs)
        source = self.text()
        source.by_key[(test_doc(0), 's0')] = section(test_doc(0), 's0', 5)
        source.by_key[(test_doc(0), 's1')] = section(test_doc(0), 's1', 6)
        source.by_key[(test_doc(1), 's1')]['paragraphs'][0]['text'] = 'x' * (mod.MAX_ROLE_PROMPT_BYTES + 1)
        with self.sets():
            got = mod.open_test_half(inputs, text_source=source, **self.kw())
        self.assertEqual(got['counts']['sections_left_out_for_length'], 1)
        plan = json.loads((self.out / 'run/eval_plan.json').read_text())
        per_doc = {}
        for s in plan['stretches']:
            per_doc[s['doc']] = per_doc.get(s['doc'], 0) + s['n_sentences']
        self.assertEqual((per_doc[test_doc(0)], per_doc[test_doc(1)], per_doc[test_doc(2)]), (11, 45, 84))
        self.assertEqual(got['counts']['documents_short_of_84'], 2)
        self.assertEqual(got['cautions'], {'share_of_sections_left_out': 1 / (2 * N_DOCS),
                                           'over_10_percent_of_sections_left_out': False,
                                           'documents_without_a_section': 0})

    def test_a_section_the_encoder_cannot_take_is_left_out_before_the_plan(self):
        inputs = self.frozen()
        self.authorize(inputs)
        source = self.text()
        source.by_key[(test_doc(2), 's0')]['paragraphs'][0]['frame'][0] = 'k ' * 5000
        with self.sets():
            got = mod.open_test_half(inputs, text_source=source, **self.kw())
        self.assertEqual((got['counts']['sections_left_out_for_length'],
                          got['counts']['sections_left_out_for_encoder']), (0, 1))
        with contextlib.redirect_stdout(io.StringIO()):
            mod.predict(inputs, engine_factory=FakeEngine, **self.kw())

    def test_the_real_text_source_and_mv42_sets_on_an_invented_store(self):
        inputs = self.frozen()
        self.authorize(inputs)
        store, member, frame = self.root / 'store', [], []
        (store / 'converted').mkdir(parents=True)
        for d in range(N_DOCS):
            doc, lines = test_doc(d), []
            for k in range(SECTIONS):
                lines.append(f'# Heading {k}')
                for p in range(3):
                    texts = [f'{doc} s{k} kettle @{p * 15 + i}@ lantern.' for i in range(15)]
                    lines.append(' '.join(texts))
                    for i, t in enumerate(texts):
                        sid = f'{doc}-{k}-{p}-{i}'
                        frame.append({'sentence_id': sid, 'text': t, 'doc_id': doc, 'area': f'area-{d % 7}'})
                        member.append({'doc_id': doc, 'section_key': f's{k}', 'sentence_id': sid,
                                       'paragraph': 3 * k + p, 'paragraph_size_frame': 15,
                                       'source_section_index': k + 1})
            (store / 'converted' / doc).write_text('\n\n'.join(lines) + '\n')
            (store / 'converted' / f'{doc}.md').write_text('counted by the manifest')
        for name, rows in (('frame.jsonl', frame), ('membership.jsonl', member)):
            (store / name).write_text(''.join(json.dumps(x) + '\n' for x in rows))
        record = {'inputs': {
            'frame.jsonl': {'path': 'frame.jsonl', 'sha256': mtm._sha256_file(store / 'frame.jsonl')},
            'membership': {'path': 'membership.jsonl', 'sha256': mtm._sha256_file(store / 'membership.jsonl')},
            'converted_sources': {'path': str(store / 'converted'), 'base': 'absolute', 'files': N_DOCS,
                                  'manifest_sha256': moves_paragraphs.sources_manifest(store / 'converted')}}}
        sizes = {1: dict(stretches=58, sentences=1160, sections=58, documents=29),
                 2: dict(stretches=0, sentences=0, sections=0, documents=0)}
        with mock.patch.object(mz, 'load_record', return_value=record), mock.patch.object(ct, 'COUNTS', sizes), \
                mock.patch.object(ct, 'TARGETS', (1160, 1160)), mock.patch.object(ct, 'SECTIONS_IN_BOTH', 0):
            got = mod.open_test_half(inputs, text_source=mod.CorpusText(store, self.out), **self.kw())
        self.assertEqual((got['counts']['documents'], got['counts']['planned_sentences']), (N_DOCS, 84 * N_DOCS))
        rows = [json.loads(x) for x in (self.out / 'run/sections.jsonl').read_text().splitlines()]
        one = next(r for r in rows if (r['doc'], r['section']) == (test_doc(4), 's1'))
        self.assertEqual((one['heading'], one['area'], one['n_sentences']), ('Heading 1', 'area-4', 45))
        self.assertEqual([s for p in one['paragraphs'] for s in p['frame']],
                         [f'{test_doc(4)} s1 kettle @{i}@ lantern.' for i in range(45)])
        population = json.loads((self.out / 'run/population.json').read_text())
        self.assertTrue(all(p['read_by_mv42'] == (p['index'] < 20) for p in population))

    def test_a_changed_store_is_refused_before_the_marker(self):
        inputs = self.frozen()
        self.authorize(inputs)
        (self.root / 'frame.jsonl').write_text('x')
        record = {'inputs': {'frame.jsonl': {'path': 'frame.jsonl', 'sha256': '0' * 64}}}
        with mock.patch.object(mz, 'load_record', return_value=record), \
                mock.patch.object(mod.CorpusText, 'NAMES', ('frame.jsonl',)), self.sets(), \
                self.assertRaisesRegex(SystemExit, 'differs from the record'):
            mod.open_test_half(inputs, text_source=mod.CorpusText(self.root, self.out), **self.kw())
        self.assertFalse((self.out / 'opened.json').exists())


class Preflight(Base):
    def test_before_the_operators_word_it_checks_what_needs_none_and_says_what_waits(self):
        inputs = self.frozen()
        with mock.patch.object(mod, 'CorpusText', side_effect=AssertionError('text')), \
                mock.patch.object(ct, 'sets_of', side_effect=AssertionError('the test order')):
            for _ in range(3):
                got = mod.preflight(inputs, **self.kw())
        self.assertIs(got['ready'], False)
        self.assertIn('operator', got['waits_for'])
        self.assertEqual([p.name for p in self.out.iterdir()], ['freeze.json'])

    def test_with_it_everything_is_checked_and_no_text_read_any_number_of_times(self):
        inputs = self.frozen()
        self.authorize(inputs)
        source = self.text()
        with self.sets():
            for _ in range(2):
                self.assertIs(mod.preflight(inputs, text_source=source, **self.kw())['ready'], True)
        self.assertEqual({e[0] for e in source.events}, {'check'})
        self.assertEqual([p.name for p in self.out.iterdir()], ['freeze.json'])

    def test_preflight_and_open_refuse_the_same_things_before_the_marker(self):
        inputs = self.frozen()
        self.authorize(inputs)
        listed = lambda *ids: json.dumps({'data': [{'id': i} for i in ids]}).encode()
        for name, patch, pattern in (
                ('no key', mock.patch.object(FakeReader, 'key', None), 'key'),
                ('one reader missing', mock.patch.object(FakeReader, 'listing', listed('c0.gemma-26b')), 'qwen'),
                ('no list', mock.patch.object(FakeReader, 'listing', b'{"data": null}'), 'list of models'),
                ('gateway down', mock.patch.object(FakeReader, 'listing', v3run._TransientError('x')),
                 'list of models'),
                ('training venv', mock.patch.object(mod, '_ask_training_venv', side_effect=SystemExit('refused: venv')),
                 'venv'),
                ('other units there', mock.patch.object(mod, '_ask_training_venv', return_value={
                    'reference_units_sha256': '0' * 64, 'scored_sentences': 1, 'finite': True}), 'training units')):
            for stage in (mod.preflight, mod.open_test_half):
                source = self.text()
                with self.subTest(name=name, stage=stage.__name__), patch, self.sets(), \
                        self.assertRaisesRegex(SystemExit, pattern):
                    stage(inputs, text_source=source, **self.kw())
                self.assertFalse((self.out / 'opened.json').exists())
                self.assertNotIn('read', [e[0] for e in source.events])

    def test_the_bundle_probe_scores_an_invented_sentence_and_the_training_digest(self):
        inputs = self.frozen()
        got = mod.probe_bundle(inputs, engine_factory=FakeEngine)
        self.assertEqual(got['reference_units_sha256'], self.units_sha256)
        self.assertGreater(got['scored_sentences'], 0)

        class Broken(FakeEngine):
            def probabilities(self, net, units):
                return {h: [p * math.nan for p in its] for h, its in super().probabilities(net, units).items()}
        with self.assertRaisesRegex(SystemExit, 'finite'):
            mod.probe_bundle(inputs, engine_factory=Broken)


class Order(Base):
    def test_labels_are_refused_before_predictions(self):
        inputs, _, _ = self.opened()
        with mock.patch.object(v3run, 'LocalClient', FakeReader):
            for relabel in (False, True):
                with self.assertRaisesRegex(SystemExit, 'predictions'):
                    mod.label(inputs, reader='A', model='c0.gemma-26b', relabel=relabel, **self.kw())
        self.assertEqual(FakeReader.prompts, [])

    def test_predictions_are_refused_once_a_label_exists_and_never_overwritten(self):
        inputs, _, _ = self.opened()
        path = self.out / 'run/labels_A.jsonl'
        path.write_text('')
        with self.assertRaisesRegex(SystemExit, 'label'):
            mod.predict(inputs, engine_factory=FakeEngine, **self.kw())
        path.unlink()
        with contextlib.redirect_stdout(io.StringIO()) as said:
            meta = mod.predict(inputs, engine_factory=FakeEngine, **self.kw())
        self.assertIn(meta['predictions_sha256'], said.getvalue())
        with self.assertRaisesRegex(SystemExit, 'overwrite'):
            mod.predict(inputs, engine_factory=FakeEngine, **self.kw())

    def test_changed_predictions_are_refused(self):
        inputs, _, _ = self.predicted()
        with (self.out / 'run/predictions/predictions.npz').open('ab') as fh:
            fh.write(b'x')
        with self.assertRaisesRegex(SystemExit, 'predictions'):
            mod.label(inputs, reader='A', model='c0.gemma-26b', **self.kw())

    def test_only_the_named_readers_are_asked(self):
        inputs, _, _ = self.predicted()
        for alias in ('c0.qwen3.8-27b-hq', 'gemma-26b', 'minimax', 'c0.gemma-26b-x'):
            with self.subTest(alias=alias), self.assertRaisesRegex(SystemExit, 'reader A'):
                mod.label(inputs, reader='A', model=alias, **self.kw())


class Run(Base):
    def test_the_whole_run_and_its_guards(self):
        inputs, meta, _ = self.predicted()
        with self.assertRaisesRegex(SystemExit, 'not finished'):
            mod.evaluate(inputs, **self.kw())
        shared = ood.verify_freeze
        self.label_all(inputs)
        self.assertIs(ood.verify_freeze, shared)  # only a private copy was changed
        scheme = mod.build_d161_scheme()
        for rule in (v3.OWN_WORK_RULE, d132.TIE_BREAKERS[0][2], scheme['marks'][0]['test'],
                     d135.OWN_CONCLUSION['test']):
            self.assertTrue(any(rule in p for p in FakeReader.prompts))
        dropped_tests = [m['test'] for m in v3.build_v3_scheme()['marks']
                         if m['name'] in ('scope_or_limitation', 'boosted')] + [d132.CERTAINTY_MARK['test']]
        for q in dropped_tests:
            self.assertFalse(any(f'Question: {q}' in p for p in FakeReader.prompts))
        with self.assertRaisesRegex(SystemExit, 'complete'):
            mod.label(inputs, reader='A', model='c0.gemma-26b', **self.kw())
        with mock.patch.object(mod, 'BOOTSTRAP_DRAWS', 20):
            got = mod.evaluate(inputs, **self.kw())
        self.assertEqual(set(got['readings']), set(mod.POPULATIONS))
        readings = got['readings']
        primary = readings['primary']
        self.assertEqual(primary['n_sentences'], 84 * N_DOCS)
        self.assertEqual(readings['read_by_mv42']['n_sentences'] + readings['unread_by_mv42']['n_sentences'],
                         84 * N_DOCS)
        self.assertGreater(readings['read_by_mv42']['n_sentences'], 0)
        for name in ('primary', 'unread_by_mv42'):
            self.assertEqual(readings[f'{name}_without_mv33_documents']['n_documents'], N_DOCS - 3)
        want = {'reader_agreement_verdict': 'ood_teachers_reliable', 'role_verdict': 'strong_ood_generalization',
                'marks_verdict': 'all_7_passing_marks_generalize', 'read_sentences_score_higher': False}
        self.assertEqual((got['verdicts'], got['unread_verdicts']), (want, want))  # the caution travels with both
        self.assertEqual((got['verdicts_from'], got['unread_verdicts_from']), ('primary', 'unread_by_mv42'))
        self.assertIs(got['cautions']['read_sentences_score_higher'], False)
        self.assertEqual(got['contrast']['role_kappa']['difference'], 0.0)
        self.assertEqual(got['contrast']['reader_role_kappa']['skipped_draws'], 0)
        self.assertEqual(set(primary['marks']), set(mod.MARKS))
        self.assertIn(d135.CANDIDATE, primary['marks'])
        self.assertNotIn('epistemic_certainty', primary)
        self.assertNotIn('scope_or_limitation', json.dumps(got['readings']))
        self.assertEqual(got['predictions_sha256'], meta['predictions_sha256'])
        self.assertIn('table_sha256', got)
        cutoff = primary['role_cutoff']
        self.assertEqual((cutoff['tau'], cutoff['coverage'], cutoff['error_accepted']), (0.5, 1.0, 0.0))
        self.assertIn('lo', cutoff['coverage_ci'])
        self.assertNotEqual(primary['calibration']['role']['raw']['nll'],
                            primary['calibration']['role']['with_temperature']['nll'])
        with self.assertRaisesRegex(SystemExit, 'overwrite'):
            mod.evaluate(inputs, **self.kw())
        log = [json.loads(x) for x in (self.out / 'run/stages.jsonl').read_text().splitlines() if x]
        self.assertIn('some/served-file', json.dumps(log))

    def first_chunk(self):
        st = json.loads((self.out / 'run/eval_plan.json').read_text())['stretches'][5]
        return f"{st['doc']} {st['section']} kettle @{st['start']}@"

    def finish(self, inputs, limit=10):
        """Passes until every stage has nothing left to ask; how many each stage took."""
        took = {}
        for stage in mod.LABEL_STAGES:
            for n in range(1, limit + 1):
                try:
                    self.one_pass(inputs, *stage)
                except SystemExit:
                    break
                took[stage] = n
        return took

    def test_one_chunk_that_always_fails_does_not_block_the_evaluation(self):
        # the last four: an answer nested too deeply for the JSON parser, and what else a request or a parser may raise
        for how, error in (('http 400', None), ('timeout', None), ('malformed', None), ('digits', None),
                           (RecursionError('nested'), None), (MemoryError(), None),
                           ('breaks the parser', RuntimeError('x')), ('breaks the parser', RecursionError('x')),
                           ('breaks the parser', MemoryError())):
            with self.subTest(how=how, error=error), \
                    breaking_parser(error) if error else contextlib.nullcontext():
                inputs, _, _ = self.predicted()
                FakeReader.failing = {self.first_chunk(): how}
                took = self.finish(inputs)
                self.assertEqual((took['label', 'A'], took['label', 'B']), (mod.MAX_ATTEMPTS, mod.MAX_ATTEMPTS))
                with mock.patch.object(mod, 'BOOTSTRAP_DRAWS', 5):
                    got = mod.evaluate(inputs, **self.kw())
                failed = got['failed_chunks']['label A']
                self.assertEqual((failed['chunks'], failed['attempts_allowed']), (1, mod.MAX_ATTEMPTS))
                self.assertEqual(len(failed['reasons']), 1)
                self.assertGreaterEqual(got['verdict_metrics']['reader_coverage'], 0.95)
                self.assertEqual(got['verdicts']['role_verdict'], 'strong_ood_generalization')
                FakeReader.failing = {}
                for folder in ('in', 'out'):
                    shutil.rmtree(self.root / folder)

    def test_too_many_failed_chunks_read_reference_incomplete(self):
        for how in ({'break_at': 44}, {'failing': {'locked-': 'http 400'}}):  # some chunks; every chunk
            with self.subTest(how=how):
                inputs, _, _ = self.predicted()
                for name, value in how.items():
                    setattr(FakeReader, name, value)
                self.finish(inputs)
                with mock.patch.object(mod, 'BOOTSTRAP_DRAWS', 5):
                    got = mod.evaluate(inputs, **self.kw())
                for name in ('verdicts', 'unread_verdicts'):
                    self.assertEqual({v for k, v in got[name].items() if k.endswith('_verdict')},
                                     {'reference_incomplete'})
                FakeReader.break_at, FakeReader.failing = None, {}
                for folder in ('in', 'out'):
                    shutil.rmtree(self.root / folder)

    def test_a_gateway_outage_uses_no_attempt(self):
        inputs, _, _ = self.predicted()
        for stage in (('label', 'A'), ('relabel', 'A')):
            with self.subTest(stage=stage):
                FakeReader.down = True
                for _ in range(mod.MAX_ATTEMPTS + 1):
                    self.assertGreater(self.one_pass(inputs, *stage)['open_chunks'], 0)
                with self.assertRaisesRegex(SystemExit, 'not finished'):
                    mod.evaluate(inputs, **self.kw())
                FakeReader.down = False
                got = self.one_pass(inputs, *stage)
                self.assertEqual((got['failed_chunks'], got['open_chunks']), (0, 0))

    def test_a_gateway_that_goes_away_in_the_middle_costs_the_rest_no_attempt(self):
        inputs, _, _ = self.predicted()
        for _ in range(mod.MAX_ATTEMPTS + 1):
            FakeReader.down_after = len(FakeReader.prompts) + 50
            got = self.one_pass(inputs, 'label', 'A')
            self.assertGreater(got['answered_chunks'], 0)
            self.assertEqual(got['failed_chunks'], 0)
        FakeReader.down_after = None
        self.assertEqual(self.one_pass(inputs, 'label', 'A')['open_chunks'], 0)

    def test_an_outage_that_ends_inside_a_pass_uses_no_attempt(self):
        inputs, _, _ = self.predicted()
        hit = {f"{c['doc']} {c['section']} kettle @{c['start']}@": 'outage'
               for st in json.loads((self.out / 'run/eval_plan.json').read_text())['stretches'][4:8]
               for c in ood._stretch_to_subchunks(st)}
        for stage in mod.LABEL_STAGES:
            with self.subTest(stage=stage):
                FakeReader.failing = hit
                for _ in range(mod.MAX_ATTEMPTS + 1):  # the same chunks each time, and the rest is answered
                    got = self.one_pass(inputs, *stage)
                    self.assertGreater(got['answered_chunks'], 0)
                    self.assertEqual(got['failed_chunks'], 0)
                    self.assertEqual(got['failures_not_counted'], got['open_chunks'])
                    if not got['open_chunks']:  # no relabelled chunk was hit
                        break
                FakeReader.failing = {}
                if got['open_chunks']:
                    got = self.one_pass(inputs, *stage)
                self.assertEqual((got['failed_chunks'], got['open_chunks']), (0, 0))
        with mock.patch.object(mod, 'BOOTSTRAP_DRAWS', 5):
            self.assertEqual(mod.evaluate(inputs, **self.kw())['verdict_metrics']['reader_coverage'], 1.0)

    def test_the_control_question_comes_right_after_the_failed_request(self):
        inputs, _, _ = self.predicted()
        FakeReader.failing = {self.first_chunk(): 'http 400'}
        for stage in (('label', 'A'), ('label', 'B')):
            with self.subTest(stage=stage):
                FakeReader.prompts = []
                self.one_pass(inputs, *stage)
                asked = [i for i, p in enumerate(FakeReader.prompts) if p == mod.CONTROL_PROMPT]
                self.assertEqual(len(asked), v3run.MAX_PARSE_ATTEMPTS)
                for i in asked:
                    self.assertIn(self.first_chunk(), FakeReader.prompts[i - 1])

    def test_an_error_that_is_not_the_requests_or_the_parsers_stops_the_pass_and_counts_nothing(self):
        inputs, _, _ = self.predicted()
        for patch, error in ((mock.patch.object(mod, 'build_d161_scheme', side_effect=RuntimeError('a bug')),
                              RuntimeError),
                             (mock.patch.object(ood, '_active_lease_id', side_effect=OSError('disk')), OSError)):
            with self.subTest(error=error), patch, self.assertRaises(error):
                self.one_pass(inputs, 'label', 'A')
            self.assertEqual((self.out / 'run/labels_A.jsonl').read_text()
                             if (self.out / 'run/labels_A.jsonl').exists() else '', '')
        self.assertEqual(self.one_pass(inputs, 'label', 'A')['open_chunks'], 0)

    def with_a_bad_section(self, everywhere=False):
        """Predictions from a bundle that gives one section a probability that is not finite."""
        inputs, _, _ = self.opened()
        plan = json.loads((self.out / 'run/eval_plan.json').read_text())['stretches']
        units = [json.loads(x) for x in (self.out / 'run/units.jsonl').read_text().splitlines()]
        at = next(i for i, st in enumerate(plan) if st['n_sentences'] < SENTS)  # its bad sentence is not a planned one
        outside = next(i for i in range(SENTS) if not plan[at]['start'] <= i < plan[at]['end'])

        class Bad(FakeEngine):
            def probabilities(self, net, its):
                out = super().probabilities(net, its)
                if everywhere or its == units[at]:
                    out['hedged'][0][outside, 1] = math.nan
                return out
        section_of = lambda st: (st['doc'], st['section'])
        n = sum(st['n_sentences'] for st in plan if section_of(st) == section_of(plan[at]))
        with contextlib.redirect_stdout(io.StringIO()):
            return inputs, n, mod.predict(inputs, engine_factory=Bad, **self.kw())

    def test_a_section_without_finite_probabilities_is_left_out_and_counted(self):
        inputs, n, meta = self.with_a_bad_section()
        self.assertEqual((meta['sections_left_out'], meta['sentences_left_out']), (1, n))
        self.label_all(inputs)
        with mock.patch.object(mod, 'BOOTSTRAP_DRAWS', 5):
            got = mod.evaluate(inputs, **self.kw())
        self.assertEqual(got['readings']['primary']['n_sentences'], 84 * N_DOCS - n)
        self.assertEqual(got['counts']['sections_left_out_for_probabilities'], 1)
        self.assertEqual(got['counts']['sentences_left_out_for_probabilities'], n)
        self.assertEqual(got['cautions']['share_of_sections_left_out'], 1 / (2 * N_DOCS))
        self.assertEqual(got['verdicts']['role_verdict'], 'strong_ood_generalization')

    def test_predict_refuses_if_no_section_has_finite_probabilities(self):
        with self.assertRaisesRegex(SystemExit, 'no section'):
            self.with_a_bad_section(everywhere=True)
        self.assertFalse((self.out / 'run/predictions').exists())

    def test_a_killed_pass_and_a_torn_line_can_be_finished(self):
        inputs, _, _ = self.predicted()
        real = FakeReader.chat

        def killed(reader, *a, **kw):
            if len(FakeReader.prompts) > 40:
                raise KeyboardInterrupt
            return real(reader, *a, **kw)
        for stage, name in ((('label', 'A'), 'labels_A'), (('relabel', 'A'), 'relabel_A')):
            with self.subTest(stage=stage):
                FakeReader.prompts = []
                with mock.patch.object(FakeReader, 'chat', killed), self.assertRaises(KeyboardInterrupt):
                    self.one_pass(inputs, *stage)
                with (self.out / f'run/{name}.jsonl').open('a') as fh:
                    fh.write('{"chunk_id": "torn')
                with (self.out / 'run/stages.jsonl').open('a') as fh:
                    fh.write('{"event": "pass", "stage')
                self.assertEqual(self.one_pass(inputs, *stage)['open_chunks'], 0)

    def test_what_the_gateway_says_of_the_model_never_stops_a_stage(self):
        inputs, _, _ = self.predicted()
        replies = (b'{"data": null}', b'null', b'[1]', b'\xff\xfe', b'{"data": [{"id": "c0.gemma-26b", "x": NaN}]}',
                   b'{"data": [{"id": "c0.gemma-26b", "x": "\\ud800"}]}', RuntimeError('odd'),
                   v3run._TransientError('x'))
        for reply in replies:
            with self.subTest(reply=reply), mock.patch.object(FakeReader, 'listing', reply):
                json.dumps(mod._served(FakeReader(), 'c0.gemma-26b'), allow_nan=False)
        with mock.patch.object(FakeReader, 'listing', replies[0]):
            self.assertEqual(self.one_pass(inputs, 'label', 'A')['open_chunks'], 0)
        with mock.patch.object(mod, '_served', side_effect=RuntimeError('killed here')), \
                self.assertRaises(RuntimeError):
            self.one_pass(inputs, 'relabel', 'A')
        with self.assertRaisesRegex(SystemExit, 'complete'):  # the pass was logged before the gateway was asked
            self.one_pass(inputs, 'relabel', 'A')


class Verdicts(unittest.TestCase):
    GOOD = {'test_half_documents': 29, 'document_overlap': 0, 'section_overlap': 0, 'unit_overlap': 0,
            'i9_violations': 0, 'reader_coverage': 0.98, 'n_agreed_roles': 1000, 'reader_role_kappa': 0.6,
            'reader_role_kappa_ci_lo': 0.5, 'outside_rate': 0.15, 'role_kappa': 0.65, 'role_kappa_ci_lo': 0.60,
            'mark_kappas_050': {m: 0.60 for m in ood.PASSING_MARKS}}

    def read(self, **change):
        return mod.evaluate_verdicts({**self.GOOD, **change})

    def test_every_branch(self):
        self.assertEqual(self.read(), {
            'reader_agreement_verdict': 'ood_teachers_reliable', 'role_verdict': 'strong_ood_generalization',
            'marks_verdict': 'all_7_passing_marks_generalize'})
        marks = lambda n: {m: 0.6 if i < n else 0.59 for i, m in enumerate(ood.PASSING_MARKS)}
        for key, change, want in (
                ('reader_agreement_verdict', {'outside_rate': 0.16}, 'ood_teachers_moderate'),
                ('reader_agreement_verdict', {'reader_role_kappa_ci_lo': 0.4, 'reader_role_kappa': 0.44},
                 'ood_teachers_unreliable_on_ood'),
                ('role_verdict', {'role_kappa_ci_lo': 0.59}, 'moderate_ood_generalization'),
                ('role_verdict', {'role_kappa': 0.54}, 'weak_ood_generalization'),
                ('marks_verdict', {'mark_kappas_050': marks(6)}, 'majority_passing_marks_generalize'),
                ('marks_verdict', {'mark_kappas_050': marks(5)}, 'majority_passing_marks_generalize'),
                ('marks_verdict', {'mark_kappas_050': marks(4)}, 'marks_degrade_strongly_ood')):
            with self.subTest(change=change):
                self.assertEqual(self.read(**change)[key], want)

    def test_whole_run_branches(self):
        for change, want in (({'n_agreed_roles': 999}, 'underpowered'),
                             ({'reader_coverage': 0.949}, 'reference_incomplete'),
                             ({'document_overlap': 1}, 'isolation_violated'),
                             ({'test_half_documents': 28}, 'isolation_violated')):
            with self.subTest(change=change):
                self.assertEqual(set(self.read(**change).values()), {want})

    def test_the_floor_is_the_only_condition_the_unread_verdicts_drop(self):
        read = lambda **change: mod.evaluate_verdicts({**self.GOOD, 'n_agreed_roles': 10, **change}, floor=False)
        self.assertEqual(read(), self.read())
        self.assertEqual(set(read(reader_coverage=0.949).values()), {'reference_incomplete'})
        self.assertEqual(set(read(unit_overlap=1).values()), {'isolation_violated'})
        self.assertEqual(read(role_kappa=0.54)['role_verdict'], 'weak_ood_generalization')

    def test_fails_closed(self):
        worst = {'reader_agreement_verdict': 'ood_teachers_unreliable_on_ood',
                 'role_verdict': 'weak_ood_generalization'}
        for bad in BAD:
            for key, verdict in (('reader_role_kappa', 'reader_agreement_verdict'),
                                 ('reader_role_kappa_ci_lo', 'reader_agreement_verdict'),
                                 ('outside_rate', 'reader_agreement_verdict'),
                                 ('role_kappa', 'role_verdict'), ('role_kappa_ci_lo', 'role_verdict')):
                with self.subTest(bad=bad, key=key):
                    self.assertEqual(self.read(**{key: bad})[verdict], worst[verdict])
            with self.subTest(bad=bad):
                self.assertEqual(self.read(mark_kappas_050={m: bad for m in ood.PASSING_MARKS})['marks_verdict'],
                                 'marks_degrade_strongly_ood')
                self.assertEqual(set(self.read(n_agreed_roles=bad).values()), {'underpowered'})
                self.assertEqual(set(self.read(reader_coverage=bad).values()), {'reference_incomplete'})
                self.assertEqual(set(self.read(unit_overlap=bad).values()), {'isolation_violated'})
        self.assertEqual(set(mod.evaluate_verdicts({}).values()), {'isolation_violated'})

    def test_extra_marks_never_reach_the_7_mark_verdict(self):
        marks = {**self.GOOD['mark_kappas_050'], 'states_own_conclusion': 0.0, 'epistemic_certainty': 0.0}
        self.assertEqual(self.read(mark_kappas_050=marks), self.read())


class Contrast(unittest.TestCase):
    def rows(self, *, model=(0, 0), readers=(0, 0), docs=12, one_sided=0):
        """40 sentences a document, half of them read by MV-42. ``model`` and ``readers`` say every how many sentences
        the model errs and the readers differ, first on the read half and then on the unread; 0 is never. The first
        ``one_sided`` documents hold read sentences only."""
        rows, read, p = [], [], []
        for d in range(docs):
            for i in range(40):
                was_read = i < 20 or d < one_sided
                side, true = int(not was_read), i % 9
                differ = readers[side] and i % readers[side] == 0
                said = (true + 1) % 9 if model[side] and i % model[side] == 1 else true
                names = mod.ROLE_CLASSES[true], mod.ROLE_CLASSES[(true + 1) % 9 if differ else true]
                rows.append({'doc': f'd{d}', 'role': dict(zip('AB', names)), 'teacher_complete': True,
                             'agreed_role': None if differ else names[0]})
                read.append(was_read)
                p.append(np.where(np.arange(9) == said, 0.8, 0.025))
        return rows, {'role': np.array(p)}, np.array(read)

    def contrast(self, draws=200, **kw):
        with mock.patch.object(mod, 'BOOTSTRAP_DRAWS', draws):
            return mod._contrast(*self.rows(**kw))

    def test_either_contrast_above_zero_sets_the_caution(self):
        for kw, want in (({}, False), ({'model': (0, 4)}, True), ({'model': (4, 0)}, False),
                         ({'readers': (0, 4)}, True), ({'readers': (4, 0)}, False),
                         ({'model': (4, 0), 'readers': (0, 4)}, True)):
            with self.subTest(**kw):
                got, caution = self.contrast(**kw)
                self.assertIs(caution, want)
                for one in got.values():
                    self.assertAlmostEqual(one['difference'], one['read'] - one['unread'])

    def test_both_sides_come_from_the_same_whole_document_draws_with_the_frozen_seeds(self):
        rows, raw, read = self.rows(model=(5, 3), readers=(4, 7))
        with mock.patch.object(ood, '_cluster_bootstrap_ci', wraps=ood._cluster_bootstrap_ci) as ci, \
                mock.patch.object(mod, 'BOOTSTRAP_DRAWS', 50):
            got, _ = mod._contrast(rows, raw, read)
        self.assertEqual([c.kwargs['seed'] for c in ci.call_args_list], [123170, 123171])
        self.assertEqual([list(c.args[0]) for c in ci.call_args_list], [[r['doc'] for r in rows]] * 2)
        place = {r: i for i, r in enumerate(mod.ROLE_CLASSES)}
        a, b = (np.array([place[r['role'][x]] for r in rows]) for x in 'AB')

        def difference(idx):
            return ood._cohen_kappa(a[idx[read[idx]]], b[idx[read[idx]]], 9) \
                - ood._cohen_kappa(a[idx[~read[idx]]], b[idx[~read[idx]]], 9)
        want = ood._cluster_bootstrap_ci([r['doc'] for r in rows], difference, draws=50, seed=123171)
        self.assertEqual({k: got['reader_role_kappa']['ci'][k] for k in ('lo', 'hi')},
                         {k: want[k] for k in ('lo', 'hi')})

    def test_undefined_draws_are_skipped_and_counted(self):
        got, caution = self.contrast(docs=2, one_sided=1)  # a draw of the first document alone has no unread side
        for one in got.values():
            self.assertTrue(0 < one['skipped_draws'] < 200)
            self.assertEqual(one['skipped_draws'] + one['ci']['n_valid_draws'], 200)
        self.assertIs(caution, False)
        got, caution = self.contrast(docs=2, one_sided=2)
        self.assertEqual(got['role_kappa']['skipped_draws'], 200)
        self.assertIsNone(caution)  # no interval: neither true nor false


class Runbook(unittest.TestCase):
    CLAIM = re.compile(r'^(?P<name>[a-z0-9._-]+)(?:#(?P<dev>\d+))?(?:=(?P<key>[A-Za-z0-9._:/@+-]+))?'
                       r'(?::(?P<amt>\d+(?:\.\d+)?)(?P<unit>GB|gb|G)?)?$')  # CLAIM_RE of gpuqueue/core.py

    def test_commands(self):
        commands = mod.step2_commands()
        self.assertEqual(list(commands), ['verify_freeze', 'preflight', 'open', 'predict', 'label_A', 'label_B',
                                          'evaluate'])
        for name, line in commands.items():
            with self.subTest(name=name):
                claims = re.findall(r' -c (\S+)(?= )', line.split(' -- ')[0])
                self.assertTrue(claims and all(self.CLAIM.match(c) for c in claims), claims)
                self.assertRegex(line, r' -e \d+[mh]')
                self.assertIn('-n "embed-write ', line)
                cpu = next(c.split(':')[1] for c in claims if c.startswith('cpu:'))
                self.assertIn(f'OMP_NUM_THREADS={cpu}', line)
                self.assertNotIn('gpu.a2000#3', line)
                self.assertNotIn('worktrees', line)
                subprocess.run(['bash', '-n', '-c', line], check=True)
                words = shlex.split(line)
                if 'bash' in words:  # the inner script, as bash will get it
                    subprocess.run(['bash', '-n', '-c', words[words.index('bash') + 2]], check=True)
        for name in ('label_A', 'label_B'):
            self.assertIn('/api/models/unload/', commands[name])
            self.assertIn('"$GQ_MODEL"', commands[name])
            self.assertNotIn('label-certainty', commands[name])


if __name__ == '__main__':
    unittest.main()
