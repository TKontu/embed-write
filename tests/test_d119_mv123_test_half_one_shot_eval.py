"""Tests for MV-123 Step 1 (D-119): the frozen, locked one-shot evaluation harness. Synthetic fixtures only.

No test opens a private file. A fake text source, a fake engine and a fake local reader stand in for the corpus, the
GPU and the gateway; the prompts, parser, planner, agreement rule and verdict rules are the pinned ones.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
import re
import shlex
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
from experiments import d112_v4_hybrid_scheme as v4
from experiments import d116_public_ood_eval as ood
from experiments import d119_mv122_production_checkpoint as mv122
from experiments import move_tagger_multi as mtm
from experiments import moves_paragraphs
from experiments import moves_zones as mz

N_DOCS, SECTIONS, SENTS = 29, 2, 45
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


def git(repo, *args):
    subprocess.run(['git', '-C', str(repo), '-c', 'user.name=t', '-c', 'user.email=t@example.invalid',
                    '-c', 'commit.gpgsign=false', *args], check=True, capture_output=True)


def write_bundle(folder, *, role_tau=0.5):
    folder.mkdir(parents=True)
    (folder / 'model.safetensors').write_text('weights')
    calibration = {
        'temperatures': {h: 1.5 for h in mv122.HEADS}, 'role_accept_tau': role_tau,
        'mark_thresholds': {m: 0.4 for m in mv122.MARKS},
        'heads': {'role': {'nested_triage': {'coverage': 0.63, 'error_all': 0.2, 'error_accepted': 0.1014}}}}
    (folder / 'calibration.json').write_text(json.dumps(calibration))
    manifest = {
        'schema': mv122.BUNDLE_SCHEMA, 'roles': list(mv122.ROLES), 'marks': list(mv122.MARKS),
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
        out = {h: [] for h in mv122.HEADS}
        for u in units:
            n = len(u['marks'])
            at = np.arange(u['local_span'][0], u['local_span'][0] + n)
            for h in mv122.HEADS:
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

    def __init__(self, base_url=None):
        self.ep = {'v1': 'http://127.0.0.1:1/v1', 'root': 'http://127.0.0.1:1'}

    def _request(self, url, data, timeout):
        return 200, json.dumps({'data': [{'id': 'c0.gemma-26b', 'root': 'some/served-file'}]}).encode()

    def chat(self, alias, prompt, *, max_tokens, timeout):
        FakeReader.prompts.append(prompt)
        if FakeReader.down:
            raise v3run._TransientError('connection')
        is_role = 'Sentences to label:' in prompt
        asked = prompt.split('Sentences to label:')[-1] if is_role else prompt
        at = [int(x) for x in re.findall(r'SENTENCE: \S+ \S+ kettle @(\d+)@', asked)]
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
        FakeReader.prompts, FakeReader.break_at, FakeReader.down = [], None, False

    def fixture(self, *, role_tau=0.5, leak=False):
        r = self.root / 'in'
        dirs = {k: r / k for k in mod.UPSTREAM}
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        dirs['mv122_bundle'] = r / 'bundle'
        (r / 'mv122_bundle').rmdir()
        manifest = write_bundle(r / 'bundle', role_tau=role_tau)
        training = [section(f'disc-{i}', 's0') for i in range(3)]
        rows = [{'doc': s['doc'], 'section': s['section'], 'sentence': 0, 'use': 'main', 'counts': True}
                for s in training]
        if leak:
            rows.append({'doc': test_doc(3), 'section': 's0', 'sentence': 0, 'use': 'main', 'counts': True})
        for path, its in ((dirs['mv84'] / 'sections_compat.jsonl', training),
                          (dirs['mv84'] / 'table_compat.jsonl', rows[:3]),
                          (dirs['mv122'] / 'inputs/table.jsonl', rows)):
            path.parent.mkdir(exist_ok=True)
            path.write_text(''.join(json.dumps(x) + '\n' for x in its))
        units = [u for s in mv122._discovery_units(mv122.Inputs(mv84_dir=dirs['mv84']), manifest, dirs['mv122_bundle'])
                 for u in s]
        (dirs['mv122'] / 'checkpoint').mkdir()
        (dirs['mv122'] / 'checkpoint/train_summary.json').write_text(json.dumps(
            {'reference_units_sha256': mv122._units_digest(units)}))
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
                if not path.exists() and group != 'mv122_bundle':
                    path.write_bytes(b'\xff\x00 unparseable')
        if not (r / 'repo').exists():
            (r / 'repo/docs').mkdir(parents=True)
            (r / 'repo/docs/decisions.md').write_text('## D-900 — the operator opens MV-123 Step 2\n- words\n\n'
                                                      '## D-901 — something else\n- no row named\n')
            git(r / 'repo', 'init', '-q')
            git(r / 'repo', 'add', '-A')
            git(r / 'repo', 'commit', '-qm', 'base')
        names = {g: tuple(n for n in ns if (dirs[g] / n).exists()) for g, ns in mod.UPSTREAM.items()}
        self.enterContext(mock.patch.object(mod, 'UPSTREAM', names))
        return mod.Inputs(dirs=dirs, repo=r / 'repo', expected_sha256=None,
                          bundle_sha256=manifest['bundle_sha256'], expected_training_docs=4 if leak else 3)

    def frozen(self, **kw):
        inputs = self.fixture(**kw)
        mod.freeze(inputs, out=self.out, record_path=self.record)
        return inputs

    def authorize(self, inputs, *, sha=None, decision='D-900', **more):
        path = inputs.repo / mod.AUTHORIZATION
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'row': 'MV-123', 'authorizes': 'step2', 'decision': decision,
                                    'freeze_sha256': sha or mtm._sha256_file(self.out / 'freeze.json'), **more}))
        git(inputs.repo, 'add', '-A')
        git(inputs.repo, 'commit', '-qm', 'authorize', '--allow-empty')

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
        with mock.patch.object(v3run, 'LocalClient', FakeReader):
            for stage, reader in stages:
                alias = f'c0.{mod.READERS[reader]}'
                if stage == 'certainty':
                    mod.label_certainty(inputs, reader=reader, model=alias, **self.kw())
                else:
                    mod.label(inputs, reader=reader, model=alias, relabel=stage == 'relabel', **self.kw())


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
                mock.patch.object(mv122, 'load_bundle', side_effect=AssertionError('bundle')), \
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
        self.assertEqual(mod.PRODUCTION.bundle_sha256,
                         '7a13a7f93dd7f521a163e0b1df681467817397575d4bb382607f842e3a81c93f')
        self.assertTrue(pins['mv122_bundle']['bundle_manifest.json'].startswith('d9ea2b21'))
        self.assertEqual(pins['mv40'], mv122.EXPECTED_SHA256['mv40'])
        self.assertEqual({g: set(n) for g, n in pins.items()}, {g: set(n) for g, n in mod.UPSTREAM.items()})

    def test_spec_says_what_the_row_asks(self):
        spec = json.dumps(mod.SPEC)
        for words in ('20.2', '59.9', '19.9', '2,502', '10.14', 'OOD-01', 'weight hash'):
            self.assertIn(words, spec)
        for key in ('ood_teacher_agreement_verdict', 'ood_role_generalization_verdict',
                    'ood_marks_generalization_verdict'):
            self.assertEqual(mod.SPEC['verdict_rules'][key], ood.VERDICT_RULES[key])
        self.assertNotIn('untouched', mod.DISCLAIMER)


class Lock(Base):
    def stages(self, inputs):
        kw = self.kw()
        return {
            'open': lambda: mod.open_test_half(inputs, text_source=self.source, **kw),
            'predict': lambda: mod.predict(inputs, engine_factory=FakeEngine, **kw),
            'label': lambda: mod.label(inputs, reader='A', model='c0.gemma-26b', **kw),
            'certainty': lambda: mod.label_certainty(inputs, reader='A', model='c0.gemma-26b', **kw),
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
        path = inputs.repo / mod.AUTHORIZATION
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
                                ({'decision': 'D-901'}, 'decision'), ({'row': 'MV-124'}, 'MV-123'),
                                ({'authorizes': True}, 'MV-123')):
            self.authorize(inputs, **change)
            self.refused(inputs, pattern)

    def test_a_null_role_cutoff_is_refused_before_the_marker(self):
        inputs = self.frozen(role_tau=None)
        self.authorize(inputs)
        self.refused_open(inputs, 'role cutoff')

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
        marker = json.loads((self.out / 'opened.json').read_text())
        self.assertEqual(marker['freeze_sha256'], mtm._sha256_file(self.out / 'freeze.json'))
        self.assertTrue(marker['opened_at'] and marker['tree'])
        self.assertEqual(summary['counts']['documents'], N_DOCS)
        self.assertEqual(summary['counts']['planned_sentences'], 84 * N_DOCS)
        self.assertEqual(summary['counts']['mv33_documents'], 3)
        self.assertGreater(summary['counts']['planned_read_by_mv42'], 0)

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
            got = mod.open_test_half(inputs, text_source=mod.CorpusText(store), **self.kw())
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
                mock.patch.object(mod.CorpusText, 'NAMES', ('frame.jsonl',)), \
                self.assertRaisesRegex(SystemExit, 'differs from the record'):
            mod.open_test_half(inputs, text_source=mod.CorpusText(self.root), **self.kw())
        self.assertFalse((self.out / 'opened.json').exists())


class Order(Base):
    def test_labels_are_refused_before_predictions(self):
        inputs, _, _ = self.opened()
        with mock.patch.object(v3run, 'LocalClient', FakeReader):
            for call in (lambda: mod.label(inputs, reader='A', model='c0.gemma-26b', **self.kw()),
                         lambda: mod.label_certainty(inputs, reader='A', model='c0.gemma-26b', **self.kw())):
                with self.assertRaisesRegex(SystemExit, 'predictions'):
                    call()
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
        with mock.patch.object(v3run, 'LocalClient', FakeReader), self.assertRaisesRegex(SystemExit, 'predictions'):
            mod.label(inputs, reader='A', model='c0.gemma-26b', **self.kw())

    def test_a_shared_training_unit_is_refused(self):
        inputs, _, _ = self.opened()
        path = self.out / 'run/sections.jsonl'
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        rows[0]['paragraphs'] = section('disc-0', 's0')['paragraphs']
        with mock.patch.object(mod, '_stored', return_value=(
                rows, json.loads((self.out / 'run/eval_plan.json').read_text()),
                json.loads((self.out / 'run/population.json').read_text()))), \
                self.assertRaisesRegex(SystemExit, 'training unit'):
            mod.predict(inputs, engine_factory=FakeEngine, **self.kw())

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
        scheme = v3.build_v3_scheme()
        for rule in (v3.OWN_WORK_RULE, scheme['marks'][0]['test']):
            self.assertTrue(any(rule in p for p in FakeReader.prompts))
        certainty = next(m for m in v4.build_hybrid_scheme()['marks'] if m['name'] == 'epistemic_certainty')
        self.assertTrue(any(certainty['test'] in p for p in FakeReader.prompts))
        with mock.patch.object(v3run, 'LocalClient', FakeReader), self.assertRaisesRegex(SystemExit, 'complete'):
            mod.label(inputs, reader='A', model='c0.gemma-26b', **self.kw())
        with mock.patch.object(mod, 'BOOTSTRAP_DRAWS', 20):
            got = mod.evaluate(inputs, **self.kw())
        self.assertEqual(set(got['readings']), set(mod.POPULATIONS))
        primary, planned = got['readings']['primary'], got['readings']['all_planned']
        self.assertLess(primary['n_sentences'], planned['n_sentences'])
        self.assertEqual(planned['n_sentences'], 84 * N_DOCS)
        self.assertEqual(got['readings']['all_planned_without_mv33_documents']['n_documents'], N_DOCS - 3)
        self.assertEqual(got['verdicts'], {
            'reader_agreement_verdict': 'ood_teachers_reliable', 'role_verdict': 'strong_ood_generalization',
            'marks_verdict': 'all_7_passing_marks_generalize'})
        self.assertEqual(set(primary['marks']), set(ood.PASSING_MARKS))
        self.assertEqual(set(primary['epistemic_certainty']['references']), {'D-112 v3 boosted',
                                                                            'D-112 v4 epistemic_certainty'})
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
        log = [json.loads(x) for x in (self.out / 'run/stages.jsonl').read_text().splitlines()]
        self.assertIn('some/served-file', json.dumps(log))

    def test_partial_chunks_stay_out_and_get_one_retry(self):
        inputs, _, _ = self.predicted()
        FakeReader.break_at = 44
        with mock.patch.object(v3run, 'LocalClient', FakeReader):
            run = lambda: mod.label(inputs, reader='A', model='c0.gemma-26b', backoff_base=0, **self.kw())
            first = run()
            self.assertGreater(first['non_ok_chunks'], 0)
            self.assertEqual(run()['non_ok_chunks'], first['non_ok_chunks'])
            with self.assertRaisesRegex(SystemExit, 'passes'):
                run()

    def test_a_gateway_outage_uses_no_pass(self):
        inputs, _, _ = self.predicted()
        calls = {'label': lambda: mod.label(inputs, reader='A', model='c0.gemma-26b', backoff_base=0, **self.kw()),
                 'certainty': lambda: mod.label_certainty(inputs, reader='A', model='c0.gemma-26b', backoff_base=0,
                                                          **self.kw())}
        with mock.patch.object(v3run, 'LocalClient', FakeReader):
            for name, call in calls.items():
                with self.subTest(stage=name):
                    FakeReader.down = True
                    for _ in range(mod.MAX_PASSES + 1):
                        self.assertGreater(call()['transport_failures'], 0)
                    with self.assertRaisesRegex(SystemExit, 'not finished'):
                        mod.evaluate(inputs, **self.kw())
                    FakeReader.down = False
                    got = call()
                    self.assertEqual((got['non_ok_chunks'], got['transport_failures']), (0, 0))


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

    def test_certainty_never_reaches_a_verdict(self):
        marks = {**self.GOOD['mark_kappas_050'], 'epistemic_certainty': 0.0}
        self.assertEqual(self.read(mark_kappas_050=marks), self.read())


class Runbook(unittest.TestCase):
    CLAIM = re.compile(r'^(?P<name>[a-z0-9._-]+)(?:#(?P<dev>\d+))?(?:=(?P<key>[A-Za-z0-9._:/@+-]+))?'
                       r'(?::(?P<amt>\d+(?:\.\d+)?)(?P<unit>GB|gb|G)?)?$')  # CLAIM_RE of gpuqueue/core.py

    def test_commands(self):
        commands = mod.step2_commands()
        self.assertEqual(list(commands), ['verify_freeze', 'open', 'predict', 'label_A', 'label_B', 'evaluate'])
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


if __name__ == '__main__':
    unittest.main()
