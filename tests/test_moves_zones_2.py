"""MV-15 rerun harness (record moves_zones_2): synthetic data and fake readers only; no provider call, no corpus text."""
import copy
import json
import re
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from experiments import moves_inventory as mi
from experiments import moves_zones as mz
from experiments.trial_provider import TrialProviderError
from tests.test_moves_zones import SMALL, VIEW, ZONES3, _fake_ep52, _fake_views, _world

DRAFT = mz.REPO / 'experiments' / 'preregistration' / 'moves_zones_2.draft.json'
SMALL2 = dict(SMALL, FLOOR_MAIN_DOCS_2=1, FLOOR_MAIN_SECTIONS_2=1, DEV_SECTIONS=2, MAIN_SECTIONS=8, REREAD_SECTIONS=2)


def _world2(t: Path):
    """The MV-10 synthetic world plus a synthetic MV-10 freeze (2 development, 1 main = re-read section spent), the
    zone file and its MV-10-style zones_freeze.json, and the draft record re-pinned and confirmed for the test only."""
    root, _, _, _ = _world(t)
    mv10 = {'development': [['a/d0.md', 'a/d0.md#p'], ['b/d0.md', 'b/d0.md#p']], 'main': [['a/d1.md', 'a/d1.md#p']],
            'reread': [['a/d1.md', 'a/d1.md#p']]}
    (root / 'moves/old').mkdir(parents=True)
    (root / 'moves/old/freeze.json').write_text(json.dumps(mv10))
    zp = root / 'moves/old/zone-file.json'
    zp.write_text(json.dumps(ZONES3))
    rendered = mz.render_zones(ZONES3)
    (root / 'moves/old/zones_freeze.json').write_text(json.dumps(
        {'zone_file': '/elsewhere/zone-file.json', 'zone_sha256': mi.ec.sha256(zp),
         'zones': mz.validate_zone_file(ZONES3), 'prompt_zone': mz.PROMPT_ZONE.replace('{zones}', rendered),
         'rendered': rendered, 'freeze_sha256': 'x', 'at': 't'}))
    base = json.loads((t / 'rec' / 'moves_zones.json').read_text())  # the MV-10 world record, inputs re-pinned
    record = json.loads(DRAFT.read_text())
    record.update(gate=mz.GATE_2, confirmed_by='synthetic test record', confirmed_at='2026-12-07T00:00:00Z')
    record['rules']['rivals'] = base['rules']['rivals']
    for k in mz.INPUT_KEYS:
        record['inputs'][k] = base['inputs'][k]
    record['inputs']['mv09_labels'] = base['inputs']['mv09_labels']
    for k, rel in (('mv10_freeze', 'moves/old/freeze.json'), ('zones_freeze', 'moves/old/zones_freeze.json'),
                   ('zone_file', 'moves/old/zone-file.json')):
        record['inputs'][k] = {'path': rel, 'sha256': mi.ec.sha256(root / rel)}
    rec_root = t / 'rec2'
    rec_root.mkdir()

    def write(r):
        (rec_root / 'moves_zones_2.json').write_text(json.dumps(r, indent=1))
    with mock.patch.multiple(mz, **SMALL2):
        paths = mz.check_inputs(record, root)
        secs, keys, area, left = mz.population(paths)
        spent, _ = mz.spent_sections(paths['mv10_freeze'])
        record['rules']['eligibility']['promoted_counts'] = mz.derive_counts_2(secs, keys, area, left, spent)
    write(record)
    return root, rec_root, record, write


NUM = re.compile(r'(?m)(?:^|\s)(\d+)\. Sentence number')


def dot_reader(provider, log=None):
    """Answers every '<k>. ' numbered item of the prompt (extra lines past n are ignored by the parser)."""
    def model(prompt):
        if log is not None:
            log.append(provider)
        ks = sorted({int(k) for k in NUM.findall(prompt)})
        if 'exactly one zone' in prompt:
            return '\n'.join(f'{k}: {("setup", "evidence")[k % 2]}' for k in ks)
        return '\n'.join(f'{k}: {("orient", "report", "explain")[k % 3]}' for k in ks)
    model.last_failure_meta = None
    return model


class ClosedRecordTest(unittest.TestCase):
    def test_every_calling_or_writing_stage_refuses_the_mv10_folder_and_record(self):
        with tempfile.TemporaryDirectory() as t:
            old = Path(t) / 'moves' / 'zones-r313'
            for out in (old, old / 'sub', Path(t) / 'moves' / 'zones-r313' / '..' / 'zones-r313'):
                for cmd in (['freeze'], ['smoke'], ['dev'], ['main'], ['read'], ['repair'],
                            ['freeze-zones', '--zones', 'z.json']):
                    with self.subTest(out=out, cmd=cmd), self.assertRaises(SystemExit) as cm:
                        mz.main(cmd + ['--root', t, '--out', str(out)])
                    self.assertIn('zones-r313', str(cm.exception.code))
            self.assertFalse(old.exists())
            for cmd in (['freeze'], ['smoke'], ['dev'], ['main'], ['read'], ['repair']):  # the MV-10 record
                with self.subTest(cmd=cmd), self.assertRaises(SystemExit) as cm:
                    mz.main(cmd + ['--root', t, '--out', str(Path(t) / 'new'), '--gate', mz.GATE])
                self.assertIn('MV-10 record is closed', str(cm.exception.code))
            with self.assertRaises(SystemExit) as cm:
                mz.freeze(t, Path(t) / 'new', mz.REPO / 'experiments' / 'preregistration')
            self.assertIn('MV-10 record is closed', str(cm.exception.code))
            for stage in (mz.dev_stage, mz.main_stage, mz.repair_stage, mz.smoke_stage):
                with self.assertRaises(SystemExit) as cm:
                    stage(t, old, model_factory=dot_reader)
                self.assertIn('zones-r313', str(cm.exception.code))
            self.assertFalse((Path(t) / 'new').exists())

    def test_reading_the_mv10_logs_is_unchanged(self):
        """The read-only helpers the MV-13 analysis uses keep their MV-10 defaults (record, display, settings)."""
        self.assertEqual(mz.GATE, 'moves_zones')
        self.assertEqual(mz.record_path(), mz.HERE / 'preregistration' / 'moves_zones.json')
        self.assertEqual(mz.SETTINGS['minimax'], {'timeout': 300.0, 'max_tokens': 4096})
        self.assertIn('[1] Alpha one.', mz.render_section(VIEW, 'moves', (0, 2)))


class DisplayTest(unittest.TestCase):
    def test_moves_display_is_n_dot_and_no_bracket(self):
        text = mz.render_section(VIEW, 'moves', (0, 4), dot=True)
        self.assertIn('1. Alpha one.', text)
        self.assertIn('4. Beta two.', text)
        self.assertNotIn('[1]', text)
        zones = mz.render_section(VIEW, 'zones', (0, 2), dot=True)
        self.assertIn('1. Alpha one.', zones)
        self.assertIn('\n2. Beta one.', zones)
        self.assertNotIn('[', zones)

    def test_round_trip_every_task_every_reply_form(self):
        """A fake reader echoing the displayed numbering in each accepted form parses for every task."""
        forms = ('{k}: {x}', '{k}. {x}', '{k}) {x}', '{k} - {x}', '[{k}]: {x}', '[{k}] {x}', '[{k}]. {x}')
        tasks = (('moves', 4, lambda r, n: mz.parse_labels(r, n, ['claim'])), ('claim',),
                 ('zones', 2, lambda r, n: mz.parse_labels(r, n, ['setup'])), ('setup',),
                 ('open zones', 2, mz.parse_phrases), ('says why',))
        for i in range(0, len(tasks), 2):
            (task, n, parse), (answer,) = tasks[i], tasks[i + 1]
            shown = mz.render_section(VIEW, 'moves' if task == 'moves' else 'zones', (0, n), dot=True)
            ks = [int(k) for k in re.findall(r'(?m)(?:^|\s)(\d+)\. (?:Alpha|Beta)', shown)]
            self.assertEqual(sorted(set(ks)), list(range(1, n + 1)), task)
            for form in forms:
                reply = '\n'.join(form.format(k=k, x=answer) for k in range(1, n + 1))
                with self.subTest(task=task, form=form):
                    self.assertEqual(parse(reply, n), [answer] * n)


class CallShapeTest(unittest.TestCase):
    def test_minimax_thinking_disabled_for_every_task_deepseek_unchanged(self):
        from experiments import trial_provider as tp
        self.assertEqual(mz.SETTINGS_2['minimax'], {'timeout': 300.0, 'max_tokens': 4096,
                                                    'extra_body': {'thinking': {'type': 'disabled'}}})
        self.assertEqual(mz.SETTINGS_2['deepseek'], {})
        self.assertEqual(mz.LIMITS, {'minimax': (5, 6), 'deepseek': (10, 12)})
        self.assertEqual((tp.MAX_TOKENS, tp._REASONING_OFF['minimax']), (1024, {'reasoning_split': True}))
        made = []

        def fake_cloud(p, **kw):
            def call(prompt, temperature=None):
                made.append((p, kw, temperature))
                call.last_failure_meta = {'kind': 'length'} if 'fail' in prompt else None
                if 'fail' in prompt:
                    raise TrialProviderError('x truncated or empty')
                return 'ok'
            call.last_failure_meta = None
            return call
        with mock.patch.object(tp, 'cloud_model', fake_cloud):
            factory = mz.fresh_factory(mz.SETTINGS_2)
            a, b, c = factory('minimax'), factory('minimax'), factory('deepseek')
            self.assertEqual((a('moves'), c('zones')), ('ok', 'ok'))
            with self.assertRaises(TrialProviderError):
                b('fail')
            self.assertEqual(b.last_failure_meta, {'kind': 'length'})
            self.assertIsNone(a.last_failure_meta)  # one call object per job: b's failure is not a's
        self.assertEqual(made[0], ('minimax', mz.SETTINGS_2['minimax'], 0))
        self.assertEqual(made[1], ('deepseek', {}, 0))


class FailureMetaTest(unittest.TestCase):
    def test_error_line_carries_the_meta_of_its_own_call_with_several_workers(self):
        with tempfile.TemporaryDirectory() as t:
            jobs = [j for k in range(8) for j in mz.jobs_for(VIEW, ('d', f'k{k}'), 'minimax', 'zones', 2, 'main')]

            def factory(p):
                def model(prompt):
                    time.sleep(0.01)
                    model.last_failure_meta = {'kind': 'length', 'completion_tokens': int(prompt)}
                    time.sleep(0.01)
                    raise TrialProviderError('minimax trial reply truncated or empty')
                model.last_failure_meta = None
                return model
            counter = mz.CallCounter(cap=100)
            mz.run_ordered(t, [('main.jsonl', jobs)], lambda j: j[3][1][1:], lambda j, r, k: None, counter, factory,
                           sleep=lambda s: None)
            errs = [r for r in mz._log(Path(t) / 'main.jsonl') if r.get('event') == 'error']
            self.assertEqual(len(errs), 24)
            for r in errs:
                self.assertEqual(r['failure_meta'], {'kind': 'length',
                                                     'completion_tokens': int(r['key'].split('#k')[1].split(':')[0])})
                self.assertEqual(set(r) - {'key', 'provider', 'event', 'attempt', 'error', 'failure_meta'}, set())


class OrderTest(unittest.TestCase):
    def test_reread_first_attempts_before_any_retry_and_cap_never_exceeded(self):
        with tempfile.TemporaryDirectory() as t:
            main = [j for k in range(6) for j in mz.jobs_for(VIEW, ('d', f'm{k}'), 'minimax', 'zones', 2, 'main')]
            rr = [j for k in range(3) for j in mz.jobs_for(VIEW, ('d', f'r{k}'), 'minimax', 'zones', 2, 'reread')]
            calls, lock = [], threading.Lock()

            def factory(p):
                def model(prompt):
                    with lock:
                        calls.append(prompt)
                    raise TrialProviderError('minimax trial request failed')
                model.last_failure_meta = None
                return model
            cap = len(main) + len(rr) + 4
            counter = mz.CallCounter(cap=cap)
            mz.run_ordered(t, [('main.jsonl', main), ('reread.jsonl', rr)], lambda j: j[0], lambda j, r, k: None,
                           counter, factory, sleep=lambda s: None)
            self.assertEqual(len(calls), cap)
            self.assertEqual(mz.calls_so_far(t), cap)
            first = calls[:len(main) + len(rr)]
            self.assertEqual(len(set(first)), len(first))
            self.assertEqual(set(first[len(main):]), {j[0] for j in rr})  # re-read first attempts before retries
            self.assertTrue(set(calls[len(first):]) <= {j[0] for j in main})  # then retries, main first
            out = list(mz._log(Path(t) / 'main.jsonl')) + list(mz._log(Path(t) / 'reread.jsonl'))
            self.assertEqual(sum(r.get('event') == 'outcome' for r in out), len(main) + len(rr))
            self.assertTrue(all(r['attempts'] <= mz.ATTEMPTS for r in out if r.get('event') == 'outcome'))

    def test_at_most_three_attempts_and_no_retry_after_401(self):
        with tempfile.TemporaryDirectory() as t:
            jobs = mz.jobs_for(VIEW, ('d', 'k'), 'minimax', 'zones', 2, 'main') + \
                mz.jobs_for(VIEW, ('d', 'k'), 'deepseek', 'zones', 2, 'main')
            calls = []

            def factory(p):
                def model(prompt):
                    calls.append(p)
                    raise TrialProviderError('x', retryable=p != 'deepseek')
                model.last_failure_meta = None
                return model
            mz.run_ordered(t, [('main.jsonl', jobs)], lambda j: 'p', lambda j, r, k: None, mz.CallCounter(cap=50),
                           factory, sleep=lambda s: None)
            self.assertEqual((calls.count('minimax'), calls.count('deepseek')), (3, 1))
            got = mz.outcomes(t, 'main.jsonl')
            self.assertEqual(got[('main', 'zones', 'minimax', ('d', 'k'))], {0: [None, None]})


class DrawTest(unittest.TestCase):
    def test_main_draw_takes_every_remaining_document_then_weighted_and_new_seed(self):
        keys = [(f'{a}/d{i}', f'{a}/d{i}#{s}') for a in 'abc' for i in range(3) for s in 'pqrs'[:i + 1]]
        area = {d: d.split('/')[0] for d, _ in keys}
        with mock.patch.multiple(mz, MAIN_SECTIONS=12):
            main = mz.draw_main_2(keys, area)
            self.assertEqual(main, mz.draw_main_2(keys, area))
            self.assertEqual(len(main), 12)
            self.assertEqual({d for d, _ in main}, {d for d, _ in keys})
            self.assertEqual(len(set(main)), 12)
        self.assertNotIn(mz.SEED_DRAW_2, (10101, 10102, 10103, 10104))
        self.assertNotIn(mz.SEED_REREAD_2, (10101, 10102, 10103, 10104))
        rr = mz.reread_draw(main, seed=mz.SEED_REREAD_2)
        self.assertTrue(set(rr) <= set(main))
        self.assertNotEqual(rr, mz.reread_draw(main))

    def test_conditions_2(self):
        area = {'a/1': 'a', 'b/1': 'b', 'c/1': 'c'}
        rem = [('a/1', 'x'), ('b/1', 'y'), ('c/1', 'z')]
        dev = [('a/1', 'd')] * mz.DEV_SECTIONS
        with mock.patch.multiple(mz, FLOOR_MAIN_DOCS_2=3, FLOOR_MAIN_SECTIONS_2=3):
            self.assertEqual(mz.conditions_2(dev, rem, rem, area), [])
            failed = mz.conditions_2(dev[:1], rem[:2], rem, area)
        self.assertEqual(len(failed), 4)
        self.assertTrue(any('areas' in f and "'c'" in f for f in failed))


class FreezeTest(unittest.TestCase):
    def test_freeze_re_derives_counts_excludes_spent_and_pins_zones(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.multiple(mz, **SMALL2):
            t = Path(t)
            root, rec_root, record, write = _world2(t)
            out = t / 'zones2'
            bad = copy.deepcopy(record)
            bad['rules']['eligibility']['promoted_counts']['eligible_sections'] += 1
            write(bad)
            with self.assertRaises(SystemExit) as cm:
                mz.freeze_rerun(root, out, rec_root)
            self.assertIn('eligible_sections', str(cm.exception.code))
            self.assertFalse(out.exists())
            write(record)
            f = mz.freeze_rerun(root, out, rec_root)
            self.assertEqual(f['row'], 'MV-15')
            spent = {('a/d0.md', 'a/d0.md#p'), ('b/d0.md', 'b/d0.md#p'), ('a/d1.md', 'a/d1.md#p')}
            self.assertFalse(spent & {tuple(k) for k in f['main']})
            self.assertEqual(f['development'], [['a/d0.md', 'a/d0.md#p'], ['b/d0.md', 'b/d0.md#p']])
            self.assertEqual(f['eligible']['eligible_sections'], 9)
            self.assertEqual(f['display'], 'n.')
            self.assertEqual(f['readers']['minimax']['settings'], mz.SETTINGS_2['minimax'])
            self.assertEqual(f['cap'], mz.CAP_2)
            self.assertEqual(f['seeds']['draws'], mz.SEED_DRAW_2)
            plan = f['planned_first_attempts']
            self.assertEqual(plan['smoke'], {'minimax': 2, 'deepseek': 2})
            self.assertIn('dev_moves', plan)
            zf = mz.require_zones_freeze(out)[0]
            self.assertEqual(zf['zones'], ['setup', 'evidence', 'aside'])
            self.assertEqual(zf['freeze_sha256'], mi.ec.sha256(out / 'freeze.json'))
            self.assertEqual(zf['source_sha256'], record['inputs']['zones_freeze']['sha256'])
            with self.assertRaises(SystemExit):
                mz.freeze_rerun(root, out, rec_root)
            mz._frozen(out, rec_root, mz.GATE_2)

    def test_draft_dry_run_writes_nothing_and_refuses_to_write(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.multiple(mz, **SMALL2):
            t = Path(t)
            root, rec_root, record, _ = _world2(t)
            draft = t / 'draft.json'
            draft.write_text(json.dumps(dict(record, confirmed_by='', confirmed_at='')))
            f = mz.freeze_rerun(root, t / 'o', record_file=draft, write=False)
            self.assertEqual((f['summary']['main']['sections'], f['summary']['main']['documents']), (8, 6))
            self.assertFalse((t / 'o').exists())
            with self.assertRaises(SystemExit) as cm:
                mz.freeze_rerun(root, t / 'o', record_file=draft)
            self.assertIn('draft', str(cm.exception.code))
            (t / 'drafts').mkdir()
            (t / 'drafts' / 'moves_zones_2.json').write_text(draft.read_text())
            with self.assertRaises(SystemExit):  # an unconfirmed record never loads as the confirmed one
                mz.load_record(t / 'drafts', mz.GATE_2)

    def test_record_figures_must_equal_the_harness(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.multiple(mz, **SMALL2):
            t = Path(t)
            root, rec_root, record, write = _world2(t)
            for path, value in ((('calls', 'max'), 1), (('calls', 'planned_first_attempts_max'), 1),
                                (('calls', 'development_bar'), 0.5)):
                bad = copy.deepcopy(record)
                bad['rules'][path[0]][path[1]] = value
                write(bad)
                with self.subTest(path=path), self.assertRaises(SystemExit):
                    mz.freeze_rerun(root, t / 'o', rec_root)

    def test_planned_first_attempts_stop(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.multiple(mz, **SMALL2):
            t = Path(t)
            root, rec_root, record, write = _world2(t)
            with mock.patch.object(mz, 'PLAN_LIMIT_2', 3):
                record['rules']['calls']['planned_first_attempts_max'] = 3
                write(record)
                with self.assertRaises(SystemExit) as cm:
                    mz.freeze_rerun(root, t / 'o', rec_root)
            self.assertIn('planned first attempts', str(cm.exception.code))
            self.assertFalse((t / 'o').exists())


def _frozen_world(t):
    root, rec_root, record, write = _world2(t)
    out = t / 'zones2'
    mz.freeze_rerun(root, out, rec_root)
    return root, rec_root, out


class SmokeDevMainTest(unittest.TestCase):
    def test_smoke_passes_then_dev_reports_then_main_and_read(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.multiple(mz, **SMALL2):
            t = Path(t)
            root, rec_root, out = _frozen_world(t)
            calls = []
            with mock.patch.object(mz, 'section_views', _fake_views(root)), \
                    mock.patch.object(mz, 'ep52_scores', _fake_ep52):
                for stage in (mz.dev_stage, mz.main_stage):  # in order only
                    with self.assertRaises(SystemExit):
                        stage(root, out, rec_root, model_factory=lambda p: dot_reader(p, calls))
                self.assertEqual(calls, [])
                s = mz.smoke_stage(root, out, rec_root, model_factory=lambda p: dot_reader(p, calls))
                self.assertTrue(s['passed'])
                self.assertEqual(len(calls), 4)
                self.assertEqual(mz.calls_so_far(out), 4)
                d = mz.dev_stage(root, out, rec_root, model_factory=lambda p: dot_reader(p, calls))
                self.assertTrue(d['bar_met'])
                self.assertEqual(set(d['report']), {'minimax', 'deepseek'})
                self.assertEqual(set(d['report']['minimax']), {'moves', 'zones'})
                self.assertEqual(d['report']['minimax']['moves']['parsed'], d['report']['minimax']['moves']['attempts'])
                m = mz.main_stage(root, out, rec_root, model_factory=lambda p: dot_reader(p, calls))
                self.assertFalse(m['capped'])
                with self.assertRaises(SystemExit) as cm:  # one run only
                    mz.main_stage(root, out, rec_root, model_factory=lambda p: dot_reader(p, calls))
                self.assertIn('main lines', str(cm.exception.code))
                res = mz.read_stage(root, out, rec_root)
                self.assertEqual(res['row'], 'MV-15')
                self.assertIn(res['verdict']['verdict'], ('PASS', 'WEAK', 'FAIL', 'instrument unsteady'))
                self.assertLessEqual(mz.calls_so_far(out), mz._load(out, 'freeze.json')['cap'])

    def test_smoke_stops_with_a_named_reason_and_no_further_call(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.multiple(mz, **SMALL2):
            t = Path(t)
            root, rec_root, out = _frozen_world(t)
            calls = []

            def factory(p):
                def model(prompt):
                    calls.append(p)
                    if p == 'minimax' and 'exactly one zone' in prompt:
                        return 'no numbers here'
                    return dot_reader(p)(prompt)
                model.last_failure_meta = None
                return model
            with mock.patch.object(mz, 'section_views', _fake_views(root)):
                with self.assertRaises(SystemExit) as cm:
                    mz.smoke_stage(root, out, rec_root, model_factory=factory)
                self.assertIn('smoke', str(cm.exception.code))
                self.assertIn('minimax zones', str(cm.exception.code))
                self.assertEqual(calls, ['minimax', 'minimax', 'minimax', 'minimax'])  # moves 1, zones 3; stop
                self.assertFalse(mz._load(out, 'smoke.json')['passed'])
                with self.assertRaises(SystemExit):
                    mz.smoke_stage(root, out, rec_root, model_factory=factory)
                with self.assertRaises(SystemExit) as cm:
                    mz.dev_stage(root, out, rec_root, model_factory=factory)
                self.assertIn('smoke', str(cm.exception.code))
            self.assertEqual(len(calls), 4)

    def test_main_refuses_under_the_development_bar(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.multiple(mz, **SMALL2):
            t = Path(t)
            root, rec_root, out = _frozen_world(t)
            n = {'deepseek moves': 0}

            def factory(p):
                def model(prompt):
                    if p == 'deepseek' and 'exactly one zone' not in prompt:
                        n['deepseek moves'] += 1
                        if n['deepseek moves'] > 1:  # the smoke call answers; development moves calls do not
                            model.last_failure_meta = {'kind': 'length'}
                            raise TrialProviderError('deepseek trial reply truncated or empty')
                    return dot_reader(p)(prompt)
                model.last_failure_meta = None
                return model
            with mock.patch.object(mz, 'section_views', _fake_views(root)):
                mz.smoke_stage(root, out, rec_root, model_factory=factory)
                d = mz.dev_stage(root, out, rec_root, model_factory=factory)
                self.assertFalse(d['bar_met'])
                rep = d['report']['deepseek']['moves']
                self.assertEqual(rep['parsed'], 0)
                self.assertEqual(rep['kinds'], {'truncated or empty': rep['attempts']})
                used = mz.calls_so_far(out)
                with self.assertRaises(SystemExit) as cm:
                    mz.main_stage(root, out, rec_root, model_factory=factory)
                self.assertIn('90 %', str(cm.exception.code))
                self.assertIn('deepseek moves', str(cm.exception.code))
                self.assertEqual(mz.calls_so_far(out), used)
                errs = [r for r in mz._log(out / 'dev.jsonl') if r.get('event') == 'error']
                self.assertTrue(errs and all(r['failure_meta'] == {'kind': 'length'} for r in errs))

    def _dev_done(self, t):
        root, rec_root, out = _frozen_world(t)
        calls = []
        with mock.patch.object(mz, 'section_views', _fake_views(root)):
            mz.smoke_stage(root, out, rec_root, model_factory=dot_reader)
            mz.dev_stage(root, out, rec_root, model_factory=dot_reader)
        return root, rec_root, out, calls

    def _main_refused(self, root, rec_root, out, calls):
        used = mz.calls_so_far(out)
        with mock.patch.object(mz, 'section_views', _fake_views(root)):
            with self.assertRaises(SystemExit) as cm:
                mz.main_stage(root, out, rec_root, model_factory=lambda p: dot_reader(p, calls))
        self.assertEqual(calls, [])
        self.assertEqual(mz.calls_so_far(out), used)
        self.assertFalse((out / 'main.jsonl').exists() and (out / 'main.jsonl').read_text())
        return str(cm.exception.code)

    def test_main_refuses_a_development_stage_that_did_not_finish(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.multiple(mz, **SMALL2):
            root, rec_root, out, calls = self._dev_done(Path(t))
            replies = [ln for ln in (out / 'dev.jsonl').read_text().splitlines() if '"event": "reply"' in ln]
            (out / 'dev.jsonl').write_text('\n'.join(replies[:3]) + '\n')
            (out / 'dev.json').unlink()
            self.assertIn('did not finish', self._main_refused(root, rec_root, out, calls))

    def test_main_refuses_a_development_log_short_of_the_plan(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.multiple(mz, **SMALL2):
            root, rec_root, out, calls = self._dev_done(Path(t))
            lines = (out / 'dev.jsonl').read_text().splitlines()
            keep = [ln for ln in lines if '"event": "reply"' in ln]
            self.assertGreater(len(keep), 2)
            (out / 'dev.jsonl').write_text('\n'.join(keep[:-1]) + '\n')
            msg = self._main_refused(root, rec_root, out, calls)
            self.assertIn('development first attempts in the log differ from the', msg)

    def test_stages_refuse_a_changed_harness_input_or_record(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.multiple(mz, **SMALL2):
            t = Path(t)
            root, rec_root, out = _frozen_world(t)
            rec = json.loads((rec_root / 'moves_zones_2.json').read_text())
            (rec_root / 'moves_zones_2.json').write_text(json.dumps(dict(rec, confirmation_basis='edited')))
            with self.assertRaises(SystemExit) as cm:
                mz.smoke_stage(root, out, rec_root, model_factory=dot_reader)
            self.assertIn('record differs', str(cm.exception.code))
            (rec_root / 'moves_zones_2.json').write_text(json.dumps(rec, indent=1))
            zp = root / 'moves/old/zones_freeze.json'
            zp.write_text(zp.read_text() + ' ')
            with self.assertRaises(SystemExit) as cm:
                mz.smoke_stage(root, out, rec_root, model_factory=dot_reader)
            self.assertIn('zones_freeze', str(cm.exception.code))


class RepairEndToEndTest(unittest.TestCase):
    """freeze, smoke, dev, main, read and the one repair under moves_zones_2 with fake readers (moved from the MV-10
    end-to-end test, whose writing stages are closed)."""

    def test_repair_refreezes_recalls_under_the_frozen_cap_and_writes_zones_repaired(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.multiple(mz, **SMALL2):
            t = Path(t)
            root, rec_root, out = _frozen_world(t)
            with mock.patch.object(mz, 'section_views', _fake_views(root)), \
                    mock.patch.object(mz, 'ep52_scores', _fake_ep52):
                for stage in (mz.smoke_stage, mz.dev_stage, mz.main_stage):
                    stage(root, out, rec_root, model_factory=dot_reader)
                res = mz.read_stage(root, out, rec_root)
                self.assertEqual(res['repair']['trigger']['low_share'], ['aside'])
                self.assertTrue(res['repair']['due'], res['verdict'])
                capped = t / 'capped-out'
                shutil.copytree(out, capped)
                used = mz.calls_so_far(out)
                rep = mz.repair_stage(root, out, rec_root, model_factory=dot_reader)
                self.assertTrue(rep['completed'])
                self.assertEqual(rep['zones'], ['setup', 'evidence'])
                self.assertEqual(rep['calls_total'], used + rep['calls']['main']['jobs'] + rep['calls']['reread']['jobs'])
                self.assertNotEqual(rep['verdict_after_repair']['verdict'], 'PASS')
                lines = [json.loads(x) for x in (out / 'sequences.jsonl').read_text().splitlines()]
                self.assertTrue(lines[0]['header']['zones_repaired'])
                self.assertEqual(mz._load(out, 'results.json')['verdict'], res['verdict'])
                with self.assertRaises(SystemExit):
                    mz.repair_stage(root, out, rec_root, model_factory=dot_reader)
                f = json.loads((capped / 'freeze.json').read_text())
                f['cap'] = used + 1  # the cap reached during the repair (freeze edited only in this copy)
                (capped / 'freeze.json').write_text(json.dumps(f))
                with mock.patch.object(mz, '_frozen', lambda o, r=None, g=None: mz._load(o, 'freeze.json')):
                    rep = mz.repair_stage(root, capped, rec_root, model_factory=dot_reader)
                self.assertFalse(rep['completed'])
                self.assertIn(f'the {used + 1} cap', rep['note'])


class RealDraftTest(unittest.TestCase):
    """The draft record in the repository: shape, unchanged fields, unconfirmed (no private data needed)."""

    def test_draft_unconfirmed_and_unchanged_fields_verbatim(self):
        old = json.loads((mz.HERE / 'preregistration' / 'moves_zones.json').read_text())
        new = json.loads(DRAFT.read_text())
        self.assertEqual((new['confirmed_by'], new['confirmed_at'], new['gate']), ('', '', mz.GATE_2))
        for k in ('threshold', 'metric'):
            self.assertEqual(new[k], old[k], k)
        for k in ('claim', 'unit', 'held_out', 'readings', 'rivals', 'only_headings', 'definitions', 'repair',
                  'hand_offs', 'not_allowed'):
            self.assertEqual(new['rules'][k], old['rules'][k], k)
        self.assertEqual(set(new), set(old))

    def test_confirmed_record_differs_from_the_draft_only_in_confirmation_and_sq01(self):
        """With no confirmed record (before MV-16) nothing further; with it, confirmed, same gate and keys, and no leaf
        differs from the draft except the three confirmation fields and rules.hand_offs.sq01 (values not pinned)."""
        path = mz.HERE / 'preregistration' / 'moves_zones_2.json'
        if not path.exists():
            return
        rec = json.loads(path.read_text())
        draft = json.loads(DRAFT.read_text())
        for k in ('confirmed_by', 'confirmed_at', 'confirmation_basis'):
            self.assertTrue(rec.get(k), k)
        self.assertEqual(rec['gate'], mz.GATE_2)
        self.assertEqual(set(rec), set(draft))

        def diffs(a, b, at):
            if isinstance(a, dict) and isinstance(b, dict):
                out = set()
                for k in set(a) | set(b):
                    sub = f'{at}.{k}' if at else k
                    out |= diffs(a[k], b[k], sub) if k in a and k in b else {sub}
                return out
            if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
                out = set()
                for i, (x, y) in enumerate(zip(a, b)):
                    out |= diffs(x, y, f'{at}[{i}]')
                return out
            return set() if a == b else {at}

        allowed = {'confirmed_by', 'confirmed_at', 'confirmation_basis', 'rules.hand_offs.sq01'}
        changed = diffs(rec, draft, '')
        self.assertTrue(changed <= allowed, sorted(changed - allowed))

    def test_draft_rules_reach_the_fake_reader(self):
        """The draft's rules (inputs, hashes and promoted counts re-pinned to the synthetic world): the first call of
        the smoke step goes to the injected fake factory, for both readers."""
        calls = []
        with tempfile.TemporaryDirectory() as t, mock.patch.multiple(mz, **SMALL2):
            t = Path(t)
            root, rec_root, record, _ = _world2(t)
            draft = json.loads(DRAFT.read_text())
            for k in record['rules']:
                if k not in ('eligibility', 'rivals'):
                    self.assertEqual(record['rules'][k], draft['rules'][k], k)
            with mock.patch.object(mz, 'section_views', _fake_views(root)):
                mz.freeze_rerun(root, t / 'o', rec_root)
                mz.smoke_stage(root, t / 'o', rec_root, model_factory=lambda p: dot_reader(p, calls))
            self.assertEqual(calls, ['minimax', 'minimax', 'deepseek', 'deepseek'])

    def test_draft_figures_equal_the_harness_and_name_the_new_folder(self):
        new = json.loads(DRAFT.read_text())
        calls = new['rules']['calls']
        self.assertEqual((calls['max'], calls['planned_first_attempts_max'], calls['development_bar']),
                         (mz.CAP_2, mz.PLAN_LIMIT_2, mz.DEV_BAR))
        self.assertLessEqual(calls['max'], 900)
        for k in ('part_1_command', 'part_2_command'):
            self.assertIn('/moves/zones2-r313', new[k])
            self.assertNotIn('/moves/zones-r313', new[k])
        self.assertTrue(set(mz.INPUT_KEYS_2) <= set(new['inputs']))
        spec = mz.record_spec(new, '/work/embed-write/output')
        self.assertEqual(spec['promoted_counts']['eligible_sections'], 429)
        self.assertEqual(spec['promoted_counts']['eligible_documents'], 25)
        self.assertEqual(mz.ec.sha256(mz.REPO / new['inputs']['zone_file']['path']),
                         new['inputs']['zone_file']['sha256'])


if __name__ == '__main__':
    unittest.main()
