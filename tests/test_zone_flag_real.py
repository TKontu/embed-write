"""ZP-14 part 1: the harness of experiments/zone_flag_real.py on synthetic data and fake providers only.

No provider is called, no key is read, no corpus text is used. Section keys deliberately do not sort in text order
(D-057)."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

try:
    from experiments import zone_flag_real as zfr
except ImportError:  # tests first: the module does not exist at the base
    zfr = None

REPO = Path(__file__).resolve().parents[1]
ZONES = ['frame', 'grounding', 'method', 'findings', 'reasoning', 'verdict']


def _sec(doc, key, index, pars, fs=3):
    return {'doc_id': doc, 'section_key': key, 'index': index, 'paragraphs': list(pars),
            'frame_size': {p: fs for p in pars}, 'sentences': [f'{doc}:{p}:{i}' for p in pars for i in range(fs)]}


def synthetic():
    """Three kinds plus one other kind; ZP-01 drew some sections (with agreed zones), others are part L's."""
    secs, area_of, drawn, agreed, pop = {}, {}, [], [], {}

    def add(doc, kind, key, index, pars, zones=None, fs=3):
        area_of[doc] = kind
        k = (doc, key)
        secs[k] = _sec(doc, key, index, pars, fs)
        pop[k] = list(pars)
        if zones is not None:
            drawn.append((k, list(pars)))
            for p, z in zip(pars, zones):
                if z is not None:
                    agreed.append(((k, p), z))
    # engineering: keys sort against text order (s9 is first, s1 second, s5 third)
    add('eng-a', 'engineering', 's9', 0, range(0, 6), ['frame', 'grounding', 'findings', 'method', 'reasoning',
                                                       'verdict'])
    add('eng-a', 'engineering', 's1', 1, range(6, 12), ['frame', 'grounding', 'method', 'findings', 'reasoning',
                                                        'verdict'])
    add('eng-a', 'engineering', 's5', 2, range(12, 27))  # part L, 15 paragraphs x 3 = 45 frame sentences: 2 windows
    add('eng-b', 'engineering', 'x2', 0, range(0, 5), ['frame', 'findings', 'grounding', 'reasoning', 'frame'])
    add('eng-b', 'engineering', 'x1', 1, range(5, 10), ['findings', 'findings', None, 'findings', 'findings'])
    add('eng-b', 'engineering', 'x0', 2, range(10, 14))  # part L
    add('eng-c', 'engineering', 'b', 0, range(0, 7), ['frame', 'method', 'grounding', 'findings', 'grounding',
                                                      'verdict', 'reasoning'])
    add('soc-a', 'social-science', 'q', 0, range(0, 5), ['frame', 'reasoning', 'grounding', 'findings', 'verdict'])
    add('soc-a', 'social-science', 'p', 1, range(5, 10), ['frame', 'grounding', 'findings', 'reasoning', 'verdict'])
    add('soc-a', 'social-science', 'o', 2, range(10, 13))  # part L
    add('cmp-a', 'computing', 'm', 0, range(0, 6), ['grounding', 'frame', 'method', 'other', 'findings', 'verdict'])
    add('cmp-a', 'computing', 'l', 1, range(6, 11), ['frame', 'method', 'findings', 'reasoning', 'verdict'])
    add('bio-a', 'biology', 'a', 0, range(0, 5), ['verdict', 'frame', 'grounding', 'frame', 'frame'])
    add('bio-a', 'biology', 'c', 1, range(5, 9))  # another kind: never in part L

    def views(keys):
        return {k: {'heading': 'Synthetic heading',
                    'paragraphs': [{'text': f'Synthetic sentence number {p}.', 'par': p,
                                    'frame': [f'Synthetic sentence number {p}.']} for p in secs[k]['paragraphs']]}
                for k in keys}
    return {'secs': secs, 'pop': pop, 'drawn': drawn, 'zp01_agreed': agreed, 'area_of': area_of, 'zones': ZONES,
            'rendered': 'Zones (synthetic list)', 'views': views, 'inputs_sha256': {'synthetic': '0' * 64}}


def label_model(p):
    def call(prompt):
        return '\n'.join(f'{i}: findings' for i in range(1, 13))
    return call


def judge_model(p):
    def call(prompt):
        n = int(re.search(r'paragraph (\d+)', prompt).group(1))
        return ['stays', 'earlier', 'later', 'cannot tell'][(n + len(prompt) + (p == 'deepseek')) % 4]
    return call


class Interrupt(Exception):
    pass


def counting(inner, stop_after, seen):
    def factory(p):
        m = inner(p)

        def call(prompt):
            seen.append(prompt)
            if len(seen) > stop_after:
                raise Interrupt()
            return m(prompt)
        return call
    return factory


RECORD = REPO / 'experiments' / 'preregistration' / 'zone_flag_real.json'
KEYS = {'MINIMAX_API_KEY': 'fake-test-key', 'DEEPSEEK_API_KEY': 'fake-test-key'}  # a fake environment only
HEAD = 'c' * 40


def confirmed_record(root: Path, data, format_check=True, **over):
    """A confirmed record carrying the real record's rules (so the harness constants match), with the synthetic part L
    count and caps; ``format_check`` as in the real record unless False."""
    real = json.loads(RECORD.read_text(encoding='utf-8'))
    rules = copy.deepcopy(real['rules'])
    rules['count'] = {'part_l': zfr.count_of(data)['part_l']}
    rules['calls'] = dict(rules['calls'], label_max=500, judge_max=500)
    rec = {'gate': 'zone_flag_real', 'threshold': 'synthetic', 'metric': 'synthetic',
           'confirmed_by': 'synthetic test', 'confirmed_at': '2026-12-09T00:00:00Z', 'rules': rules}
    if format_check:
        rec['format_check'] = real['format_check']
    for k, v in over.items():
        rec['rules'][k] = v
    root.mkdir(parents=True, exist_ok=True)
    (root / 'zone_flag_real.json').write_text(json.dumps(rec), encoding='utf-8')
    return rec


def draft_record(root: Path, data):
    rec = {'gate': 'zone_flag_real', 'status': 'draft', 'threshold': 'x', 'metric': 'x',
           'rules': {'count': {'part_l': zfr.count_of(data)['part_l']}, 'calls': {'label_max': 500, 'judge_max': 500},
                     'judges': {'prompt': zfr.JUDGE_PROMPT}}}
    root.mkdir(parents=True, exist_ok=True)
    (root / 'zone_flag_real.draft.json').write_text(json.dumps(rec), encoding='utf-8')


def log_lines(path):
    return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]


def format_model(bad=(), errors=(), seen=None):
    """A fake judge for the format check: answers 'stays' to every synthetic section, an unparsed reply for the
    (provider, section number) pairs in ``bad`` and a provider error for those in ``errors``."""
    from experiments.trial_provider import TrialProviderError
    headings = [s[0] for s in zfr.FORMAT_SECTIONS]

    def factory(p):
        def call(prompt):
            i = next(n for n, h in enumerate(headings) if f'Heading: {h}' in prompt)
            if seen is not None:
                seen.append((p, i))
            if (p, i) in errors:
                raise TrialProviderError('fake transport failure')
            return 'Maybe, it depends.' if (p, i) in bad else 'Stays.'
        return call
    return factory


class Base(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(zfr, 'experiments.zone_flag_real does not exist')
        self.data = synthetic()
        self.tmp = Path(tempfile.mkdtemp())
        self.out, self.rr = self.tmp / 'out', self.tmp / 'records'
        env = mock.patch.dict(os.environ, KEYS)
        env.start()
        self.addCleanup(env.stop)
        if hasattr(zfr, '_git_state'):
            git = mock.patch.object(zfr, '_git_state', return_value=(HEAD, False))
            git.start()
            self.addCleanup(git.stop)

    def run_format(self, factory=None):
        return zfr.format_check(None, self.out, record_root=self.rr, model_factory=factory or format_model())

    def frozen_and_formatted(self, **rec):
        confirmed_record(self.rr, self.data, **rec)
        zfr.freeze(None, self.out, record_root=self.rr, data=self.data)
        self.run_format()


class TestSequencesAndFlag(Base):
    def test_sections_in_text_order_not_key_order(self):  # D-057
        seqs = zfr.sequences(self.data, dict(self.data['zp01_agreed']))
        eng_a = [s['key'] for s in seqs if s['doc'] == 'eng-a']
        self.assertEqual(eng_a, [('eng-a', 's9'), ('eng-a', 's1')])
        self.assertNotIn('biology', {s['kind'] for s in seqs})

    def test_flag_is_the_demo_rule(self):
        seqs = zfr.sequences(self.data, dict(self.data['zp01_agreed']))
        fl = zfr.flags(seqs)
        by = {s['key']: f for s, f in zip(seqs, fl)}
        self.assertEqual(by[('eng-a', 's9')], [False, False, False, True, False, False])
        self.assertEqual(by[('eng-a', 's1')], [False] * 6)
        self.assertEqual(by[('eng-b', 'x2')], [False, False, True, False, True])
        # other is never ranked: the step into and out of 'other' is no flag
        self.assertEqual(by[('cmp-a', 'm')], [False, True, False, False, False, False])

    def test_targets_sorted_controls_in_own_section(self):
        seqs = zfr.sequences(self.data, dict(self.data['zp01_agreed']))
        fl = zfr.flags(seqs)
        eng = [(s, f) for s, f in zip(seqs, fl) if s['kind'] == 'engineering']
        pairs, dropped = zfr.targets([s for s, _ in eng], [f for _, f in eng], 0)
        keys = [(p['doc'], p['index'], p['position']) for p in pairs]
        self.assertEqual(keys, sorted(keys))
        for p in pairs:
            self.assertEqual(p['target_section'], p['control_section'])
            self.assertNotEqual(p['control_position'], 0)
        controls = [(tuple(p['control_section']), p['control_position']) for p in pairs]
        self.assertEqual(len(controls), len(set(controls)))
        # x2 has two flagged and only two unflagged non-first paragraphs (positions 1 and 3): both kept
        self.assertEqual(pairs, zfr.targets([s for s, _ in eng], [f for _, f in eng], 0)[0])
        self.assertIsInstance(dropped, int)

    def test_target_without_control_is_dropped_not_borrowed(self):
        seq = {'key': ('d', 'a'), 'doc': 'd', 'kind': 'engineering', 'index': 0, 'pars': [0, 1, 2],
               'zones': ['findings', 'grounding', 'frame']}
        pairs, dropped = zfr.targets([seq], [[False, True, True]], 0)
        self.assertEqual((pairs, dropped), ([], 2))

    def test_at_most_150_targets(self):
        seqs = [{'key': ('d', f'{i:03d}'), 'doc': 'd', 'kind': 'engineering', 'index': i, 'pars': [0, 1, 2, 3],
                 'zones': ['findings', 'grounding', 'grounding', 'grounding']} for i in range(200)]
        pairs, dropped = zfr.targets(seqs, [[False, True, False, False]] * 200, 0)
        self.assertEqual(len(pairs) + dropped, 150)


class TestPositiveControl(Base):
    def test_moved_items(self):
        seqs = zfr.sequences(self.data, dict(self.data['zp01_agreed']))
        fl = zfr.flags(seqs)
        eng = [(s, f) for s, f in zip(seqs, fl) if s['kind'] == 'engineering']
        items, skipped = zfr.positive_control([s for s, _ in eng], [f for _, f in eng], self.data['secs'], 0)
        moved = [i for i in items if i['role'] == 'moved']
        unmoved = [i for i in items if i['role'] == 'unmoved']
        self.assertEqual(len(moved), len(unmoved))
        self.assertTrue(moved)
        for m, u in zip(moved, unmoved):
            self.assertEqual(m['target'], u['target'])
            old, new = u['shown'].index(u['target']), m['shown'].index(m['target'])
            self.assertGreaterEqual(abs(new - old), 2)
            self.assertNotEqual(old, 0)
            rest = [p for p in u['shown'] if p != u['target']]
            self.assertEqual([p for p in m['shown'] if p != m['target']], rest)
            self.assertIn(m['target'], m['window'])
        flagged_keys = {s['key'] for s, f in eng if any(f)}
        self.assertFalse({tuple(i['section']) for i in items} & flagged_keys)

    def test_moved_window_must_hold_both_positions(self):
        sec = _sec('d', 'a', 0, range(20), fs=3)  # 60 frame sentences: windows of 13 and 7 paragraphs
        shown = list(range(20))
        self.assertIsNone(zfr.window_holding(sec, shown, 19, 2))
        self.assertIsNotNone(zfr.window_holding(sec, shown, 5, 2))


class TestJudgeJobs(Base):
    def _items(self):
        agreed = dict(self.data['zp01_agreed'])
        return zfr.judge_items(self.data, agreed)

    def test_prompt_names_no_zone_flag_or_rule(self):
        low = zfr.JUDGE_PROMPT.lower()
        for w in ZONES + ['zone', 'flag', 'control', 'moved', 'rank', 'backward', 'other']:
            self.assertNotIn(w, low)
        for a in ('stays', 'earlier', 'later', 'cannot tell'):
            self.assertIn(a, low)

    def test_roles_not_told_by_order_or_text(self):
        items, info = self._items()
        roles = [i['role'] for i in items]
        self.assertEqual(set(roles), {'flagged', 'control', 'moved', 'unmoved'})
        self.assertNotEqual(roles, sorted(roles, key=['flagged', 'control', 'moved', 'unmoved'].index))
        views = self.data['views']({tuple(i['section']) for i in items})
        jobs = zfr.judge_jobs(items)
        for j in jobs:
            self.assertNotRegex(j[0], 'flag|control|moved|unmoved|engineering|social|computing')
        for it in items:
            text = zfr.item_prompt(views[tuple(it['section'])], it)
            for w in ('flag', 'control', 'moved', 'zone'):
                self.assertNotIn(w, text.lower())
        # same section, same shown list and target: the same prompt whatever the role
        a = dict(items[0])
        b = dict(a, role='unmoved' if a['role'] != 'unmoved' else 'flagged')
        v = views[tuple(a['section'])]
        self.assertEqual(zfr.item_prompt(v, a), zfr.item_prompt(v, b))

    def test_shuffle_is_seeded(self):
        self.assertEqual(self._items()[0], self._items()[0])

    def test_parse_answer(self):
        self.assertEqual(zfr.parse_answer('Stays.'), 'stays')
        self.assertEqual(zfr.parse_answer('  cannot tell '), 'cannot tell')
        self.assertEqual(zfr.parse_answer('**later**'), 'later')
        self.assertIsNone(zfr.parse_answer('earlier or later'))
        self.assertIsNone(zfr.parse_answer(''))


class TestReading(Base):
    def test_five_readings_in_order(self):
        good = {'diff': 0.5, 'lo': 0.3, 'hi': 0.7}
        f = (lambda **k: dict({'pairs': 100, 'precision': 0.5, 'base': 0.2, 'diff': 0.3, 'lo': 0.1, 'hi': 0.5}, **k))
        R = zfr.READINGS
        self.assertEqual(R, ('instrument blind', 'cannot tell at this size', 'points at paragraphs readers would move',
                             'noise on real text', 'not shown'))
        self.assertEqual(zfr.reading_rule({'diff': 0.1, 'lo': 0.05, 'hi': 0.2}, f()), R[0])
        self.assertEqual(zfr.reading_rule({'diff': 0.3, 'lo': 0.0, 'hi': 0.6}, f()), R[0])
        self.assertEqual(zfr.reading_rule(good, f(base=0.71)), R[0])
        self.assertEqual(zfr.reading_rule(good, f(pairs=59)), R[1])  # (0) before (1)
        self.assertEqual(zfr.reading_rule({'diff': 0.1, 'lo': 0.05, 'hi': 0.2}, f(pairs=10)), R[0])
        self.assertEqual(zfr.reading_rule(good, f()), R[2])
        self.assertEqual(zfr.reading_rule(good, f(precision=0.29)), R[4])
        self.assertEqual(zfr.reading_rule(good, f(diff=0.0, lo=-0.1, hi=0.1)), R[3])
        self.assertEqual(zfr.reading_rule(good, f(precision=0.05, diff=0.02, lo=-0.05, hi=0.1)), R[3])
        self.assertEqual(zfr.reading_rule(good, f(precision=0.2, diff=0.05, lo=-0.05, hi=0.15)), R[4])

    def test_would_move_needs_both_judges(self):
        self.assertTrue(zfr.would_move('earlier', 'later'))
        self.assertFalse(zfr.would_move('earlier', 'stays'))
        self.assertFalse(zfr.would_move('earlier', 'cannot tell'))
        self.assertFalse(zfr.would_move(None, 'later'))


class TestCommands(Base):
    def test_draft_record_drives_nothing(self):
        draft_record(self.rr, self.data)
        for cmd in (lambda: zfr.freeze(None, self.out, record_root=self.rr, data=self.data),
                    lambda: zfr.label(None, self.out, record_root=self.rr, data=self.data, model_factory=label_model),
                    lambda: zfr.judge(None, self.out, record_root=self.rr, data=self.data, model_factory=judge_model),
                    lambda: zfr.read(None, self.out, record_root=self.rr, data=self.data)):
            with self.assertRaises(SystemExit) as cm:
                cmd()
            self.assertIn('refused', str(cm.exception))
        self.assertFalse(any(self.out.rglob('*.jsonl')))

    def test_count_equals_freeze_or_stop(self):
        part_l = zfr.count_of(self.data)['part_l']
        self.assertEqual(part_l['engineering']['paragraphs'], 15 + 4)
        self.assertEqual(part_l['social-science']['paragraphs'], 3)
        self.assertEqual(part_l['computing']['paragraphs'], 0)
        self.assertEqual(part_l['engineering']['windows'], 3)
        confirmed_record(self.rr, self.data, count={'part_l': dict(part_l, total={'paragraphs': 1})})
        with self.assertRaises(SystemExit) as cm:
            zfr.freeze(None, self.out, record_root=self.rr, data=self.data)
        self.assertIn('stopped', str(cm.exception))

    def test_full_run_once_each(self):
        self.frozen_and_formatted()
        lab = zfr.label(None, self.out, record_root=self.rr, data=self.data, model_factory=label_model)
        self.assertEqual(lab['jobs'], len(zfr.label_jobs_of(zfr._frozen(self.out, self.rr)[0])))
        jud = zfr.judge(None, self.out, record_root=self.rr, data=self.data, model_factory=judge_model)
        self.assertGreater(jud['items'], 0)
        res = zfr.read(None, self.out, record_root=self.rr, data=self.data)
        self.assertIn(res['reading'], zfr.READINGS)
        self.assertIn('engineering', res['per_kind'])
        self.assertIn('kappa', res['pooled']['flag'])
        for cmd in (lambda: zfr.freeze(None, self.out, record_root=self.rr, data=self.data),
                    lambda: zfr.label(None, self.out, record_root=self.rr, data=self.data, model_factory=label_model),
                    lambda: zfr.judge(None, self.out, record_root=self.rr, data=self.data, model_factory=judge_model),
                    lambda: zfr.read(None, self.out, record_root=self.rr, data=self.data)):
            with self.assertRaises(SystemExit) as cm:
                cmd()
            self.assertIn('refused', str(cm.exception))

    def test_judge_refuses_another_prompt(self):
        # the prompt is one of the harness constants: freeze already refuses (A195 point 13), so nothing runs
        rules = json.loads(RECORD.read_text(encoding='utf-8'))['rules']
        confirmed_record(self.rr, self.data, judges=dict(rules['judges'], prompt='another prompt'))
        with self.assertRaises(SystemExit) as cm:
            zfr.freeze(None, self.out, record_root=self.rr, data=self.data)
        self.assertIn('refused', str(cm.exception))
        for cmd in (lambda: self.run_format(),
                    lambda: zfr.judge(None, self.out, record_root=self.rr, data=self.data, model_factory=judge_model)):
            with self.assertRaises(SystemExit):
                cmd()
        self.assertFalse(self.out.exists() and any(self.out.iterdir()))

    def _resumes(self, stage, factory_inner, log):
        seen = []
        with self.assertRaises(Interrupt):
            stage(counting(factory_inner, 3, seen))
        before = log_lines(log)
        done = {r['key'] for r in before if r.get('event') == 'outcome'}
        sent_before = {k: sum(1 for r in before if r.get('key') == k and r.get('event') == 'sent') for k in done}
        stage(factory_inner)
        after = log_lines(log)
        for k in done:
            self.assertEqual(sum(1 for r in after if r.get('key') == k and r.get('event') == 'sent'), sent_before[k])
            self.assertEqual(sum(1 for r in after if r.get('key') == k and r.get('event') == 'outcome'), 1)

    def test_label_continues_from_its_log(self):
        self.frozen_and_formatted()
        self._resumes(lambda f: zfr.label(None, self.out, record_root=self.rr, data=self.data, model_factory=f),
                      label_model, self.out / 'label' / 'first.jsonl')
        self.assertTrue((self.out / 'label.json').exists())

    def test_judge_continues_from_its_log(self):
        self.frozen_and_formatted()
        zfr.label(None, self.out, record_root=self.rr, data=self.data, model_factory=label_model)
        self._resumes(lambda f: zfr.judge(None, self.out, record_root=self.rr, data=self.data, model_factory=f),
                      judge_model, self.out / 'judge' / 'first.jsonl')
        self.assertTrue((self.out / 'judge.json').exists())


class TestFormatCheck(Base):
    """A195: the record's format_check on a fake provider only."""

    def setUp(self):
        super().setUp()
        confirmed_record(self.rr, self.data)
        zfr.freeze(None, self.out, record_root=self.rr, data=self.data)

    def label(self, factory=label_model):
        return zfr.label(None, self.out, record_root=self.rr, data=self.data, model_factory=factory)

    def judge(self, factory=judge_model):
        return zfr.judge(None, self.out, record_root=self.rr, data=self.data, model_factory=factory)

    def assertNothingSent(self, seen):
        self.assertEqual(seen, [])
        self.assertFalse((self.out / 'format').exists())
        self.assertFalse((self.out / 'format.json').exists())

    def test_synthetic_sections(self):
        secs = zfr.FORMAT_SECTIONS
        self.assertEqual(len(secs), 10)
        self.assertEqual(len({h for h, _, _ in secs}), 10)
        prompts = zfr.format_prompts()
        self.assertEqual(len(prompts), 10)
        for (heading, pars, number), prompt in zip(secs, prompts):
            self.assertTrue(4 <= len(pars) <= 8, heading)
            self.assertTrue(1 <= number <= len(pars), heading)
            view, item = zfr.format_view_item(heading, pars, number)
            self.assertEqual(prompt, zfr.item_prompt(view, item))
            self.assertIn(f'Look at paragraph {number}.', prompt)
            self.assertIn(f'{len(pars)}. ', prompt)
            self.assertNotIn(f'{len(pars) + 1}. ', prompt)
            self.assertTrue(prompt.startswith(zfr.JUDGE_PROMPT.split('{section}')[0]))
        self.assertEqual(zfr.format_prompts(), prompts)  # fixed, the same ten for both judges

    def test_pass_at_8_for_each_judge(self):
        seen = []
        res = self.run_format(format_model(bad={('minimax', 0), ('minimax', 5)}, seen=seen))
        self.assertEqual(res['parsed'], {'minimax': 8, 'deepseek': 10})
        self.assertTrue(res['passed'])
        self.assertEqual(res['calls'], 20)
        self.assertEqual(len(seen), 20)
        self.assertEqual(sorted(seen), sorted((p, i) for p in zfr.MODELS for i in range(10)))
        stored = json.loads((self.out / 'format.json').read_text(encoding='utf-8'))
        self.assertEqual(stored['parsed'], res['parsed'])
        self.assertNotIn('Stays', json.dumps(stored))
        self.assertNotIn('Maybe', json.dumps(stored))

    def test_fail_at_7_writes_fail_and_stops(self):
        with self.assertRaises(SystemExit) as cm:
            self.run_format(format_model(bad={('deepseek', 1), ('deepseek', 2), ('deepseek', 9)}))
        self.assertIn('stopped', str(cm.exception))
        stored = json.loads((self.out / 'format.json').read_text(encoding='utf-8'))
        self.assertEqual(stored['parsed'], {'minimax': 10, 'deepseek': 7})
        self.assertFalse(stored['passed'])
        self.assertEqual(stored['calls'], 20)

    def test_error_is_the_one_attempt_not_parsed_not_resent(self):
        seen = []
        res = self.run_format(format_model(errors={('deepseek', 4)}, seen=seen))
        self.assertEqual(res['parsed'], {'minimax': 10, 'deepseek': 9})
        self.assertEqual(seen.count(('deepseek', 4)), 1)
        lines = log_lines(self.out / 'format' / 'first.jsonl')
        for p in zfr.MODELS:
            for i in range(10):
                mine = [r for r in lines if r.get('provider') == p and r.get('section') == i]
                self.assertEqual(sum(r['event'] == 'sent' for r in mine), 1)
                self.assertEqual(sum(r['event'] == 'outcome' for r in mine), 1)
        self.assertTrue(any(r['event'] == 'error' for r in lines))

    def test_uses_fresh_factory_with_zp01_settings(self):
        calls = []

        def fake_fresh(settings):
            calls.append(settings)
            return format_model()
        with mock.patch.object(zfr.mz, 'fresh_factory', fake_fresh):
            zfr.format_check(None, self.out, record_root=self.rr)
        self.assertEqual(calls, [zfr.zp.SETTINGS])

    def test_second_run_refused(self):
        self.run_format()
        seen = []
        with self.assertRaises(SystemExit) as cm:
            self.run_format(format_model(seen=seen))
        self.assertIn('refused', str(cm.exception))
        self.assertEqual(seen, [])

    def test_log_line_alone_refuses(self):
        (self.out / 'format').mkdir()
        (self.out / 'format' / 'first.jsonl').write_text('{"event": "sent"}\n', encoding='utf-8')
        seen = []
        with self.assertRaises(SystemExit) as cm:
            self.run_format(format_model(seen=seen))
        self.assertIn('refused', str(cm.exception))
        self.assertEqual(seen, [])

    def test_interrupted_run_leaves_no_result_and_is_refused(self):
        seen = []
        with self.assertRaises(Interrupt):
            self.run_format(counting(lambda p: format_model()(p), 3, seen))
        self.assertFalse((self.out / 'format.json').exists())
        again = []
        with self.assertRaises(SystemExit) as cm:
            self.run_format(format_model(seen=again))
        self.assertIn('refused', str(cm.exception))
        self.assertEqual(again, [])
        for cmd in (self.label, self.judge):
            with self.assertRaises(SystemExit) as cm:
                cmd()
            self.assertIn('refused', str(cm.exception))

    def test_label_and_judge_refuse_without_a_pass(self):
        for cmd in (self.label, self.judge):
            with self.assertRaises(SystemExit) as cm:
                cmd()
            self.assertIn('refused', str(cm.exception))
        self.assertFalse((self.out / 'label').exists())
        with self.assertRaises(SystemExit):
            self.run_format(format_model(bad={('minimax', i) for i in range(3)}))
        for cmd in (self.label, self.judge):
            with self.assertRaises(SystemExit) as cm:
                cmd()
            self.assertIn('refused', str(cm.exception))
        self.assertFalse((self.out / 'label').exists())
        self.assertFalse((self.out / 'judge').exists())

    def test_refused_when_label_has_started(self):
        for make in (lambda: (self.out / 'label').mkdir() or (self.out / 'label' / 'first.jsonl').write_text(''),
                     lambda: (self.out / 'label.json').write_text('{}')):
            make()
            seen = []
            with self.assertRaises(SystemExit) as cm:
                self.run_format(format_model(seen=seen))
            self.assertIn('refused', str(cm.exception))
            self.assertNothingSent(seen)

    def test_record_without_format_check_refuses(self):
        tmp = Path(tempfile.mkdtemp())
        out, rr = tmp / 'out', tmp / 'records'
        confirmed_record(rr, self.data, format_check=False)
        zfr.freeze(None, out, record_root=rr, data=self.data)
        seen = []
        with self.assertRaises(SystemExit) as cm:
            zfr.format_check(None, out, record_root=rr, model_factory=format_model(seen=seen))
        self.assertIn('refused', str(cm.exception))
        self.assertEqual(seen, [])
        self.assertFalse((out / 'format').exists() or (out / 'format.json').exists())

    def test_key_missing_refuses_before_any_call(self):
        for name in KEYS:
            seen = []
            with mock.patch.dict(os.environ, {name: ''}):  # explicitly empty: missing, as trial_provider reads it
                with self.assertRaises(SystemExit) as cm:
                    self.run_format(format_model(seen=seen))
            self.assertIn('refused', str(cm.exception))
            self.assertNothingSent(seen)

    def test_hash_or_commit_mismatch_refuses(self):
        seen = []
        with mock.patch.object(zfr, '_git_state', return_value=('d' * 40, False)):
            for cmd in (lambda: self.run_format(format_model(seen=seen)), self.label, self.judge,
                        lambda: zfr.read(None, self.out, record_root=self.rr, data=self.data)):
                with self.assertRaises(SystemExit) as cm:
                    cmd()
                self.assertIn('refused', str(cm.exception))
        self.assertNothingSent(seen)
        rec = self.rr / 'zone_flag_real.json'
        rec.write_text(rec.read_text(encoding='utf-8') + '\n', encoding='utf-8')
        with self.assertRaises(SystemExit) as cm:
            self.run_format(format_model(seen=seen))
        self.assertIn('refused', str(cm.exception))
        self.assertNothingSent(seen)

    def test_format_calls_in_neither_cap_counter(self):
        self.run_format()
        self.assertEqual(sum(r['event'] == 'sent' for r in log_lines(self.out / 'format' / 'first.jsonl')), 20)
        self.assertEqual(zfr.zp.calls_so_far(self.out / 'label'), 0)
        self.assertEqual(zfr.zp.calls_so_far(self.out / 'judge'), 0)
        lab = self.label()
        self.assertEqual(lab['calls_total'], zfr.zp.calls_so_far(self.out / 'label'))
        jud = self.judge()
        self.assertEqual(jud['calls_total'], zfr.zp.calls_so_far(self.out / 'judge'))

    def test_main_has_format(self):
        with mock.patch.object(zfr, 'format_check', return_value={'passed': True}) as fc:
            self.assertEqual(zfr.main(['format', '--root', str(self.tmp)]), 0)
        self.assertEqual(fc.call_args[0][:2], (str(self.tmp), self.tmp / zfr.OUT))
        self.assertIn('format', zfr.__doc__)


class TestRecordDuties(Base):
    """A195 points 10 to 15."""

    def test_judge_builds_every_prompt_before_its_first_call(self):  # point 11
        self.frozen_and_formatted()
        zfr.label(None, self.out, record_root=self.rr, data=self.data, model_factory=label_model)
        f, _ = zfr._frozen(self.out, self.rr)
        items = zfr._judge_plan(f, self.data, self.out)[0]
        last = items[-1]
        views = self.data['views']

        def broken(keys):
            got = views(keys)
            v = got[tuple(last['section'])]
            v['paragraphs'] = [q for q in v['paragraphs'] if q['par'] != last['target']]
            return got
        data = dict(self.data, views=broken)
        seen = []
        with self.assertRaises(SystemExit) as cm:
            zfr.judge(None, self.out, record_root=self.rr, data=data, model_factory=counting(judge_model, 10 ** 6, seen))
        self.assertIn('stopped', str(cm.exception))
        self.assertEqual(seen, [])
        self.assertFalse((self.out / 'judge' / 'first.jsonl').exists())

    def test_freeze_checks_text_order_of_both_parts(self):  # point 12
        self.data['secs'][('eng-a', 's5')]['index'] = -1  # part L's section placed before ZP-01's by index only
        zfr.part_l_windows(self.data)  # part L alone agrees
        zfr.sequences(self.data, dict(self.data['zp01_agreed']))  # ZP-01's alone agree
        confirmed_record(self.rr, self.data)
        with self.assertRaises(SystemExit) as cm:
            zfr.freeze(None, self.out, record_root=self.rr, data=self.data)
        self.assertIn('stopped', str(cm.exception))
        self.assertFalse((self.out / 'freeze.json').exists())

    def test_constants_equal_the_record(self):  # point 13
        real = json.loads(RECORD.read_text(encoding='utf-8'))
        self.assertEqual(zfr.constants_mismatch(real), [])
        r = real['rules']
        self.assertEqual(r['seeds'], zfr.SEEDS)
        self.assertEqual(r['figures']['draws'], zfr.DRAWS)
        self.assertEqual(r['judges']['answers'], list(zfr.ANSWERS))
        self.assertEqual(r['readings']['order'], list(zfr.READINGS))
        self.assertEqual(r['limits'], zfr.LIMITS_TEXT)
        self.assertEqual(r['judges']['prompt'], zfr.JUDGE_PROMPT)
        for path, value in ((('readings', 'bars', 'precision_bar'), 0.31), (('seeds', 'judge_shuffle'), 1),
                            (('targets', 'max_per_kind'), 151), (('kinds', 'order'), ['computing']),
                            (('figures', 'draws'), 1999), (('limits',), [])):
            rec = copy.deepcopy(real)
            o = rec['rules']
            for k in path[:-1]:
                o = o[k]
            o[path[-1]] = value
            self.assertTrue(zfr.constants_mismatch(rec), path)
        rules = copy.deepcopy(real['rules'])
        rules['readings']['bars']['precision_bar'] = 0.31
        confirmed_record(self.rr, self.data, readings=rules['readings'])
        with self.assertRaises(SystemExit) as cm:
            zfr.freeze(None, self.out, record_root=self.rr, data=self.data)
        self.assertIn('refused', str(cm.exception))
        self.assertFalse((self.out / 'freeze.json').exists())

    def test_read_reports_format_and_literal_asked_once(self):  # points 10 and 14
        self.frozen_and_formatted()
        zfr.label(None, self.out, record_root=self.rr, data=self.data, model_factory=label_model)
        asked = set()

        def flaky(p):
            inner = judge_model(p)

            def call(prompt):
                n = int(re.search(r'paragraph (\d+)', prompt).group(1))
                if p == 'deepseek' and n % 2 and (p, prompt) not in asked:
                    asked.add((p, prompt))
                    return 'no idea at all'
                return inner(prompt)
            return call
        zfr.judge(None, self.out, record_root=self.rr, data=self.data, model_factory=flaky)
        res = zfr.read(None, self.out, record_root=self.rr, data=self.data)
        fc = json.loads((self.out / 'format.json').read_text(encoding='utf-8'))
        self.assertEqual(res['format_check'], {'parsed': fc['parsed'], 'calls': 20, 'passed': True,
                                               'outside_caps': True})
        for k in ('pooled', 'per_kind'):
            self.assertNotIn('format', json.dumps(res[k]))
        lines = log_lines(self.out / 'judge' / 'first.jsonl')
        over = {r['key'] for r in lines if r.get('event') == 'outcome' and r['attempts'] > 1}
        self.assertTrue(over)
        lit = res['asked_once_literal']
        self.assertEqual(lit['jobs_over_one_attempt'], len(over))
        self.assertIn('decides nothing', lit['note'])
        items = json.loads((self.out / 'judge_plan.json').read_text(encoding='utf-8'))['items']
        answers = zfr._answers(self.out / 'judge', items)
        cut = {}
        for n, pair in answers.items():
            cut[n] = tuple(None if f'zj:{p}:{n:05d}' in over else a for p, a in zip(zfr.MODELS, pair))
        want = zfr.figures(items, cut)
        self.assertEqual(lit['pooled'], json.loads(json.dumps(want)))
        self.assertEqual(lit['reading'], zfr.reading_rule(want['instrument'], want['flag']))
        self.assertEqual(res['pooled'], json.loads(json.dumps(zfr.figures(items, answers))))
        self.assertNotEqual(lit['pooled'], res['pooled'])

    def test_freeze_records_the_commit_and_refuses_a_changed_tree(self):  # point 15
        confirmed_record(self.rr, self.data)
        with mock.patch.object(zfr, '_git_state', return_value=(HEAD, True)):
            with self.assertRaises(SystemExit) as cm:
                zfr.freeze(None, self.out, record_root=self.rr, data=self.data)
        self.assertIn('refused', str(cm.exception))
        self.assertFalse((self.out / 'freeze.json').exists())
        rec = zfr.freeze(None, self.out, record_root=self.rr, data=self.data)
        self.assertEqual(rec['commit'], HEAD)

    def test_git_state_reads_this_checkout(self):  # point 15, the unpatched helper
        head, dirty = zfr.git_state()
        want = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True).stdout.strip()
        self.assertEqual(head, want)
        self.assertIsInstance(dirty, bool)

    def test_code_lists_every_repository_module_imported(self):  # point 15
        lazy = ('experiments.zone_flag_real', 'experiments.zone_context', 'experiments.zone_reader_local',
                'experiments.preregistration', 'experiments.trial_provider', 'experiments.planted_misplacement',
                'experiments.moves_paragraphs', 'service.review_placement')
        code = ('import importlib, json, sys\nfrom pathlib import Path\n'
                f'for m in {lazy!r}: importlib.import_module(m)\n'
                'r = Path.cwd().resolve()\n'
                'print(json.dumps(sorted(str(Path(m.__file__).resolve().relative_to(r)) for m in list(sys.modules.values())'
                ' if getattr(m, "__file__", None) and Path(m.__file__).resolve().is_relative_to(r))))')
        got = subprocess.run([sys.executable, '-c', code], cwd=REPO, capture_output=True, text=True, check=True)
        tracked = set(subprocess.run(['git', 'ls-files'], cwd=REPO, capture_output=True, text=True,
                                     check=True).stdout.splitlines())  # a .venv inside the root is not repository code
        loaded = set(json.loads(got.stdout)) & tracked - {'experiments/zone_flag_real.py'}
        self.assertEqual(loaded - set(zfr.CODE), set())
        for n in ('zone_order', 'zone_sequences', 'annotation_sample', 'epistemic_corpus', 'membership'):
            self.assertIn(f'experiments/{n}.py', zfr.CODE)
        self.assertEqual(len(zfr.CODE), len(set(zfr.CODE)))
        self.assertTrue(all((REPO / c).is_file() for c in zfr.CODE))


class TestDraftRecord(unittest.TestCase):
    def test_draft_carries_the_rules(self):
        self.assertIsNotNone(zfr, 'experiments.zone_flag_real does not exist')
        path = REPO / 'experiments' / 'preregistration' / 'zone_flag_real.draft.json'
        rec = json.loads(path.read_text(encoding='utf-8'))
        self.assertNotIn('confirmed_by', rec)
        confirmed = REPO / 'experiments' / 'preregistration' / 'zone_flag_real.json'
        if confirmed.exists():  # the promoted record (part 2): the draft's rules, unchanged but for the caps' status
            con = json.loads(confirmed.read_text(encoding='utf-8'))
            same = lambda r: [r['threshold'], r['metric'], r['inputs'],
                              dict(r['rules'], calls=dict(r['rules']['calls'], status=None))]
            self.assertEqual(same(con), same(rec))
        self.assertEqual(rec['gate'], zfr.GATE)
        self.assertEqual(rec['rules']['judges']['prompt'], zfr.JUDGE_PROMPT)
        self.assertEqual(rec['rules']['seeds'], zfr.SEEDS)
        names = {p['name'] for p in rec['proposals']}
        for n in ('judge_shuffle_seed', 'positive_control_draw', 'positive_control_sections_and_skips'):
            self.assertIn(n, names)
        self.assertTrue(rec['part_2_commands'])
        self.assertEqual(rec['rules']['readings']['order'], list(zfr.READINGS))


if __name__ == '__main__':
    unittest.main()
