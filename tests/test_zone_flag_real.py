"""ZP-14 part 1: the harness of experiments/zone_flag_real.py on synthetic data and fake providers only.

No provider is called, no key is read, no corpus text is used. Section keys deliberately do not sort in text order
(D-057)."""
from __future__ import annotations

import json
from pathlib import Path
import re
import tempfile
import unittest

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


def confirmed_record(root: Path, data, **over):
    rec = {'gate': 'zone_flag_real', 'threshold': 'synthetic', 'metric': 'synthetic',
           'confirmed_by': 'synthetic test', 'confirmed_at': '2026-12-09T00:00:00Z',
           'rules': {'count': {'part_l': zfr.count_of(data)['part_l']},
                     'calls': {'label_max': 500, 'judge_max': 500},
                     'judges': {'prompt': zfr.JUDGE_PROMPT}}}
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


class Base(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(zfr, 'experiments.zone_flag_real does not exist')
        self.data = synthetic()
        self.tmp = Path(tempfile.mkdtemp())
        self.out, self.rr = self.tmp / 'out', self.tmp / 'records'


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
        confirmed_record(self.rr, self.data)
        zfr.freeze(None, self.out, record_root=self.rr, data=self.data)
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
        confirmed_record(self.rr, self.data, judges={'prompt': 'another prompt'})
        zfr.freeze(None, self.out, record_root=self.rr, data=self.data)
        zfr.label(None, self.out, record_root=self.rr, data=self.data, model_factory=label_model)
        with self.assertRaises(SystemExit):
            zfr.judge(None, self.out, record_root=self.rr, data=self.data, model_factory=judge_model)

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
        confirmed_record(self.rr, self.data)
        zfr.freeze(None, self.out, record_root=self.rr, data=self.data)
        self._resumes(lambda f: zfr.label(None, self.out, record_root=self.rr, data=self.data, model_factory=f),
                      label_model, self.out / 'label' / 'first.jsonl')
        self.assertTrue((self.out / 'label.json').exists())

    def test_judge_continues_from_its_log(self):
        confirmed_record(self.rr, self.data)
        zfr.freeze(None, self.out, record_root=self.rr, data=self.data)
        zfr.label(None, self.out, record_root=self.rr, data=self.data, model_factory=label_model)
        self._resumes(lambda f: zfr.judge(None, self.out, record_root=self.rr, data=self.data, model_factory=f),
                      judge_model, self.out / 'judge' / 'first.jsonl')
        self.assertTrue((self.out / 'judge.json').exists())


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
