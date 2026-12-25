"""Offline tests for experiments.d159_relabel (MV-134 Step 1). Invented text and a fake client only; no request leaves."""
from __future__ import annotations

from collections import Counter
import contextlib
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import zlib

import numpy as np

from experiments import d112_v3_scheme as v3
from experiments import d114_atomic_scheme as d114
from experiments import d132_definition_round as d132
from experiments import d135_own_conclusion as d135
from experiments import d159_relabel as exp
from experiments import move_tagger_multi as mtm
from experiments import moves_targets as mt
from tests.test_d132_definition_round import VIEW, _asked
from tests.test_public_checkers import repository_files
from tests.test_llm_unload import D089_UNLOAD_BEFORE_D196

REPO = Path(__file__).resolve().parents[1]
OWN = 'states_own_conclusion'
LINE = 'Scheme-Frozen: wording-M+states_own_conclusion'
KEPT = ['hedged', 'cites_source', 'quantified', 'evaluative', 'comparative_or_contrastive', 'causal_or_explanatory',
        'signposting_or_metadiscourse']
STORED = ['hedged', 'boosted', *KEPT[1:5], 'scope_or_limitation', *KEPT[5:]]
MODEL = {'gemma': 'c2.gemma-26b', 'qwen': 'c0.qwen3.8-27b-hq'}
STAGES = ['discovery-role', 'discovery-mark', 'public-role', 'public-mark']
NAMES = ['other', *(r['name'] for r in v3.build_v3_scheme()['roles'])]
TEST_HALF = [f'locked{k}' for k in range(29)]


def rule_soft(kind, a, b):
    """The row's label rule, written out: the same gives the label, a difference 0.5/0.5, unsure or missing nothing."""
    if a in (None, 'unsure') or b in (None, 'unsure'):
        return None
    if kind == 'role':
        return {a: 1.0} if a == b else {a: 0.5, b: 0.5}
    return {'yesyes': 1.0, 'nono': 0.0}.get(a + b, 0.5)


def cell(kind, a, b):
    return {'A': a, 'B': b, 'soft': rule_soft(kind, a, b)}


def text_of(doc, section, i):
    return f'Made up line {doc} {section} {i} about a pump.'


def section(doc, name, n, **more):
    frame = [text_of(doc, name, i) for i in range(n)]
    cut = max(1, n // 2)
    return {'doc': doc, 'section': name, 'heading': 'Invented', **more, 'paragraphs': [
        {'text': ' '.join(x), 'frame': x} for x in (frame[:cut], frame[cut:]) if x]}


class Invented:
    """MV-84's and OOD-01's files in small, on invented text, in a git checkout whose origin/main can be set."""

    def __init__(self, root: Path, docs=6, public=8, n=24, seed=5, test_half=None):
        self.root, rng = root, np.random.default_rng(seed)
        for name in ('mv84', 'ood', 'moves/mv40-r313', 'moves/mv33-r313', 'repo/docs', 'repo/rec'):
            (root / name).mkdir(parents=True)

        def some(values):
            return values[int(rng.integers(len(values)))]
        secs, table = [], []
        for d in range(docs):
            for s in ('s1', 's2'):
                secs.append(section(f'doc{d}', s, n + 3, area='physics', use='main'))
                for i in [*range(1, n // 2), *range(n // 2 + 2, n)]:  # two stretches with a gap
                    table.append({
                        'doc': f'doc{d}', 'section': s, 'sentence': i, 'area': 'physics', 'use': 'main', 'counts': True,
                        'top_up': [], 'fold': d % 5, 'role': cell('role', some([*NAMES, None]), some(NAMES[:3])),
                        'marks': {m: cell('mark', some(['yes', 'no']), some(['yes', 'no', 'unsure', None])) for m in STORED}})
        self.table = table
        osecs, otable = [], []
        for d in range(public):
            source = 'gutenberg' if d >= public - 3 else 'arxiv'
            osecs.append(section(f'pub{d}', 's', n + 5, domain=f'{source}_x', super_domain='x', source=source))
            for i in range(2, n):
                role = {'A': some(NAMES), 'B': some([*NAMES[:3], None])}
                otable.append({'doc': f'pub{d}', 'domain': f'{source}_x', 'super_domain': 'x', 'section': 's', 'index': i,
                               'role': role, 'agreed_role': None, 'agreed_marks': {}, 'teacher_complete': True,
                               'marks': {m: {'A': some(['yes', 'no']), 'B': some(['yes', 'no'])} for m in STORED}})
        self.otable = otable
        for where, name, rows in (('mv84', 'sections_compat.jsonl', secs), ('mv84', 'table_compat.jsonl', table),
                                  ('ood', 'sections.jsonl', osecs), ('ood', 'table_compat.jsonl', otable)):
            (root / where / name).write_bytes(d132.row_bytes(rows))

        def sha(p):
            return d132._sha((root / p).read_bytes())
        records = {'rec/mv84.json': {'artifacts_sha256': {k: sha(f'mv84/{k}') for k in ('sections_compat.jsonl',
                                                                                       'table_compat.jsonl')}},
                   'rec/ood.json': {'pool_sha256': {'sections.jsonl': sha('ood/sections.jsonl')}}}
        for name, obj in records.items():
            (root / 'repo' / name).write_text(json.dumps(obj))
        (root / 'moves/mv40-r313/freeze.json').write_text(json.dumps(
            {'test': {'order': [{'section': [d, 's']} for d in (test_half or TEST_HALF)]}}))
        (root / 'moves/mv33-r313/freeze.json').write_text(json.dumps({'sections': [{'key': ['other', 's']}]}))
        self.at = exp.At(out=root / 'out', record=root / 'repo/rec/d159.json', mv84=root / 'mv84', ood=root / 'ood',
                         moves=root / 'moves', mv84_record=root / 'repo/rec/mv84.json',
                         ood_record=root / 'repo/rec/ood.json', decisions=root / 'repo/docs/decisions.md')
        self.at.decisions.write_text('# Decisions\n')

    def git(self, *args):
        subprocess.run(['git', '-c', 'user.name=x', '-c', 'user.email=x@example.org', '-c', 'commit.gpgsign=false', *args],
                       cwd=self.root / 'repo', check=True, capture_output=True)

    def merge(self, decision=f'## D-999\n\n{LINE}\n', record=True):
        """Put the record and the decision on origin/main, or only one of them."""
        if not (self.root / 'repo/.git').exists():
            self.git('init', '-q')
        self.at.decisions.write_text('# Decisions\n\n' + decision)
        held = self.at.record.read_bytes() if self.at.record.exists() else None
        if not record:
            self.at.record.unlink()
        self.git('add', '-A')
        self.git('commit', '-q', '--allow-empty', '-m', 'x')
        self.git('update-ref', 'refs/remotes/origin/main', 'HEAD')
        if not record:
            self.at.record.write_bytes(held)


class FakeClient:
    """Answers by ``say(label, sentence, nth reading of this request)``; ``None`` never parses. No text leaves."""

    def __init__(self, say, stop_after=None):
        self.say, self.stop_after, self.calls, self.seen = say, stop_after, [], Counter()

    def probe_model(self, alias):
        return {'max_model_len': 32768}

    def chat(self, alias, prompt, *, max_tokens, timeout):
        if self.stop_after is not None and len(self.calls) >= self.stop_after:
            raise KeyboardInterrupt
        self.calls.append((alias, prompt))
        self.seen[prompt] += 1
        label = 'role' if 'Inventory' in prompt else 'mark'
        words = [self.say(label, s, self.seen[prompt]) for s in _asked(prompt)]
        return {'text': '\n'.join(f'{k}: {w}' for k, w in enumerate(words, 1) if w is not None), 'finish_reason': 'stop',
                'cut': False, 'seconds': 0.5, 'model': alias if 'gemma' in alias else 'qwen3.8-27b'}


def steady(who, seed=1, agree=0.7):
    """One fixed answer for a sentence and label; the two readers agree on about ``agree`` of them."""
    def say(label, sentence, nth):
        rng = np.random.default_rng([seed, label == 'role', *sentence.encode()])
        values = NAMES if label == 'role' else ['yes', 'no', 'no']
        both, own = (values[int(rng.integers(len(values)))] for _ in range(2))
        return both if who == 'gemma' or rng.random() < agree else own
    return say


class Offline(unittest.TestCase):
    """No test can reach a reader, also when a refusal in the code is broken: no socket connects, and the gateway's address
    and key are dead."""

    def setUp(self):
        def no(*a, **kw):
            raise AssertionError('a test tried to open a connection')
        dead = {'GQ_LEASE_ID': 'test-lease', 'LOCAL_LLM_BASE_URL': 'http://127.0.0.1:9', 'LOCAL_LLM_API_KEY': 'invented'}
        for patch in (mock.patch.dict(os.environ, dead), mock.patch.object(socket.socket, 'connect', no),
                      mock.patch.object(socket.socket, 'connect_ex', no), mock.patch.object(socket, 'create_connection', no)):
            patch.start()
            self.addCleanup(patch.stop)


class Base(Offline):
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def refuses(self, words, f, *args, **kw):
        with self.assertRaisesRegex(SystemExit, words):
            f(*args, **kw)

    def world(self, name='w', **kw):
        w = Invented(self.tmp / name, **kw)
        exp.freeze(w.at)
        return w

    def read(self, w, say=None, **kw):
        for who in MODEL:
            exp.read(w.at, who, MODEL[who], client=FakeClient((say or steady)(who)), pause=0, **kw)


class Wording(Offline):
    def test_the_prompts_are_mv127s_arm_m_and_mv128s_mark_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = Invented(Path(tmp) / 'w')
            exp.freeze(w.at)
            w.merge()
            client = FakeClient(steady('gemma'))
            exp.read(w.at, 'gemma', MODEL['gemma'], client=client, pause=0)
            want, arms = [], d132.build_arms()
            for stage in STAGES:
                rows = d132.load_rows(w.at.out / f"{stage.split('-')[0]}.jsonl")
                for j in exp.build_jobs(stage, rows):
                    view, chunk = rows[j['row']], tuple(j['chunk'])
                    want.append(d132.role_prompt('M', view, chunk, arms) if stage.endswith('role') else
                                v3.build_mark_prompt(view, chunk, d135.marks()[OWN]))
            self.assertEqual([p for _, p in client.calls], want)
            self.assertEqual({a for a, _ in client.calls}, {MODEL['gemma']})

    def test_the_hashes_are_the_stored_ones(self):
        held = {p: json.loads(p.read_text(encoding='utf-8'))['wording_sha256'] for p in (d132.DEFAULT_RECORD,
                                                                                         d135.DEFAULT_RECORD)}
        self.assertEqual(exp.wording_hashes(), {
            'arm M': held[d132.DEFAULT_RECORD]['arm M'], f'mark {OWN}': held[d135.DEFAULT_RECORD][f'mark {OWN}']})

    def test_another_word_is_refused(self):
        other = {**d135.OWN_CONCLUSION, 'test': d135.OWN_CONCLUSION['test'] + ' '}
        with mock.patch.object(d135, 'OWN_CONCLUSION', other), self.assertRaisesRegex(SystemExit, 'wording'):
            exp.wording_hashes()
        arms = d132.build_arms()
        arms['M']['other'] += ' '
        with mock.patch.object(d132, 'build_arms', lambda: arms), self.assertRaisesRegex(SystemExit, 'wording'):
            exp.wording_hashes()

    def test_neither_open_mark_is_named_in_what_is_asked(self):
        asked = [d132.role_prompt('M', VIEW, (0, 2), d132.build_arms()),
                 v3.build_mark_prompt(VIEW, (0, 2), d135.marks()[OWN])]
        for prompt in asked:
            for name in ('epistemic_certainty', 'scope_or_limitation'):
                self.assertNotIn(name, prompt)


class Text(Base):
    def test_every_stored_sentence_once_in_its_section_and_at_most_ten_a_request(self):
        w = self.world()
        for part, table, place in (('discovery', w.table, 'sentence'), ('public', w.otable, 'index')):
            rows = d132.load_rows(w.at.out / f'{part}.jsonl')
            want = [(r['doc'], r['section'], text_of(r['doc'], r['section'], r[place])) for r in table]
            for label in ('role', 'mark'):
                jobs = exp.build_jobs(f'{part}-{label}', rows)
                got = [(rows[j['row']]['doc'], rows[j['row']]['section'], d132._frames(rows[j['row']])[i])
                       for j in jobs if j['stage'] == 'first' for i in range(*j['chunk'])]
                self.assertEqual(got, want)
                self.assertLessEqual(max(j['chunk'][1] - j['chunk'][0] for j in jobs), 10)
            self.assertEqual({r['source'] for r in rows}, {'private'} if part == 'discovery' else {'arxiv', 'gutenberg'})

    def test_the_repeats_are_mv127s_tenth_and_the_same_for_role_and_mark(self):
        w = self.world()
        for part in ('discovery', 'public'):
            rows = d132.load_rows(w.at.out / f'{part}.jsonl')
            theirs = [(j['stage'], j['unit'], j['row'], *j['chunk']) for j in d132.build_jobs('round1', rows) if j['task'] == 'M']
            for label, task in (('role', 'M'), ('mark', OWN)):
                jobs = exp.build_jobs(f'{part}-{label}', rows)
                self.assertEqual([(j['stage'], j['unit'], j['row'], *j['chunk']) for j in jobs], theirs)
                self.assertEqual({j['task'] for j in jobs}, {task})
                self.assertEqual(len({j['job_key'] for j in jobs}), len(jobs))
                units = len({j['unit'] for j in jobs})
                self.assertEqual(sum(j['stage'] == 'again' for j in jobs), -(-units // 10))
                self.assertEqual(jobs, exp.build_jobs(f'{part}-{label}-repair', rows))

    def test_a_document_of_test_half_is_refused_before_any_section_is_opened(self):
        for doc in ('doc3', 'pub2'):
            w = Invented(self.tmp / doc, test_half=[*TEST_HALF[:-1], doc])
            opened, load = [], d132.load_rows
            with mock.patch.object(d132, 'load_rows', lambda p: opened.append(Path(p).name) or load(p)):
                self.refuses('test_half', exp.freeze, w.at)
            self.assertFalse([n for n in opened if 'sections' in n])
            self.assertFalse(w.at.out.exists())

    def test_a_table_that_does_not_fit_its_sections_is_refused(self):
        rows, secs = [{'doc': 'a', 'section': 's', 'sentence': 0}], [section('a', 's', 2, area='x')]
        self.assertEqual(len(exp.part_rows(rows, secs, 'sentence')), 1)
        two = [{'doc': 'a', 'section': x, 'sentence': i} for x, i in (('s', 0), ('t', 1), ('t', 2), ('t', 4))]
        got = exp.part_rows(two, [*secs, section('a', 't', 5, area='x')], 'sentence')  # places that run on, not the section
        self.assertEqual([(r['section'], *r['stretch']) for r in got], [('s', 0, 1), ('t', 1, 3), ('t', 4, 5)])
        self.refuses('twice', exp.part_rows, rows * 2, secs, 'sentence')
        self.refuses('section', exp.part_rows, [{**rows[0], 'section': 't'}], secs, 'sentence')
        for bad in (2, -1):
            self.refuses('outside', exp.part_rows, [{**rows[0], 'sentence': bad}], secs, 'sentence')


class LabelRule(unittest.TestCase):
    def test_agreement_difference_unsure_and_no_answer(self):
        for kind, values in (('role', [*NAMES, None]), ('mark', ['yes', 'no', 'unsure', None])):
            for a in values:
                for b in values:
                    got = exp.label_cell(kind, a, b)
                    self.assertEqual(got, cell(kind, a, b))
                    state = ('none' if got['soft'] is None else 'agreed' if a == b else 'split')
                    self.assertEqual(exp.state(got), state)
                    self.assertEqual(exp.agreed(got), a if state == 'agreed' else None)

    def test_other_is_a_label_and_a_stored_split_stays_a_split(self):
        self.assertEqual(exp.agreed(exp.label_cell('role', 'other', 'other')), 'other')
        self.assertEqual(exp.state({'A': 'yes', 'B': 'no', 'soft': 0.5}), 'split')


def counts(**change):
    """Every share exactly at its bar."""
    return dict(sentences=200, answered=190, repeated=40, twice=40, same=36) | change


class Verdict(unittest.TestCase):
    def v(self, gemma=None, qwen=None, repaired=()):
        return exp.verdict({'gemma': counts(**(gemma or {})), 'qwen': counts(**(qwen or {}))}, repaired)

    def test_at_each_bar_the_label_is_measured(self):
        self.assertEqual(self.v(), dict(status='measured', causes=[], repair=[]))
        self.assertEqual(self.v(dict(twice=38, same=35))['status'], 'measured')  # 38 of 40 is 95 %

    def test_one_below_each_bar(self):
        for who in ('gemma', 'qwen'):
            for change, status in ((dict(answered=189), 'not_measured'), (dict(twice=37, same=37), 'not_measured'),
                                   (dict(same=35), 'repair')):
                got = self.v(**{who: change})
                self.assertEqual((got['status'], len(got['causes'])), (status, 1), (who, change))
                self.assertIn(who, got['causes'][0])
                self.assertEqual(got['repair'], [who] if status == 'repair' else [])

    def test_too_few_answers_win_over_a_repair(self):
        got = self.v(dict(same=10), dict(answered=100))
        self.assertEqual((got['status'], got['repair']), ('not_measured', []))

    def test_one_repair_then_not_measured(self):
        self.assertEqual(self.v(dict(same=10), dict(same=10))['repair'], ['gemma', 'qwen'])
        for repaired in (['gemma'], ['qwen'], ['gemma', 'qwen']):
            got = self.v(dict(same=10), repaired=repaired)
            self.assertEqual((got['status'], got['repair']), ('not_measured', []))
            self.assertEqual(self.v(repaired=repaired)['status'], 'measured')

    def test_nothing_answered_or_repeated_is_not_measured(self):
        for change in (dict(answered=0), dict(repeated=0, twice=0, same=0), dict(twice=0, same=0),
                       dict(sentences=0, answered=0)):
            self.assertEqual(self.v(change)['status'], 'not_measured', change)

    def test_every_input_has_exactly_one_end_and_impossible_counts_are_refused(self):
        rng, seen = np.random.default_rng(2), Counter()
        for _ in range(4000):
            its = []
            for _ in range(2):
                n, r = int(rng.integers(1, 60)), int(rng.integers(1, 30))
                a, t = n - int(rng.integers(0, min(n, 5) + 1)), r - int(rng.integers(0, min(r, 3) + 1))
                its.append(dict(sentences=n, answered=a, repeated=r, twice=t, same=t - int(rng.integers(0, min(t, 5) + 1))))
            repaired = [w for w in MODEL if rng.random() < 0.3]
            got = exp.verdict(dict(zip(MODEL, its)), repaired)
            few = any(20 * c['answered'] < 19 * c['sentences'] or 20 * c['twice'] < 19 * c['repeated'] for c in its)
            low = any(c['twice'] == 0 or 10 * c['same'] < 9 * c['twice'] for c in its)
            want = 'not_measured' if few or (low and repaired) else 'repair' if low else 'measured'
            self.assertEqual(got['status'], want)
            seen[want] += 1
        self.assertEqual(len(seen), 3)
        for bad in (dict(answered=201), dict(same=41), dict(twice=41), dict(same=-1), dict(answered=True),
                    dict(answered=190.0), dict(same=None)):
            with self.assertRaisesRegex(SystemExit, 'counts'):
                self.v(bad)

    def test_counts_of_a_reading(self):
        first = ['yes', 'no', 'unsure', None, 'yes', 'no']
        again = [(0, 'yes'), (1, 'yes'), (2, 'unsure'), (3, 'no'), (4, None), (5, 'no')]
        self.assertEqual(exp.reading_counts(first, again), dict(sentences=6, answered=4, repeated=6, twice=3, same=2))

    def test_a_repeat_share_without_enough_answers_is_not_shown(self):
        self.assertEqual(exp.shares(counts()), dict(**counts(), answered_share=0.95, twice_share=1.0, same_share=0.9))
        self.assertIsNone(exp.shares(counts(twice=2, same=2))['same_share'])
        self.assertIsNone(exp.shares(counts(repeated=0, twice=0, same=0))['twice_share'])


class Figures(unittest.TestCase):
    def test_change_of_the_roles(self):
        old = [cell('role', *x) for x in (('a', 'a'), ('a', 'a'), ('a', 'b'), (None, 'a'), ('b', 'b'), ('b', 'b'))]
        new = [cell('role', *x) for x in (('a', 'a'), ('b', 'b'), ('b', 'b'), ('a', 'b'), ('a', None), ('b', 'a'))]
        got = exp.role_change(old, new)
        self.assertEqual((got['sentences'], got['agreed_in_both'], got['same'], got['changed']), (6, 2, 1, 1))
        self.assertEqual((got['gained'], got['lost']), (1, 2))
        self.assertEqual(got['from_to'], {'a': {'a': 1, 'b': 1}})
        self.assertEqual(got['states'], {'agreed': {'agreed': 2, 'split': 1, 'none': 1}, 'split': {'agreed': 1, 'split': 0,
                                         'none': 0}, 'none': {'agreed': 0, 'split': 1, 'none': 0}})
        self.assertEqual(got['by_role']['a'], dict(before=2, after=1, gained=0, lost=0))
        self.assertEqual(got['by_role']['b'], dict(before=2, after=2, gained=1, lost=2))
        self.assertEqual(got['changed_share'], 0.5)

    def test_no_agreed_role_gives_no_share(self):
        self.assertIsNone(exp.role_change([cell('role', 'a', 'b')], [cell('role', 'a', 'a')])['changed_share'])

    def test_share_of_yes_and_split_targets(self):
        cells = [cell('mark', *x) for x in (('yes', 'yes'), ('yes', 'no'), ('yes', 'unsure'), (None, 'no'), ('no', 'no'))]
        got = exp.mark_figures(cells)
        self.assertEqual(got['yes'], {'gemma': dict(answered=4, yes=3, share=0.75), 'qwen': dict(answered=4, yes=1, share=0.25)})
        self.assertEqual((got['both_yes'], got['only_gemma_yes'], got['only_qwen_yes'], got['both_no']), (1, 1, 0, 1))
        self.assertEqual(exp.targets(cells), {k: dict(sentences=n, share=n / 5) for k, n in (('agreed', 2), ('split', 1),
                                                                                             ('none', 2))})

    def test_overlap_of_the_mark_with_each_role(self):
        roles = [cell('role', *x) for x in ((NAMES[1], NAMES[1]), (NAMES[1], NAMES[1]), (NAMES[1], NAMES[2]), ('other', 'other'))]
        marks = [cell('mark', *x) for x in (('yes', 'yes'), ('no', 'no'), ('yes', 'yes'), ('yes', 'no'))]
        got = exp.overlap(roles, marks)
        self.assertEqual(got['by_role'][NAMES[1]], dict(sentences=2, yes=1, share_of_the_role=0.5, share_of_the_yes=0.5))
        self.assertEqual(got['by_role']['other'], dict(sentences=0, yes=0, share_of_the_role=None, share_of_the_yes=0.0))
        self.assertEqual(got['no_agreed_role'], dict(sentences=1, yes=1, share_of_the_yes=0.5))
        self.assertEqual(list(got['by_role']), NAMES)


class Gate(Base):
    """``read`` and ``repair`` refuse unless the record and the decision stand on origin/main."""

    def test_both_conditions_and_each_alone(self):
        w = self.world()
        client = FakeClient(steady('gemma'))

        def go():
            return exp.read(w.at, 'gemma', MODEL['gemma'], client=client, pause=0)
        self.refuses('origin/main', go)  # no git checkout at all
        w.merge(record=False)
        self.refuses('run record', go)
        w.merge('## D-999\n\nThe scheme waits.\n')
        self.refuses('Scheme-Frozen', go)
        for near in (f'- {LINE}', f'`{LINE}`', f'{LINE}.', f' {LINE}', f'{LINE}+epistemic_certainty', LINE.lower(),
                     f'This decision must carry {LINE}'):
            w.merge(f'## D-999\n\n{near}\n')
            self.refuses('Scheme-Frozen', go)
        w.merge()
        w.at.decisions.write_text('# Decisions\n')  # what stands here does not matter, only origin/main
        held = w.at.record.read_bytes()
        w.at.record.write_bytes(held + b' ')
        self.refuses('run record', go)
        w.at.record.write_bytes(held)
        self.assertEqual(client.calls, [])
        self.assertFalse((w.at.out / 'run').exists())
        self.assertEqual(len(go()), 4)

    def test_repair_has_the_same_gate(self):
        w = self.world()
        self.refuses('origin/main', exp.repair, w.at, 'gemma', MODEL['gemma'])

    def test_a_decision_only_in_this_checkout_is_not_enough(self):
        w = self.world()
        w.merge('nothing\n')
        w.at.decisions.write_text(f'{LINE}\n')
        self.refuses('Scheme-Frozen', exp.read, w.at, 'gemma', MODEL['gemma'])

    def test_a_commit_that_is_not_on_origin_main_is_not_enough(self):
        w = self.world()
        w.merge('nothing\n')
        w.at.decisions.write_text(f'{LINE}\n')
        w.at.record.write_bytes(w.at.record.read_bytes() + b'\n')
        w.git('commit', '-q', '-a', '-m', 'local')
        self.assertEqual(exp.gate(w.at), dict(record_on_main=False, scheme_frozen=False))

    def test_a_broken_gate_still_reaches_no_reader(self):
        w = self.world()
        with mock.patch.object(exp, 'gate', lambda at: dict(record_on_main=True, scheme_frozen=True)), \
                mock.patch.object(d132.time, 'sleep'):
            self.refuses('no reply', exp.read, w.at, 'gemma', MODEL['gemma'], pause=0)
        self.assertEqual(d114.LocalClient().ep['root'], 'http://127.0.0.1:9')

    def test_today_the_real_read_is_refused(self):
        got = exp.gate(exp.PRODUCTION)
        text = subprocess.run(['git', 'show', 'origin/main:docs/decisions.md'], cwd=REPO, capture_output=True, text=True)
        if text.returncode:
            self.skipTest('no origin/main in this checkout')
        self.assertEqual(got['scheme_frozen'], LINE in text.stdout.splitlines())

    def test_ready_says_both(self):
        w = self.world()
        self.assertEqual(exp.gate(w.at), dict(record_on_main=False, scheme_frozen=False))
        w.merge()
        self.assertEqual(exp.gate(w.at), dict(record_on_main=True, scheme_frozen=True))


class Reading(Base):
    def setUp(self):
        super().setUp()
        self.w = self.world()
        self.w.merge()

    def test_four_stages_in_order_each_with_its_first_pass_before_the_repeats(self):
        got = exp.read(self.w.at, 'qwen', MODEL['qwen'], client=FakeClient(steady('qwen')), pause=0)
        self.assertEqual([x['stage'] for x in got], STAGES)
        for x in got:
            self.assertEqual((x['jobs'], x['split'], x['sentences_unanswered']), (x['ok'], 0, 0))
        records = list(d132.load_journal(self.w.at.out / 'run/discovery-role-qwen.jsonl')[0].values())
        self.assertEqual([r['stage'] for r in records], sorted((r['stage'] for r in records), key=['first', 'again'].index))

    def test_only_the_named_card(self):
        client = FakeClient(steady('gemma'))
        for who, model in (('gemma', 'gemma-26b'), ('gemma', 'c0.gemma-26b'), ('qwen', 'c2.qwen3.8-27b-hq'),
                           ('qwen', 'c2.gemma-26b'), ('gemma', '')):
            self.refuses('D-142', exp.read, self.w.at, who, model, client=client, pause=0)
        with mock.patch.dict(os.environ, clear=True):
            self.refuses('lease', exp.read, self.w.at, 'gemma', MODEL['gemma'], client=client, pause=0)
        self.assertEqual(client.calls, [])

    def test_a_changed_file_or_a_journal_of_another_card_stops_the_reading(self):
        client, path = FakeClient(steady('gemma')), self.w.at.out / 'public.jsonl'
        held = path.read_bytes()
        path.write_bytes(held + b'\n')
        self.refuses('public.jsonl', exp.read, self.w.at, 'gemma', MODEL['gemma'], client=client, pause=0)
        path.write_bytes(held)
        d114._append_jsonl(self.w.at.out / 'run/discovery-mark-gemma.jsonl', dict(event='header', model='c0.gemma-26b'))
        self.refuses('D-142', exp.read, self.w.at, 'gemma', MODEL['gemma'], client=client, pause=0)
        self.assertEqual(client.calls, [])

    def test_an_interrupted_reading_resumes_and_ends_the_same(self):
        for who in MODEL:
            exp.read(self.w.at, who, MODEL[who], client=FakeClient(steady(who)), pause=0)
        want = exp.score(self.w.at, draws=20)
        whole = len(FakeClient(None).calls) + sum(len(d132.load_journal(p)[0]) for p in
                                                 (self.w.at.out / 'run').glob('*-gemma.jsonl'))
        other = self.world('again')
        other.merge()
        asked = 0
        for stop in (7, 30, None):
            client = FakeClient(steady('gemma'), stop_after=stop)
            with contextlib.suppress(KeyboardInterrupt):
                exp.read(other.at, 'gemma', MODEL['gemma'], client=client, pause=0)
            asked += len(client.calls)
            if stop == 7:  # a kill in the middle of a line
                path = other.at.out / 'run/discovery-role-gemma.jsonl'
                path.write_bytes(path.read_bytes()[:-9])
                asked -= 1
                self.refuses('not finished|missing', exp.score, other.at, draws=20)
        self.assertEqual(asked, whole)
        exp.read(other.at, 'qwen', MODEL['qwen'], client=FakeClient(steady('qwen')), pause=0)
        got = exp.score(other.at, draws=20)
        self.assertEqual(got, want)
        for name in ('table-discovery.jsonl', 'table-public.jsonl', 'results.json'):
            self.assertEqual((other.at.out / name).read_bytes(), (self.w.at.out / name).read_bytes())

    def test_a_request_that_does_not_parse_is_asked_in_parts_as_in_mv127(self):
        bad = text_of('doc0', 's1', 3)
        exp.read(self.w.at, 'gemma', MODEL['gemma'], pause=0, client=FakeClient(
            lambda label, s, nth: None if s == bad else steady('gemma')(label, s, nth)))
        first = next(iter(d132.load_journal(self.w.at.out / 'run/discovery-role-gemma.jsonl')[0].values()))
        self.assertEqual((first['status'], first['labels'].count(None), len(first['labels'])), ('split', 1, 10))

    def test_the_journal_holds_no_text(self):
        self.read(self.w)
        for p in (self.w.at.out / 'run').iterdir():
            self.assertNotIn('Made up', p.read_text())


class Ends(Base):
    """Every end of a reading, by the module's own commands."""

    def setUp(self):
        super().setUp()
        self.w = self.world()
        self.w.merge()

    def wobble(self, who, label='role', part='doc'):
        """This reader gives another answer in every reading of one label in one part."""
        def say(la, s, nth):
            if la == label and f'line {part}' in s:
                return (NAMES if label == 'role' else ['yes', 'no'])[nth % 2]
            return steady(who)(la, s, nth)
        return say

    def files(self):
        return sorted(p.name for p in self.w.at.out.iterdir() if p.name.startswith(('results', 'table', 'needs')))

    def test_a_reader_that_does_not_repeat_gets_one_repair_of_that_label_and_part(self):
        for helped in (True, False):
            with self.subTest(helped=helped):
                self.w = self.world(f'h{helped}')
                self.w.merge()
                exp.read(self.w.at, 'gemma', MODEL['gemma'], client=FakeClient(self.wobble('gemma')), pause=0)
                exp.read(self.w.at, 'qwen', MODEL['qwen'], client=FakeClient(steady('qwen')), pause=0)
                first = exp.score(self.w.at, draws=20)
                self.assertEqual(first['status'], 'repair')
                self.assertEqual(first['repair'], {'discovery-role': ['gemma']})
                self.assertEqual(self.files(), ['needs-repair.json'])
                self.assertNotIn('kappa', json.dumps(first))
                self.assertNotIn('figures', first)
                self.refuses('not finished|missing', exp.score, self.w.at, draws=20)
                self.refuses('names', exp.repair, self.w.at, 'qwen', MODEL['qwen'])
                old = (self.w.at.out / 'run/discovery-role-gemma.jsonl').read_bytes()
                client = FakeClient(steady('gemma') if helped else self.wobble('gemma'))
                got = exp.repair(self.w.at, 'gemma', MODEL['gemma'], client=client, pause=0)
                self.assertEqual([x['stage'] for x in got], ['discovery-role-repair'])
                self.refuses('one repair', exp.repair, self.w.at, 'gemma', MODEL['gemma'], client=client, pause=0)
                self.assertEqual((self.w.at.out / 'run/discovery-role-gemma.jsonl').read_bytes(), old)
                last = exp.score(self.w.at, draws=20)
                self.assertEqual(last['status'], 'done')
                cell_ = last['labels']['discovery-role']
                self.assertEqual((cell_['status'], cell_['repaired']), ('measured' if helped else 'not_measured', ['gemma']))
                row = json.loads((self.w.at.out / 'table-discovery.jsonl').read_text().splitlines()[0])
                self.assertEqual('role' in row, helped)
                if helped:  # only the new reading counts
                    r = self.w.table[0]
                    s = text_of(r['doc'], r['section'], r['sentence'])
                    self.assertEqual(row['role']['A'], steady('gemma')('role', s, 1))

    def test_a_repair_due_outside_the_first_stage_for_each_reader_is_named_and_mends_its_own_label(self):
        wobbling = dict(gemma=self.wobble('gemma', 'role', 'pub'), qwen=self.wobble('qwen', 'mark', 'pub'))
        self.read(self.w, wobbling.get)
        first = exp.score(self.w.at, draws=20)
        self.assertEqual((first['status'], first['repair']), ('repair', {'public-role': ['gemma'], 'public-mark': ['qwen']}))
        self.assertEqual({k: x['status'] for k, x in first['labels'].items()}, {
            'discovery-role': 'measured', 'discovery-mark': 'measured', 'public-role': 'repair', 'public-mark': 'repair'})
        self.assertEqual(self.files(), ['needs-repair.json'])
        for who, stage in (('gemma', 'public-role'), ('qwen', 'public-mark')):
            got = exp.repair(self.w.at, who, MODEL[who], client=FakeClient(steady(who)), pause=0)
            self.assertEqual([x['stage'] for x in got], [f'{stage}-repair'])
        last = exp.score(self.w.at, draws=20)
        self.assertEqual(last['status'], 'done')
        self.assertEqual({k: (x['status'], x['repaired']) for k, x in last['labels'].items()}, {
            'discovery-role': ('measured', []), 'discovery-mark': ('measured', []),
            'public-role': ('measured', ['gemma']), 'public-mark': ('measured', ['qwen'])})

    def test_too_few_answers_end_at_once_and_the_other_labels_stand(self):
        def unsure(who):
            return lambda la, s, nth: 'unsure' if la == 'mark' and 'line pub' in s and s[-15] in '13579' and who == 'qwen' \
                else steady(who)(la, s, nth)
        self.read(self.w, unsure)
        got = exp.score(self.w.at, draws=20)
        self.assertEqual(got['status'], 'done')
        self.assertEqual({k: x['status'] for k, x in got['labels'].items()}, {
            'discovery-role': 'measured', 'discovery-mark': 'measured', 'public-role': 'measured', 'public-mark': 'not_measured'})
        self.refuses('no score', exp.repair, self.w.at, 'qwen', MODEL['qwen'])
        for row in map(json.loads, (self.w.at.out / 'table-public.jsonl').read_text().splitlines()):
            self.assertNotIn(OWN, row['marks'])
            self.assertIn('role', row)
        for scope in ('public', 'arxiv', 'gutenberg'):
            self.assertEqual(set(got['figures'][scope]), {'role', 'role_change', 'role_targets'})
        self.assertEqual(set(got['figures']['private']), {'role', 'role_change', 'role_targets', 'mark', 'mark_yes',
                                                          'mark_targets', 'overlap'})

    def test_score_refuses_a_changed_journal(self):
        self.read(self.w)
        path = self.w.at.out / 'run/public-mark-qwen.jsonl'
        held = path.read_text()
        for old, new, words in (('"model": "c0.qwen3.8-27b-hq"', '"model": "c2.qwen3.8-27b-hq"', 'D-142'),
                                ('"unit": 1,', '"unit": 0,', 'job list'), ('"labels": [', '"labels": ["no", ', 'job list')):
            self.assertIn(old, held)
            path.write_text(held.replace(old, new))
            self.refuses(words, exp.score, self.w.at, draws=20)
        path.write_text(held)
        self.assertEqual(exp.score(self.w.at, draws=20)['status'], 'done')

    def test_score_verifies_the_freeze_first(self):
        self.read(self.w)
        (self.w.at.out / 'public.jsonl').write_bytes((self.w.at.out / 'public.jsonl').read_bytes() + b'\n')
        self.refuses('public.jsonl', exp.score, self.w.at, draws=20)
        self.assertEqual(self.files(), [])


def reference_kappa(pairs, only=None):
    """Cohen's kappa in plain Python; ``only``: this label against the rest."""
    if only is not None:
        pairs = [(a == only, b == only) for a, b in pairs]
    n = len(pairs)
    if not n:
        return None
    a, b = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    po, pe = sum(x == y for x, y in pairs) / n, sum(a[k] * b[k] for k in a) / n ** 2
    return None if pe >= 1 else (po - pe) / (1 - pe)


def reference_interval(its, only, draws, seed):
    """Whole documents drawn with replacement inside each source. ``its``: (doc, source, a, b) with both answered or not."""
    rng, docs = np.random.default_rng(seed), sorted({d for d, *_ in its})
    source = {d: s for d, s, *_ in its}
    picks = {}
    for s in sorted(set(source.values())):
        mine = [d for d in docs if source[d] == s]
        picks[s] = [[mine[k] for k in row] for row in rng.integers(0, len(mine), size=(draws, len(mine)))]
    by = {d: [(a, b) for e, _, a, b in its if e == d and None not in (a, b) and 'unsure' not in (a, b)] for d in docs}
    got = [reference_kappa([p for s in picks for d in picks[s][k] for p in by[d]], only) for k in range(draws)]
    good = [x for x in got if x is not None]
    return ([round(float(x), 6) for x in np.percentile(good, [2.5, 97.5])] if good else None), draws - len(good)


class FullScore(Base):
    def test_against_a_small_reference_written_from_the_row(self):
        w = self.world(docs=8, public=14)
        w.merge()

        def some(who):
            def say(la, s, nth):  # a few unsure, a few never answered
                h = zlib.crc32(s.encode()) % 90
                return 'unsure' if la == 'mark' and h == 5 else None if h == (6 if who == 'gemma' else 7) else \
                    steady(who)(la, s, nth)
            return say
        self.read(w, some)
        got = exp.score(w.at, draws=40)
        self.assertEqual({x['status'] for x in got['labels'].values()}, {'measured'})
        stored = {'discovery': w.table, 'public': w.otable}
        seen = Counter()
        for part, key in (('discovery', 'sentence'), ('public', 'index')):
            table = [json.loads(x) for x in (w.at.out / f'table-{part}.jsonl').read_text().splitlines()]
            self.assertEqual(len(table), len(stored[part]))
            its = []
            for old, new in zip(stored[part], table):
                s = text_of(old['doc'], old['section'], old[key])
                said = {la: [some(who)(la, s, 1) for who in ('gemma', 'qwen')] for la in ('role', 'mark')}
                for la, ab in said.items():
                    self.assertEqual(new['role'] if la == 'role' else new['marks'][OWN], cell(la, *ab))
                    for x in ab:
                        seen[la, x in (None, 'unsure')] += 1
                self.assertEqual((new['doc'], new['section'], new['sentence']), (old['doc'], old['section'], old[key]))
                for m in KEPT:  # the kept marks unchanged
                    self.assertEqual({k: new['marks'][m][k] for k in 'AB'}, {k: old['marks'][m][k] for k in 'AB'})
                    self.assertEqual(new['marks'][m], cell('mark', *(old['marks'][m][k] for k in 'AB')))
                self.assertEqual(list(new['marks']), [*KEPT, OWN])
                source = 'private' if part == 'discovery' else old['domain'].split('_')[0]
                its.append((old, said, source))
            for scope in ('private',) if part == 'discovery' else ('public', 'arxiv', 'gutenberg'):
                mine = [x for x in its if scope in ('public', x[2])]
                f = got['figures'][scope]
                for la, names in (('role', NAMES), ('mark', [])):
                    flat = [(o['doc'], src, *a[la]) for o, a, src in its]  # every document takes part in the draws
                    inside = [x if scope in ('public', x[1]) else (x[0], x[1], None, None) for x in flat]
                    both = [(a, b) for *_, a, b in inside if None not in (a, b) and 'unsure' not in (a, b)]
                    self.assertEqual(f[la]['sentences'], len(both))
                    for only, shown in ((None, f[la]), *((x, f[la]['by_label'][x]) for x in names)):
                        want = reference_kappa(both, only)
                        self.assertEqual(shown['kappa'] is None, want is None)
                        if want is not None:
                            self.assertAlmostEqual(shown['kappa'], want, places=5)
                        ci, without = reference_interval(inside, only, 40, exp.SEED['bootstrap'])
                        self.assertEqual(shown['draws_without_kappa'], without)
                        np.testing.assert_allclose(shown['ci95'], ci, atol=2e-6)
                n = len(mine)
                for la in ('role', 'mark'):
                    states = Counter('none' if {None, 'unsure'} & set(a[la]) else 'agreed' if a[la][0] == a[la][1] else 'split'
                                     for _, a, _ in mine)
                    self.assertEqual(f[f'{la}_targets'], {k: dict(sentences=states[k], share=states[k] / n) for k in
                                                          ('agreed', 'split', 'none')})
                was = [(o['role']['A'] if o['role']['A'] == o['role']['B'] else None, a['role'][0] if a['role'][0] == a['role'][1]
                        else None) for o, a, _ in mine]
                c = f['role_change']
                self.assertEqual(c['changed'], sum(None not in x and x[0] != x[1] for x in was))
                self.assertEqual(c['same'], sum(None not in x and x[0] == x[1] for x in was))
                self.assertEqual(c['gained'], sum(x[0] is None and x[1] is not None for x in was))
                self.assertEqual(c['lost'], sum(x[1] is None and x[0] is not None for x in was))
                self.assertEqual({(a, b): k for a, to in c['from_to'].items() for b, k in to.items()},
                                 dict(Counter(x for x in was if None not in x)))
                for k, who in enumerate(('gemma', 'qwen')):
                    said = [a['mark'][k] for _, a, _ in mine if a['mark'][k] in ('yes', 'no')]
                    self.assertEqual(f['mark_yes']['yes'][who], dict(answered=len(said), yes=said.count('yes'),
                                                                     share=said.count('yes') / len(said)))
                for name in NAMES:
                    here = [a['mark'][0] for _, a, _ in mine if a['role'] == [name, name] and a['mark'][0] == a['mark'][1]
                            and a['mark'][0] in ('yes', 'no')]
                    o = f['overlap']['by_role'][name]
                    self.assertEqual((o['sentences'], o['yes']), (len(here), here.count('yes')))
        self.assertTrue(all(seen[la, True] for la in ('role', 'mark')))
        self.assertEqual(got, json.loads((w.at.out / 'results.json').read_text()))
        self.assertEqual(got['models'], MODEL)
        for part in stored:
            self.assertEqual(got['tables'][f'table-{part}.jsonl'],
                             d132._sha((w.at.out / f'table-{part}.jsonl').read_bytes()))
        for word in ('Made up', 'doc0', 'pub0'):
            self.assertNotIn(word, json.dumps(got))

    def test_the_recipe_takes_the_discovery_table_and_refuses_the_public_one(self):
        w = self.world()
        w.merge()
        self.read(w)
        exp.score(w.at, draws=20)
        sections, _ = mtm._read_sections(w.at.mv84 / 'sections_compat.jsonl')
        rows, folds, n = mtm._read_table(w.at.out / 'table-discovery.jsonl', sections, NAMES, [*KEPT, OWN])
        self.assertEqual((len(rows), n), (len(w.table), 5))
        for old, new in zip(w.table, rows):
            self.assertEqual(list(new), list(old))
            self.assertEqual({k: v for k, v in new.items() if k not in ('role', 'marks')},
                             {k: v for k, v in old.items() if k not in ('role', 'marks')})
        public = [json.loads(x) for x in (w.at.out / 'table-public.jsonl').read_text().splitlines()]
        for r in public:  # dropped by the recipe's own rule, and refused by its reader
            self.assertEqual((r['counts'], r['top_up'], r['fold'], r['training']), (False, [], None, 'never'))
            self.assertIn(r['source'], ('arxiv', 'gutenberg'))
        psecs = self.tmp / 'psecs.jsonl'
        psecs.write_bytes(d132.row_bytes({**s, 'area': s['domain'], 'use': 'main'} for s in
                                         d132.load_rows(w.at.ood / 'sections.jsonl')))
        self.refuses('fold', mtm._read_table, w.at.out / 'table-public.jsonl', mtm._read_sections(psecs)[0], NAMES,
                     [*KEPT, OWN])

    def test_the_two_open_marks_are_in_no_table(self):
        w = self.world()
        w.merge()
        self.read(w)
        got = exp.score(w.at, draws=20)
        for part in ('discovery', 'public'):
            text = (w.at.out / f'table-{part}.jsonl').read_text()
            for name in ('boosted', 'scope_or_limitation', 'epistemic_certainty'):
                self.assertNotIn(name, text)
        self.assertEqual(got['left_out'], ['boosted (epistemic_certainty)', 'scope_or_limitation'])

    def test_a_kept_mark_that_would_change_is_refused(self):
        w = self.world()
        w.merge()
        self.read(w)
        real = exp.kept_marks

        def other(row):
            got = json.loads(json.dumps(real(row)))
            got['hedged']['A'] = 'unsure'
            return got
        with mock.patch.object(exp, 'kept_marks', other):
            self.refuses('kept marks', exp.score, w.at, draws=20)
        self.assertFalse((w.at.out / 'results.json').exists())


class Freeze(Base):
    def test_two_freezes_are_the_same_and_verify_is_ok(self):
        w = self.world()
        held = w.at.record.read_bytes()
        exp.freeze(w.at)
        self.assertEqual(w.at.record.read_bytes(), held)
        self.assertIs(exp.verify_freeze(w.at)['ok'], True)
        record = json.loads(held)
        self.assertEqual(record['requests_sent'], 0)
        self.assertEqual(record['scheme_line'], LINE)
        for word in ('Made up', 'doc0', 'pub0'):
            self.assertNotIn(word, held.decode())
        self.assertEqual(oct((w.at.out / 'discovery.jsonl').stat().st_mode & 0o777), '0o600')

    def test_a_changed_byte_in_any_pinned_file_refuses(self):
        w = self.world()
        pinned = [*(w.at.out / n for n in ('discovery.jsonl', 'public.jsonl', 'wording.json')),
                  w.at.mv84 / 'table_compat.jsonl', w.at.mv84 / 'sections_compat.jsonl', w.at.ood / 'table_compat.jsonl',
                  w.at.ood / 'sections.jsonl', w.at.mv84_record, w.at.ood_record]
        for path in pinned:
            held = path.read_bytes()
            path.write_bytes(held.replace(b'"', b"'", 1))
            self.refuses(path.name, exp.verify_freeze, w.at)
            path.write_bytes(held)
        self.assertIs(exp.verify_freeze(w.at)['ok'], True)

    def test_a_missing_file_a_shorter_list_and_another_wording_file_refuse(self):
        w = self.world()
        path, held = w.at.out / 'public.jsonl', json.loads(w.at.record.read_text())
        data = path.read_bytes()
        path.unlink()
        self.refuses('public.jsonl is missing', exp.verify_freeze, w.at)
        path.write_bytes(data)
        less = {k: v for k, v in held['inputs_sha256'].items() if k != 'ood01/sections.jsonl'}
        w.at.record.write_text(json.dumps({**held, 'inputs_sha256': less}))
        self.refuses('list of pinned files', exp.verify_freeze, w.at)
        wording = w.at.out / 'wording.json'
        wording.write_bytes(wording.read_bytes() + b'\n')
        w.at.record.write_text(json.dumps({**held, 'sha256': {**held['sha256'], 'wording.json': d132._sha(wording.read_bytes())}}))
        self.refuses('wording', exp.verify_freeze, w.at)

    def test_verify_checks_the_locked_documents_again(self):
        w = self.world()
        (w.at.moves / 'mv40-r313/freeze.json').write_text(json.dumps(
            {'test': {'order': [{'section': [d, 's']} for d in [*TEST_HALF[:-1], 'doc1']]}}))
        self.refuses('test_half', exp.verify_freeze, w.at)

    def test_a_document_in_both_parts_is_refused(self):
        w = Invented(self.tmp / 'both')
        rows = [{**r, 'doc': 'doc1' if r['doc'] == 'pub1' else r['doc']} for r in w.otable]
        (w.at.ood / 'table_compat.jsonl').write_bytes(d132.row_bytes(rows))
        self.refuses('both parts', exp.freeze, w.at)

    def test_a_changed_byte_in_any_code_file_refuses(self):
        w = self.world()
        names = list(exp.code_hashes())
        self.assertEqual(sorted(names), sorted(json.loads(w.at.record.read_text())['code_sha256']))
        read = Path.read_bytes
        for name in names:
            with mock.patch.object(Path, 'read_bytes', lambda p, name=name: read(p) + b' ' * (p == REPO / name)):
                self.refuses(name, exp.verify_freeze, w.at)

    def test_any_changed_field_of_the_record_refuses(self):
        w = self.world()
        held = json.loads(w.at.record.read_text())
        for key in ('bars', 'seeds', 'jobs_sha256', 'population', 'readers', 'scheme_line', 'wording_sha256', 'kept_marks_sha256',
                    'stages', 'bootstrap_draws', 'decoding'):
            w.at.record.write_text(json.dumps({**held, key: 'x'}))
            self.refuses(key, exp.verify_freeze, w.at)
            w.at.record.write_text(json.dumps({k: v for k, v in held.items() if k != key}))
            self.refuses(key, exp.verify_freeze, w.at)

    def test_no_freeze_once_a_run_exists_and_none_over_other_inputs(self):
        w = self.world()
        (w.at.out / 'run').mkdir()
        self.refuses('run exists', exp.freeze, w.at)
        w = Invented(self.tmp / 'moved')
        path = w.at.mv84 / 'table_compat.jsonl'
        path.write_bytes(path.read_bytes() + b'\n')
        self.refuses('table_compat.jsonl', exp.freeze, w.at)

    def test_a_stored_target_that_is_not_the_rows_rule_is_refused(self):
        w = Invented(self.tmp / 'rule')
        w.table[4]['marks']['hedged'] = {'A': 'yes', 'B': 'no', 'soft': 1.0}
        data = d132.row_bytes(w.table)
        (w.at.mv84 / 'table_compat.jsonl').write_bytes(data)
        held = json.loads(w.at.mv84_record.read_text())
        held['artifacts_sha256']['table_compat.jsonl'] = d132._sha(data)
        w.at.mv84_record.write_text(json.dumps(held))
        self.refuses('rule', exp.freeze, w.at)


class Pins(Base):
    def test_every_repository_file_that_runs_is_pinned(self):
        """Every command runs with the real client; only the gateway's answer is invented."""
        w, ran = Invented(self.tmp / 'w'), set()

        class Reply(io.BytesIO):
            status = 200

        def answer(request, timeout):
            if request.data is None:
                return Reply(json.dumps({'data': [{'id': MODEL['gemma'], 'max_model_len': 32768}]}).encode())
            body = json.loads(request.data)
            prompt, who = body['messages'][0]['content'], 'gemma' if 'gemma' in body['model'] else 'qwen'
            got = FakeClient(steady(who)).chat(body['model'], prompt, max_tokens=1, timeout=1)
            return Reply(json.dumps({'model': got['model'], 'choices': [{'finish_reason': 'stop', 'message': {
                'content': got['text']}}]}).encode())

        def trace(frame, event, arg):
            if event == 'call' and frame.f_code.co_name != '<module>':
                ran.add(frame.f_code.co_filename)
        with mock.patch('urllib.request.OpenerDirector.open', lambda self, request, timeout=None: answer(request, timeout)):
            sys.setprofile(trace)
            try:
                exp.freeze(w.at)
                w.merge()
                exp.gate(w.at)
                for who in MODEL:
                    exp.read(w.at, who, MODEL[who], pause=0)
                exp.score(w.at, draws=5)
            finally:
                sys.setprofile(None)
        ran = {f for f in repository_files(ran) if not f.startswith('tests/')}
        self.assertLessEqual({'experiments/d159_relabel.py', 'experiments/d132_definition_round.py',
                              'experiments/d114_atomic_scheme.py', 'service/network_guard.py'}, ran)
        self.assertEqual(ran - set(exp.code_hashes()), set())

    def test_what_mv127_and_mv128_pin_is_pinned_too(self):
        self.assertLessEqual(set(d135.code_hashes()), set(exp.code_hashes()))

    def test_importing_opens_no_private_file(self):
        code = ("import sys; seen=[]\n"
                "sys.addaudithook(lambda e,a: seen.append(str(a[0])) if e=='open' else None)\n"
                "import experiments.d159_relabel\n"
                "print(len([p for p in seen if 'embed-write/output' in p]), 'torch' in sys.modules)")
        got = subprocess.run([sys.executable, '-c', code], cwd=REPO, capture_output=True, text=True, check=True,
                             env={**os.environ, 'PYTHONPATH': str(REPO), 'PYTHONDONTWRITEBYTECODE': '1'})
        self.assertEqual(got.stdout.split(), ['0', 'False'])


class Commands(Base):
    def test_the_command_line(self):
        w = self.world()
        where = [x for f in exp.At._fields for x in (f'--{f.replace("_", "-")}', str(getattr(w.at, f)))]
        shown = io.StringIO()
        with contextlib.redirect_stdout(shown):
            self.assertEqual(exp.main(['verify-freeze', *where]), 0)
            self.assertEqual(exp.main(['ready', *where]), 1)
            w.merge('nothing\n')  # one condition of two
            self.assertEqual(exp.main(['ready', *where]), 1)
            w.at.record.write_bytes(w.at.record.read_bytes() + b' ')
            self.refuses('origin/main', exp.main, ['read', '--reader', 'gemma', '--model', MODEL['gemma'], *where])
            w.at.record.write_bytes(w.at.record.read_bytes()[:-1])
            w.merge()
            self.assertEqual(exp.main(['ready', *where]), 0)
            with mock.patch.object(d114, 'LocalClient', lambda: FakeClient(steady('gemma'))):
                for who in MODEL:
                    self.assertEqual(exp.main(['read', '--reader', who, '--model', MODEL[who], *where]), 0)
            self.assertEqual(exp.main(['score', *where]), 0)
        self.assertNotIn('Made up', shown.getvalue())
        self.assertTrue((w.at.out / 'results.json').is_file())

    def test_the_commands_of_step_2(self):
        its = exp.step2_commands()
        self.assertEqual(list(its), ['ready', 'verify', 'read_gemma', 'read_qwen', 'score', 'repair_gemma', 'repair_qwen',
                                     'score_after_repair', 'unload_gemma', 'unload_qwen'])
        for who, model in MODEL.items():
            for what in ('read', 'repair'):
                self.assertIn(f' -c llm={model} -e ', its[f'{what}_{who}'])
                self.assertIn(f'{what} --reader {who} --model "$GQ_MODEL"', its[f'{what}_{who}'])
                self.assertEqual(its[f'{what}_{who}'].count(' -c llm='), 1)
        block = D089_UNLOAD_BEFORE_D196  # the contract this closed row froze (D-196 changed the live one)
        for who, model in MODEL.items():
            self.assertEqual(its[f'unload_{who}'], block.replace('<row/lane>', f'embed-write MV-134 {who}').replace(
                '<model id>', model))
        for name, command in its.items():
            for note in command.split(' -n "')[1:]:
                self.assertTrue(note.startswith('embed-write MV-134'), name)
            if ' -c cpu:' in command:
                n = command.split(' -c cpu:')[1].split()[0]
                for cap in ('OPENBLAS', 'OMP', 'MKL'):
                    self.assertIn(f'{cap}_NUM_THREADS={n}', command)


class Record(unittest.TestCase):
    """The tracked record and document, against the code."""

    def setUp(self):
        self.held = json.loads(exp.PRODUCTION.record.read_text(encoding='utf-8'))
        self.text = (REPO / 'docs/discovery/mv134-relabel-r313.md').read_text(encoding='utf-8')

    def test_the_numbers_of_the_row(self):
        p = self.held['population']
        self.assertEqual((p['discovery']['sentences'], p['discovery']['documents']), (6037, 24))
        self.assertEqual(p['public']['sentences'], 3360)
        self.assertEqual(self.held['stored_role_targets']['discovery'], {'agreed': 4102, 'split': 1838, 'none': 97})
        self.assertEqual(self.held['isolation']['test_half_docs_overlap'], 0)
        self.assertEqual(self.held['bars'], dict(answered=0.95, twice=0.95, same=0.90))

    def test_the_code_and_the_rules_are_the_frozen_ones(self):
        self.assertEqual(self.held['code_sha256'], exp.code_hashes())
        self.assertEqual(self.held['wording_sha256'], exp.wording_hashes())
        self.assertEqual(self.held['step2_commands'], exp.step2_commands(self.held['estimated_minutes']))

    def test_the_document_gives_the_commands_and_the_hash(self):
        self.assertIn(d132._sha(exp.PRODUCTION.record.read_bytes()), self.text)
        self.assertIn(LINE, self.text)
        for name, command in self.held['step2_commands'].items():
            self.assertIn(command, self.text, name)
        for name, sha in self.held['sha256'].items():
            self.assertIn(f'{sha}  {name}', self.text)


if __name__ == '__main__':
    unittest.main()
