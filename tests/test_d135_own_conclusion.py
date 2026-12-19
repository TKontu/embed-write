"""Offline tests for experiments.d135_own_conclusion (MV-128 Step 1). Invented text only; no request leaves a test."""
from __future__ import annotations

import itertools
import json
import math
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import d112_v3_scheme as v3
from experiments import d114_atomic_scheme as d114
from experiments import d132_definition_round as d132
from experiments import d135_own_conclusion as exp
from tests.test_d132_definition_round import VIEW, _asked, _grams, _rows

OWN, EVALUATIVE, CAUSAL = 'states_own_conclusion', 'evaluative', 'causal_or_explanatory'
NO_KINDS = {'bare recommendation', 'conclusion of a cited source', 'measured or computed value', 'description of method'}
SHOWN, WITHOUT = 'shown_to_the_operator_as_a_candidate', 'scheme_frozen_without_it'


class Wording(unittest.TestCase):
    def setUp(self):
        self.v3 = {m['name']: m for m in v3.build_v3_scheme()['marks']}

    def test_three_marks_candidate_first(self):
        self.assertEqual(list(exp.marks()), [OWN, EVALUATIVE, CAUSAL])
        self.assertNotIn(OWN, self.v3)

    def test_the_two_present_marks_are_v3_byte_for_byte(self):
        held = json.loads(d132.DEFAULT_RECORD.read_text(encoding='utf-8'))['wording_sha256']
        for name in (EVALUATIVE, CAUSAL):
            now, want = exp.marks()[name], self.v3[name]
            self.assertEqual(json.dumps(now, ensure_ascii=False).encode(), json.dumps(want, ensure_ascii=False).encode())
            prompt = v3.build_mark_prompt(VIEW, (0, 2), now).encode()
            self.assertEqual(prompt, v3.build_mark_prompt(VIEW, (0, 2), want).encode())
            self.assertEqual(d132._sha(prompt), held[f'mark {name}'])  # what MV-127 froze

    def test_the_candidate_has_the_form_of_the_present_marks_and_the_words_of_d135(self):
        mark, like = exp.marks()[OWN], self.v3[EVALUATIVE]
        self.assertEqual(set(mark), set(like) - {'contrastive_boundaries'})
        self.assertEqual(mark['name'], OWN)
        self.assertIn('inferred, interpreted or argues for, beyond what was directly measured, recorded or cited',
                      mark['definition'])
        self.assertIn('hedged conclusion', mark['definition'])
        self.assertIn('a conclusion of this author that a reader could accept the data and still dispute', mark['test'])
        for words in ('bare recommendation', 'conclusion that belongs to a cited source', 'measured or computed value',
                      'description of method'):
            self.assertIn(words, mark['no'])
        self.assertEqual(len(mark['examples']), 3)
        self.assertEqual(len(mark['near_misses']), 4)  # one for each no of D-135
        for x in mark['near_misses']:
            self.assertTrue('-> no' in x['why_not'])
        prompt = v3.build_mark_prompt(VIEW, (0, 2), mark)
        for text in (mark['definition'], mark['test'], mark['no'], *(x['text'] for x in mark['examples'] + mark['near_misses'])):
            self.assertIn(text, prompt)

    def test_the_record_shows_the_whole_prompt(self):
        record = (d132.REPO / 'docs/discovery/mv128-own-conclusion-r313.md').read_text(encoding='utf-8')
        self.assertIn('```text\n' + v3.build_mark_prompt(exp.VIEW, (0, 2), exp.marks()[OWN]) + '\n```', record)


class CheckSentences(unittest.TestCase):
    def test_half_yes_half_no_and_every_no_of_d135(self):
        yes, no = [[x for x in exp.CHECK if x['yes'] is y] for y in (True, False)]
        self.assertGreaterEqual(len(exp.CHECK), 12)
        self.assertEqual(len(yes), len(no))
        self.assertEqual({x['kind'] for x in no}, NO_KINDS)
        self.assertGreaterEqual(sum(x['kind'] == 'hedged conclusion' for x in yes), 2)
        self.assertEqual({x['kind'] for x in yes}, {'hedged conclusion', 'plain conclusion'})

    def test_none_stands_in_a_prompt_or_repeats(self):
        mark = exp.marks()[OWN]
        shown = set().union(*(_grams(v3.build_mark_prompt(VIEW, (0, 2), m)) for m in exp.marks().values()))
        texts = [x['text'] for x in exp.CHECK]
        earlier = {x['text'] for x in (*d132.RULE_CHECK, *d132.MARK_CHECK)}
        self.assertEqual(len(set(texts)), len(texts))
        self.assertFalse(set(texts) & earlier)
        for text in texts:
            self.assertTrue(_grams(text), text)  # long enough to compare
            self.assertFalse(_grams(text) & shown, text)
        for x in mark['examples'] + mark['near_misses']:
            self.assertNotIn(x['text'], texts)

    def test_no_answer_is_wrong_and_the_bar_is_85_percent(self):
        right = [int(x['yes']) for x in exp.CHECK]
        most = math.floor(len(right) * 0.15 + 1e-9)
        for wrong in (lambda r: 1 - r, lambda r: -1):
            some = [wrong(r) if k < most else r for k, r in enumerate(right)]
            self.assertGreaterEqual(exp.check_share(some)['share'], 0.85)
            some[most] = wrong(right[most])
            self.assertLess(exp.check_share(some)['share'], 0.85)


class Jobs(unittest.TestCase):
    def setUp(self):
        self.rows = _rows(8, 20) + _rows(4, 17, 'gutenberg') + _rows(3, 20, 'private')

    def test_the_chunks_and_the_tenth_read_twice_are_those_of_mv127(self):
        ours, theirs = exp.build_jobs('main', self.rows), d132.build_jobs('round1', self.rows)
        for pas in ('first', 'again'):
            got, want = ([(j['unit'], j['row'], *j['chunk']) for j in its if j['stage'] == pas] for its in (ours, theirs))
            self.assertEqual(list(dict.fromkeys(got)), list(dict.fromkeys(want)))
        units = {j['unit'] for j in ours}
        self.assertEqual(len({j['unit'] for j in ours if j['stage'] == 'again'}), -(-len(units) // 10))
        self.assertEqual(sum(j['chunk'][1] - j['chunk'][0] for j in ours if j['stage'] == 'first' and j['task'] == OWN),
                         sum(b - a for a, b in (r['stretch'] for r in self.rows)))

    def test_every_chunk_gets_the_three_marks_in_balanced_orders(self):
        jobs = exp.build_jobs('main', self.rows)
        self.assertEqual(jobs, exp.build_jobs('main', self.rows))
        self.assertEqual(len({j['job_key'] for j in jobs}), len(jobs))
        order = {'first': {}, 'again': {}}
        for j in jobs:
            order[j['stage']].setdefault(j['unit'], []).append(j['task'])
        seen = [tuple(v) for v in order['first'].values()]
        counts = [seen.count(o) for o in itertools.permutations((OWN, EVALUATIVE, CAUSAL))]
        self.assertEqual(sum(counts), len(seen))
        self.assertLessEqual(max(counts) - min(counts), 1)
        for unit, its in order['again'].items():
            self.assertEqual(its, order['first'][unit])

    def test_the_check_is_first_and_asks_only_the_candidate(self):
        self.assertEqual(exp.STAGES, ('check', 'main'))
        jobs = exp.build_jobs('check', exp.check_rows())
        self.assertEqual([(j['row'], j['chunk'], j['task']) for j in jobs],
                         [(k, [0, 1], OWN) for k in range(len(exp.CHECK))])


def word(i):
    return 'yes' if i else 'no'


class FakeClient:
    """Answers each prompt by ``say(mark, sentence)``; ``bad``: replies for these sentences never parse."""
    def __init__(self, say=lambda mark, text: 'no', bad=lambda its: False):
        self.say, self.bad, self.calls = say, bad, []

    def probe_model(self, alias):
        return {'max_model_len': 32768}

    def chat(self, alias, prompt, *, max_tokens, timeout):
        self.calls.append(prompt)
        mark = next(name for name, m in exp.marks().items() if f"Question: {m['test']}" in prompt)
        its = _asked(prompt)
        text = 'I cannot say.' if self.bad(its) else '\n'.join(f'{k}: {self.say(mark, t)}' for k, t in enumerate(its, 1))
        return {'text': text, 'finish_reason': 'stop', 'cut': False, 'seconds': 0.0,
                'model': 'qwen3.8-27b' if 'qwen' in alias else alias}


class Reading(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out, self.sample = Path(tmp.name) / 'out', Path(tmp.name) / 'mv127' / 'round-1.jsonl'
        self.rows = _rows()
        d132.write_rows(self.sample, self.rows)
        d132.write_rows(self.out / 'check.jsonl', exp.check_rows())
        env = mock.patch.dict(os.environ, {'GQ_LEASE_ID': 'test-lease'})
        env.start()
        self.addCleanup(env.stop)

    def read(self, client, reader='gemma', model='c0.gemma-26b'):
        return exp.read(self.out, self.sample, reader, model, client=client, pause=0)

    def test_each_job_sends_its_own_wording_check_first(self):
        client = FakeClient()
        got = self.read(client)
        want = [v3.build_mark_prompt(rows[j['row']], tuple(j['chunk']), exp.marks()[j['task']])
                for stage, rows in (('check', exp.check_rows()), ('main', self.rows)) for j in exp.build_jobs(stage, rows)]
        self.assertEqual(client.calls, want)
        self.assertEqual([g['stage'] for g in got], ['check', 'main'])
        self.assertEqual([g['ok'] for g in got], [len(exp.CHECK), (12 + 2) * 3])
        self.assertEqual(sorted(p.name for p in (self.out / 'run').iterdir()), ['check-gemma.jsonl', 'main-gemma.jsonl'])
        self.assertEqual(sorted(p.name for p in self.sample.parent.iterdir()), ['round-1.jsonl'])  # nothing beside MV-127's

    def test_a_stopped_reading_resumes_and_a_finished_one_asks_nothing(self):
        self.read(FakeClient())
        journal = self.out / 'run' / 'main-gemma.jsonl'
        journal.write_bytes(journal.read_bytes()[:-30])  # a kill in the middle of a line
        client = FakeClient()
        self.read(client)
        self.assertEqual(len(client.calls), 1)
        client = FakeClient()
        self.read(client)
        self.assertEqual(client.calls, [])

    def test_a_partly_parsed_answer_is_never_complete(self):
        target = 'Made up line 0 3 about a pump.'
        got = self.read(FakeClient(bad=lambda its: target in its))[1]
        self.assertEqual(got['ok'] + got['split'], got['jobs'])
        self.assertGreater(got['split'], 0)
        self.assertEqual(got['sentences_unanswered'], got['split'])  # the one sentence in each of these requests

    def test_wrong_model_and_missing_lease_are_refused(self):
        for model in ('c0.qwen3.8-27b-hq', 'gemma-26b', 'c3.gemma-26b', ''):
            with self.assertRaises(SystemExit, msg=model):
                self.read(FakeClient(), model=model)
        with mock.patch.dict(os.environ, clear=True):
            with self.assertRaisesRegex(SystemExit, 'lease'):
                self.read(FakeClient())

    def test_a_reader_stays_on_its_card_after_a_stop(self):
        def files():
            return {p.name: p.read_bytes() for p in (self.out / 'run').iterdir()}
        self.read(FakeClient(), model='c2.gemma-26b')
        main, check = (self.out / 'run' / f'{stage}-gemma.jsonl' for stage in ('main', 'check'))
        for cut in (lambda: main.write_bytes(main.read_bytes()[:-30]), main.unlink,
                    lambda: check.write_bytes(check.read_bytes().split(b'\n')[0] + b'\n')):  # only the header is left
            cut()
            held, client = files(), FakeClient()
            with self.assertRaisesRegex(SystemExit, 'c2.gemma-26b'):
                self.read(client, model='c0.gemma-26b')
            self.assertEqual((client.calls, files()), ([], held))
        self.read(FakeClient(), 'qwen', 'c0.qwen3.8-27b-hq')  # the other reader has its own card
        client = FakeClient()
        self.read(client, model='c2.gemma-26b')
        self.assertEqual(len(client.calls), len(exp.CHECK) + (12 + 2) * 3)

    def test_one_answer_from_another_card_is_enough_to_refuse(self):
        self.read(FakeClient())
        journal = self.out / 'run' / 'main-gemma.jsonl'
        lines = [json.loads(x) for x in journal.read_text().splitlines()]
        lines[5]['model'] = 'c2.gemma-26b'
        journal.write_text(''.join(json.dumps(x) + '\n' for x in lines))
        with self.assertRaisesRegex(SystemExit, 'c2.gemma-26b'):
            self.read(FakeClient())

    def test_the_journal_holds_no_text(self):
        self.read(FakeClient())
        for p in (self.out / 'run').iterdir():
            self.assertNotIn('Made up line', p.read_text())

    def test_the_reader_of_mv127_is_not_changed(self):
        before = (dict(d132.STAGE_FILE), d132.MARK_TASKS, d132.build_jobs, d132.mark_texts)
        self.read(FakeClient())
        self.assertEqual(before, (d132.STAGE_FILE, d132.MARK_TASKS, d132.build_jobs, d132.mark_texts))


class Round1Ended(unittest.TestCase):
    """Step 2 runs only when no request of MV-127's round 1 can follow."""

    def test_every_state_of_mv127(self):
        def invalid(status):
            return {'invalid-round-1.json': {'decision': {'status': status}}}
        after = {'invalid-round-1-after-repair.json': {}}
        for files, want in (({}, False), (invalid('repair_round_1'), False), (invalid('not_measured'), True),
                            ({'results-round-1.json': {}}, True), (invalid('repair_round_1') | after, True),
                            (invalid('repair_round_1') | {'results-round-1.json': {}}, True)):
            with tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / 'run').mkdir()
                for name, obj in files.items():
                    (Path(tmp) / name).write_text(json.dumps(obj))
                self.assertIs(exp.round_1_ended(Path(tmp)), want, files)

    def test_read_command_refuses_before_that(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(exp, 'verify_freeze') as verify, \
                mock.patch.object(exp, 'read') as read:
            args = ['read', '--mv127', tmp, '--reader', 'gemma', '--model', 'c0.gemma-26b']
            with self.assertRaisesRegex(SystemExit, 'round 1'):
                exp.main(args)
            read.assert_not_called()
            (Path(tmp) / 'results-round-1.json').write_text('{}')
            read.return_value = []
            with mock.patch('builtins.print'):
                self.assertEqual(exp.main(args), 0)
            self.assertEqual((verify.call_count, read.call_count), (2, 1))


def _facts(**change):
    """Every condition exactly at its bar, or just inside it where the bar is open."""
    return {'answered': 0.95, **{f'repeat_{w}_{m}': 0.90 for w in ('gemma', 'qwen') for m in (OWN, EVALUATIVE, CAUSAL)},
            **{f'repeat_answered_{w}_{m}': 0.95 for w in ('gemma', 'qwen') for m in (OWN, EVALUATIVE, CAUSAL)},
            'kappa': 0.60, 'low': 0.50, 'agreed_yes': 0.03, 'check_gemma': 0.85, 'check_qwen': 0.85,
            **{f'share_{m}': 0.7999 for m in (EVALUATIVE, CAUSAL)}, **{f'kappa_{m}': 0.5999 for m in (EVALUATIVE, CAUSAL)}
            } | change


VALIDITY = [k for k in _facts() if k == 'answered' or k.startswith('repeat')]
OTHERS = [k for k in _facts() if k not in VALIDITY]


class Decide(unittest.TestCase):
    def test_shown_only_if_all_hold(self):
        self.assertEqual(exp.decide(_facts()), dict(outcome=SHOWN, measured=True, failed=[]))
        self.assertEqual(set(exp.BAR), set(_facts()))  # no condition without a test here

    def test_each_condition_alone_ends_without_it(self):
        worse = {'answered': 0.9499, 'kappa': 0.5999, 'low': 0.4999, 'agreed_yes': 0.0299, 'check_gemma': 0.8499,
                 'check_qwen': 0.8499, **{f'share_{m}': 0.80 for m in (EVALUATIVE, CAUSAL)},
                 **{f'kappa_{m}': 0.60 for m in (EVALUATIVE, CAUSAL)}} | {
                     k: 0.9499 if k.startswith('repeat_answered') else 0.8999 for k in VALIDITY if k != 'answered'}
        self.assertEqual(set(worse), set(_facts()))
        for key, value in worse.items():
            got = exp.decide(_facts(**{key: value}))
            self.assertEqual((got['outcome'], len(got['failed'])), (WITHOUT, 1), key)
            self.assertIs(got['measured'], key not in VALIDITY, key)

    def test_a_figure_that_is_missing_or_impossible_ends_without_it(self):
        for key in _facts():
            less = _facts()
            del less[key]
            self.assertEqual(exp.decide(less)['outcome'], WITHOUT, key)
            for value in (None, math.nan, math.inf, -math.inf, True, '0.7', [0.7], 1.5, -1.5, np.nan):
                got = exp.decide(_facts(**{key: value}))
                self.assertEqual((got['outcome'], len(got['failed'])), (WITHOUT, 1), (key, value))
        self.assertEqual(exp.decide({})['outcome'], WITHOUT)

    def test_an_invalid_reading_names_only_its_own_cause(self):
        got = exp.decide({k: v for k, v in _facts(answered=0.5).items() if k in VALIDITY})
        self.assertEqual((got['outcome'], got['measured'], len(got['failed'])), (WITHOUT, False, 1))

    def test_no_input_falls_through(self):
        rng = np.random.default_rng(1)
        values = [None, math.nan, -2.0, -0.3, 0.0, 0.03, 0.5, 0.6, 0.8, 0.85, 0.9, 0.95, 1.0, 7.0]
        for _ in range(5000):
            facts = _facts(**{k: values[int(rng.integers(len(values)))] for k in _facts() if rng.random() < 0.2})
            got = exp.decide(facts)
            self.assertIn(got['outcome'], (SHOWN, WITHOUT))
            self.assertEqual(got['outcome'] == SHOWN, not got['failed'])
            good = all(isinstance(v, float) and math.isfinite(v) and (
                v < {'share': 0.8, 'kappa': 0.6}[k.split('_')[0]] if k.startswith(('share_', 'kappa_')) else
                v >= _facts()[k]) and -1 <= v <= 1 and (v >= 0 or k.startswith(('kappa', 'low'))) for k, v in facts.items())
            self.assertEqual(got['outcome'] == SHOWN, good, facts)


class Score(unittest.TestCase):
    """The figures and the end from journals with known answers: 300 sentences in 15 documents."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp, self.n = Path(tmp.name), 0
        self.rows = _rows(8, 20) + _rows(4, 20, 'gutenberg') + _rows(3, 20, 'private')

    @staticmethod
    def good(who, mark, i):
        """The candidate on every fourth sentence; each present mark on half of these and on some others."""
        return word(i % 4 == 0 if mark == OWN else i % 8 == 0 or i % 8 == 1 if mark == EVALUATIVE else i % 8 in (4, 5))

    def journals(self, answers, again=None, check=lambda who, k, right: right, roles=None, valid=True):
        """Both readers' journals of both stages, and, with ``roles``, the round 1 roles of MV-127 beside."""
        self.n += 1
        out, mv127 = self.tmp / f'{self.n}' / 'out', self.tmp / f'{self.n}' / 'mv127'
        d132.write_rows(mv127 / 'round-1.jsonl', self.rows)
        for who in d132.READERS:
            for stage, rows in (('check', exp.check_rows()), ('main', self.rows)):
                for job in exp.build_jobs(stage, rows):
                    say = again if again and job['stage'] == 'again' else answers
                    labels = ([say(who, job['task'], 20 * job['row'] + i) for i in range(*job['chunk'])] if stage == 'main'
                              else [word(check(who, job['row'], exp.CHECK[job['row']]['yes']))])
                    d114._append_jsonl(out / 'run' / f'{stage}-{who}.jsonl',
                                       {**job, 'event': 'job', 'status': 'ok', 'labels': labels})
            if roles:
                for job in d132.build_jobs('round1', self.rows):
                    labels = [roles(who, 20 * job['row'] + i) if job['task'] in 'PMC' else 'no' for i in range(*job['chunk'])]
                    d114._append_jsonl(mv127 / 'run' / f'round1-{who}.jsonl',
                                       {**job, 'event': 'job', 'status': 'ok', 'labels': labels})
        if roles and valid:
            (mv127 / 'results-round-1.json').write_text('{}')
        return out, mv127

    def twice(self):
        """The sentences that are read twice."""
        return sorted({20 * j['row'] + i for j in exp.build_jobs('main', self.rows) if j['stage'] == 'again'
                       for i in range(*j['chunk'])})

    def score(self, *args, **kw):
        out, mv127 = self.journals(*args, **kw)
        return exp.score(out, mv127, draws=100, seed=3)

    def test_all_conditions_hold(self):
        got = self.score(self.good)
        self.assertEqual(got['decision'], dict(outcome=SHOWN, measured=True, failed=[]))
        pooled = got['scopes']['pooled']
        self.assertEqual((pooled['marks'][OWN]['kappa'], pooled['marks'][OWN]['both_yes'], pooled['marks'][OWN]['sentences']),
                         (1.0, 75, 300))
        self.assertEqual(got['facts']['agreed_yes'], 0.25)
        self.assertEqual(set(got['scopes']), {'pooled', 'private', 'public'})
        self.assertEqual([got['scopes'][s]['marks'][OWN]['sentences'] for s in ('private', 'public')], [60, 240])
        json.dumps(got, allow_nan=False)
        self.assertEqual(set(got['facts']), set(exp.BAR))

    def test_shares_and_kappa_between_marks_are_counted_on_the_stated_sentences(self):
        def some(who, mark, i):  # Qwen alone also says yes to the candidate on i % 8 == 2
            return 'yes' if who == 'qwen' and mark == OWN and i % 8 == 2 else self.good(who, mark, i)
        both = self.score(some)['scopes']['pooled']['against'][EVALUATIVE]
        first = [20 * r + i for r in range(15) for i in range(20)]
        own, ev = [i for i in first if i % 4 == 0], [i for i in first if i % 8 in (0, 1)]
        self.assertEqual((both['agreed_yes'], both['also']), (len(own), len(set(own) & set(ev))))
        self.assertAlmostEqual(both['share'], len(set(own) & set(ev)) / len(own))
        agreed = [i for i in first if i % 8 != 2]  # the readers agree on both marks here
        self.assertEqual(both['sentences'], len(agreed))
        a, b = ([int(i in set(x)) for i in agreed] for x in (own, ev))
        po, pa, pb = np.mean(np.equal(a, b)), np.mean(a), np.mean(b)
        pe = pa * pb + (1 - pa) * (1 - pb)
        self.assertAlmostEqual(both['kappa'], (po - pe) / (1 - pe))

    def test_a_copy_of_either_present_mark_ends_without_it(self):
        for other in (EVALUATIVE, CAUSAL):
            def copy(who, mark, i, other=other):
                return word(i % 4 == 0) if mark in (OWN, other) else self.good(who, mark, i)
            got = self.score(copy)
            self.assertEqual(got['decision']['outcome'], WITHOUT)
            self.assertEqual(len(got['decision']['failed']), 2)
            self.assertTrue(all(other in x for x in got['decision']['failed']))

    def test_readers_that_do_not_agree(self):
        got = self.score(lambda who, mark, i: word(i % 4 == (who == 'qwen')) if mark == OWN else self.good(who, mark, i))
        self.assertEqual(got['decision']['outcome'], WITHOUT)
        self.assertLess(got['facts']['kappa'], 0)
        self.assertIsNone(got['facts'][f'share_{EVALUATIVE}'])  # no agreed yes, so no share can be computed

    def test_too_few_agreed_yes(self):
        got = self.score(lambda who, mark, i: word(i % 50 == 0) if mark == OWN else self.good(who, mark, i))
        self.assertEqual(got['facts']['agreed_yes'], 6 / 300)
        self.assertEqual(len(got['decision']['failed']), 1)

    def test_nobody_ever_says_yes(self):
        got = self.score(lambda who, mark, i: 'no')
        self.assertEqual(got['decision']['outcome'], WITHOUT)
        self.assertIsNone(got['facts']['kappa'])

    def test_one_draw_without_a_kappa_leaves_no_lower_end(self):
        got = self.score(lambda who, mark, i: word(i in range(20)) if mark == OWN else self.good(who, mark, i))
        self.assertEqual(got['facts']['kappa'], 1.0)
        self.assertIsNone(got['facts']['low'])  # all agreed yes stand in one document, which some draws miss
        self.assertEqual(got['decision']['outcome'], WITHOUT)

    def test_the_rule_check_of_each_reader_decides(self):
        for reader in d132.READERS:
            got = self.score(self.good, check=lambda who, k, right: right if who != reader or k > 3 else not right)
            self.assertEqual((got['decision']['outcome'], len(got['decision']['failed'])), (WITHOUT, 1))
            self.assertIn(reader, got['decision']['failed'][0])
            self.assertEqual(got['check'][reader]['wrong_by_kind'], {'plain conclusion': 4})

    def test_an_invalid_reading_shows_no_figure_of_agreement(self):
        twice = self.twice()
        few = self.score(lambda who, mark, i: 'unsure' if mark == CAUSAL and i % 15 == 2 and i not in twice else
                         self.good(who, mark, i))
        self.assertLess(few['answered'], 0.95)
        wobble = self.score(self.good, again=lambda who, mark, i: word(i % 2) if (who, mark) == ('qwen', OWN) else
                            self.good(who, mark, i))
        self.assertLess(wobble['repeated']['qwen'][OWN]['share'], 0.90)
        for got in (few, wobble):
            self.assertEqual(set(got), {'row', 'basis', 'valid', 'answered', 'repeated', 'decision'})
            self.assertIs(got['valid'], False)
            self.assertEqual((got['decision']['outcome'], got['decision']['measured']), (WITHOUT, False))
            self.assertEqual(len(got['decision']['failed']), 1)

    def test_a_repeat_share_counts_only_if_95_percent_were_answered_twice(self):
        self.rows = _rows(13, 20) + _rows(4, 20, 'gutenberg') + _rows(3, 20, 'private')
        twice = self.twice()
        self.assertEqual(len(twice), 40)
        for reader, name in itertools.product(d132.READERS, (OWN, EVALUATIVE, CAUSAL)):
            for missing, holds in ((3, False), (2, True), (1, True)):  # just below, at and above 95 % of 40
                got = self.score(self.good, again=lambda who, mark, i: 'unsure' if (who, mark) == (reader, name) and
                                 i in twice[:missing] else self.good(who, mark, i))
                self.assertEqual(got['repeated'][reader][name],
                                 dict(sentences=40 - missing, of=40, answered=(40 - missing) / 40, share=1.0))
                self.assertEqual(got['decision'], dict(outcome=SHOWN, measured=True, failed=[]) if holds else dict(
                    outcome=WITHOUT, measured=False, failed=[f'repeat_answered_{reader}_{name}']))
                self.assertIs('scopes' in got, holds)

    def test_two_answers_that_repeat_are_not_a_steady_reader(self):
        twice = self.twice()
        got = self.score(self.good, again=lambda who, mark, i: self.good(who, mark, i) if i in twice[:2] else 'unsure')
        self.assertEqual(got['repeated']['gemma'][OWN], dict(sentences=2, of=30, answered=2 / 30, share=1.0))
        self.assertEqual((got['valid'], got['decision']['outcome'], len(got['decision']['failed'])), (False, WITHOUT, 6))

    def test_a_sentence_without_an_answer_is_not_counted_as_repeated(self):
        silent, late, other = self.twice()[:3]  # never answered; only the second time; another answer

        def first(who, mark, i):
            return 'unsure' if (who, mark) == ('qwen', OWN) and i in (silent, late) else self.good(who, mark, i)

        def again(who, mark, i):
            was = self.good(who, mark, i) if i == late else first(who, mark, i)
            return {'yes': 'no', 'no': 'yes'}[was] if (who, mark, i) == ('qwen', OWN, other) else was
        got = self.score(first, again=again)['repeated']['qwen'][OWN]
        self.assertEqual(got, dict(sentences=28, of=30, answered=28 / 30, share=27 / 28))

    def test_agreed_answers_count_only_on_fully_answered_sentences(self):
        yes = [i for i in range(300) if i % 8 == 0 and i not in self.twice()]  # yes to the candidate and to evaluative
        gone = yes[:6]

        def some(who, mark, i):
            return 'unsure' if (who, mark) == ('qwen', CAUSAL) and i in gone else self.good(who, mark, i)
        got = self.score(some, roles=lambda who, i: 1)
        pooled, both = got['scopes']['pooled'], sum(i % 8 == 0 for i in range(300))
        self.assertEqual((pooled['sentences'], pooled['agreed_yes'], pooled['marks'][OWN]['both_yes']), (294, 69, 69))
        self.assertEqual(got['facts']['agreed_yes'], 69 / 294)
        its = pooled['against'][EVALUATIVE]
        self.assertEqual((its['agreed_yes'], its['also'], its['sentences'], its['both_yes']), (69, both - 6, 294, both - 6))
        self.assertEqual(got['facts'][f'share_{EVALUATIVE}'], (both - 6) / 69)
        self.assertEqual(got['roles_beside']['P']['agreed_yes'], 69)

    def test_the_score_command_checks_the_freeze_first_and_reports_the_counts(self):
        out, mv127 = self.journals(self.good)
        args = ['score', '--out', str(out), '--mv127', str(mv127)]
        with mock.patch.object(exp, 'verify_freeze', side_effect=SystemExit('refused: changed')), \
                mock.patch.object(exp, 'score') as score:
            with self.assertRaisesRegex(SystemExit, 'changed'):
                exp.main(args)
            score.assert_not_called()
        self.assertFalse((out / 'results.json').exists())
        with mock.patch.object(exp, 'verify_freeze'), mock.patch('builtins.print') as said:
            self.assertEqual(exp.main(args), 0)
        stored = json.loads((out / 'results.json').read_text())
        self.assertEqual(json.loads(said.call_args.args[0])['repeated'], stored['repeated'])
        self.assertEqual(stored['repeated']['gemma'][OWN], dict(sentences=30, of=30, answered=1.0, share=1.0))

    def test_an_unfinished_reading_is_refused(self):
        out, mv127 = self.journals(self.good)
        journal = out / 'run' / 'main-qwen.jsonl'
        journal.write_bytes(journal.read_bytes()[:-5])
        with self.assertRaisesRegex(SystemExit, 'main-qwen'):
            exp.score(out, mv127, draws=20, seed=3)

    def test_the_roles_are_reported_beside_and_decide_nothing(self):
        finding = d132.NAMES.index(d132.FINDING)

        def roles(who, i):  # finding on every second sentence; the readers differ on i % 8 == 4
            return finding if i % 2 == 0 and not (who == 'qwen' and i % 8 == 4) else 1
        bare, got = self.score(self.good), self.score(self.good, roles=roles)
        self.assertEqual({k: v for k, v in bare.items() if k != 'roles_beside'},
                         {k: v for k, v in got.items() if k != 'roles_beside'})
        self.assertIn('reason', bare['roles_beside'])
        self.assertEqual(set(got['roles_beside']), {'P', 'M', 'C'})
        its = got['roles_beside']['P']
        on = {i for r in range(15) for i in range(20 * r, 20 * r + 20)}
        self.assertEqual(its['agreed_yes'], 75)
        self.assertEqual(its['by_role'][d132.FINDING], sum(i % 8 == 0 for i in on))
        self.assertEqual(its['readers_differ_or_no_answer'], sum(i % 8 == 4 for i in on))
        self.assertEqual(sum(its['by_role'].values()) + its['readers_differ_or_no_answer'], 75)
        self.assertAlmostEqual(its['share_of_finding_sentences'],
                               sum(i % 8 == 0 for i in on) / sum(i % 2 == 0 and i % 8 != 4 for i in on))

    def test_no_role_figure_of_an_invalid_round_1(self):
        got = self.score(self.good, roles=lambda who, i: 1, valid=False)
        self.assertEqual(set(got['roles_beside']), {'reason'})


class Freeze(unittest.TestCase):
    @property
    def held(self):
        return json.loads(exp.DEFAULT_RECORD.read_text(encoding='utf-8'))

    @property
    def mv127(self):
        return json.loads(d132.DEFAULT_RECORD.read_text(encoding='utf-8'))

    def test_the_sample_is_round_1_of_mv127_by_hash_and_count(self):
        self.assertEqual(exp.SAMPLE_SHA256, self.mv127['sha256']['round-1.jsonl'])
        self.assertEqual(self.held['sample']['sha256'], exp.SAMPLE_SHA256)
        self.assertEqual(self.held['population'], self.mv127['population']['round_1'])
        chunks = self.mv127['jobs_a_reader']['round1']['role'] // 3  # three wordings a chunk, with the second reading
        self.assertEqual(self.held['jobs_a_reader'], {'check': len(exp.CHECK), 'main': 3 * chunks})

    def test_the_record_holds_the_bar_the_seeds_and_no_request(self):
        self.assertEqual(self.held['bar'], json.loads(json.dumps(exp.BAR)))
        self.assertEqual(self.held['seeds'], exp.SEED)
        self.assertEqual((self.held['requests_sent'], self.held['gpu_used'], self.held['cloud_spend_usd']), (0, False, 0.0))
        self.assertEqual(self.held['status'], 'frozen')
        self.assertEqual(self.held['wording_sha256'], exp.wording_hashes())
        self.assertEqual(self.held['bootstrap_draws'], 2000)

    def test_another_sample_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d132.write_rows(Path(tmp) / 'round-1.jsonl', _rows())
            with self.assertRaisesRegex(SystemExit, 'round-1.jsonl'):
                exp.sample_rows(Path(tmp))
            with self.assertRaisesRegex(SystemExit, 'round-1.jsonl'):
                exp.sample_rows(Path(tmp) / 'nowhere')

    def test_freeze_twice_is_identical_and_a_change_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            mv127, out, record = Path(tmp) / 'mv127', Path(tmp) / 'out', Path(tmp) / 'record.json'
            sha = d132.write_rows(mv127 / 'round-1.jsonl', _rows(8, 20) + _rows(3, 20, 'private'))
            args = dict(out=out, record=record, mv127=mv127)
            with mock.patch.object(exp, 'SAMPLE_SHA256', sha), \
                    mock.patch.object(d132, 'check_isolation', return_value={}) as guard, \
                    mock.patch.object(d132, '_seconds', return_value={r: {'mark': 1.0} for r in d132.READERS}):
                exp.freeze(**args)
                first = record.read_bytes()
                exp.freeze(**args)
                self.assertEqual(first, record.read_bytes())
                self.assertEqual(sorted(p.name for p in out.iterdir()), ['check.jsonl', 'marks.json'])
                self.assertTrue(exp.verify_freeze(**args)['ok'])
                self.assertEqual(guard.call_args.args[1], {'private0', 'private1', 'private2'})
                with mock.patch.object(exp, 'SEED', {**exp.SEED, 'order': 1}):
                    with self.assertRaisesRegex(SystemExit, 'jobs'):
                        exp.verify_freeze(**args)
                with mock.patch.dict(exp.OWN_CONCLUSION, {'test': 'Other?'}):
                    with self.assertRaisesRegex(SystemExit, 'refused'):
                        exp.verify_freeze(**args)
                with mock.patch.dict(exp.BAR['kappa'], {'least': 0.5}):
                    with self.assertRaisesRegex(SystemExit, 'bar'):
                        exp.verify_freeze(**args)
                kept = (out / 'check.jsonl').read_bytes()
                (out / 'check.jsonl').write_bytes(kept + b'\n')
                with self.assertRaisesRegex(SystemExit, 'check.jsonl'):
                    exp.verify_freeze(**args)
                (out / 'check.jsonl').write_bytes(kept)
                (out / 'run').mkdir()
                with self.assertRaisesRegex(SystemExit, 'run exists'):
                    exp.freeze(**args)
            with mock.patch.object(d132, 'check_isolation', return_value={}):  # the real sample hash: this is another sample
                with self.assertRaisesRegex(SystemExit, 'round-1.jsonl'):
                    exp.verify_freeze(**args)

    def test_commands_hold_a_lease_name_the_condition_and_unload_last(self):
        cmds = exp.step2_commands()
        self.assertEqual(list(cmds), ['merged', 'ready', 'verify', 'read_gemma', 'read_qwen', 'score', 'unload_gemma',
                                      'unload_qwen'])
        self.assertIn('origin/main', cmds['merged'])
        self.assertIn('d135_own_conclusion ready', cmds['ready'])
        for name in list(cmds)[2:]:
            self.assertIn('/work/gpuqueue/bin/gq run', cmds[name])
            self.assertIn('-n "embed-write MV-128', cmds[name])
            self.assertNotIn('d132_definition_round', cmds[name])
            self.assertNotIn('MV-127', cmds[name])
        for reader in d132.READERS:
            self.assertIn('--model "$GQ_MODEL"', cmds[f'read_{reader}'])
            self.assertIn('api/models/unload', cmds[f'unload_{reader}'])
        self.assertEqual(self.held['step2_commands'], exp.step2_commands(self.held['estimated_minutes']))

    def test_every_claimed_model_passes_the_check_of_the_reader(self):
        """$GQ_MODEL is the claimed id (D-142). An unload claims the id that the journal names."""
        claimed = {name: re.findall(r'-c llm=(\S+)', cmd) for name, cmd in exp.step2_commands().items() if 'llm=' in cmd}
        self.assertEqual(claimed, {'read_gemma': ['c2.gemma-26b'], 'read_qwen': ['c0.qwen3.8-27b-hq'],
                                   'unload_gemma': ['$M'], 'unload_qwen': ['$M']})
        for reader, plain in d132.READERS.items():
            model = claimed[f'read_{reader}'][0]
            self.assertEqual(d132.check_model(reader, model), model)
            with self.assertRaisesRegex(SystemExit, 'refused'):
                d132.check_model(reader, plain)
            self.assertIn(f'M=$(/work/embed-write/.venv/bin/python -m experiments.d135_own_conclusion used-model --reader '
                          f'{reader}); ', exp.step2_commands()[f'unload_{reader}'])
            with tempfile.TemporaryDirectory() as tmp, mock.patch('builtins.print') as said:
                d114._append_jsonl(Path(tmp) / 'run' / f'main-{reader}.jsonl',
                                   dict(event='header', model=model, started_at='2026-01-01'))
                exp.main(['used-model', '--out', tmp, '--reader', reader])
                self.assertEqual(d132.check_model(reader, said.call_args.args[0]), model)


if __name__ == '__main__':
    unittest.main()
