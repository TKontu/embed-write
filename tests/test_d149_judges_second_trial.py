"""Offline tests for experiments.d149_judges_second_trial (MV-132 Step 1b, D-149). Invented text only; no request leaves
a test. The fixture is MV-132's own: its first trial is driven to the end that it really had, then the second one starts."""
from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import re
from unittest import mock
import unittest
import urllib.request

from experiments import d132_definition_round as d132
from experiments import d138_outside_judges as old
from experiments import d149_judges_second_trial as exp
from tests import test_d138_outside_judges as base

TWO, ALL = ['deepseek', 'kimi'], ['deepseek', 'minimax', 'kimi']
RAMBLE = 'The sentence describes what was done and so it could be several of these moves. ' * 8
GLOBALS = dict(vars(old))  # the first module as it is imported


def reply(prompt, text=None, *, reasoning=None, said=9, finish='stop', thought=None):
    """What ``base.Net`` lays over its own reply."""
    usage = dict(prompt_tokens=len(prompt.encode()) // 4, completion_tokens=said)
    if reasoning is not None:
        usage['completion_tokens_details'] = dict(reasoning_tokens=reasoning)
    message = dict(content=base.right(prompt) if text is None else text)
    if thought is not None:
        message['reasoning_content'] = thought
    return dict(usage=usage, choices=[dict(finish_reason=finish, message=message)])


class Kill(BaseException):
    pass


def kill_after(n, judge=None):
    net = base.Net()
    net.fail = lambda j, *a: (_ for _ in ()).throw(Kill()) if judge in (None, j) and len(net.prompts(judge)) > n else None
    return net


class World(base.World):
    def setUp(self):
        super().setUp()
        self.first = self.paths
        self.second = exp.Paths(**{**vars(self.first), 'out': self.first.out / 'second', 'first': self.first,
                                   'record': self.first.record.with_name('second.json')})
        patch = mock.patch.object(exp, 'PATHS', self.second)
        patch.start()
        self.addCleanup(patch.stop)

    def first_trial(self, fail=None):
        """DeepSeek: 14 of 16 parsed and 2 cut. Kimi: each reply with one reasoning token. MiniMax: admitted."""
        seen = []

        def failed(judge, prompt, k):
            if judge == 'kimi':
                return reply(prompt, reasoning=1)
            if judge == 'deepseek':
                seen.append(prompt)
                return reply(prompt, RAMBLE, said=128, finish='length') if len(seen) <= 2 else None
        self.freeze()
        self.old_net = base.Net(fail=fail or failed)
        return self.admit(self.old_net)

    def begin(self):
        self.first_trial()
        return self.new('freeze')

    def new(self, name, *args, net=None):
        screen, net = io.StringIO(), net or base.Net()
        with mock.patch.object(urllib.request.OpenerDirector, 'open', lambda o, r, data=None, timeout=None: net.open(
                o, r, data, timeout)), contextlib.redirect_stdout(screen):
            exp.main([name, *args])
        return json.loads(screen.getvalue())

    def admit_two(self, net=None, *close):
        self.new('admission', '--allow-cloud', net=net)
        return self.new('score-admission', *close)

    def read_all(self, two=True):
        """MiniMax by the first module, the others by the new one."""
        self.command('use-one', '--allow-cloud')
        self.local_round()
        self.command('use-two', '--allow-cloud')
        if two:
            self.new('use-one', '--allow-cloud')
            self.new('use-two', '--allow-cloud')

    def results(self):
        return json.loads((self.second.out / 'results.json').read_text())

    def outside(self):
        """Every file that is not under ``second/``, with its bytes and its time."""
        root = self.first.out.parent
        return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob('*')
                if p.is_file() and self.second.out not in p.parents and p != self.second.record}

    def stored(self):
        return {p: p.read_bytes() for p in self.second.out.rglob('*') if p.is_file()}


# --- what is thinking, and how long a reply may be -------------------------------------------------------------------

class Reply(World):
    def ask(self, judge='kimi', **kinds):
        (self.second.out / 'ledger.jsonl').unlink(missing_ok=True)
        prompt, net = old.judge_prompt('C', self.sections[1], 3, d132.build_arms()), base.Net()
        net.fail = lambda j, p, k: reply(p, **kinds)
        with exp.reading(1.0), mock.patch.object(
                urllib.request.OpenerDirector, 'open', lambda o, r, data=None, timeout=None: net.open(o, r)):
            ledger = old.Ledger(self.second.out / 'ledger.jsonl', {})
            got = old.Cloud(old.build_gate(self.second, d132.build_arms()), ledger, self.second, allow_cloud=True).ask(
                judge, 'admission', prompt)
        self.sent = net.sent
        self.lines = [json.loads(x) for x in (self.second.out / 'ledger.jsonl').read_text().splitlines()]
        return got

    def test_up_to_four_reasoning_tokens_are_no_thinking_and_each_number_is_stored(self):
        for n, error in ((None, None), (0, None), (1, None), (4, None), (5, 'thinking'), (300, 'thinking')):
            for judge in TWO:
                with self.subTest(n=n, judge=judge):
                    got = self.ask(judge, reasoning=n)
                    self.assertEqual((got['error'], got['reasoning_tokens']), (error, n))
                    self.assertEqual(got['text'] is None, error is not None)
                    self.assertEqual((self.lines[-1]['event'], self.lines[-1]['reasoning_tokens']), ('settle', n))

    def test_a_thought_or_a_thinking_tag_is_thinking_whatever_the_count_says(self):
        for kinds in (dict(thought='Hm.'), dict(thought='Hm.', reasoning=1), dict(text='<think>a</think>1: ' + base.ROLES[0]),
                      dict(text='a</think>1: ' + base.ROLES[0], reasoning=0)):
            with self.subTest(kinds):
                self.assertEqual(self.ask(**kinds)['error'], 'thinking')
        self.assertIsNone(self.ask(thought='', reasoning=1)['error'])  # what Kimi was seen to send

    def test_a_count_that_is_no_number_does_not_stop_the_reading(self):
        for n in ('7', -1, True, 2.5):
            self.assertIsNone(self.ask(reasoning=n)['reasoning_tokens'])

    def test_the_limit_is_1024_in_the_request_and_in_the_reservation(self):
        for judge in TWO:
            got = self.ask(judge)
            body, x = self.sent[0][1], old.JUDGES[judge]
            self.assertEqual(body, {'model': x['model'], x['budget']: 1024, **x['body'], 'messages': body['messages']})
            self.assertEqual(len(body['messages']), 1)
            more = (1024 - old.MAX_TOKENS) * x['usd']['output'] / 1e6
            self.assertAlmostEqual(self.lines[0]['usd'], old.worst_usd(judge, got['prompt_bytes']) + more)

    def test_a_long_reply_counts_if_it_gives_a_plain_label(self):
        label = '1: ' + base.ROLES[2]
        for said in (129, 1024):
            for text, want in ((f'{RAMBLE}\n{label}', 3), (RAMBLE, None)):
                with self.subTest(said=said, want=want):
                    got = self.ask('deepseek', text=text, said=said)
                    self.assertEqual((got['error'], old.parse_role(got['text'])), (None, want))

    def test_a_reply_cut_at_1024_is_no_answer(self):
        got = self.ask('deepseek', text='1: ' + base.ROLES[2], said=1024, finish='length')
        self.assertEqual((got['text'], got['error']), (None, 'cut'))


# --- the freeze ------------------------------------------------------------------------------------------------------

class Freeze(World):
    def test_twice_the_same_bytes_and_verify_holds_for_both(self):
        self.begin()
        held = self.second.record.read_bytes(), (self.second.out / 'plan.json').read_bytes()
        self.new('freeze')
        self.assertEqual((self.second.record.read_bytes(), (self.second.out / 'plan.json').read_bytes()), held)
        self.assertEqual(held[1], (self.first.out / 'plan.json').read_bytes())
        self.assertTrue(self.new('verify-freeze')['ok'])
        self.assertTrue(self.command('verify-freeze')['ok'])
        self.first.record.write_bytes(self.first.record.read_bytes() + b' ')  # verify-freeze asks the first one too
        with self.assertRaises(SystemExit):
            self.new('verify-freeze')

    def test_the_record_says_what_changed_when_and_for_whom(self):
        self.begin()
        held = json.loads(self.second.record.read_text())
        self.assertEqual(held['first_record_sha256'], hashlib.sha256(self.first.record.read_bytes()).hexdigest())
        self.assertEqual({j: x['max_reply_tokens'] for j, x in held['judges'].items()}, dict(deepseek=1024, minimax=128, kimi=1024))
        self.assertEqual({j: x['trial'] for j, x in held['judges'].items()}, dict(deepseek='second', minimax='first', kimi='second'))
        self.assertEqual(held['thinking']['reasoning_tokens_most'], 4)
        self.assertEqual(held['first_trial']['deepseek'] | dict(sha256=0), dict(
            calls=16, parsed=14, errors={'cut': 2}, usd=held['first_trial']['deepseek']['usd'], sha256=0))
        self.assertEqual((held['first_trial']['kimi']['parsed'], held['first_trial']['kimi']['errors']), (0, {'thinking': 16}))
        self.assertEqual((held['requests_sent'], held['cloud_spend_usd'], held['bars']), (0, 0.0, old.BARS))
        for said in ('after their first trial had failed', 'before any label quality of theirs had been seen', '1024', '128'):
            self.assertIn(said, held['basis'])

    def test_the_record_holds_no_text_and_no_document(self):
        self.begin()
        text = self.second.record.read_text()
        for s in (*self.sections, base._private_row()):
            self.assertNotIn(s['doc'], text)

    def test_it_sends_nothing_and_comes_before_every_request(self):
        self.first_trial()
        net = base.Net()
        self.new('freeze', net=net)
        self.assertEqual(net.sent, [])
        self.new('admission', '--allow-cloud')
        with self.assertRaisesRegex(SystemExit, 'a run exists'):
            self.new('freeze')

    def test_it_needs_the_first_admission_closed_as_it_really_ended(self):
        self.freeze()
        self.command('admission', '--allow-cloud')
        with self.assertRaises(SystemExit):
            self.new('freeze')
        self.command('score-admission')  # all three passed: there is nothing to try again
        with self.assertRaisesRegex(SystemExit, 'did not end'):
            self.new('freeze')

    def test_the_old_trial_rows_are_pinned_and_their_prompts_are_the_new_ones(self):
        self.begin()
        path = self.first.out / 'run' / 'admission-kimi.jsonl'
        kept = path.read_text()
        path.write_text(kept.replace('"prompt_sha256": "', '"prompt_sha256": "0', 1))
        with self.assertRaisesRegex(SystemExit, 'prompt'):
            self.new('verify-freeze')
        path.write_text(kept.replace('"fp1"', '"fp2"', 1))
        with self.assertRaises(SystemExit):
            self.new('verify-freeze')

    def test_the_money_left_for_the_second_trial(self):
        self.begin()
        held, first = (json.loads(p.read_text())['budget'] for p in (self.second.record, self.first.record))
        for phase in ('admission', 'use_one', 'use_two', 'use_one_c2'):
            self.assertEqual(held[phase], {j: first[phase][j] for j in TWO})
        aside = sum(first[p]['minimax']['cap_usd'] for p in ('admission', 'use_one', 'use_two', 'use_one_c2'))
        spent = old.Ledger(self.first.out / 'ledger.jsonl', {})
        used = sum(spent.spent_in('admission', j) for j in TWO)
        self.assertGreater(used, 0)
        self.assertAlmostEqual(held['second_stop_usd'], 150 - aside - used, places=3)

    def test_the_tracked_record(self):
        held, first = (json.loads(p.read_text()) for p in (exp.Paths().record, old.Paths().record))
        self.assertEqual(held['first_record_sha256'], hashlib.sha256(old.Paths().record.read_bytes()).hexdigest())
        self.assertEqual((held['plan_sha256'], held['decision'][:5]), (first['sample']['plan_sha256'], 'D-149'))
        self.assertEqual(held['first_trial']['deepseek']['errors'], {'cut': 2})
        self.assertEqual(held['first_trial']['kimi']['errors'], {'thinking': 16})
        self.assertEqual({x['requests'] for x in held['budget']['admission'].values()}, {628})
        self.assertTrue(120 < held['budget']['second_stop_usd'] < 130)


# --- private text ----------------------------------------------------------------------------------------------------

class PrivateText(World):
    planted = base.PrivateText.planted

    def test_a_planted_row_stops_the_commands_with_no_byte_sent(self):
        self.begin()
        kept, before = self.rows, self.stored()
        for name, row in self.planted().items():
            if name == 'private':
                continue  # the file holds private rows by design
            with self.subTest(name):
                self.rows, net = [*kept, row], base.Net()
                self.write_rows()
                with self.assertRaises((old.Refused, SystemExit)):
                    self.new('admission', '--allow-cloud', net=net)
                self.assertEqual((net.sent, self.stored()), ([], before))
        self.rows = kept

    def test_the_new_client_refuses_every_forged_prompt_before_money_is_reserved(self):
        arms, net = d132.build_arms(), base.Net()
        good = old.judge_prompt('C', self.sections[1], 3, arms)
        forged = [old.judge_prompt('C', row, 0, arms) for row in self.planted().values() if 'secret' in row['doc']]
        forged += [old.judge_prompt('C', self.planted()['one private paragraph'], 0, arms),
                   good.replace(base.target(good), base.PRIVATE), good + base.PRIVATE, base.PRIVATE + good,
                   good.replace('Reply with one line', base.PRIVATE + ' Reply with one line'), base.PRIVATE]
        with exp.reading(1.0), mock.patch.object(
                urllib.request.OpenerDirector, 'open', lambda o, r, data=None, timeout=None: net.open(o, r)):
            ledger = old.Ledger(self.second.out / 'ledger.jsonl', {})
            cloud = old.Cloud(old.build_gate(self.second, arms), ledger, self.second, allow_cloud=True)
            self.assertIsInstance(cloud, exp.Cloud)
            for judge in TWO:
                for prompt in forged:
                    with self.assertRaises(old.Refused):
                        cloud.ask(judge, 'admission', prompt)
            self.assertEqual((net.sent, ledger.requests), ([], 0))
            self.assertIsNotNone(cloud.ask('kimi', 'admission', good)['text'])

    def test_an_amended_wording_with_a_private_sentence_sends_nothing(self):
        self.begin()
        self.admit_two()
        self.new('use-one', '--allow-cloud')
        self.local_round(frozen=None, status='round_2', best='C')
        self.decide('results-round-2.json', status='frozen', frozen='C2')
        before = self.stored()
        for private in (base.PRIVATE, base.PRIVATE_2, base.PRIVATE_3):
            arms, net = d132.build_arms(), base.Net()
            arms['C2'] = copy.deepcopy(arms['C'])
            arms['C2']['roles'][0]['definition'] += ' ' + private
            with mock.patch.object(d132, '_arms_for', return_value=(arms, 'C')), self.assertRaises(old.Refused):
                self.new('use-one', '--allow-cloud', net=net)
            self.assertEqual((net.sent, self.stored()), ([], before))

    def test_nothing_private_leaves_in_the_whole_of_the_second_trial(self):
        self.begin()
        net = base.Net()
        self.admit_two(net)
        self.local_round()
        self.new('use-one', '--allow-cloud', net=net)
        self.new('use-two', '--allow-cloud', net=net)
        blob = json.dumps([b for _, b, _ in net.sent])
        self.assertGreater(len(net.sent), 700)
        for word in ('Zebra', 'Hidden line', 'secret-doc', 'Secret'):
            self.assertNotIn(word, blob)

    def test_no_cloud_without_the_flag(self):
        self.begin()
        for name in ('admission', 'use-one', 'use-two'):
            with self.assertRaisesRegex(SystemExit, 'allow-cloud'):
                self.new(name)


# --- the whole of it -------------------------------------------------------------------------------------------------

class Whole(World):
    def unsteady(self, *judges):
        return base.Net(lambda judge, prompt, k: f'1: {base.ROLES[k % 8]}' if judge in judges and base.target(
            prompt) not in base.RIGHT else base.right(prompt))

    def test_a_panel_of_three_from_both_sets_of_journals_and_nothing_written_outside(self):
        self.begin()
        self.read_all(two=False)
        before, net = self.outside(), base.Net()
        got = self.admit_two(net)
        self.assertEqual((got['end'], got['judges'], got['failed']), ('a panel of three', ALL, {}))
        self.assertEqual({j for j, _, _ in net.sent}, set(TWO))
        self.assertEqual(len(net.sent), 2 * (16 + 84 * 3 + self.REPEAT * 6))
        self.new('use-one', '--allow-cloud', net=net)
        self.new('use-two', '--allow-cloud', net=net)
        self.assertEqual(len(net.sent), 2 * (16 + 84 * 3 + self.REPEAT * 6 + 9 * self.ONE + 6 * self.PAIRS))
        self.new('score-uses')
        self.assertEqual(self.outside(), before)
        res = self.results()
        self.assertEqual((res['end'], res['judges'], res['lost']), ('a panel of three', ALL, []))
        self.assertEqual((res['use_one']['sentences'], res['use_two']['pairs']), (self.ONE, self.PAIRS))
        self.assertEqual(sorted(res['use_one']['pairs']), sorted([
            'deepseek+minimax', 'deepseek+kimi', 'minimax+kimi', 'gemma+qwen',
            *(f'{j}+{r}' for j in ALL for r in d132.READERS)]))
        self.assertEqual(res['use_one']['pairs']['minimax+kimi']['alone']['C']['kappa']['C']['point'], 1.0)
        self.assertEqual(list(res['use_two']['judges']), ALL)
        self.assertEqual(set(res['replies']['one']), set(ALL))
        for said in ('after their first trial had failed', 'before any label quality of theirs had been seen', '1024', '128'):
            self.assertIn(said, res['basis'])

    def test_the_figures_are_those_that_the_first_module_gives_for_the_same_answers(self):
        self.begin()
        self.admit_two()
        self.read_all()
        self.new('score-uses')
        got = self.results()
        base.Step2.tearDownFiles(self)
        self.first_trial(fail=lambda *a: None)
        self.read_uses()
        self.command('score-uses')
        want = json.loads((self.first.out / 'results.json').read_text())
        for key in ('end', 'judges', 'lost', 'failed', 'figures', 'use_one', 'use_two', 'mv127', 'replies'):
            self.assertEqual(got[key], want[key], key)

    def test_the_finished_prompts_are_the_old_ones(self):
        self.begin()
        net = base.Net()
        self.admit_two(net)
        one, again = base.Net(), base.Net()
        self.command('use-one', '--allow-cloud', net=one)
        self.new('use-one', '--allow-cloud', net=again)

        def shas(x, judge):
            return [hashlib.sha256(p.encode()).hexdigest() for p in x.prompts(judge)]
        for judge in TWO:
            self.assertEqual(shas(net, judge), shas(self.old_net, 'minimax'))  # the same ones in the same order
            self.assertEqual(shas(again, judge), shas(one, 'minimax'))

    def test_every_end_over_the_three_judges(self):
        for bad, end, judges in (((), 'a panel of three', ALL), (('kimi',), 'a panel of two', ['deepseek', 'minimax']),
                                 (('deepseek',), 'a panel of two', ['minimax', 'kimi']),
                                 (TWO, 'one judge, reported alone', ['minimax'])):
            with self.subTest(end=end, bad=bad):
                base.Step2.tearDownFiles(self)
                self.begin()
                got = self.admit_two(self.unsteady(*bad))
                self.assertEqual((got['end'], got['judges'], got['failed']), (end, judges, {j: ['repeat check'] for j in ALL if j in bad}))
                self.read_all(two=len(bad) < 2)
                if len(bad) == 2:
                    with self.assertRaisesRegex(SystemExit, 'no judge is left'):
                        self.new('use-one', '--allow-cloud')
                self.new('score-uses')
                res = self.results()
                self.assertEqual((res['end'], res['judges']), (end, judges))
                self.assertEqual(res['use_two']['pairs'], self.PAIRS)
                if len(bad) == 2:
                    self.assertNotIn('panel', json.dumps(res).lower())

    def test_every_judge_lost_is_no_usable_panel(self):
        self.begin()
        self.admit_two()
        self.local_round()
        gone = base.Net(fail=lambda *a: base.http_error(404))
        self.command('use-one', '--allow-cloud', net=gone)
        self.new('use-one', '--allow-cloud', net=gone)
        with self.assertRaisesRegex(SystemExit, 'not finished'):
            self.new('score-uses')
        self.new('score-uses', '--close')
        self.assertEqual((self.results()['end'], self.results()['lost']), ('no usable panel', sorted(ALL)))

    def test_a_judge_lost_in_either_folder_does_not_count(self):
        self.begin()
        self.admit_two()
        self.local_round()
        gone = base.Net(fail=lambda judge, *a: base.http_error(404) if judge != 'deepseek' else None)
        self.command('use-one', '--allow-cloud', net=gone)  # MiniMax stops in the first folder
        with self.assertRaises(SystemExit):
            self.command('use-one', '--allow-cloud', '--lost', 'minimax')
        self.new('use-one', '--allow-cloud', net=gone)
        self.new('use-two', '--allow-cloud', '--lost', 'kimi')
        self.new('score-uses')
        self.assertEqual((self.results()['end'], self.results()['lost']), ('one judge, reported alone', ['kimi', 'minimax']))

    def test_one_repair_only(self):
        self.begin()
        got = self.admit_two(base.Net(fail=lambda j, p, k: reply(p, reasoning=5) if j == 'kimi' else None))
        self.assertEqual((got['end'], got['failed']), ('a panel of two', {'kimi': ['trial', 'rule check', 'repeat check']}))
        net = base.Net()
        with self.assertRaisesRegex(SystemExit, 'closed'):
            self.new('admission', '--allow-cloud', net=net)
        self.new('use-one', '--allow-cloud', net=net)
        self.assertEqual({j for j, _, _ in net.sent}, {'deepseek'})

    # --- beside MiniMax ----------------------------------------------------------------------------------------------

    def test_it_runs_while_the_first_lock_is_held_and_only_once_at_a_time(self):
        self.begin()
        with old._alone(self.first):
            self.assertEqual(self.admit_two()['end'], 'a panel of three')
            self.new('use-one', '--allow-cloud')
        net = base.Net()
        with old._alone(self.second), self.assertRaisesRegex(SystemExit, 'another run holds the lock'):
            self.new('use-one', '--allow-cloud', net=net)
        self.assertEqual(net.sent, [])

    def test_a_line_that_the_first_ledger_is_just_writing_is_left_alone(self):
        self.begin()
        path = self.first.out / 'ledger.jsonl'
        with path.open('a') as f:
            f.write('{"event": "reserve", "id": 99999, "us')
        kept = path.read_bytes()
        self.assertTrue(self.new('verify-freeze')['ok'])
        self.admit_two()
        self.assertEqual(path.read_bytes(), kept)

    def test_the_first_module_is_as_before_after_every_command_and_after_a_failure(self):
        self.begin()
        self.admit_two()
        self.read_all()
        self.new('score-uses')
        with self.assertRaises(SystemExit):
            self.new('use-one', '--allow-cloud')
        with self.assertRaises(RuntimeError), exp.reading(1.0):
            self.assertEqual((old.MAX_TOKENS, list(old.JUDGES), old.ROW_USD), (1024, TWO, 1.0))
            raise RuntimeError
        patched = {'PATHS', 'EXPECTED', 'ONE', 'PAIRS', 'REPEAT', 'DRAWS', 'MIN_ONE', 'MIN_PAIRS', '_private_inputs'}  # by the fixture
        for name, value in GLOBALS.items():
            if name not in patched and not name.startswith('__'):
                self.assertIs(vars(old)[name], value, name)
        self.assertEqual((old.MAX_TOKENS, list(old.JUDGES), old.ROW_USD), (128, ALL, 150.0))

    # --- stops, kills and limits -------------------------------------------------------------------------------------

    def test_a_kill_and_a_resume_ask_only_what_is_open(self):
        self.begin()
        whole = 2 * (16 + 84 * 3 + self.REPEAT * 6)
        first, second, third = kill_after(300), base.Net(), base.Net()
        with self.assertRaises(Kill):
            self.new('admission', '--allow-cloud', net=first)
        with self.assertRaisesRegex(SystemExit, 'not finished'):
            self.new('score-admission')
        for p in (self.second.out / 'run').glob('*.jsonl'):
            with p.open('a') as f:
                f.write('{"event": "job", "key": "rep')
        self.new('admission', '--allow-cloud', net=second)
        self.assertTrue(whole <= len(first.sent) + len(second.sent) <= whole + 3)
        self.new('admission', '--allow-cloud', net=third)
        self.assertEqual(third.sent, [])
        self.assertEqual(self.new('score-admission')['end'], 'a panel of three')

    def test_429_until_the_deadline_gives_up_one_judge_and_keeps_the_other(self):
        self.begin()
        net = base.Net()
        net.fail = lambda j, p, k: base.http_error(429, 'rate_limit_reached_error') if j == 'kimi' else None

        def sleep(seconds):  # the deadline comes once DeepSeek has finished and Kimi still waits
            if len(net.prompts('deepseek')) == 16 + 84 * 3 + self.REPEAT * 6 and old.money(
                    self.second)['tokens']['deepseek']['completion_tokens']:
                raise Kill
        with mock.patch.object(old.time, 'sleep', sleep), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(Kill):
            self.new('admission', '--allow-cloud', net=net)
        with self.assertRaisesRegex(SystemExit, 'kimi is not finished'):
            self.new('score-admission')
        got = self.new('score-admission', '--close')
        self.assertEqual((got['end'], got['judges'], got['lost'], got['failed']), ('a panel of two', ['deepseek', 'minimax'], ['kimi'], {}))
        self.assertEqual(old.Ledger(self.second.out / 'ledger.jsonl', {}).spent_in('admission', 'kimi'), 0.0)

    def test_the_stop_for_the_row_counts_what_is_set_aside(self):
        self.begin()
        held = json.loads(self.second.record.read_text())
        held['budget']['second_stop_usd'] = 0.05
        self.second.record.write_text(json.dumps(held))
        with mock.patch.object(exp, 'verify_freeze'):
            got = self.new('admission', '--allow-cloud')
        self.assertEqual(got['stopped'], dict.fromkeys(TWO, 'runaway stop'))
        self.assertLessEqual(old.Ledger(self.second.out / 'ledger.jsonl', {}).spent, 0.05)

    def test_the_money_of_both_ledgers_and_the_long_replies(self):
        self.begin()
        net = base.Net(fail=lambda j, p, k: reply(p, f'{RAMBLE}\n{base.right(p)}', said=200, reasoning=2) if j == 'deepseek' and k == 1 else None)
        self.admit_two(net)
        self.read_all()
        self.new('score-uses')
        res, held = self.results(), [old.Ledger(p.out / 'ledger.jsonl', {}).spent for p in (self.first, self.second)]
        self.assertAlmostEqual(res['money']['spent_usd'], sum(held), places=5)
        self.assertEqual([res['money']['first_ledger_usd'], res['money']['second_ledger_usd']], [round(x, 6) for x in held])
        its = res['tokens']
        self.assertEqual(set(its), set(ALL))
        self.assertEqual((its['kimi']['longer_than_128'], its['minimax']['longer_than_128']), (0, 0))
        self.assertEqual(its['deepseek']['longer_than_128'], len(set(net.prompts('deepseek'))))
        self.assertEqual((its['deepseek']['reasoning_tokens_most'], its['kimi']['reasoning_tokens_most']), (2, 0))

    # --- sealed ------------------------------------------------------------------------------------------------------

    def test_no_label_is_shown_or_stored_outside_the_journals(self):
        shown = []
        for answer in (None, lambda judge, prompt, k: f'1: {base.ROLES[0]}', lambda judge, prompt, k: f'1: {base.ROLES[k % 8]}'):
            base.Step2.tearDownFiles(self)
            self.begin()
            self.admit_two()
            self.local_round()
            before = set(self.stored())
            shown.append([self.new(name, '--allow-cloud', net=base.Net(answer)) for name in ('use-one', 'use-two')])
            new = {str(p.relative_to(self.second.out)) for p in set(self.stored()) - before}
            self.assertEqual(new, {f'run/{p}-{j}.jsonl' for p in ('one', 'two') for j in TWO} | {'use-two.json'})
            for p in self.mv127.glob('run/*'):
                p.unlink()
        self.assertTrue(shown[0] == shown[1] == shown[2])
        self.assertEqual(set(shown[0][0]), {'phase', 'stopped', 'errors', 'money', 'tokens'})
        self.assertNotIn('label', json.dumps(shown[0]))

    def test_the_score_opens_no_journal_before_the_wording_is_final(self):
        self.begin()
        self.admit_two()
        self.local_round(frozen=None, status='round_2', best='C')
        self.command('use-two', '--allow-cloud')
        self.new('use-one', '--allow-cloud')
        for more in ((), ('--close',), ('--ruling', 'round-2-not-measured')):
            before, screen = self.stored(), io.StringIO()
            with mock.patch.object(old, '_done', side_effect=AssertionError('a journal was opened')), mock.patch.object(
                    exp, 'verify_freeze'), contextlib.redirect_stdout(screen), self.assertRaisesRegex(SystemExit, 'has not ended'):
                exp.main(['score-uses', *more])
            self.assertEqual((screen.getvalue(), self.stored()), ('', before))

    def test_both_modules_must_have_read_the_same_pairs(self):
        self.begin()
        self.admit_two()
        self.read_all(two=False)
        net = base.Net()
        with self.assertRaisesRegex(SystemExit, 'use-two.json'):  # MiniMax read the wording that round 1 froze
            self.new('use-two', '--allow-cloud', '--ruling', 'round-1-not-measured', net=net)
        self.assertEqual(net.sent, [])
        self.new('use-two', '--allow-cloud')
        self.assertEqual(*((p.out / 'use-two.json').read_bytes() for p in (self.first, self.second)))

    def test_an_amended_wording_is_read_by_all_three(self):
        self.begin()
        self.admit_two()
        self.command('use-one', '--allow-cloud')
        self.local_round(frozen=None, status='round_2', best='C')
        self.command('use-two', '--allow-cloud')
        self.new('use-one', '--allow-cloud')
        self.new('use-two', '--allow-cloud')
        self.decide('results-round-2.json', status='frozen', frozen='C2')
        arms, net = d132.build_arms(), base.Net()
        arms['C2'] = copy.deepcopy(arms['C'])
        arms['C2']['roles'][0]['definition'] += ' Invented addition.'
        with mock.patch.object(d132, '_arms_for', return_value=(arms, 'C')):
            self.command('use-one', '--allow-cloud')
            self.new('use-one', '--allow-cloud', net=net)
        self.assertEqual(len(net.sent), 2 * 3 * self.ONE)
        self.new('score-uses')
        self.assertTrue(self.results()['use_one']['pairs']['minimax+kimi']['against_P']['C2']['measured'])


class Commands(unittest.TestCase):
    def test_each_has_a_condition_a_check_a_lease_and_the_right_module(self):
        its = exp.commands()
        for x in its:
            self.assertTrue(x['condition'] and x['check'])
            self.assertIn('gq run -c cpu:', x['command'])
            self.assertIn('"embed-write MV-132 ', x['command'])
            n = re.search(r'-c cpu:(\d+)', x['command'])[1]
            self.assertIn(f'OPENBLAS_NUM_THREADS={n} OMP_NUM_THREADS={n} MKL_NUM_THREADS={n}', x['command'])
        names = [(re.search(r'experiments\.(d\d+)', x['command'])[1], re.search(r'-m \S+ (\S+)', x['command'])[1]) for x in its]
        self.assertEqual(names, [('d149', 'verify-freeze'), ('d149', 'admission'), ('d149', 'score-admission'), ('d149', 'use-one'),
                                 ('d138', 'use-two'), ('d149', 'use-two'), ('d138', 'use-one'), ('d149', 'use-one'), ('d149', 'score-uses')])
        for x in its:
            self.assertEqual('timeout -s TERM' in x['command'], '--allow-cloud' in x['command'])  # a deadline for http 429


if __name__ == '__main__':
    unittest.main()
