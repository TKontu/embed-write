"""The second attempt at MV-41's MERGE, on the invented phrases and the loopback model of the first attempt's tests:
that attempt is run to its reading (1) by its own module, and this one starts from the folder it leaves. No request
leaves this machine."""
from collections import Counter
import contextlib
import io
import json
import os
from pathlib import Path
import re
import unittest
from unittest import mock

import numpy as np

from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import open_codebook as oc
from experiments import open_codebook_keyed as t
from experiments import open_labels as ol
from experiments import preregistration
from tests import test_open_codebook as first
from tests.test_move_reports import GLIMMER
from tests.test_zone_reader_local import models

G1, G2, G3 = 'c0.granite-4.1-30b', 'c0.gemma-26b', 'deepseek-flash'
MAKERS = dict(G1=G1, G2=G2, G3=G3)


def kind(number, name=None, test='Does it greet?', definition='It greets.'):
    return dict(number=number, name=name or f'Kind {number}', definition=definition, test=test)


def replied(kinds, groups):
    return json.dumps(dict(kinds=list(kinds), groups=[dict(id=i, kind=k) for i, k in groups]))


class ReplyTests(unittest.TestCase):
    NUMBERS = list(range(1, 21))

    def settle(self, kinds, groups, numbers=None):
        numbers = numbers or self.NUMBERS
        return t.settled(t.parse(replied(kinds, groups), numbers), numbers)

    def test_the_schema_has_one_entry_per_group_so_a_group_in_two_kinds_cannot_be_said(self):
        whole = t.Keyed([4, 9]).schema()['json_schema']['schema']
        self.assertEqual(whole['required'], ['kinds', 'groups'])
        self.assertEqual(whole['properties']['kinds']['maxItems'], 20)
        kinds = whole['properties']['kinds']['items']
        self.assertEqual(kinds['required'], ['number', 'name', 'definition', 'test'])
        self.assertNotIn('groups', kinds['properties'])
        groups = whole['properties']['groups']
        self.assertEqual((groups['minItems'], groups['maxItems']), (2, 2))
        self.assertEqual([x['properties']['id']['const'] for x in groups['prefixItems']], [4, 9])
        for x in groups['prefixItems']:
            self.assertEqual((x['required'], x['additionalProperties']), (['id', 'kind'], False))
            self.assertEqual(x['properties']['kind'], dict(enum=list(range(21))))
        again = t.Keyed([9], [2, 5]).schema()['json_schema']['schema']
        self.assertEqual(again['required'], ['groups'])
        self.assertEqual(again['properties']['groups']['prefixItems'][0]['properties']['kind'], dict(enum=[0, 2, 5]))

    def test_a_plain_reply(self):
        got = self.settle([kind(1, ' Two\n words'), kind(2)], [(n, 1 + n % 2) for n in self.NUMBERS])
        self.assertTrue(got['readable'])
        self.assertEqual([(c['name'], c['groups']) for c in got['categories']],
                         [('Two words', self.NUMBERS[1::2]), ('Kind 2', self.NUMBERS[0::2])])
        self.assertEqual((got['none'], got['left']), ([], []))

    def test_without_the_schema_each_fault_is_counted_by_its_reason(self):
        groups = [(1, 1), (1, 1), (2, 1), (2, 2), (3, 7), (4, 'x'), (5, [1]), (6, True), (7, None), (77, 1), ('8', '1')]
        got = t.parse(replied([kind(1), kind(2)], groups), list(range(1, 10)))
        self.assertEqual(got.said, {8: 1})
        self.assertEqual(got.why, {1: 'doubled', 2: 'doubled', 9: 'not given'}
                         | dict.fromkeys((3, 4, 5, 6, 7), 'no such kind'))
        self.assertEqual(got.invented, 1)
        for text in ('', 'no', '[1]', '[' * 100000, '{"kinds": 3}', '{"kinds": [], "groups": 4}'):
            with self.subTest(text[:20]):
                got = t.parse(text, [1, 2])
                self.assertEqual((got.kinds, got.said), ({}, {}))
                self.assertTrue(t.settled(got, [1, 2])['whole'])

    def test_a_kind_that_cannot_be_told_by_its_number_or_lacks_its_words_takes_no_group(self):
        for kinds in ([kind(1), kind(2), kind(2, 'Other')], [kind(1), kind(0)], [kind(1), kind(21)],
                      [kind(1), kind(2, definition=' ')], [kind(1), kind(2, 5)], [kind(1), 'x'], [kind(1), kind(True)]):
            with self.subTest(kinds):
                got = t.parse(replied(kinds, [(1, 1), (2, 2)]), [1, 2])
                self.assertEqual((list(got.kinds), got.said, got.why), ([1], {1: 1}, {2: 'no such kind'}))
                self.assertGreater(got.unsound, 0)

    def test_the_bar_at_its_edge_with_missing_and_0_counted_alike(self):
        for groups, want in (([(n, 1) for n in range(1, 19)], True), ([(n, 1) for n in range(1, 18)], False),
                             ([(n, 1 if n > 2 else 0) for n in self.NUMBERS], True),
                             ([(n, 1 if n > 3 else 0) for n in self.NUMBERS], False),
                             ([(n, 1 if n > 1 else 0) for n in range(1, 20)], True),
                             ([(n, 1 if n > 2 else 0) for n in range(1, 20)], False)):
            got = self.settle([kind(1)], groups)
            self.assertEqual(got['readable'], want)
            self.assertEqual(got['none'], sorted(set(self.NUMBERS) - {n for n, k in groups if k}))
        got = self.settle([kind(1)], [(n, 0) for n in self.NUMBERS[:3]] + [(n, 1) for n in self.NUMBERS[4:]])
        self.assertEqual((got['repairs']['fits_none'], got['repairs']['missing'], got['left'], got['whole']),
                         (3, 1, [4], True))  # 0 alone passes the bar, so nothing is gained by asking 4 again

    def test_the_rules_on_the_kinds(self):
        numbers = list(range(1, 23))
        self.assertTrue(self.settle([kind(i) for i in range(1, 21)], [(n, min(n, 20)) for n in numbers], numbers)[
            'readable'])
        got = self.settle([kind(i) for i in range(1, 22)], [(n, min(n, 20)) for n in numbers], numbers)
        self.assertEqual((got['readable'], got['whole']), (False, True))  # 21 listed, also where one holds no group
        both = [(n, 1 + n % 2) for n in self.NUMBERS]
        for other in (kind(2, 'kind 1'), kind(2, test='Is it so?'), kind(2, test=None)):
            self.assertTrue(self.settle([kind(1), other], both)['whole'])
            got = self.settle([kind(1), other], [(n, 1) for n in self.NUMBERS])  # no group names it: it is dropped
            self.assertEqual((got['readable'], len(got['categories']), got['repairs']['emptied']), (True, 1, 1))

    def test_one_kind_for_all_and_one_kind_a_group(self):
        self.assertEqual(len(self.settle([kind(1)], [(n, 1) for n in self.NUMBERS])['categories']), 1)
        each = [(n, n) for n in self.NUMBERS]
        self.assertEqual(len(self.settle([kind(n) for n in self.NUMBERS], each)['categories']), 20)
        more = list(range(1, 37))  # what the first attempt's first try did
        self.assertFalse(self.settle([kind(n) for n in more], [(n, n) for n in more], more)['readable'])


class TriesTests(unittest.TestCase):
    def test_after_three_tries_the_bar_decides_and_answers_once_given_are_kept(self):
        groups = [dict(number=n) for n in range(1, 21)]
        for lazy, want in (({3, 4}, True), ({3, 4, 5}, False)):
            asked = []

            def answered(arm, attempt, half, some, kinds=None):
                numbers = [g['number'] for g in some]
                asked.append(sorted(numbers))
                said = [(n, 1) for n in numbers if n not in lazy and (attempt > 1 or n > 6)]
                return t.parse(replied([kind(1)] * (kinds is None), said), numbers, kinds)
            work = t.Run.__new__(t.Run)
            with self.subTest(lazy), mock.patch.object(work, 'answered', answered):
                got = work.tried('x', 'a', groups)
                self.assertEqual(got is not None, want)
                if got:
                    self.assertEqual((got['none'], len(got['categories'][0]['groups'])), ([3, 4], 18))
                self.assertEqual(asked, [list(range(1, 21)), [1, 2, 3, 4, 5, 6], sorted(lazy)])


class PromptTests(unittest.TestCase):
    def test_only_the_form_of_the_reply_is_changed(self):
        for half in 'ab':
            old, new = (x.split('\n\n') for x in (oc.PROMPTS[f'merge_{half}'], t.PROMPTS[f'merge_{half}']))
            self.assertEqual(len(old), len(new))
            self.assertEqual([i for i, (x, y) in enumerate(zip(old, new)) if x != y], [1, 2])
            self.assertEqual(old[1].replace('goes in the list "none"', 'gets the number 0'), new[1])
            self.assertTrue(new[2].startswith('Reply with one JSON object and nothing else.'))
            again = t.PROMPTS[f'merge_{half}_again'].split('\n\n')
            self.assertEqual(again[0], old[0])
        for name in ('sort', 'place_a', 'place_b', 'again'):
            self.assertEqual(t.PROMPTS[name], oc.PROMPTS[name])
        t.book.check_words()

    def test_the_prompts_stand_in_the_row(self):
        row = first.the_row()
        for half in 'ab':
            indented = lambda text: '\n'.join(f'      {x}' if x else '' for x in text.split('\n'))
            self.assertIn(indented(t.PROMPTS[f'merge_{half}'].split('\n\n')[2]), row)
            self.assertIn(indented(t.PROMPTS[f'merge_{half}_again'].split('\n\n', 1)[1]), row)

    def test_the_first_attempts_module_is_untouched(self):
        self.assertEqual(mz.ec.sha256(oc.__file__), t.FIRST_MODULE)
        self.assertEqual((oc.GATE, oc.MAKERS, oc._own.GATE), ('open_codebook', dict(G1=G1, G2=G2), 'open_codebook'))
        self.assertEqual((ol.PAID, oc._own.PAID, oc._own.CLIENTS['G1'].card_of('a2.x')), ('D', 'D', None))

    def test_a_name_gives_its_card_by_d103(self):
        self.assertEqual([t.card_of(x) for x in ('c0.x', 'c2.x', 'a2.mineru', 'qwen3.8-27b-split', 'b1.x', None)],
                         ['c0', 'c2', 'a2', None, None, None])


Fixture = type('Fixture', (first.StageTests,), {n: None for n in dir(first.StageTests) if n.startswith('test')})


class StageTests(Fixture):
    """Both attempts on files. ``keyed`` answers this attempt's MERGE by the first word of a group's first phrase."""
    def setUp(self):
        super().setUp()
        patch = lambda *a, **k: self.enterContext(mock.patch.object(*a, **k))
        self.inputs = dict(freeze='x')
        given = oc.annotated.side_effect
        oc.annotated.side_effect = lambda *a: given(*a) | dict(inputs=self.inputs)
        for arm, (a, b) in self.answers.items():
            (self.source/arm).mkdir()
            (self.source/arm/'requests-corpus.jsonl').write_text(json.dumps(dict(
                event='outcome', arm=arm, a=a, b=b, freeze_sha256='x')) + '\n')
        self.inputs |= dict(journals={arm: mz.ec.sha256(self.source/arm/'requests-corpus.jsonl')
                                      for arm in self.answers})
        self.one, self.out = self.out, self.root/'moves/mv41b'
        patch(t, 'FIRST', self.one)
        for name in ('PRIOR', 'RESTS', 'LIST_2', 'MODEL_DIR', 'SOURCE', 'KS', 'SEEDS'):
            patch(t.book, name, getattr(oc, name))
        patch(t.book._own, 'WAIT', 0)
        patch(t.book, 'recorded_on_main', return_value=True)
        patch(ol._trial, 'PROVIDERS', dict(deepseek=('127.0.0.1', self.server.base, G3, 'DEEPSEEK_API_KEY')))
        self.enterContext(mock.patch.dict(os.environ, DEEPSEEK_API_KEY='invented-key'))
        self.server.route('GET', '/v1/models', models(G1, G2, GLIMMER))
        self.leases = [('aaaaaaaa01', 'granted', f'llm={G1} llm={G2}')]
        self.bad = {}  # (model, 'merge_a' or 'merge_b', smoke or not) -> the reply it gives instead
        self.usage, self.finish = True, 'stop'

    def attempt_one(self):
        """The first attempt, to its reading (1)."""
        here, self.out = self.out, self.one
        self.old = True
        Fixture.freeze(self)
        for stage in (('smoke', 'G1'), ('groups',), ('sort',)):
            oc.run(*stage, *([None] * (2 - len(stage))), self.root, self.one, self.records)
        self.script = ['no'] * 3
        for stage in ('merge', 'read'):
            oc.run(stage, None, self.root, self.one, self.records)
        self.out, self.old = here, False
        self.before = len(self.server.chats)

    def freeze(self):
        self.attempt_one()
        self.frozen = t.freeze(self.root, self.out)
        self.confirm()

    def confirm(self, **overrides):
        gate, aliases, module = ('open_codebook', dict(G1=G1, G2=G2), oc) if self.old else (t.GATE, MAKERS, t)
        (self.records/f'{gate}.json').write_text(json.dumps(dict(
            gate=gate, aliases=aliases, opt_in='MV-41 under D-092', confirmed_by='fixture', threshold='t', metric='m',
            confirmed_at='2026-12-14T00:00:00Z', freeze_sha256=mz.ec.sha256(self.out/'freeze.json'),
            module_sha256=mz.ec.sha256(module.__file__)) | overrides))

    old = False

    def stage(self, stage, step=None):
        return t.run(stage, step, self.root, self.out, self.records)

    @staticmethod
    def kind_of(prompt):
        if '\n\nKINDS\n' in prompt and '\n\nGROUPS\n' in prompt:
            return 'merge_again'
        return 'keyed' if '"groups": [{"id"' in prompt else Fixture.kind_of(prompt)

    def keyed(self, prompt):
        groups = [(int(n), p.split()[0]) for n, p in re.findall(r'^(\d+)\. \[\d+\] (.*)$', prompt, re.M)]
        words = list(dict.fromkeys(w for _, w in groups))
        if len(words) > 20 or 'left corner' in prompt or 'kitchen floor' in prompt:
            words = ['all']
            groups = [(n, 'all') for n, _ in groups]
        return [kind(i, f'Kind {w}', f'Does it {w}?', f'It {w}.') for i, w in enumerate(words, 1)], \
            [(n, 1 + words.index(w)) for n, w in groups]

    def answer(self, srv, req):
        prompt, model = req['body']['messages'][0]['content'], req['body']['model']
        name = self.kind_of(prompt)
        if name not in ('keyed', 'merge_again') or self.script:
            return super().answer(srv, req)
        if model != G3:
            self.card = [(model, 'ready')]
        half = 'a' if 'what single sentences do' in prompt else 'b'
        smoke = any(x in prompt for x in ('left corner', 'kitchen floor', 'open box'))
        if name == 'keyed':
            kinds, groups = self.keyed(prompt)
            bad = self.bad.get((model, half, smoke))
            text = replied(kinds, groups) if bad is None else bad(kinds, groups) if callable(bad) else bad
        else:
            shown, asked = prompt.split('\n\nGROUPS\n')
            number = {w: int(n) for n, w in re.findall(r'^(\d+)\. Kind (\w+):', shown, re.M)}
            text = json.dumps(dict(groups=[dict(id=int(n), kind=number.get(w, number.get('all')))
                                           for n, w in re.findall(r'^(\d+)\. \[\d+\] (\w+)', asked, re.M)]))
        usage = dict(usage=dict(prompt_tokens=self.tokens(prompt), completion_tokens=100)) if self.usage else {}
        return 200, dict(model=model, choices=[dict(message=dict(content=text), finish_reason=self.finish)]) | usage, {}

    def chain(self, *stages):
        for stage in stages:
            self.last = self.stage(*stage.split())
        return self.last

    def ids(self, prompt):
        return [int(n) for n in re.findall(r'^(\d+)\. \[\d+\]', prompt, re.M)]

    def prompts(self):
        return [c['body']['messages'][0]['content'] for c in self.server.chats[self.before:]]

    def halves(self):
        return {h: [g['number'] for g in its] for h, its in t.Run(self.out, mz.ec.sha256(
            self.out/'freeze.json')).halves().items()}

    # --- the freeze and the first attempt

    def test_the_freeze_pins_the_first_attempt_and_changes_nothing_in_it(self):
        self.attempt_one()
        held = {p.name: mz.ec.sha256(p) for p in self.one.iterdir()}
        got = t.freeze(self.root, self.out)
        self.assertEqual(got['first_attempt']['files_sha256'], held)
        self.assertEqual({p.name: mz.ec.sha256(p) for p in self.one.iterdir()}, held)
        self.assertEqual(len(self.server.chats), self.before)
        self.assertEqual(got['reused_sha256']['open_codebook.py'], mz.ec.sha256(oc.__file__))
        self.assertEqual({k: x['alias'] for k, x in got['makers'].items()}, MAKERS)
        self.assertEqual(got['price'], t.PRICE)
        g3 = got['estimate']
        self.assertAlmostEqual(g3['cap_usd'], 1.5 * g3['usd'])
        self.assertLess(g3['cap_usd'] + t.SPENT, 18)
        with mock.patch.object(t, 'SPENT', 17.99), self.assertRaisesRegex(SystemExit, 'D-094'):
            t._build(self.root)
        for word in ('Kind', *first.ROLES, *first.MARKS, 'd00'):
            self.assertNotRegex((self.out/'freeze.json').read_text(), rf'\b{word} (the reader|\w+:)')

    def test_a_first_attempt_that_is_not_the_one_expected_is_refused(self):
        self.attempt_one()
        with mock.patch.object(t, 'FIRST_MODULE', 'x'), self.assertRaisesRegex(SystemExit, 'first attempt'):
            t.freeze(self.root, self.out)
        path = self.one/'requests-codebook.jsonl'
        path.write_text(path.read_text().replace('"place_b": true', '"place_b": false'))
        with self.assertRaisesRegex(SystemExit, 'first attempt'):
            t.freeze(self.root, self.out)

    def test_every_stage_refuses_until_the_record_stands_on_main(self):
        self.freeze()
        record = self.records/f'{t.GATE}.json'
        for stage in ('smoke G1', 'merge G1', 'smoke G3', 'place', 'place operator', 'seal', 'compare pass', 'read'):
            self.on_main.side_effect = lambda path: Path(path) != record
            with self.subTest(stage), self.assertRaisesRegex(SystemExit, 'not merged'):
                self.chain(stage)
            self.on_main.side_effect = None
            for wrong in (dict(module_sha256='x'), dict(freeze_sha256='x'), dict(aliases=dict(G1=G1))):
                self.confirm(**wrong)
                with self.assertRaisesRegex(SystemExit, 'refused'):
                    self.chain(stage)
            self.confirm()
        with (self.one/'results.json').open('a') as f:
            f.write(' ')
        with self.assertRaisesRegex(SystemExit, 'rebuilt plan differs'):
            self.chain('smoke G1')
        self.assertEqual(len(self.server.chats), self.before)

    def test_sorts_outcome_is_the_first_attempts_and_no_request_of_it_is_repeated(self):
        self.freeze()
        held = oc._held(self.one)
        digest = mz.ec.sha256(self.one/'freeze.json')
        want = oc.state_of(oc._Run(self.one, digest), held, 'sort')
        self.assertEqual(self.halves(), {h: [g['number'] for g in its] for h, its in want.halves.items()})
        self.chain('smoke G1', 'merge G1', 'place')
        self.assertFalse([e for e in self.journal() if 'sort' in e.get('arm', '')])
        self.assertEqual(self.ids(self.prompts()[2]), self.halves()['a'])
        texts = [x.split('\n\n')[-1] for x in (self.prompts()[2], self.server.chats[self.before - 3]['body'][
            'messages'][0]['content'])]
        self.assertEqual(*texts)  # the same groups and phrases as the first attempt's first try

    # --- tries

    def spoilt(self, change):
        self.bad[G1, 'a', False] = change

    def test_missing_doubled_and_wrong_groups_are_asked_again_by_their_numbers(self):
        self.freeze()
        a = self.halves()['a']
        lost, twice, wrong = a[:3]

        def change(kinds, groups):
            return replied(kinds, [(n, 19 if n == wrong else k) for n, k in groups if n != lost]
                           + [(twice, 2), (99, 1)])
        self.spoilt(change)
        got = self.chain('smoke G1', 'merge G1')
        self.assertEqual((got['readable'], got['repairs']['a']['missing']), (dict(a=True, b=True), 0))
        again = [x for x in self.prompts() if self.kind_of(x) == 'merge_again']
        self.assertEqual(len(again), 1)
        order = np.random.default_rng(41003).permutation(3)
        self.assertEqual(self.ids(again[0]), [[lost, twice, wrong][i] for i in order])
        said = self.journal('outcome', 'merge_a_G1')
        self.assertEqual([e['attempt'] for e in said], [1, 2])
        self.assertEqual(said[0]['reasons'], {'not given': 1, 'doubled': 1, 'no such kind': 1, 'no JSON': 0})
        self.assertEqual((said[0]['invented'], said[0]['asks']), (1, 'all groups'))
        self.assertEqual(said[1]['asks'], 'groups left')
        self.assertEqual(got['replies']['merge_a_G1'][0]['reasons'], said[0]['reasons'])

    def test_a_broken_reply_or_too_many_0_asks_for_all_groups_again_in_the_tries_orders(self):
        self.freeze()
        a = self.halves()['a']
        for change in (lambda kinds, groups: 'no', lambda kinds, groups: replied(kinds, [(n, 0) for n, _ in groups]),
                       lambda kinds, groups: replied([kind(i) for i in range(1, 22)], groups)):
            self.spoilt(change)
            (self.out/'requests-codebook.jsonl').unlink(missing_ok=True)
            self.before = len(self.server.chats)
            got = self.chain('smoke G1', 'merge G1')
            self.assertEqual((got['readable'], got['then']), (dict(a=False), 'G2 is smoked'))
            self.assertEqual([self.ids(x) for x in self.prompts()[2:]], [a] + [
                [a[i] for i in np.random.default_rng(seed).permutation(len(a))] for seed in (41003, 41004)])

    def test_a_killed_command_resumes_without_sending_an_answered_request_again(self):
        self.freeze()
        self.chain('smoke G1')
        real, n = t._Local.ask, []

        def killed(reader, *args):
            n.append(1)
            if len(n) == 3:
                raise KeyboardInterrupt
            return real(reader, *args)
        with mock.patch.object(t._Local, 'ask', killed), self.assertRaises(KeyboardInterrupt):
            self.chain('merge G1')
        self.chain('merge G1')
        sent = Counter((e['arm'], e['attempt']) for e in self.journal('sent'))
        self.assertEqual(sorted(sent.values()), [1] * 7 + [2])
        total = len(self.server.chats)
        self.chain('merge G1')
        self.assertEqual(len(self.server.chats), total)

    # --- the makers in their order

    def test_the_first_maker_does_the_whole_row_and_no_other_is_asked(self):
        self.freeze()
        with self.assertRaisesRegex(SystemExit, 'refused.*G1 is smoked'):
            self.chain('merge G1')
        got = self.chain('smoke G1')
        self.assertEqual((got['is_in'], got['then']), (True, 'G1 merges'))
        for stage in ('smoke G2', 'smoke G3', 'merge G2', 'merge G3', 'place'):
            with self.subTest(stage), self.assertRaisesRegex(SystemExit, 'refused.*G1 merges'):
                self.chain(stage)
        got = self.chain('merge G1')
        self.assertEqual((got['then'], got['beside']), ('G1 places', dict(a=[1.0, 1.0], b=[1.0, 1.0])))
        for stage in ('smoke G2', 'smoke G3', 'merge G2', 'merge G3'):
            with self.subTest(stage), self.assertRaisesRegex(SystemExit, 'refused.*G1 places'):
                self.chain(stage)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            t.main(['smoke', 'G4'])
        self.assertEqual({e['maker'] for e in self.journal('sent')}, {'G1'})

    def test_the_second_and_third_follow_in_order_and_then_it_stops(self):
        self.freeze()
        self.bad = {(G1, 'a', False): 'no', (G2, 'a', True): 'no', (G3, 'a', False): 'no'}
        self.assertEqual(self.chain('smoke G1', 'merge G1')['then'], 'G2 is smoked')
        with self.assertRaisesRegex(SystemExit, 'refused.*G2 is smoked'):
            self.chain('smoke G3')
        for stage in ('seal', 'read'):  # no reading while a maker is untried
            with self.assertRaisesRegex(SystemExit, 'refused'):
                self.chain(stage)
        got = self.chain('smoke G2')
        self.assertEqual((got['is_in'], got['then']), (False, 'G3 is smoked'))
        with self.assertRaisesRegex(SystemExit, 'refused'):
            self.chain('merge G2')
        self.assertEqual(self.chain('smoke G3')['then'], 'G3 merges')
        self.assertEqual(self.chain('merge G3')['then'], 'the planner decides')
        total = len(self.server.chats)
        for stage in ('place', 'seal'):
            with self.assertRaisesRegex(SystemExit, 'refused'):
                self.chain(stage)
        got = self.chain('read')
        self.assertEqual((got['number'], got['reading'], got['leads_to']), (1, oc.READINGS[0], 'the planner decides'))
        self.assertEqual(got['made_by_model'], dict(SORT=G1, MERGE=None, PLACE=G1))
        self.assertIn('second attempt', got['qualifier'])
        self.assertEqual(len(self.server.chats), total)

    def test_each_outcome_leads_where_the_freeze_says(self):
        self.freeze()
        self.assertEqual(self.frozen['what_follows'], t.outcomes())
        self.assertEqual(t.outcomes()['G2'], {
            'not in': 'G3 is smoked', 'in': 'G2 merges', 'its merge for a unreadable': 'G3 is smoked',
            'its merge for a readable': 'G2 merges b, G1 places'})
        self.assertEqual(t.outcomes()['G3']['not in'], oc.PLANNER)

    def whole(self, maker):
        self.chain('place', 'seal')
        self.mv42()
        self.chain('compare judges')
        self.judge()
        self.chain('compare third', 'compare pass')
        got = self.chain('read')
        self.assertEqual((got['number'], got['made_by_model']), (3, dict(SORT=G1, MERGE=MAKERS[maker], PLACE=G1)))
        self.assertEqual(self.codebook()['made_by_model'], got['made_by_model'])
        self.assertEqual(self.codebook()['made_by'], got['qualifier'])
        self.assertIn('second attempt', got['qualifier'])
        by = {e['arm']: e['maker'] for e in self.journal('sent')}
        self.assertEqual({by[arm] for arm in by if arm.split('_')[0] in ('place', 'moved', 'missed')}, {'G1'})
        self.assertEqual({by[arm] for arm in by if arm.startswith(('merge_b', 'beside'))}, {maker})
        text = json.dumps({k: x for k, x in got.items() if k != 'qualifier'})
        for word in ('Kind', 'the reader', *first.ROLES, *first.MARKS, 'Prior', 'Does it'):
            self.assertNotRegex(text, rf'\b{word}\b')
        return got

    def test_reading_3_by_the_first_maker(self):
        self.freeze()
        self.chain('smoke G1', 'merge G1')
        self.assertIn('made by a local language model from', self.whole('G1')['qualifier'])

    def test_reading_3_by_the_second_maker(self):
        self.freeze()
        self.bad = {(G1, 'a', True): 'no'}
        self.assertEqual(self.chain('smoke G1')['then'], 'G2 is smoked')
        self.chain('smoke G2', 'merge G2')
        self.assertIn('made by two local language models', self.whole('G2')['qualifier'])

    def test_reading_3_by_the_third_maker_without_lease_or_card_of_its_own(self):
        self.freeze()
        self.bad = {(G1, 'a', True): 'no', (G2, 'a', False): 'no'}
        self.chain('smoke G1', 'smoke G2', 'merge G2')
        with mock.patch.dict(os.environ):
            del os.environ['GQ_LEASE']
            self.card = [('both-cards', 'ready')]
            got = self.chain('smoke G3')
            self.assertEqual(got['cap_usd'], self.frozen['estimate']['cap_usd'])
            self.assertGreater(self.chain('merge G3')['cost_usd'], got['cost_usd'])
        bodies = [c['body'] for c in self.server.chats if c['body']['model'] == G3]
        self.assertEqual((bodies[0]['thinking'], bodies[0]['response_format'], bodies[0]['max_tokens']),
                         (dict(type='disabled'), dict(type='json_object'), 4096))
        self.card = []
        self.assertIn('also wrote part of the phrases and judges in MV-42', self.whole('G3')['qualifier'])

    def test_all_groups_in_one_kind_is_reading_2(self):
        self.freeze()
        self.spoilt(lambda kinds, groups: replied(kinds[:1], [(n, 1) for n, _ in groups]))
        self.assertEqual(self.chain('smoke G1', 'merge G1')['categories']['a'], 1)
        self.chain('place')
        with self.assertRaisesRegex(SystemExit, r'reading \(2\)'):
            self.chain('seal')
        self.assertEqual(self.chain('read')['number'], 2)

    def test_an_unreadable_merge_for_b_goes_to_no_other_maker(self):
        self.freeze()
        self.bad = {(G1, 'b', False): 'no', (G1, 'b', True): 'no'}
        self.assertTrue(self.chain('smoke G1')['is_in'])
        got = self.chain('merge G1')
        self.assertEqual((got['readable'], got['then']), (dict(a=True, b=False), 'G1 places'))
        self.assertFalse(self.chain('place')['marks_can_be_sealed'])

    def test_a_smoke_not_taken_whole_or_a_small_context_keeps_a_maker_out(self):
        self.freeze()
        with mock.patch.object(self, 'tokens', lambda prompt: 16384 - 4095):
            self.assertFalse(self.chain('smoke G1')['is_in'])
        self.context[G2] = 16383
        n = len(self.server.chats)
        got = self.chain('smoke G2')
        self.assertEqual((got['is_in'], got['then'], len(self.server.chats)), (False, 'G3 is smoked', n))

    # --- the third maker's bounds

    def to_g3(self):
        self.freeze()
        self.bad = {(G1, 'a', True): 'no', (G2, 'a', True): 'no'}
        self.chain('smoke G1', 'smoke G2')
        return len(self.server.chats)

    def test_g3_is_refused_without_the_key(self):
        n = self.to_g3()
        with mock.patch.dict(os.environ, DEEPSEEK_API_KEY=''), self.assertRaisesRegex(SystemExit, 'credential'):
            self.chain('smoke G3')
        self.assertEqual(len(self.server.chats), n)

    def test_g3_stops_before_a_request_that_could_pass_its_cap(self):
        n = self.to_g3()
        with mock.patch.object(t.Run, 'cap', lambda work: .0001):
            got = self.chain('smoke G3')
        self.assertEqual((got['complete'], len(self.server.chats)), (False, n))
        self.usage = False  # replies without tokens stay at their worst
        self.chain('smoke G3')
        said = self.journal('outcome', 'smoke_G3_merge_a')[0]
        worst = self.journal('sent', 'smoke_G3_merge_a')[0]['worst']
        self.assertEqual((said['charged'], worst[1]), (worst, 4096))

    def test_g3s_cost_counts_failed_tries(self):
        self.to_g3()
        self.bad[G3, 'a', True] = 'no'
        got = self.chain('smoke G3')
        said = [e for e in self.journal('outcome') if e['maker'] == 'G3']
        self.assertEqual(len(said), 4)
        want = sum(e['prompt_tokens'] * .3 + 100 * 1.2 for e in said) / 1e6
        self.assertAlmostEqual(got['cost_usd'], want)

    def test_g3_sees_only_phrases_of_mv40s_corpus_journals(self):
        self.attempt_one()
        path = self.one/'groups.json'
        held = json.loads(path.read_text())
        held['groups'][0]['shown'][0] = 'greets a person of the house'
        path.write_text(json.dumps(held))
        self.attempt_one = lambda: None  # the folder as it is now
        with mock.patch.object(t.Run, 'halves', lambda work: dict(a=held['groups'][:3], b=held['groups'][3:])):
            n = self.to_g3()
            with self.assertRaisesRegex(SystemExit, 'refused.*corpus') as e:
                self.chain('smoke G3')
        self.assertNotIn('house', str(e.exception))
        self.assertEqual(len(self.server.chats), n)

    def test_g3_is_refused_where_mv40s_journals_are_not_the_ones_grouped(self):
        n = self.to_g3()
        with (self.source/'D/requests-corpus.jsonl').open('a') as f:
            f.write('\n')
        with self.assertRaisesRegex(SystemExit, 'refused.*journal'):
            self.chain('smoke G3')
        self.assertEqual(len(self.server.chats), n)

    # --- card, lease, length

    def test_a_model_on_a2_stops_nothing_and_one_on_c0_does(self):
        self.freeze()
        mine = self.leases[0]
        for card, leases in (([('both-cards', 'ready')], []), ([(G1, 'starting')], []),
                             ([(GLIMMER, 'ready')], [('bbbbbbbb02', 'granted', f'llm={GLIMMER}')])):
            self.card, self.leases = card, [mine, *leases]
            with self.subTest(card=card), self.assertRaisesRegex(SystemExit, '^waiting'):
                self.chain('smoke G1')
        self.assertEqual(len(self.server.chats), self.before)
        self.card, self.leases = [('a2.mineru', 'ready')], [mine, ('bbbbbbbb02', 'granted', 'llm=a2.mineru')]
        self.assertTrue(self.chain('smoke G1')['is_in'])
        self.leases = []
        with self.assertRaisesRegex(SystemExit, 'refused.*lease'):
            self.chain('merge G1')

    def test_no_prompt_passes_the_bound_also_one_that_asks_again_for_every_group(self):
        its = t.book.smoke_inputs()
        kinds = {n: kind(n, 'three long words', definition=' '.join(['word'] * 25)) for n in range(1, 21)}
        for half in 'ab':
            groups = its[f'merge_{half}']
            for text, shown in (t.whole_prompt(half, groups), t.again_prompt(half, groups, kinds)):
                self.assertLessEqual(len(text), 40000)
                self.assertGreater(len(text), 30000)
                self.assertTrue(1 <= shown <= 12)
        self.assertLess(40000 / 3.3 + 4096, 16384)

    def test_the_command_line_prints_no_phrase(self):
        self.freeze()
        seen, real = io.StringIO(), t.run
        with contextlib.redirect_stdout(seen), mock.patch.object(
                t, 'run', side_effect=lambda stage, step=None, env_file=None: real(stage, step, self.root, self.out,
                                                                                  self.records)):
            for argv in (['smoke', 'G1'], ['merge', 'G1'], ['place'], ['seal']):
                self.assertEqual(t.main(argv), 0)
        for word in ('Kind', 'the reader', *first.ROLES, *first.MARKS, 'Does it'):
            self.assertNotIn(word, seen.getvalue())
        for argv in (['sort'], ['groups'], ['merge'], ['smoke']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                t.main(argv)


class RecordTests(unittest.TestCase):
    def test_the_record_names_this_module_the_review_and_the_rule_in_the_rows_words(self):
        record = preregistration.require_confirmed(t.GATE)
        self.assertEqual(record['module_sha256'], mz.ec.sha256(t.__file__))
        for text in ('D-034', 'strong-model review', "planner's merge", 'No person confirmed it'):
            self.assertIn(text, record['confirmed_by'])
        self.assertEqual((record['row'], record['aliases'], record['prompts'], record['what_follows'], record['price']),
                         ('MV-41', MAKERS, t.PROMPTS, t.outcomes(), t.PRICE))
        self.assertIn('D-092', record['opt_in'])
        for field, text in record['rule'].items():
            self.assertIn(text, first.the_row(), field)
        self.assertEqual(record['first_attempt']['module_sha256'], t.FIRST_MODULE)
        self.assertEqual(t.OUT.name, 'mv41b-r313')


if __name__ == '__main__':
    unittest.main()
