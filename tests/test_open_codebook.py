"""MV-41 on invented phrases, planted answers and a loopback model; no request leaves this machine, no real ``gq`` is
asked, and the study's list of published categories is not opened: an invented one stands in its place."""
from collections import Counter
import contextlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
import textwrap
import unittest
from unittest import mock

import numpy as np

from experiments import move_reports as mr
from experiments import moves_inventory as mi
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import open_codebook as t
from experiments import open_labels as ol
from experiments import preregistration
from tests.test_move_reports import GLIMMER, ON_C2, status
from tests.test_zone_reader_local import FakeServer, models, running_many

REPO = Path(t.__file__).parents[1]
G = 'c0.granite-4.1-30b'
MINE = ('aaaaaaaa01', 'granted', f'llm={G}')


def the_row():
    text = (REPO/'docs/todo-09-corpus.md').read_text()
    return text[text.index('**MV-41** `[A]`'):text.index('**MV-42** `[A]`')]


def blocks():
    return [textwrap.dedent(x) for x in re.findall(r'```text\n(.*?)\n *```', the_row(), re.S)]


# --- the prompts --------------------------------------------------------------------------------------------------

class PromptTests(unittest.TestCase):
    HEADS = dict(sort='SORT', merge_a='MERGE, for a', merge_b='MERGE, for b', place_a='PLACE, for a',
                 place_b='PLACE, for b', again='PLACE AGAIN, for a (step F only)')

    def test_the_six_prompts_are_the_rows_byte_for_byte(self):
        text, at = blocks()[0], []
        for head in self.HEADS.values():
            at.append(re.search(rf'^{re.escape(head)}\n', text, re.M))
        ends = [m.start() for m in at[1:]] + [len(text) + 2]
        self.assertEqual(list(t.PROMPTS), list(self.HEADS))
        for name, m, end in zip(self.HEADS, at, ends, strict=True):
            self.assertEqual(t.PROMPTS[name], text[m.end():end].rstrip('\n'), name)

    def test_the_brief_is_the_rows_byte_for_byte(self):
        self.assertEqual(t.BRIEF, blocks()[1])

    def test_each_prompt_passes_mv40s_word_test_and_the_freeze_refuses_one_that_fails(self):
        for name, prompt in t.PROMPTS.items():
            self.assertEqual(ol.hits(re.sub(r'\{\w+\}', '', prompt)), [], name)
            with mock.patch.dict(t.PROMPTS, {name: prompt + ' Name the claim.'}), \
                    self.assertRaisesRegex(SystemExit, 'claim'):
                t.check_words()
        t.check_words()

    def test_the_lines_a_prompt_shows(self):
        groups = [dict(number=7, answers=31, shown=['greets you', 'says hello'])]
        self.assertTrue(t.sort_prompt(groups).endswith('\n\n7. [31] greets you; says hello'))
        self.assertTrue(t.merge_prompt('b', groups).endswith('\n\n7. [31] greets you; says hello'))
        kinds = [dict(name='Greeting', definition='It greets.'), dict(name='Step', definition='It gives a step.')]
        for prompt, head in ((t.place_prompt('a', kinds, ['x y', 'z']), 'KINDS'),
                             (t.place_prompt('b', kinds, ['x y', 'z']), 'FEATURES'),
                             (t.place_prompt('again', kinds, ['x y', 'z']), 'KINDS')):
            self.assertTrue(prompt.endswith(
                f'{head}\n1. Greeting: It greets.\n2. Step: It gives a step.\n\nANSWERS\n1. x y\n2. z'))

    def test_text_in_braces_inside_an_answer_is_left_alone(self):
        kinds = [dict(name='{answers}', definition='It {kinds}.')]
        self.assertIn('1. {answers}: It {kinds}.\n\nANSWERS\n1. says {kinds}',
                      t.place_prompt('a', kinds, ['says {kinds}']))


# --- step A -------------------------------------------------------------------------------------------------------

class GroupTests(unittest.TestCase):
    def test_a_phrases_wording_is_its_most_frequent_raw_answer(self):
        self.assertEqual(t.wordings(['Step-by-step  guide', 'stepbystep guide', 'Step-by-step guide', 'Greets!',
                                     'greets', 'Greets.']),
                         {'stepbystep guide': 'Step-by-step guide', 'greets': 'Greets!'})

    def test_nothing_missing_and_an_empty_form_are_no_answers(self):
        got = t.answers_of({'L': (['Greets', None, 'Nothing.'], ['nothing', '12 %', 'short words']),
                            'E': (['greets', 'asks', 'asks'], [None, 'Nothing notable', 'short'])})
        self.assertEqual([(x['arm'], x['sentence'], x['phrase']) for x in got['a']],
                         [('L', 0, 'greets'), ('E', 0, 'greets'), ('E', 1, 'asks'), ('E', 2, 'asks')])
        self.assertEqual([(x['arm'], x['sentence'], x['phrase']) for x in got['b']],
                         [('L', 2, 'short words'), ('E', 2, 'short')])

    def aris(self, **pairs):
        """A symmetric table of three seeds from its three pairs."""
        m = np.eye(3)
        for pair, value in pairs.items():
            i, j = int(pair[1]), int(pair[2])
            m[i, j] = m[j, i] = value
        return m

    def test_k_and_seed_are_chosen_by_the_rule_ties_included(self):
        low, high = self.aris(p01=.2, p02=.3, p12=.4), self.aris(p01=.5, p02=.6, p12=.9)
        self.assertEqual(t.best({30: high, 45: low})[:2], (30, 2))  # its pairs .6 and .9
        self.assertEqual(t.best({30: high, 45: high, 60: low})[:2], (45, 2))  # a tie goes to the larger k
        self.assertEqual(t.best({30: self.aris(p01=.5, p02=.5, p12=.5)})[:2], (30, 0))  # and to the lower seed
        self.assertEqual(t.best({30: high, 45: low})[2], {30: .6, 45: .3})  # the median over the pairs

    def test_a_planted_grouping_is_found_again(self):
        rng = np.random.default_rng(1)
        centres = rng.normal(size=(6, 16))
        truth = np.repeat(np.arange(6), 40)
        X = (centres[truth] + rng.normal(scale=.05, size=(240, 16))).astype(np.float32)
        got = t.grouping(mi.centre(X, np.tile([0, 1], 120)), (3, 6))
        self.assertEqual(got['k'], 6)
        self.assertEqual(mi.ari(got['labels'], truth), 1.0)
        self.assertEqual(set(got['stability']), {3, 6})

    def test_one_numbering_over_both_halves(self):
        labels = dict(a=np.array([4, 4, 0, 9, 0]), b=np.array([1, 0, 1]))
        listed = [('a', [0, 1]), ('a', [2, 4]), ('a', [3]), ('b', [0, 2]), ('b', [1])]  # by lowest row; no empty one
        order = np.random.default_rng(41000).permutation(5)
        got = t.numbered(labels)
        self.assertEqual([g['number'] for g in got], [1, 2, 3, 4, 5])
        self.assertEqual([(g['half'], g['rows']) for g in got], [listed[i] for i in order])

    def test_a_group_shows_its_twelve_most_given_phrases_then_the_nearest_then_the_alphabet(self):
        rows, phrases = list(range(7)), ['c', 'c', 'b', 'a', 'd', 'e', 'f']
        X = np.array([[9, 0], [9, 0], [1, 0], [1, 0], [-29, 0], [5, 0], [4, 0]], np.float32)  # mean 0
        self.assertEqual(t.shown(rows, phrases, X), ['c', 'a', 'b', 'f', 'e', 'd'])
        many = [f'p{i:02d}' for i in range(20)]
        self.assertEqual(t.shown(range(20), many, np.zeros((20, 2), np.float32)), many[:12])


# --- replies ------------------------------------------------------------------------------------------------------

class SortReplyTests(unittest.TestCase):
    def test_plain_and_dressed_lines(self):
        got = t.parse_sort('```\n- 1: A\n**2**: B\n"3: n"\n**4: A**\n```', [1, 2, 3, 4])
        self.assertEqual(got['half'], {1: 'a', 2: 'b', 3: None, 4: 'a'})
        self.assertTrue(got['readable'])

    def test_each_repair_is_counted_and_one_too_many_is_unreadable(self):
        numbers = list(range(1, 21))
        good = [f'{n}: A' for n in numbers]
        got = t.parse_sort('\n'.join([*good[:-1], '19: B', '20: A', '20: A', '99: A']), numbers)
        self.assertEqual([got['repairs'][k] for k in ('missing', 'doubled', 'not_shown')], [1, 1, 1])
        self.assertEqual((got['half'][20], got['half'].get(19, 'gone')), ('a', 'gone'))
        self.assertTrue(got['readable'])  # 2 of 20 is not over 0.10
        self.assertFalse(t.parse_sort('\n'.join(good[:-3]), numbers)['readable'])


class MergeReplyTests(unittest.TestCase):
    NUMBERS = list(range(1, 21))

    def parse(self, *lines, numbers=None):
        return t.parse_merge('\n'.join(lines), numbers or self.NUMBERS)

    def line(self, name='Greeting', numbers='1', test='Does it greet?', definition='It greets.'):
        return f'{name} | {definition} | {test} | {numbers}'

    def numbers(self, a, b):
        return ', '.join(map(str, range(a, b)))

    def test_a_plain_reply(self):
        got = self.parse(self.line(numbers=self.numbers(1, 12)), self.line('Step', self.numbers(12, 20)),
                         'none | - | - | 20')
        self.assertTrue(got['readable'])
        self.assertEqual([(c['name'], c['definition'], c['test'], c['groups'][0], len(c['groups']))
                          for c in got['categories']],
                         [('Greeting', 'It greets.', 'Does it greet?', 1, 11),
                          ('Step', 'It greets.', 'Does it greet?', 12, 8)])
        self.assertEqual(got['none'], [20])
        self.assertFalse(any(got['repairs'].values()))

    def test_dressing_is_dropped(self):
        got = self.parse('```', '| Name | Definition | Question | Groups |', '|---|---|---|---|',
                         f'| **Greeting** | "It greets." | Does it greet? | {self.numbers(1, 12)} |',
                         f'- Step | It steps. | Does it step? | {self.numbers(12, 21)}', 'none | - | - | -', '```')
        self.assertTrue(got['readable'])
        self.assertEqual([(c['name'], c['definition']) for c in got['categories']],
                         [('Greeting', 'It greets.'), ('Step', 'It steps.')])
        self.assertTrue(got['repairs']['dressed'])

    def test_each_repair_is_counted(self):
        got = self.parse(self.line(numbers=self.numbers(1, 12) + ', 77'),
                         self.line('Step', '3, ' + self.numbers(12, 20)), self.line('Empty', '88'), 'none | - | - | -')
        self.assertTrue(got['readable'])
        self.assertEqual({k: got['repairs'][k] for k in ('missing', 'doubled', 'not_shown', 'emptied')},
                         dict(missing=1, doubled=1, not_shown=2, emptied=1))
        self.assertIn(3, got['categories'][0]['groups'])
        self.assertNotIn(3, got['categories'][1]['groups'])  # it stays with the first that names it
        self.assertEqual((got['none'], len(got['categories'])), ([20], 2))  # the missing group goes to the last line

    def test_a_broken_rule_or_too_many_repairs_make_it_unreadable(self):
        rest = 'none | - | - | -'
        whole = self.numbers(1, 21)
        for lines in ([self.line(numbers=whole, test='Is it a greeting?'), rest],
                      [self.line(numbers=self.numbers(1, 11)), self.line('greeting', self.numbers(11, 21)), rest],
                      [self.line(f'K{i}', str(i)) for i in range(1, 21)] + [self.line('K21', '21')],
                      [self.line(numbers=self.numbers(1, 18)), rest], ['Here you are.'],
                      [self.line(numbers=whole), self.line('Step', self.numbers(1, 4)), rest]):
            with self.subTest(lines=lines[0][:40]):
                numbers = list(range(1, 22)) if len(lines) > 20 else None
                self.assertFalse(self.parse(*lines, numbers=numbers)['readable'])

    def test_a_cell_that_is_no_list_of_numbers_gives_its_line_no_group_and_breaks_no_rule(self):
        rest = 'none | - | - | -'
        for cell in ('the rest', '19 and 20', '19-20', '19; 20', '19, 20 (both small)', 'none'):
            with self.subTest(cell):
                got = self.parse(self.line(numbers=self.numbers(1, 19)), self.line('Step', cell), rest)
                self.assertTrue(got['readable'])  # 2 of 20 missing is not over 0.10
                self.assertEqual([c['name'] for c in got['categories']], ['Greeting'])
                self.assertEqual(got['none'], [19, 20])
                self.assertEqual({k: n for k, n in got['repairs'].items() if n}, dict(missing=2, no_list=1))
                got = self.parse(self.line(numbers=self.numbers(1, 18)), self.line('Step', cell), rest)
                self.assertFalse(got['readable'])  # 3 of 20 is: the row's bar on missing groups, and no other ground
        got = self.parse(self.line(numbers=self.numbers(1, 21)), self.line('Greeting', 'the rest', test='Is it?'), rest)
        self.assertTrue(got['readable'])  # the rules are tried on the categories that are left

    def test_a_last_line_that_is_no_list_of_numbers_is_ignored(self):
        for cell, missing in (('none', 0), ('19 and 20', 2)):
            with self.subTest(cell):
                got = self.parse(self.line(numbers=self.numbers(1, 21 - missing)), f'none | - | - | {cell}')
                self.assertTrue(got['readable'])
                self.assertEqual(got['none'], [19, 20][:missing])
                self.assertEqual((got['repairs']['no_list'], got['repairs']['missing']), (1, missing))

    def test_a_line_without_a_name_or_a_definition_is_passed_over_and_its_groups_are_missing(self):
        for part in (dict(name='**'), dict(definition='')):
            with self.subTest(part):
                got = self.parse(self.line(numbers=self.numbers(1, 19)), self.line(**dict(
                    dict(name='Step', numbers='19, 20'), **part)), 'none | - | - | -')
                self.assertTrue(got['readable'])
                self.assertEqual((len(got['categories']), got['none']), (1, [19, 20]))
                self.assertEqual((got['repairs']['missing'], got['repairs']['incomplete']), (2, 1))


class PlaceReplyTests(unittest.TestCase):
    def test_one_kind_for_a(self):
        reply = '1: 2\n- **2**: 0\n3: x\n4: 9\n5: 1, 2\n6: two\n7: 1\n7: 2\n8: 1\n8: 1'
        self.assertEqual(t.parse_place(reply, 9, 3, 'a'), [(2,), (), 'X', None, None, None, None, (1,), None])

    def test_up_to_three_features_for_b_and_no_x_in_place_again(self):
        self.assertEqual(t.parse_place('1: 2, 1\n2: 1,2,3\n3: 1,2,3,4\n4: X\n5: 0, 1\n6: 2, 2', 6, 4, 'b'),
                         [(2, 1), (1, 2, 3), None, 'X', None, (2,)])
        self.assertEqual(t.parse_place('1: 3, 1\n2: X\n3: 0', 3, 4, 'again'), [(3, 1), None, ()])


# --- the comparison -----------------------------------------------------------------------------------------------

def entry(number, kind, name, mean, few=False, low=None):
    return dict(number=number, kind=kind, name=name, share=dict(L=2 * mean - (mean if low is None else low),
                E=mean if low is None else low), mean_share=mean, too_few_documents=few)


class ComparisonTests(unittest.TestCase):
    ENTRIES = [dict(number=i, kind=k, name=f'N{i}', definition=f'D{i}.', test=f'Does it {i}?')
               for i, k in enumerate(('role', 'role', 'mark'), 1)]
    LISTED = [dict(number=1, kind='role', name='x', definition='X.', scheme='One'),
              dict(number=2, kind='neither', name='y', definition='Y.', scheme='One'),
              dict(number=3, kind='mark', name='z', definition='Z.', scheme='Two')]

    def test_list_1_is_the_rows_and_the_drafts(self):
        roles = [c for c in t.LIST_1 if c['kind'] == 'role']
        marks = [c for c in t.LIST_1 if c['kind'] == 'mark']
        self.assertEqual([c['name'] for c in roles], [
            'recommend', 'sequence', 'causal claim', 'illustrate', 'assumption', 'set-up', 'describe', 'method',
            'result', 'explain', 'limit', 'counter', 'conclude', 'reference'])
        self.assertEqual([c['name'] for c in marks],
                         ['hedged', 'boosted', 'cites a source', 'quantified', 'evaluative'])
        self.assertEqual([c['number'] for c in t.LIST_1], list(range(1, 20)))
        doc = (REPO/'docs/todo-09-corpus.md').read_text()
        for c in t.LIST_1:
            self.assertRegex(doc, rf'\*{re.escape(c["name"])}\*:? "{re.escape(c["test"])}"')
            self.assertRegex(c['definition'], r'^[A-Z][^?]*\.$')

    def test_the_brief_as_sent(self):
        got = t.brief(self.ENTRIES, self.LISTED, 41005)
        shown = [f'{i}. [{k}] N{i}: D{i}. Test: Does it {i}?' for i, k in ((1, 'role'), (2, 'role'), (3, 'mark'))]
        order = np.random.default_rng(41005).permutation(3)
        head = t.BRIEF.split('{entries}')[0]
        self.assertEqual(got, head + '\n'.join(shown[i] for i in order) + '\n\nLISTED\n'
                         'One\n1. [role] x: X.\n2. [role] y: Y.\nTwo\n3. [mark] z: Z.')

    def test_verdicts_are_read_whole_or_refused(self):
        good = '1 | same | 2 | alike\n- 2 | Spread | 1, 2 | a | b\n**3** | none | - | no'
        self.assertEqual(t.parse_verdicts(good, self.ENTRIES, self.LISTED, 'x'),
                         {1: ('same', (2,)), 2: ('spread', (1, 2)), 3: ('none', ())})
        for bad in ('1 | same | 2 | a\n3 | none | - | b', good + '\n1 | none | - | c', good.replace('same', 'alike'),
                    good.replace('same | 2', 'same | 1, 2'), good.replace('same | 2', 'same | 3'),
                    good.replace('same | 2', 'part | 9'), good.replace('none | -', 'none | 3'),
                    good.replace('1, 2', '-')):
            with self.subTest(bad), self.assertRaisesRegex(SystemExit, 'judge'):
                t.parse_verdicts(bad, self.ENTRIES, self.LISTED, 'judge')

    def test_the_words_of_d092(self):
        verdicts = {6: ('same', (1,)), 7: ('spread', (1, 2)), 8: ('spread', (2,)), 9: ('part', (3,)), 10: ('none', ()),
                    11: ('same', (4,)), 12: ('same', (4,)), 1: ('same', (5,))}
        got = t.fates(verdicts, range(1, 7))
        self.assertEqual(got['of'], {6: 'kept', 7: 'split', 8: 'narrowed', 9: 'merged', 10: 'dropped', 11: 'merged',
                                     12: 'merged'})  # number 1 is the loop manager's
        self.assertEqual(got['new'], [5, 6])


class FillTests(unittest.TestCase):
    def fill(self, entries, verdicts, limit=14, kind='role', prior=(), named=None):
        return t.fill(kind, limit, entries, verdicts, list(prior), named or {})

    ALL_SAME = {c['number']: ('same', (1,)) for c in t.LIST_1}

    def names(self, got):
        return [(c['name'], c['rule'], c['mark']) for c in got['goes']]

    def test_the_order_of_the_rules(self):
        verdicts = self.ALL_SAME | {1: ('none', ()), 2: ('part', (1,)), 3: ('spread', (1, 2)), 6: ('none', ()),
                                    7: ('spread', (1,)), 8: ('spread', (1, 2)), 9: ('part', (1,))}
        entries = [entry(1, 'role', 'small', .02), entry(2, 'role', 'big', .2), entry(3, 'role', 'few', .5, few=True),
                   entry(4, 'role', 'rare', .009), entry(5, 'mark', 'other half', .3), entry(6, 'role', 'at', .03)]
        prior = [dict(number=8, kind='role', rest=False, name='p8', share=dict(L=.02, E=.02), mean_share=.02,
                      line='missed')]
        got = self.fill(entries, verdicts, prior=prior)
        self.assertEqual(self.names(got), [
            ('recommend', 1, 'not found by discovery'), ('sequence', 1, 'found inside a wider entry'),
            ('causal claim', 1, 'found in part'), ('big', 2, None), ('at', 2, None),
            ('set-up', 3, 'not found by discovery'), ('describe', 3, 'found in part'), ('p8', 4, 'from prior work'),
            ('small', 5, None), ('few', 5, 'too few documents')])
        self.assertFalse(got['cut'])

    def test_more_candidates_than_places(self):
        verdicts = self.ALL_SAME | {n: ('none', ()) for n in (1, 6, 7)}
        entries = [entry(i, 'role', f'e{i}', .03 + i / 100) for i in range(1, 4)]
        got = self.fill(entries, verdicts, limit=4)
        self.assertEqual([c['name'] for c in got['goes']], ['recommend', 'e3', 'e2', 'e1'])
        self.assertEqual([c['name'] for c in got['cut']], ['set-up', 'describe'])
        self.assertIn('mean_share', got['cut'][0])

    def test_ties_go_to_the_larger_smaller_share_then_the_name(self):
        entries = [entry(1, 'role', 'c', .25, low=.125), entry(2, 'role', 'b', .25, low=.25),
                   entry(3, 'role', 'a', .25, low=.125)]
        self.assertEqual([c['name'] for c in self.fill(entries, self.ALL_SAME)['goes']], ['b', 'a', 'c'])

    def test_a_repeated_published_category_is_passed_over_and_named_with_the_one_that_took_its_place(self):
        def p(number, mean, kind='role', rest=False, line='missed'):
            return dict(number=number, kind=kind, rest=rest, name=f'p{number}', share=dict(L=mean, E=mean),
                        mean_share=mean, line=line)
        prior = [p(1, .05), p(2, .09), p(3, .04), p(4, .03), p(5, .5, 'neither'), p(6, .5, rest=True),
                 p(7, .5, line='under'), p(8, .5, 'mark'), p(9, .02)]
        named = {2: set(range(90)), 1: set(range(80, 130)), 3: {*range(70, 90), *range(200, 220)},
                 4: {*range(85, 90), *range(90, 95), *range(300, 310)}, 9: {80, 81, 82, 83, 400, 401}}
        got = self.fill([], self.ALL_SAME, prior=prior, named=named)
        # 3: 20 of its 40 with 2; 4: 5 and 5 of 20 with 1 (10) and 2 (5); 9: 4 of 6 with both, so the lower number
        self.assertEqual([c['name'] for c in got['goes']], ['p2', 'p1'])
        self.assertEqual([(c['name'], c['taken_by']) for c in got['passed_over']], [('p3', 2), ('p4', 1), ('p9', 1)])
        named[3] = {*range(0, 10), *range(90, 100), *range(200, 220)}  # half of it with two categories, not with one
        self.assertIn('p3', [c['name'] for c in self.fill([], self.ALL_SAME, prior=prior, named=named)['goes']])

    def test_marks_without_a_verdict_go_on_as_not_found(self):
        got = self.fill([], {}, limit=10, kind='mark')
        self.assertEqual(self.names(got), [(c['name'], 3, 'not found by discovery') for c in t.LIST_1[14:]])


class ReadingTests(unittest.TestCase):
    GOOD = dict(sort=True, merge_a=True, unplaced_a=.10, none_a=.30, roles=4)

    def test_every_reading_at_its_bar_in_order(self):
        self.assertEqual(t.decide(**self.GOOD), 3)
        for wrong, want in ((dict(sort=False), 1), (dict(merge_a=False), 1), (dict(unplaced_a=.1001), 1),
                            (dict(none_a=.3001), 2), (dict(roles=3), 2), (dict(unplaced_a=.2, none_a=.9, roles=0), 1)):
            self.assertEqual(t.decide(**self.GOOD | wrong), want, wrong)

    def test_the_readings_in_the_rows_words(self):
        row = the_row()
        self.assertIn(f'(1) "{t.READINGS[0]}"', row)
        self.assertIn(f'(2) "{t.READINGS[1]}"', row)
        self.assertIn(f'(3) "{t.READINGS[2]}"', row)
        self.assertIn(f'"{t.QUALIFIER}"', row)
        self.assertEqual(t.reading(3, 5, 2), 'a candidate codebook: 5 roles and 2 marks found by discovery go on')
        self.assertEqual(t.reading(3, 5, 0), 'a candidate codebook: 5 roles and 0 marks found by discovery go on, '
                                             'marks from the lists only')


class PriorListTests(unittest.TestCase):
    def test_the_list_is_read_by_its_fields_and_another_count_is_refused(self):
        rows = invented_prior()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'list.json'
            with mock.patch.object(t, 'PRIOR', dict(role=5, mark=2, neither=1)), mock.patch.object(t, 'RESTS', (5,)):
                for shape in (dict(source_sha256='x', categories=rows), rows):
                    path.write_text(json.dumps(shape))
                    got = t.prior_list(path)
                    self.assertEqual([c['number'] for c in got], list(range(1, 9)))
                    self.assertEqual([c['kind'] for c in got], ['role'] * 5 + ['mark'] * 2 + ['neither'])
                    self.assertEqual([c['number'] for c in got if c['rest']], [5])
                for bad in (rows[:-1], [r | dict(rest=False) for r in rows], [r | dict(kind='thing') for r in rows],
                            [{k: v for k, v in r.items() if k != 'scheme'} for r in rows], {}):
                    path.write_text(json.dumps(bad))
                    with self.assertRaisesRegex(SystemExit, 'list 2') as e:
                        t.prior_list(path)
                    self.assertNotIn('Prior', str(e.exception))


def invented_prior():
    kinds = ['role'] * 5 + ['mark'] * 2 + ['neither']
    return [dict(scheme='S1' if i < 4 else 'S2', name=f'Prior {i}', definition=f'Prior definition {i}.', kind=k)
            | (dict(rest=True) if i == 5 else {}) for i, k in enumerate(kinds, 1)]


# --- the stages ---------------------------------------------------------------------------------------------------

ROLES = ('greets', 'warns', 'counts', 'thanks', 'points')  # planted kinds of a
MARKS = ('short', 'loud', 'funny')  # and of b
AREAS = 3


def phrase_of(word, i, arm):
    return f'{word} the reader {"softly" if arm == "L" else "again"} {"xyzuvw"[i % 6]}'


class StageTests(unittest.TestCase):
    """The real freeze, grouping, sending, sealing and reading code on files: 120 invented sentences of 12 documents in
    three areas, a loopback model that answers by the first word of a phrase, and invented ``gq`` text."""

    KS = dict(a=(5, 8), b=(3, 5))

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out, self.source = self.root/'moves/mv41', self.root/'moves/mv40'
        self.source.mkdir(parents=True)
        self.records, self.model = self.root/'records', self.root/'model'
        self.records.mkdir()
        self.model.mkdir()
        for name in t.MODEL_FILES:
            (self.model/name).write_text(name)
        (self.source/'freeze.json').write_text('{}')
        self.prior = self.root/'prior.json'
        self.prior.write_text(json.dumps(dict(categories=invented_prior())))
        patch = lambda *a, **k: self.enterContext(mock.patch.object(*a, **k))
        patch(t, 'KS', self.KS)
        patch(t, 'SEEDS', range(4))
        patch(t, 'PRIOR', dict(role=5, mark=2, neither=1))
        patch(t, 'RESTS', (5,))
        patch(t, 'LIST_2', self.prior)
        patch(t, 'MODEL_DIR', self.model)
        patch(t, 'SOURCE', self.source)
        self.number, self.only_a = 3, False
        self.b_missing = {arm: dict.fromkeys(ol.REASONS, 0) for arm in 'LE'}
        self.n = 120
        self.answers = {arm: ([phrase_of(ROLES[i % 5], i // 5, arm) for i in range(self.n)],
                              [phrase_of(MARKS[i % 3], i // 3, arm) if i % 4 else 'nothing' for i in range(self.n)])
                        for arm in 'LE'}
        patch(t, 'annotated', side_effect=lambda root, record_root: dict(
            sentences=[dict(section=[f'd{i // 10:02d}', 's0'], position=i % 10, area=1 + (i // 10) % AREAS)
                       for i in range(self.n)], answers=self.answers, only_a=self.only_a, b_missing=self.b_missing,
            inputs=dict(freeze='x')))
        patch(t, 'embedded', side_effect=self.vectors)
        self.on_main = patch(t.ms, 'on_main', return_value=True)
        self.recorded = patch(t, 'recorded_on_main', return_value=True)
        self.enterContext(mock.patch.dict(os.environ, GQ_LEASE='aaaaaaaa01'))
        self.leases = [MINE]
        self.status = patch(mr, '_gq_status', side_effect=lambda: status(*self.leases))
        self.server = self.enterContext(FakeServer())
        patch(mt, 'BASE', self.server.base)
        self.card, self.script, self.rules = [(GLIMMER, 'ready')], [], {}
        self.server.route('GET', '/v1/models', models(G, GLIMMER))
        self.server.route('GET', '/running', lambda srv, req: running_many(*self.card, (ON_C2, 'ready'))(srv, req))
        self.server.route('POST', '/v1/chat/completions', self.answer)

    @staticmethod
    def vectors(texts):
        """A phrase's vector is its first word's axis, with a little of the whole phrase's own."""
        out, known = [], [*ROLES, *MARKS]
        for text in texts:
            first = text.split()[0]
            word = 5 * np.eye(24)[known.index(first) if first in known else 20]
            own = np.random.default_rng(sum(i * ord(c) for i, c in enumerate(text, 1))).normal(size=24)
            out.append(word + .05 * own)
        return np.array(out, np.float32)

    # the loopback model

    @staticmethod
    def kind_of(prompt):
        return next(name for name, text in t.PROMPTS.items() if prompt.startswith(text.split('\n{')[0][:400])
                    and text.split('\n')[0] == prompt.split('\n')[0] and text.split('\n')[2] == prompt.split('\n')[2])

    def reply(self, prompt):
        name = self.kind_of(prompt)
        if name in self.rules:
            return self.rules[name](prompt)
        if name == 'sort':
            return '\n'.join(f'{n}: {"A" if p.split()[0] in ROLES else "B"}' for n, p in
                             re.findall(r'^(\d+)\. \[\d+\] (.*)$', prompt, re.M))
        if name.startswith('merge'):
            words = {}
            for n, p in re.findall(r'^(\d+)\. \[\d+\] (.*)$', prompt, re.M):
                words.setdefault(p.split()[0], []).append(n)
            return '\n'.join([*(f'Kind {w} | It {w}. | Does it {w}? | {", ".join(ns)}'
                                for w, ns in sorted(words.items())), 'none | - | - | -'])
        shown, answers = prompt.split('\n\nANSWERS\n')
        kinds = {w: n for n, w in re.findall(r'^(\d+)\. Kind (\w+):', shown, re.M)}
        default = 'X' if name != 'again' else '0'
        return '\n'.join(f'{n}: {kinds.get(p.split()[0], default)}'
                         for n, p in re.findall(r'^(\d+)\. (.*)$', answers, re.M))

    def answer(self, srv, req):
        got = self.script.pop(0) if self.script else None
        if isinstance(got, int):
            return got, {}, {}
        self.card = [(req['body']['model'], 'ready')]
        content = got if got is not None else self.smoke_reply(req['body']['messages'][0]['content'])
        return 200, {'choices': [{'message': {'content': content}, 'finish_reason': 'stop'}],
                     'usage': {'prompt_tokens': 10 ** 6}}, {}

    def smoke_reply(self, prompt):
        """Invented phrases of the smoke hold a board, a screw and so on: any reply in form will do for them."""
        if prompt not in self.smoke_prompts():
            return self.reply(prompt)
        name = self.kind_of(prompt)
        groups = re.findall(r'^(\d+)\. \[\d+\]', prompt, re.M)
        if name == 'sort':
            return '\n'.join(f'{n}: A' for n in groups)
        if name.startswith('merge'):
            return f'One | It is. | Does it? | {", ".join(groups)}\nnone | - | - | -'
        return '\n'.join(f'{n}: 1' for n in range(1, 21))

    def smoke_prompts(self):
        return [p for _, p in t.smoke_prompts()]

    # helpers

    def freeze(self):
        t.freeze(self.root, self.out)
        self.confirm()

    def confirm(self, **overrides):
        (self.records/'open_codebook.json').write_text(json.dumps(dict(
            gate='open_codebook', aliases=dict(G=G), opt_in='MV-41 under D-092', confirmed_by='fixture', threshold='t',
            metric='m', confirmed_at='2026-12-13T00:00:00Z', freeze_sha256=mz.ec.sha256(self.out/'freeze.json'),
            module_sha256=mz.ec.sha256(t.__file__)) | overrides))

    def mv42(self):
        (self.records/'next.json').write_text(json.dumps(dict(
            gate='next', row='MV-42', confirmed_by='x', threshold='t', metric='m',
            confirmed_at='2026-12-13T00:00:00Z')))

    def stage(self, stage, step=None):
        return t.run(stage, step, self.root, self.out, self.records)

    def upto(self, *stages):
        self.freeze()
        for stage in ('smoke', 'groups', 'sort', 'merge', 'place', 'seal'):
            self.last = self.stage(stage)
            if stage == stages[-1]:
                return self.last

    def journal(self, event=None, arm=None):
        path = self.out/'requests-codebook.jsonl'
        rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
        return [r for r in rows if (event is None or r['event'] == event) and (arm is None or r['arm'] == arm)]

    def codebook(self):
        return json.loads((self.out/'codebook.json').read_text())

    def judge(self, verdict=lambda list_, n, kind: ('none', '-'), name=None):
        """Write every judge's reply; the verdict may differ by judge."""
        for j in (1, 2):
            for which in (1, 2):
                path = self.out/f'judge-{j}-list-{which}.txt'
                listed = path.read_text().split('\nLISTED\n')[1]
                lines = []
                for n, kind in re.findall(r'^(\d+)\. \[(role|mark)\]', listed, re.M):
                    word, entries = verdict(which, int(n), kind) if name is None else name(j, which, int(n), kind)
                    lines.append(f'{n} | {word} | {entries} | because')
                (self.out/f'judge-{j}-list-{which}.reply.txt').write_text('\n'.join(lines))

    def compared(self, **judged):
        self.mv42()
        self.stage('compare', 'judges')
        self.judge(**judged)
        self.stage('compare', 'third')
        return self.stage('compare', 'pass')

    SENDING = (('smoke', None), ('sort', None), ('merge', None), ('place', None), ('place', 'operator'),
               ('compare', 'pass'))
    EVERY = SENDING + (('groups', None), ('seal', None), ('compare', 'judges'), ('compare', 'third'), ('read', None))

    # --- refusals

    def test_the_freeze_holds_the_rule_and_sends_nothing(self):
        self.freeze()
        held = json.loads((self.out/'freeze.json').read_text())
        self.assertEqual((held['row'], held['prompts'], held['brief'], held['list_1']),
                         ('MV-41', t.PROMPTS, t.BRIEF, [dict(c) for c in t.LIST_1]))
        self.assertEqual(held['list_2']['sha256'], mz.ec.sha256(self.prior))
        self.assertEqual(held['model_files_sha256'], {n: mz.ec.sha256(self.model/n) for n in t.MODEL_FILES})
        self.assertEqual(held['mv40']['freeze_sha256'], mz.ec.sha256(self.source/'freeze.json'))
        self.assertEqual(held['mv40']['module_sha256'], mz.ec.sha256(ol.__file__))
        self.assertFalse(self.server.srv.requests)
        with self.assertRaisesRegex(SystemExit, 'exists'):
            t.freeze(self.root, self.out)

    def test_every_stage_refuses_without_the_record_on_main_the_freeze_or_this_module(self):
        self.freeze()
        record = self.records/'open_codebook.json'
        for stage in self.EVERY:
            record.unlink()
            with self.assertRaisesRegex(SystemExit, 'open_codebook'):
                self.stage(*stage)
            for wrong in (dict(opt_in='D-019'), dict(aliases=dict(G='c0.gemma-26b')), dict(freeze_sha256='x'),
                          dict(module_sha256='x'), dict(confirmed_by='')):
                self.confirm(**wrong)
                with self.subTest(stage, **wrong), self.assertRaisesRegex(SystemExit, 'refused'):
                    self.stage(*stage)
            self.confirm()
            self.on_main.side_effect = lambda path: Path(path) != record
            with self.assertRaisesRegex(SystemExit, 'not merged'):
                self.stage(*stage)
            self.on_main.side_effect = None
            with mock.patch.object(t, 'CAP', 10), self.assertRaisesRegex(SystemExit, 'rebuilt'):
                self.stage(*stage)
        self.assertFalse(self.server.srv.requests)
        self.assertFalse(self.journal())

    def test_every_stage_refuses_where_mv40s_freeze_or_module_is_not_the_one_this_freeze_pins(self):
        self.freeze()
        (self.source/'freeze.json').write_text('{"made": "again"}')
        for stage in self.EVERY:
            with self.subTest(stage), self.assertRaisesRegex(SystemExit, 'rebuilt plan differs'):
                self.stage(*stage)
        (self.out/'freeze.json').unlink()
        self.freeze()  # made anew, it takes the new one and refuses the old
        self.assertTrue(self.stage('smoke')['complete'])
        (self.source/'freeze.json').write_text('{}')
        with self.assertRaisesRegex(SystemExit, 'rebuilt plan differs'):
            self.stage('groups')

    def test_every_sending_stage_refuses_without_a_granted_lease_on_the_model(self):
        self.freeze()
        for stage in self.SENDING:
            for name in ('', ' '):
                with mock.patch.dict(os.environ, GQ_LEASE=name), self.subTest(stage), \
                        self.assertRaisesRegex(SystemExit, 'lease'):
                    self.stage(*stage)
        for leases in ([], [('aaaaaaaa01', 'queued', f'llm={G}')], [('aaaaaaaa01', 'granted', f'llm={GLIMMER}')],
                       [('bbbbbbbb02', 'granted', f'llm={G}')]):
            self.leases = leases
            for stage in self.SENDING:
                with self.subTest(stage, leases=leases), self.assertRaisesRegex(SystemExit, '^refused.*lease'):
                    self.stage(*stage)
        self.assertFalse(self.server.chats)
        self.assertFalse(self.journal())

    def test_the_client_asks_this_alias_alone(self):
        for alias in (GLIMMER, 'c0.gemma-26b', 'c2.granite-4.1-30b', G + '-split'):
            with self.assertRaises(SystemExit):
                t.CLIENT.check_alias(alias)
        self.assertEqual(t.CLIENT.check_alias(G), G)
        self.assertEqual((t.CLIENT.MAX_TOKENS, t.CLIENT.TIMEOUT), (mt.LOCAL.MAX_TOKENS, mt.LOCAL.TIMEOUT))
        self.assertEqual(ol.ALIASES, dict(L='c0.qwen3.8-27b-hq', E='c0.gemma-26b'))  # this row's client leaves MV-40's as they are

    # --- the smoke

    def test_the_smoke_is_six_requests_at_full_size_and_comes_first(self):
        prompts = dict(t.smoke_prompts())
        self.assertEqual(list(prompts), list(t.PROMPTS))
        groups = lambda p: [x.split('; ') for x in re.findall(r'^\d+\. \[\d+\] (.*)$', p, re.M)]
        for name, n in (('sort', 105), ('merge_a', 60), ('merge_b', 45)):
            self.assertEqual((len(groups(prompts[name])), {len(g) for g in groups(prompts[name])}), (n, {12}))
            self.assertEqual({len(p.split()) for g in groups(prompts[name]) for p in g}, {12})
        for name, n in (('place_a', 20), ('place_b', 20), ('again', 137)):
            kinds, answers = prompts[name].split('\n\nANSWERS\n')
            self.assertEqual((len(re.findall(r'^\d+\. ', kinds, re.M)), len(answers.splitlines())), (n, 20))
        self.freeze()
        self.stage('groups')
        with self.assertRaisesRegex(SystemExit, 'smoke'):
            self.stage('sort')
        self.assertFalse(self.server.chats)
        self.stage('smoke')
        self.stage('smoke')
        self.assertEqual([e['arm'] for e in self.journal('sent')], [f'smoke_{n}' for n in t.PROMPTS])
        body = self.server.chats[0]['body']
        self.assertEqual((body['model'], body['temperature'], body['max_tokens']), (G, 0, mt.LOCAL.MAX_TOKENS))

    def test_mv40s_attempts_under_its_earlier_freezes_are_not_counted_here(self):
        self.upto('smoke')
        self.assertEqual(t._Run(self.out, mz.ec.sha256(self.out/'freeze.json')).used(), 6)
        self.assertEqual(self.stage('groups') and self.stage('sort')['requests'], 7)

    def test_a_smoke_that_does_not_parse_or_is_lost_stops_everything(self):
        for script in (['no'], [500]):
            self.freeze()
            self.stage('groups')
            self.script = script
            for stage in ('smoke', 'smoke', 'sort'):
                with self.assertRaisesRegex(SystemExit, 'stopped.*planner'):
                    self.stage(stage)
            self.assertEqual(len(self.journal('sent')), 1)
            for path in self.out.iterdir():
                path.unlink()

    # --- groups, sort and merge

    def test_groups_hold_every_answer_once_and_find_the_planted_kinds(self):
        self.upto('groups')
        held = json.loads((self.out/'groups.json').read_text())
        self.assertEqual([(x['arm'], x['sentence']) for x in held['answers']['a']],
                         [(arm, i) for arm in 'LE' for i in range(self.n)])
        self.assertEqual(sorted(g['number'] for g in held['groups']), list(range(1, len(held['groups']) + 1)))
        by = {}
        for half in 'ab':
            for x in held['answers'][half]:
                by.setdefault((half, x['group']), set()).add(x['phrase'].split()[0])
        self.assertTrue(all(len(words) == 1 for words in by.values()))
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.stage('groups')

    def test_groups_need_mv40s_reading_three(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(t, 'SOURCE', Path(tmp)):
            for results in (None, dict(row='MV-40', freeze_sha256='d', number=2, reading='x'),
                            dict(row='MV-40', freeze_sha256='other', number=3, reading='x')):
                if results:
                    (Path(tmp)/'results.json').write_text(json.dumps(results))
                with self.subTest(results=results), self.assertRaisesRegex(SystemExit, 'refused.*MV-40'):
                    t.read_results('d')
            (Path(tmp)/'results.json').write_text(json.dumps(
                dict(row='MV-40', freeze_sha256='d', number=3, reading='x')))
            self.assertEqual(t.read_results('d')['number'], 3)

    def test_a_group_moved_to_the_other_half_keeps_its_number_and_goes_no_further(self):
        self.answers['L'][1][:] = [f'greets loudly {"xyz"[i % 3]}' if i % 3 == 0 else x
                                   for i, x in enumerate(self.answers['L'][1])]
        self.upto('sort')
        groups = json.loads((self.out/'groups.json').read_text())['groups']
        moved = [g['number'] for g in groups if g['half'] == 'b' and g['shown'][0].startswith('greets')]
        self.assertTrue(moved)
        self.assertEqual(self.last['moved']['b_to_a']['groups'], len(moved))
        self.stage('merge')
        sent = [c['body']['messages'][0]['content'] for c in self.server.chats]
        a, b = (next(p for p in sent if p.startswith(t.PROMPTS[f'merge_{h}'].split('\n\n')[0])
                     and p not in self.smoke_prompts()) for h in 'ab')
        for number in moved:
            self.assertRegex(a, rf'(?m)^{number}\. \[')
            self.assertNotRegex(b, rf'(?m)^{number}\. \[')
        self.assertEqual(len(self.journal('sent', 'sort')), 1)

    def test_the_orders_of_the_tries_and_of_the_passes_beside(self):
        self.upto('sort')
        self.script = ['no', 'no']
        got = self.stage('merge')
        listed = []
        for c in self.server.chats[7:]:
            listed.append([int(n) for n in re.findall(r'^(\d+)\. \[', c['body']['messages'][0]['content'], re.M)])
        first = listed[0]
        self.assertEqual(first, sorted(first))
        for at, seed in ((1, 41003), (2, 41004)):
            self.assertEqual(listed[at], [first[i] for i in np.random.default_rng(seed).permutation(len(first))])
        arms = [e['arm'] for e in self.journal('sent')[7:]]
        self.assertEqual(arms, ['merge_a'] * 3 + ['merge_b', 'beside_a_41001', 'beside_a_41002', 'beside_b_41001',
                                                  'beside_b_41002'])
        self.assertEqual(listed[4], [first[i] for i in np.random.default_rng(41001).permutation(len(first))])
        self.assertEqual(got['beside']['a'], [1.0, 1.0])

    def test_a_half_of_one_group_has_no_ari_and_merge_still_ends(self):
        def one_b(prompt):
            said = re.findall(r'^(\d+)\. \[\d+\] (\w+)', prompt, re.M)
            first = next(n for n, word in said if word in MARKS)
            return '\n'.join(f'{n}: {"A" if word in ROLES else "B" if n == first else "N"}' for n, word in said)
        self.rules['sort'] = one_b
        got = self.upto('merge')
        self.assertEqual((got['categories']['b'], got['beside']['b']), (1, [None, None]))
        self.assertEqual(got['beside']['a'], [1.0, 1.0])
        json.dumps(got, allow_nan=False)  # as main prints it

    def test_reading_1_when_the_merge_for_a_stays_unreadable(self):
        self.upto('sort')
        self.script = ['no'] * 3
        self.assertEqual(self.stage('merge')['readable'], dict(a=False))
        self.assertFalse(self.journal('sent', 'merge_b'))
        self.nothing_sealed(1)
        self.assertEqual(len(self.journal('sent', 'merge_a')), 3)

    def test_reading_1_when_over_a_tenth_of_the_a_answers_stay_unplaced_also_where_2_would_hold(self):
        def some(prompt):  # no line for "greets", a fifth of the answers; "fits none" for two fifths more
            answers = dict(re.findall(r'^(\d+)\. (\w+)', prompt.split('\n\nANSWERS\n')[1], re.M))
            return '\n'.join(re.sub(r': \d+$', ': 0', x) if answers[x.split(':')[0]] in ('warns', 'counts') else x
                             for x in self.placing(prompt) if answers[x.split(':')[0]] != 'greets')
        self.rules['place_a'] = some
        figures = self.upto('place')['figures']['a']
        self.assertEqual((figures['unplaced_share'], figures['fits_none_share']), (.2, .5))
        self.nothing_sealed(1)

    def nothing_sealed(self, number):
        with self.assertRaisesRegex(SystemExit, rf'refused: reading \({number}\)'):
            self.stage('seal')
        self.assertFalse((self.out/'codebook.json').exists())
        got = self.stage('read')
        self.assertEqual((got['number'], got['reading']), (number, t.READINGS[number - 1]))

    def test_reading_1_when_sort_stays_unreadable(self):
        self.upto('groups')
        self.script = ['no'] * 3
        self.assertFalse(self.stage('sort')['readable'])
        for stage in ('merge', 'place', 'seal'):
            with self.assertRaisesRegex(SystemExit, 'reading|comes first'):
                self.stage(stage)
        got = self.stage('read')
        self.assertEqual((got['number'], got['reading']), (1, t.READINGS[0]))
        self.assertEqual(len(self.journal('sent', 'sort')), 3)

    # --- placing

    def test_requests_of_twenty_in_the_phrases_order(self):
        self.upto('place')
        sent = self.journal('sent', 'place_a')
        phrases = sorted({ol.normal(x) for arm in 'LE' for x in self.answers[arm][0]})
        self.assertEqual(len(sent), -(-len(phrases) // 20))
        texts = [c['body']['messages'][0]['content'] for c in self.server.chats[6:]]  # after the smoke
        texts = [x for x in texts if self.kind_of(x) == 'place_a']
        got = [p for text in texts for p in re.findall(r'^\d+\. (.*)$', text.split('\n\nANSWERS\n')[1], re.M)]
        self.assertEqual(got, phrases)
        self.assertEqual(self.last['figures']['a']['fits_none'], 0)

    def test_a_phrase_moved_once_and_no_further(self):
        self.answers['L'][0][0] = 'loud opening words'  # a mark under a
        self.answers['L'][0][1] = 'neither of them'  # X in both halves
        self.answers['L'][1][2] = 'warns in passing'  # a role under b, where a has one
        self.answers['E'][0][3], self.answers['E'][1][3] = None, 'counts under b'  # and where a has none
        got = self.upto('place')
        self.assertEqual([len(self.journal('sent', f'moved_{h}')) for h in 'ab'], [1, 1])
        self.assertEqual((got['figures']['a']['moved'], got['figures']['a']['fits_none']), (1, 1))
        state = t.state_of(t._Run(self.out, mz.ec.sha256(self.out/'freeze.json')), t._held(self.out))
        kinds = [c['name'] for c in state.categories['a']]
        self.assertIsNone(state.role['L', 0])
        self.assertEqual(kinds[state.role['L', 2] - 1], 'Kind counts')
        self.assertIn([c['name'] for c in state.categories['b']].index('Kind loud') + 1, state.marks['L', 0])
        self.assertIsNone(state.role['L', 1])
        self.assertEqual(kinds[state.role['E', 3] - 1], 'Kind counts')
        self.assertEqual(kinds[state.role['L', 5] - 1], 'Kind greets')

    def test_only_unplaced_phrases_are_asked_again_and_after_three_tries_stay_unplaced(self):
        self.rules['place_a'] = lambda p: '\n'.join(x for x in self.placing(p) if not x.startswith('1:'))
        self.upto('place')
        sent = self.journal('sent', 'place_a')
        per_try = Counter(e['attempt'] for e in sent)
        self.assertEqual(sorted(per_try), [1, 2, 3])
        self.assertEqual(per_try[2], 1)  # the unplaced of every request of try one, together
        self.assertEqual((self.last['unplaced_phrases']['a'], self.last['figures']['a']['unplaced']), (1, 4))

    @staticmethod
    def placing(prompt):
        shown, answers = prompt.split('\n\nANSWERS\n')
        kinds = {w: n for n, w in re.findall(r'^(\d+)\. Kind (\w+):', shown, re.M)}
        return [f'{n}: {kinds.get(p.split()[0], "X")}' for n, p in re.findall(r'^(\d+)\. (.*)$', answers, re.M)]

    def test_a_stopped_pass_is_resumed_and_nothing_with_an_outcome_is_sent_again(self):
        self.upto('merge')
        before = len(self.journal('sent'))
        self.script = [None, 500]
        with self.assertRaisesRegex(SystemExit, 'waiting'):
            self.stage('place')
        self.stage('place')
        sent = [(e['arm'], e['attempt'], e['job']) for e in self.journal('sent')[before:]]
        self.assertEqual(sent.count(('place_a', 1, 1)), 2)  # the lost one only
        self.assertEqual(len(sent), len(set(sent)) + 1)
        n = len(self.journal('sent'))
        self.stage('place')
        self.assertEqual(len(self.journal('sent')), n)

    def test_a_changed_input_under_the_same_journal_is_refused(self):
        self.upto('place')
        path = self.out/'groups.json'
        path.write_text(path.read_text().replace('greets the reader softly x', 'greets the reader softly q'))
        with self.assertRaisesRegex(SystemExit, 'refused.*journal'):
            self.stage('seal')

    def test_a_reached_cap_the_stop_before_place_and_an_open_pass_give_no_reading(self):
        with mock.patch.object(t, 'CAP', 15):
            self.upto('merge')
            for _ in range(2):
                got = self.stage('place')
                self.assertFalse(got['complete'])
                self.assertIn('planner', got['stop'])
            self.assertEqual(len(self.journal('sent')), 15)
            for stage in ('seal', 'read'):
                with self.assertRaisesRegex(SystemExit, 'no reading|comes first'):
                    self.stage(stage)

    def test_place_stops_before_it_starts_if_its_first_requests_pass_the_bar(self):
        with mock.patch.object(t, 'PLACE_MAX', 3):
            self.upto('merge')
            n = len(self.journal('sent'))
            with self.assertRaisesRegex(SystemExit, 'stopped.*planner'):
                self.stage('place')
            self.assertEqual(len(self.journal('sent')), n)

    # --- the seal

    def test_the_sealed_entries(self):
        got = self.upto('seal')
        book = self.codebook()
        self.assertEqual((got['roles'], got['marks']), (5, 3))
        self.assertEqual(got['codebook_sha256'], mz.ec.sha256(self.out/'codebook.json'))
        self.assertEqual(got['list_2_sha256'], mz.ec.sha256(self.prior))
        greets = next(e for e in book['entries'] if e['name'] == 'Kind greets')
        self.assertEqual((greets['kind'], greets['share'], greets['mean_share']), ('role', dict(L=.2, E=.2), .2))
        self.assertEqual([e['number'] for e in book['entries']], list(range(1, 9)))
        short = next(e for e in book['entries'] if e['name'] == 'Kind short')
        self.assertEqual(short['share']['L'], 30 / 120)  # every b line counts below, "nothing" included
        self.assertEqual(len(greets['examples']), 5)
        self.assertEqual(len({e['section'][0] for e in greets['examples']}), 5)  # one a document
        self.assertFalse(greets['one_annotator_only'])
        self.assertEqual(len(greets['area_share']['L']), AREAS)

    def test_examples_of_both_first_then_of_one_then_too_few(self):
        docs, X = ['a', 'a', 'b', 'c', 'd'], {i: np.array([float(i), 0]) for i in range(5)}
        mean = np.zeros(2)
        self.assertEqual(t.examples({0, 1, 2, 3}, {0, 1, 2, 3, 4}, docs, X, mean), [0, 2, 3])
        self.assertEqual(t.examples({0, 2}, {0, 1, 2, 3, 4}, docs, X, mean), [0, 2, 3, 4])
        self.assertEqual(t.examples({0}, {0, 1, 2}, docs, X, mean), [])

    def test_seal_refuses_to_write_twice_and_without_list_2_on_main(self):
        self.upto('place')
        self.on_main.side_effect = lambda path: Path(path) != self.prior
        with self.assertRaisesRegex(SystemExit, 'list 2'):
            self.stage('seal')
        self.on_main.side_effect = None
        self.stage('seal')
        before = (self.out/'codebook.json').read_bytes()
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.stage('seal')
        self.assertEqual((self.out/'codebook.json').read_bytes(), before)

    def test_a_stop_between_the_codebook_and_its_seal_is_made_good_and_a_differing_codebook_is_never_replaced(self):
        self.upto('place')
        real = mt._publish

        def stopped(path, value):
            if path.name == 'seal.json':
                raise KeyboardInterrupt
            real(path, value)
        with mock.patch.object(mt, '_publish', side_effect=stopped), self.assertRaises(KeyboardInterrupt):
            self.stage('seal')
        path = self.out/'codebook.json'
        before = path.read_bytes()
        for changed in (before.replace(b'Kind greets', b'Kind meets'), before + b' '):
            path.write_bytes(changed)
            with self.assertRaisesRegex(SystemExit, 'refused: codebook.json exists and differs'):
                self.stage('seal')
            self.assertEqual(path.read_bytes(), changed)
            self.assertFalse((self.out/'seal.json').exists())
        path.write_bytes(before)
        got = self.stage('seal')
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(got['codebook_sha256'], mz.ec.sha256(path))
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.stage('seal')
        self.mv42()
        self.assertTrue(self.stage('compare', 'judges')['complete'])

    def test_a_seal_without_its_codebook_is_not_written_anew(self):
        self.upto('seal')
        (self.out/'codebook.json').unlink()
        with self.assertRaisesRegex(SystemExit, 'refused: .*exists'):
            self.stage('seal')
        self.assertFalse((self.out/'codebook.json').exists())

    def test_reading_2_seals_nothing(self):
        self.rules['place_a'] = lambda p: '\n'.join(
            re.sub(r': \d+$', ': 0', line) if i % 2 else line for i, line in enumerate(self.placing(p)))
        self.upto('place')
        with self.assertRaisesRegex(SystemExit, 'reading'):
            self.stage('seal')
        got = self.stage('read')
        self.assertEqual((got['number'], got['reading']), (2, t.READINGS[1]))
        self.assertFalse((self.out/'codebook.json').exists())
        self.assertIn('fits_none_share', got['halves']['a'])

    def test_a_failing_b_half_alone_is_not_sealed(self):
        self.answers['L'][0][0] = 'loud opening words'
        self.rules['place_b'] = lambda p: '\n'.join(re.sub(r': \d+$', ': 0', x) for x in self.placing(p))
        got = self.upto('seal')
        self.assertEqual((got['roles'], got['marks']), (5, 0))
        state = t.state_of(t._Run(self.out, mz.ec.sha256(self.out/'freeze.json')), t._held(self.out))
        self.assertFalse(state.b_kept)
        self.assertEqual(state.figures['a']['fits_none'], 1)  # the X now counts as "fits none"

    def test_reading_3_with_an_unreadable_merge_for_b_takes_the_marks_from_the_lists_only(self):
        self.upto('sort')
        self.script = [None] + ['no'] * 3
        self.assertEqual(self.stage('merge')['readable'], dict(a=True, b=False))
        self.stage('place')
        self.assertEqual((self.stage('seal')['marks'], self.codebook()['marks_sealed']), (0, False))
        self.compared()
        got = self.stage('read')
        self.assertEqual((got['number'], got['reading']), (
            3, 'a candidate codebook: 5 roles and 0 marks found by discovery go on, marks from the lists only'))
        self.assertFalse(got['marks_looked_at'])
        self.assertEqual(got['verdicts'][1], {'none': 14, 'not looked at': 5})

    def test_marks_that_were_looked_at_and_cut_off_by_the_limit_are_told_apart_from_marks_not_looked_at(self):
        with mock.patch.object(t, 'LIMITS', dict(role=14, mark=0)):
            self.upto('seal')
            self.compared()
            got = self.stage('read')
        self.assertTrue(got['reading'].endswith(', marks from the lists only'))  # the row: b gave no entry that goes on
        self.assertTrue(got['marks_looked_at'])
        self.assertNotIn('not looked at', got['verdicts'][1])
        cut = json.loads((self.out/'candidates.json').read_text())['marks']['cut']
        self.assertEqual(sum(c['source'] == 'discovery' for c in cut), 3)

    def test_for_a_only_leaves_b_out(self):
        self.only_a = True
        self.upto('seal')
        self.assertEqual(json.loads((self.out/'groups.json').read_text())['answers']['b'], [])
        self.assertFalse(self.journal('sent', 'merge_b') + self.journal('sent', 'place_b'))
        self.compared()
        got = self.stage('read')
        self.assertTrue(got['reading'].endswith('marks from the lists only'))
        goes = json.loads((self.out/'candidates.json').read_text())['marks']['goes']
        self.assertEqual([c['mark'] for c in goes], ['not found by discovery'] * 5)

    # --- the comparison

    def test_compare_waits_for_mv42s_record_and_the_seals_hashes(self):
        self.upto('seal')
        for step in ('judges', 'third', 'pass'):
            with self.assertRaisesRegex(SystemExit, 'MV-42'):
                self.stage('compare', step)
        self.mv42()
        self.on_main.side_effect = lambda path: Path(path).name != 'next.json'
        with self.assertRaisesRegex(SystemExit, 'MV-42'):
            self.stage('compare', 'judges')
        self.on_main.side_effect = None
        self.recorded.return_value = False
        with self.assertRaisesRegex(SystemExit, 'on main'):
            self.stage('compare', 'judges')
        self.recorded.return_value = True
        digest = mz.ec.sha256(self.out/'freeze.json')
        for path, first in ((self.prior, 'rebuilt'), (self.out/'codebook.json', 'codebook.json has another hash'),
                            (self.out/'groups.json', 'groups.json has another hash')):
            whole = path.read_text()
            path.write_text(whole + ' ')
            with self.subTest(path.name):
                with self.assertRaisesRegex(SystemExit, f'refused.*{first}'):
                    self.stage('compare', 'judges')
                with self.assertRaisesRegex(SystemExit, f'refused: {path.name} has another hash than the seal names'):
                    t._sealed(self.out, digest)  # the seal's own check, also where the freeze's comes before it
            path.write_text(whole)
        self.assertEqual(t._sealed(self.out, digest)[0], self.codebook())
        self.stage('compare', 'judges')

    def test_the_judges_see_names_definitions_and_tests_only(self):
        self.upto('seal')
        self.mv42()
        self.stage('compare', 'judges')
        one = (self.out/'judge-1-list-1.txt').read_text()
        two = (self.out/'judge-1-list-2.txt').read_text()
        self.assertEqual(len(re.findall(r'^\d+\. \[\w+\] .* Test: ', one, re.M)), 8)
        self.assertEqual(len(re.findall(r'^\d+\. \[\w+\] .* Test: ', two, re.M)), 8 + 19)
        self.assertRegex(two, r'(?m)^9\. \[role\] recommend: Says what')
        self.assertIn('\nLISTED\nS1\n1. [role] Prior 1: Prior definition 1.', two)
        for text in (one, two):
            self.assertNotIn('the reader softly', text)
        self.assertNotEqual(one, (self.out/'judge-2-list-1.txt').read_text())

    def test_a_third_session_settles_what_the_two_differ_on_and_no_other_answer_is_taken(self):
        self.upto('seal')
        self.mv42()
        self.stage('compare', 'judges')
        self.judge(name=lambda j, which, n, kind: ('same', '1') if (which, n, j) == (1, 4, 2) else ('none', '-'))
        self.assertEqual(self.stage('compare', 'third')['differ'], {'1': 1, '2': 0})
        text = (self.out/'third-list-1.txt').read_text()
        self.assertEqual(re.findall(r'^(\d+)\. \[role\] \w+: [^\n]*\.$', text.split('\nLISTED\n')[1], re.M), ['4'])
        self.assertNotRegex(text.lower(), 'first judge|second judge|judge-')
        with self.assertRaisesRegex(SystemExit, 'waiting'):
            self.stage('compare', 'pass')
        reply = self.out/'third-list-1.reply.txt'
        reply.write_text('4 | part | 1 | x')
        with self.assertRaisesRegex(SystemExit, 'two answers'):
            self.stage('compare', 'pass')
        reply.write_text('4 | same | 1 | x')
        self.stage('compare', 'pass')
        held = json.loads((self.out/'verdicts.json').read_text())
        self.assertEqual((held['1']['4'], held['settled_by_the_third']), (['same', [1]], {'1': 1, '2': 0}))

    def test_why_discovery_did_not_produce_it(self):
        def again(prompt):  # the 9th line shown is the first listed category: G gives it every "warns"
            out = []
            for n, p in re.findall(r'^(\d+)\. (.*)$', prompt.split('\n\nANSWERS\n')[1], re.M):
                out.append(f'{n}: ' + ('6, 1' if p.startswith('warns') else '7' if p == 'greets the reader softly x'
                                       else '0'))
            return '\n'.join(out)
        self.rules['again'] = again
        self.upto('seal')
        got = self.compared()
        self.assertTrue(got['complete'])
        self.stage('read')
        lines = json.loads((self.out/'comparison.json').read_text())['lists']['1']
        self.assertEqual(lines['1']['line'], 'in the open labels, missed by the merge')
        self.assertEqual(lines['1']['share'], dict(L=.2, E=.2))
        self.assertEqual(lines['2']['line'], 'in the open labels, under the share')  # 4 of 120 with L, none with E
        self.assertEqual(lines['3']['line'], 'not in the open labels')

    def test_step_fs_pass_stops_if_it_would_pass_what_is_left(self):
        self.upto('seal')
        used = len(self.journal('sent'))
        self.compared()
        first = {h: len(self.journal('sent', f'missed_{h}')) for h in 'ab'}
        self.assertTrue(all(first.values()))
        whole = used + sum(first.values())
        self.assertEqual(len(self.journal('sent')), whole)
        for cap in (whole, whole - 1):  # what is left holds the first requests of both halves, or lacks one
            for path in self.out.iterdir():
                path.unlink()
            with self.subTest(cap - whole), mock.patch.object(t, 'CAP', cap):
                self.upto('seal')
                if cap == whole:
                    self.assertTrue(self.compared()['complete'])
                else:
                    with self.assertRaisesRegex(SystemExit, 'stopped.*planner'):
                        self.compared()
                self.assertEqual(len(self.journal('sent')), whole if cap == whole else used)

    # --- the reading

    def test_read_gives_counts_and_no_stage_prints_a_phrase_or_a_name(self):
        self.freeze()
        seen, real, where = io.StringIO(), t.run, (self.root, self.out, self.records)
        with contextlib.redirect_stdout(seen), mock.patch.object(
                t, 'run', side_effect=lambda stage, step=None, env_file=None: real(stage, step, *where)):
            for stage in ('smoke', 'groups', 'sort', 'merge', 'place', 'seal'):
                self.assertEqual(t.main([stage]), 0)
            self.mv42()
            t.main(['compare', 'judges'])
            self.judge()
            t.main(['compare', 'third'])
            t.main(['compare', 'pass'])
            t.main(['read'])
        text = seen.getvalue() + (self.out/'results.json').read_text()
        self.assertIn('d00', re.sub(r'\b[0-9a-f]{64}\b', '', 'f' * 61 + 'd00 ["d00", "s0"]'))
        text = re.sub(r'\b[0-9a-f]{64}\b', '', text)  # a sha256 can hold 'd00' by chance; a document id cannot hide in one
        for word in ('Kind', 'the reader', *ROLES, *MARKS, 'Prior', 'd00', 'Does it'):
            self.assertNotIn(word, text)
        got = json.loads((self.out/'results.json').read_text())
        self.assertEqual((got['number'], got['reading'].split(':')[0]), (3, 'a candidate codebook'))
        self.assertEqual(got['qualifier'], t.QUALIFIER)
        goes = json.loads((self.out/'candidates.json').read_text())
        self.assertEqual([c['rule'] for c in goes['roles']['goes']], [1] * 5 + [2] * 5 + [3] * 4)
        self.assertEqual(len(goes['roles']['cut']), 5)
        self.assertLessEqual(len(goes['marks']['goes']), 10)
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.stage('read')

    def without_b(self, **gone):
        """The last sentences of an annotator lose their b-line, with their reasons."""
        for arm, its in gone.items():
            n = sum(its.values())
            a, b = self.answers[arm]
            self.answers[arm] = (a, b[:self.n - n] + [None] * n)
            self.b_missing[arm] = dict.fromkeys(ol.REASONS, 0) | its

    def test_the_share_without_a_b_line_stands_beside_every_marks_share(self):
        self.without_b(L={'no line': 10, 'empty': 2, 'another form': 1}, E={'doubled': 12})  # 13 and 12 of 120
        self.upto('seal')
        sealed = (self.out/'codebook.json').read_bytes()
        self.compared()
        got = self.stage('read')
        whole = got['b_lines_missing']
        self.assertEqual(whole['annotators']['L'], dict(
            sentences=13, by_reason={'doubled': 0, 'empty': 2, 'another form': 1, 'no line': 10}, given_an_a=120,
            share=13 / 120))
        self.assertEqual(whole['annotators']['E']['share'], .1)  # at the bar, not over it
        self.assertEqual((whole['words'], whole['over']), ('b-lines missing for over 0.10', ['L']))
        beside = dict(share=dict(L=13 / 120, E=.1), words='b-lines missing for over 0.10')
        sent, compared = (json.loads((self.out/f'{name}.json').read_text()) for name in ('candidates', 'comparison'))
        rows = [(kind == 'marks', x) for kind in ('roles', 'marks') for part in ('goes', 'cut', 'passed_over')
                for x in sent[kind][part]]
        rows += [(x['kind'] == 'mark', x) for x in compared['entries']]
        rows += [(x['kind'] == 'mark', x) for its in compared['lists'].values() for x in its.values()]
        seen = 0
        for mark, row in rows:
            if mark and row.get('mean_share') is not None:
                self.assertEqual(row['b_lines_missing'], beside)
                seen += 1
            else:
                self.assertNotIn('b_lines_missing', row)
        self.assertGreater(seen, 6)
        self.assertEqual((self.out/'codebook.json').read_bytes(), sealed)
        self.assertNotIn('b_lines_missing', sealed.decode())

    def test_the_bar_is_of_the_sentences_given_an_a(self):
        a, b = self.answers['E']
        self.answers['E'] = ([None] * 10 + a[10:], b)
        self.without_b(E={'no line': 12})  # .1 of the 120 sentences, and over .1 of the 110 with an a
        self.upto('groups')
        held = json.loads((self.out/'groups.json').read_text())
        got = t.b_lines_missing(held)
        self.assertEqual((got['annotators']['E']['share'], got['over']), (12 / 110, ['E']))
        self.assertEqual((got['annotators']['L']['share'], got['annotators']['L']['sentences']), (0, 0))

    def test_no_words_where_neither_annotator_is_over_the_bar_and_the_figure_also_without_a_comparison(self):
        self.without_b(L={'no line': 3})
        self.rules['sort'] = lambda prompt: 'no'
        self.upto('sort')
        got = self.stage('read')
        self.assertEqual((got['number'], got['b_lines_missing']['words'], got['b_lines_missing']['over']), (1, None, []))
        self.assertEqual(got['b_lines_missing']['annotators']['L']['share'], 3 / 120)

    def test_the_bar_and_its_words_are_frozen_and_the_rows(self):
        self.freeze()
        frozen = json.loads((self.out/'freeze.json').read_text())
        self.assertEqual(frozen['b_lines_missing'], dict(
            over=.1, of='the sentences the annotator gave an a', words='b-lines missing for over 0.10'))
        self.assertIn('"b-lines missing for over 0.10"', (REPO/'docs/todo-09-corpus.md').read_text())

    def test_read_refuses_before_the_comparison_ended(self):
        self.upto('seal')
        with self.assertRaisesRegex(SystemExit, 'no reading'):
            self.stage('read')

    # --- the operator's documents

    def test_the_operators_phrases_are_placed_in_the_sealed_codebook_and_change_nothing(self):
        self.upto('seal')
        with self.assertRaisesRegex(SystemExit, 'step F'):
            self.stage('place', 'operator')
        self.compared()
        before = (self.out/'codebook.json').read_bytes()
        answers = {arm: (['greets us warmly', 'loud words', None], ['short and loud', 'nothing', 'funny line'])
                   for arm in 'LE'}
        with mock.patch.object(t, 'operator_answers', return_value=dict(answers=answers, documents=2)):
            got = self.stage('place', 'operator')
        self.assertEqual(got['sentences'], 3)
        greets = next(e['number'] for e in self.codebook()['entries'] if e['name'] == 'Kind greets')
        self.assertEqual(got['entries'][str(greets)]['L'], 1)
        self.assertEqual((self.out/'codebook.json').read_bytes(), before)
        self.assertEqual(json.loads((self.out/'results-operator.json').read_text()), got)


class ModuleTests(unittest.TestCase):
    def test_the_rows_constants(self):
        self.assertEqual((t.ALIAS, t.CAP, t.PLACE_MAX, t.ATTEMPTS), (G, 1600, 1000, 3))
        self.assertEqual((t.KS, list(t.SEEDS)), (dict(a=(30, 45, 60), b=(20, 30, 45)), list(range(10))))
        self.assertEqual((t.LIMITS, t.PRIOR), (dict(role=14, mark=10), dict(role=81, mark=25, neither=22)))
        self.assertEqual(t.MODEL_DIR, Path('/home/dev/.cache/embed-write/models/bge-m3')
                         if Path.home() == Path('/home/dev') else t.MODEL_DIR)
        self.assertEqual(t.LIST_2, REPO/'docs/research/prior-schemes-r313.json')
        self.assertEqual(preregistration.DEFAULT_ROOT/f'{t.GATE}.json', ol.CODEBOOK)

    def test_mv40s_answers_are_taken_in_the_freezes_order_under_its_confirmed_freeze(self):
        jobs = [mt.Job(('d1', 's'), (0, 2), None), mt.Job(('d0', 's'), (5, 6), None)]
        plan = ol.Plan({}, jobs, None, [dict(area=2, long=False)] * 2 + [dict(area=1, long=False)])
        answers = {'L': (['x', None, 'y'], ['b'] * 3), 'E': (['z'] * 3, ['b'] * 3)}
        with mock.patch.object(ol, '_confirmed', return_value=(plan, 'digest')) as confirmed, \
                mock.patch.object(ol, '_Run'), mock.patch.object(t, 'read_results', return_value=dict(
                    reading='the open labels can be consolidated, for a only (E)', annotators={
                        arm: dict(lines_that_did_not_parse=dict(a=1, b=f'of {arm}')) for arm in 'LE'})), \
                mock.patch.object(ol, '_collected', side_effect=lambda work, name, arm, jobs: answers[arm]), \
                mock.patch.object(mz.ec, 'sha256', return_value='h'):
            got = t.annotated('root', 'records')
        self.assertEqual(confirmed.call_args.args, ('root', t.SOURCE, 'records'))
        self.assertEqual(got['sentences'], [dict(section=['d1', 's'], position=0, area=2),
                                            dict(section=['d1', 's'], position=1, area=2),
                                            dict(section=['d0', 's'], position=5, area=1)])
        self.assertEqual((got['answers'], got['only_a']), (answers, True))
        self.assertEqual(got['b_missing'], dict(L='of L', E='of E'))

    def test_the_record_pins_mv40s_new_freeze_module_and_record_and_not_the_old(self):
        record, other = (json.loads((preregistration.DEFAULT_ROOT/f'{g}.json').read_text()) for g in (t.GATE, ol.GATE))
        self.assertEqual(record['mv40'], dict(
            freeze_sha256=other['freeze_sha256'], module_sha256=mz.ec.sha256(ol.__file__),
            record_sha256=mz.ec.sha256(preregistration.DEFAULT_ROOT/f'{ol.GATE}.json')))
        earlier = [x['freeze_sha256'] for x in other['smokes_under_earlier_freezes']]
        fourth = '93438136264fda4fb5e12626143cd3159fa4e45cced926b333cd9f9c9137d4ec'  # no smoke was sent under it
        self.assertEqual(len({record['mv40']['freeze_sha256'], fourth, *earlier}), 5)  # none of the four before it
        self.assertEqual(record['reused_sha256']['open_labels.py'], record['mv40']['module_sha256'])
        self.assertEqual(len(record['freeze_made_again']), 5)
        self.assertIn('D-096', record['freeze_made_again'][3])
        self.assertIn('D-097', record['freeze_made_again'][4])

    def test_command_line(self):
        for argv, want in ((['smoke'], ('smoke', None)), (['groups'], ('groups', None)), (['place'], ('place', None)),
                           (['place', '--operator'], ('place', 'operator')), (['compare', 'pass'], ('compare', 'pass')),
                           (['read'], ('read', None))):
            with mock.patch.object(t, 'run', return_value=dict(complete=False)) as run, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(t.main(argv), 2)
            self.assertEqual(run.call_args.args, want)
        for argv in ([], ['compare'], ['compare', 'x'], ['label']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                t.main(argv)


class RecordTests(unittest.TestCase):
    def test_the_record_names_this_module_the_review_the_prompts_and_the_rule_in_the_rows_words(self):
        record = preregistration.require_confirmed(t.GATE)
        self.assertEqual(record['module_sha256'], mz.ec.sha256(t.__file__))
        for text in ('D-034', 'strong-model review', "planner's merge", 'No person confirmed it'):
            self.assertIn(text, record['confirmed_by'])
        self.assertEqual((record['row'], record['aliases'], record['prompts'], record['brief'], record['list_1']),
                         ('MV-41', dict(G=G), t.PROMPTS, t.BRIEF, [dict(c) for c in t.LIST_1]))
        self.assertIn('D-092', record['opt_in'])
        for field in ('input', 'who_makes_it', 'step_a', 'group_numbers', 'step_b', 'step_c', 'what_g_sees', 'step_d',
                      'reading_a_reply', 'step_e', 'filling', 'threshold', 'leads_to', 'operators_documents', 'limits',
                      'caps_and_card', 'order'):
            self.assertIn(record[field], the_row(), field)
        self.assertIn('one and the same', ' '.join(record['settled_after_the_review']))


if __name__ == '__main__':
    unittest.main()
