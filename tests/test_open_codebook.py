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
G, G2 = 'c0.granite-4.1-30b', 'c0.gemma-26b'
MINE = ('aaaaaaaa01', 'granted', f'llm={G}')
ALIAS = dict(L='c0.qwen3.8-27b-hq', D='deepseek-flash', E='c0.gemma-26b')


def readers(**parts):
    return [dict(reader=x, alias=ALIAS[x], parts=list(its)) for x, its in parts.items()]


def the_row():
    text = (REPO/'docs/todo-09-corpus.md').read_text()
    return text[text.index('**MV-41** `[A]`'):text.index('**MV-42** `[A]`')]


def blocks():
    return [textwrap.dedent(x) for x in re.findall(r'```text\n(.*?)\n *```', the_row(), re.S)]


# --- the prompts --------------------------------------------------------------------------------------------------

class PromptTests(unittest.TestCase):
    HEADS = dict(sort='SORT', merge_a='MERGE, for a', merge_b='MERGE, for b', place_a='PLACE, for a',
                 place_b='PLACE, for b', again='PLACE AGAIN, for a (step F only)')

    def cut(self, text, heads):
        """{prompt: the part of a block of the row under its capital line}."""
        at = [re.search(rf'^{re.escape(head)}\n', text, re.M) for head in heads.values()]
        ends = [m.start() for m in at[1:]] + [len(text) + 2]
        return {name: text[m.end():end].rstrip('\n') for name, m, end in zip(heads, at, ends, strict=True)}

    def test_the_six_prompts_are_the_rows_with_the_named_passages_replaced(self):
        old = self.cut(blocks()[0], self.HEADS)
        new = self.cut(blocks()[2], self.HEADS | dict(again='PLACE AGAIN, for a'))
        self.assertEqual(list(t.PROMPTS), list(self.HEADS))
        for name, text in old.items():
            if name.startswith('merge'):
                self.assertEqual(text.count('goes on the last line'), 1)
                text = text.replace('goes on the last line', 'goes in the list "none"')
            paragraphs = text.split('\n\n')
            at, = (i for i, x in enumerate(paragraphs) if x.startswith('Reply with one line per'))
            if name.startswith('merge'):
                self.assertIn('\nThe last line is: ', paragraphs[at])
            paragraphs[at] = new[name]
            self.assertEqual(t.PROMPTS[name], '\n\n'.join(paragraphs), name)

    def test_the_brief_is_the_rows_byte_for_byte(self):
        self.assertEqual(t.BRIEF, blocks()[1])

    def test_each_prompt_passes_mv40s_word_test_and_the_freeze_refuses_one_that_fails(self):
        for name, prompt in t.PROMPTS.items():
            self.assertEqual(ol.hits(re.sub(r'\{\w+\}', '', prompt)), [], name)
            with mock.patch.dict(t.PROMPTS, {name: prompt + ' Name the claim.'}), \
                    self.assertRaisesRegex(SystemExit, 'claim'):
                t.check_words()
        t.check_words()

    def test_no_full_size_prompt_passes_the_bound(self):
        self.assertEqual(t.LENGTH, 40000)
        for name, text in t.smoke_prompts():
            self.assertLessEqual(len(text), 40000, name)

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
        answers = {'L': (['Greets', None, 'Nothing.'], ['nothing', '12 %', 'short words']),
                   'E': (['greets', 'asks', 'asks'], [None, 'Nothing notable', 'short'])}
        got = t.answers_of(answers, ['L', 'E'])
        self.assertEqual([(x['arm'], x['sentence'], x['phrase']) for x in got['a']],
                         [('L', 0, 'greets'), ('E', 0, 'greets'), ('E', 1, 'asks'), ('E', 2, 'asks')])
        self.assertEqual([(x['arm'], x['sentence'], x['phrase']) for x in got['b']],
                         [('L', 2, 'short words'), ('E', 2, 'short')])
        one = t.answers_of(answers, ['E'])  # b from one reader
        self.assertEqual((one['a'], [x['arm'] for x in one['b']]), (got['a'], ['E']))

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

def replied(*entries):
    return json.dumps(dict(answers=[dict(zip(('id', 'starts', 'fits'), x)) for x in entries]))


class EntryTests(unittest.TestCase):
    """MV-40's rule for an entry, and what ``fits`` may hold in each prompt."""
    SHOWN = {1: 'greets the reader warmly', 2: 'warns of a fall', 3: 'says hello', 4: 'counts all the steps'}

    def entries(self, *its, which='place_a', kinds=3):
        return t.entries(replied(*its), self.SHOWN, t.Form(which, list(self.SHOWN), kinds))

    def test_what_counts(self):
        got, why, others = self.entries((1, 'Greets the reader', [2]), ('2', 'warns of a', [0]),
                                        (3, 'says hello', 'X'), (4, 'counts all the steps', [3, 3]))
        self.assertEqual((got, why, others), ({1: (2,), 2: (), 3: 'X', 4: (3,)}, {}, 0))

    def test_each_fault_by_its_reason(self):
        good = (4, 'counts all the', [1])
        got, why, others = self.entries((1, 'warns of a', [2]), (2, 'warns of a', [1]), (2, 'warns of a', [1]), good,
                                        (9, 'says hello', [1]))
        self.assertEqual((got, others), ({4: (1,)}, 1))
        self.assertEqual(why, {1: 'wrong beginning', 2: 'doubled', 3: 'not given'})
        for text in ('', 'no', '[1]', '```json\n' + replied(good) + '\n```', '[' * 100000, '{"answers": [{"id": 1'):
            with self.subTest(text[:20]):
                got, why, _ = t.entries(text, self.SHOWN, t.Form('place_a', [1, 2, 3, 4], 3))
                self.assertEqual((got, set(why.values())), ({}, {'no JSON'}))
        got, why, _ = t.entries('{"answers": 3}', self.SHOWN, t.Form('place_a', [1, 2, 3, 4], 3))
        self.assertEqual((got, set(why.values())), ({}, {'not given'}))

    def test_a_shift_by_one_is_caught(self):
        texts = list(self.SHOWN.values())
        got, why, _ = self.entries(*((i, ' '.join(x.split()[:3]), [1]) for i, x in enumerate(texts[1:], 1)))
        self.assertEqual((got, Counter(why.values())), ({}, {'wrong beginning': 3, 'not given': 1}))

    def test_fits_holds_only_what_the_prompt_allows(self):
        out = t.OUTSIDE
        for which, value, want in (
                ('sort', 'A', 'a'), ('sort', ['B'], 'b'), ('sort', 'N', 'none'), ('sort', 'C', out),
                ('sort', ['A', 'B'], out), ('sort', [1], out), ('sort', ['A', 'A'], 'a'),
                ('place_a', 3, (3,)), ('place_a', 0, ()), ('place_a', 'X', 'X'), ('place_a', [4], out),
                ('place_a', [1, 2], out), ('place_a', [2, 2], (2,)), ('place_a', True, out), ('place_a', None, out),
                ('place_a', [[1]], out), ('place_a', {'1': 1}, out), ('place_a', 1.5, out), ('place_a', '2', out),
                ('place_b', [3, 1], (3, 1)), ('place_b', [1, 2, 3], (1, 2, 3)), ('place_b', [1, 2, 3, 1], (1, 2, 3)),
                ('place_b', [0, 1], out), ('place_b', ['X'], 'X'), ('place_b', ['X', 1], out),
                ('again', [2, 1], (2, 1)), ('again', [0], ()), ('again', ['X'], out), ('again', -1, out)):
            with self.subTest(which, value=value):
                got, why, _ = self.entries((1, 'greets the reader', value), which=which)
                if want == out:
                    self.assertEqual((got, why[1]), ({}, out))
                else:
                    self.assertEqual(got, {1: want})
        got, why, _ = self.entries((1, 'greets the reader', [1]), (2, 'warns of a', [1, 2, 3, 4]), which='place_b',
                                   kinds=4)
        self.assertEqual((got, why[2]), ({1: (1,)}, out))  # four are too many

    def test_the_schema_fixes_the_fields_the_ids_and_what_fits_may_hold(self):
        for which, allowed, most in (('sort', ['A', 'B', 'N'], None), ('place_a', [0, 1, 2, 'X'], 1),
                                     ('place_b', [0, 1, 2, 'X'], 3), ('again', [0, 1, 2], 3)):
            form = t.Form(which, [7, 3], 2)
            self.assertEqual(len(form), 2)
            answers = form.schema()['json_schema']['schema']['properties']['answers']
            self.assertEqual((answers['minItems'], answers['maxItems']), (2, 2))
            self.assertEqual([x['properties']['id']['const'] for x in answers['prefixItems']], [7, 3])
            fits = answers['prefixItems'][0]['properties']['fits']
            self.assertEqual(answers['prefixItems'][0]['required'], ['id', 'starts', 'fits'])
            self.assertEqual(fits['enum'] if most is None else fits['items']['enum'], allowed, which)
            self.assertEqual(fits.get('maxItems'), most)
        merge = t.Form('merge_a', [4, 9]).schema()['json_schema']['schema']
        self.assertEqual(merge['required'], ['kinds', 'none'])
        self.assertEqual(merge['properties']['none']['items']['enum'], [4, 9])
        self.assertEqual(merge['properties']['kinds']['items']['required'], ['name', 'definition', 'test', 'groups'])


class PartTests(unittest.TestCase):
    """Requests of at most so many items and at most 40,000 characters."""
    def test_near_equal_at_first_and_cut_at_the_number_later(self):
        its = list(range(100))
        first = t.parts(its, 35, False, lambda part: 'x')
        self.assertEqual(([len(x) for x in first], sum(first, [])), ([34, 33, 33], its))
        self.assertEqual([len(x) for x in t.parts(its, 35, True, lambda part: 'x')], [35, 35, 30])
        self.assertEqual([len(x) for x in t.parts(its[:21], 20, False, lambda part: 'x')], [11, 10])
        self.assertEqual(t.parts([], 20, False, lambda part: 'x'), [])

    def test_fewer_items_where_the_prompt_would_be_too_long(self):
        text = lambda part: 'x' * (3000 * len(part))
        for again, want in ((False, [10, 10, 10, 10]), (True, [13, 13, 13, 1])):  # 13 make 39,000 characters
            got = t.parts(list(range(40)), 20, again, text)
            self.assertEqual((sum(got, []), [len(x) for x in got]), (list(range(40)), want))
        self.assertEqual([len(x) for x in t.parts([1], 20, False, lambda part: 'x' * 40000)], [1])
        with self.assertRaisesRegex(SystemExit, 'stopped.*planner'):
            t.parts([1], 20, False, lambda part: 'x' * 40001)

    def test_merge_shows_the_largest_number_of_phrases_that_fits_the_same_for_every_group(self):
        phrase = ' '.join(['word'] * 25)
        groups = [dict(number=n, answers=9, shown=[phrase] * (12 if n % 2 else 3)) for n in range(1, 61)]
        got = t.merge_shown('a', groups)
        self.assertTrue(3 < got < 12)
        self.assertLessEqual(len(t.merge_prompt('a', groups, got)), 40000)
        self.assertGreater(len(t.merge_prompt('a', groups, got + 1)), 40000)
        lines = re.findall(r'^\d+\. \[9\] (.*)$', t.merge_prompt('a', groups, got), re.M)
        self.assertEqual([len(x.split('; ')) for x in lines], [got if n % 2 else 3 for n in range(1, 61)])
        self.assertEqual(t.merge_shown('a', groups[:4]), 12)
        with self.assertRaisesRegex(SystemExit, 'stopped.*planner'):
            t.merge_shown('a', [dict(number=n, answers=1, shown=['x' * 1000]) for n in range(1, 61)])


def kind(name='Greeting', groups=(1,), test='Does it greet?', definition='It greets.'):
    return dict(name=name, definition=definition, test=test, groups=groups)


class MergeReplyTests(unittest.TestCase):
    NUMBERS = list(range(1, 21))

    def parse(self, *kinds, none=(), numbers=None):
        return t.parse_merge(json.dumps(dict(kinds=kinds, none=none)), numbers or self.NUMBERS)

    @staticmethod
    def span(a, b):
        return list(range(a, b))

    def test_a_plain_reply(self):
        got = self.parse(kind(groups=self.span(1, 12)), kind('Step\n one', self.span(12, 20)), none=[20])
        self.assertTrue(got['readable'])
        self.assertEqual(got['categories'], [kind(groups=self.span(1, 12)), kind('Step one', self.span(12, 20))])
        self.assertEqual(got['none'], [20])
        self.assertFalse(any(got['repairs'].values()))

    def test_each_repair_is_counted(self):
        got = self.parse(kind(groups=self.span(1, 12) + [77]), kind('Step', [3, *self.span(12, 20)]),
                         kind('Empty', [88]))
        self.assertTrue(got['readable'])
        self.assertEqual({k: got['repairs'][k] for k in ('missing', 'doubled', 'not_shown', 'emptied')},
                         dict(missing=1, doubled=1, not_shown=2, emptied=1))
        self.assertIn(3, got['categories'][0]['groups'])
        self.assertNotIn(3, got['categories'][1]['groups'])  # it stays with the first that names it
        self.assertEqual((got['none'], len(got['categories'])), ([20], 2))  # the missing group goes to the list "none"

    def test_a_broken_rule_or_too_many_repairs_make_it_unreadable(self):
        whole = self.span(1, 21)
        for kinds in ([kind(groups=whole, test='Is it a greeting?')], [kind(groups=whole, test=None)],
                      [kind(groups=self.span(1, 11)), kind('greeting', self.span(11, 21))],
                      [kind(f'K{i}', [i]) for i in range(1, 22)], [kind(groups=self.span(1, 18))],
                      [kind(groups=whole), kind('Step', self.span(1, 4))]):
            with self.subTest(len(kinds)):
                self.assertFalse(self.parse(*kinds, numbers=self.span(1, 22) if len(kinds) > 20 else None)['readable'])
        for text in ('', 'Here you are.', '[]', '{"kinds": 3, "none": 4}', '[' * 100000):
            self.assertFalse(t.parse_merge(text, self.NUMBERS)['readable'])

    def test_groups_that_are_no_list_give_no_group_and_break_no_rule(self):
        for value in ('the rest', None, 19, {'19': 20}):
            with self.subTest(value):
                got = self.parse(kind(groups=self.span(1, 19)), kind('Step', value))
                self.assertTrue(got['readable'])  # 2 of 20 missing is not over 0.10
                self.assertEqual([c['name'] for c in got['categories']], ['Greeting'])
                self.assertEqual(got['none'], [19, 20])
                self.assertEqual({k: n for k, n in got['repairs'].items() if n}, dict(missing=2, no_list=1))
        got = self.parse(kind(groups=self.span(1, 21)), kind('Greeting', 'the rest', test='Is it?'))
        self.assertTrue(got['readable'])  # the rules are tried on the categories that are left

    def test_an_entry_without_a_name_or_a_definition_is_passed_over_and_its_groups_are_missing(self):
        for part in (dict(name=' '), dict(definition=''), dict(name=None), dict(definition=7)):
            with self.subTest(part):
                got = self.parse(kind(groups=self.span(1, 19)), kind(**dict(name='Step', groups=[19, 20]) | part))
                self.assertTrue(got['readable'])
                self.assertEqual((len(got['categories']), got['none']), (1, [19, 20]))
                self.assertEqual((got['repairs']['missing'], got['repairs']['incomplete']), (2, 1))
        self.assertEqual(self.parse(kind(groups=self.span(1, 21)), 'x')['repairs']['incomplete'], 1)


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
        head, tail = t.QUALIFIER.split('{readers}')
        self.assertIn(f"\"{head.removesuffix('the phrases of ')}two local language models' phrases{tail}\"", row)
        self.assertEqual(t.qualifier(readers(L='ab', D='ab')), head + 'a local language model and a cloud language '
                         'model' + tail)
        self.assertEqual(t.qualifier(readers(D='ab', E='ab')), head + 'a cloud language model and a local language '
                         'model' + tail)
        self.assertEqual(t.qualifier(readers(L='ab', E='a')), head + 'two local language models' + tail)
        self.assertIn(f'"{t.LINES["unsettled"]}"', row)
        self.assertIn(f'"{t.ONE_B}"', row)
        self.assertEqual(t.reading(3, 5, 2), 'a candidate codebook: 5 roles and 2 marks found by discovery go on')
        self.assertEqual(t.reading(3, 5, 0), 'a candidate codebook: 5 roles and 0 marks found by discovery go on, '
                                             'marks from the lists only')
        self.assertEqual(t.reading(3, 5, 2, one_b=True),
                         'a candidate codebook: 5 roles and 2 marks found by discovery go on, b from one reader')
        self.assertEqual(t.reading(1, one_b=True), t.READINGS[0] + ', b from one reader')

    def test_what_follows_every_outcome_of_the_smokes(self):
        for g1, e_reads, g2, want in (
                (None, False, None, 'G1 is smoked'), (None, True, None, 'G1 is smoked'), (True, False, None, 'G1'),
                (True, True, None, 'G1'), (False, False, None, 'G2 is smoked'), (False, False, True, 'G2'),
                (False, False, False, t.PLANNER), (False, True, None, t.PLANNER)):
            self.assertEqual(t.follows(g1, e_reads, g2), want)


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
        patch(t._own, 'WAIT', 0)
        self.only_a, self.n = False, 120
        self.read_by(L='ab', D='ab')
        patch(t, 'annotated', side_effect=lambda root, record_root: dict(
            sentences=[dict(section=[f'd{i // 10:02d}', 's0'], position=i % 10, area=1 + (i // 10) % AREAS)
                       for i in range(self.n)], answers=self.answers, readers=self.readers,
            b_from=[] if self.only_a else [x['reader'] for x in self.readers if 'b' in x['parts']],
            b_missing=self.b_missing, inputs=dict(freeze='x')))
        patch(t, 'embedded', side_effect=self.vectors)
        self.on_main = patch(t.ms, 'on_main', return_value=True)
        self.recorded = patch(t, 'recorded_on_main', return_value=True)
        self.enterContext(mock.patch.dict(os.environ, GQ_LEASE='aaaaaaaa01'))
        self.leases = [MINE]
        self.status = patch(mr, '_gq_status', side_effect=lambda: status(*self.leases))
        self.server = self.enterContext(FakeServer())
        patch(mt, 'BASE', self.server.base)
        self.card, self.script, self.rules = [(GLIMMER, 'ready')], [], {}
        self.server.route('GET', '/v1/models', models(G, G2, GLIMMER))
        self.context = {G: 16384, G2: 65536}
        for alias in self.context:
            self.server.route('GET', f'/upstream/{alias}/props', lambda srv, req, alias=alias: (200, dict(
                default_generation_settings=dict(n_ctx=self.context[alias])), {}))
        self.server.route('GET', '/running', lambda srv, req: running_many(*self.card, (ON_C2, 'ready'))(srv, req))
        self.server.route('POST', '/v1/chat/completions', self.answer)

    def read_by(self, **parts):
        """MV-40's two readers and the parts of each that stand, with planted answers."""
        self.readers = readers(**parts)
        self.b_missing = {arm: dict.fromkeys(ol.REASONS, 0) for arm, its in parts.items() if 'b' in its}
        first = next(iter(parts))
        self.answers = {arm: (
            [phrase_of(ROLES[i % 5], i // 5, 'L' if arm == first else arm) for i in range(self.n)],
            [phrase_of(MARKS[i % 3], i // 3, 'L' if arm == first else arm) if i % 4 else 'nothing'
             for i in range(self.n)] if 'b' in its else [None] * self.n) for arm, its in parts.items()}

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
        return next(name for name, text in t.PROMPTS.items() if prompt.startswith(text.split('{"answers"')[0].split(
            '{"kinds"')[0]))

    def asked(self, prompt):
        """[(number, the text whose beginning is copied)] of a SORT or PLACE prompt."""
        if self.kind_of(prompt) == 'sort':
            return [(int(n), p.split('; ')[0]) for n, p in re.findall(r'^(\d+)\. \[\d+\] (.*)$', prompt, re.M)]
        return [(int(n), p) for n, p in re.findall(r'^(\d+)\. (.*)$', prompt.split('\n\nANSWERS\n')[1], re.M)]

    def said(self, prompt, fits):
        """A reply in form; ``fits`` gives what one answer fits by its first word, None to leave it out."""
        its = [(n, ' '.join(p.split()[:3]), fits(p.split()[0])) for n, p in self.asked(prompt)]
        return replied(*(x for x in its if x[2] is not None))

    def placing(self, prompt):
        """{first word: the kind of its name}, as the model places by default."""
        kinds = {w: [int(n)] for n, w in re.findall(r'^(\d+)\. Kind (\w+):', prompt.split('\n\nANSWERS\n')[0], re.M)}
        default = [0] if self.kind_of(prompt) == 'again' else ['X']
        return lambda word: kinds.get(word, default)

    def reply(self, prompt):
        name = self.kind_of(prompt)
        if name in self.rules:
            return self.rules[name](prompt)
        if name == 'sort':
            return self.said(prompt, lambda word: 'A' if word in ROLES else 'B')
        if name.startswith('merge'):
            words = {}
            for n, p in re.findall(r'^(\d+)\. \[\d+\] (.*)$', prompt, re.M):
                words.setdefault(p.split()[0], []).append(int(n))
            return json.dumps(dict(kinds=[kind(f'Kind {w}', ns, f'Does it {w}?', f'It {w}.')
                                          for w, ns in sorted(words.items())], none=[]))
        return self.said(prompt, self.placing(prompt))

    def answer(self, srv, req):
        got = self.script.pop(0) if self.script else None
        if isinstance(got, int):
            return got, {}, {}
        self.card = [(req['body']['model'], 'ready')]
        prompt = req['body']['messages'][0]['content']
        content = got if got is not None else self.smoke_reply(prompt, req['body']['model'])
        return 200, {'choices': [{'message': {'content': content}, 'finish_reason': self.finish}],
                     'usage': {'prompt_tokens': self.tokens(prompt)}}, {}

    finish = 'stop'

    @staticmethod
    def tokens(prompt):
        return len(prompt.split()) * 4 // 3

    def smoke_reply(self, prompt, model):
        """Invented phrases of the smoke hold a board, a screw and so on: any reply in form will do for them."""
        name = self.kind_of(prompt)
        if 'kitchen floor' not in prompt and 'left corner' not in prompt:
            return self.reply(prompt)
        if (model, name) in self.fails:
            return 'no'
        if name.startswith('merge'):
            groups = [int(n) for n in re.findall(r'^(\d+)\. \[\d+\]', prompt, re.M)]
            return json.dumps(dict(kinds=[kind('One', groups)], none=[]))
        return self.said(prompt, lambda word: 'A' if name == 'sort' else [1])

    fails = ()  # the smokes, by model and prompt, that are answered with no JSON

    def smoke_prompts(self):
        return [p for _, p in t.smoke_prompts()]

    # helpers

    def freeze(self):
        t.freeze(self.root, self.out)
        self.confirm()

    def confirm(self, **overrides):
        (self.records/'open_codebook.json').write_text(json.dumps(dict(
            gate='open_codebook', aliases=dict(G1=G, G2=G2), opt_in='MV-41 under D-092', confirmed_by='fixture',
            threshold='t', metric='m', confirmed_at='2026-12-13T00:00:00Z',
            freeze_sha256=mz.ec.sha256(self.out/'freeze.json'),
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
            self.last = self.stage(stage, 'G1' if stage == 'smoke' else None)
            if stage == stages[-1]:
                return self.last

    def journal(self, event=None, arm=None):
        path = self.out/'requests-codebook.jsonl'
        rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
        return [r for r in rows if (event is None or r['event'] == event) and (arm is None or r.get('arm') == arm)]

    def state(self):
        work = t._Run(self.out, mz.ec.sha256(self.out/'freeze.json'))
        return t.state_of(work, t._held(self.out))

    def sent(self, name):
        """The prompts of one kind sent about the planted phrases, in their order."""
        texts = [c['body']['messages'][0]['content'] for c in self.server.chats]
        return [x for x in texts if self.kind_of(x) == name and x not in self.smoke_prompts()]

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

    SENDING = (('smoke', 'G1'), ('sort', None), ('merge', None), ('place', None), ('place', 'operator'),
               ('compare', 'pass'))
    EVERY = SENDING + (('smoke', 'G2'), ('groups', None), ('seal', None), ('compare', 'judges'), ('compare', 'third'),
                       ('read', None))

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
            for wrong in (dict(opt_in='D-019'), dict(aliases=dict(G=G)), dict(freeze_sha256='x'),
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
        self.assertTrue(self.stage('smoke', 'G1')['complete'])
        (self.source/'freeze.json').write_text('{}')
        with self.assertRaisesRegex(SystemExit, 'rebuilt plan differs'):
            self.stage('groups')

    def test_every_sending_stage_refuses_without_a_granted_lease_on_the_maker(self):
        self.freeze()
        for stage in self.SENDING:
            if stage[0] == 'sort':  # the others need a maker that is in
                self.leases = [MINE]
                self.stage('smoke', 'G1')
                self.stage('groups')
                n = len(self.server.chats)
            for name in ('', ' '):
                with mock.patch.dict(os.environ, GQ_LEASE=name), self.subTest(stage), \
                        self.assertRaisesRegex(SystemExit, 'lease'):
                    self.stage(*stage)
            for leases in ([], [('aaaaaaaa01', 'queued', f'llm={G}')], [('aaaaaaaa01', 'granted', f'llm={G2}')],
                           [('bbbbbbbb02', 'granted', f'llm={G}')]):
                self.leases = leases
                with self.subTest(stage, leases=leases), self.assertRaisesRegex(SystemExit, '^refused.*lease'):
                    self.stage(*stage)
            self.assertEqual(len(self.server.chats), 0 if stage[0] == 'smoke' else n)

    def test_each_client_asks_its_maker_alone(self):
        self.assertEqual(t.MAKERS, dict(G1=G, G2=G2))
        for maker, alias in t.MAKERS.items():
            client = t._own.CLIENTS[maker]
            for other in (GLIMMER, G if maker == 'G2' else G2, 'c2.granite-4.1-30b', G + '-split'):
                with self.assertRaises(SystemExit):
                    client.check_alias(other)
            self.assertEqual(client.check_alias(alias), alias)
            self.assertEqual((client.MAX_TOKENS, client.TIMEOUT), (4096, mt.LOCAL.TIMEOUT))
        self.assertEqual(ol.ALIASES, dict(L='c0.qwen3.8-27b-hq', E=G2))  # MV-40's module is untouched
        self.assertEqual(ol.CAP, 1200)

    # --- the smoke

    def smoked(self, maker='G1'):
        return next(e for e in self.journal('smoked') if e['maker'] == maker)

    def test_the_smoke_is_six_requests_at_full_size_and_comes_first(self):
        prompts = dict(t.smoke_prompts())
        self.assertEqual(list(prompts), list(t.PROMPTS))
        groups = lambda p: [x.split('; ') for x in re.findall(r'^\d+\. \[\d+\] (.*)$', p, re.M)]
        self.assertEqual(t.SORT_MOST, 35)
        self.assertEqual((len(groups(prompts['sort'])), {len(g) for g in groups(prompts['sort'])}), (35, {12}))
        for name, n in (('merge_a', 60), ('merge_b', 45)):
            its = groups(prompts[name])
            self.assertEqual((len(its), len({len(g) for g in its})), (n, 1))
            self.assertEqual({len(p.split()) for g in its for p in g}, {12})
            self.assertGreater(len(prompts[name]) + n * 85, 40000)  # one phrase more of each would not fit
        for name, n in (('place_a', 20), ('place_b', 20), ('again', 137)):
            kinds, answers = prompts[name].split('\n\nANSWERS\n')
            self.assertEqual((len(re.findall(r'^\d+\. ', kinds, re.M)), len(answers.splitlines())), (n, 20))
        self.freeze()
        self.stage('groups')
        with self.assertRaisesRegex(SystemExit, 'refused.*G1 is smoked'):
            self.stage('sort')
        self.assertFalse(self.server.chats)
        first = self.stage('smoke', 'G1')
        self.assertEqual(self.stage('smoke', 'G1'), first)
        self.assertEqual([e['arm'] for e in self.journal('sent')], [f'smoke_G1_{n}' for n in t.PROMPTS])
        self.assertEqual([c['body']['messages'][0]['content'] for c in self.server.chats], list(prompts.values()))
        body = self.server.chats[0]['body']
        self.assertEqual((body['model'], body['temperature'], body['max_tokens']), (G, 0, 4096))
        self.assertEqual(body['response_format']['type'], 'json_schema')
        self.assertTrue(first['is_in'])
        self.assertEqual(t._Run(self.out, mz.ec.sha256(self.out/'freeze.json')).used(), 6)
        self.assertEqual(self.stage('sort')['requests'], 7)

    def test_a_b_side_smoke_that_fails_stops_nothing(self):
        self.fails = [(G, name) for name in ('merge_b', 'place_b', 'again')]
        got = self.upto('merge')
        self.assertTrue(got['complete'])
        passed = self.smoked()['passed']
        self.assertEqual({k for k, x in passed.items() if not x}, {'merge_b', 'place_b', 'again'})
        self.assertEqual({n: len(self.journal('sent', f'smoke_G1_{n}')) for n in t.PROMPTS},
                         dict(sort=1, merge_a=1, merge_b=3, place_a=1, place_b=3, again=3))

    def test_each_smoke_that_must_pass_keeps_the_maker_out_and_g2_is_smoked_then(self):
        for name in ('sort', 'merge_a', 'place_a'):
            with self.subTest(name):
                self.fails = [(G, name)]
                self.freeze()
                self.stage('groups')
                got = self.stage('smoke', 'G1')
                self.assertEqual((got['is_in'], got['then']), (False, 'G2 is smoked'))
                self.assertEqual(len(self.journal('sent', f'smoke_G1_{name}')), 3)  # the tries of its own rule
                with self.assertRaisesRegex(SystemExit, 'refused.*G2 is smoked'):
                    self.stage('sort')
                for path in self.out.iterdir():
                    path.unlink()

    def test_eighteen_of_twenty_placed_pass(self):
        real = self.smoke_reply
        for lost, want in ((2, True), (3, False)):
            def some(prompt, model):
                if self.kind_of(prompt) != 'place_a':
                    return real(prompt, model)
                its = json.loads(real(prompt, model))['answers']
                return json.dumps(dict(answers=its[lost:]))  # each try leaves out its first ones
            with self.subTest(lost), mock.patch.object(self, 'smoke_reply', some):
                self.freeze()
                self.assertEqual(self.stage('smoke', 'G1')['is_in'], want)
                for path in self.out.iterdir():
                    path.unlink()

    def test_g2_makes_the_whole_row_where_g1_is_not_in(self):
        self.fails = [(G, 'sort')]
        self.freeze()
        self.stage('groups')
        self.stage('smoke', 'G1')
        self.leases = [('aaaaaaaa01', 'granted', f'llm={G2}')]  # under its own lease
        self.card = []
        got = self.stage('smoke', 'G2')
        self.assertEqual((got['is_in'], got['then'], got['context']), (True, 'G2', 65536))
        for stage in ('sort', 'merge', 'place', 'seal'):
            self.stage(stage)
        self.compared()
        result = self.stage('read')
        self.assertEqual((result['number'], result['made_by_model']), (3, G2))
        self.assertEqual(self.codebook()['made_by_model'], G2)
        self.assertEqual({e['maker'] for e in self.journal('sent') if not e['arm'].startswith('smoke_G1')}, {'G2'})
        n = len([c for c in self.server.chats if c['body']['model'] == G])
        self.assertEqual(n, len([e for e in self.journal('sent') if e['maker'] == 'G1']))

    def test_g2_is_refused_before_g1s_smoke_while_g1_is_in_and_where_e_is_a_reader(self):
        self.leases = [('aaaaaaaa01', 'granted', f'llm={x}') for x in (G2,)]
        self.freeze()
        self.stage('groups')
        with self.assertRaisesRegex(SystemExit, 'refused.*G1 is smoked'):
            self.stage('smoke', 'G2')
        self.leases = [MINE]
        self.stage('smoke', 'G1')
        with self.assertRaisesRegex(SystemExit, 'refused'):
            self.stage('smoke', 'G2')
        for path in self.out.iterdir():
            path.unlink()
        self.read_by(L='ab', E='ab')
        self.fails = [(G, 'sort')]
        self.freeze()
        self.stage('smoke', 'G1')
        with self.assertRaisesRegex(SystemExit, 'groups comes first'):  # which names the readers
            self.stage('smoke', 'G2')
        self.stage('groups')
        self.assertEqual(self.stage('smoke', 'G1')['then'], t.PLANNER)
        n = len(self.server.chats)
        for stage in (('smoke', 'G2'), ('sort',)):
            with self.assertRaisesRegex(SystemExit, 'refused.*the planner decides'):
                self.stage(*stage)
        self.assertEqual(len(self.server.chats), n)

    def test_neither_maker_in_sends_nothing_more(self):
        self.fails = [(G, 'sort'), (G2, 'place_a')]
        self.freeze()
        self.stage('groups')
        self.stage('smoke', 'G1')
        self.leases, self.card = [('aaaaaaaa01', 'granted', f'llm={G2}')], []
        self.assertEqual(self.stage('smoke', 'G2')['then'], t.PLANNER)
        with self.assertRaisesRegex(SystemExit, 'refused.*the planner decides'):
            self.stage('sort')

    def test_a_context_under_the_bound_keeps_a_maker_out_and_nothing_is_sent_to_it(self):
        self.context[G] = 16383
        self.freeze()
        got = self.stage('smoke', 'G1')
        self.assertEqual((got['is_in'], got['context']), (False, 16383))
        self.assertFalse(self.server.chats)
        self.stage('smoke', 'G1')
        self.assertEqual(len(self.journal('smoked')), 1)
        self.stage('groups')
        with self.assertRaisesRegex(SystemExit, 'refused.*G2 is smoked'):
            self.stage('sort')

    def test_a_context_that_cannot_be_read_waits(self):
        self.freeze()
        for got in ((500, {}, {}), (200, {}, {}), (200, dict(default_generation_settings=dict(n_ctx='many')), {})):
            self.server.route('GET', f'/upstream/{G}/props', lambda srv, req: got)
            with self.assertRaisesRegex(SystemExit, 'waiting.*context'):
                self.stage('smoke', 'G1')
        self.assertFalse(self.server.chats)

    def test_a_merge_prompt_not_taken_whole_keeps_the_maker_out(self):
        words = len(dict(t.smoke_prompts())['merge_a'].split())
        for tokens, want in ((None, False), (words - 1, False), (words, True), (16384 - 4096, True),
                             (16384 - 4095, False)):
            with self.subTest(tokens), mock.patch.object(self, 'tokens', lambda prompt: tokens):
                self.freeze()
                self.assertEqual(self.stage('smoke', 'G1')['is_in'], want)
                for path in self.out.iterdir():
                    path.unlink()

    # --- transport, refusals and the schema

    def test_a_lost_request_is_sent_again_without_using_a_try_also_in_the_smoke(self):
        self.freeze()
        self.script = [500, 502]
        self.assertTrue(self.stage('smoke', 'G1')['is_in'])
        sent = self.journal('sent', 'smoke_G1_sort')
        self.assertEqual([e['attempt'] for e in sent], [1, 1, 1])
        self.stage('groups')
        self.script = [500] * 3
        with self.assertRaisesRegex(SystemExit, 'waiting'):
            self.stage('sort')
        self.assertTrue(self.stage('sort')['readable'])  # the same command goes on
        self.assertEqual([e['attempt'] for e in self.journal('sent', 'sort')], [1] * 4)
        self.assertEqual(len(self.journal('lost')), 5)

    def test_a_schema_refused_once_stays_dropped_for_that_maker(self):
        self.freeze()
        self.script = [400]
        got = self.stage('smoke', 'G1')
        self.assertEqual((got['is_in'], got['without_schema']), (True, True))
        self.stage('groups')
        self.stage('sort')
        forms = ['response_format' in c['body'] for c in self.server.chats]
        self.assertEqual(forms, [True] + [False] * 7)
        self.assertEqual([e['attempt'] for e in self.journal('sent', 'smoke_G1_sort')], [1, 1])
        work = t._Run(self.out, mz.ec.sha256(self.out/'freeze.json'))
        self.assertEqual([setattr(work, 'arm', x) or work.without_schema() for x in ('G1', 'G2')], [True, False])

    def test_a_refusal_without_the_schema_uses_a_try_and_stops_nothing(self):
        self.freeze()
        self.script = [400, 400, 413]  # the schema, then two tries that hold nothing
        self.assertTrue(self.stage('smoke', 'G1')['is_in'])
        self.assertEqual([e['attempt'] for e in self.journal('sent', 'smoke_G1_sort')], [1, 1, 2, 3])
        self.stage('groups')
        self.script = [413]
        self.assertTrue(self.stage('sort')['readable'])
        self.assertEqual([e['attempt'] for e in self.journal('sent', 'sort')], [1, 2])
        self.script = [400] * 3
        self.assertEqual(self.stage('merge')['readable'], dict(a=False))  # and so reading (1), no stop
        self.assertEqual(self.stage('read')['number'], 1)

    def test_a_cut_reply_counts_for_nothing(self):
        self.upto('groups')
        self.finish = 'length'
        self.assertFalse(self.stage('sort')['readable'])
        self.assertEqual(len(self.journal('sent', 'sort')), 3)

    def test_an_earlier_freezes_journal_is_refused(self):
        self.freeze()
        (self.out/'requests-codebook.jsonl').write_text(json.dumps(dict(event='sent', freeze_sha256='x')) + '\n')
        with self.assertRaisesRegex(SystemExit, 'another freeze'):
            self.stage('smoke', 'G1')
        self.assertFalse(self.server.chats)

    # --- groups, sort and merge

    def test_groups_hold_every_answer_once_and_find_the_planted_kinds(self):
        self.upto('groups')
        held = json.loads((self.out/'groups.json').read_text())
        self.assertEqual([(x['arm'], x['sentence']) for x in held['answers']['a']],
                         [(arm, i) for arm in 'LD' for i in range(self.n)])
        self.assertEqual(sorted(g['number'] for g in held['groups']), list(range(1, len(held['groups']) + 1)))
        by = {}
        for half in 'ab':
            for x in held['answers'][half]:
                by.setdefault((half, x['group']), set()).add(x['phrase'].split()[0])
        self.assertTrue(all(len(words) == 1 for words in by.values()))
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.stage('groups')

    def test_groups_need_mv40s_reading_three_and_two_readers_whose_a_stands(self):
        good = dict(row='MV-40', freeze_sha256='d', number=3, reading='x', readers=readers(D='ab', L='a'))
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(t, 'SOURCE', Path(tmp)):
            for wrong in (None, dict(number=2), dict(number=None), dict(freeze_sha256='other'), dict(row='MV-41'),
                          dict(readers=None), dict(readers=readers(L='ab')), dict(readers=readers(L='ab', D='b')),
                          dict(readers=readers(L='ab', D='ab', E='ab')), dict(readers=readers(L='ab') * 2),
                          dict(readers=['L', 'D']), dict(readers=[*readers(L='ab'), dict(
                              reader='M', alias='x', parts=['a', 'b'])])):
                if wrong:
                    (Path(tmp)/'results.json').write_text(json.dumps(good | wrong))
                with self.subTest(wrong), self.assertRaisesRegex(SystemExit, 'refused.*MV-40'):
                    t.read_results('d')
            (Path(tmp)/'results.json').write_text(json.dumps({k: v for k, v in good.items() if k != 'readers'}))
            with self.assertRaisesRegex(SystemExit, 'refused.*MV-40'):
                t.read_results('d')
            (Path(tmp)/'results.json').write_text(json.dumps(good))
            self.assertEqual(t.read_results('d')['readers'], readers(L='a', D='ab'))  # in the order L, D, E

    def test_sort_goes_in_parts_and_only_groups_without_a_counting_entry_are_asked_again(self):
        self.enterContext(mock.patch.object(t, 'SORT_MOST', 3))
        self.enterContext(mock.patch.object(t, 'smoke_inputs', return_value=t.smoke_inputs() | dict(
            sort=t.smoke_inputs()['sort'][:3])))
        held = []

        def faulty(prompt):  # the first try leaves out, shifts and doubles; later ones answer
            its = json.loads(self.said(prompt, lambda word: 'A' if word in ROLES else 'B'))['answers']
            held.append([x['id'] for x in its])
            if len(held) == 1:
                its = its[:1] + its[:1]  # the first doubled, the others not given
            elif len(held) == 2:
                its[0]['starts'] = 'quite another thing'
                its[1]['fits'] = 'C'
            return json.dumps(dict(answers=its))
        self.rules['sort'] = faulty
        got = self.upto('sort')
        numbers = [g['number'] for g in json.loads((self.out/'groups.json').read_text())['groups']]
        self.assertEqual(len(numbers), 8)
        self.assertEqual(held[:3], [numbers[:3], numbers[3:6], numbers[6:]])
        left = numbers[:5]
        order = [left[i] for i in np.random.default_rng(41003).permutation(5)]
        self.assertEqual(held[3:], [order[:3], order[3:]])
        self.assertTrue(got['readable'])
        self.assertEqual(got['replies']['sort']['missing'], dict.fromkeys(t.REASONS, 0) | {
            'doubled': 1, 'not given': 2, 'wrong beginning': 1, t.OUTSIDE: 1})
        self.assertEqual([(e['attempt'], e['job']) for e in self.journal('sent', 'sort')],
                         [(1, 0), (1, 1), (1, 2), (2, 0), (2, 1)])

    def test_the_third_tries_order_and_a_group_without_an_entry_stays_in_its_half(self):
        for few, want in ((.9, True), (.1, False)):  # one of 8 groups is over a tenth, so the bar is moved for it
            listed = []

            def some(prompt):
                listed.append([n for n, _ in self.asked(prompt)])
                return self.said(prompt, lambda word: None if word in ('short', 'loud') else 'N' if word == 'funny'
                                 else 'A')
            self.rules['sort'] = some
            with self.subTest(few), mock.patch.object(t, 'REPAIRS_BAR', few):
                got = self.upto('sort')
                self.assertEqual(got['readable'], want)
                left = sorted(listed[1])
                for at, seed in ((1, 41003), (2, 41004)):
                    self.assertEqual(listed[at], [left[i] for i in np.random.default_rng(seed).permutation(len(left))])
                if want:
                    self.assertEqual(got['without_an_entry'], len(left))
                    halves = self.state_after_sort()
                    self.assertEqual([g['number'] for g in halves['b']], left)  # and "N" goes to no merge
                for path in self.out.iterdir():
                    path.unlink()

    def state_after_sort(self):
        work = t._Run(self.out, mz.ec.sha256(self.out/'freeze.json'))
        return t.state_of(work, t._held(self.out), 'sort').halves

    def test_a_group_moved_to_the_other_half_keeps_its_number_and_goes_no_further(self):
        self.answers['L'][1][:] = [f'greets loudly {"xyz"[i % 3]}' if i % 3 == 0 else x
                                   for i, x in enumerate(self.answers['L'][1])]
        self.upto('sort')
        groups = json.loads((self.out/'groups.json').read_text())['groups']
        moved = [g['number'] for g in groups if g['half'] == 'b' and g['shown'][0].startswith('greets')]
        self.assertTrue(moved)
        self.assertEqual(self.last['moved']['b_to_a']['groups'], len(moved))
        self.stage('merge')
        a, b = (self.sent(f'merge_{h}')[0] for h in 'ab')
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
        self.assertEqual(got['phrases_shown'], dict(a=12, b=12))
        arms = [e['arm'] for e in self.journal('sent')[7:]]
        self.assertEqual(arms, ['merge_a'] * 3 + ['merge_b', 'beside_a_41001', 'beside_a_41002', 'beside_b_41001',
                                                  'beside_b_41002'])
        self.assertEqual(listed[4], [first[i] for i in np.random.default_rng(41001).permutation(len(first))])
        self.assertEqual(got['beside']['a'], [1.0, 1.0])

    def test_a_half_of_one_group_has_no_ari_and_merge_still_ends(self):
        def one_b(prompt):
            said = re.findall(r'^(\d+)\. \[\d+\] (\w+)', prompt, re.M)
            first = next(n for n, word in said if word in MARKS)
            its = iter(said)
            return self.said(prompt, lambda word: 'A' if word in ROLES else 'B' if next(
                n for n, w in its if w == word) == first else 'N')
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
        def some(prompt):  # no entry for "greets", a fifth of the answers; "fits none" for two fifths more
            kinds = self.placing(prompt)
            return self.said(prompt, lambda word: None if word == 'greets' else [0] if word in ('warns', 'counts')
                             else kinds(word))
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

    def test_requests_of_twenty_in_the_drawn_order(self):
        self.upto('place')
        for half, seed in (('a', 41007), ('b', 41008)):
            at = 'ab'.index(half)
            phrases = sorted({ol.normal(x) for arm in self.answers for x in self.answers[arm][at]} - {'nothing'})
            order = [phrases[i] for i in np.random.default_rng(seed).permutation(len(phrases))]
            sent = self.sent(f'place_{half}')
            self.assertEqual(len(sent), -(-len(phrases) // 20))
            self.assertEqual([p for text in sent for _, p in self.asked(text)], order)
        self.assertEqual(self.last['figures']['a']['fits_none'], 0)
        n = len(self.journal('sent'))
        self.stage('place')  # a replay draws the same order, or the journal would refuse it
        self.assertEqual(len(self.journal('sent')), n)
        self.assertGreater(self.last['replies']['place_a']['pairs_alike'], 0)

    def test_long_phrases_make_smaller_requests_and_no_prompt_passes_the_bound(self):
        more = ' and so on' * 250
        for arm, (a, b) in self.answers.items():
            self.answers[arm] = [x + more for x in a], b
        self.upto('place')
        self.compared_after_the_seal()
        longest = {name: max(map(len, self.sent(name))) for name in ('sort', 'merge_a', 'place_a', 'again')}
        for name, length in longest.items():
            self.assertLessEqual(length, 40000, name)
            self.assertGreater(length, 25000, name)
        self.assertGreater(len(self.sent('sort')), 1)
        self.assertLess(max(len(self.asked(x)) for x in self.sent('place_a')), 20)
        first, = self.sent('merge_a')[:1]
        shown = {len(x.split('; ')) for x in re.findall(r'^\d+\. \[\d+\] (.*)$', first, re.M)}
        self.assertEqual(shown, {self.journal('outcome', 'merge_a')[0]['shown']})
        self.assertLess(max(shown), 12)

    def compared_after_the_seal(self):
        self.stage('seal')
        return self.compared()

    def test_faulty_entries_of_place_are_counted_by_reason_and_asked_again(self):
        tries = []

        def faulty(prompt):
            its = json.loads(self.said(prompt, self.placing(prompt)))['answers']
            tries.append(len(its))
            if len(tries) == 1:
                its[0]['starts'], its[1]['id'], its[2]['fits'] = 'some other words', its[3]['id'], [1, 2]
            return json.dumps(dict(answers=its))
        self.rules['place_a'] = faulty
        got = self.upto('place')
        self.assertEqual(tries[-1], 4)  # the first, the one without an entry, the one given twice, the one with two
        self.assertEqual(got['replies']['place_a']['missing'], dict.fromkeys(t.REASONS, 0) | {
            'wrong beginning': 1, 'doubled': 1, 'not given': 1, t.OUTSIDE: 1})
        self.assertEqual(got['figures']['a']['unplaced'], 0)

    def test_a_phrase_moved_once_and_no_further(self):
        self.answers['L'][0][0] = 'loud opening words'  # a mark under a
        self.answers['L'][0][1] = 'neither of them'  # X in both halves
        self.answers['L'][1][2] = 'warns in passing'  # a role under b, where a has one
        self.answers['D'][0][3], self.answers['D'][1][3] = None, 'counts under b'  # and where a has none
        got = self.upto('place')
        self.assertEqual([len(self.journal('sent', f'moved_{h}')) for h in 'ab'], [1, 1])
        self.assertEqual((got['figures']['a']['moved'], got['figures']['a']['fits_none']), (1, 1))
        state = self.state()
        kinds = [c['name'] for c in state.categories['a']]
        self.assertIsNone(state.role['L', 0])
        self.assertEqual(kinds[state.role['L', 2] - 1], 'Kind counts')
        self.assertIn([c['name'] for c in state.categories['b']].index('Kind loud') + 1, state.marks['L', 0])
        self.assertIsNone(state.role['L', 1])
        self.assertEqual(kinds[state.role['D', 3] - 1], 'Kind counts')
        self.assertEqual(kinds[state.role['L', 5] - 1], 'Kind greets')

    def test_only_unplaced_phrases_are_asked_again_and_after_three_tries_stay_unplaced(self):
        def lazy(prompt):
            return json.dumps(dict(answers=json.loads(self.said(prompt, self.placing(prompt)))['answers'][1:]))
        self.rules['place_a'] = lazy
        self.upto('place')
        sent = self.journal('sent', 'place_a')
        per_try = Counter(e['attempt'] for e in sent)
        self.assertEqual(sorted(per_try), [1, 2, 3])
        self.assertEqual(per_try[2], 1)  # the unplaced of every request of try one, together
        self.assertEqual(self.last['unplaced_phrases']['a'], 1)

    def test_a_stopped_pass_is_resumed_and_nothing_with_an_outcome_is_sent_again(self):
        self.upto('merge')
        before = len(self.journal('sent'))
        self.script = [None, 500, 500, 500]
        with self.assertRaisesRegex(SystemExit, 'waiting'):
            self.stage('place')
        self.stage('place')
        sent = [(e['arm'], e['attempt'], e['job']) for e in self.journal('sent')[before:]]
        self.assertEqual(sent.count(('place_a', 1, 1)), 4)  # the lost one only
        self.assertEqual(len(sent), len(set(sent)) + 3)
        n = len(self.journal('sent'))
        self.stage('place')
        self.assertEqual(len(self.journal('sent')), n)

    def test_a_killed_command_resumes_without_sending_an_answered_request_again(self):
        self.upto('merge')
        before, real, n = len(self.journal('sent')), t._own._Reader.ask, []

        def killed(reader, *args):
            n.append(1)
            if len(n) == 3:
                raise KeyboardInterrupt
            return real(reader, *args)
        with mock.patch.object(t._own._Reader, 'ask', killed), self.assertRaises(KeyboardInterrupt):
            self.stage('place')
        self.stage('place')
        sent = Counter((e['arm'], e['attempt'], e['job']) for e in self.journal('sent')[before:])
        self.assertEqual(sorted(sent.values())[-2:], [1, 2])  # only the one without an outcome

    def test_a_changed_input_under_the_same_journal_is_refused(self):
        self.upto('place')
        path = self.out/'groups.json'
        path.write_text(path.read_text().replace('greets the reader softly x', 'greets the reader softly q'))
        with self.assertRaisesRegex(SystemExit, 'refused.*journal'):
            self.stage('seal')

    def test_a_reached_cap_the_stop_before_place_and_an_open_pass_give_no_reading(self):
        with self.capped(15):
            self.upto('merge')
            for _ in range(2):
                got = self.stage('place')
                self.assertFalse(got['complete'])
                self.assertIn('planner', got['stop'])
            self.assertEqual(len(self.journal('sent')), 15)
            for stage in ('seal', 'read'):
                with self.assertRaisesRegex(SystemExit, 'no reading|comes first'):
                    self.stage(stage)

    @contextlib.contextmanager
    def capped(self, cap):
        with mock.patch.object(t, 'CAP', cap), mock.patch.object(t._own, 'CAP', cap):
            yield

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
        self.assertEqual((greets['kind'], greets['share'], greets['mean_share']), ('role', dict(L=.2, D=.2), .2))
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
        self.rules['place_a'] = lambda p: self.said(p, lambda word: [0] if word in ('greets', 'warns') else
                                                    self.placing(p)(word))
        self.upto('place')
        with self.assertRaisesRegex(SystemExit, 'reading'):
            self.stage('seal')
        got = self.stage('read')
        self.assertEqual((got['number'], got['reading']), (2, t.READINGS[1]))
        self.assertFalse((self.out/'codebook.json').exists())
        self.assertIn('fits_none_share', got['halves']['a'])

    def test_a_failing_b_half_alone_is_not_sealed(self):
        self.answers['L'][0][0] = 'loud opening words'
        self.rules['place_b'] = lambda p: self.said(p, lambda word: [0] if word in MARKS else ['X'])
        got = self.upto('seal')
        self.assertEqual((got['roles'], got['marks']), (5, 0))
        state = self.state()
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
        def again(prompt):  # the 6th kind shown is the first listed category: the maker gives it every "warns"
            return replied(*((n, ' '.join(p.split()[:3]), [6, 1] if p.startswith('warns') else
                              [7] if p == 'greets the reader softly x' else [0]) for n, p in self.asked(prompt)))
        self.rules['again'] = again
        self.upto('seal')
        got = self.compared()
        self.assertTrue(got['complete'])
        self.stage('read')
        lines = json.loads((self.out/'comparison.json').read_text())['lists']['1']
        self.assertEqual(lines['1']['line'], 'in the open labels, missed by the merge')
        self.assertEqual(lines['1']['share'], dict(L=.2, D=.2))
        self.assertEqual(lines['2']['line'], 'in the open labels, under the share')  # 4 of 120 with L, none with D
        self.assertEqual(lines['3']['line'], 'not in the open labels')

    def test_over_a_tenth_unplaced_in_step_f_says_not_settled(self):
        def again(prompt):
            return self.said(prompt, lambda word: None if word == 'greets' else [6] if word == 'warns' else [0])
        self.rules['again'] = again
        self.upto('seal')
        self.compared()
        got = self.stage('read')
        lines = json.loads((self.out/'comparison.json').read_text())['lists']['1']
        self.assertEqual(lines['1']['line'], 'in the open labels, missed by the merge')
        self.assertEqual({lines[str(n)]['line'] for n in range(2, 15)},
                         {'not settled, over 0.10 of the phrases unplaced'})
        self.assertEqual({lines[str(n)]['line'] for n in range(15, 20)}, {'not in the open labels'})  # b is settled
        self.assertGreater(got['unplaced_in_step_f']['a'], 0)

    def test_kinds_that_do_not_fit_with_one_answer_keep_that_halfs_pass_back(self):
        prior = invented_prior()
        prior[0]['definition'] = 'x' * 40000
        self.prior.write_text(json.dumps(dict(categories=prior)))
        self.upto('seal')
        with self.assertRaisesRegex(SystemExit, 'stopped.*planner'):
            self.compared()
        self.assertFalse(self.journal('sent', 'missed_a'))
        self.assertTrue(self.journal('sent', 'missed_b'))
        with self.assertRaisesRegex(SystemExit, 'stopped.*planner'):
            self.stage('read')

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
            with self.subTest(cap - whole), self.capped(cap):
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
                self.assertEqual(t.main([stage] + ['G1'] * (stage == 'smoke')), 0)
            self.mv42()
            t.main(['compare', 'judges'])
            self.judge()
            t.main(['compare', 'third'])
            t.main(['compare', 'pass'])
            t.main(['read'])
        text = seen.getvalue() + (self.out/'results.json').read_text()
        self.assertIn('d00', re.sub(r'\b[0-9a-f]{64}\b', '', 'f' * 61 + 'd00 ["d00", "s0"]'))
        # a sha256 can hold 'd00' by chance; a document id cannot hide in one
        text = re.sub(r'\b[0-9a-f]{64}\b', '', text)
        for word in ('Kind', 'the reader', *ROLES, *MARKS, 'Prior', 'd00', 'Does it'):
            self.assertNotIn(word, text.replace('cloud language model', ''))
        got = json.loads((self.out/'results.json').read_text())
        self.assertEqual((got['number'], got['reading'].split(':')[0]), (3, 'a candidate codebook'))
        self.assertEqual(got['qualifier'], t.qualifier(self.readers))
        self.assertEqual((got['readers'], got['made_by_model']), (self.readers, G))
        self.assertEqual(got['phrases_shown'], dict(a=12, b=12))
        self.assertIn('place_a', got['replies'])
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
        self.without_b(L={'not given': 10, 'empty': 2, 'no JSON': 1}, D={'doubled': 12})  # 13 and 12 of 120
        self.upto('seal')
        sealed = (self.out/'codebook.json').read_bytes()
        self.compared()
        got = self.stage('read')
        whole = got['b_lines_missing']
        self.assertEqual(whole['annotators']['L'], dict(
            sentences=13, given_an_a=120, by_reason=dict.fromkeys(ol.REASONS, 0) | {
                'empty': 2, 'no JSON': 1, 'not given': 10},
            share=13 / 120))
        self.assertEqual(whole['annotators']['D']['share'], .1)  # at the bar, not over it
        self.assertEqual((whole['words'], whole['over']), ('b-lines missing for over 0.10', ['L']))
        beside = dict(share=dict(L=13 / 120, D=.1), words='b-lines missing for over 0.10')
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
        a, b = self.answers['D']
        self.answers['D'] = ([None] * 10 + a[10:], b)
        self.without_b(D={'not given': 12})  # .1 of the 120 sentences, and over .1 of the 110 with an a
        self.upto('groups')
        held = json.loads((self.out/'groups.json').read_text())
        got = t.b_lines_missing(held)
        self.assertEqual((got['annotators']['D']['share'], got['over']), (12 / 110, ['D']))
        self.assertEqual((got['annotators']['L']['share'], got['annotators']['L']['sentences']), (0, 0))

    def test_no_words_where_neither_annotator_is_over_the_bar_and_the_figure_also_without_a_comparison(self):
        self.without_b(L={'not given': 3})
        self.rules['sort'] = lambda prompt: 'no'
        self.upto('sort')
        got = self.stage('read')
        missing = got['b_lines_missing']
        self.assertEqual((got['number'], missing['words'], missing['over']), (1, None, []))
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

    # --- the readers

    def whole(self):
        self.upto('seal')
        self.compared()
        return self.stage('read')

    def test_each_pair_of_readers_gives_a_reading(self):
        for pair, words in (('LD', 'a local language model and a cloud language model'),
                            ('LE', 'two local language models'),
                            ('DE', 'a cloud language model and a local language model')):
            with self.subTest(pair):
                self.read_by(**dict.fromkeys(pair, 'ab'))
                got = self.whole()
                self.assertEqual((got['number'], got['reading']), (
                    3, 'a candidate codebook: 5 roles and 3 marks found by discovery go on'))
                self.assertIn(f'from the phrases of {words} on 33 documents', got['qualifier'])
                self.assertEqual([list(e['share']) for e in self.codebook()['entries']], [list(pair)] * 8)
                self.assertNotIn('note', json.dumps(self.codebook()))
                for path in self.out.iterdir():
                    path.unlink()

    def test_b_from_one_reader_through_the_whole_row(self):
        self.read_by(L='a', D='ab')
        self.b_missing['D']['not given'] = 2
        self.answers['L'][0][0] = 'loud opening words'  # L's alone, goes over to b: L has no b, so it fits none
        self.answers['L'][0][1] = self.answers['D'][0][2] = 'loud shared words'  # both gave it
        got = self.whole()
        self.assertEqual(got['reading'], 'a candidate codebook: 5 roles and 3 marks found by discovery go on, '
                                         'b from one reader')
        groups = json.loads((self.out/'groups.json').read_text())
        self.assertEqual(({x['arm'] for x in groups['answers']['b']}, groups['b_from'], list(groups['b_lines'])),
                         ({'D'}, ['D'], ['D']))
        state = self.state()
        loud = [c['name'] for c in state.categories['b']].index('Kind loud') + 1
        self.assertEqual(state.outcome['a', 'loud opening words'], ('a', ()))
        self.assertEqual(state.outcome['a', 'loud shared words'], ('b', (loud,)))
        self.assertIn(loud, state.marks['D', 2])  # the shared phrase keeps its mark for the reader with b
        self.assertFalse([key for key, its in state.marks.items() if key[0] == 'L' and its])
        self.assertEqual((state.figures['a']['fits_none'], state.figures['a']['moved']), (2, 1))
        marks = [e for e in self.codebook()['entries'] if e['kind'] == 'mark']
        self.assertEqual({e['note'] for e in marks}, {'b from one reader'})
        for e in marks:
            self.assertEqual((list(e['share']), e['mean_share']), (['D'], e['share']['D']))
            self.assertFalse(e['one_annotator_only'])
            self.assertEqual(len(e['examples']), 5)
        self.assertNotIn('note', next(e for e in self.codebook()['entries'] if e['kind'] == 'role'))
        goes = json.loads((self.out/'candidates.json').read_text())
        for part in ('goes', 'cut'):
            self.assertTrue(all(x['note'] == 'b from one reader' for x in goes['marks'][part]))
            self.assertFalse(any('note' in x for x in goes['roles'][part]))
        each = got['beside']['entries']
        self.assertEqual({each[e['number']]['kappa'] for e in marks}, {None})
        self.assertIsNotNone(each[1]['kappa'])
        self.assertEqual(list(got['b_lines_missing']['annotators']), ['D'])
        # step F: the other reader's crossing answers count for no mark
        self.assertEqual(list(json.loads((self.out/'comparison.json').read_text())['lists']['1']['15']['share']), ['D'])

    def test_step_fs_marks_weigh_only_the_reader_with_b(self):
        self.read_by(L='a', D='ab')
        self.answers['L'][0][1] = self.answers['D'][0][2] = 'loud shared words'
        self.rules['place_b'] = lambda p: self.said(p, lambda word: self.placing(p)(word)
                                                    if 'Says' not in p and 'The writer' not in p else [4])
        self.upto('seal')
        self.compared()
        work = t._Run(self.out, mz.ec.sha256(self.out/'freeze.json'))
        book, held = self.codebook(), json.loads((self.out/'verdicts.json').read_text())
        got = t.missed(work, t._held(self.out), self.state(), book, {1: list(t.LIST_1), 2: t.prior_list()},
                       {w: {int(n): (v, tuple(its)) for n, (v, its) in held[str(w)].items()} for w in (1, 2)})
        named = got['named'][1, 15]
        self.assertEqual({arm for arm, _, _ in named}, {'D'})
        self.assertIn(('D', 'a', 2), named)

    def test_for_a_only_wins_over_b_from_one_reader(self):
        self.read_by(L='a', D='a')
        got = self.whole()
        self.assertEqual(got['reading'], 'a candidate codebook: 5 roles and 0 marks found by discovery go on, marks '
                                         'from the lists only')
        self.assertTrue(got['only_a'])

    def test_reading_1_says_b_from_one_reader_too(self):
        self.read_by(L='ab', D='a')
        self.upto('groups')
        self.script = ['no'] * 3
        self.stage('sort')
        self.assertEqual(self.stage('read')['reading'], t.READINGS[0] + ', b from one reader')

    # --- the operator's documents

    def test_the_operators_phrases_are_placed_in_the_sealed_codebook_and_change_nothing(self):
        self.upto('seal')
        with self.assertRaisesRegex(SystemExit, 'step F'):
            self.stage('place', 'operator')
        self.compared()
        before = (self.out/'codebook.json').read_bytes()
        answers = {'L': (['greets us warmly', 'loud words', None], ['short and loud', 'nothing', 'funny line'])}
        with mock.patch.object(t, 'operator_answers', return_value=dict(answers=answers, b_from=['L'], documents=2)):
            got = self.stage('place', 'operator')
        self.assertEqual(got['sentences'], 3)
        greets = next(e['number'] for e in self.codebook()['entries'] if e['name'] == 'Kind greets')
        self.assertEqual(got['entries'][str(greets)], dict(L=1))
        self.assertEqual((self.out/'codebook.json').read_bytes(), before)
        self.assertEqual(json.loads((self.out/'results-operator.json').read_text()), got)

    def test_the_operators_answers_are_the_local_readers_with_the_parts_that_stand(self):
        digest = mz.ec.sha256(self.source/'freeze.json')
        for arm in 'LE':
            (self.source/arm).mkdir()
            (self.source/arm/'requests-operator.jsonl').write_text(''.join(json.dumps(dict(
                event='outcome', arm=arm, document=doc, job=job, a=[f'{doc}{job}', None],
                b=['so', 'nothing'] if arm == 'L' else [None, None], freeze_sha256=digest)) + '\n'
                for doc, job in (('y', 0), ('x', 1), ('x', 0))))
        with self.assertRaisesRegex(SystemExit, 'refused'):
            t.operator_answers()
        path = self.source/'results-operator.json'
        results = dict(freeze_sha256=digest, documents=2, readers=readers(L='ab', E='a'),
                       annotators={arm: dict(sentences=6) for arm in 'LE'})
        path.write_text(json.dumps(results))
        got = t.operator_answers()
        self.assertEqual(got['answers']['L'][0], ['x0', None, 'x1', None, 'y0', None])
        self.assertEqual((list(got['answers']), got['b_from']), (['L', 'E'], ['L']))
        path.write_text(json.dumps(results | dict(readers=[])))
        with self.assertRaisesRegex(SystemExit, 'refused.*local reader'):
            t.operator_answers()
        path.write_text(json.dumps(results | dict(annotators={arm: dict(sentences=5) for arm in 'LE'})))
        with self.assertRaisesRegex(SystemExit, 'another number'):
            t.operator_answers()


class ModuleTests(unittest.TestCase):
    def test_the_rows_constants(self):
        self.assertEqual((t.MAKERS, t.CAP, t.PLACE_MAX, t.ATTEMPTS), (dict(G1=G, G2=G2), 1600, 1000, 3))
        self.assertEqual((t.CONTEXT, t.LENGTH, t.SORT_MOST, t.PER_REQUEST), (16384, 40000, 35, 20))
        self.assertEqual((t.TRY_SEEDS, t.PLACE_SEEDS), ((41003, 41004), dict(a=41007, b=41008)))
        self.assertEqual(t.REASONS[:-1], ol.REASONS)
        self.assertEqual((t.KS, list(t.SEEDS)), (dict(a=(30, 45, 60), b=(20, 30, 45)), list(range(10))))
        self.assertEqual((t.LIMITS, t.PRIOR), (dict(role=14, mark=10), dict(role=81, mark=25, neither=22)))
        self.assertEqual(t.MODEL_DIR, Path('/home/dev/.cache/embed-write/models/bge-m3')
                         if Path.home() == Path('/home/dev') else t.MODEL_DIR)
        self.assertEqual(t.LIST_2, REPO/'docs/research/prior-schemes-r313.json')
        self.assertEqual(preregistration.DEFAULT_ROOT/f'{t.GATE}.json', ol.CODEBOOK)

    def test_mv40s_answers_are_taken_in_the_freezes_order_from_each_readers_own_journal(self):
        jobs = [mt.Job(('d1', 's'), (0, 2), None), mt.Job(('d0', 's'), (5, 6), None)]
        plan = ol.Plan({}, jobs, None, [dict(area=2, long=False)] * 2 + [dict(area=1, long=False)])
        answers = {'L': (['x', None, 'y'], [None] * 3), 'D': (['z'] * 3, ['b'] * 3)}
        for reading, want in (('consolidated, b from one reader', ['D']), ('consolidated, for a only (D)', [])):
            with mock.patch.object(ol, '_confirmed', return_value=(plan, 'digest')) as confirmed, \
                    mock.patch.object(ol, '_Run') as work, mock.patch.object(t, 'read_results', return_value=dict(
                        reading=reading, readers=readers(L='a', D='ab'), annotators=dict(
                            L=dict(missing_by_reason=dict(a=1)), D=dict(missing_by_reason=dict(a=1, b='of D'))))), \
                    mock.patch.object(ol, '_collected', side_effect=lambda work, name, arm, jobs: answers[arm]), \
                    mock.patch.object(mz.ec, 'sha256', side_effect=lambda path: str(path.relative_to(t.SOURCE))):
                got = t.annotated('root', 'records')
            self.assertEqual(confirmed.call_args.args, ('root', t.SOURCE, 'records'))
            self.assertEqual([c.args for c in work.call_args_list],
                             [(t.SOURCE/'L', 'digest'), (t.SOURCE/'D', 'digest')])
            self.assertEqual(got['sentences'], [dict(section=['d1', 's'], position=0, area=2),
                                                dict(section=['d1', 's'], position=1, area=2),
                                                dict(section=['d0', 's'], position=5, area=1)])
            self.assertEqual((got['answers'], got['readers'], got['b_from']), (answers, readers(L='a', D='ab'), want))
            self.assertEqual(got['b_missing'], dict(D='of D'))
            self.assertEqual(got['inputs']['journals'], dict(L='L/requests-corpus.jsonl', D='D/requests-corpus.jsonl'))

    def test_what_mv40s_own_read_writes_is_what_this_row_takes(self):
        jobs = [mt.Job(('d1', 's'), (0, 2), None), mt.Job(('d0', 's'), (5, 6), None)]
        rows = [dict(area=2, long=False)] * 2 + [dict(area=1, long=False)]
        plan = ol.Plan({}, jobs, None, rows)
        blank = {x: dict.fromkeys(ol.REASONS, 0) for x in 'ab'}
        for b_of, reading, b_from in (('LD', '', ['L', 'D']), ('D', ', b from one reader', ['D']),
                                      ('', ', for a only', [])):
            with self.subTest(b_of), tempfile.TemporaryDirectory() as tmp, \
                    mock.patch.object(t, 'SOURCE', Path(tmp)), \
                    mock.patch.object(ol, '_confirmed', return_value=(plan, 'digest')), \
                    mock.patch.object(ol, 'COLLAPSE_BAR', 1):
                for arm in 'LD':
                    n = iter('uvw')
                    its = [dict(arm=f'smoke_{arm}', job=0, a=[True] * 2, b=[True if arm in b_of else None] * 2)]
                    for i, job in enumerate(jobs):
                        size = job.chunk[1] - job.chunk[0]
                        its.append(dict(arm=arm, job=i, a=[f'{arm} {next(n)}' for _ in range(size)],
                                        b=['short' if arm in b_of else None] * size))
                    (Path(tmp)/arm).mkdir()
                    (Path(tmp)/arm/'requests-corpus.jsonl').write_text(''.join(json.dumps(dict(
                        event='outcome', missing=blank, from_two_replies=0, cut=False, ids_not_asked=0, model='m',
                        prompt_tokens=1, completion_tokens=1, lease_id='x', freeze_sha256='digest') | x) + '\n'
                        for x in its))
                ol._read({arm: ol._Labels(Path(tmp), 'digest', arm) for arm in ol.READERS}, plan)
                got = t.annotated('root', 'records')
                self.assertTrue(json.loads((Path(tmp)/'results.json').read_text())['reading'].endswith(
                    'consolidated' + reading))
            self.assertEqual([x['reader'] for x in got['readers']], ['L', 'D'])
            self.assertEqual((got['b_from'], list(got['b_missing'])), (b_from, list(b_from)))
            self.assertEqual(got['answers']['D'][0], ['D u', 'D v', 'D w'])
            self.assertEqual(len(t.answers_of(got['answers'], got['b_from'])['b']), 3 * len(b_from))

    def test_the_record_pins_mv40s_freeze_module_and_record_of_d098(self):
        record, other = (json.loads((preregistration.DEFAULT_ROOT/f'{g}.json').read_text()) for g in (t.GATE, ol.GATE))
        self.assertEqual(record['mv40'], dict(
            freeze_sha256=other['freeze_sha256'], module_sha256=mz.ec.sha256(ol.__file__),
            record_sha256=mz.ec.sha256(preregistration.DEFAULT_ROOT/f'{ol.GATE}.json')))
        self.assertEqual(record['reused_sha256']['open_labels.py'], record['mv40']['module_sha256'])
        self.assertIn('D-099', record['why_this_freeze'])

    def test_command_line(self):
        for argv, want in ((['smoke', 'G2'], ('smoke', 'G2')), (['groups'], ('groups', None)),
                           (['place'], ('place', None)),
                           (['place', '--operator'], ('place', 'operator')), (['compare', 'pass'], ('compare', 'pass')),
                           (['read'], ('read', None))):
            with mock.patch.object(t, 'run', return_value=dict(complete=False)) as run, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(t.main(argv), 2)
            self.assertEqual(run.call_args.args, want)
        for argv in ([], ['smoke'], ['smoke', 'L'], ['compare'], ['compare', 'x'], ['label']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                t.main(argv)


class RecordTests(unittest.TestCase):
    def test_the_record_names_this_module_the_review_the_prompts_and_the_rule_in_the_rows_words(self):
        record = preregistration.require_confirmed(t.GATE)
        self.assertEqual(record['module_sha256'], mz.ec.sha256(t.__file__))
        for text in ('D-034', 'strong-model review', "planner's merge", 'No person confirmed it'):
            self.assertIn(text, record['confirmed_by'])
        self.assertEqual((record['row'], record['aliases'], record['prompts'], record['brief'], record['list_1']),
                         ('MV-41', t.MAKERS, t.PROMPTS, t.BRIEF, [dict(c) for c in t.LIST_1]))
        self.assertIn('D-092', record['opt_in'])
        for field in ('input', 'step_a', 'group_numbers', 'step_c', 'what_g_sees', 'filling', 'threshold', 'leads_to',
                      'limits', *('repair_' + x for x in (
                          'no_longer_in_force', 'why', 'readers', 'b_from_one_reader', 'who_makes_it', 'context',
                          'length', 'sort', 'merge', 'place', 'what_counts', 'schema', 'smoke', 'what_follows',
                          'transport', 'caps', 'order', 'operators_documents'))):
            self.assertIn(record[field], the_row(), field)
        for field in ('length', 'context', 'sort_most', 'what_follows', 'seeds', 'smokes', 'makers'):
            self.assertIn(field, record)
        self.assertIn('one and the same', ' '.join(record['settled_after_the_review']))


if __name__ == '__main__':
    unittest.main()
