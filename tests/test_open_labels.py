"""MV-40 on invented documents, planted answers and a loopback reader; no request leaves this machine, and no real
``gq`` is asked."""
from collections import Counter
import contextlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import textwrap
import unittest
from unittest import mock

import numpy as np

from experiments import move_reports as mr
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import open_labels as t
from experiments import preregistration
from tests.test_move_reports import GLIMMER, ON_C2, status
from tests.test_zone_reader_local import FakeServer, models, running_many

REPO = Path(t.__file__).parents[1]
L, E = 'c0.qwen3.8-27b-hq', 'c0.gemma-26b'
OLD_L = 'c0.qwen4-35b-a3b-iq4'  # the first annotator before D-096
NARROW_L = 'c0.qwen3.8-27b'  # the first annotator from D-096 to D-097, sent nothing
THIRD_FREEZE = '2b30fa16a7e14ab3dd4fb8367a1c124d7f6522798bd680f2a7e1810bced9aec4'  # the last one with OLD_L
FOURTH_FREEZE = '93438136264fda4fb5e12626143cd3159fa4e45cced926b333cd9f9c9137d4ec'  # the one with NARROW_L


def the_row():
    text = (REPO/'docs/todo-09-corpus.md').read_text()
    return text[text.index('- [ ] **MV-40**'):text.index('- [ ] **MV-41**')]


def section(n, index=0):
    return dict(sentences=[f'{index}-{k}' for k in range(n)], paragraphs=[0], index=index)


def view_of(n, word='Kettle', heading='Glazes'):
    text = [f'{word} thing {k}.' for k in range(n)]
    return dict(heading=heading, paragraphs=[dict(text=' '.join(text) + ' Unframed.', frame=text)])


# --- the draw -----------------------------------------------------------------------------------------------------

class CutTests(unittest.TestCase):
    def test_a_section_is_cut_at_the_rows_positions(self):
        for n, want in ((5, [(0, 5)]), (25, [(0, 25)]), (26, [(0, 26)]), (29, [(0, 29)]), (31, [(0, 16), (16, 31)]),
                        (50, [(0, 25), (25, 50)]), (51, [(0, 17), (17, 34), (34, 51)]), (61, [(0, 20), (20, 41), (41, 61)])):
            self.assertEqual(t.cut(n), want)
        self.assertEqual(len(t.cut(30)), 2)  # 1.5 goes to the even number, 2
        self.assertEqual(len(t.cut(50)), 2)  # and so does 2.5
        self.assertEqual(len(t.cut(70)), 4)  # and 3.5 goes to 4

    def test_a_stretch_is_asked_in_near_equal_requests_the_longer_first(self):
        for (start, end), sizes in (((0, 21), [7, 7, 7]), ((4, 14), [10]), ((10, 21), [6, 5]), ((0, 25), [9, 8, 8]),
                                    ((3, 8), [5]), ((0, 29), [10, 10, 9])):
            got = t.requests(start, end)
            self.assertEqual([b - a for a, b in got], sizes)
            self.assertEqual([a for a, _ in got] + [end], [start] + [b for _, b in got])


def by_hand(pool, sizes, area_of):
    """The row's split and order, written a second time with plain lists and pops."""
    rng = np.random.default_rng(40001)
    shuffle = lambda xs: [xs[i] for i in rng.permutation(len(xs))]
    areas = sorted({area_of[d] for d, _ in pool})
    halves = ({}, {})
    for area in areas:
        for i, doc in enumerate(shuffle(sorted({d for d, _ in pool if area_of[d] == area}))):
            halves[i % 2].setdefault(area, []).append(doc)
    orders = []
    for half in halves:
        left = {doc: shuffle([(key, a, b) for key in sorted(k for k in pool if k[0] == doc) for a, b in t.cut(sizes[key])])
                for area in areas for doc in sorted(half.get(area, []))}
        turn = {area: shuffle(sorted(half.get(area, []))) for area in areas}
        given, order = Counter(), []
        while any(left.values()):
            for area in areas:
                docs = [d for d in turn[area] if left[d]]
                if docs:
                    doc = min(docs, key=lambda d: given[d])  # min keeps the first of equals
                    given[doc] += 1
                    order.append(left[doc].pop())
        orders.append(order)
    return dict(zip(('discovery', 'test'), orders))


class DrawTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.area_of = {f'd{i:02d}': 'cab'[i % 3] for i in range(17)}
        self.sections = {(d, f's{j}'): section(int(rng.integers(5, 95)), j) for d in reversed(self.area_of)
                         for j in range(1 + int(d[1:]) % 4)}
        self.sizes = {k: len(s['sentences']) for k, s in self.sections.items()}

    def test_the_whole_order_of_each_half_is_the_rows(self):
        got = t.orders(list(self.sections), self.sizes, self.area_of)
        self.assertEqual(got, by_hand(sorted(self.sections), self.sizes, self.area_of))
        self.assertEqual(got, t.orders(sorted(self.sections), self.sizes, self.area_of))  # whatever order comes in
        every = [x for order in got.values() for x in order]
        self.assertEqual(sorted(every), sorted((k, a, b) for k, n in self.sizes.items() for a, b in t.cut(n)))

    def test_no_document_is_in_both_halves_and_every_area_is_in_each(self):
        got = t.orders(list(self.sections), self.sizes, self.area_of)
        docs = {half: {key[0] for key, _, _ in order} for half, order in got.items()}
        self.assertFalse(docs['discovery'] & docs['test'])
        self.assertEqual(docs['discovery'] | docs['test'], set(self.area_of))
        for half in docs.values():
            self.assertEqual({self.area_of[d] for d in half}, set('abc'))

    def test_the_draw_stops_inside_a_round_as_soon_as_the_sentences_are_there(self):
        order = [(('d', 's'), 0, 10), (('e', 's'), 0, 5), (('f', 's'), 0, 7), (('g', 's'), 0, 9)]
        self.assertEqual(t.drawn(order, 15), order[:2])
        self.assertEqual(t.drawn(order, 16), order[:3])
        with self.assertRaisesRegex(SystemExit, 'sentences'):
            t.drawn(order, 32)


class EarlierTests(unittest.TestCase):
    def test_every_section_an_earlier_freeze_names_is_found(self):
        pair = lambda i: ['doc', f's{i}']
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        made = {name: {field: [] for field in fields} for name, fields in t.EARLIER.items()}
        made['zones-r313'] = dict(development=[pair(0)], main=[pair(1), pair(2)], reread=[pair(1)])
        made['sq06-r313'] |= dict(draw=[dict(section=pair(3), neighbour=pair(4), sentences=9)],
                                  smoke=dict(section=pair(5), neighbour=pair(6)))
        made['mv22-r313'] |= dict(sections=[dict(drawn=1, key=pair(7))])
        made['mv27-r313'] |= dict(sections=[dict(section=pair(8), order=['O', 'N'])], smoke=pair(9))
        for name, value in made.items():
            (root/'moves'/name).mkdir(parents=True)
            (root/'moves'/name/'freeze.json').write_text(json.dumps(value))
        got, digests = t.earlier(root)
        self.assertEqual(got, {tuple(pair(i)) for i in range(10)})
        self.assertEqual(digests['sq06-r313'], mz.ec.sha256(root/'moves/sq06-r313/freeze.json'))
        self.assertEqual(set(digests), set(t.EARLIER))
        del made['mv36-r313']['sections']
        (root/'moves/mv36-r313/freeze.json').write_text(json.dumps(made['mv36-r313']))
        with self.assertRaisesRegex(SystemExit, 'mv36-r313.*sections'):
            t.earlier(root)

    def test_the_rows_of_the_rule_are_named_and_mv37_is_not(self):
        self.assertEqual(set(t.EARLIER), {f'{x}-r313' for x in (
            'zones', 'zones2', 'mv20', 'sq06', 'mv22', 'mv26', 'mv27', 'mv28', 'mv32', 'mv33', 'mv35', 'mv36')})


# --- the prompt ---------------------------------------------------------------------------------------------------

class PromptTests(unittest.TestCase):
    WORDS = dict(zip(t.STEMS, (
        'apparatus', 'orients', 'describes', 'explained', 'explanation', 'reports', 'supported', 'qualifies',
        'conclusion', 'set-up', 'set up', 'methods', 'results', 'limited', 'counterpoint', 'reference', 'hedging',
        'booster', 'cite', 'cites', 'cited', 'citing', 'citation', 'citations', 'sources', 'quantified', 'evaluates',
        'unsupported', 'overreaching', 'recommends', 'sequence', 'timelines', 'causal', 'claims', 'illustrates',
        'assumption'), strict=True))

    def test_the_prompt_is_the_rows_byte_for_byte(self):
        block = re.search(r'```text\n(.*?)\n    ```', the_row(), re.S)[1]
        self.assertEqual(t.PROMPT, textwrap.dedent(block))

    def test_the_stems_are_the_rows(self):
        listed = re.search(r'is any ending\): (.*?)\. \*other\*', the_row(), re.S)[1]
        self.assertEqual(list(t.STEMS), listed.split(', '))

    def test_the_prompt_as_sent_is_the_template_over_mv20s_display(self):
        view = view_of(12)
        got = t.prompt(view, (3, 6))
        old = mt._prompt(view, (3, 6), 'INVENTORY', 'L')
        items = old[old.index('Heading: Glazes'):]
        self.assertEqual(got, t.PROMPT.replace('{items}', items))
        self.assertIn('1. SENTENCE: Kettle thing 3.\n2. SENTENCE: Kettle thing 4.\n3. SENTENCE: Kettle thing 5.', got)
        self.assertNotIn('4. SENTENCE', got)
        self.assertNotIn('INVENTORY', got)

    def test_what_is_tested_is_the_prompt_as_sent_less_the_sections_text(self):
        view = view_of(4, word='Method', heading='Results')
        sent = t.prompt(view, (1, 4))
        for text in (view['paragraphs'][0]['text'], *view['paragraphs'][0]['frame'][1:], 'Results'):
            self.assertIn(text, sent)
            sent = sent.replace(text, '')
        self.assertEqual(t.own_words(3), sent)

    def test_the_word_test_passes_on_the_prompt_and_fails_on_each_stem(self):
        for n in range(1, 11):
            self.assertEqual(t.hits(t.own_words(n)), [])
        for stem, word in self.WORDS.items():
            for shown in (word, word.upper(), f'({word}),'):
                with self.subTest(stem=stem, shown=shown):
                    self.assertEqual(t.hits(f'{t.own_words(2)} {shown} end'), [stem])
        self.assertEqual(t.hits('setup'), ['set-?up'])
        self.assertEqual(t.hits('other because unlimited resource recite asset upper'), [])

    def test_the_freeze_refuses_a_prompt_that_fails_the_word_test(self):
        with mock.patch.object(t, 'PROMPT', t.PROMPT + ' Name the claim.'), self.assertRaisesRegex(SystemExit, 'claim'):
            t.check_words()


# --- parsing ------------------------------------------------------------------------------------------------------

class ParseTests(unittest.TestCase):
    def one(self, *lines, n=1):
        return t.parse('\n'.join(lines), n)

    def test_plain_lines_in_any_order(self):
        self.assertEqual(self.one('2b: nothing', '1a: gives a step', '', '2a: names a part', '1b: is short', n=2),
                         (['gives a step', 'names a part'], ['is short', 'nothing']))

    def test_list_marks_and_bold_around_the_label_are_allowed(self):
        for line in ('1a: gives a step', '  1a:gives a step', '- 1a: gives a step', '* 1a: gives a step',
                     '• 1a: gives a step', '1. 1a: gives a step', '**1a:** gives a step', '**1a**: gives a step',
                     '- **1a:** gives a step', '* **1a: gives a step**', '__1a:__ gives a step', '1a : gives a step'):
            with self.subTest(line):
                self.assertEqual(self.one(line)[0], ['gives a step'])
        self.assertEqual(self.one('**1a:** gives **one** step')[0], ['gives **one** step'])
        self.assertEqual(self.one('**1a**: **gives** one step')[0], ['**gives** one step'])

    def test_a_doubled_or_missing_line_is_missing(self):
        self.assertEqual(self.one('1a: x one', '1b: y', '1a: x one', '2b: z', n=3), ([None] * 3, ['y', 'z', None]))

    def test_other_lines_are_no_answer(self):
        for line in ('a: gives a step', '1: gives a step', '1c: gives a step', '11a: gives a step', '0a: gives a step',
                     'So 1a: gives a step', '1a gives a step', '1a:', '1a: -', '**1a:** **'):
            with self.subTest(line):
                self.assertEqual(self.one(line), ([None], [None]))

    def why(self, *lines, n=1):
        """Each reason's count, the ones of none left out."""
        return {x: {k: v for k, v in its.items() if v} for x, its in t.missing('\n'.join(lines), n).items()}

    def test_each_reason_of_a_line_that_did_not_parse(self):
        good = '1a: gives a step'
        for lines, want in (
                (['1b: x', '1b: x'], 'doubled'), (['1b: -', '1b:'], 'doubled'),
                (['1b: x', '**1b:** x', '1 b: x'], 'doubled'),
                (['1b:'], 'empty'), (['1b: -'], 'empty'), (['- **1b:** **'], 'empty'), (['1b: ...', '1 b: x'], 'empty'),
                (['1 b: x'], 'another form'), (['1b x'], 'another form'), (['1: x'], 'another form'),
                (['1. x'], 'another form'), (['- **1** x'], 'another form'), (['* 1) b: x'], 'another form'),
                (['1c: x'], 'another form'), (['1. 1b x'], 'another form'), (['**2.** 1b x'], 'another form'),
                (['1B: x'], 'another form'), (['1. SENTENCE: x'], 'another form'),
                ([], 'no line'), (['b: x'], 'no line'), (['11b: x'], 'no line'), (['2b: x'], 'no line'),
                (['So 1b: x'], 'no line'), (['2. 11 x'], 'no line')):
            with self.subTest(lines=lines):
                self.assertEqual(self.why(good, *lines), dict(a={}, b={want: 1}))
        self.assertEqual(self.why(good, '1b: nothing'), dict(a={}, b={}))

    def test_a_line_with_the_number_alone_counts_for_both_letters_only_where_both_are_missing(self):
        self.assertEqual(self.why('1: x'), dict(a={'another form': 1}, b={'another form': 1}))
        self.assertEqual(self.why('1: x', '1b: y'), dict(a={'another form': 1}, b={}))
        self.assertEqual(self.why('1: x', '1a:', '1b: y', '1b: z'), dict(a={'empty': 1}, b={'doubled': 1}))

    def test_the_reasons_are_the_rows_and_add_up_to_the_lines_that_did_not_parse(self):
        for reason in t.REASONS:
            self.assertIn(f'*{reason}*', the_row())
        rng = np.random.default_rng(3)
        shapes = ('{n}{x}: ok', '{n}{x}:', '{n} {x}: ok', '**{n}{x}:** ok', '{n}. ok', '- {n}{x} ok', '', '{n}c: ok')
        for _ in range(200):
            n = int(rng.integers(1, 11))
            reply = '\n'.join(shapes[rng.integers(len(shapes))].format(n=rng.integers(1, 13), x='ab'[rng.integers(2)])
                              for _ in range(25))
            got = t.missing(reply, n)
            self.assertEqual([list(its) for its in got.values()], [list(t.REASONS)] * 2)
            self.assertEqual([sum(its.values()) for its in got.values()], [x.count(None) for x in t.parse(reply, n)])

    def test_a_long_run_of_marks_is_read_at_once(self):
        self.assertEqual(self.why('*' * 5000 + 'x', '* ' * 2000 + 'x', '1. ' * 2000 + 'x')['b'], {'another form': 1})

    def test_a_long_answer_is_kept_whole(self):
        long = ' '.join(f'w{i}' for i in range(40))
        self.assertEqual(self.one(f'1a: {long}')[0], [long])

    def test_the_normal_form_and_nothing(self):
        self.assertEqual(t.normal('  Gives the ﬁrst step, (no. 2)\tof  it’s kind! '), 'gives the first step no of its kind')
        for text in ('nothing', 'Nothing.', "'nothing'", ' NOTHING  notable!'):
            self.assertTrue(t.is_nothing(text))
        for text in ('nothing much', 'notable', '', 'nothing is notable'):
            self.assertFalse(t.is_nothing(text))


def good(n, change=None):
    """The lines of a reply to n sentences that parses whole, some of them replaced: {index: its new lines}."""
    lines = [f'{i}{x}: {x} of it' for i in range(1, n + 1) for x in 'ab']
    return [y for at, x in enumerate(lines) for y in (change or {}).get(at, [x])]


# Replies to eight sentences, in invented words: their lines, the entries that differ from a whole reply's, the doubled
# numbers and letters, and whether the smoke passes, which is what the module before point (d) said of each.
WHOLE = [f'{i}{x}' for i in range(1, 9) for x in 'ab']
SHAPES = dict(
    whole=(good(8), WHOLE, [], True),
    equal_twice=(good(8, {5: ['3b: Wobbly, blue!', '**3b:** wobbly blue']}), WHOLE[:5] + ['3b'] * 2 + WHOLE[6:],
                 [dict(line='3b', equal=True, nothing=[False, False])], False),
    wrong_number=(good(8, {5: ['3b: wobbly'], 7: ['3b: plonk']}), WHOLE[:7] + ['3b'] + WHOLE[8:],
                  [dict(line='3b', equal=False, nothing=[False, False])], False),
    nothing_twice=(good(8, {5: ['3b: nothing', '3b: Nothing notable.'], 7: []}),
                   WHOLE[:5] + ['3b'] * 2 + WHOLE[6:7] + WHOLE[8:],
                   [dict(line='3b', equal=False, nothing=[True, True])], False),
    nothing_once=(good(8, {5: ['3b: nothing', '3b: plonk']}), WHOLE[:5] + ['3b'] * 2 + WHOLE[6:],
                  [dict(line='3b', equal=False, nothing=[True, False])], False),
    another_form=(good(8, {5: ['3 b: wobbly']}), WHOLE[:5] + ['3?'] + WHOLE[6:], [], False),
    other_lines=(['Wobbly plonk follows:', '', '  ', *good(8), '---'], ['-', *WHOLE, '-'], [], True),
    empty_b=(good(8, {5: ['3b: -']}), WHOLE[:5] + ['3b0'] + WHOLE[6:], [], True),
    empty_a=(good(8, {4: ['3a:']}), WHOLE[:4] + ['3a0'] + WHOLE[5:], [], False),
    a_figure=(['1987 plonks wobbled', '1987a: plonk', '1987b:', '17a: plonk', '0a: plonk', '16a: plonk', '16 plonks',
               *good(8)], ['#?', '#a', '#b0', '#a', '#a', '16a', '16?', *WHOLE],
              [], True),
    a_figure_doubled=(['1987a: plonk', '17b: plonk', *good(8), '1987a: nothing'], ['#a', '#b', *WHOLE, '#a'],
                      [dict(line='#a', equal=False, nothing=[False, True])], True),
    b_behind_a=(good(8, {4: ['3a: plonk 3b : wobbly'], 5: []}), WHOLE[:4] + ['3a[3b]'] + WHOLE[6:], [], True),
    b_in_brackets=(good(8, {5: ['(3b: wobbly)']}), WHOLE[:5] + ['-[3b]'] + WHOLE[6:], [], True),
    b_after_its_number=(good(8, {5: ['3 - 3b: wobbly']}), WHOLE[:5] + ['3?[3b]'] + WHOLE[6:], [], False),
    both_on_one_line=(good(8, {4: ['Plonk 3a: x 3b: y 11b: z 1987a: z 3c: z'], 5: []}),
                      WHOLE[:4] + ['-[3a 3b]'] + WHOLE[6:], [], False),
    nothing_at_all=([], [], [], False))


class ShapeTests(unittest.TestCase):
    """Point (d) of the planner's decision of part 259 (D-095): the reply's form, and none of its words."""

    def test_the_shape_of_each_reply(self):
        for name, (lines, entries, doubled, _) in SHAPES.items():
            with self.subTest(name):
                self.assertEqual(t.shape('\n'.join(lines), 8), dict(
                    entries=entries, entries_in_all=len(entries), doubled=doubled))

    def test_the_first_200_entries_are_kept_with_the_count_of_all_and_every_doubled_line(self):
        got = t.shape('\n'.join(['plonk'] * 199 + ['1a: x', '1b: y', *['wobbly'] * 100, '1b: y']), 10)
        self.assertEqual((got['entries'], got['entries_in_all']), (['-'] * 199 + ['1a'], 302))
        self.assertEqual(got['doubled'], [dict(line='1b', equal=True, nothing=[False, False])])

    def test_a_number_is_written_from_1_to_twice_the_sentences_asked_and_a_tag_to_those_asked(self):
        for n in (1, 5, 10):
            for number, want in ((0, '#'), (1, '1'), (2 * n, str(2 * n)), (2 * n + 1, '#')):
                self.assertEqual(t.shape(f'{number}a: x\n{number} x', n)['entries'], [f'{want}a', f'{want}?'])
            got = t.shape(f'x {n}a: x {n + 1}a: x 0b: x 1{"0" * 5000}a:', n)
            self.assertEqual(got['entries'], [f'-[{n}a]'])

    def test_a_further_tag_is_the_rows_number_letter_colon_alone(self):
        for text, want in (('x 5b: y', '-[5b]'), ('x 5b  : y', '-[5b]'), ('x **5b:** y', '-[5b]'), ('x"5b:"', '-[5b]'),
                           ('x 5 b: y', '-'), ('x 5b y', '-'), ('x 5B: y', '-'), ('x **5b**: y', '-'), ('x 15b: y', '-'),
                           ('1a: x 5b: y 5b: z', '1a[5b 5b]'), ('1a: 5b:', '1a[5b]'), ('1a: x 5b, y', '1a')):
            with self.subTest(text):
                self.assertEqual(t.shape(text, 10)['entries'], [want])

    def test_the_entries_are_the_parsers_own_lines(self):
        rng = np.random.default_rng(4)
        parts = ('{n}{x}: ok', '{n}{x}:', '{n} {x}: ok', '**{n}{x}:** ok', '{n}. ok', '- {n}{x} ok', '', 'ok', '{n}c: ok')
        for _ in range(200):
            reply = '\n'.join(parts[rng.integers(len(parts))].format(n=rng.integers(1, 21), x='ab'[rng.integers(2)])
                              for _ in range(30))
            got, (found, others) = t.shape(reply, 10), t._found(reply)
            self.assertEqual(Counter(e.removesuffix('0') if re.search('[ab]0$', e) else e for e in got['entries']
                                     if e[-1] in 'ab0'), Counter({f'{n}{x}': len(its) for (x, n), its in found.items()}))
            self.assertEqual({int(e[:-1]) for e in got['entries'] if e.endswith('?')}, others)
            self.assertEqual({d['line']: len(d['nothing']) for d in got['doubled']},
                             {f'{n}{x}': len(its) for (x, n), its in found.items() if len(its) > 1})

    def test_the_rows_words(self):
        for text in ('(`-[5b]`, `5a[5b]`)', 'The first 200 entries are kept', '1 to twice the sentences asked'):
            self.assertIn(text, the_row())
        self.assertEqual(t.SHAPE_ENTRIES, 200)


# --- figures and readings -----------------------------------------------------------------------------------------

def distinct(n):
    letters = 'abcdefghijklmnopqrstuvwxyz'
    return [f'{letters[i % 26]}{letters[i // 26 % 26]} thing' for i in range(n)]


class FigureTests(unittest.TestCase):
    def test_counts_shares_and_medians(self):
        a = ['Gives a step.', 'gives a step', 'names one part here', None, 'gives ' * 13]
        b = ['nothing', 'Nothing notable.', None, 'is short', 'is short!']
        got = t.figures(a, b)
        self.assertEqual((got['sentences'], got['answered_a'], got['answered_b']), (5, 4, 4))
        self.assertEqual((got['without_a'], got['nothing'], got['nothing_or_missing']), (1 / 5, 2 / 4, 3 / 5))
        self.assertEqual((got['distinct_a'], got['distinct_b']), (3, 1))
        self.assertEqual((got['median_words_a'], got['median_words_b']), (3.5, 2))
        self.assertEqual((got['over_12_words_a'], got['over_12_words_b']), (1, 0))
        self.assertEqual(got['ten_phrases_a'], 4 / 5)
        self.assertEqual((got['ten_first_words_a'], got['ten_first_words_b']), (4 / 5, 4 / 5))
        self.assertEqual(t.figures([], [])['sentences'], 0)
        json.dumps([got, t.figures([], []), t.figures([None], [None])], allow_nan=False)

    def test_the_ten_most_frequent_are_ten(self):
        a = [p for p in distinct(12) for _ in range(5)]
        self.assertEqual(t.figures(a, a)['ten_phrases_a'], 50 / 60)
        self.assertEqual(t.figures([f'{p} {i}' for i, p in enumerate(a)], a)['ten_phrases_a'], 50 / 60)

    def both(self, a, b, good=None):
        good = good or (distinct(100), distinct(100))
        return [t.decide(dict(L=t.figures(*x), E=t.figures(*y))) for x, y in (((a, b), good), (good, (a, b)))]

    def test_every_reading_at_its_bar_for_either_annotator_in_order(self):
        d = distinct(100)
        canned = lambda n: d[:10] * (n // 10) + distinct(200)[100:200 - n]
        cases = [(d, d, 3), (d[:90] + [None] * 10, d, 3), (d[:89] + [None] * 11, d, 1), (canned(60), d, 3),
                 (canned(70), d, 2), ([None] * 11 + ['same'] * 89, d, 1)]
        for a, b, number in cases:
            for got in self.both(a, b):
                with self.subTest(number=number):
                    self.assertEqual(got['number'], number)
                    self.assertTrue(got['reading'].startswith(t.READINGS[number - 1]))
                    self.assertEqual(got['leads_to'], t.LEADS_TO[number - 1])
                    self.assertEqual(got['qualifier'], t.QUALIFIER)
        self.assertIn('L', self.both(d[:80] + [None] * 20, d)[0]['reading'][len(t.READINGS[0]):])
        self.assertIn('E', self.both(d[:80] + [None] * 20, d)[1]['reading'][len(t.READINGS[0]):])

    def test_for_a_only(self):
        d = distinct(100)
        for b, only in ((['nothing'] * 95 + d[:5], False), (['nothing'] * 90 + [None] * 6 + d[:4], True),
                        ([None] * 100, True)):
            for got in self.both(d, b):
                self.assertEqual((got['number'], 'for a only' in got['reading']), (3, only))

    def test_the_readings_in_the_rows_words(self):
        row = the_row()
        for text in t.READINGS:
            self.assertIn(f'"{text}"', row)
        self.assertIn(f'"{t.QUALIFIER}"', row)

    def test_per_area_numbered_and_long_sections_apart(self):
        rows = [dict(area=x, long=y) for x, y in ((1, False), (1, True), (2, True))]
        got = t.summarize(rows, dict(L=(['x y', None, 'z'], ['nothing'] * 3), E=(['p', 'q', 'r'], [None] * 3)))
        one = got['annotators']['L']
        self.assertEqual((one['all']['sentences'], one['areas'][0]['area'], one['areas'][0]['answered_a']), (3, 1, 1))
        self.assertEqual((one['long_sections']['sentences'], one['other_sections']['sentences']), (2, 1))
        self.assertEqual(got['annotators']['E']['areas'][1]['answered_a'], 1)


# --- the stages ---------------------------------------------------------------------------------------------------

MINE = {'L': ('aaaaaaaa01', 'granted', f'llm={L}'), 'E': ('aaaaaaaa01', 'granted', f'llm={E}')}
SIZES = (12, 4, 31, 45, 7)  # the second is under 5 sentences, the third and fourth are cut, the last was read before


class StageTests(unittest.TestCase):
    """The real freeze, sending and reading code on files: six documents of two areas, each of one earlier section and
    three free ones, a loopback endpoint whose card holds what the last request loaded, and invented ``gq`` text."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out, self.record = self.root/'moves/mv40', self.root/'open_labels.json'
        self.sections, self.views, area = {}, {}, {}
        for d in range(8):
            doc = f'd{d}'
            area[doc] = 'Pottery' if d % 2 else 'Baking'
            for i, n in enumerate(SIZES):
                text = [f'Kettle {doc} {i} thing {k}.' for k in range(n)]
                self.sections[doc, f's{i}'] = section(n, i)
                self.views[doc, f's{i}'] = dict(heading='Glazes', paragraphs=[
                    dict(text=' '.join(text) + ' Unframed.', frame=text)])
        self.views['d0', 's0']['paragraphs'].append(dict(text='word ' * 7000, frame=[]))  # too long
        paths = {k: self.root/k for k in ('frame.jsonl', 'inventory')}
        paths['frame.jsonl'].write_text(''.join(json.dumps(dict(doc_id=d, area=a)) + '\n' for d, a in area.items()))
        paths['inventory'].write_text('{}')
        rec = {'inputs': {k: dict(path=str(p), sha256=mz.ec.sha256(p)) for k, p in paths.items()}}
        for name, fields in t.EARLIER.items():
            (self.root/'moves'/name).mkdir(parents=True)
            held = [[f'd{d}', 's4'] for d in range(8)]
            (self.root/'moves'/name/'freeze.json').write_text(json.dumps({f: held for f in fields}))
        patch = lambda *a, **k: self.enterContext(mock.patch.object(*a, **k))
        patch(mz, '_stage_setup', return_value=(rec, dict(record_sha256='fixture'), self.sections, paths))
        self.real_views = mz.section_views
        patch(mz, 'section_views', side_effect=lambda root, record, sections, keys: {k: self.views[k] for k in keys})
        self.unpatched = t.operator_documents
        patch(t, 'TARGETS', dict(discovery=80, test=40))
        seen = {}
        with mock.patch.object(t.ms, '_same', side_effect=lambda what, got, want: seen.update({what: got})):
            t._build(self.root)
        patch(t, 'POPULATION', seen['population'])
        patch(t, 'JOBS', seen['first request'])
        self.on_main = t.ms.on_main
        self.merged = patch(t.ms, 'on_main', return_value=True)
        self.codebook = self.root/'open_codebook.json'
        self.codebook.write_text('{}')
        patch(t, 'CODEBOOK', self.codebook)
        self.enterContext(mock.patch.dict(os.environ, GQ_LEASE='aaaaaaaa01'))
        self.leases = None
        self.status = patch(mr, '_gq_status', side_effect=lambda: status(*(
            self.leases if self.leases is not None else [(MINE['L'][0], 'granted', f'llm={L} llm={E}')])))
        self.server = self.enterContext(FakeServer())
        patch(mt, 'BASE', self.server.base)
        self.card, self.script, self.tokens = [(GLIMMER, 'ready')], [], 10 ** 6
        self.server.route('GET', '/v1/models', models(L, E, GLIMMER))
        self.server.route('GET', '/running', lambda srv, req: running_many(*self.card, (ON_C2, 'ready'))(srv, req))
        self.server.route('POST', '/v1/chat/completions', self.answer)

    @staticmethod
    def asked(prompt):
        return re.findall(r'^(\d+)\. SENTENCE: (?!Lay the two|The bag holds)(.*)$', prompt, re.M)

    def reply(self, prompt, drop=()):
        lines = [f'{n}{x}: {x} of {text}' for n, text in self.asked(prompt) for x in 'ab']
        return '\n'.join(line for i, line in enumerate(lines) if i not in drop)

    def answer(self, srv, req):
        got = self.script.pop(0) if self.script else {}
        if isinstance(got, int):
            return got, {}, {}
        if got == 'broken':
            raise ConnectionError  # the server closes the connection without a reply
        self.card = [(req['body']['model'], 'ready')]
        content = got if isinstance(got, str) else self.reply(req['body']['messages'][0]['content'], got.get('drop', ()))
        finish = 'stop' if isinstance(got, str) else got.get('finish', 'stop')
        usage = {} if self.tokens is None else dict(usage=dict(prompt_tokens=self.tokens))
        return 200, {'choices': [{'message': {'content': content}, 'finish_reason': finish}]} | usage, {}

    def prepare(self):
        frozen = t.freeze(self.root, self.out)
        self.confirm()
        return frozen

    def confirm(self, **overrides):
        self.record.write_text(json.dumps(dict(
            gate='open_labels', aliases=dict(L=L, E=E), opt_in='MV-40 under D-092', confirmed_by='fixture',
            threshold='test', metric='test', confirmed_at='2026-12-13T00:00:00Z',
            freeze_sha256=mz.ec.sha256(self.out/'freeze.json'), module_sha256=mz.ec.sha256(t.__file__)) | overrides))

    def stage(self, stage, arm=None, folder=None):
        return t.run(stage, arm, self.root, self.out, self.root, folder=folder)

    def smokes(self):
        self.stage('smoke', 'L')
        self.stage('smoke', 'E')

    def journal(self, arm=None, bucket='corpus'):
        path = self.out/f'requests-{bucket}.jsonl'
        rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
        return [r for r in rows if arm is None or r['arm'] == arm]

    def sent(self, arm=None, bucket='corpus'):
        return [e['job'] for e in self.journal(arm, bucket) if e['event'] == 'sent']

    # --- freeze

    def test_freeze_holds_the_plan_both_whole_orders_and_no_text_and_sends_nothing(self):
        frozen = self.prepare()
        free = [(f'd{d}', f's{i}') for d in range(8) for i in (0, 2, 3) if (d, i) != (0, 0)]
        sizes = {k: len(self.sections[k]['sentences']) for k in free}
        want = by_hand(free, sizes, {f'd{d}': 'Pottery' if d % 2 else 'Baking' for d in range(8)})
        for half, target in (('discovery', 80), ('test', 40)):
            got = [(tuple(x['section']), x['start'], x['end']) for x in frozen[half]['order']]
            self.assertEqual(got, want[half])
            n = frozen[half]['drawn']
            self.assertEqual(got[:n], t.drawn(want[half], target))
            self.assertLess(n, len(got))
        self.assertEqual(frozen['row'], 'MV-40')
        self.assertEqual(frozen['population'], t.POPULATION)
        self.assertEqual(frozen['population']['too_long'], [7000 + 12 * 5 + 2])
        jobs = [(k, c) for k, a, b in t.drawn(want['discovery'], 80) for c in t.requests(a, b)]
        self.assertEqual(frozen['first_requests'], dict(L=len(jobs), E=len(jobs)))
        self.assertEqual(frozen['prompts_sha256']['annotate'],
                         mt._digest(mt.Job(None, None, t.prompt(self.views[k], c)) for k, c in jobs))
        self.assertEqual(frozen['local']['E'], dict(base=self.server.base, alias=E, timeout=900, max_tokens=16384,
                                                    temperature=0, presence_penalty=0))
        self.assertEqual(frozen['local']['L'], frozen['local']['E'] | dict(alias=L))
        self.assertEqual((frozen['cap'], frozen['attempts'], frozen['seed']), (1000, 3, 40001))
        self.assertEqual(frozen['attempts_under_earlier_freezes'], 3)
        self.assertEqual(frozen['earlier_sha256'].keys(), t.EARLIER.keys())
        self.assertEqual(frozen['module_sha256'], mz.ec.sha256(t.__file__))
        for word in ('Kettle', 'Glazes', ' thing', 'Unframed', 'Pottery', 'Baking'):
            self.assertNotIn(word, (self.out/'freeze.json').read_text())
        with self.assertRaisesRegex(SystemExit, 'exists'):
            t.freeze(self.root, self.out)
        self.assertFalse(self.server.srv.requests)
        self.status.assert_not_called()

    def test_no_section_of_an_earlier_draw_is_in_either_half(self):
        frozen = self.prepare()
        used = {tuple(x['section']) for half in ('discovery', 'test') for x in frozen[half]['order']}
        self.assertFalse({k for k in used if k[1] in ('s4', 's1')})
        self.assertNotIn(('d0', 's0'), used)

    def test_freeze_stops_on_another_count(self):
        for change in (dict(pool=dict(sections=1)), dict(longest_kept=1),
                       dict(discovery=t.POPULATION['discovery'] | dict(stretches=1))):
            with mock.patch.object(t, 'POPULATION', t.POPULATION | change), self.assertRaisesRegex(SystemExit, 'counts'):
                t.freeze(self.root, self.out)
        with mock.patch.object(t, 'JOBS', 5), self.assertRaisesRegex(SystemExit, 'counts'):
            t.freeze(self.root, self.out)
        self.assertFalse(self.out.exists())

    def test_a_view_that_lost_a_sentence_stops_the_freeze(self):
        for d in range(8):
            for i in (0, 2, 3):
                self.views[f'd{d}', f's{i}']['paragraphs'][0]['frame'].pop()
        with self.assertRaisesRegex(SystemExit, 'number of sentences'):
            t.freeze(self.root, self.out)

    # --- refusals

    EVERY = (('smoke', 'L'), ('smoke', 'E'), ('annotate', 'L'), ('annotate', 'E'), ('read', None))

    def test_every_stage_refuses_without_the_record_on_main_the_freeze_or_this_module(self):
        self.prepare()
        for stage in self.EVERY:
            self.record.unlink()
            with self.assertRaisesRegex(SystemExit, 'open_labels'):
                self.stage(*stage)
            for wrong in (dict(opt_in='D-019'), dict(aliases=dict(L=L)), dict(aliases=dict(L=OLD_L, E=E)),
                          dict(aliases=dict(L=NARROW_L, E=E)),
                          dict(freeze_sha256='x'),
                          dict(module_sha256='x'), dict(confirmed_by='')):
                self.confirm(**wrong)
                with self.subTest(stage, **wrong), self.assertRaisesRegex(SystemExit, 'refused'):
                    self.stage(*stage)
            self.confirm()
            self.merged.side_effect = lambda path: path != self.record
            with self.assertRaisesRegex(SystemExit, 'record is not merged'):
                self.stage(*stage)
            self.merged.side_effect = None
            with mock.patch.object(t, 'CAP', 10), self.assertRaisesRegex(SystemExit, 'rebuilt'):
                self.stage(*stage)
        self.assertFalse(self.server.srv.requests)
        self.assertFalse(list(self.out.glob('requests*')))

    def test_the_records_merge_is_checked_byte_for_byte(self):
        repo = self.root/'repo'
        git = lambda *a: subprocess.run(['git', '-c', 'user.name=x', '-c', 'user.email=x@example.org', *a], cwd=repo,
                                        check=True, capture_output=True)
        repo.mkdir()
        git('init')
        path = repo/'open_labels.json'
        path.write_text('{}\n')
        self.assertFalse(self.on_main(path))
        git('add', '.')
        git('commit', '-m', 'x')
        git('update-ref', 'refs/remotes/origin/main', 'HEAD')
        self.assertTrue(self.on_main(path))
        path.write_text('{} \n')
        self.assertFalse(self.on_main(path))

    def test_sending_stages_refuse_until_mv41s_record_stands_on_main(self):
        self.prepare()
        for gone in (True, False):
            self.merged.side_effect = lambda path: path != self.codebook
            if gone:
                self.codebook.unlink()
                self.merged.side_effect = None
            else:
                self.codebook.write_text('{}')
            for stage in self.EVERY[:4]:
                with self.subTest(stage, gone=gone), self.assertRaisesRegex(SystemExit, 'MV-41'):
                    self.stage(*stage)
        self.assertFalse(self.server.srv.requests)

    def test_sending_stages_refuse_without_a_granted_lease_on_the_model_they_ask(self):
        self.prepare()
        for name in ('', ' '):
            with mock.patch.dict(os.environ, GQ_LEASE=name):
                for stage in self.EVERY[:4]:
                    with self.assertRaisesRegex(SystemExit, 'lease'):
                        self.stage(*stage)
        for arm, other in ('LE', 'EL'):
            for leases in ([], [('aaaaaaaa01', 'queued', MINE[arm][2])], [MINE[other]],
                           [('bbbbbbbb02', 'granted', MINE[arm][2])]):
                self.leases = leases
                with self.subTest(arm, leases=leases), self.assertRaisesRegex(SystemExit, '^refused.*lease'):
                    self.stage('smoke', arm)
        self.assertFalse(self.server.chats)
        self.assertFalse(self.journal())

    def test_a_lease_on_an_old_model_of_the_first_annotator_is_refused_by_every_sending_stage(self):
        self.prepare()
        old = [[('aaaaaaaa01', 'granted', f'llm={alias}')] for alias in (OLD_L, NARROW_L)]
        for stage in ('smoke', 'annotate'):
            before = len(self.server.chats)
            for self.leases in old:
                with self.subTest(stage, leases=self.leases), \
                        self.assertRaisesRegex(SystemExit, f'^refused.*llm={re.escape(L)}$'):
                    self.stage(stage, 'L')
            self.assertEqual(len(self.server.chats), before)
            self.leases = None
            if stage == 'smoke':
                self.smokes()

    def test_every_request_of_the_first_annotator_asks_its_new_model_and_the_seconds_are_unchanged(self):
        self.prepare()
        self.server.route('GET', '/v1/models', models(L, OLD_L, NARROW_L, E, GLIMMER))  # the old ones are still served
        self.smokes()
        self.stage('annotate', 'L')
        self.stage('annotate', 'E')
        n = len(t._build(self.root).jobs)
        self.assertEqual([c['body']['model'] for c in self.server.chats], [L, E, *[L] * n, *[E] * n])

    def test_a_reply_under_the_name_the_gateway_passes_on_is_taken(self):
        self.prepare()

        def named(srv, req):
            status_, body, headers = self.answer(srv, req)
            return status_, body | dict(model='qwen3.8-27b'), headers  # the server's own name, not the alias asked
        self.server.route('POST', '/v1/chat/completions', named)
        self.assertTrue(self.stage('smoke', 'L')['complete'])
        self.assertEqual([c['body']['model'] for c in self.server.chats], [L])

    def test_a_first_annotator_that_is_not_served_waits_though_its_old_models_are(self):
        self.prepare()
        self.server.route('GET', '/v1/models', models(OLD_L, NARROW_L, E, GLIMMER))
        with self.assertRaisesRegex(SystemExit, '^waiting.*not served'):
            self.stage('smoke', 'L')
        self.assertFalse(self.server.chats)

    def test_the_card_rule_loads_over_an_unleased_model_on_c0_and_never_over_a_leased_one(self):
        self.prepare()
        for card, leases in (([(GLIMMER, 'ready')], [('bbbbbbbb02', 'granted', f'llm={GLIMMER}')]),
                             ([(E, 'ready')], [('bbbbbbbb02', 'queued', f'llm={E}')]),
                             ([('both-cards', 'ready')], []), ([(L, 'starting')], [])):
            self.card, self.leases = card, [MINE['L'], *leases]
            with self.subTest(card=card), self.assertRaisesRegex(SystemExit, '^waiting'):
                self.stage('smoke', 'L')
        self.status.side_effect = lambda: 'gq: broker unreachable'
        with self.assertRaisesRegex(SystemExit, '^waiting'):
            self.stage('smoke', 'L')
        self.status.side_effect = lambda: status(MINE['L'])
        good = self.server.srv.routes['GET', '/running']
        self.server.route('GET', '/running', lambda srv, req: (200, {'running': 'no'}, {}))
        with self.assertRaisesRegex(SystemExit, '^waiting.*unreadable'):
            self.stage('smoke', 'L')
        self.server.route('GET', '/running', good)
        self.assertFalse(self.server.chats)
        self.card = [(E, 'ready')]
        self.assertTrue(self.stage('smoke', 'L')['complete'])

    # --- sending

    def test_each_smoke_is_one_request_with_the_longest_prompt_and_its_answer_is_not_kept(self):
        self.prepare()
        for arm in 'LE':
            with self.assertRaisesRegex(SystemExit, 'smoke'):
                self.stage('annotate', arm)
        got = self.stage('smoke', 'L')
        with self.assertRaisesRegex(SystemExit, 'smoke'):  # both annotators' smokes come before either pass
            self.stage('annotate', 'L')
        self.stage('smoke', 'E')
        self.stage('smoke', 'L')
        plan = t._build(self.root)
        longest = max((plan.prompt(i) for i in range(len(plan.jobs))), key=lambda p: len(p.split()))
        self.assertEqual([(c['body']['model'], c['body']['messages'][0]['content']) for c in self.server.chats],
                         [(L, longest), (E, longest)])
        self.assertEqual((got['words'], got['prompt_tokens']), (len(longest.split()), 10 ** 6))
        self.assertIn('seconds', got)
        self.assertNotIn('Kettle', (self.out/'requests-corpus.jsonl').read_text())

    def test_the_request_is_mv20s_with_the_annotators_alias(self):
        self.prepare()
        self.smokes()
        for chat, alias in zip(self.server.chats, (L, E), strict=True):
            body = chat['body']
            self.assertEqual({k: v for k, v in body.items() if k != 'messages'},
                             dict(model=alias, temperature=0, max_tokens=16384, presence_penalty=0))
            self.assertEqual([m['role'] for m in body['messages']], ['user'])

    def stopped(self):
        """No sending stage goes on, and none sends."""
        before = len(self.server.chats)
        for stage in self.EVERY[:4]:
            with self.assertRaisesRegex(SystemExit, 'planner'):
                self.stage(*stage)
        self.assertEqual(len(self.server.chats), before)

    def lines(self, change):
        """A smoke's reply with its third line pair's b changed, or any line by ``change``."""
        plan = t._build(self.root)
        return '\n'.join(change(self.reply(plan.prompt(plan.snapshot['smoke'])).splitlines()))

    def test_a_smoke_that_does_not_parse_or_is_cut_stops_everything(self):
        b = lambda *new: (lambda lines: lines[:5] + list(new) + lines[6:])  # in the place of 3b
        a = lambda *new: (lambda lines: lines[:4] + list(new) + lines[5:])  # in the place of 3a
        cases = dict(
            doubled_b=([b('3b: x', '3b: y')], dict(b='doubled')), other_b=([b('3 b: x')], dict(b='another form')),
            bare_b=([b('3. x')], dict(b='another form')), no_a=([a()], dict(a='no line')),
            empty_a=([a('3a: -')], dict(a='empty')), doubled_a=([a('3a: x', '3a: y')], dict(a='doubled')),
            other_a=([a('3a x')], dict(a='another form')), second=([list, a()], dict(a='no line')),
            cut=([dict(finish='length')], {}))
        for name, (script, why) in cases.items():
            self.out = self.root/f'moves/mv40-{name}'
            self.prepare()
            self.script = [x if isinstance(x, dict) else self.lines(x) for x in script]
            with self.subTest(name), self.assertRaisesRegex(SystemExit, 'planner'):
                self.smokes()
            last = self.journal()[-1]
            self.assertEqual((last['event'], last['passed']), ('outcome', False))
            for letter in 'ab':
                want = dict.fromkeys(t.REASONS, 0) | ({why[letter]: 1} if letter in why else {})
                self.assertEqual((last['missing'][letter], last[f'{letter}_lines']),
                                 (want, last['sentences'] - sum(want.values())))
            self.stopped()

    def smoked(self, name, lines):
        """The outcome event of a smoke of L under a freeze of its own whose reply is these lines, and what it printed."""
        self.out = self.root/f'moves/mv40-{name}'
        self.prepare()
        self.script = ['\n'.join(lines)]
        try:
            said = json.dumps(self.stage('smoke', 'L'))
        except SystemExit as e:
            said = str(e)
        return self.journal()[-1], said

    def test_the_smokes_verdict_on_each_shape_is_what_it_was_before(self):
        for name, (lines, _, _, passed) in SHAPES.items():
            with self.subTest(name):
                got, said = self.smoked(name, lines)
                self.assertEqual((got['event'], got['sentences'], got['passed']), ('outcome', 8, passed))
                self.assertEqual(said.startswith('stopped: the smoke did not pass'), not passed)

    def test_the_smokes_event_shows_the_shape_and_no_word_of_the_reply(self):
        old = {'event', 'arm', 'job', 'attempt', 'passed', 'cut', 'seconds', 'sentences', 'a_lines', 'b_lines', 'missing',
               'words', 'prompt_tokens', 'freeze_sha256', 'at', 'lease_id', 'listing'}
        tag = re.compile(r'(-|(\d\d?|#)([ab]0?|\?))(\[\d\d?[ab]( \d\d?[ab])*\])?')
        for name, (lines, entries, doubled, _) in SHAPES.items():
            got, said = self.smoked(name, lines)
            with self.subTest(name):
                self.assertEqual(set(got), old | {'shape'})
                self.assertEqual(got['shape'], dict(entries=entries, entries_in_all=len(entries), doubled=doubled))
                for entry in got['shape']['entries'] + [x['line'] for x in got['shape']['doubled']]:
                    self.assertRegex(entry, f'^(?:{tag.pattern})$')
                for x in got['shape']['doubled']:
                    self.assertEqual({type(v) for v in (x['equal'], *x['nothing'])}, {bool})
                self.assertNotIn('1987', json.dumps(got['shape']))  # a digest or a time can hold it by chance
                for word in ('plonk', 'wobbl', 'blue', 'of it', 'notable'):
                    self.assertNotIn(word, json.dumps(got).lower())
                    self.assertNotIn(word, said.lower())
                self.assertNotIn('shape', said)  # the event alone holds it

    def test_the_runs_events_hold_no_shape(self):
        self.prepare()
        self.smokes()
        self.stage('annotate', 'L')
        self.assertEqual([('shape' in e) for e in self.journal()], [e['event'] == 'outcome' and e['arm'] != 'L'
                                                                    for e in self.journal()])

    def test_b_lines_that_are_absent_or_empty_are_shown_and_stop_nothing(self):
        for name, change, why in (
                ('one', lambda lines: lines[:5] + lines[6:], {'no line': 1}),
                ('all', lambda lines: lines[::2], {'no line': 10}),
                ('both', lambda lines: lines[:5] + ['3b: -', *lines[7:]], None),
                ('empty', lambda lines: [x if i % 2 == 0 else x.split(':')[0] + ':' for i, x in enumerate(lines)],
                 {'empty': 10})):
            self.out = self.root/f'moves/mv40-{name}'
            self.prepare()
            self.script = [self.lines(change)]
            if why is None:  # 3b empty, and 4a gone: an a-line still stops it
                with self.assertRaisesRegex(SystemExit, 'planner'):
                    self.stage('smoke', 'L')
                continue
            n = self.asked(t._build(self.root).prompt(t._build(self.root).snapshot['smoke']))
            why = {k: min(v, len(n)) for k, v in why.items()}
            with self.subTest(name):
                got = self.stage('smoke', 'L')
                none = dict.fromkeys(t.REASONS, 0)
                self.assertEqual(got['missing'], dict(a=none, b=none | why))
                self.assertEqual((got['a_lines'], got['b_lines']), (len(n), len(n) - sum(why.values())))
                self.assertTrue(self.stage('smoke', 'E')['complete'])
                self.assertFalse(self.script)

    def test_a_smoke_without_a_reply_is_sent_once_more_after_the_listing_answered_twice(self):
        for name, loss, why in (('http', 502, 'http 502'), ('broken', 'broken', 'connection')):
            self.out = self.root/f'moves/mv40-{name}'
            self.prepare()
            self.script = [loss]
            listed = lambda: [r['path'] for r in self.server.srv.requests].count('/v1/models')
            with mock.patch.object(t.time, 'sleep') as slept:
                with self.subTest(name), self.assertRaisesRegex(SystemExit, f'^waiting.*{why}.*once more'):
                    self.stage('smoke', 'L')
                slept.assert_not_called()
                with self.assertRaisesRegex(SystemExit, 'waiting.*smoke of L'):  # nothing for the other before it
                    self.stage('smoke', 'E')
                with self.assertRaisesRegex(SystemExit, 'smokes of both'):
                    self.stage('annotate', 'L')
                before, at = len(self.journal()), listed()
                slept.side_effect = lambda seconds: self.assertEqual(listed(), at + 1)
                self.assertTrue(self.stage('smoke', 'L')['complete'])
                slept.assert_called_once_with(120)
            new = self.journal()[before:]
            self.assertEqual([(e['event'], e['attempt']) for e in new], [('sent', 2), ('outcome', 2)])
            self.assertEqual(len(new[0]['listing_answered']), 2)
            got = self.stage('smoke', 'E')
            self.assertEqual((got['requests'], len(self.sent())), (3, 3))  # each counts

    def test_a_smoke_lost_twice_is_not_sent_a_third_time(self):
        self.prepare()
        self.script = [502, 'broken']
        with mock.patch.object(t.time, 'sleep'):
            with self.assertRaisesRegex(SystemExit, '^waiting'):
                self.stage('smoke', 'L')
            with self.assertRaisesRegex(SystemExit, '^stopped.*planner'):
                self.stage('smoke', 'L')
            self.assertEqual(len(self.sent('smoke_L')), 2)
            self.stopped()

    def test_each_annotators_smoke_may_be_sent_once_more(self):
        self.prepare()
        self.script = [503, {}, 'broken', {}]
        with mock.patch.object(t.time, 'sleep'):
            for arm in 'LLEE':
                with contextlib.suppress(SystemExit):
                    self.stage('smoke', arm)
        self.assertEqual([(e['arm'], e['event']) for e in self.journal()],
                         [(f'smoke_{arm}', e) for arm in 'LE' for e in ('sent', 'lost', 'sent', 'outcome')])

    def test_a_listing_that_does_not_answer_twice_keeps_the_smoke_back(self):
        self.prepare()
        self.script = [502]
        with self.assertRaisesRegex(SystemExit, '^waiting'):
            self.stage('smoke', 'L')
        good, down = self.server.srv.routes['GET', '/v1/models'], lambda srv, req: (502, {}, {})
        for first, second in ((down, good), (good, down)):
            self.server.route('GET', '/v1/models', first)
            with mock.patch.object(t.time, 'sleep', side_effect=lambda s, second=second: self.server.route(
                    'GET', '/v1/models', second)), self.assertRaisesRegex(SystemExit, '^waiting.*listing'):
                self.stage('smoke', 'L')
        self.assertEqual(len(self.sent()), 1)
        self.server.route('GET', '/v1/models', good)
        with mock.patch.object(t.time, 'sleep'):
            self.assertTrue(self.stage('smoke', 'L')['complete'])

    def test_a_timeout_a_refusal_an_answer_and_a_torn_run_are_never_sent_again(self):
        client = t.CLIENTS['L']
        down = lambda why: mock.patch.object(client.Client, 'chat', side_effect=client.EndpointDown(why))
        for i, (why, how) in enumerate((('timeout', down('timeout')), ('http 504', down('http 504')),
                                        ('http 404', down('http 404')), ('redirect', down('redirect refused')),
                                        ('length', down('http 413')), ('killed', mock.patch.object(
                                            client.Client, 'chat', side_effect=KeyboardInterrupt)))):
            self.out = self.root/f'moves/mv40-{i}'
            self.prepare()
            with self.subTest(why), how, self.assertRaises((SystemExit, KeyboardInterrupt)) as got:
                self.stage('smoke', 'L')
            if why != 'killed':
                self.assertRegex(str(got.exception), '^stopped.*planner')
            with mock.patch.object(t.time, 'sleep', side_effect=AssertionError):
                self.stopped()
            self.assertEqual(len(self.sent()), 1)
        self.out = self.root/'moves/mv40-answered'
        self.prepare()
        self.script = ['no line at all']
        with self.assertRaisesRegex(SystemExit, '^stopped'):
            self.stage('smoke', 'L')
        self.stopped()

    def test_a_smoke_whose_prompt_was_not_taken_whole_stops_for_the_planner(self):
        self.prepare()
        self.tokens = 20
        with self.assertRaisesRegex(SystemExit, 'tokens.*planner'):
            self.stage('smoke', 'L')
        self.out = self.root/'moves/mv40-none'
        self.prepare()
        self.tokens = None  # the gateway does not say: the lane has to show it
        self.assertIsNone(self.stage('smoke', 'L')['prompt_tokens'])

    def test_l_then_e_each_over_the_whole_draw_with_the_same_prompts(self):
        frozen = self.prepare()
        self.smokes()
        with self.assertRaisesRegex(SystemExit, 'L first'):
            self.stage('annotate', 'E')
        self.assertTrue(self.stage('annotate', 'L')['complete'])
        self.assertTrue(self.stage('annotate', 'E')['complete'])
        n = frozen['first_requests']['L']
        chats = [(c['body']['model'], c['body']['messages'][0]['content']) for c in self.server.chats[2:]]
        self.assertEqual([m for m, _ in chats], [L] * n + [E] * n)
        self.assertEqual([p for _, p in chats[:n]], [p for _, p in chats[n:]])
        for _, p in chats:
            self.assertNotIn('a of Kettle', p)  # no answer of the other
        self.stage('annotate', 'L')
        self.assertEqual(len(self.server.chats), 2 + 2 * n)

    def test_a_job_is_asked_again_only_while_an_a_is_missing_and_the_fullest_reply_stands(self):
        self.prepare()
        self.smokes()
        self.script = [dict(drop=[1, 3]),  # b lines only: stands at once
                       dict(drop=[0, 2, 4]), dict(drop=[0, 3]), dict(drop=[2]),  # three replies, two with one a missing
                       dict(finish='length')]  # a cut reply answers nothing
        self.assertTrue(self.stage('annotate', 'L')['complete'])
        of = lambda job: [e for e in self.journal('L') if e['job'] == job]
        self.assertEqual([e['event'] for e in of(0)], ['sent', 'outcome'])
        self.assertEqual([e['event'] for e in of(1)], ['sent', 'attempt'] * 2 + ['sent', 'outcome'])
        kept = of(1)[-1]
        self.assertIsNone(kept['a'][0])  # the earlier of the two replies that lack one a
        self.assertIsNone(kept['b'][1])
        none = dict.fromkeys(t.REASONS, 0)
        self.assertEqual(kept['missing'], dict(a=none | {'no line': 1}, b=none | {'no line': 1}))  # of what stands
        self.assertEqual(of(1)[1]['missing']['a']['no line'], 3)
        self.assertEqual(of(0)[-1]['missing'], dict(a=none, b=none | {'no line': 2}))
        self.assertTrue(all(kept['a'][1:]))
        self.assertEqual([e['event'] for e in of(2)], ['sent', 'attempt', 'sent', 'outcome'])
        self.assertEqual((of(2)[1]['cut'], set(of(2)[1]['a'])), (True, {None}))

    def test_a_stopped_pass_is_resumed_and_no_finished_job_is_sent_again(self):
        self.prepare()
        self.smokes()
        self.script = [{}, dict(drop=[0]), 500]  # a loss in the pass is as it was
        with self.assertRaisesRegex(SystemExit, '^waiting.*500'):
            self.stage('annotate', 'L')
        self.assertEqual([(e['event'], e['job'], e['attempt']) for e in self.journal('L')],
                         [('sent', 0, 1), ('outcome', 0, 1), ('sent', 1, 1), ('attempt', 1, 1), ('sent', 1, 2),
                          ('lost', 1, 2)])
        with self.assertRaisesRegex(SystemExit, 'no outcome'):
            self.stage('read')
        self.script = [dict(drop=[0, 2]), dict(drop=[0, 2])]  # the reply before the stop was the fullest
        self.stage('annotate', 'L')
        last = [e for e in self.journal('L') if e['job'] == 1][-1]
        self.assertEqual((last['event'], last['attempt'], last['a'].count(None)), ('outcome', 3, 1))
        self.assertEqual(self.sent('L').count(0), 1)
        self.assertEqual({e['lease_id'] for e in self.journal()}, {'aaaaaaaa01'})

    def test_a_refusal_for_length_stops_for_the_planner(self):
        self.prepare()
        self.smokes()
        self.script = [400]
        for _ in range(2):
            with self.assertRaisesRegex(SystemExit, 'length.*planner'):
                self.stage('annotate', 'L')
        self.assertEqual(self.sent('L'), [0])

    def test_the_cap_counts_every_attempt_smokes_included(self):
        with mock.patch.object(t, 'CAP', 6):
            self.prepare()
            self.smokes()
            for _ in range(2):
                got = self.stage('annotate', 'L')
                self.assertEqual((got['complete'], len(self.sent())), (False, 3))  # three were spent before this freeze
                self.assertIn('planner', got['stop'])

    def test_a_journal_of_another_freeze_or_a_torn_line_and_a_second_run_are_refused(self):
        self.prepare()
        self.smokes()
        with t.mv18._exclusive(self.out), self.assertRaisesRegex(SystemExit, 'another run'):
            self.stage('annotate', 'L')
        path = self.out/'requests-corpus.jsonl'
        whole = path.read_text()
        for text, why in ((whole.replace(mz.ec.sha256(self.out/'freeze.json'), 'x'), 'another freeze'),
                          (whole.replace(mz.ec.sha256(self.out/'freeze.json'), THIRD_FREEZE), 'another freeze'),
                          (whole.replace(mz.ec.sha256(self.out/'freeze.json'), FOURTH_FREEZE), 'another freeze'),
                          (whole[:-1], 'incomplete')):
            path.write_text(text)
            with self.assertRaisesRegex(SystemExit, why):
                self.stage('annotate', 'L')

    # --- reading

    def test_read_gives_counts_and_never_a_phrase(self):
        frozen = self.prepare()
        self.smokes()
        self.stage('annotate', 'L')
        self.stage('annotate', 'E')
        with mock.patch.object(t, 'summarize', side_effect=t.summarize) as read:
            got = self.stage('read')
        rows, answers = read.call_args.args
        drawn = frozen['discovery']['order'][:frozen['discovery']['drawn']]
        want = [f"Kettle {x['section'][0]} {x['section'][1][1:]} thing {k}." for x in drawn
                for k in range(x['start'], x['end'])]
        for arm in 'LE':
            self.assertEqual(answers[arm], ([f'a of {w}' for w in want], [f'b of {w}' for w in want]))
        self.assertEqual([(r['area'], r['long']) for r in rows], [
            (1 + int(x['section'][0][1:]) % 2, x['section'][1] == 's3') for x in drawn for _ in range(x['start'], x['end'])])
        self.assertEqual((got['row'], got['annotators']['E']['all']['answered_b']), ('MV-40', len(want)))
        self.assertEqual(got['requests']['L'], dict(sent=len(t._build(self.root).jobs), replies=len(t._build(
            self.root).jobs), jobs_without_every_a=0, length_cuts=0, lost=0))
        self.assertEqual(got, json.loads((self.out/'results.json').read_text()))
        for word in ('Kettle', ' thing', 'Pottery', 'Baking', '"d1"'):
            self.assertNotIn(word, (self.out/'results.json').read_text())
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.stage('read')

    def test_read_gives_the_reasons_and_the_share_without_a_b_line(self):
        self.prepare()
        self.smokes()
        self.script = [dict(drop=[1]), self.lines(lambda lines: ['1 a: x'])]  # a job whose standing reply comes later
        self.stage('annotate', 'L')
        self.stage('annotate', 'E')
        got = self.stage('read')
        n = got['annotators']['L']['all']['sentences']
        none = dict.fromkeys(t.REASONS, 0)
        self.assertEqual(got['annotators']['E']['lines_that_did_not_parse'], dict(a=none, b=none))
        self.assertEqual(got['annotators']['L']['lines_that_did_not_parse'], dict(a=none, b=none | {'no line': 1}))
        self.assertEqual(got['annotators']['L']['without_b'], dict(all=1 / n, by_reason={
            k: v / n for k, v in (none | {'no line': 1}).items()}))
        self.assertEqual(got['attempts_of_the_cap'], len(self.sent()) + 3)

    # --- the operator's documents

    def folder(self):
        folder = self.root/'mine'
        folder.mkdir()
        for name, sections in (('one.md', (60, 12, 3)), ('two.md', (300,))):
            text = []
            for i, n in enumerate(sections):
                text += [f'# Part {i}', '']
                sentences = [f'The potter in {name[:3]} places kettle number {k} on shelf {i} today.' for k in range(n)]
                text += [x for p in range(0, n, 6) for x in (' '.join(sentences[p:p + 6]), '')]
            (folder/name).write_text('\n'.join(text))
        return folder

    def documents(self, folder):
        with mock.patch.object(mz, 'section_views', self.real_views):
            return self.unpatched(folder, self.root)

    def ready(self):
        self.prepare()
        self.smokes()
        self.stage('annotate', 'L')
        self.stage('annotate', 'E')
        self.enterContext(mock.patch.object(t, 'operator_documents', lambda folder, work: self.documents(folder)))

    def test_the_operators_documents_are_cut_and_asked_the_same_way_at_most_ten_stretches_each(self):
        folder = self.folder()
        one, two = self.documents(folder)
        self.assertEqual((len(one.stretches), len(two.stretches)), (4, 10))
        self.assertEqual(one.sha256, mz.ec.sha256(folder/'one.md'))
        sizes = sorted(b - a for _, a, b in one.stretches)
        self.assertEqual(sizes, [12, 20, 20, 20])
        self.assertEqual([j.chunk for j in two.jobs], [c for _, a, b in two.stretches for c in t.requests(a, b)])
        text = two.prompt(0)
        self.assertEqual(len(self.asked(text)), 10)
        self.assertIn('Heading: Part 0', text)
        (folder/'one.md').rename(folder/'zzz.md')
        again = self.documents(folder)[1]
        self.assertEqual([again.prompt(i) for i in range(len(again.jobs))], [one.prompt(i) for i in range(len(one.jobs))])
        self.assertFalse(list(self.root.glob('tmp*')))
        with self.assertRaisesRegex(SystemExit, 'no .md'):
            self.documents(self.root/'moves')

    def test_the_operators_stratum_is_off_without_a_folder_and_apart_with_one(self):
        self.ready()
        corpus = (self.out/'requests-corpus.jsonl').read_bytes()
        self.assertFalse((self.out/'requests-operator.jsonl').exists())
        folder = self.folder()
        with self.assertRaisesRegex(SystemExit, 'no outcome'):
            self.stage('read', folder=folder)
        for arm in 'LE':
            self.assertTrue(self.stage('annotate', arm, folder)['complete'])
        jobs = sum(len(d.jobs) for d in self.documents(folder))
        self.assertEqual([len(self.sent(arm, 'operator')) for arm in 'LE'], [jobs] * 2)
        self.assertEqual((self.out/'requests-corpus.jsonl').read_bytes(), corpus)
        mine = self.stage('read', folder=folder)
        self.assertEqual(mine['documents'], 2)
        self.assertNotIn('reading', mine)
        self.assertEqual(mine['annotators']['L']['without_b']['all'], 0)
        self.assertEqual(mine['annotators']['L']['sentences'], mine['annotators']['L']['answered_a'])
        self.assertNotIn('potter', (self.out/'results-operator.json').read_text())
        self.assertNotIn('one.md', (self.out/'requests-operator.jsonl').read_text())
        with_it = self.stage('read')
        self.assertEqual(with_it['annotators']['L']['all']['sentences'], t.POPULATION['discovery']['sentences'])
        self.stage('annotate', 'L', folder)
        self.assertEqual(len(self.sent('L', 'operator')), jobs)

    def test_the_operators_reasons_are_those_of_the_documents_in_the_folder(self):
        self.ready()
        folder = self.folder()
        self.script = [dict(drop=[1])]  # a b-line of the first document is left out
        self.stage('annotate', 'L', folder)
        self.stage('annotate', 'E', folder)
        (folder/'one.md').write_text((folder/'one.md').read_text().replace('today', 'tomorrow'))  # another document now
        for arm in 'LE':
            self.stage('annotate', arm, folder)
        got = self.stage('read', folder=folder)['annotators']['L']
        self.assertEqual(sum(got['lines_that_did_not_parse']['b'].values()), got['sentences'] - got['answered_b'])
        self.assertEqual(got['without_b']['all'], 0)

    def test_the_operators_documents_leave_the_cap_to_the_corpus(self):
        self.prepare()
        n = len(t._build(self.root).jobs)
        with mock.patch.object(t, 'CAP', 3 + 2 + 2 * n + 3):
            (self.out/'freeze.json').unlink()
            self.prepare()
            self.smokes()
            folder = self.folder()
            with mock.patch.object(t, 'operator_documents', lambda folder, work: self.documents(folder)):
                got = self.stage('annotate', 'L', folder)
            self.assertFalse(got['complete'])
            self.assertEqual(len(self.sent('L', 'operator')), 3)
            self.assertTrue(self.stage('annotate', 'E')['complete'])


class ModuleTests(unittest.TestCase):
    def test_the_rows_constants(self):
        self.assertEqual((t.SEED, t.CAP, t.JOBS, t.TARGETS), (40001, 1000, 364, dict(discovery=3000, test=900)))
        self.assertEqual((t.SPENT_BEFORE, t.LISTING_GAP, t.CAP - t.SPENT_BEFORE), (3, 120, 997))
        self.assertEqual(t.REASONS, ('doubled', 'empty', 'another form', 'no line'))
        self.assertEqual(t.ALIASES, dict(L=L, E=E))
        self.assertEqual((t.MIN_SENTENCES, t.MAX_WORDS), (5, 6000))
        p = t.POPULATION
        self.assertEqual(p['mapped'], dict(sections=3021, sentences=40607, documents=65))
        self.assertEqual(p['pool'], dict(sections=1549, sentences=27568, documents=62))
        self.assertEqual((p['too_long'], p['longest_kept']), ([6976, 9888, 15542], 5509))
        for half, want in (('discovery', dict(stretches=189, sentences=3007, sections=126, documents=33, areas=7,
                                              smallest_area=204, largest_area=622)),
                           ('test', dict(stretches=58, sentences=907, sections=47, documents=29, areas=7,
                                         smallest_area=102, largest_area=161))):
            self.assertLessEqual(want.items(), p[half].items())
        self.assertEqual(p['discovery']['largest_document'], .061)
        self.assertEqual((p['discovery']['sentences_of_sections_over_40'], p['discovery']['sections_of_5_to_9']),
                         (2195, 48))
        self.assertEqual(t.CODEBOOK, REPO/'experiments/preregistration/open_codebook.json')

    def test_each_annotators_client_is_a_private_instance_with_mv20s_settings_and_its_alias_alone(self):
        self.assertEqual(len({id(x) for x in (*t.CLIENTS.values(), mt.LOCAL)}), 3)
        for arm, alias, other in (('L', L, E), ('E', E, L)):
            mine = t.CLIENTS[arm]
            for name in ('MAX_TOKENS', 'TIMEOUT', 'PRESENCE_PENALTY', 'CARD'):
                self.assertEqual(getattr(mine, name), getattr(mt.LOCAL, name))
            self.assertEqual((mine.MAX_TOKENS, mine.TIMEOUT, mine.PRESENCE_PENALTY), (16384, 900, 0))
            self.assertEqual(mine.check_alias(alias), alias)
            for wrong in (other, OLD_L, NARROW_L, GLIMMER, alias.replace('c0.', 'c2.'), f'{alias}-fast',
                          f'{alias}-split', alias[3:]):
                with self.subTest(arm, wrong=wrong), self.assertRaises(SystemExit):
                    mine.check_alias(wrong)

    def test_mv20s_own_client_and_alias_are_untouched(self):
        self.assertEqual((mt.ALIAS, mt.LOCAL.check_alias(OLD_L)), (OLD_L, OLD_L))
        for alias in (L, NARROW_L, E):
            with self.assertRaises(SystemExit):
                mt.LOCAL.check_alias(alias)

    def test_command_line(self):
        for argv, want in ((['smoke', 'L'], ('smoke', 'L', None)), (['annotate', 'E'], ('annotate', 'E', None)),
                           (['annotate', 'L', '--operator-folder', '/x'], ('annotate', 'L', Path('/x'))),
                           (['read'], ('read', None, None))):
            with mock.patch.object(t, 'run', return_value=dict(complete=False)) as run, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(t.main(argv), 2)
            self.assertEqual((*run.call_args.args, run.call_args.kwargs['folder']), want)
        for argv in ([], ['smoke'], ['annotate'], ['annotate', 'M'], ['test']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                t.main(argv)


class RecordTests(unittest.TestCase):
    def test_the_record_names_this_module_the_review_the_prompt_and_the_rule_in_the_rows_words(self):
        record = preregistration.require_confirmed(t.GATE)
        self.assertEqual(record['module_sha256'], mz.ec.sha256(t.__file__))
        for text in ('D-034', 'strong-model review', "planner's merge", 'No person confirmed it'):
            self.assertIn(text, record['confirmed_by'])
        self.assertEqual((record['aliases'], record['prompt'], record['word_test']), (t.ALIASES, t.PROMPT, list(t.STEMS)))
        self.assertIn('D-092', record['opt_in'])
        for reading in (*t.READINGS, t.QUALIFIER):
            self.assertIn(reading, record['threshold'])
        for field in ('pool', 'split_and_draw', 'operators_documents', 'annotators', 'never_training_data', 'threshold',
                      'leads_to', 'limits', 'caps_and_card', 'order'):
            said = record[field]
            if field == 'annotators':  # the row's older words but for the first annotator's alias (D-096, D-097)
                self.assertEqual((said.count(L), said.count(NARROW_L), said.count(OLD_L)), (1, 1, 0))
                said = said.replace(L, OLD_L)
            self.assertIn(said, the_row(), field)
        for decision in ('D-095', 'D-096', 'D-097', '262'):
            self.assertIn(decision, record['confirmed_by'])
        self.assertEqual(record['lease_claims'], dict(L=f'llm={L}', E=f'llm={E}'))
        self.assertEqual({arm: x['alias'] for arm, x in record['local'].items()}, t.ALIASES)
        before = record['changed_before_this_freeze']
        self.assertEqual([x.split('**')[1] for x in before], [
            "Smoke L did not pass; the planner's decision (D-031, 2026-12-13, part 258).",
            "Smoke L did not pass a second time; the planner's decision (D-031, 2026-12-13, part 259).",
            "Smoke L did not pass a third time; the shape; the planner's decision (D-031, D-096, 2026-12-14, part 261).",
            "N's smoke was not sent; the planner's decision (D-031, D-097, 2026-12-14, part 262)."])
        for text in before:
            self.assertIn(f'  - {text}\n', the_row())
        said = record['said_before_the_shape_is_seen']
        self.assertTrue(said.startswith('**Said before the shape is seen:** (i) if the third smoke passes'))
        self.assertTrue(said.endswith('(iv) goes before (ii) and (iii); anything else, the planner decides and says why.'))
        self.assertIn(said, before[1])
        said = record['said_before_ns_smoke_is_seen']
        self.assertTrue(said.startswith("**Said before N's smoke is seen:** the frozen smoke rule and the shape apply"))
        self.assertTrue(said.endswith("(D in the annotator's place, corpus text only) is then open."))
        self.assertIn(said, before[2])
        for text in (L, OLD_L, f'{NARROW_L} ', 'D-096', 'D-097', 'called N', "all of L's failed jobs in MV-35",
                     f'that L was {OLD_L}'):
            self.assertIn(text, record['first_annotator'])
        for text in ('32,768', '16,384', 'Q4_K_XL', 'does not state', 'thinking', 'low reasoning effort', 'another server',
                     'not measured'):
            self.assertIn(text, record['what_differs_between_the_two_aliases'])
        self.assertIn('family', record['known_limit_of_the_first_annotator'])
        self.assertEqual(len(record['freeze_made_again']), 4)
        for text in ('D-097', '16,384', '24,225', 'nothing was sent', 'No rule was changed', L):
            self.assertIn(text, record['freeze_made_again'][3])
        for text in ('(iii)', 'D-096', 'No rule was changed', 'not kept', 'nobody read'):
            self.assertIn(text, record['freeze_made_again'][2])
        for text in ('rule was not changed', 'D-095', 'not kept', 'nobody read'):
            self.assertIn(text, record['freeze_made_again'][1])
        for text in ('spaces allowed before the colon', '(iv) goes before (ii) and (iii)', 'issuecomment-7681366587'):
            self.assertIn(text, ' '.join(record['settled_after_the_review']))
        smokes = record['smokes_under_earlier_freezes']
        self.assertEqual([(x['arm'], x['a_lines'], x['b_lines'], x['sentences'], x['passed']) for x in smokes],
                         [('L', 10, 8, 10, False)] * 3)
        self.assertEqual([x['model'] for x in smokes], [OLD_L] * 3)
        for smoke in smokes[1:]:
            self.assertEqual(smoke['missing'], dict(a=dict.fromkeys(t.REASONS, 0), b={
                'doubled': 1, 'empty': 0, 'another form': 0, 'no line': 1}))
        shape = smokes[2]['shape']
        self.assertEqual((' '.join(shape['entries']), shape['entries_in_all'], shape['doubled']), (
            '1a 1b 2a 2b 3a 2b 4a 4b 5a 5b 6a 6b 7a 7b 8a 8b 9a 9b 10a 10b', 20,
            [dict(line='2b', equal=False, nothing=[False, False])]))
        self.assertIn(f"`{' '.join(shape['entries'])}`", the_row())
        self.assertEqual(smokes[2]['freeze_sha256'], THIRD_FREEZE)
        self.assertEqual(len({record['freeze_sha256'], FOURTH_FREEZE, *(x['freeze_sha256'] for x in smokes)}), 5)
        self.assertEqual(record['attempts_under_earlier_freezes'], t.SPENT_BEFORE)
        self.assertEqual((record['counts'], record['cap'], record['seed'], record['first_requests']),
                         (t.POPULATION, t.CAP, t.SEED, dict(L=t.JOBS, E=t.JOBS)))


if __name__ == '__main__':
    unittest.main()
