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
from experiments import trial_provider as tp
from tests.test_move_reports import GLIMMER, ON_C2, status
from tests.test_zone_reader_local import FakeServer, models, running_many

REPO = Path(t.__file__).parents[1]
L, D, E = 'c0.qwen3.8-27b-hq', 'deepseek-flash', 'c0.gemma-26b'
OLD_L = 'c0.qwen4-35b-a3b-iq4'  # the first annotator before D-096
SHORT_L = 'c0.qwen3.8-27b'  # and before D-097
THIRD_FREEZE = '2b30fa16a7e14ab3dd4fb8367a1c124d7f6522798bd680f2a7e1810bced9aec4'  # the last one with OLD_L


def the_row():
    text = (REPO/'docs/todo-09-corpus.md').read_text()
    return text[re.search(r'^- \[[ x]\] \*\*MV-40\*\*', text, re.M).start():re.search(r'^- \[[ x]\] \*\*MV-41\*\*', text, re.M).start()]



def blocks():
    """The row's two prompts: the one before D-098, and what stands after its line on length since."""
    return [textwrap.dedent(x) for x in re.findall(r'```text\n(.*?)\n *```', the_row(), re.S)]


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
        old, new = blocks()
        line = "not about its topic.\n\n"
        self.assertEqual(t.PROMPT, old[:old.index(line) + len(line)] + new)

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
        self.assertEqual(t.prompt(view, (3, 6), [1, 2, 3]), got)

    def test_sentences_asked_again_keep_their_numbers_and_the_section_is_the_same(self):
        view = view_of(12)
        for ids in ([2], [1, 3], [3]):
            got = t.prompt(view, (3, 6), ids)
            gone = [f'{i}. SENTENCE: Kettle thing {i + 2}.\n' for i in (1, 2, 3) if i not in ids]
            want = t.prompt(view, (3, 6))
            for line in gone:
                want = want.replace(line, '')
            self.assertEqual(got, want)
            self.assertEqual(got.count('. SENTENCE: Kettle'), len(ids))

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


# --- replies ------------------------------------------------------------------------------------------------------

TEXTS = {1: 'The blue kettle stands here.', 2: 'A lid is on it.', 3: 'Put 12 cups, please, beside it.', 4: 'Stop now.',
         5: '3.1 2019 – 12 % of it'}


def entry(i, **change):
    return dict(id=i, starts=' '.join(TEXTS[i].split()[:3]), doing=f'does {i}', notable=f'seems {i}') | change


def said(*entries, cut=False):
    return dict(text=json.dumps(dict(answers=list(entries))), cut=cut)


class ParseTests(unittest.TestCase):
    def why(self, reply, ids=(1, 2)):
        """The reasons of a and of b, and the count of ids not asked."""
        got, why, others = t.parse(reply, {i: TEXTS[i] for i in ids})
        for x in 'ab':
            self.assertFalse(set(got[x]) & set(why[x]))
            self.assertEqual(set(got[x]) | set(why[x]), set(ids))
        return why['a'], why['b'], others

    def test_a_whole_reply_in_any_order(self):
        got, why, others = t.parse(said(*[entry(i) for i in (3, 1, 5, 2, 4)]), TEXTS)
        self.assertEqual(got, dict(a={i: f'does {i}' for i in TEXTS}, b={i: f'seems {i}' for i in TEXTS}))
        self.assertEqual((why, others), (dict(a={}, b={}), 0))

    def test_each_reason_by_itself(self):
        for name, reply, a, b, others in (
                ('missing', said(entry(1)), {2: 'not given'}, {2: 'not given'}, 0),
                ('doubled', said(entry(1), entry(2), entry(2)), {2: 'doubled'}, {2: 'doubled'}, 0),
                ('not asked', said(entry(1), entry(2), entry(3)), {}, {}, 1),
                ('not asked and so missing', said(entry(1), entry(2, id=7)), {2: 'not given'}, {2: 'not given'}, 1),
                ('wrong beginning', said(entry(1), entry(2, starts='The blue kettle')), {2: 'wrong beginning'},
                 {2: 'wrong beginning'}, 0),
                ('no beginning', said(entry(1), dict(id=2, doing='x', notable='y')), {2: 'wrong beginning'},
                 {2: 'wrong beginning'}, 0),
                ('empty b', said(entry(1), entry(2, notable=' - ')), {}, {2: 'empty'}, 0),
                ('absent a', said(entry(1), dict(id=2, starts='A lid is', notable='y')), {2: 'empty'}, {}, 0),
                ('no text', said(entry(1), entry(2, doing=None, notable=['x'])), {2: 'empty'}, {2: 'empty'}, 0),
                ('no list', dict(text='{"answer": 1}', cut=False), dict.fromkeys((1, 2), 'not given'),
                 dict.fromkeys((1, 2), 'not given'), 0)):
            with self.subTest(name):
                self.assertEqual(self.why(reply), (a, b, others))

    def test_a_cut_blank_or_other_reply_counts_for_nothing(self):
        whole = said(entry(1), entry(2))
        none = dict.fromkeys((1, 2), 'no JSON')
        for reply in (whole | dict(cut=True), dict(text='', cut=False), dict(text=None, cut=False),
                      dict(text='1a: x', cut=False), dict(text=whole['text'][:-1], cut=False),
                      dict(text=f"```json\n{whole['text']}\n```", cut=False), dict(text='[1]', cut=False),
                      dict(text='[' * 10 ** 5, cut=False)):
            with self.subTest(str(reply)[:60]):
                self.assertEqual(self.why(reply), (none, none, 0))

    def test_two_entries_shifted_by_one_number_are_caught(self):
        a, b, _ = self.why(said(entry(1), entry(2, id=3), entry(3, id=4)), (1, 2, 3, 4))
        self.assertEqual(a, {2: 'not given', 3: 'wrong beginning', 4: 'wrong beginning'})
        self.assertEqual(a, b)

    def test_an_id_is_a_number_or_a_string_that_is_only_that_number(self):
        for i, right in ((2, True), ('2', True), (2.0, True), ('2.', False), ('02', False), ('two', False), (True, False),
                         (None, False), ([2], False), ({}, False), (2.5, False), ('9' * 5000, False)):
            with self.subTest(str(i)[:20]):
                self.assertEqual(self.why(said(entry(2, id=i)), (2,))[2], 0 if right else 1)
        self.assertEqual(self.why(said(entry(1, id=True)), (1,))[2], 1)

    def test_the_beginning_of_a_sentence(self):
        for i, starts, right in (
                (1, 'The blue kettle', True), (1, '"the BLUE kettle', True), (1, 'The blue kettle stands', True),
                (1, TEXTS[1], True), (1, 'The blue', False), (1, 'blue kettle stands', False), (1, 'The blue kett', False),
                (1, 'The blue kettle here', False), (1, '', False), (1, '1 2 3', False), (1, 7, False), (1, None, False),
                (3, 'Put 12 cups,', True), (3, 'Put cups please', True), (3, 'Put 12 13', False), (3, 'Put cups', False),
                (4, 'Stop now.', True), (4, 'Stop', False), (4, 'Stop now then', False),
                (5, 'anything', True), (5, None, True)):  # its first three words hold no letter
            with self.subTest(i=i, starts=starts):
                self.assertEqual(self.why(said(entry(i, starts=starts)), (i,))[0], {} if right else {i: 'wrong beginning'})

    def test_the_reasons_are_the_rows(self):
        self.assertIn(f"counted by reason ({', '.join(t.REASONS)})", the_row())

    def test_pairs_that_begin_alike_are_counted_within_a_request(self):
        self.assertEqual(t.beginnings([['A b c d', 'a B, c e', 'A b c', 'x'], ['A b c', '1 2 3', '4 5 6 a'], []]),
                         dict(pairs_alike=3, not_checked=2))

    def test_the_schema_fixes_the_ids_and_the_four_fields(self):
        form = t.schema([2, 5])
        self.assertEqual((form['type'], form['json_schema']['strict']), ('json_schema', True))
        answers = form['json_schema']['schema']['properties']['answers']
        self.assertEqual((answers['minItems'], answers['maxItems']), (2, 2))
        self.assertEqual([x['properties']['id']['const'] for x in answers['prefixItems']], [2, 5])
        for x in answers['prefixItems']:
            self.assertEqual((x['required'], x['additionalProperties']), (['id', 'starts', 'doing', 'notable'], False))

    def test_the_normal_form_and_nothing(self):
        self.assertEqual(t.normal('  Gives the ﬁrst step, (no. 2)\tof  it’s kind! '), 'gives the first step no of its kind')
        for text in ('nothing', 'Nothing.', "'nothing'", ' NOTHING  notable!'):
            self.assertTrue(t.is_nothing(text))
        for text in ('nothing much', 'notable', '', 'nothing is notable'):
            self.assertFalse(t.is_nothing(text))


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
        self.assertIn('L', self.both(d[:80] + [None] * 20, d)[0]['reading'][len(t.READINGS[0]):])
        self.assertIn('E', self.both(d[:80] + [None] * 20, d)[1]['reading'][len(t.READINGS[0]):])

    def test_for_a_only(self):
        d = distinct(100)
        for b, only in ((['nothing'] * 95 + d[:5], False), (['nothing'] * 90 + [None] * 6 + d[:4], True),
                        ([None] * 100, True)):
            for got in self.both(d, b):
                self.assertEqual((got['number'], 'for a only' in got['reading']), (3, only))

    def test_b_from_both_from_one_or_from_none(self):
        d = distinct(100)
        of = lambda *bs: t.decide({arm: t.figures(d, b) for arm, b in zip('LD', bs)})
        self.assertEqual(of(d, d)['reading'], t.READINGS[2])
        for got in (of(d, None), of(None, d)):
            self.assertEqual((got['number'], got['reading']), (3, t.READINGS[2] + ', b from one reader'))
        self.assertEqual(of(None, ['nothing'] * 100)['reading'], t.READINGS[2] + ', for a only (D), b from one reader')
        self.assertEqual((of(None, None)['number'], of(None, None)['reading']), (3, t.READINGS[2] + ', for a only'))
        canned = t.decide(dict(L=t.figures(['x'] * 100, None), D=t.figures(d, d)))
        self.assertEqual(canned['reading'], t.READINGS[1] + ' (L), b from one reader')

    def test_one_reader_or_none_gives_counts_and_no_reading(self):
        d = distinct(100)
        for of in ({}, dict(D=t.figures(d, d)), dict(E=t.figures([None] * 100, d))):
            self.assertEqual(t.decide(of), dict(number=None, reading=None, leads_to='the planner decides'))

    def test_figures_of_a_alone_hold_nothing_of_b(self):
        both, alone = t.figures(['x y', None], ['nothing', None]), t.figures(['x y', None], None)
        self.assertLess(alone.items(), both.items())
        self.assertFalse([k for k in alone if k.endswith('_b') or 'nothing' in k])
        self.assertEqual(both['without_b'], 1 / 2)

    def test_the_readings_in_the_rows_words(self):
        row = the_row()
        for text in t.READINGS:
            self.assertIn(f'"{text}"', row)
        self.assertIn(f'"{t.qualifier("LE")}"', row)
        for names in ('LD', 'DE'):
            self.assertTrue(t.qualifier(names).startswith('one local language model and one cloud language model, 33 '))
        self.assertIn('"one local language model and one cloud language model"', row)
        self.assertIn('"b from one reader"', row)

    def test_per_area_numbered_and_long_sections_apart(self):
        rows = [dict(area=x, long=y) for x, y in ((1, False), (1, True), (2, True))]
        got = t.summarize(rows, dict(L=(['x y', None, 'z'], ['nothing'] * 3), E=(['p', 'q', 'r'], [None] * 3)))
        one = got['annotators']['L']
        self.assertEqual((one['all']['sentences'], one['areas'][0]['area'], one['areas'][0]['answered_a']), (3, 1, 1))
        self.assertEqual((one['long_sections']['sentences'], one['other_sections']['sentences']), (2, 1))
        self.assertEqual(got['annotators']['E']['areas'][1]['answered_a'], 1)
        self.assertEqual(got['qualifier'], t.qualifier('LE'))



class FollowTests(unittest.TestCase):
    """"What follows", every branch of it."""
    def test_a_part_passes_with_nine_tenths_of_the_sentences(self):
        for n, need in ((10, 9), (9, 9), (5, 5), (1, 1)):
            have = lambda k, n=n: ['x'] * k + [None] * (n - k)
            self.assertEqual(t.passed(have(need), have(need)), 'ab')
            self.assertEqual(t.passed(have(need), have(need - 1)), 'a')
            self.assertEqual(t.passed(have(need - 1), have(n)), '')

    def test_every_outcome_has_one_consequence(self):
        for l, d, e, its, with_b in (
                ('ab', 'ab', None, 'LD', 'LD'), ('ab', 'a', None, 'LD', 'L'), ('a', 'ab', None, 'LD', 'D'),
                ('a', 'a', None, 'LD', ''), ('ab', '', 'ab', 'LE', 'LE'), ('ab', '', 'a', 'LE', 'L'),
                ('a', '', 'ab', 'LE', 'E'), ('a', '', 'a', 'LE', ''), ('ab', '', '', 'L', 'L'), ('a', '', '', 'L', ''),
                ('', 'ab', 'ab', 'DE', 'DE'), ('', 'ab', 'a', 'DE', 'D'), ('', 'a', 'ab', 'DE', 'E'),
                ('', 'a', 'a', 'DE', ''), ('', 'ab', '', 'D', 'D'), ('', 'a', '', 'D', ''), ('', '', 'ab', 'E', 'E'),
                ('', '', 'a', 'E', ''), ('', '', '', '', '')):
            with self.subTest(L=l, D=d, E=e):
                self.assertEqual(t.follow(dict(L=l, D=d, E=e)), (list(its), list(with_b)))
        held = t.outcomes()
        self.assertEqual(len(held), 19)
        self.assertEqual(Counter(len(x['readers']) for x in held.values()), {2: 12, 1: 6, 0: 1})
        for x in held.values():
            self.assertEqual('a reading' in x['gives'], len(x['readers']) == 2)
            self.assertEqual('planner decides' in x['gives'], len(x['readers']) < 2)

    def test_a_smoke_that_has_not_ended_is_waited_for(self):
        for parts, arm in ((dict(L=None, D='ab', E=None), 'L'), (dict(L='ab', D=None, E=None), 'D'),
                           (dict(L='', D='ab', E=None), 'E')):
            with self.assertRaisesRegex(SystemExit, f'smoke of {arm}'):
                t.follow(parts)

    def test_e_is_called_by_a_finished_smoke_that_left_l_or_d_not_in(self):
        for l, d, want in ((None, None, False), ('ab', None, False), ('a', 'a', False), ('', None, True), (None, '', True),
                           ('ab', '', True)):
            self.assertEqual(t.calls_e(dict(L=l, D=d, E=None)), want)


class MoneyTests(unittest.TestCase):
    def test_the_price_is_the_rows_peak_without_cache(self):
        self.assertIn('0.30 USD per million tokens in and 1.20 out at peak', the_row())
        self.assertEqual((t.PRICE['input_per_million'], t.PRICE['output_per_million'], t.PRICE['read_on']),
                         (.30, 1.20, '2026-12-14'))
        self.assertAlmostEqual(t.usd(10 ** 6, 10 ** 6), 1.5)

    def test_the_cap_is_one_and_a_half_times_the_estimate_and_never_over_3_usd(self):
        got = t.estimate(800_000, 3000)
        self.assertEqual((got['tokens_in'], got['tokens_out']), (1_600_000, 240_000))
        self.assertAlmostEqual(got['usd'], .768)
        self.assertAlmostEqual(got['cap_usd'], 1.152)
        self.assertEqual(t.estimate(10 ** 7, 3000)['cap_usd'], 3)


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
        patch(t, 'CAP_FACTOR', 100)  # a few jobs' estimate is less than one request at its worst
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
        self.card, self.script, self.tokens = [(GLIMMER, 'ready')], [], (900, 80)
        self.cloud = self.enterContext(FakeServer())
        self.cloud.route('POST', '/v1/chat/completions', self.answer)
        patch(t._trial, 'PROVIDERS', dict(deepseek=('127.0.0.1', self.cloud.base, D, 'DEEPSEEK_API_KEY')))
        self.enterContext(mock.patch.dict(os.environ, DEEPSEEK_API_KEY='invented-key'))
        patch(t, '_cloud_settings', return_value='fixture')
        self.slept = patch(t.time, 'sleep')
        self.server.route('GET', '/v1/models', models(L, E, GLIMMER))
        self.server.route('GET', '/running', lambda srv, req: running_many(*self.card, (ON_C2, 'ready'))(srv, req))
        self.server.route('POST', '/v1/chat/completions', self.answer)

    @staticmethod
    def asked(prompt):
        return re.findall(r'^(\d+)\. SENTENCE: (?!Lay the two|The bag holds)(.*)$', prompt, re.M)

    def entries(self, prompt):
        return [dict(id=int(n), starts=' '.join(text.split()[:3]), doing=f'a of {text}', notable=f'b of {text}')
                for n, text in self.asked(prompt)]

    def answer(self, srv, req):
        """The next step of the script: a status, 'broken', a text, or a change of the whole reply's entries."""
        got = self.script.pop(0) if self.script else list
        if isinstance(got, int):
            return got, {}, {}
        if got == 'broken':
            raise ConnectionError  # the server closes the connection without a reply
        if req['body']['model'] != D:
            self.card = [(req['body']['model'], 'ready')]
        whole = self.entries(req['body']['messages'][0]['content'])
        content = got if isinstance(got, str) else json.dumps(dict(answers=whole if got == 'cut' else got(whole)))
        usage = {} if self.tokens is None else dict(usage=dict(zip(('prompt_tokens', 'completion_tokens'), self.tokens)))
        return 200, {'model': 'served-name', 'choices': [{'message': {'content': '{"answers": [' if got == 'cut' else content},
                                                          'finish_reason': 'length' if got == 'cut' else 'stop'}]} | usage, {}

    def prepare(self):
        frozen = t.freeze(self.root, self.out)
        self.confirm()
        return frozen

    def confirm(self, **overrides):
        self.record.write_text(json.dumps(dict(
            gate='open_labels', aliases=dict(L=L, E=E), opt_in='MV-40 under D-092 and D-098', confirmed_by='fixture',
            threshold='test', metric='test', confirmed_at='2026-12-13T00:00:00Z',
            freeze_sha256=mz.ec.sha256(self.out/'freeze.json'), module_sha256=mz.ec.sha256(t.__file__)) | overrides))

    def stage(self, stage, arm=None, folder=None):
        return t.run(stage, arm, self.root, self.out, self.root, folder=folder)

    def smokes(self, arms='LD'):
        return [self.stage('smoke', arm) for arm in arms]

    def out_of(self, *arms):
        """Smokes of these readers that end with none of them in."""
        for arm in arms:
            self.script = ['{}'] * 3
            self.assertFalse(self.stage('smoke', arm)['is_in'])

    def journal(self, arm, name=None, bucket='corpus'):
        """The events of a reader; ``name``: those of its smoke or of its pass alone."""
        path = self.out/arm/f'requests-{bucket}.jsonl'
        rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
        return [r for r in rows if name in (None, r['arm'])]

    def sent(self, arm, name=None, bucket='corpus'):
        return [e['job'] for e in self.journal(arm, name, bucket) if e['event'] == 'sent']

    def prompts(self, server=None):
        return [c['body']['messages'][0]['content'] for c in (server or self.server).chats]

    def ids(self, server=None):
        return [[int(n) for n, _ in self.asked(p)] for p in self.prompts(server)]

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
        self.assertEqual(frozen['first_requests'], dict(L=len(jobs), D=len(jobs), E=len(jobs)))
        self.assertEqual(frozen['prompts_sha256']['annotate'],
                         mt._digest(mt.Job(None, None, t.prompt(self.views[k], c)) for k, c in jobs))
        self.assertEqual(frozen['local']['E'], dict(base=self.server.base, alias=E, timeout=900, max_tokens=4096,
                                                    temperature=0, presence_penalty=0))
        self.assertEqual(frozen['local']['L'], frozen['local']['E'] | dict(alias=L))
        self.assertEqual((frozen['cap'], frozen['attempts'], frozen['seed']), (1200, 3, 40001))
        self.assertEqual(frozen['attempts_under_earlier_freezes'], 3)
        sentences = sum(b - a for _, (a, b) in jobs)
        longest = jobs[frozen['smoke']][1]
        self.assertEqual(frozen['estimate'], t.estimate(frozen['words']['as_sent'] + frozen['words']['longest'],
                                                        sentences + longest[1] - longest[0]))
        self.assertEqual(frozen['beginnings'], dict(pairs_alike=sum((b - a) * (b - a - 1) // 2 for _, (a, b) in jobs),
                                                    not_checked=0))  # all begin 'Kettle d<n> <n>'
        self.assertEqual((frozen['what_follows'], frozen['price']), (t.outcomes(), t.PRICE))
        self.assertEqual(frozen['earlier_sha256'].keys(), t.EARLIER.keys())
        self.assertEqual(frozen['module_sha256'], mz.ec.sha256(t.__file__))
        for word in ('Kettle', 'Glazes', ' thing', 'Unframed', 'Pottery', 'Baking'):
            self.assertNotIn(word, (self.out/'freeze.json').read_text())
        with self.assertRaisesRegex(SystemExit, 'exists'):
            t.freeze(self.root, self.out)
        self.assertFalse(self.server.srv.requests + self.cloud.srv.requests)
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

    EVERY = (('smoke', 'L'), ('smoke', 'D'), ('smoke', 'E'), ('annotate', 'L'), ('annotate', 'D'), ('annotate', 'E'),
             ('read', None))

    def test_every_stage_refuses_without_the_record_on_main_the_freeze_or_this_module(self):
        self.prepare()
        for stage in self.EVERY:
            self.record.unlink()
            with self.assertRaisesRegex(SystemExit, 'open_labels'):
                self.stage(*stage)
            for wrong in (dict(opt_in='D-019'), dict(aliases=dict(L=L)), dict(aliases=dict(L=SHORT_L, E=E)),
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
        self.assertFalse(self.server.srv.requests + self.cloud.srv.requests)
        self.assertFalse(list(self.out.rglob('requests*')))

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
            for stage in self.EVERY[:-1]:
                with self.subTest(stage, gone=gone), self.assertRaisesRegex(SystemExit, 'MV-41'):
                    self.stage(*stage)
        self.assertFalse(self.server.srv.requests + self.cloud.srv.requests)

    def test_a_local_reader_is_refused_without_a_granted_lease_on_the_model_it_asks(self):
        self.prepare()
        self.out_of('D')
        for name in ('', ' '):
            with mock.patch.dict(os.environ, GQ_LEASE=name):
                for arm in 'LE':
                    with self.assertRaisesRegex(SystemExit, 'lease'):
                        self.stage('smoke', arm)
        old = [('aaaaaaaa01', 'granted', f'llm={x}') for x in (OLD_L, SHORT_L)]
        for arm, other in ('LE', 'EL'):
            for leases in ([], [('aaaaaaaa01', 'queued', MINE[arm][2])], [MINE[other]], *([x] for x in old),
                           [('bbbbbbbb02', 'granted', MINE[arm][2])]):
                self.leases = leases
                with self.subTest(arm, leases=leases), self.assertRaisesRegex(SystemExit, '^refused.*lease'):
                    self.stage('smoke', arm)
            self.assertFalse(self.journal(arm))
        self.assertFalse(self.server.chats)

    def test_a_first_annotator_that_is_not_served_waits_though_its_old_model_is(self):
        self.prepare()
        self.server.route('GET', '/v1/models', models(SHORT_L, OLD_L, E, GLIMMER))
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

    # --- the smokes

    def test_a_smoke_is_the_longest_prompt_and_keeps_no_phrase(self):
        self.prepare()
        got, cloud = self.smokes()
        self.smokes()  # a finished smoke is shown again and not sent again
        plan = t._build(self.root)
        longest = max((plan.prompt(i) for i in range(len(plan.jobs))), key=lambda p: len(p.split()))
        self.assertEqual((self.prompts(), self.prompts(self.cloud)), ([longest], [longest]))
        self.assertEqual((got['is_in'], got['parts'], got['model'], got['words']),
                         (True, ['a', 'b'], 'served-name', len(longest.split())))
        self.assertEqual([x['prompt_tokens'] for x in got['replies']], [900])
        self.assertEqual((got['without_schema'], cloud['requests']), (False, 1))
        self.assertAlmostEqual(cloud['cost_usd'], t.usd(900, 80))
        for arm in 'LD':
            for word in ('Kettle', ' of ', 'starts'):
                self.assertNotIn(word, (self.out/arm/'requests-corpus.jsonl').read_text())

    def test_the_bodies_sent(self):
        self.prepare()
        self.smokes()
        (local,), (cloud,) = self.server.chats, self.cloud.chats
        n = len(self.asked(self.prompts()[0]))
        self.assertEqual({k: v for k, v in local['body'].items() if k != 'messages'}, dict(
            model=L, temperature=0, max_tokens=4096, presence_penalty=0, response_format=t.schema(range(1, n + 1))))
        self.assertEqual({k: v for k, v in cloud['body'].items() if k != 'messages'}, dict(
            model=D, temperature=0, max_tokens=4096, thinking=dict(type='disabled'),
            response_format=dict(type='json_object')))

    def test_a_smoke_has_three_tries_and_asks_again_by_number(self):
        self.prepare()
        self.script = [lambda its: its[2:], lambda its: its[1:], list]
        got = self.stage('smoke', 'L')
        n = got['sentences']
        self.assertEqual(self.ids(), [list(range(1, n + 1)), [1, 2], [1]])
        self.assertEqual((got['attempt'], got['given'], got['is_in']), (3, dict(a=n, b=n), True))

    def test_the_parts_of_a_smoke(self):
        b = lambda k: lambda its: [x | dict(notable='') if i < k else x for i, x in enumerate(its)]
        for name, script, parts in (('b', [b(99)] * 3, ['a']), ('a', [lambda its: its[2:]] * 3, None),
                                    ('none', ['no json', '', 'cut'], []), ('refused', [413] * 3, [])):
            self.out = self.root/f'moves/mv40-{name}'
            self.prepare()
            self.script = script
            got = self.stage('smoke', 'L')
            with self.subTest(name):
                n = got['sentences']
                want = parts if parts is not None else ['a', 'b'] if n - 2 >= .9 * n else []
                self.assertEqual((got['parts'], got['is_in']), (want, bool(want)))
                self.assertEqual(len(self.sent('L')), 3)  # and no more
                if not want:
                    with self.assertRaisesRegex(SystemExit, 'not in'):
                        self.stage('annotate', 'L')
        self.assertEqual(self.journal('L')[-1]['missing']['a']['no JSON'], n)

    def test_neither_l_nor_d_waits_for_the_other(self):
        self.prepare()
        for arm, other in ('LD', 'DL'):
            with self.assertRaisesRegex(SystemExit, 'smoke of'):
                self.stage('annotate', arm)
            self.stage('smoke', arm)
            self.assertTrue(self.stage('annotate', arm)['complete'])

    def test_e_refuses_until_a_finished_smoke_left_l_or_d_not_in(self):
        self.prepare()
        refused = lambda: [self.assertRaisesRegex(SystemExit, 'E is asked only') for _ in range(2)]
        def both():
            for stage, raises in zip(('smoke', 'annotate'), refused()):
                with raises:
                    self.stage(stage, 'E')
        both()
        self.stage('smoke', 'D')
        both()
        self.script = ['{}', 500, 500, 500]
        with self.assertRaisesRegex(SystemExit, '^waiting'):  # L's smoke has not ended
            self.stage('smoke', 'L')
        both()
        self.script = ['{}'] * 2
        self.assertFalse(self.stage('smoke', 'L')['is_in'])
        self.assertTrue(self.stage('smoke', 'E')['is_in'])
        self.assertEqual(self.server.chats[-1]['body']['model'], E)

    # --- the passes

    def test_only_what_is_missing_is_sent_again_and_a_first_answer_is_never_replaced(self):
        self.prepare()
        self.smokes()
        for arm, server in (('L', self.server), ('D', self.cloud)):
            before = len(server.chats)
            other = lambda its: [x | dict(doing='second ' + x['doing'], notable='second ' + x['notable']) for x in its]
            self.script = [lambda its: [its[0], its[1] | dict(doing='-'), its[1] | dict(id=99), *its[3:], its[3]], other]
            self.stage('annotate', arm)
            n = len(self.ids(server)[before])
            self.assertEqual(self.ids(server)[before:][:2], [list(range(1, n + 1)), [2, 3, 4]])
            first, last = [e for e in self.journal(arm, arm) if e['job'] == 0 and 'a' in e]
            self.assertEqual((first['event'], last['event'], last['attempt']), ('attempt', 'outcome', 2))
            self.assertEqual(first['reasons'], dict(a={'2': 'empty', '3': 'not given', '4': 'doubled'},
                                                    b={'3': 'not given', '4': 'doubled'}))
            self.assertEqual((first['ids_not_asked'], first['missing']['b']['doubled']), (1, 1))
            self.assertEqual([x.startswith('second') for x in last['a']], [i in (1, 2, 3) for i in range(n)])
            self.assertEqual([x.startswith('second') for x in last['b']], [i in (2, 3) for i in range(n)])
            self.assertEqual(last['from_two_replies'], 1)
            self.assertEqual(sum(last['missing']['a'].values()), 0)

    def test_three_tries_a_job_and_no_more_and_what_is_missing_is_counted_by_its_last_reason(self):
        self.prepare()
        self.smokes()
        wrong = lambda its: [its[0] | dict(starts='some other words'), *its[1:]]
        self.script = [lambda its: its[1:], 'cut', wrong]
        self.stage('annotate', 'L')
        its = [e for e in self.journal('L', 'L') if e['job'] == 0]
        self.assertEqual([e['event'] for e in its], ['sent', 'attempt'] * 2 + ['sent', 'outcome'])
        self.assertEqual([e['reasons']['a'] for e in its if 'a' in e],
                         [{'1': x} for x in ('not given', 'no JSON', 'wrong beginning')])
        self.assertIsNone(its[-1]['a'][0])
        self.assertTrue(its[3]['cut'])
        self.assertNotIn(None, its[-1]['a'][1:])
        self.assertNotIn('starts', (self.out/'L/requests-corpus.jsonl').read_text())
        self.assertNotIn('some other words', (self.out/'L/requests-corpus.jsonl').read_text())

    def test_a_reader_whose_b_did_not_pass_is_asked_again_for_a_alone_and_its_b_stands_apart(self):
        self.prepare()
        no_b = lambda its: [x | dict(notable='') for x in its]
        self.script = [no_b] * 3
        self.assertEqual(self.stage('smoke', 'L')['parts'], ['a'])
        before = len(self.server.chats)
        self.script = [lambda its: [x | dict(notable='') for x in its[:2]] + its[3:]]
        self.stage('annotate', 'L')
        self.assertEqual(self.ids()[before + 1], [3])
        last = next(e for e in self.journal('L', 'L') if e['event'] == 'outcome')
        self.assertEqual((set(last['b']), last['b_apart'][:2]), ({None}, [None, None]))
        self.assertTrue(all(last['a'] + last['b_apart'][2:]))

    def test_the_schema_refused_with_400_is_dropped_once_and_stays_dropped(self):
        self.prepare()
        self.script = [400]
        got = self.stage('smoke', 'L')
        self.assertEqual((got['is_in'], got['without_schema'], got['requests'], got['attempt']), (True, True, 2, 1))
        self.stage('annotate', 'L')
        self.assertEqual(['response_format' in c['body'] for c in self.server.chats],
                         [True] + [False] * (len(self.server.chats) - 1))
        self.assertEqual([e['event'] for e in self.journal('L', 'smoke_L')], ['sent', 'schema refused', 'sent', 'outcome'])
        self.script = [400]  # from now on a refusal is an answer that holds nothing
        self.out = self.root/'moves/mv40-again'
        self.prepare()
        self.script = [400, 400, list]
        self.assertEqual(self.stage('smoke', 'L')['attempt'], 2)
        self.out_of('D')
        self.script = [list]
        self.stage('smoke', 'E')
        self.assertIn('response_format', self.server.chats[-1]['body'])  # each reader by itself

    def test_a_lost_request_is_no_try_and_is_sent_again_twice(self):
        for arm, loss, why in (('L', 502, 'http 502'), ('L', 'broken', 'connection'), ('D', 503, 'http 503'),
                               ('D', 'broken', None)):
            self.out = self.root/f'moves/mv40-{arm}-{loss}'
            self.prepare()
            self.slept.reset_mock()
            self.script = [loss, loss]
            with self.subTest(arm, loss=loss):
                self.assertEqual(self.stage('smoke', arm)['attempt'], 1)
                self.assertEqual(self.slept.call_args_list, [mock.call(t.WAIT)] * 2)
                self.script = [loss] * 3
                with self.assertRaisesRegex(SystemExit, '^waiting: ' + (why or '')):
                    self.stage('annotate', arm)
                events = [e['event'] for e in self.journal(arm)]
                self.assertEqual(events, ['sent', 'lost'] * 2 + ['sent', 'outcome'] + ['sent', 'lost'] * 3)
                self.assertTrue(self.stage('annotate', arm)['complete'])

    def test_a_killed_command_resumes_without_sending_an_answered_job_again(self):
        for arm, server in (('L', self.server), ('D', self.cloud)):
            self.prepare() if arm == 'L' else None
            kind = t._Reader if arm == 'L' else t._Cloud
            def killed(after, stage):
                real, left = kind.ask, [after]
                def ask(reader, *a):
                    left[0] -= 1
                    if left[0] < 0:
                        raise KeyboardInterrupt
                    return real(reader, *a)
                with mock.patch.object(kind, 'ask', ask), self.assertRaises(KeyboardInterrupt):
                    self.stage(stage, arm)
            self.script = [lambda its: its[1:]]
            killed(1, 'smoke')
            self.assertEqual(self.stage('smoke', arm)['attempt'], 2)
            before = len(server.chats)
            self.script = [list, lambda its: its[1:]]
            killed(2, 'annotate')  # the second job has one try behind it
            self.stage('annotate', arm)
            ids = self.ids(server)[before:]
            self.assertEqual(ids[2], [1])
            n = len(t._build(self.root).jobs)
            self.assertEqual(len(ids), n + 1)
            self.stage('annotate', arm)
            self.assertEqual(len(server.chats), before + n + 1)
            self.assertEqual(len(self.sent(arm)), len(server.chats) + 2)  # the two that died count as sent

    def test_d_runs_while_l_is_locked_without_a_lease_and_asks_nothing_of_the_gateway(self):
        self.prepare()
        self.stage('smoke', 'L')
        before = len(self.server.srv.requests)
        self.status.reset_mock()
        with t.mv18._exclusive(self.out/'L'), mock.patch.dict(os.environ):
            del os.environ['GQ_LEASE']
            self.stage('smoke', 'D')
            self.assertTrue(self.stage('annotate', 'D')['complete'])
            os.environ['GQ_LEASE'] = MINE['L'][0]
            with self.assertRaisesRegex(SystemExit, 'another run'):
                self.stage('annotate', 'L')
        self.status.assert_not_called()
        self.assertEqual(len(self.server.srv.requests), before)

    def test_d_without_a_credential_is_refused_before_anything_is_sent(self):
        self.prepare()
        with mock.patch.dict(os.environ, DEEPSEEK_API_KEY=''), self.assertRaisesRegex(SystemExit, '^refused: credential'):
            self.stage('smoke', 'D')
        self.assertFalse(self.journal('D'))
        (self.root/'keys').write_text('DEEPSEEK_API_KEY=invented-key\n')
        with mock.patch.dict(os.environ):
            del os.environ['DEEPSEEK_API_KEY']
            t.run('smoke', 'D', self.root, self.out, self.root, env_file=self.root/'keys')
        self.assertEqual(len(self.cloud.chats), 1)
        self.assertNotIn('invented-key', (self.out/'D/requests-corpus.jsonl').read_text())

    def test_every_reader_gets_the_same_prompts_and_no_answer_of_another(self):
        self.prepare()
        self.smokes()
        for arm in 'LD':
            self.stage('annotate', arm)
        self.assertEqual(self.prompts(), self.prompts(self.cloud))
        self.assertFalse([p for p in self.prompts() if 'a of Kettle' in p])

    # --- caps

    def test_the_cap_on_requests_counts_everything_sent_for_each_reader_by_itself(self):
        with mock.patch.object(t, 'CAP', 4):
            self.prepare()
            self.script = [400, 500, list]  # the schema's resend and a lost request count
            self.stage('smoke', 'L')
            for _ in range(2):
                got = self.stage('annotate', 'L')
                self.assertEqual((got['complete'], got['requests']), (False, 4))
                self.assertIn('planner', got['stop'])
            self.stage('smoke', 'D')
            self.assertEqual(self.stage('annotate', 'D')['requests'], 4)
            with self.assertRaisesRegex(SystemExit, 'no outcome'):  # a cap decides no reading
                self.stage('read')

    def test_d_stops_before_its_cap_and_a_reply_is_counted_at_its_reported_tokens(self):
        self.prepare()
        self.stage('smoke', 'D')
        plan = t._build(self.root)
        worst = lambda i: t.usd(len(plan.prompt(i).encode()) + 64, 4096)
        one, real = t.usd(900, 80), t._Labels.__init__
        for cap, sent in ((one + worst(0) - 1e-9, 1), (one + worst(0) + 1e-9, 2)):
            def init(work, *a):
                real(work, *a)
                work.cap_usd = cap
            with mock.patch.object(t._Labels, '__init__', init):
                got = self.stage('annotate', 'D')
            self.assertEqual((got['complete'], got['requests']), (False, sent))
            self.assertIn('USD', got['stop'])
            self.assertAlmostEqual(got['cost_usd'], sent * one)
            self.assertLess(got['cost_usd'], cap)
        self.assertNotIn('cost_usd', self.stage('smoke', 'L'))

    def test_ds_lost_refused_and_silent_requests_count_at_their_worst(self):
        self.prepare()
        plan = t._build(self.root)
        worst = t.usd(len(plan.prompt(plan.snapshot['smoke']).encode()) + 64, 4096)
        self.script = [503, 400, 'no json', 'cut']
        self.stage('smoke', 'D')
        its = self.journal('D')
        self.assertEqual([e['event'] for e in its], ['sent', 'lost', 'sent', 'refused', 'attempt', 'sent', 'attempt', 'sent',
                                                     'outcome'])
        self.assertAlmostEqual(its[-1]['cost_usd'], 2 * worst + 2 * t.usd(900, 80))  # a cut reply is paid for too
        self.out, self.tokens = self.root/'moves/mv40-silent', None
        self.prepare()
        self.assertAlmostEqual(self.stage('smoke', 'D')['cost_usd'], worst)

    def test_a_journal_of_another_freeze_or_a_torn_line_is_refused(self):
        self.prepare()
        self.smokes()
        path = self.out/'L/requests-corpus.jsonl'
        whole = path.read_text()
        for text, why in ((whole.replace(mz.ec.sha256(self.out/'freeze.json'), THIRD_FREEZE), 'another freeze'),
                          (whole[:-1], 'incomplete')):
            path.write_text(text)
            for stage in (('annotate', 'L'), ('smoke', 'L'), ('read', None)):
                with self.assertRaisesRegex(SystemExit, why):
                    self.stage(*stage)

    # --- reading

    def test_read_gives_counts_the_readers_and_never_a_phrase(self):
        frozen = self.prepare()
        self.smokes()
        for arm in 'LD':
            self.stage('annotate', arm)
        with mock.patch.object(t, 'summarize', side_effect=t.summarize) as read:
            got = self.stage('read')
        rows, answers = read.call_args.args
        drawn = frozen['discovery']['order'][:frozen['discovery']['drawn']]
        want = [f"Kettle {x['section'][0]} {x['section'][1][1:]} thing {k}." for x in drawn
                for k in range(x['start'], x['end'])]
        for arm in 'LD':
            self.assertEqual(answers[arm], ([f'a of {w}' for w in want], [f'b of {w}' for w in want]))
        self.assertEqual([(r['area'], r['long']) for r in rows], [
            (1 + int(x['section'][0][1:]) % 2, x['section'][1] == 's3') for x in drawn for _ in range(x['start'], x['end'])])
        self.assertEqual(got['readers'], [dict(reader='L', alias=L, parts=['a', 'b']),
                                          dict(reader='D', alias=D, parts=['a', 'b'])])
        self.assertEqual((got['row'], list(got['annotators'])), ('MV-40', ['L', 'D']))
        self.assertEqual(got['annotators']['D']['missing_by_reason'], {x: dict.fromkeys(t.REASONS, 0) for x in 'ab'})
        n = len(t._build(self.root).jobs)
        self.assertEqual((got['requests']['D']['sent'], got['requests']['D']['models']), (n + 1, ['served-name']))
        self.assertAlmostEqual(got['requests']['D']['cost_usd'], (n + 1) * t.usd(900, 80))
        self.assertEqual(got, json.loads((self.out/'results.json').read_text()))
        for word in ('Kettle', ' thing', 'Pottery', 'Baking', '"d1"'):
            self.assertNotIn(word, (self.out/'results.json').read_text())
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.stage('read')

    def test_read_waits_for_every_smoke_and_pass_the_rule_names(self):
        self.prepare()
        for arm in 'LD':
            with self.assertRaisesRegex(SystemExit, f'smoke of {arm}'):
                self.stage('read')
            self.stage('smoke', arm)
        self.stage('annotate', 'D')
        with self.assertRaisesRegex(SystemExit, 'no outcome'):
            self.stage('read')

    def test_read_after_the_fallback(self):
        no_b = [lambda its: [x | dict(notable='') for x in its]] * 3  # below, 2: the invented answers are alike
        for name, gone, after, names, number, words in (
                ('e', 'L', [], 'DE', 2, 'one local language model and one cloud language model'),
                ('b', 'D', no_b, 'LE', 2, 'two local language models'),
                ('alone', 'L', ['{}'] * 3, 'D', None, 'one cloud language model'),
                ('e alone', 'LD', [], 'E', None, 'one local language model'),
                ('none', 'LD', ['{}'] * 3, '', None, None)):
            self.out = self.root/f'moves/mv40-{name}'
            self.prepare()
            self.out_of(*gone)
            self.smokes(x for x in 'LD' if x not in gone)
            with self.subTest(name):
                with self.assertRaisesRegex(SystemExit, 'smoke of E'):
                    self.stage('read')
                self.script = list(after)
                self.stage('smoke', 'E')
                self.assertFalse(self.script)
                for arm in names:
                    self.stage('annotate', arm)
                got = self.stage('read')
                self.assertEqual(([x['reader'] for x in got['readers']], got['number']), (list(names), number))
                self.assertTrue(got['qualifier'].startswith(words + ', ') if words else got['qualifier'] is None)
                self.assertEqual(list(got['annotators']), list(names))
                self.assertEqual(got['reading'] is None, number is None)
                if name == 'b':
                    self.assertEqual(got['readers'][1]['parts'], ['a'])
                    self.assertTrue(got['reading'].endswith('b from one reader'))
                    self.assertNotIn('answered_b', got['annotators']['E']['all'])
                    self.assertEqual(list(got['annotators']['E']['missing_by_reason']), ['a'])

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

    def test_the_operators_documents_are_cut_and_asked_the_same_way_at_most_ten_stretches_each(self):
        folder = self.folder()
        one, two = self.documents(folder)
        self.assertEqual((len(one.stretches), len(two.stretches)), (4, 10))
        self.assertEqual(one.sha256, mz.ec.sha256(folder/'one.md'))
        self.assertEqual(sorted(b - a for _, a, b in one.stretches), [12, 20, 20, 20])
        self.assertEqual([j.chunk for j in two.jobs], [c for _, a, b in two.stretches for c in t.requests(a, b)])
        text = two.prompt(0)
        self.assertEqual([x for _, x in self.asked(text)], two.sentences(0))
        self.assertEqual(len(self.asked(text)), 10)
        self.assertIn('Heading: Part 0', text)
        (folder/'one.md').rename(folder/'zzz.md')
        again = self.documents(folder)[1]
        self.assertEqual([again.prompt(i) for i in range(len(again.jobs))], [one.prompt(i) for i in range(len(one.jobs))])
        self.assertFalse(list(self.root.glob('tmp*')))
        with self.assertRaisesRegex(SystemExit, 'no .md'):
            self.documents(self.root/'moves')

    def test_the_operators_documents_go_to_the_local_reader_alone_and_stand_apart(self):
        self.prepare()
        self.smokes()
        self.enterContext(mock.patch.object(t, 'operator_documents', lambda folder, work: self.documents(folder)))
        folder = self.folder()
        for stage in ('smoke', 'annotate'):
            with self.assertRaisesRegex(SystemExit, '^refused.*local reader'):
                self.stage(stage, 'D', folder)
        self.stage('annotate', 'L')
        self.stage('annotate', 'D')
        corpus, asked = (self.out/'L/requests-corpus.jsonl').read_bytes(), len(self.cloud.chats)
        with self.assertRaisesRegex(SystemExit, 'no outcome'):
            self.stage('read', folder=folder)
        self.script = [lambda its: its[1:]] * 3
        self.assertTrue(self.stage('annotate', 'L', folder)['complete'])
        jobs = sum(len(d.jobs) for d in self.documents(folder))
        self.assertEqual(len(self.sent('L', bucket='operator')), jobs + 2)
        self.assertEqual(((self.out/'L/requests-corpus.jsonl').read_bytes(), len(self.cloud.chats)), (corpus, asked))
        mine = self.stage('read', folder=folder)
        self.assertEqual((mine['documents'], list(mine['annotators'])), (2, ['L']))
        self.assertNotIn('reading', mine)
        self.assertEqual(mine['annotators']['L']['missing_by_reason']['a']['not given'], 1)
        self.assertEqual(mine['annotators']['L']['sentences'], mine['annotators']['L']['answered_a'] + 1)
        self.assertNotIn('potter', (self.out/'results-operator.json').read_text())
        self.assertNotIn('one.md', (self.out/'L/requests-operator.jsonl').read_text())
        self.assertEqual(self.stage('read')['annotators']['L']['all']['sentences'],
                         t.POPULATION['discovery']['sentences'])


class ModuleTests(unittest.TestCase):
    def test_the_rows_constants(self):
        self.assertEqual((t.SEED, t.CAP, t.JOBS, t.TARGETS), (40001, 1200, 364, dict(discovery=3000, test=900)))
        self.assertEqual((t.SPENT_BEFORE, t.MAX_TOKENS, t.RESENDS, mz.ATTEMPTS), (3, 4096, 2, 3))
        self.assertEqual((t.ALIASES, t.READERS), (dict(L=L, E=E), dict(L=L, D=D, E=E)))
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

    def test_each_local_reader_has_a_private_client_with_its_alias_alone(self):
        self.assertEqual(len({id(x) for x in (*t.CLIENTS.values(), mt.LOCAL)}), 3)
        for arm, alias, other in (('L', L, E), ('E', E, L)):
            mine = t.CLIENTS[arm]
            self.assertEqual((mine.MAX_TOKENS, mine.TIMEOUT, mine.PRESENCE_PENALTY, mine.CARD), (4096, 900, 0, 'c0'))
            self.assertEqual(mine.check_alias(alias), alias)
            for wrong in (other, OLD_L, SHORT_L, GLIMMER, alias.replace('c0.', 'c2.'), f'{alias}-split', alias[3:]):
                with self.subTest(arm, wrong=wrong), self.assertRaises(SystemExit):
                    mine.check_alias(wrong)

    def test_the_clients_of_other_rows_are_untouched(self):
        self.assertEqual((mt.ALIAS, mt.LOCAL.check_alias(OLD_L), mt.LOCAL.MAX_TOKENS), (OLD_L, OLD_L, 16384))
        for alias in (L, E):
            with self.assertRaises(SystemExit):
                mt.LOCAL.check_alias(alias)
        self.assertEqual(tp.PROVIDERS['deepseek'][2], 'deepseek-v4-flash')
        self.assertEqual(tp._REASONING_OFF['deepseek'], dict(thinking=dict(type='disabled')))
        self.assertIs(tp.json, json)

    def test_ds_settings(self):
        self.assertEqual(t._cloud_settings(), dict(
            base='https://api.deepseek.com', model=D, timeout=300, max_tokens=4096, temperature=0,
            thinking=dict(type='disabled'), response_format=dict(type='json_object')))

    def test_command_line(self):
        for argv, want in ((['smoke', 'L'], ('smoke', 'L', None)), (['annotate', 'D'], ('annotate', 'D', None)),
                           (['annotate', 'E'], ('annotate', 'E', None)),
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
        record, row = preregistration.require_confirmed(t.GATE), the_row()
        self.assertEqual(record['module_sha256'], mz.ec.sha256(t.__file__))
        for text in ('D-034', 'D-098', 'strong-model review', "planner's merge", 'No person confirmed it'):
            self.assertIn(text, record['confirmed_by'])
        self.assertEqual((record['aliases'], record['readers'], record['prompt'], record['word_test']),
                         (t.ALIASES, t.READERS, t.PROMPT, list(t.STEMS)))
        for text in ('D-092', 'D-094', 'D-098'):
            self.assertIn(text, record['opt_in'])
        for reading in (*t.READINGS, t.qualifier('LE')):
            self.assertIn(reading, record['threshold'])
        for field in ('pool', 'split_and_draw', 'never_training_data', 'threshold', 'leads_to', 'limits', 'protocol'):
            self.assertIn(record[field], row, field)
        for text in ('**Readers:**', '**Smoke, one job a reader', '**What follows, fixed now for every outcome',
                     'None is in: nothing runs, and the planner decides.', "**The operator's documents:**"):
            self.assertIn(text, record['protocol'])
        decisions = (REPO/'docs/decisions.md').read_text()
        self.assertIn('"As recommended"', record['operators_words'])
        self.assertIn(record['operators_words'], decisions)
        self.assertIn('MV-42', record['d_is_also_a_judge'])
        self.assertIn('No reply text was kept or read', record['no_reply_text'])
        self.assertEqual(record['lease_claims'], dict(L=f'llm={L}', E=f'llm={E}'))
        self.assertEqual({arm: x['alias'] for arm, x in record['local'].items()}, t.ALIASES)
        self.assertEqual((record['cloud'], record['price'], record['what_follows']),
                         (dict(D=t._cloud_settings()), t.PRICE, t.outcomes()))
        self.assertAlmostEqual(record['estimate']['cap_usd'], min(3, 1.5 * record['estimate']['usd']))
        self.assertAlmostEqual(record['estimate']['usd'], t.usd(record['estimate']['tokens_in'],
                                                                record['estimate']['tokens_out']))
        smokes = record['smokes_under_earlier_freezes']
        self.assertEqual([(x['arm'], x['model'], x['a_lines'], x['b_lines'], x['sentences'], x['passed'])
                          for x in smokes], [('L', OLD_L, 10, 8, 10, False)] * 3)
        self.assertEqual(smokes[2]['freeze_sha256'], THIRD_FREEZE)
        self.assertEqual(len({record['freeze_sha256'], *(x['freeze_sha256'] for x in smokes)}), 4)
        self.assertEqual(record['attempts_under_earlier_freezes'], t.SPENT_BEFORE)
        self.assertEqual((record['counts'], record['cap'], record['seed'], record['first_requests']),
                         (t.POPULATION, t.CAP, t.SEED, dict.fromkeys(t.READERS, t.JOBS)))


if __name__ == '__main__':
    unittest.main()
