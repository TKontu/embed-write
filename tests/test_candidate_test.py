"""MV-42 on an invented codebook, invented text and fake readers: nothing is sent, and no private text is opened. Only
the counts of the two sets are taken from MV-40's private freeze, where it is there."""
from collections import defaultdict
import contextlib
import io
import json
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from experiments import candidate_test as t
from experiments import move_reports as mr
from experiments import moves_inventory as mi
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import open_codebook
from experiments import open_codebook_keyed

REPO = Path(t.__file__).parents[1]
M, D = 'M', 'D'
NEIGHBOURS = 'Context before: {before}\n   SENTENCE: {sentence}\n   Context after: {after}'  # of a mark


def the_row(name, after):
    text = (REPO/'docs/todo-09-corpus.md').read_text()
    return text[text.index(f'**{name}**'):text.index(f'**{after}**', text.index(f'**{name}**'))]


# --- an invented codebook in MV-41's shape ------------------------------------------------------------------------

FIVE = ('recommend', 'sequence', 'causal claim', 'illustrate', 'assumption')
NINE = ('set-up', 'describe', 'method', 'result', 'explain', 'limit', 'counter', 'conclude', 'reference')
FIRST = ('hedged', 'boosted', 'cites a source', 'quantified', 'evaluative')
LIST_1 = tuple(dict(number=i, kind='role' if i < 15 else 'mark', name=name, test=f'Does it do {name} things?',
                    definition=f'Does {name} things.') for i, name in enumerate(FIVE + NINE + FIRST, 1))
PRIOR = [dict(number=1, kind='role', scheme='Z', name='Plinth', definition='Holds a vase up.', rest=False),
         dict(number=2, kind='mark', scheme='Z', name='Glossy', definition='Has a shine.', rest=False)]
ENTRIES = [dict(number=i, kind=kind, name=name, definition=f'Is of the {name} sort.', test=f'Does it seem {name}?',
                share=dict(L=s, D=s), mean_share=s) for i, (kind, name, s) in enumerate((
                    ('role', 'alpha', .30), ('role', 'beta', .20), ('role', 'gamma', .10), ('role', 'delta', .05),
                    ('role', 'omega', .04), ('mark', 'sparkly', .20), ('mark', 'wobbly', .10)), 1)]


def goes(source, number, share=None, name=None):
    its = {'discovery': ENTRIES, 'list 1': LIST_1, 'list 2': PRIOR}[source]
    found = next(x for x in its if x['number'] == number)
    return dict(name=name or found['name'], rule=1, mark=None, source=source, number=number, share=None,
                mean_share=share)


def brief(entries, listed, seed):
    one = lambda x: f"{x['number']}. [{x['kind']}] {x['name']}: {x['definition']}"
    return 'BRIEF\n' + '\n'.join(one(x) + f" Test: {x['test']}" for x in entries) + '\n' + '\n'.join(map(one, listed))


def parse_verdicts(text, entries, listed, who):
    m = re.fullmatch(r'1 \| (same|part|spread|none) \| .*', text.strip())
    if not m:
        raise SystemExit(f'refused: {who} gives no sound line')
    return {1: (m[1], (1,) if m[1] != 'none' else ())}


# --- labels -------------------------------------------------------------------------------------------------------

def pairs(*groups):
    """Labels of M and D from (M's, D's, how many)."""
    rows = [(a, b) for a, b, n in groups for _ in range(n)]
    return {M: [a for a, _ in rows], D: [b for _, b in rows]}


def labels(roles=None, asked=(), marks=None, docs=4):
    its = roles or next(iter((marks or {}).values()))
    n = len(its[M])
    return t.Labels(docs=[f'd{i % docs}' for i in range(n)], long=[i % 3 > 0 for i in range(n)], roles=roles,
                    asked=tuple(asked), marks=marks or {})


FIVE_GOOD = [(i, i, 100) for i in (1, 2, 3, 4, 5)]


class PopulationTests(unittest.TestCase):
    def test_the_counts_of_both_sets_are_the_rows(self):
        path = t.SOURCE/'freeze.json'
        if not path.is_file():
            self.skipTest("MV-40's private freeze is absent, so the counts of both sets are not checked here")
        frozen = json.loads(path.read_bytes())
        its = t.sets_of(frozen)  # stops on other counts, on a shared stretch and on a discovery document
        count = lambda s: (len(s), sum(b - a for _, a, b in s), len({k for k, _, _ in s}), len({k[0] for k, _, _ in s}))
        self.assertEqual((count(its[1]), count(its[2])), ((94, 1501, 65, 29), (63, 1001, 49, 22)))
        self.assertEqual([len(t.role_jobs(its[s], r)) for r in (M, D) for s in (1, 2)], [339, 226, 185, 124])
        self.assertEqual([len(t.mark_jobs(its[s])) for s in (1, 2)], [151, 101])

    def test_the_sets_follow_each_other_and_share_no_stretch(self):
        order = [dict(section=['d', str(i)], start=0, end=10) for i in range(30)]
        frozen = dict(test=dict(order=order), discovery=dict(order=[dict(section=['e', '0'], start=0, end=9)]))
        counts = {1: dict(stretches=5, sentences=50, sections=5, documents=1),
                  2: dict(stretches=3, sentences=30, sections=3, documents=1)}
        with mock.patch.multiple(t, TARGETS=(45, 75), COUNTS=counts, SECTIONS_IN_BOTH=0):
            got = t.sets_of(frozen)
            self.assertEqual([k[1] for k, _, _ in got[1] + got[2]], [str(i) for i in range(8)])
            frozen['discovery']['order'][0]['section'][0] = 'd'
            with self.assertRaisesRegex(SystemExit, 'discovery'):
                t.sets_of(frozen)
            frozen['discovery']['order'][0]['section'][0] = 'e'
            order[6] = order[0]
            with self.assertRaisesRegex(SystemExit, 'both sets'):
                t.sets_of(frozen)
            order[6] = dict(order[7], end=9)
            with self.assertRaisesRegex(SystemExit, 'counts'):
                t.sets_of(frozen)


class ListTests(unittest.TestCase):
    def order(self, its, verdicts=None):
        return [x['name'] for x in t.ask_order(its, verdicts or {})]

    def test_roles_with_a_share_come_first_the_smallest_first_ties_by_name(self):
        its = [goes('discovery', 1, .2), goes('discovery', 3, .05), goes('discovery', 2, .05), goes('list 2', 1, .01),
               goes('list 1', 8, .02)]
        self.assertEqual(self.order(its), ['Plinth', 'method', 'beta', 'gamma', 'alpha'])

    def test_a_part_goes_before_its_holder_and_a_spread_after_the_last_of_its_entries(self):
        its = [goes('list 1', 2), goes('list 1', 1), goes('list 1', 3), goes('list 1', 4),
               goes('discovery', 1, .3), goes('discovery', 2, .2), goes('discovery', 3, .1)]
        verdicts = {1: ('part', (2,)), 2: ('part', (2,)), 3: ('spread', (3, 2)), 4: ('spread', (3, 4))}
        self.assertEqual(self.order(its, verdicts), ['gamma', 'illustrate', 'sequence', 'recommend', 'beta',
                                                     'causal claim', 'alpha'])

    def test_the_rest_without_a_share_stand_last_in_the_fixed_orders(self):
        its = [goes('list 1', n) for n in (14, 13, 6, 5, 4)] + [goes('discovery', 1, .3), goes('list 1', 9, 0.)]
        # 4 is part of an entry that does not go on, 5 is spread over such entries: both go with the rest
        self.assertEqual(self.order(its, {4: ('part', (2,)), 5: ('spread', (3, 4)), 9: ('none', ())}),
                         ['alpha', 'illustrate', 'assumption', 'reference', 'set-up', 'conclude', 'result'])

    def test_d090s_describe_is_always_last(self):
        its = [goes('list 1', 7, .01), goes('list 1', 8), goes('discovery', 1, .3)]
        self.assertEqual(self.order(its), ['alpha', 'method', 'describe'])

    def test_doubled_names_get_a_number_in_asking_order(self):
        self.assertEqual(t.renamed(['Set-up', 'set up', 'other way', 'SETUP!', 'x']),
                         ['Set-up', 'set up 2', 'other way', 'SETUP! 3', 'x'])
        self.assertEqual(t.renamed(['a', 'a', 'a 2']), ['a', 'a 2', 'a 2 2'])
        self.assertEqual(len({t.form(x) for x in t.renamed(['a', 'a 2', 'a', 'a'])}), 4)

    def test_a_role_named_other_or_none_stops_and_the_refusal_names_no_candidate(self):
        for name in ('Other', 'n-one', 'OTHER.'):
            with self.assertRaisesRegex(SystemExit, 'planner decides') as got:
                t.renamed(['alpha', name])
            self.assertNotIn(name, str(got.exception))
        self.assertEqual(t.renamed(['other'], roles=False), ['other'])
        with self.assertRaisesRegex(SystemExit, 'letter'):
            t.renamed(['--'])

    def test_each_source_gives_its_own_wording(self):
        book = dict(entries=ENTRIES)
        got = [t.worded(goes(*x), book, LIST_1, PRIOR) for x in (('discovery', 1), ('list 1', 1), ('list 2', 1))]
        self.assertEqual([(x['definition'], x['test']) for x in got], [
            ('Is of the alpha sort.', 'Does it seem alpha?'),
            ('Does recommend things.', 'Does it do recommend things?'),
            ('Holds a vase up.', 'Does it fit the definition of Plinth?')])


class PromptTests(unittest.TestCase):
    ROLES = [dict(name='alpha', definition='Is first.', test='Does it lead?'),
             dict(name='alpha two', definition='Is next.', test='Does it follow?')]
    VIEW = dict(heading='Pots', paragraphs=[dict(text='Pot one. Loose words. Pot two.', frame=['Pot one.', 'Pot two.']),
                                            dict(text='Pot three.', frame=['Pot three.'])])

    def test_the_inventory_is_mv38s_with_the_candidates(self):
        self.assertEqual(t.inventory(self.ROLES, 'Anything else.'), '\n'.join((
            'Inventory (role name: definition):', '- alpha: Is first.', '- alpha two: Is next.',
            '- other: Anything else.', 'Decision procedure (ask in order; take the first role whose question is '
            'answered yes):', '1. Does it lead? Then alpha.', '2. Does it follow? Then alpha two.',
            '3. Otherwise: other.', 'A sentence given as an example or as evidence takes the role of what it says '
            'itself.')))
        self.assertEqual(t.inventory(self.ROLES, 'Anything else.', examples=False) + '\n' + t.EXAMPLES,
                         t.inventory(self.ROLES, 'Anything else.'))  # the whole line goes, and nothing else
        for line in ('Inventory (role name: definition):', t.EXAMPLES,
                     'Decision procedure (ask in order; take the first role whose question is answered yes):'):
            self.assertIn(line, the_row('MV-38', 'MV-39'))

    def test_a_role_request_is_mv20s_display_of_the_whole_section(self):
        self.assertEqual(t.role_prompt(self.VIEW, (1, 3), 'INV'), mt._prompt(self.VIEW, (1, 3), 'INV', M))

    def test_a_mark_request_shows_a_sentence_and_its_neighbours_only(self):
        got = t.mark_prompt([(self.VIEW, 0), (self.VIEW, 2)], dict(test='Does it shine?', no=t.NO))
        self.assertIn('Question: Does it shine?\nno: it does not.\nunsure: you cannot tell.\n', got)
        shown = got[got.index('1. '):]
        self.assertEqual(shown, '1. Context before: (none)\n   SENTENCE: Pot one.\n   Context after: Pot two.\n'
                                '2. Context before: Pot two.\n   SENTENCE: Pot three.\n   Context after: (none)')
        self.assertNotIn('Pots', got)

    def test_a_mark_of_list_2_shows_its_definition_above_the_no_line(self):
        mark = dict(test='Does it fit the definition of Glossy?', no=t.NO, definition='Has a {shine}.')
        got = t.mark_prompt([(self.VIEW, 0)], mark | dict(source='list 2'))
        self.assertIn('Question: Does it fit the definition of Glossy?\nyes: Has a {shine}.\nno: it does not.\n', got)
        for source in ('list 1', 'discovery'):
            self.assertNotIn('shine', t.mark_prompt([(self.VIEW, 0)], mark | dict(source=source)))

    def test_the_rule_on_examples_goes_where_illustrate_is_among_the_roles(self):
        its, five = [goes('discovery', 3, .1), goes('discovery', 2, .2)], goes('list 1', 4)
        kept = lambda roles, verdicts: t.keeps_examples(roles, verdicts, LIST_1)
        self.assertTrue(kept(its, {}))
        self.assertFalse(kept([*its, five], {4: ('none', ())}))
        self.assertFalse(kept(its, {4: ('same', (3,))}))
        self.assertTrue(kept(its, {4: ('same', (1,))}))  # that entry does not go on
        self.assertTrue(kept([goes('list 1', 3), goes('list 2', 1)], {4: ('same', (3,))}))  # another list's number 3
        for verdict in ('part', 'spread'):
            self.assertTrue(kept(its, {4: (verdict, (3,))}))
        self.assertTrue(kept([*its, goes('discovery', 1, .3, name='illustrate')], {}))  # only the name is the same

    def test_the_no_lines_are_mv39s_for_d091s_five_only(self):
        self.assertEqual(set(t.NO_LINES), set(FIRST))
        for line in t.NO_LINES.values():
            self.assertIn(f'no: "{line}"', the_row('MV-39', 'MV-40'))

    def test_a_reply_is_matched_whole_and_a_name_that_starts_another_is_not_mistaken(self):
        names = ['set-up', 'set-up two', 'role 2']
        parse = lambda text, n=2: t.parse_roles(text, n, names)
        self.assertEqual(parse('1: Set up\n2: setup two.'), [1, 2])
        self.assertEqual(parse('1. role-2\n2. other'), [3, 0])
        self.assertEqual(parse('1: set\n2: set-up, since it leads'), [None, None])
        self.assertEqual(parse('1: set-up\n1: other'), [None, None])
        self.assertEqual(parse('1: set-up\n2: other\n3: other'), [None, None])  # a line outside the items
        self.assertEqual(t.parse_marks('1: Yes\n2: no.\n3: unsure', 3), ['yes', 'no', 'unsure'])
        self.assertEqual(t.parse_marks('1: yes, it is\n2: maybe', 2), [None, None])

    def test_the_rule_for_quantified_leaves_each_exclusion_out_once(self):
        for text in ('Pots are old [12, 3].', 'Pots are old (Potter et al., 1999a; Kiln 2004).',
                     'See Figure 3 for pots.',
                     'See Table 2.1.', 'Section 4 is on pots.', 'Chapter 12 ends.', 'Appendix 2 ends.',
                     'By Equation 7.',
                     'By Eq. 7 it holds.', 'In Fig. 4a pots.', 'Pot No. 5 is red.', '3. Pots are red.',
                     '(2) Pots are red.',
                     'On 12 March 2020 it fell.', 'On March 12, 2020 it fell.', 'On 2020-03-12 it fell.',
                     'It fell in 1850.', 'Pots are red.', 'The secondhand pot is one of them.'):
            self.assertFalse(t.states_a_number(text), text)
        for text in ('It has 3 pots.', 'It grew 5 % in 1999.', 'Some % of it.', 'Two pots.', 'A DOZEN pots.',
                     'Half of it.', 'It is twice as red.', 'A quarter of pots.', 'In 2500 pots.',
                     '1.5 litres of glaze.',
                     'Figure 3 shows 40 pots.', 'A third pot.', 'A million pots.', 'It holds 1,500 pots.'):
            self.assertTrue(t.states_a_number(text), text)


class FigureTests(unittest.TestCase):
    def test_kappa_and_shares_are_those_of_the_earlier_rows(self):
        rng = np.random.default_rng(4)
        a, b = rng.integers(0, 4, 300).tolist(), rng.integers(0, 4, 300).tolist()
        b = [x if rng.random() < .6 else y for x, y in zip(a, b)]
        a[3] = b[7] = None
        its = labels({M: a, D: b}, (1, 2, 3), docs=7)
        both = [(x, y, d) for x, y, d in zip(a, b, its.docs) if None not in (x, y)]
        one, two, doc = zip(*both)
        want = mi.agreement(one, two, doc, [0, 1, 2, 3], seed=42001)
        W = t.weights(its.docs, 42001)
        for i in (1, 2, 3):
            got = t.figure(t.role_counts(its, [i]), W)
            self.assertAlmostEqual(got['kappa'], want['per_move'][i]['kappa'], 12)
            np.testing.assert_allclose(got['kappa_interval'], want['per_move'][i]['ci'], atol=1e-12)
            self.assertAlmostEqual(got['share'][M], want['share_a'][i], 12)
            self.assertAlmostEqual(got['mean_share'], (want['share_a'][i] + want['share_b'][i]) / 2, 12)
        overall = t.overall(its, W)
        self.assertAlmostEqual(overall['kappa'], want['kappa'], 12)
        np.testing.assert_allclose(overall['kappa_interval'], want['kappa_ci'], atol=1e-12)

    def test_unsure_is_in_no_kappa_and_no_share(self):
        base = pairs(('yes', 'yes', 30), ('no', 'no', 60), ('yes', 'no', 4))
        more = pairs(('yes', 'yes', 30), ('no', 'no', 60), ('yes', 'no', 4), ('unsure', 'yes', 5), ('no', 'unsure', 5))
        one, two = (t.figure(t.mark_counts(labels(marks={1: x}), 1)) for x in (base, more))
        self.assertEqual(one['kappa'], two['kappa'])
        self.assertEqual(one['kappa'], t.figure(t.mark_counts(labels(marks={1: base}), 1))['kappa'])
        self.assertEqual(two['share'], {M: 34 / 99, D: 35 / 99})  # each over its own yes and no
        self.assertEqual(two['sentences'], 94)

    def test_a_resample_that_is_no_number_is_left_out_and_counted(self):
        its = labels(pairs((1, 1, 1), (0, 0, 3)), (1,), docs=4)  # one document holds the only 1
        got = t.figure(t.role_counts(its, [1]), t.weights(its.docs, 42001))
        self.assertGreater(got['kappa_left_out'], 300)
        self.assertEqual(got['kappa_interval'], [1., 1.])

    def test_near_the_line_where_an_interval_holds_its_bar(self):
        self.assertEqual(t.near(dict(share_interval=[.01, .05], kappa_interval=[.61, .8])), ['share'])
        self.assertEqual(t.near(dict(share_interval=[.03, .05], kappa_interval=[.4, .6])), ['share', 'kappa'])
        self.assertEqual(t.near(dict(share_interval=[None, None], kappa_interval=[.61, .8])), [])


class StateTests(unittest.TestCase):
    def state(self, *groups):
        return t.state(t.figure(t.role_counts(labels(pairs(*groups), (1,)), [1])))

    def test_the_share_is_read_before_the_kappa(self):
        self.assertEqual(self.state((1, 0, 2), (0, 0, 98)), t.RARE)  # rare and at odds: rare
        self.assertEqual(self.state((1, 1, 2), (0, 0, 98)), t.RARE)
        self.assertEqual(self.state((1, 0, 6), (0, 0, 94)), t.FAILED)
        self.assertEqual(self.state((1, 1, 3), (0, 0, 97)), t.PASSES)  # exactly 0.03

    def test_a_figure_that_is_no_number_fails(self):
        self.assertEqual(self.state((1, 1, 10)), t.FAILED)  # both give it always: no kappa
        self.assertEqual(self.state((None, 1, 10)), t.RARE)


class SettleTests(unittest.TestCase):
    """What the candidates come to, on planted tables."""
    def test_all_pass(self):
        got = t.settle(labels(pairs(*FIVE_GOOD), (1, 2, 3, 4, 5)))
        self.assertEqual({x['outcome'] for x in got['roles'].values()}, {'passed'})
        self.assertEqual((got['reading'], got['role_set'], got['left']), (2, 1, [1, 2, 3, 4, 5]))

    def test_the_role_readings_in_their_order(self):
        asked = (1, 2, 3, 4, 5)
        one = lambda *more: t.settle(labels(pairs(*FIVE_GOOD, *more), asked))
        self.assertEqual(one((None, 0, 56), (0, 0, 400))['reading'], 3)  # 400 of M's 900, 456 of D's 956
        # 166 and 167 of the 666 and 667 that M answered, under and over a quarter; of all 716 and 717 both are under
        self.assertEqual(one((None, 1, 50), (0, 0, 166))['reading'], 2)
        self.assertEqual(one((None, 1, 50), (0, 0, 167))['reading'], 3)
        self.assertEqual(one((None, 1, 50), (0, 0, 167))['outside'], {M: 167 / 667, D: 167 / 717})
        self.assertEqual(one((None, 1, 56))['reading'], 1)  # 56 of 556
        self.assertEqual(one((None, 1, 55))['reading'], 2)  # 55 of 555 is under 0.10
        self.assertEqual(one((0, 0, 166))['reading'], 2)
        self.assertEqual(one((0, 0, 167))['reading'], 3)
        self.assertEqual(t.settle(labels(pairs(*FIVE_GOOD[:4]), asked[:4]))['reading'], 4)
        self.assertEqual(one((None, 1, 56))['roles'][1]['outcome'], t.NO_OUTCOME)

    def test_a_role_that_is_not_left_counts_as_left_out(self):
        got = t.settle(labels(pairs(*FIVE_GOOD, (6, 0, 180)), (1, 2, 3, 4, 5, 6)))
        self.assertEqual(got['reading'], 3)
        self.assertEqual(got['outside'], {M: 180 / 680, D: 180 / 680})

    def test_too_rare_is_neither_merged_nor_a_partner(self):
        got = t.settle(labels(pairs(*FIVE_GOOD, (6, 7, 10), (7, 6, 1), (7, 0, 30)), (1, 2, 3, 4, 5, 6, 7)))
        self.assertEqual((got['roles'][6]['outcome'], got['roles'][6]['reason']), ('to be dropped', t.RARE))
        self.assertEqual((got['roles'][7]['outcome'], got['roles'][7]['reason']), ('to be dropped', t.ALONE))

    def test_two_failed_roles_become_one_under_the_partners_name(self):
        got = t.settle(labels(pairs(*FIVE_GOOD, (6, 7, 20), (7, 6, 20), (7, 7, 10)), (1, 2, 3, 4, 5, 6, 7)))
        self.assertEqual([got['roles'][i]['outcome'] for i in (6, 7)], ['merged'] * 2)
        self.assertEqual([got['roles'][i]['into'] for i in (6, 7)], [7, 7])  # 6 is the smaller and goes into 7
        self.assertEqual(got['left'], [1, 2, 3, 4, 5, 7])
        self.assertEqual(got['merges'][0]['words'], 'scored on the labels that led to the merge')

    def test_a_passed_partner_stays_alone_where_the_joined_role_fails(self):
        its = pairs(*FIVE_GOOD, (6, 1, 10), (6, 0, 60), (0, 6, 60), (0, 0, 40))
        got = t.settle(labels(its, (1, 2, 3, 4, 5, 6)))
        self.assertEqual(got['merges'][0]['passes'], False)
        self.assertEqual(got['roles'][1]['outcome'], 'passed')
        self.assertEqual((got['roles'][6]['outcome'], got['roles'][6]['reason']), ('to be dropped', t.JOINED_FAILS))

    def test_a_partner_in_a_merge_is_tried_no_further(self):
        # 6 (smallest) takes 7, its one partner; 8's only swaps are with 7, which is then in a merge already
        its = pairs(*FIVE_GOOD, (6, 7, 20), (7, 6, 20), (7, 7, 40), (7, 8, 14), (8, 7, 14), (8, 8, 20))
        one = labels(its, (1, 2, 3, 4, 5, 6, 7, 8))
        got = t.settle(one)
        self.assertEqual(len(got['merges']), 1)
        self.assertEqual(sorted(got['merges'][0]['roles']), [6, 7])
        self.assertEqual((got['roles'][8]['outcome'], got['roles'][8]['reason']), ('to be dropped', t.ALONE))

    def test_the_partner_is_the_most_swapped_and_of_equals_the_earlier(self):
        its = pairs(*FIVE_GOOD, (6, 3, 18), (2, 6, 18), (6, 4, 10), (6, 6, 2))
        self.assertEqual(t.settle(labels(its, (1, 2, 3, 4, 5, 6)))['merges'][0]['into'], 2)
        self.assertEqual(t.swapped_with(labels(its, (3, 2, 1, 4, 5, 6)), 6), 3)  # the order decides, not the number
        self.assertIsNone(t.swapped_with(labels(pairs((1, 0, 5), (0, 0, 5)), (1,)), 1))  # never other

    def two(self, again, revised=(('role', 6),), first=((6, 0, 30), (0, 6, 30))):
        asked = (1, 2, 3, 4, 5, 6)
        return t.settle(labels(pairs(*FIVE_GOOD, *first), asked), labels(pairs(*again), asked), set(revised))

    def test_a_revised_role_is_decided_on_set_2_alone(self):
        got = self.two([*FIVE_GOOD, (6, 6, 40)])
        self.assertEqual((got['roles'][6]['outcome'], got['roles'][6]['set'], got['role_set']),
                         ('passed after one revision', 2, 2))
        self.assertEqual(got['roles'][1]['set'], 1)
        got = self.two([*FIVE_GOOD, (6, 6, 5)])
        self.assertEqual((got['roles'][6]['outcome'], got['roles'][6]['reason']), ('to be dropped', t.RARE))
        got = self.two([*FIVE_GOOD, (6, 0, 30), (0, 6, 30)])
        self.assertEqual((got['roles'][6]['outcome'], got['roles'][6]['reason']), ('to be dropped', t.ALONE))

    def test_its_use_changed_with_the_wording(self):
        self.assertTrue(self.two([*FIVE_GOOD, (6, 6, 200)])['roles'][6]['use_changed'])
        self.assertFalse(self.two([*FIVE_GOOD, (6, 6, 40)])['roles'][6]['use_changed'])

    def test_a_passed_role_keeps_its_pass_unless_it_is_unsteady_beside_the_revised(self):
        good = FIVE_GOOD[1:]
        got = self.two([*good, (6, 6, 40), (1, 1, 30), (1, 0, 20), (0, 1, 20)])  # kappa 0.556, between the two bars
        self.assertEqual(got['roles'][1]['outcome'], 'passed')
        got = self.two([*good, (6, 6, 40), (1, 1, 7)])  # share 0.0157
        self.assertEqual(got['roles'][1]['outcome'], 'passed')
        got = self.two([*good, (6, 6, 40), (1, 1, 6)])
        self.assertEqual((got['roles'][1]['outcome'], got['roles'][1]['reason']), ('to be dropped', t.ALONE))
        self.assertEqual(got['roles'][1]['state'], t.UNSTEADY_BESIDE)

    def test_unsteady_roles_on_set_2_leave_every_role_without_an_outcome_and_marks_with_one(self):
        asked, marks = (1, 2, 3, 4, 5, 6), {1: pairs(('yes', 'yes', 160), ('no', 'no', 400))}
        one = labels(pairs(*FIVE_GOOD, (6, 0, 30), (0, 6, 30)), asked, marks)
        two = labels(pairs(*FIVE_GOOD, (6, 6, 40), (None, 1, 61)), asked)
        got = t.settle(one, two, {('role', 6)})
        self.assertEqual((got['reading'], got['left']), (1, []))
        self.assertEqual({x['outcome'] for x in got['roles'].values()}, {t.NO_OUTCOME})
        self.assertEqual(got['marks'][1]['outcome'], 'passed')

    def test_the_mark_readings_in_their_order(self):
        for number, groups in ((1, [('yes', 'yes', 89), ('unsure', 'no', 6), (None, 'no', 5)]),
                               (2, [('yes', 'no', 2), ('no', 'no', 98)]), (3, [('yes', 'yes', 10), ('no', 'no', 90)]),
                               (4, [('yes', 'no', 10), ('no', 'no', 90)])):
            got = t.settle(labels(marks={1: pairs(*groups)}))['marks'][1]
            self.assertEqual(got['number'], number)
            self.assertEqual(got['outcome'], 'passed' if number == 3 else 'to be dropped')
        self.assertEqual(t.mark_number(labels(marks={1: pairs(('unsure', 'no', 10), ('yes', 'yes', 90))}), 1), 4)

    def test_a_mark_has_no_partner_and_a_revised_one_reads_set_2(self):
        bad, good = pairs(('yes', 'no', 10), ('no', 'no', 90)), pairs(('yes', 'yes', 10), ('no', 'no', 90))
        one = labels(marks={1: bad, 2: bad})
        got = t.settle(one, labels(marks={2: good}), {('mark', 2)})
        self.assertEqual((got['marks'][1]['outcome'], got['marks'][1]['reason']), ('to be dropped', t.FAILED))
        self.assertEqual((got['marks'][2]['outcome'], got['marks'][2]['set']), ('passed after one revision', 2))

    def test_what_may_be_revised(self):
        bad, vague = pairs(('yes', 'no', 60), ('no', 'no', 500)), pairs(('unsure', 'no', 60), ('yes', 'no', 500))
        groups = [*FIVE_GOOD, (6, 0, 30), (0, 6, 30)]
        one = labels(pairs(*groups), (2, 1, 3, 4, 5, 6), {1: vague, 2: bad})
        self.assertEqual(t.revisable(one), [('role', 6), ('mark', 2)])
        one = labels(pairs(*FIVE_GOOD, (6, None, 60)), (1, 2, 3, 4, 5, 6), {2: bad})
        self.assertEqual(t.revisable(one), [('mark', 2)])

    def test_every_candidate_ends_in_one_outcome_over_random_tables(self):
        rng, seen, readings, marks_read = np.random.default_rng(7), set(), set(), set()
        for _ in range(1500):
            k, m, n = int(rng.integers(1, 15)), int(rng.integers(0, 4)), int(rng.integers(60, 300))
            asked = tuple(int(x) + 1 for x in rng.permutation(k))
            share = rng.dirichlet(np.full(k + 1, rng.choice([.3, 1., 5.])))
            agree, gone = rng.choice([.3, .6, .8, .95]), rng.choice([0, .02, .12])

            def table(asked_now, marks_now):
                a = rng.choice(k + 1, n, p=share)
                a = np.where(np.isin(a, asked_now), a, 0)
                b = np.where(rng.random(n) < agree, a, rng.choice([0, *asked_now], n))
                hide = lambda x: [None if rng.random() < gone else int(y) for y in x]
                its = {}
                for j in marks_now:
                    p = rng.choice([.01, .1, .4])
                    y = rng.random(n) < p
                    z = np.where(rng.random(n) < agree, y, rng.random(n) < p)
                    word = lambda x: [None if rng.random() < gone else 'unsure' if rng.random() < gone / 2 else
                                      'yes' if v else 'no' for v in x]
                    its[j] = {M: word(y), D: word(z)}
                return labels({M: hide(a), D: hide(b)} if len(asked_now) else None, asked_now, its,
                              docs=5) if len(asked_now) or its else None
            one = table(asked, range(1, m + 1))
            stands = {x for x in t.revisable(one) if rng.random() < .7}
            two = None
            if stands:
                again = t.asked_again(one, stands)
                two = table(again['roles'], again['marks'])
            got = t.settle(one, two, stands)
            self.assertEqual((set(got['roles']), set(got['marks'])), (set(asked), set(range(1, m + 1))))
            for x in got['roles'].values():
                self.assertIn(x['outcome'], t.OUTCOMES if got['reading'] != 1 else (t.NO_OUTCOME,))
            for x in got['marks'].values():
                self.assertIn(x['outcome'], set(t.OUTCOMES) - {'merged'})
            in_merges = [i for x in got['merges'] for i in x['roles']]
            self.assertEqual(len(in_merges), len(set(in_merges)))  # one merge at most
            merged = {i for i, x in got['roles'].items() if x['outcome'] == 'merged'}
            self.assertEqual(merged, {i for x in got['merges'] if x['passes'] for i in x['roles']})
            for i, x in got['roles'].items():
                self.assertEqual(i in got['left'], x['outcome'].startswith('passed') or x.get('into') == i)
                self.assertEqual(x['outcome'] == 'to be dropped',
                                 bool(x.get('reason')) and x['outcome'] != t.NO_OUTCOME)
            seen |= {x['outcome'] for its in (got['roles'], got['marks']) for x in its.values()}
            readings.add(got['reading'])
            marks_read |= {x['number'] for x in got['marks'].values()}
        self.assertEqual(seen, {*t.OUTCOMES, t.NO_OUTCOME})
        self.assertEqual((readings, marks_read), ({1, 2, 3, 4}, {1, 2, 3, 4}))


class RevisionTests(unittest.TestCase):
    OLD = dict(name='alpha', definition='Is of the alpha sort.', test='Does it seem alpha?')

    def test_a_reply_is_two_lines_within_their_lengths(self):
        good = 'definition: Opens a pot.\ntest: Does it open a pot?'
        want = dict(definition='Opens a pot.', test='Does it open a pot?')
        for text in (good, f'\n**Definition:** Opens a pot.\n- Test: Does it open a pot?\n', f'```\n{good}\n```'):
            self.assertEqual(t.parse_revision(text), want)
        for text in ('', 'definition: Opens a pot.', good + '\ntest: Does it?', good.replace('Does it', 'Will it'),
                     good.replace('Opens', 'w ' * 39), good.replace('open', 'w ' * 30), 'definition:\ntest: Does it?',
                     good + '\nname: beta'):
            self.assertIsNone(t.parse_revision(text), text)
        self.assertIsNotNone(t.parse_revision(good.replace('Opens', 'w ' * 38)))  # exactly 40 words

    def test_unchanged(self):
        self.assertTrue(t.unchanged(self.OLD, dict(definition='Is of  the alpha sort.', test='Does it seem alpha?')))
        self.assertFalse(t.unchanged(self.OLD, dict(definition='Is of the alpha sort.', test='Does it seem red?')))

    def test_the_split_sentences_one_generator_and_at_most_two_a_document(self):
        one = labels(pairs(*FIVE_GOOD, (6, 0, 40), (0, 6, 20), (7, 1, 50)), (1, 2, 3, 4, 5, 6, 7),
                     {1: pairs(('yes', 'no', 70), ('unsure', 'yes', 40), ('no', 'no', 500))}, docs=15)
        keys = [('role', 6), ('role', 7), ('mark', 1)]
        got, rng = t.split_sentences(one, keys), np.random.default_rng(42003)
        want = {('role', 6): range(500, 560), ('role', 7): range(560, 610), ('mark', 1): range(70)}
        for key in keys:
            its, taken = list(want[key]), []
            for i in rng.permutation(len(its)):
                if len(taken) < 20 and sum(one.docs[x] == one.docs[its[i]] for x in taken) < 2:
                    taken.append(its[i])
            self.assertEqual(got[key], taken)
            self.assertEqual(len(taken), 20)


class MoneyTests(unittest.TestCase):
    def test_the_cap_is_exactly_one_and_a_half_times_the_cost(self):
        price = dict(input_per_million=.3, output_per_million=1.2)
        self.assertEqual(t.cost(price, 2_000_000, 100_000), .72)
        self.assertEqual(t.cap_of(.72), 1.5 * .72)

    def test_the_attempts_allowed_follow_the_stages_asked(self):
        first = dict(smoke=2, set1=100, set2=40, person=20)
        self.assertEqual([t.allowed(first, x) for x in (['smoke'], ['smoke', 'set1'], list(first))], [2, 137, 218])


# --- the trial client ---------------------------------------------------------------------------------------------

class Body:
    def __init__(self, body):
        self.body = body

    def open(self, req, timeout):
        self.sent = json.loads(req.data)
        raw = self.body if isinstance(self.body, bytes) else json.dumps(self.body).encode()
        return contextlib.closing(SimpleNamespace(read=lambda: raw, close=lambda: None))


class ClientTests(unittest.TestCase):
    def ask(self, reader, body):
        opener = Body(body)
        env = dict(MINIMAX_API_KEY='k-invented', DEEPSEEK_API_KEY='k-invented')
        with mock.patch.dict('os.environ', env), mock.patch('urllib.request.build_opener', lambda *a: opener):
            return t.Reader(reader).ask('Say.'), opener.sent

    def body(self, text='1: other', finish='stop'):
        return dict(model='deepseek-v4-flash-x', usage=dict(prompt_tokens=7, completion_tokens=3),
                    choices=[dict(finish_reason=finish, message=dict(content=text))])

    def test_the_wrapped_client_gives_the_model_field_and_the_tokens(self):
        for reader, name in ((M, 'MiniMax-M3'), (D, 'deepseek-flash')):
            got, sent = self.ask(reader, self.body())
            self.assertEqual((got['text'], got['cut'], got['model'], got['prompt_tokens'], got['completion_tokens']),
                             ('1: other', False, 'deepseek-v4-flash-x', 7, 3))
            self.assertEqual((sent['model'], sent['temperature']), (name, 0))
        got, _ = self.ask(D, self.body(finish='length'))  # a reply cut for length was paid for too
        self.assertEqual((got['text'], got['cut'], got['completion_tokens']), ('', True, 3))

    def test_the_pinned_client_is_left_as_it_is(self):
        self.assertIs(t.tp.json, json)
        self.assertEqual(t.tp.PROVIDERS['deepseek'][2], 'deepseek-v4-flash')

    def test_d_is_the_model_that_mv40_asked_and_is_still_asked_for_plain_text(self):
        self.assertEqual(t.ALIASES, {M: 'MiniMax-M3', D: t.ol.READERS['D']})
        _, sent = self.ask(D, self.body())
        self.assertEqual((sent['model'], sent['thinking']), ('deepseek-flash', {'type': 'disabled'}))
        self.assertNotIn('response_format', sent)  # MV-40's, for its JSON replies

    def test_no_choices_is_no_reply(self):
        with self.assertRaises(mr._Lost):
            self.ask(D, dict(model='x', base_resp=dict(status_code=1)))

    def test_a_body_that_is_not_json_is_lost_and_no_reply(self):
        for raw in (b'', b'<html>bad gateway</html>', b'{"model": "m-1", "choi', b'\xff\xfe'):
            with self.assertRaises(mr._Lost) as got:
                self.ask(D, raw)
            self.assertFalse(got.exception.length)  # so it is sent again
        got, _ = self.ask(D, {k: v for k, v in self.body().items() if k != 'model'})
        self.assertIsNone(got['model'])  # a body that is read and names no model still stops the row
        self.assertEqual(self.ask(D, self.body() | dict(model=''))[0]['model'], '')  # as does an empty name
        got, _ = self.ask(D, self.body(text=''))  # an empty reply was read: one of the three
        self.assertEqual((got['text'], got['model']), ('', 'deepseek-v4-flash-x'))


# --- the stages, end to end ---------------------------------------------------------------------------------------

TODAY = '2026-12-20'


def view_of(doc, n):
    text = [f'Vase {doc} {k} stands.' for k in range(n)]
    return dict(heading=f'Shelf {doc}', paragraphs=[dict(text=' '.join(text), frame=text)])


class Fake:
    """A reader that answers from the planted tables; ``turn`` may change a reply before it goes out."""
    def __init__(self, world, reader):
        self.world, self.reader = world, reader

    def ask(self, text):
        self.world.asked.append((self.reader, text))
        if self.world.turn and (got := self.world.turn(self.reader, text)):
            if isinstance(got, Exception):
                raise got
            return dict(text='', cut=False, seconds=1., model='m-1', prompt_tokens=10, completion_tokens=5) | got
        question = re.search(r'^Question: (.*)$', text, re.M)
        its = re.findall(r'^(?:(\d+)\.| ) .*?SENTENCE: (.*)$', text, re.M) if not question else \
            [(str(i), s) for i, s in enumerate(re.findall(r'^   SENTENCE: (.*)$', text, re.M), 1)]
        say = self.world.say(self.reader, question and question[1], text)
        return dict(text='\n'.join(f'{n}: {say(s)}' for n, s in its), cut=False, seconds=1., model='m-1',
                    prompt_tokens=10, completion_tokens=5)


class World(unittest.TestCase):
    MARKS = [goes('discovery', 6, .2), goes('list 1', 18)]
    ENTRIES, ANNOTATORS = ENTRIES, ('L', 'D')  # MV-41's sealed entries and its readers
    MORE, VERDICTS = (), {}  # further roles that go on, and verdicts of MV-41's judges besides the planted one

    def setUp(self):
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.book, self.asked, self.turn = self.out/'mv41', [], None
        self.person, self.records = self.out/'mv33', self.out/'records'
        for path in (self.book, self.records, self.person):
            path.mkdir()
        self.main, self.unmerged = set(), set()
        docs = [f'd{i}' for i in range(12)]
        sets = {1: [((d, 's'), 0, 20) for d in docs], 2: [((d, 's'), 20, 40) for d in docs[:10]]}
        views = {(d, 's'): view_of(d, 40) for d in docs} | {('e', 's'): view_of('e', 12), ('p', 's'): view_of('p', 24)}
        self.sources = t.Sources(sets=sets, views=views, smoke=(('e', 's'), 0, 12), person=[(('p', 's'), 0, 24)],
                                 other='Anything else.', moves=[dict(name=x, definition=f'{x}.', **{'not': 'no.'})
                                                                for x in t.MOVES], hashes=dict(text='t'))
        self.stand_in = SimpleNamespace(
            LIST_1=LIST_1, prior_list=lambda: PRIOR, brief=brief, parse_verdicts=parse_verdicts, OUT=self.book,
            LIST_2=self.book/'list-2.json', recorded_on_main=lambda digest: digest in self.main)
        self.stand_in.LIST_2.write_text('[]')
        for name, value in dict(_sources=lambda root: self.sources, _mv41=lambda: self.stand_in, _today=lambda: TODAY,
                                MV33=self.person, MV33_RECORD=self.out/'move-gold.md').items():
            self.enterContext(mock.patch.object(t, name, value))
        self.enterContext(mock.patch.object(t.os, 'fsync', lambda fd: None))
        self.enterContext(mock.patch.dict('os.environ', GQ_LEASE=''))  # the gate itself may hold a lease
        self.enterContext(mock.patch.object(t.ms, 'on_main', lambda p: Path(p).name not in self.unmerged
                                            and Path(p).is_file()))
        self.seal()

    def seal(self):
        write = lambda name, value: (self.book/name).write_text(json.dumps(value))
        write('codebook.json', dict(row='MV-41', readers=[dict(reader=x) for x in self.ANNOTATORS], entries=self.ENTRIES))
        sha = lambda name: mz.ec.sha256(self.book/name)
        self.codebook = sha('codebook.json')
        write('seal.json', dict(codebook_sha256=self.codebook, list_2_sha256=mz.ec.sha256(self.stand_in.LIST_2)))
        self.main |= {self.codebook, mz.ec.sha256(self.stand_in.LIST_2)}
        roles = [goes('discovery', i, e['mean_share']) for i, e in enumerate(self.ENTRIES[:5], 1)] + [
            goes('list 1', 7), *self.MORE]
        write('candidates.json', dict(row='MV-41', roles=dict(goes=roles, cut=[]), marks=dict(goes=self.MARKS, cut=[])))
        write('comparison.json', dict(lists={'1': {str(c['number']): dict(
            verdict='none', entries=[]) for c in LIST_1} | {'18': dict(verdict='same', entries=[7])} | {
                str(n): dict(verdict=v, entries=list(its)) for n, (v, its) in self.VERDICTS.items()}, '2': {}}))
        write('results.json', dict(number=3, seal=dict(codebook_sha256=self.codebook), files_sha256={
            n: sha(n) for n in ('candidates.json', 'comparison.json')}))

    GIVEN = dict(price=dict(input_per_million=.3, output_per_million=1.2, page='https://example.org/price',
                            read_on=TODAY), tokens_per_byte=dict(value=.5, basis='invented'), sealed_entries=7)
    READY = dict(name='glaze-detector', source='example.org/glaze', revision='abc', licence='MIT',
                 classes=['no', 'yes'], kind='mark', scores='softmax', threshold=None, max_tokens=64, pad_token_id=0)

    def freeze(self, baselines=(), **changes):
        given = {k: v for k, v in (self.GIVEN | dict(codebook_sha256=self.codebook) | changes).items() if v is not None}
        (self.out/'given.json').write_text(json.dumps(given))
        (self.out/'baselines.json').write_text(json.dumps(list(baselines)))
        return t.freeze(None, self.run_out, self.out/'given.json', self.out/'baselines.json')

    @property
    def run_out(self):
        return self.out/'run'

    def record(self, **changes):
        value = dict(gate=t.GATE, row='MV-42', threshold='x', metric='x', confirmed_by='x',
                     confirmed_at='2026-12-20T00:00:00Z', aliases=t.ALIASES, opt_in='D-019, D-092, D-094',
                     freeze_sha256=mz.ec.sha256(self.run_out/'freeze.json'), module_sha256=mz.ec.sha256(t.__file__),
                     texts=dict(revise=t.REVISE, crosswalk=t.CROSS, neighbours=NEIGHBOURS))
        (self.records/f'{t.GATE}.json').write_text(json.dumps(value | changes))

    def stage(self, *args, **more):
        return t.run(*args, None, self.run_out, self.records, reader_of=lambda r: Fake(self, r), **more)

    def listed(self, baselines=()):
        self.freeze(baselines)
        self.record()
        got = self.stage('candidates', None)
        self.main.add(got['list_sha256'])
        return got

    def number(self, text):
        return int(re.search(r'Vase \w+ (\d+)', text)[1])

    # The planted answers: in every document, by the sentence's number. On set 1 the readers split over omega.
    def say(self, reader, question, text):
        if question:
            split = 'wobbly' not in question and 'quantified' in question and reader == D
            return lambda s: 'yes' if self.number(s) % 4 == (1 if split else 0) else 'no'
        names = ['alpha', 'beta', 'gamma', 'delta', 'omega', 'describe', 'other', 'beta', 'gamma', 'delta']

        def role(s):
            i = self.number(s)
            if i % 10 == 4 and i < 20 and 'REVISED' not in text:
                return 'omega' if reader == M or i == 4 else 'other'
            if i % 10 == 6 and i < 20 and reader == D and 'REVISED' not in text:
                return 'omega'
            return names[i % 10]
        return role

    def label(self, number):
        return [self.stage('label', reader, number=number) for reader in (M, D)]

    def to_set_1(self, **more):
        self.listed(**more)
        for reader in (M, D):
            self.stage('smoke', reader)

    def revise(self, same='same'):
        self.stage('revise', 'briefs')
        for path in list(self.run_out.glob('revise-*.txt')):
            test = 'Does it bear REVISED marks?'
            path.with_name(path.name.replace('.txt', '.reply-1.txt')).write_text(
                f'definition: Is of the REVISED sort.\ntest: {test}')
        self.stage('revise', 'same')
        for path in list(self.run_out.glob('same-*.txt')):
            path.with_name(path.name.replace('.txt', '.reply.txt')).write_text(f'1 | {same} | 1 | it is')
        got = self.stage('revise', 'settle')
        self.main.add(got['revisions_sha256'])
        return got


class FreezeTests(World):
    def test_it_refuses_while_something_of_the_freeze_is_missing(self):
        for name in ('price', 'tokens_per_byte', 'sealed_entries', 'codebook_sha256'):
            with self.assertRaisesRegex(SystemExit, name):
                self.freeze(**{name: None})
        for field in self.GIVEN['price']:
            with self.assertRaisesRegex(SystemExit, field):
                self.freeze(price={k: v for k, v in self.GIVEN['price'].items() if k != field})
        with self.assertRaisesRegex(SystemExit, 'licence'):
            self.freeze([{k: v for k, v in self.READY.items() if k != 'licence'}])
        with self.assertRaisesRegex(SystemExit, 'six'):
            self.freeze([self.READY] * 7)
        with self.assertRaisesRegex(SystemExit, 'day'):
            self.freeze(price=self.GIVEN['price'] | dict(read_on='2026-12-19'))
        with self.assertRaisesRegex(SystemExit, 'missing'):
            t.freeze(None, self.run_out, self.out/'given.json', None)
        self.assertFalse((self.run_out/'freeze.json').exists())

    def test_it_refuses_another_codebook_or_one_whose_hash_is_not_on_main(self):
        with self.assertRaisesRegex(SystemExit, 'codebook'):
            self.freeze(codebook_sha256='0' * 64)
        with self.assertRaisesRegex(SystemExit, 'entries'):
            self.freeze(sealed_entries=8)
        self.main.clear()
        with self.assertRaisesRegex(SystemExit, 'main'):
            self.freeze()

    def test_the_cap_is_counted_from_the_text_and_no_name_stands_in_it(self):
        got = self.freeze([self.READY])
        self.assertEqual(got['cap_usd'], 1.5 * got['bound']['cost_usd'])
        self.assertEqual(got['bound']['cost_usd'], t.cost(self.GIVEN['price'], **{
            k: got['bound'][D][k] for k in ('tokens_in', 'tokens_out')}))
        self.assertGreater(got['bound'][M]['tokens_in'], got['bound'][D]['tokens_in'])
        text = (self.run_out/'freeze.json').read_text()
        for e in ENTRIES:
            self.assertNotIn(e['name'], text)
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.freeze()

    def test_the_modules_own_texts_stand_in_the_freeze_in_full(self):
        texts = self.freeze()['texts']
        self.assertEqual((texts['revise'], texts['crosswalk'], texts['neighbours']), (t.REVISE, t.CROSS, NEIGHBOURS))
        shown = t.mark_display(view_of('z', 3), 1)
        self.assertEqual(shown, NEIGHBOURS.format(before='Vase z 0 stands.', sentence='Vase z 1 stands.',
                                                    after='Vase z 2 stands.'))
        for line in (texts['no_stays'], texts['both_asked']):
            self.assertIn(line.split('{')[0], the_row('MV-42', 'MV-43'))

    def test_the_bound_counts_the_yes_line_of_a_list_2_mark(self):
        worst = t.longest(ENTRIES, LIST_1, PRIOR)
        sent = []
        real = t.tokens_of
        with mock.patch.object(t, 'tokens_of', lambda text, rate: sent.append(text) or real(text, rate)):
            t.bound(self.sources, worst, self.GIVEN)
        asked = [x for x in sent if 'Question: ' in x]
        self.assertTrue(asked)
        for text in asked:
            self.assertIn(f"\nyes: {worst['definition']}\nno: ", text)

    def test_the_bound_is_over_what_is_then_sent(self):
        self.to_set_1()
        self.label(1)
        self.revise()
        self.label(2)
        bound = json.loads((self.run_out/'freeze.json').read_bytes())['bound']
        for reader in (M, D):
            sent = sum(len(x.encode()) for r, x in self.asked if r == reader)
            self.assertLess(.5 * sent, bound[reader]['tokens_in'])


class RefusalTests(World):
    SENDING = (('smoke', M), ('label', M), ('label', D), ('marks', 'ask'))

    def refused(self, why, stages=SENDING, **more):
        for stage in stages:
            with self.assertRaisesRegex(SystemExit, why):
                self.stage(*stage, **dict(reader=M) | more)
        self.assertEqual(self.asked, [])

    def test_nothing_is_sent_before_the_record_stands_on_main_byte_for_byte(self):
        self.freeze()
        self.refused('cannot read')
        self.record()
        self.unmerged.add(f'{t.GATE}.json')
        self.refused('not merged')
        self.unmerged.clear()
        self.record(freeze_sha256='0' * 64)
        self.refused('freeze differs')
        self.record(module_sha256='0' * 64)
        self.refused('module differs')
        self.record(opt_in='D-092')
        self.refused('D-019')
        for row in (None, 'MV-41', 'MV-42 '):  # MV-41's compare looks for exactly this
            self.record(row=row)
            self.refused('row')
        texts = dict(revise=t.REVISE, crosswalk=t.CROSS, neighbours=NEIGHBOURS)
        for held in (None, {k: texts[k] for k in ('revise', 'crosswalk')}, texts | dict(revise=t.REVISE[:-1])):
            self.record(texts=held)
            self.refused('in full')

    def test_nothing_is_sent_before_the_lists_hash_stands_on_main(self):
        self.freeze()
        self.record()
        self.refused('candidates comes first')
        got = self.stage('candidates', None)
        self.refused('list.*main')
        self.main.add(got['list_sha256'])
        path = self.run_out/'list.json'
        path.write_text(path.read_text().replace('alpha', 'alphb'))
        self.refused('list.*main')

    def test_candidates_refuses_another_codebook_and_another_list(self):
        self.freeze()
        self.record()
        path = self.book/'candidates.json'
        held = path.read_text()
        path.write_text(held.replace('0.3', '0.4'))
        with self.assertRaisesRegex(SystemExit, 'candidates.json'):
            self.stage('candidates', None)
        path.write_text(held)
        (self.book/'codebook.json').write_text('{}')
        with self.assertRaisesRegex(SystemExit, 'codebook'):
            self.stage('candidates', None)

    def test_labels_wait_for_both_smokes(self):
        self.listed()
        self.stage('smoke', M)
        self.asked.clear()
        self.refused('smoke', [('label', M)])

    def test_set_2_waits_for_the_revisions_hash(self):
        self.to_set_1()
        self.label(1)
        self.asked.clear()
        self.refused('revise', [('label', M)], number=2)
        self.main, kept = set(self.main), set(self.main)
        got = self.revise()
        self.main = kept - {got['revisions_sha256']}
        self.refused('revisions.*main', [('label', M)], number=2)

    def test_set_2_is_not_asked_where_no_revision_stands(self):
        self.to_set_1()
        self.label(1)
        self.assertEqual(self.revise(same='part')['stand'], 0)
        self.asked.clear()
        self.refused('no revision stands', [('label', M)], number=2)

    def test_the_baselines_classes_are_fixed_before_any_label(self):
        self.to_set_1(baselines=[self.READY])
        self.asked.clear()
        self.refused('baselines', [('label', M)])
        path = self.out/'map.json'
        path.write_text(json.dumps({'mark 1': dict(baseline=1, **{'class': 'yes'})}))
        self.stage('baselines', 'map', file=path)
        self.label(1)
        (self.run_out/'map.json').unlink()
        with self.assertRaisesRegex(SystemExit, 'label'):
            self.stage('baselines', 'map', file=path)

    def test_marks_is_refused_before_mv33_is_read(self):
        self.to_set_1()
        self.asked.clear()
        for step in ('briefs', 'crosswalk', 'ask', 'score'):
            with self.assertRaisesRegex(SystemExit, 'MV-33'):
                self.stage('marks', step, reader=M)
        self.assertEqual(self.asked, [])


class SendingTests(World):
    def events(self, reader):
        return [json.loads(x) for x in (self.run_out/f'requests-{reader}.jsonl').read_text().splitlines()]

    def test_a_smoke_that_does_not_parse_stops_the_row(self):
        self.listed()
        self.turn = lambda r, text: dict(text='well')
        with self.assertRaisesRegex(SystemExit, 'smoke'):
            self.stage('smoke', M)
        self.turn = None
        n = len(self.asked)
        with self.assertRaisesRegex(SystemExit, 'smoke'):
            self.stage('smoke', M)
        self.assertEqual(len(self.asked), n)

    def lose(self, whys, marks=False):
        """Lose the next smokes of one task, one for each reason, and answer everything else."""
        whys = list(whys)
        self.turn = lambda r, text: mr._Lost(whys.pop(0)) if whys and ('Question: ' in text) == marks else None

    def sent(self, reader):
        return [e['arm'] for e in self.events(reader) if e['event'] == 'sent']

    def test_a_lost_smoke_is_sent_once_more_by_the_same_command(self):
        for why in ('connection', 'http 502', 'the body is not JSON', 'no_choices, 1039'):
            with self.subTest(why), tempfile.TemporaryDirectory(dir=self.out) as out, \
                    mock.patch.object(type(self), 'run_out', Path(out)/'run'):
                self.listed()
                self.lose([why])
                with self.assertRaisesRegex(SystemExit, r'^waiting: the smoke of roles was lost \(.*once more$'):
                    self.stage('smoke', M)
                self.assertEqual(self.sent(M), ['smoke:roles', 'smoke:marks'])  # the other task's is not held back
                self.assertFalse((self.run_out/'smoke-M.json').exists())
                self.assertTrue(self.stage('smoke', M)['complete'])
                self.assertEqual(self.sent(M), ['smoke:roles', 'smoke:marks', 'smoke:roles'])
                self.assertEqual(len({e['prompt_sha256'] for e in self.events(M)
                                      if e['event'] == 'sent' and e['arm'] == 'smoke:roles'}), 1)
                self.assertTrue(json.loads((self.run_out/'smoke-M.json').read_bytes())['passed'])
                self.stage('smoke', M)  # nothing is sent after both have passed
                self.assertEqual(len(self.sent(M)), 3)

    def test_a_smoke_lost_twice_is_sent_no_more_and_holds_only_itself_back(self):
        for marks, (gone, other) in ((False, ('roles', 'marks')), (True, ('marks', 'roles'))):
            with self.subTest(gone), tempfile.TemporaryDirectory(dir=self.out) as out, \
                    mock.patch.object(type(self), 'run_out', Path(out)/'run'):
                self.listed()
                self.lose(['connection', 'timeout'], marks)
                with self.assertRaisesRegex(SystemExit, 'waiting'):
                    self.stage('smoke', M)
                for _ in range(2):  # the second call sends nothing
                    with self.assertRaisesRegex(SystemExit, f'^stopped: the smoke of {gone} was lost twice.*planner'):
                        self.stage('smoke', M)
                self.assertEqual(sorted(self.sent(M)), sorted([f'smoke:{gone}'] * 2 + [f'smoke:{other}']))
                self.assertEqual([e['arm'] for e in self.events(M) if e['event'] == 'outcome'], [f'smoke:{other}'])
                self.assertTrue(self.stage('smoke', D)['complete'])
                for reader in (M, D):  # the other stages wait on every smoke
                    with self.assertRaisesRegex(SystemExit, 'smoke'):
                        self.stage('label', reader, number=1)
                self.assertFalse([x for r in (M, D) for x in self.sent(r) if not x.startswith('smoke')])

    def test_a_stopped_smoke_is_told_before_a_waiting_one(self):
        self.listed()
        lost = {'smoke:marks': (True, 'connection'), 'smoke:roles': (False, 'timeout')}  # waiting is named first here
        with mock.patch.object(t._Run, 'lost_smokes', lambda me: lost):
            with self.assertRaisesRegex(SystemExit, r'^stopped: the smoke of roles .*planner decides; waiting: the smoke of marks '):
                self.stage('smoke', M)

    def test_both_tasks_of_a_reader_may_each_be_lost_once(self):
        self.listed()
        self.turn = lambda r, text: mr._Lost('connection')
        with self.assertRaisesRegex(SystemExit, 'the smoke of roles .*the smoke of marks '):
            self.stage('smoke', D)
        self.turn = None
        self.assertTrue(self.stage('smoke', D)['complete'])  # four requests, over 1.35 times two
        self.stage('smoke', M)
        self.turn = lambda r, text: dict(text='no line')
        got = self.stage('label', D, number=1)
        self.assertEqual(got['stop'], 'attempts cap; no reading, the planner decides')
        first = got['first_requests']
        self.assertEqual(got['requests'], (first['smoke'] + first['set1']) * 135 // 100)  # the four are in it

    def test_one_readers_lost_smoke_does_not_hold_the_others_back(self):
        self.listed()
        self.lose(['connection'])
        with self.assertRaisesRegex(SystemExit, 'waiting'):
            self.stage('smoke', M)
        self.assertTrue(self.stage('smoke', D)['complete'])
        with self.assertRaisesRegex(SystemExit, 'smokes of both'):
            self.stage('label', D, number=1)
        self.assertTrue(self.stage('smoke', M)['complete'])
        self.assertTrue(all(x['complete'] for x in self.label(1)))

    def test_a_smoke_answered_and_not_passing_is_never_sent_again(self):
        for first in ([], ['connection']):  # at once, or after the one more
            with self.subTest(first), tempfile.TemporaryDirectory(dir=self.out) as out, \
                    mock.patch.object(type(self), 'run_out', Path(out)/'run'):
                self.listed()
                self.lose(first)
                if first:
                    with self.assertRaisesRegex(SystemExit, 'waiting'):
                        self.stage('smoke', M)
                self.turn = lambda r, text: None if 'Question: ' in text else dict(text='well')
                for _ in range(2):
                    with self.assertRaisesRegex(SystemExit, 'a smoke did not pass'):
                        self.stage('smoke', M)
                self.assertEqual(self.sent(M).count('smoke:roles'), len(first) + 1)

    def test_a_smoke_that_timed_out_or_met_another_status_stops_as_before(self):
        for why in ('timeout', 'http 504', 'http 429', 'other', 'unknown', 'http_status, x'):
            with self.subTest(why), tempfile.TemporaryDirectory(dir=self.out) as out, \
                    mock.patch.object(type(self), 'run_out', Path(out)/'run'):
                self.listed()
                self.lose([why])
                for _ in range(2):
                    with self.assertRaisesRegex(SystemExit, '^stopped: .*smoke'):
                        self.stage('smoke', M)
                self.assertEqual(self.sent(M), ['smoke:roles'])

    def test_a_smoke_whose_command_died_is_not_sent_again(self):
        self.listed()
        with mock.patch.object(Fake, 'ask', side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.stage('smoke', M)
        with self.assertRaisesRegex(SystemExit, 'a smoke did not pass'):
            self.stage('smoke', M)
        self.assertEqual(self.sent(M), ['smoke:roles'])

    def test_a_lost_smoke_counts_toward_the_money(self):
        self.listed()
        snapshot = json.loads((self.run_out/'freeze.json').read_bytes())
        work = t._Run(self.run_out, 'z', D, snapshot, Fake(self, D), dict(smoke=2))
        snapshot['cap_usd'] = 1.5 * t.cost(snapshot['given']['price'], *work.worst('x'))
        self.turn = lambda r, text: mr._Lost('connection')
        with self.assertRaises(SystemExit):
            work.request('smoke:roles', 0, 1, 'x')
        with self.assertRaisesRegex(t._Capped, 'spend'):
            work.request('smoke:roles', 0, 1, 'x')
        self.assertEqual(len(self.asked), 1)

    def test_three_attempts_and_then_the_job_is_unanswered(self):
        self.to_set_1()
        self.asked.clear()
        self.turn = lambda r, text: dict(text='1: alpha') if 'Vase d0 0 stands.\n2. SENTENCE' in text else None
        self.assertTrue(self.stage('label', M, number=1)['complete'])
        self.assertEqual(sum('Vase d0 0 stands.\n2. SENTENCE' in x for _, x in self.asked), 3)
        its = [e for e in self.events(M) if e['event'] == 'outcome' and e['arm'] == 'set1:roles']
        self.assertEqual(its[0]['labels'], [None] * 5)
        n = len(self.asked)
        self.stage('label', M, number=1)  # no job with an outcome is sent again
        self.assertEqual(len(self.asked), n)

    def test_the_spend_cap_stops_before_the_request_that_could_pass_it(self):
        self.listed()
        snapshot = json.loads((self.run_out/'freeze.json').read_bytes())
        work = t._Run(self.run_out, 'x', D, snapshot, Fake(self, D), dict(set1=1000))
        snapshot['cap_usd'] = 2.5 * t.cost(snapshot['given']['price'], *work.worst('x' * 100))
        self.turn = lambda r, text: dict(text='1: alpha', prompt_tokens=None, completion_tokens=None)
        with self.assertRaisesRegex(t._Capped, 'spend'):
            for i in range(5):
                work.request('set1:roles', i, 1, 'x' * 100)
        self.assertEqual(len(self.asked), 2)  # a reply without tokens counts at the bound; a third could pass 2.5
        self.assertLessEqual(work.spent(), snapshot['cap_usd'])
        self.assertEqual(work.used(), 2)  # the one not sent is not written as sent

    def test_the_tokens_the_provider_reports_are_what_is_spent_and_a_loss_counts_at_the_bound(self):
        self.listed()
        snapshot = json.loads((self.run_out/'freeze.json').read_bytes())
        price = snapshot['given']['price']
        work = t._Run(self.run_out, 'y', D, snapshot, Fake(self, D), dict(set1=1000))
        work.request('set1:roles', 0, 1, 'x')
        self.assertEqual(work.spent(), t.cost(price, 10, 5))
        self.turn = lambda r, text: mr._Lost('timeout')
        with self.assertRaisesRegex(SystemExit, 'waiting'):
            work.request('set1:roles', 1, 1, 'x')
        a, b = work.worst('x')
        self.assertAlmostEqual(work.spent(), t.cost(price, 10 + a, 5 + b), 15)

    def test_a_count_over_the_bound_stops(self):
        self.listed()
        self.turn = lambda r, text: dict(text='x', prompt_tokens=10 ** 6)
        with self.assertRaisesRegex(SystemExit, 'bound'):
            self.stage('smoke', D)

    def test_the_attempts_cap_ends_without_a_reading(self):
        self.to_set_1()
        self.turn = lambda r, text: dict(text='no line')
        got = self.stage('label', D, number=1)
        self.assertEqual((got['complete'], got['stop']), (False, 'attempts cap; no reading, the planner decides'))
        first = got['first_requests']
        self.assertEqual(got['requests'], (first['smoke'] + first['set1']) * 135 // 100)
        with self.assertRaisesRegex(SystemExit, 'no outcome'):
            self.stage('read', None)

    def test_a_garbled_body_is_sent_again_and_costs_none_of_the_three(self):
        self.to_set_1()
        opener = Body(b'<html>')
        with mock.patch.dict('os.environ', DEEPSEEK_API_KEY='k-invented'), \
                mock.patch('urllib.request.build_opener', lambda *a: opener):
            garbled = t.Reader(D)

        class Once(Fake):
            def ask(its, text):
                its.n = getattr(its, 'n', 0) + 1
                return garbled.ask(text) if its.n == 3 else super().ask(text)
        for _ in range(3):  # the same job, garbled on the first request of each call but the first
            with self.assertRaisesRegex(SystemExit, 'waiting'):
                t.run('label', D, None, self.run_out, self.records, reader_of=lambda r: Once(self, r))
        got = self.stage('label', D, number=1)
        self.assertTrue(got['complete'])
        events = self.events(D)
        lost = [e for e in events if e['event'] == 'lost']
        self.assertEqual((len(lost), {e['attempt'] for e in lost}), (3, {1}))
        self.assertEqual(got['requests'], sum(got['first_requests'].values()) + 3)  # each counts toward the 1.35
        snapshot = json.loads((self.run_out/'freeze.json').read_bytes())
        worst = [e['worst'] for e in events if e['event'] == 'sent' and any(
            (x['arm'], x['job']) == (e['arm'], e['job']) for x in lost)]
        replies = sum(e['event'] == 'reply' for e in events)
        self.assertGreaterEqual(len(worst), 3)
        run = t._Run(self.run_out, events[0]['freeze_sha256'], D, snapshot)
        most = [w for e, w in zip([e for e in events if e['event'] in ('lost', 'reply')],
                                  [e['worst'] for e in events if e['event'] == 'sent']) if e['event'] == 'lost']
        self.assertEqual(run.tokens(), (10 * replies + sum(a for a, _ in most), 5 * replies + sum(b for _, b in most)))

    def test_a_body_whose_lines_do_not_parse_is_one_of_the_three(self):
        self.to_set_1()
        self.asked.clear()
        self.turn = lambda r, text: dict(text='') if 'Vase d0 0 stands.\n2. SENTENCE' in text else None
        self.stage('label', D, number=1)
        its = [e for e in self.events(D) if e['event'] == 'reply' and (e['arm'], e['job']) == ('set1:roles', 0)]
        self.assertEqual(len(its), 3)
        self.assertEqual(sum('Vase d0 0 stands.\n2. SENTENCE' in x for _, x in self.asked), 3)
        self.assertFalse([e for e in self.events(D) if e['event'] == 'lost'])

    def test_a_changed_model_field_stops_and_stays_stopped(self):
        self.to_set_1()
        self.turn = lambda r, text: dict(text='x', model='m-2')
        with self.assertRaisesRegex(SystemExit, 'model'):
            self.stage('label', D, number=1)
        n, self.turn = len(self.asked), None
        with self.assertRaisesRegex(SystemExit, 'model'):
            self.stage('label', D, number=1)
        self.assertEqual(len(self.asked), n)
        self.assertEqual({e['model'] for e in self.events(D) if 'model' in e}, {'m-1', 'm-2'})
        self.stage('label', M, number=1)  # the other reader's field is its own

    def test_a_reply_that_names_no_model_stops(self):
        self.listed()
        for reader, model in ((M, None), (D, '')):
            self.turn = lambda r, text: dict(text='x', model=model)
            for _ in range(2):
                with self.assertRaisesRegex(SystemExit, 'names no model'):
                    self.stage('smoke', reader)
            self.assertEqual(len(self.sent(reader)), 1)

    def test_an_empty_model_beside_an_answer_that_passes_publishes_no_smoke(self):
        self.listed()
        for reader in (M, D):
            with mock.patch.object(Fake, 'ask', lambda me, text, ask=Fake.ask: ask(me, text) | dict(model='')):
                with self.assertRaisesRegex(SystemExit, 'names no model'):
                    self.stage('smoke', reader)
            self.assertFalse((self.run_out/f'smoke-{reader}.json').exists())

    def test_a_refusal_for_length_stops(self):
        self.to_set_1()
        self.turn = lambda r, text: mr._Lost('http 413', 413)
        for _ in range(2):
            with self.assertRaisesRegex(SystemExit, 'length'):
                self.stage('label', M, number=1)


class WholeRunTests(World):
    def names(self):
        return {e['name'] for e in ENTRIES} | {'Vase', 'REVISED'}

    def silent(self, got):
        text = json.dumps(got)
        for word in self.names() | {'d0', 'd11'}:
            self.assertNotRegex(text, rf'\b{word}\b')
        return got

    def to_the_end_of_labels(self, **more):
        self.silent(self.listed(**more))
        for reader in (M, D):
            self.silent(self.stage('smoke', reader))
        if more:
            path = self.out/'map.json'
            path.write_text(json.dumps({'mark 1': dict(baseline=1, **{'class': 'yes'})}))
            self.stage('baselines', 'map', file=path)
        [self.silent(x) for x in self.label(1)]

    def test_the_list_names_the_roles_in_order_and_its_prompts_hold_no_origin(self):
        self.listed()
        its = json.loads((self.run_out/'list.json').read_bytes())
        self.assertEqual([x['name'] for x in its['roles']], ['omega', 'delta', 'gamma', 'beta', 'alpha', 'describe'])
        self.assertEqual([x['rule'] for x in its['marks']], [False, True])
        self.stage('smoke', M)
        for _, text in self.asked:
            self.assertNotRegex(text, 'discovery|list 1|found by|share|0\\.\\d')

    def test_from_the_freeze_to_the_reading(self):
        self.to_the_end_of_labels()
        got = self.silent(self.stage('revise', 'briefs'))
        self.assertEqual(got['to_revise'], 2)  # omega and the split mark
        text = (self.run_out/'revise-role-1.txt').read_text()
        self.assertIn('name: omega', text)
        self.assertRegex(text, 'One reader: (omega|other)')
        self.assertNotRegex(text, 'MiniMax|deepseek|kappa|share')
        self.assertNotIn('no line', text)
        text = (self.run_out/'revise-mark-2.txt').read_text()
        self.assertIn('Context before:', text)
        self.assertIn('test: Does it do quantified things?\nThe no line is fixed and stays as it is:\nno: '
                      + t.NO_LINES['quantified'] + '\n', text)
        self.silent(self.revise())
        with self.assertRaisesRegex(SystemExit, 'no outcome'):
            self.stage('read', None)
        self.asked.clear()
        [self.silent(x) for x in self.label(2)]
        self.assertFalse([x for _, x in self.asked if 'sparkly' in x and 'Question' in x])  # only the revised mark
        got = self.silent(self.stage('read', None))
        self.assertEqual(got['roles']['reading'], 'a set of 6 roles holds')
        self.assertEqual(got['outcomes']['role'], {'passed': 5, 'passed after one revision': 1})
        its = json.loads((self.run_out/'results.json').read_bytes())
        omega = next(x for x in its['candidates'] if x['name'] == 'omega')
        self.assertEqual((omega['outcome'], omega['decided_on_set']), ('passed after one revision', 2))
        self.assertEqual(set(omega['figures']), {'set 1', 'set 2'})
        self.assertIn('no expert or operator judgment', its['qualifier'])
        self.assertEqual(its['person_check'], 'not made yet; it is added later under its own heading')
        for key in ('confusion', 'without_each_document', 'long_sections', 'mark_share_by_role', 'mark_pairs'):
            self.assertIn(key, its['beside'])
        self.assertEqual(its['spend']['D']['model'], ['m-1'])
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.stage('read', None)

    def test_a_revision_unreadable_twice_unchanged_or_another_thing_is_none(self):
        self.to_the_end_of_labels()
        self.stage('revise', 'briefs')
        with self.assertRaisesRegex(SystemExit, 'waiting.*revise-role-1.reply-1'):
            self.stage('revise', 'same')
        (self.run_out/'revise-role-1.reply-1.txt').write_text('no')
        (self.run_out/'revise-mark-2.reply-1.txt').write_text(
            'definition: Does quantified things.\ntest: Does it do quantified things?')
        with self.assertRaisesRegex(SystemExit, 'waiting.*revise-role-1.reply-2'):
            self.stage('revise', 'same')
        (self.run_out/'revise-role-1.reply-2.txt').write_text('no')
        self.assertEqual(self.stage('revise', 'same')['briefs'], 0)
        got = self.stage('revise', 'settle')
        self.assertEqual((got['stand'], got['why_not']), (0, dict(unchanged=1, unreadable=1)))
        self.stage('read', None)
        its = json.loads((self.run_out/'results.json').read_bytes())
        omega = next(x for x in its['candidates'] if x['name'] == 'omega')
        self.assertEqual((omega['state'], omega['revision']), (t.FAILED, 'unreadable'))

    def test_a_revision_judged_another_thing_is_dropped(self):
        self.to_the_end_of_labels()
        got = self.revise(same='part')
        self.assertEqual((got['stand'], got['why_not']), (0, {'another thing': 2}))
        brief_text = (self.run_out/'same-role-1.txt').read_text()
        self.assertIn('Does it seem omega?', brief_text)
        self.assertIn('1. [role] omega: Is of the REVISED sort. Test: Does it bear REVISED marks?', brief_text)
        self.assertNotIn('fixed line', brief_text)
        self.assertTrue((self.run_out/'same-mark-2.txt').read_text().endswith(
            '\n\nBoth are asked with this fixed line: no: ' + t.NO_LINES['quantified']))
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.stage('revise', 'settle')

    def test_a_reply_that_was_read_cannot_be_replaced(self):
        self.to_the_end_of_labels()
        self.stage('revise', 'briefs')
        one, two = (self.run_out/f'revise-{x}.reply-1.txt' for x in ('role-1', 'mark-2'))
        good = 'definition: Is of the REVISED sort.\ntest: Does it bear REVISED marks?'
        one.write_text('no')
        with self.assertRaisesRegex(SystemExit, 'waiting.*role-1.reply-2'):
            self.stage('revise', 'same')
        one.write_text(good)  # a second try in the place of the first
        with self.assertRaisesRegex(SystemExit, 'refused: revise-role-1.reply-1.txt.*replaced'):
            self.stage('revise', 'same')
        one.write_text('no')
        (self.run_out/'revise-role-1.reply-2.txt').write_text(good)
        two.write_text(good)
        self.assertEqual(self.stage('revise', 'same')['briefs'], 2)
        two.write_text(good.replace('marks', 'signs'))
        with self.assertRaisesRegex(SystemExit, 'refused: revise-mark-2.reply-1.txt.*replaced'):
            self.stage('revise', 'settle')
        two.write_text(good)
        first = self.run_out/'same-role-1.reply.txt'
        first.write_text('1 | part | 1 | it is wider')
        with self.assertRaisesRegex(SystemExit, 'waiting.*same-mark-2'):
            self.stage('revise', 'settle')
        (self.run_out/'same-mark-2.reply.txt').write_text('1 | same | 1 | it is')
        first.write_text('1 | same | 1 | it is')
        with self.assertRaisesRegex(SystemExit, 'refused: same-role-1.reply.txt.*replaced'):
            self.stage('revise', 'settle')
        first.write_text('1 | part | 1 | it is wider')
        got = self.stage('revise', 'settle')
        self.assertEqual((got['stand'], got['why_not']), (1, {'another thing': 1}))
        held = json.loads((self.run_out/'revisions.json').read_bytes())['replies_sha256']
        self.assertEqual(held, {p.name: mz.ec.sha256(p) for p in self.run_out.glob('*.reply*.txt')})
        self.assertEqual(len(held), 5)

    def test_a_sameness_reply_without_a_sound_line_is_mended_once_in_a_file_of_its_own(self):
        self.to_the_end_of_labels()
        self.stage('revise', 'briefs')
        for x in ('role-1', 'mark-2'):
            (self.run_out/f'revise-{x}.reply-1.txt').write_text(
                'definition: Is of the REVISED sort.\ntest: Does it bear REVISED marks?')
        self.stage('revise', 'same')
        for x in ('role-1', 'mark-2'):
            (self.run_out/f'same-{x}.reply.txt').write_text('they are alike')
        (self.run_out/'same-role-1.reply-2.txt').write_text('1 | same | 1 | it is')
        with self.assertRaisesRegex(SystemExit, 'waiting.*same-mark-2.reply-2'):
            self.stage('revise', 'settle')
        (self.run_out/'same-mark-2.reply-2.txt').write_text('they are alike')
        got = self.stage('revise', 'settle')
        self.assertEqual((got['stand'], got['why_not']), (1, {'no sound verdict': 1}))

    def test_baselines_and_the_rule_stand_in_only_by_the_rows_rule(self):
        self.to_the_end_of_labels(baselines=[self.READY])
        self.revise(same='part')
        with self.assertRaisesRegex(SystemExit, 'baselines'):
            self.stage('read', None)
        with self.assertRaisesRegex(SystemExit, 'lease'):
            self.stage('baselines', 'run', models=self.out, classifier=None)
        status = 'Leases (1 active):\n  ab12  granted  cpu:4  x\n'
        with mock.patch.dict('os.environ', GQ_LEASE='ab12'), mock.patch.object(mr, '_gq_status', lambda: status):
            self.stage('baselines', 'run', models=self.out, classifier=lambda entry, folder: lambda texts: [
                [.1, .9] if self.number(x) % 4 == 0 else [.8, .2] for x in texts])
        self.silent(self.stage('read', None))
        its = json.loads((self.run_out/'results.json').read_bytes())
        sparkly = next(x for x in its['candidates'] if x['name'] == 'sparkly')
        self.assertEqual(sparkly['reading'], 'two readers use this mark alike; a ready model stands in')
        self.assertIn('easier_sentences', sparkly['baseline'])
        self.assertNotIn('rule', sparkly)
        quantified = next(x for x in its['candidates'] if x['name'] == 'quantified')
        self.assertIn('rule', quantified)
        self.assertFalse(quantified['rule']['stands_in'])

    def swapped(self):
        names = ['alpha', 'beta', 'gamma', 'delta', 'omega', 'alpha', 'other', 'beta', 'gamma', 'delta']

        def say(reader, question, text):
            if question:
                return lambda s: 'no'

            def role(s):
                i = self.number(s)
                if i % 10 in (3, 4, 9):  # delta and omega are swapped half the time, both ways
                    return ('delta', 'omega')[(i % 3 > 0) == (reader == M)]
                return 'describe' if i == 7 and 'd0 7 ' in s and reader == M else names[i % 10]
            return role
        self.say = say
        self.to_the_end_of_labels()
        self.revise(same='spread')
        return self.silent(self.stage('read', None))

    def test_two_roles_merge_and_a_rare_one_names_what_the_other_reader_gave(self):
        got = self.swapped()
        its = json.loads((self.run_out/'results.json').read_bytes())
        rows = {x['name']: x for x in its['candidates']}
        self.assertEqual([rows[x]['outcome'] for x in ('delta', 'omega')], ['merged'] * 2)
        self.assertEqual(sorted(its['roles']['merges'][0]['names']), ['delta', 'omega'])
        self.assertEqual((got['roles']['number'], len(its['roles']['left'])), (4, 4))
        self.assertEqual(rows['describe']['reason'], t.RARE)
        self.assertEqual(rows['describe']['too_rare'] | dict(sentences=None), dict(
            set=1, sentences=None, the_other_gave=dict(beta=1), most_often='beta'))
        self.assertEqual({x['reading'] for x in its['candidates'] if x['kind'] == 'mark'}, {'too rare'})

    def test_a_merged_role_takes_the_crosswalk_lines_of_both_its_roles(self):
        self.swapped()
        roles = {x['name']: x['number'] for x in json.loads((self.run_out/'list.json').read_bytes())['roles']}
        t.MV33_RECORD.write_text('read')
        self.stage('marks', 'briefs')
        brief_text = (self.run_out/'crosswalk-1.txt').read_text()
        for name in ('delta', 'omega'):  # each is asked by itself, so that each can have a line
            self.assertIn(f"\n{roles[name]}. {name}: Is of the {name} sort. Test: Does it seem {name}?", brief_text)
        given = {name: 'none' for name in roles} | dict(delta='report', omega='explain')
        numbers = re.findall(r'^(\d+)\. ', brief_text[brief_text.index('NEW'):], re.M)
        self.assertEqual(len(numbers), 5)  # alpha, beta, gamma and the two; describe is not left
        by_number = {str(n): given[name] for name, n in roles.items()}
        for i in (1, 2):
            (self.run_out/f'crosswalk-{i}.reply.txt').write_text('\n'.join(f'{n} | {by_number[n]}' for n in numbers))
        self.assertEqual(self.silent(self.stage('marks', 'crosswalk'))['without_a_line'], 3)
        for reader in (M, D):
            self.stage('marks', 'ask', reader=reader)
        its = [i for i in range(24) if i % 10 in (3, 4, 9)]
        self.score({i: 'explain' if k % 2 else 'report' for k, i in enumerate(its)})
        rows = json.loads((self.run_out/'person.json').read_bytes())['roles']
        both = next(x for x in rows if x['name'] in ('delta', 'omega'))
        self.assertEqual(both['lines'], dict(delta='report', omega='explain'))
        self.assertEqual((both['sentences'], both['share']), (len(its), 1.))
        self.assertEqual(len(rows), 4)

    def test_unsteady_roles_give_no_role_an_outcome_and_the_marks_theirs(self):
        planted = self.say
        self.say = lambda reader, question, text: planted(reader, question, text) if question or reader == M else (
            lambda s: 'perhaps' if self.number(s) < 10 and 'Vase d' in s else 'beta')
        self.to_the_end_of_labels()
        self.assertEqual(self.stage('revise', 'briefs')['to_revise'], 1)
        self.revise()
        self.label(2)
        self.assertFalse([x for _, x in self.asked if 'REVISED' in x and 'Question' not in x])
        got = self.silent(self.stage('read', None))
        self.assertEqual(got['roles']['reading'], 'the readers do not answer steadily')
        self.assertEqual(got['outcomes'], dict(role={t.NO_OUTCOME: 6},
                                               mark={'passed': 1, 'passed after one revision': 1}))
        t.MV33_RECORD.write_text('read')
        with self.assertRaisesRegex(SystemExit, 'no role is left'):
            self.stage('marks', 'briefs')

    def test_stands_in(self):
        truth = ['yes', 'no', 'no', 'yes'] * 25
        near = ['no' if i in (0, 4, 8) else x for i, x in enumerate(truth)]
        its = labels(marks={1: {M: truth, D: near}})
        self.assertTrue(t.stand_in(its, ('mark', 1), [x == 'yes' for x in truth])['stands_in'])
        off = [x == 'yes' and i % 8 for i, x in enumerate(truth)]
        self.assertFalse(t.stand_in(its, ('mark', 1), off)['stands_in'])

    def test_the_person_check_after_the_reading_changes_nothing_in_it(self):
        self.to_the_end_of_labels()
        self.revise(same='part')
        self.stage('read', None)
        held = (self.run_out/'results.json').read_bytes()
        t.MV33_RECORD.write_text('read')
        self.stage('marks', 'briefs')
        brief_text = (self.run_out/'crosswalk-1.txt').read_text()
        self.assertNotIn('describe: Does describe things.', brief_text)  # D-090's lines are fixed
        with self.assertRaisesRegex(SystemExit, 'waiting'):
            self.stage('marks', 'crosswalk')
        with self.assertRaisesRegex(SystemExit, 'crosswalk'):
            self.stage('marks', 'ask', reader=M)
        numbers = re.findall(r'^(\d+)\. ', brief_text[brief_text.index('NEW'):], re.M)
        for i in (1, 2):
            (self.run_out/f'crosswalk-{i}.reply.txt').write_text('\n'.join(
                f"{n} | {'report' if k else ('explain', 'none')[i - 1]}" for k, n in enumerate(numbers)))
        self.assertEqual(self.silent(self.stage('marks', 'crosswalk'))['without_a_line'], 1)
        for reader in (M, D):
            self.silent(self.stage('marks', 'ask', reader=reader))
        got = self.score({i: 'report' for i in range(23)})
        self.assertEqual(sum(got['roles'].values()), 5)
        self.assertEqual((self.run_out/'results.json').read_bytes(), held)

    def score(self, marks):
        """The stage on a person's invented marks, {sentence: old move}."""
        its = [[0, i] for i in range(24)]
        options = {x: x for x in (*t.MOVES, 'none of these')}
        (self.person/'freeze.json').write_text(json.dumps(dict(sections=[dict(drawn=0, key=['p', 's'], sentences=24)])))
        page = 'a' * 64
        (self.person/'key-moves-gold-r313-x.json').write_text(json.dumps(dict(
            page_sha256=page, items={f'q{i}': x for i, x in enumerate(its)},
            choices={f'q{i}': options for i in range(24)})))
        answers = self.out/'answers.json'
        answers.write_text(json.dumps({'moves-gold-r313': dict(
            schema='doc-review-answers/1', doc_id=f'moves-gold-r313:{page}',
            answers={f'q{i}': dict(choice=x) for i, x in marks.items()})}))
        return self.silent(self.stage('marks', 'score', file=answers))

    def test_agreement_with_the_person(self):
        ask = {M: [1] * 8 + [2] * 8 + [3] * 9 + [1], D: [1] * 8 + [2] * 8 + [3] * 9 + [2]}
        person = ['report'] * 4 + [t.NONE] * 4 + ['support'] + ['report'] * 7 + ['explain'] * 9 + ['report']
        got = t.person_figures(ask, person, {1: [1], 2: [2], 3: [3]}, {1: 'report', 2: 'report', 3: 'report'})
        self.assertEqual([got[i]['state'] for i in (1, 2, 3)], [t.AGREES, t.UNCHECKED, t.DISAGREES])
        self.assertEqual((got[1]['share'], got[2]['sentences'], got[2]['left_out']), (.5, 7, 1))
        self.assertEqual(t.person_figures(ask, person, {1: [1]}, {1: None})[1]['state'], t.UNCHECKED)
        merged = lambda one, two: t.person_figures(ask, person, {2: [1, 2]}, {1: one, 2: two})[2]
        got = merged('report', 'report')
        self.assertEqual(got['sentences'], 16)  # 8 and 7, and the one on which the readers took the two apart
        self.assertEqual((got['share'], got['lines']), (12 / 16, {1: 'report', 2: 'report'}))
        self.assertEqual((merged(None, 'report')['share'], merged(None, 'report')['state']), (12 / 16, t.AGREES))
        self.assertEqual(merged(None, None)['state'], t.UNCHECKED)
        person[4:8] = ['explain'] * 4  # marks that only the first role's old name matches
        self.assertEqual(merged('explain', 'report')['share'], 1.)
        self.assertEqual(merged(None, 'report')['share'], 12 / 16)


class ExamplesTests(World):
    """MV-38's line on examples, in every request for roles."""
    def prompts(self):
        self.to_set_1()
        self.label(1)
        self.revise()
        self.label(2)
        self.stage('read', None)
        t.MV33_RECORD.write_text('read')
        self.stage('marks', 'briefs')
        text = (self.run_out/'crosswalk-1.txt').read_text()
        for i in (1, 2):
            (self.run_out/f'crosswalk-{i}.reply.txt').write_text('\n'.join(
                f'{n} | none' for n in re.findall(r'^(\d+)\. ', text[text.index('NEW'):], re.M)))
        self.stage('marks', 'crosswalk')
        for reader in (M, D):
            self.stage('marks', 'ask', reader=reader)
        its = [x for _, x in self.asked if 'Question: ' not in x]
        for shown in ('Vase e 0', 'Vase d0 0', 'REVISED', 'Vase p 0'):  # the smoke, both sets and the person check
            self.assertTrue([x for x in its if shown in x], shown)
        return [t.EXAMPLES in x for x in its]

    def test_it_stands_where_illustrate_is_not_among_the_roles(self):
        self.assertTrue(all(self.prompts()))

    def test_it_is_left_out_where_illustrate_goes_on_as_itself_though_set_2_does_not_ask_it(self):
        self.MORE = (goes('list 1', 4),)
        self.seal()
        self.assertFalse(any(self.prompts()))
        self.assertNotIn('illustrate', [x for _, x in self.asked if 'Vase p 0' in x][0])  # it was too rare

    def test_it_is_left_out_under_a_name_judged_the_same(self):
        self.VERDICTS = {4: ('same', (2,))}
        self.seal()
        self.assertFalse(any(self.prompts()))


class List2MarkTests(World):
    MARKS = [goes('list 2', 2, .05), goes('discovery', 6, .2)]

    def say(self, reader, question, text):
        if question and 'Glossy' in question:
            return lambda s: 'yes' if self.number(s) % 4 == (1 if reader == D else 0) else 'no'
        return super().say(reader, question, text)

    def test_its_definition_stands_above_the_no_line_and_is_the_new_one_after_a_revision(self):
        self.to_set_1()
        self.label(1)
        its = [x for _, x in self.asked if 'definition of Glossy?' in x]
        self.assertTrue(its)
        for text in its:
            self.assertIn('Question: Does it fit the definition of Glossy?\nyes: Has a shine.\nno: it does not.\n',
                          text)
        for text in (x for _, x in self.asked if 'Does it seem sparkly?' in x):
            self.assertIn('Question: Does it seem sparkly?\nno: it does not.\n', text)
        self.asked.clear()
        self.revise()
        self.assertIn('stays as it is:\nno: it does not.\n', (self.run_out/'revise-mark-1.txt').read_text())
        self.label(2)
        its = [x for _, x in self.asked if 'Question: ' in x]
        self.assertTrue(its)
        for text in its:
            self.assertIn('Question: Does it bear REVISED marks?\nyes: Is of the REVISED sort.\nno: it does not.\n',
                          text)


class Mv41Tests(World):
    """What this row takes from MV-41's module is there in the shape the stand-in above gives it, and the files that
    its own ``seal``, ``fill`` and ``read`` write on invented entries are the ones this row reads."""
    VERDICTS_1 = dict.fromkeys(range(1, 20), ('same', (1,))) | {
        1: ('none', ()), 2: ('part', (2,)), 3: ('spread', (3, 4)), 4: ('same', (2,)), 5: ('none', ()),
        7: ('none', ()), 11: ('spread', (4,)), 15: ('none', ()), 16: ('same', (6,)), 17: ('same', (6,)),
        18: ('same', (7,)), 19: ('same', (6,))}

    def seal(self):
        other = self.stand_in = open_codebook_keyed.book
        entries = [e | dict(place=i, groups=[i], one_annotator_only=False, too_few_documents=False, examples=[])
                   for i, e in enumerate(ENTRIES, 1)]
        share = lambda x: dict(share=dict(L=x, D=x), mean_share=x)
        lines = {(1, 1): .12, (1, 5): 0., (1, 7): .25, (1, 15): .01, (2, 1): .02, (2, 2): .03}
        pass_ = dict(lines={k: share(x) | dict(line='missed' if x else 'absent') for k, x in lines.items()},
                     named={}, unplaced=dict(a=0, b=0), asked=dict(a=0, b=0))
        for name, value in dict(
                OUT=self.book, LIST_2=self.book/'list-2.json', PRIOR=dict(role=1, mark=1), RESTS=(),
                state_of=lambda *a: SimpleNamespace(number=3, b_kept=True, figures={}), _vectors=lambda *a: {},
                entries_of=lambda *a: entries, missed=lambda *a: pass_, _beside=lambda *a: {},
                recorded_on_main=lambda digest: digest in self.main).items():
            self.enterContext(mock.patch.object(other, name, value))
        other.LIST_2.write_text(json.dumps([{k: v for k, v in x.items() if k != 'number'} for x in PRIOR]))
        (self.book/'groups.json').write_text('{}')
        work = SimpleNamespace(digest='f' * 64, merger='G1', used=lambda: 0, of=lambda *a: [], events=defaultdict(list))
        held = dict(readers=[dict(reader='L', alias='l', parts=['a', 'b']), dict(reader='D', alias='d', parts=['a', 'b'])],
                    b_from=['L', 'D'], only_a=False, beside={}, answers=dict(a=[]), b_missing={})
        sealed = other.seal(work, held, self.book)
        self.codebook = sealed['codebook_sha256']
        self.main |= {self.codebook, sealed['list_2_sha256']}
        (self.book/'verdicts.json').write_text(json.dumps({
            '1': self.VERDICTS_1, '2': {'1': ('none', ()), '2': ('none', ())}, 'codebook_sha256': self.codebook,
            'settled_by_the_third': {}}))
        other.read(work, held, self.book)

    def test_the_files_it_writes_are_read_word_for_word(self):
        sent = json.loads((self.book/'candidates.json').read_bytes())
        self.assertEqual({x['rule'] for kind in ('roles', 'marks') for x in sent[kind]['goes']}, {1, 2, 3, 4})
        got = self.listed()
        its = json.loads((self.run_out/'list.json').read_bytes())
        self.assertEqual((got['roles'], got['marks']), (12, 4))
        self.assertEqual([x['name'] for x in its['roles']], [
            'Plinth', 'omega', 'delta', 'limit', 'gamma', 'causal claim', 'recommend', 'sequence', 'beta', 'alpha',
            'assumption', 'describe'])
        self.assertEqual([(x['name'], x['source'], x['rule']) for x in its['marks']], [
            ('sparkly', 'discovery', False), ('wobbly', 'discovery', True), ('hedged', 'list 1', False),
            ('Glossy', 'list 2', False)])
        self.assertEqual([x['no'] for x in its['marks']], [t.NO, t.NO, t.NO_LINES['hedged'], t.NO])
        self.assertIs(its['examples'], False)  # illustrate is "same" as beta, which goes on
        named = {c['name']: c for c in self.stand_in.LIST_1} | {e['name']: e for e in ENTRIES}
        for x in its['roles'] + its['marks']:
            if x['source'] != 'list 2':
                want = named[x['name']]
                self.assertEqual((x['definition'], x['test']), (want['definition'], want['test']))
        self.assertEqual(its['roles'][0]['definition'], 'Holds a vase up.')

    def test_a_revision_goes_through_its_brief_and_its_parser(self):
        self.to_set_1()
        self.label(1)
        got = self.revise()
        self.assertGreater(got['stand'], 0)
        text = next(iter(self.run_out.glob('same-role-?.txt'))).read_text()
        self.assertIn('ENTRIES\n1. [role] ', text)
        self.assertIn('Is of the REVISED sort. Test: Does it bear REVISED marks?', text)

    def test_another_list_2_or_comparison_is_refused(self):
        self.freeze()
        self.record()
        path = self.book/'comparison.json'
        path.write_text(path.read_text() + ' ')
        with self.assertRaisesRegex(SystemExit, 'comparison.json'):
            self.stage('candidates', None)
        self.stand_in.LIST_2.write_text('[]')
        with self.assertRaisesRegex(SystemExit, 'list 2'):
            self.stage('candidates', None)

    def test_lists_brief_and_parser(self):
        other = t._mv41()
        self.assertEqual([c['name'] for c in other.LIST_1], list(FIVE + NINE + FIRST))
        self.assertEqual({c['number'] for c in other.LIST_1 if c['name'] in t.D090}, set(range(6, 15)))
        self.assertEqual(dict(t.LIMITS), dict(other.LIMITS))
        for kind in ('role', 'mark'):
            old = [dict(number=1, kind=kind, name='alpha', definition='Is old.', test='Does it age?')]
            new = [dict(number=1, kind=kind, name='alpha', definition='Is new. Test: Does it shine?')]
            text = other.brief(old, new, 0)
            for part in ('1. [%s] alpha: Is old. Test: Does it age?' % kind,
                         '1. [%s] alpha: Is new. Test: Does it shine?' % kind):
                self.assertIn(part, text)
            self.assertEqual(other.parse_verdicts('1 | same | 1 | so', old, new, 'x')[1][0], 'same')
            self.assertEqual(other.parse_verdicts('1 | none | - | so', old, new, 'x')[1][0], 'none')


class KeyedModuleTests(unittest.TestCase):
    """MV-41's codebook is the one its second attempt seals (D-104), on invented files in two invented folders."""

    def setUp(self):
        out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.first, self.second = out/'first', out/'second'
        for module, folder in ((open_codebook, self.first), (open_codebook_keyed.book, self.second)):
            folder.mkdir()
            for name, value in dict(OUT=folder, LIST_2=out/'list-2.json', recorded_on_main=lambda digest: True).items():
                self.enterContext(mock.patch.object(module, name, value))
        (out/'list-2.json').write_text('[]')

    def seal(self, folder):
        path = folder/'codebook.json'
        path.write_text(json.dumps(dict(row='MV-41', entries=ENTRIES, folder=folder.name)))
        digest = mz.ec.sha256(path)
        (folder/'seal.json').write_text(json.dumps(dict(
            codebook_sha256=digest, list_2_sha256=mz.ec.sha256(folder.parent/'list-2.json'))))
        return digest

    def test_the_codebook_is_the_one_of_the_second_attempts_folder(self):
        self.seal(self.first)
        self.assertEqual(t._codebook(self.seal(self.second), len(ENTRIES))['folder'], 'second')

    def test_one_sealed_only_in_the_first_attempts_folder_is_refused(self):
        with self.assertRaisesRegex(SystemExit, 'has sealed no codebook'):
            t._codebook(self.seal(self.first), len(ENTRIES))

    def test_both_module_files_are_pinned(self):
        got = t._reused()
        for module in (open_codebook, open_codebook_keyed):
            self.assertEqual(got.get(Path(module.__file__).name), mz.ec.sha256(module.__file__))


class QualifierTests(World):
    """What every reading says of the codebook: who helped to find it, and from how many orders it comes."""
    HELPED = 'one of the two readers also helped to find the categories'
    ORDERS = ('the roles come from one order of the groups; two other orders agreed with it by adjusted Rand index '
              '0.139 and 0.070')

    def readings(self):
        self.to_set_1()
        self.label(1)
        self.revise(same='part')
        printed = self.stage('read', None)
        return printed, json.loads((self.run_out/'results.json').read_bytes())

    def test_every_reading_carries_both_and_the_freeze_pins_them(self):
        printed, its = self.readings()
        pinned = json.loads((self.run_out/'freeze.json').read_bytes())['readings']['qualifier']
        marks = [x for x in its['candidates'] if x['kind'] == 'mark']
        self.assertTrue(marks)
        for got in (pinned['roles'], its['roles']['qualifier'], printed['roles']['qualifier']):
            self.assertEqual(got, f'{t.QUALIFIER}; {self.HELPED}; {self.ORDERS}')
        for got in (pinned['marks'], its['qualifier'], printed['qualifier'], *(x['qualifier'] for x in marks)):
            self.assertEqual(got, f'{t.QUALIFIER}; {self.HELPED}')

    def test_the_words_are_the_rows(self):
        for words in (self.HELPED, self.ORDERS):
            self.assertIn(words, the_row('MV-42', 'MV-43'))

    def test_d_did_not_help_where_it_is_none_of_mv41s_readers(self):
        self.ANNOTATORS, self.ENTRIES = ('L', 'E'), [e | dict(share=dict(L=.0, E=2 * e['mean_share'])) for e in ENTRIES]
        self.seal()
        _, its = self.readings()
        self.assertEqual(its['roles']['qualifier'], f'{t.QUALIFIER}; {self.ORDERS}')
        self.assertEqual(its['qualifier'], t.QUALIFIER)
        self.assertFalse(any(x.get('only_d_in_mv41') for x in its['candidates']))


class SharesInMv41Tests(World):
    """Beside each candidate that is an entry of MV-41: its share with each reader there, and whether only D's answers
    hold it. It decides nothing."""
    MARKS = [goes('discovery', 6, .2), goes('discovery', 7, .1), goes('list 1', 18)]
    SHARES = {1: dict(L=.0099, D=.5901), 2: dict(L=.01, D=.39), 3: dict(L=.2, D=.0), 4: dict(L=.05, D=.05),
              5: dict(L=.04, D=.04), 6: dict(D=.2), 7: dict(L=.1)}  # the marks are under "b from one reader"
    ENTRIES = [dict(e, share=share) for e, share in zip(ENTRIES, SHARES.values())]

    def test_the_shares_stand_beside_and_name_what_only_d_holds(self):
        self.to_set_1()
        self.label(1)
        self.revise(same='part')
        self.stage('read', None)
        listed, its = (json.loads((self.run_out/f'{name}.json').read_bytes()) for name in ('list', 'results'))
        for rows in (listed['roles'] + listed['marks'], its['candidates']):
            rows = {x['name']: x for x in rows}
            for e in self.ENTRIES:
                self.assertEqual(rows[e['name']]['shares_in_mv41'], e['share'], e['name'])
                self.assertIs(rows[e['name']]['only_d_in_mv41'], e['name'] in ('alpha', 'sparkly'), e['name'])
            for name in ('describe', 'quantified'):  # of list 1, so no entry of MV-41
                self.assertNotIn('shares_in_mv41', rows[name])
                self.assertNotIn('only_d_in_mv41', rows[name])
        self.assertNotRegex(''.join(text for _, text in self.asked), r'in_mv41|\.59')


class ClassifierTests(unittest.TestCase):
    ENTRY = World.READY | dict(classes=['a', 'b', 'c'])

    def test_the_class_is_the_most_probable_or_the_one_over_its_threshold(self):
        got = [[.2, .5, .3], [.4, .25, .35]]
        self.assertEqual(t.classified(self.ENTRY, 'b', got), [True, False])
        self.assertEqual(t.classified(self.ENTRY | dict(threshold=.3), 'c', got), [True, True])

    def test_a_batch_is_padded_and_scored(self):
        one = t.Classifier.__new__(t.Classifier)
        code = lambda ids: SimpleNamespace(ids=ids, attention_mask=[1] * len(ids))
        fed = {}
        session = SimpleNamespace(run=lambda _, feeds: fed.update(feeds) or [np.array([[0., 0, 0], [0, np.log(2), 0]])])
        one.entry, one.held = self.ENTRY, SimpleNamespace(
            _load=lambda: None, _tokenizer=SimpleNamespace(encode_batch=lambda x: [code([5]), code([6, 7, 8])]),
            _truncate=lambda ids: ids[:2], _session=session)
        np.testing.assert_allclose(one(['x', 'y z']), [[1 / 3] * 3, [.25, .5, .25]])
        self.assertEqual((fed['input_ids'], fed['attention_mask']), ([[5, 0], [6, 7]], [[1, 0], [1, 1]]))


class CommandTests(World):
    def test_the_command_line_names_the_rows_stages_and_prints_no_name(self):
        self.freeze()
        self.record()
        with mock.patch.multiple(t, OUT=self.run_out), \
                mock.patch.object(t.preregistration, 'DEFAULT_ROOT', self.records):
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                self.assertEqual(t.main(['candidates']), 0)
        self.assertNotRegex(printed.getvalue(), 'alpha|omega|sparkly')
        self.assertEqual(json.loads(printed.getvalue())['roles'], 6)
        for stage in ('freeze', 'candidates', 'smoke', 'label', 'revise', 'baselines', 'marks', 'read'):
            with contextlib.redirect_stdout(io.StringIO()) as shown, self.assertRaises(SystemExit) as code:
                t.main([stage, '--help'])
            self.assertEqual(code.exception.code, 0)


if __name__ == '__main__':
    unittest.main()
