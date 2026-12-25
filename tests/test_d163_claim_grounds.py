"""Offline tests for experiments.d163_claim_grounds (MV-130 Step 1). Invented text and fake readers; nothing leaves."""
from __future__ import annotations

from collections import Counter
import contextlib
import copy
from fractions import Fraction
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import urllib.request

import numpy as np

from experiments import d114_atomic_scheme as d114
from experiments import d132_definition_round as d132
from experiments import d135_own_conclusion as d135
from experiments import d163_claim_grounds as exp
from tests.test_public_checkers import repository_files
from tests.test_llm_unload import D089_UNLOAD_BEFORE_D196

REPO = Path(__file__).resolve().parents[1]
MODEL = {'gemma': 'c2.gemma-26b', 'qwen': 'c0.qwen3.8-27b-hq'}
WHO, LEVELS, KINDS = ('gemma', 'qwen'), ('section', 'paragraph'), ('observation', 'source', 'reason')
WINDOW, NOT_RESTING = 'window_at_the_levels_that_passed', 'agreed_but_not_shown_to_rest_on_the_named_sentences'
NO_DEFINITION, NOT_MEASURED = 'no_shared_definition', 'not_measured'
NEARBY, NOT_LOCATED = 'nearby, with the sentences named', 'present, not located'
HERE = 'here, in the claim itself, with the sentence named'
DOCUMENT = REPO / 'docs' / 'discovery' / 'mv130-claim-grounds-r313.md'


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
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def refuses(self, words, f, *args, **kw):
        with self.assertRaisesRegex(SystemExit, words):
            f(*args, **kw)


class Blocked(Offline):
    def test_no_socket_opens_and_the_gateway_is_dead(self):
        with self.assertRaises(AssertionError):
            socket.create_connection(('127.0.0.1', 9))
        with socket.socket() as s:
            for f in (s.connect, s.connect_ex):
                with self.assertRaises(AssertionError):
                    f(('127.0.0.1', 9))
        with self.assertRaises(AssertionError):
            urllib.request.urlopen('http://127.0.0.1:9/', timeout=1)
        self.assertEqual(d114._default_base_url(), 'http://127.0.0.1:9')


def view(paragraphs, at, source='invented', **more):
    return dict({'claim': 0, 'doc': 'd', 'section': 's', 'source': source, 'paragraphs': paragraphs, 'at': at}, **more)


SMALL = view([['Alpha stands here.', 'Beta stands here.'], ['Gamma stands here.']], 1)


# --- the wording --------------------------------------------------------------------------------------------------

class Wording(Offline):
    def setUp(self):
        super().setUp()
        self.prompt = exp.build_prompt(SMALL)

    def test_three_kinds_each_with_definition_question_exclusion_examples_and_three_near_misses(self):
        self.assertEqual([k['name'] for k in exp.KINDS], list(KINDS))
        for k in exp.KINDS:
            self.assertEqual(set(k), {'name', 'definition', 'test', 'no', 'examples', 'near_misses'})
            self.assertEqual(len(k['examples']), 3)
            self.assertEqual(sum(e['claim'] == e['text'] for e in k['examples']), 1)  # the claim's own sentence
            self.assertEqual([n['case'] for n in k['near_misses']], ['background', 'parallel claim', 'repetition'])
            for text in (k['definition'], k['test'], k['no'], *(e['text'] for e in k['examples']),
                         *(x for n in k['near_misses'] for x in (n['text'], n['why_not']))):
                self.assertEqual(self.prompt.count(text), 1, text)

    def test_the_sentences_are_numbered_over_the_paragraphs_and_the_claim_is_marked(self):
        shown = self.prompt.split('Sentences:\n', 1)[1]
        self.assertTrue(shown.startswith('1. Alpha stands here.\n2. >>> Beta stands here. <<<\n\n3. Gamma stands here.\n'))
        self.assertEqual(self.prompt.count('>>> '), 1)
        self.assertIn('sentence 2', shown)

    def test_white_space_in_a_sentence_cannot_make_a_line(self):
        shown = exp.build_prompt(view([['A\n2. b', 'c']], 1)).split('Sentences:\n', 1)[1]
        self.assertTrue(shown.startswith('1. A 2. b\n2. >>> c <<<\n'))

    def test_a_sentence_that_holds_the_claim_marker_is_refused(self):
        for text in ('a >>> b', 'a <<< b'):
            self.refuses('marker', exp.build_prompt, view([[text, 'c']], 1))

    def test_one_prompt_for_both_levels_differing_in_the_sentences_only(self):
        one, two = exp.build_prompt(SMALL), exp.build_prompt(view(SMALL['paragraphs'][:1], 1))
        self.assertEqual(one.split('Sentences:')[0], two.split('Sentences:')[0])
        for word in ('section', 'whole paragraph', 'document title'):
            self.assertNotIn(word, one.split('Sentences:')[0].lower().replace('section 4', ''))

    def test_the_reader_is_not_told_how_often_grounds_are_there(self):
        self.assertIsNone(re.search(r'\b(usually|often|rarely|seldom|typically|commonly|sometimes|frequently|most claims|many claims|'
                                    r'in most cases|at least one)\b', self.prompt, re.I))

    def test_what_never_counts_and_the_own_sentence_are_said(self):
        head = self.prompt.split('Sentences:')[0].lower()
        for word in ('background', 'parallel claim', 'repetition', "claim's own sentence", 'none'):
            self.assertIn(word, head)

    def test_a_private_or_unknown_source_never_becomes_a_prompt(self):
        for source in ('private', '', None, 'arXiv'):
            self.refuses('public', exp.build_prompt, view([['a', 'b']], 0, source))

    def test_the_frozen_digest_covers_every_word(self):
        held = exp.wording_hashes()
        other = copy.deepcopy(exp.KINDS)
        other[2]['near_misses'][0]['why_not'] += ' '
        with mock.patch.object(exp, 'KINDS', other):
            self.assertNotEqual(exp.wording_hashes()['prompt'], held['prompt'])


class Reply(Offline):
    GOOD = 'observation: 1, 3\nsource: none\nreason: 2'

    def test_a_good_reply(self):
        self.assertEqual(exp.parse_reply(self.GOOD, 3), {'observation': [1, 3], 'source': [], 'reason': [2]})
        self.assertEqual(exp.parse_reply('observation: none\nsource: none\nreason: none', 3), dict.fromkeys(KINDS, []))

    def test_case_and_space_do_not_matter_and_the_numbers_are_sorted(self):
        got = exp.parse_reply('\n Observation : 3,1 \n\nSOURCE: None\n reason:2\n', 3)
        self.assertEqual(got, {'observation': [1, 3], 'source': [], 'reason': [2]})

    def test_one_sentence_may_stand_under_two_kinds(self):
        self.assertEqual(exp.parse_reply('observation: 2\nsource: 2\nreason: none', 3)['source'], [2])

    def test_every_malformed_reply_is_no_answer(self):
        g = self.GOOD
        for name, text in {
                'empty': '', 'a missing kind': 'observation: 1\nsource: none', 'a kind twice': g + '\nreason: 2',
                'another order': 'source: none\nobservation: 1, 3\nreason: 2', 'a word before': 'Here it is:\n' + g,
                'a word after': g + '\nI hope this helps.', 'another kind': g.replace('reason', 'reasons'),
                'nothing after the colon': g.replace('none', ''), 'no colon': g.replace('source:', 'source'),
                'a number out of range': g.replace('3', '4'), 'zero': g.replace('1, 3', '0'),
                'negative': g.replace('1, 3', '-1'), 'a number twice': g.replace('1, 3', '1, 1'),
                'a range': g.replace('1, 3', '1-3'), 'no comma': g.replace('1, 3', '1 3'),
                'a trailing comma': g.replace('1, 3', '1, 3,'), 'none and a number': g.replace('none', 'none, 1'),
                'words beside': g.replace('1, 3', '1 (the count), 3'), 'a full stop': g.replace('none', 'none.'),
                'a leading zero': g.replace('1, 3', '01'), 'a list mark': g.replace('source', '- source'),
                'brackets': g.replace('1, 3', '[1, 3]'), 'a decimal': g.replace('1, 3', '1.0'),
                'another script of digits': g.replace('1, 3', '\u0661'), 'json': '{"observation": [1], "source": [], "reason": []}',
                'one line': g.replace('\n', ' ')}.items():
            self.assertIsNone(exp.parse_reply(text, 3), name)

    def test_given_is_at_least_one_sentence_under_any_kind(self):
        self.assertFalse(exp.given(dict.fromkeys(KINDS, [])))
        for k in KINDS:
            self.assertTrue(exp.given({**dict.fromkeys(KINDS, []), k: [1]}))
        self.assertEqual(exp.named({'observation': [3, 1], 'source': [], 'reason': [1, 2]}), [1, 2, 3])


# --- the invented check passages ----------------------------------------------------------------------------------

class Check(Offline):
    CASES = ('observation', 'source', 'reason', "claim's own sentence", 'none', 'background', 'parallel claim', 'repetition')

    def test_at_least_forty_balanced_over_the_eight_cases(self):
        n = Counter(x['case'] for x in exp.CHECK)
        self.assertGreaterEqual(len(exp.CHECK), 40)
        self.assertEqual(set(n), set(self.CASES))
        self.assertEqual(len(set(n.values())), 1)
        self.assertEqual(sum(bool(exp.named(x['grounds'])) for x in exp.CHECK) * 2, len(exp.CHECK))

    def test_the_answers_fit_their_case(self):
        for x in exp.CHECK:
            n, named = sum(map(len, x['paragraphs'])), exp.named(x['grounds'])
            self.assertTrue(0 <= x['at'] < n and all(1 <= k <= n for k in named))
            if x['case'] in KINDS:
                self.assertEqual([k for k in KINDS if x['grounds'][k]], [x['case']])
                self.assertNotIn(x['at'] + 1, named)
            elif x['case'] == "claim's own sentence":
                self.assertEqual(named, [x['at'] + 1])
            else:
                self.assertEqual(named, [])
        own = Counter(k for x in exp.CHECK if x['case'] == "claim's own sentence" for k in KINDS if x['grounds'][k])
        self.assertEqual(set(own), set(KINDS))
        self.assertTrue(any(len(x['paragraphs']) > 1 for x in exp.CHECK))

    def test_no_passage_stands_in_the_prompt_or_twice(self):
        head = exp.build_prompt(SMALL).split('Sentences:')[0]
        grams, texts = set(d114._word_ngrams(head, 6)), [s for x in exp.CHECK for p in x['paragraphs'] for s in p]
        self.assertFalse([s for s in texts if grams & set(d114._word_ngrams(s, 6)) or s in head])
        self.assertEqual(len(texts), len(set(texts)))

    def test_the_rows_are_marked_invented(self):
        rows = exp.check_rows()
        self.assertEqual({r['source'] for r in rows}, {'invented'})
        self.assertEqual([r['paragraphs'] for r in rows], [x['paragraphs'] for x in exp.CHECK])

    def test_right_needs_the_right_answer_and_one_right_sentence(self):
        right = [copy.deepcopy(x['grounds']) for x in exp.CHECK]
        self.assertEqual((exp.check_right(right)['right'], exp.check_right(right)['of']), (len(right), len(right)))
        none = dict.fromkeys(KINDS, [])
        for k, x in enumerate(exp.CHECK):
            named, n = exp.named(x['grounds']), sum(map(len, x['paragraphs']))
            other = next(i for i in range(1, n + 1) if i not in named)
            wrong = {**none, 'reason': [other]}
            for answer, good in ((None, False), (wrong, False), (none, not named), (dict(none, reason=named[:1]), True)):
                said = list(right)
                said[k] = answer
                self.assertEqual(exp.check_right(said)['right'] == len(right), good if answer != none else not named)
            if named:  # one right sentence beside another is right, under any kind
                said = list(right)
                said[k] = {**none, 'source': sorted([named[0], other])}
                self.assertEqual(exp.check_right(said)['right'], len(right))


# --- the section shown and the removal ----------------------------------------------------------------------------

class Shown(Offline):
    PARS = [['a' * 10], ['b' * 10] * 2, ['c' * 10], ['d' * 10] * 3, ['e' * 10]]

    def test_the_whole_section_if_it_fits(self):
        self.assertEqual(exp.fit(self.PARS, 2, lambda a, b: True), (0, 5))

    def test_otherwise_the_nearest_whole_paragraphs_the_one_before_first(self):
        for most, want in ((1, (2, 3)), (3, (1, 3)), (6, (1, 4)), (7, (0, 4)), (8, (0, 5))):
            got = exp.fit(self.PARS, 2, lambda a, b: sum(map(len, self.PARS[a:b])) <= most)
            self.assertEqual(got, want, most)

    def test_a_side_whose_next_paragraph_does_not_fit_is_closed_and_the_other_goes_on(self):
        pars = [['x'], ['x'] * 9, ['claim'], ['x'], ['x']]
        self.assertEqual(exp.fit(pars, 2, lambda a, b: sum(map(len, pars[a:b])) <= 3), (2, 5))

    def test_a_paragraph_that_does_not_fit_alone_is_refused(self):
        self.refuses('budget', exp.fit, self.PARS, 2, lambda a, b: False)

    def test_the_budget_is_mv127s_and_holds_at_its_edge(self):
        claim = dict(claim=0, doc='d', section='s', source='arxiv', paragraphs=[['w ' * 40 + str(k)] for k in range(7)], home=3,
                     place=0)
        whole = len(exp.build_prompt(view(claim['paragraphs'], 3, 'arxiv')).encode())
        self.assertEqual(d132.MAX_PROMPT_BYTES, 48_000)
        with mock.patch.object(d132, 'MAX_PROMPT_BYTES', whole):
            row = exp.level_row(claim, 'section')
            self.assertEqual((len(row['paragraphs']), row['at'], row['cut']), (7, 3, False))
        with mock.patch.object(d132, 'MAX_PROMPT_BYTES', whole - 1):
            row = exp.level_row(claim, 'section')
            self.assertEqual((len(row['paragraphs']), row['at'], row['cut']), (6, 3, True))
            self.assertLessEqual(len(exp.build_prompt(row).encode()), whole - 1)

    def test_the_paragraph_level_shows_the_claims_paragraph_alone(self):
        claim = dict(claim=4, doc='d', section='s', source='arxiv', paragraphs=[['a', 'b'], ['c', 'd', 'e'], ['f']], home=1, place=2)
        row = exp.level_row(claim, 'paragraph')
        self.assertEqual((row['paragraphs'], row['at'], row['claim'], row['cut']), ([['c', 'd', 'e']], 2, 4, False))
        self.assertEqual(exp.level_row(claim, 'section')['at'], 4)


class Removal(Offline):
    ROW = view([['s1', 's2', 's3'], ['s4', 's5'], ['s6', 's7', 's8', 's9']], 3, 'arxiv')

    @staticmethod
    def said(*obs, source=(), reason=()):
        return {'observation': list(obs), 'source': list(source), 'reason': list(reason)}

    def test_taken_out_renumbered_and_the_claim_still_marked(self):
        got = exp.without(self.ROW, [1, 5])
        self.assertEqual((got['paragraphs'], got['at']), ([['s2', 's3'], ['s4'], ['s6', 's7', 's8', 's9']], 2))
        self.assertIn('3. >>> s4 <<<\n', exp.build_prompt(got))

    def test_a_paragraph_left_empty_is_gone(self):
        self.assertEqual(exp.without(self.ROW, [1, 2, 3])['paragraphs'], [['s4', 's5'], ['s6', 's7', 's8', 's9']])

    def test_the_claim_is_never_removed(self):
        self.refuses('claim', exp.without, self.ROW, [4])

    def test_the_pass_takes_the_named_and_as_many_others(self):
        for who, level in ((w, x) for w in WHO for x in LEVELS):
            for said in (self.said(1), self.said(1, 4, source=(6,)), self.said(1, reason=(1, 2, 9))):
                rows, n = exp.removal_rows([self.ROW], [said], who, level)
                named = set(exp.named(said)) - {4}
                self.assertEqual([r['condition'] for r in rows], ['named', 'control'])
                self.assertEqual(set(rows[0]['removed']), named)
                self.assertEqual(len(rows[1]['removed']), len(named))
                self.assertFalse(set(rows[1]['removed']) & (named | {4}))
                for r in rows:
                    left = [f's{k}' for k in range(1, 10) if k not in r['removed']]
                    self.assertEqual([s for p in r['paragraphs'] for s in p], left)
                    self.assertEqual(left[r['at']], 's4')
                self.assertEqual(n, dict(given=1, names_only_the_claim=0, too_few_others=0, planned=1))

    def test_who_is_left_out_and_counted(self):
        rows = [self.ROW] * 6
        answers = [None, self.said(), self.said(4), self.said(1, 2, 3, 5, 6), self.said(1, 2, 3, 5), self.said(4, source=(9,))]
        got, n = exp.removal_rows(rows, answers, 'qwen', 'paragraph')
        self.assertEqual(n, dict(given=4, names_only_the_claim=1, too_few_others=1, planned=2))
        self.assertEqual([r['place'] for r in got], [4, 4, 5, 5])
        self.assertEqual(set(got[1]['removed']), {6, 7, 8, 9})  # exactly as many others as named ones

    def test_the_control_is_drawn_by_seed_claim_reader_and_level(self):
        rows = [dict(self.ROW, claim=k) for k in range(300)]  # 40 draws of 7 can miss one by chance
        answers = [self.said(1)] * 300

        def drawn(who, level='section'):
            return [tuple(r['removed']) for r in exp.removal_rows(rows, answers, who, level)[0] if r['condition'] == 'control']
        self.assertEqual(drawn('gemma'), drawn('gemma'))
        self.assertEqual(len({tuple(drawn(who, level)) for who in WHO for level in LEVELS}), 4)
        self.assertEqual({x for (x,) in drawn('gemma')}, {2, 3, 5, 6, 7, 8, 9})
        held = drawn('gemma')
        with mock.patch.dict(exp.SEED, control=1):
            self.assertNotEqual(drawn('gemma'), held)


# --- the rules ----------------------------------------------------------------------------------------------------

def facts(**change):
    """Everything holds, each figure somewhere above its bar. ``change``: path with __ -> value."""
    level = {'readings': {who: dict(claims=400, answered=400, given=200, repeated=40, twice=40, same=40) for who in WHO},
             'table': dict(both=180, only_gemma=20, only_qwen=20, neither=180), 'low': 0.7, 'common': 150,
             'common_besides_the_claim': 140}
    f = {'check': {who: dict(right=48, of=48) for who in WHO}, 'levels': {name: copy.deepcopy(level) for name in LEVELS},
         'removal': {name: {who: dict(tested=100, named=80, control=10) for who in WHO} for name in LEVELS}}
    for path, x in change.items():
        at, keys = f, path.split('__')
        for k in keys[:-1]:
            at = at[k]
        at[keys[-1]] = x
    return f


def both(path, x):
    """The same change at both levels."""
    return {f'levels__{name}__{path}': x for name in LEVELS}


class Rules(Offline):
    def end(self, f, repaired=()):
        return exp.decide(f, repaired)

    def test_the_bars_are_d163s(self):
        self.assertEqual(exp.BARS, dict(answered='0.95', twice='0.95', same='0.90', kappa='0.60', low='0.50', given_least='0.10',
                                        given_most='0.90', check='0.85', tested=30, changed='0.60', more_than_control='0.30',
                                        common='0.60'))
        self.assertEqual((exp.PER_DOC, exp.MODELS), (15, MODEL))

    def test_all_holds(self):
        d = self.end(facts())
        self.assertEqual((d['status'], d['outcome'], d['repair']), ('end', WINDOW, []))
        self.assertEqual(d['window_levels'], list(LEVELS))
        for name in LEVELS:
            self.assertEqual(d['levels'][name], dict(state='passed', failed=[], location=NEARBY))
            for who in WHO:
                self.assertEqual(d['rests_on_the_named'][name][who], dict(holds=True, failed=[]))

    def test_every_bar_of_a_level_at_and_just_under_it(self):
        t = dict
        at_bar = {  # (the figure at its bar, just beyond it, the name of the condition)
            'low': (0.5, math.nextafter(0.5, 0), 'low'),
            'readings__gemma__given': (40, 39, 'given_gemma'), 'readings__qwen__given': (360, 361, 'given_qwen'),
            'table': (t(both=160, only_gemma=40, only_qwen=40, neither=160), t(both=160, only_gemma=41, only_qwen=40, neither=159),
                      'kappa')}
        self.assertEqual(exp.kappa_of(at_bar['table'][0]), Fraction(3, 5))
        for path, (good, bad, name) in at_bar.items():
            for level in LEVELS:
                self.assertEqual(self.end(facts(**{f'levels__{level}__{path}': good}))['levels'][level]['state'], 'passed', path)
                d = self.end(facts(**{f'levels__{level}__{path}': bad}))
                other = next(x for x in LEVELS if x != level)
                self.assertEqual(d['levels'][level], dict(state='failed', failed=[name], location=None), path)
                self.assertEqual((d['outcome'], d['window_levels']), (WINDOW, [other]))
            d = self.end(facts(**both(path, bad)))
            self.assertEqual((d['outcome'], d['window_levels']), (NO_DEFINITION, []))
        for who in WHO:  # 85 % of 40 is 34
            self.assertEqual(self.end(facts(**{f'check__{who}': dict(right=34, of=40)}))['outcome'], WINDOW)
            d = self.end(facts(**{f'check__{who}': dict(right=33, of=40)}))
            self.assertEqual(d['outcome'], NO_DEFINITION)
            self.assertEqual({tuple(x['failed']) for x in d['levels'].values()}, {(f'check_{who}',)})

    def test_both_ends_of_given_for_both_readers(self):
        for who in WHO:
            for given, state in ((39, 'failed'), (40, 'passed'), (360, 'passed'), (361, 'failed')):
                self.assertEqual(self.end(facts(**{f'levels__section__readings__{who}__given': given}))['levels']['section']['state'],
                                 state)

    def test_given_is_counted_of_the_claims_the_reader_answered(self):
        d = self.end(facts(levels__section__readings__gemma=dict(claims=400, answered=380, given=38, repeated=40, twice=40, same=40)))
        self.assertEqual(d['levels']['section']['state'], 'passed')

    def test_validity_at_and_under_its_bars_one_repair_then_not_measured(self):
        base = dict(claims=400, answered=400, given=200, repeated=40, twice=40, same=40)
        for good, bad, cause in ((dict(answered=380), dict(answered=379), 'answered'),
                                 (dict(twice=38, same=38), dict(twice=37, same=37), 'twice'), (dict(same=36), dict(same=35), 'same')):
            for who in WHO:
                for level in LEVELS:
                    path, name = f'levels__{level}__readings__{who}', f'{level}-{who}'
                    self.assertEqual(self.end(facts(**{path: base | good}))['outcome'], WINDOW)
                    d = self.end(facts(**{path: base | bad}))
                    self.assertEqual((d['status'], d['outcome'], d['repair']), ('repair', None, [name]))
                    self.assertEqual(d['causes'], {name: [cause]})
                    self.assertNotIn('levels', d)
                    d = self.end(facts(**{path: base | bad}), [name])
                    self.assertEqual((d['status'], d['repair'], d['levels'][level]['state']), ('end', [], 'not_measured'))
                    self.assertEqual(d['window_levels'], [x for x in LEVELS if x != level])

    def test_there_is_no_second_repair_also_not_for_another_reading(self):
        d = self.end(facts(levels__section__readings__gemma__same=0), ['paragraph-qwen'])
        self.assertEqual((d['status'], d['repair']), ('end', []))

    def test_both_levels_not_measured_is_an_end_of_its_own_and_one_is_not(self):
        bad = both('readings__qwen__answered', 0)
        fixed = ['section-qwen', 'paragraph-qwen']
        self.assertEqual(self.end(facts(**bad), fixed)['outcome'], NOT_MEASURED)
        one = {'levels__section__readings__qwen__answered': 0, 'levels__paragraph__low': 0.1}
        self.assertEqual(self.end(facts(**one), fixed[:1])['outcome'], NO_DEFINITION)

    def test_every_bar_of_the_removal_for_each_reader_at_each_level(self):
        for who, level in ((w, x) for w in WHO for x in LEVELS):
            other = next(x for x in LEVELS if x != level)
            for x, failed in ((dict(tested=30, named=18, control=9), []), (dict(tested=29, named=29, control=0), ['tested']),
                              (dict(tested=100, named=59, control=0), ['changed']), (dict(tested=100, named=60, control=30), []),
                              (dict(tested=100, named=70, control=40), []), (dict(tested=100, named=70, control=41), ['more_than_control']),
                              (dict(tested=10, named=5, control=4), ['tested', 'changed', 'more_than_control'])):
                d = self.end(facts(**{f'removal__{level}__{who}': x}))
                self.assertEqual(d['rests_on_the_named'][level][who], dict(holds=not failed, failed=failed), x)
                self.assertEqual((d['outcome'], d['window_levels']), (WINDOW, [other] if failed else list(LEVELS)))
                d = self.end(facts(**{f'removal__{level}__{who}': x, f'levels__{other}__low': 0.2}))  # no other level to lean on
                self.assertEqual((d['outcome'], d['window_levels']), (NOT_RESTING, []) if failed else (WINDOW, [level]))

    def test_only_the_paragraph_holds_both_items(self):
        for change in ({'levels__section__readings__gemma__given': 399}, {'removal__section__qwen__named': 30},
                       {'levels__section__readings__gemma__given': 399, 'removal__section__qwen__named': 30}):
            d = self.end(facts(**change))
            self.assertEqual((d['outcome'], d['window_levels']), (WINDOW, ['paragraph']), change)

    def test_a_paragraph_that_holds_item_4_alone_gets_no_window_from_the_section(self):
        d = self.end(facts(removal__paragraph__gemma__named=30))
        self.assertEqual((d['levels']['paragraph']['state'], d['outcome'], d['window_levels']), ('passed', WINDOW, ['section']))

    def test_item_4_at_one_level_and_item_5_at_the_other_is_no_window(self):
        for level, other in (LEVELS, LEVELS[::-1]):
            d = self.end(facts(**{f'levels__{level}__low': 0.2, f'removal__{other}__qwen__control': 70}))
            self.assertEqual((d['outcome'], d['window_levels']), (NOT_RESTING, []))

    def test_item_5_for_one_reader_here_and_the_other_there_is_no_window(self):
        d = self.end(facts(removal__section__qwen=None, removal__paragraph__gemma=None))
        self.assertEqual((d['outcome'], d['window_levels']), (NOT_RESTING, []))

    def test_under_thirty_tested_claims_at_one_level(self):
        for level, other in (LEVELS, LEVELS[::-1]):
            d = self.end(facts(**{f'removal__{level}__gemma': dict(tested=29, named=29, control=0)}))
            self.assertEqual((d['rests_on_the_named'][level]['gemma']['failed'], d['window_levels']), (['tested'], [other]))

    def test_without_item_4_the_removal_changes_nothing(self):
        for who in WHO:
            d = self.end(facts(**both('low', 0.2), **{f'removal__{level}__{who}': None for level in LEVELS}))
            self.assertEqual(d['outcome'], NO_DEFINITION)

    def test_the_location_at_and_under_its_bar_and_without_a_claim(self):
        for common, want in ((108, NEARBY), (107, NOT_LOCATED), (0, NOT_LOCATED), (None, NOT_LOCATED)):
            d = self.end(facts(levels__section__common=common, levels__section__common_besides_the_claim=common))
            self.assertEqual((d['levels']['section']['location'], d['levels']['paragraph']['location']), (want, NEARBY))
            self.assertEqual(d['outcome'], WINDOW)

    def test_common_sentences_that_are_mostly_the_claim_itself_are_here_and_not_nearby(self):
        for common, beside, want in ((108, 108, NEARBY), (150, 108, NEARBY), (150, 107, HERE), (108, 0, HERE), (107, 107, NOT_LOCATED),
                                     (150, None, NOT_LOCATED), (150, 151, NOT_LOCATED), (None, 120, NOT_LOCATED)):  # 60 % of 180 is 108
            for level, other in (LEVELS, LEVELS[::-1]):
                d = self.end(facts(**{f'levels__{level}__common': common, f'levels__{level}__common_besides_the_claim': beside}))
                self.assertEqual((d['levels'][level]['location'], d['levels'][other]['location']), (want, NEARBY), (common, beside))
                self.assertEqual((d['outcome'], d['window_levels']), (WINDOW, list(LEVELS)))

    def test_missing_or_impossible_figures_never_hold(self):
        for x in (None, float('nan'), float('inf'), -0.1 - 1, 1.5, '0.7', True):
            self.assertEqual(self.end(facts(**both('low', x)))['outcome'], NO_DEFINITION, x)
        for x in (None, {}, dict(both=400, only_gemma=0, only_qwen=0, neither=0), dict(both=-1, only_gemma=0, only_qwen=0, neither=9),
                  dict(both=0, only_gemma=0, only_qwen=0, neither=0), dict(both=1.0, only_gemma=0, only_qwen=0, neither=1)):
            self.assertEqual(self.end(facts(**both('table', x)))['outcome'], NO_DEFINITION, x)
        for who in WHO:
            for x in (None, {}, dict(right=49, of=48), dict(right=0, of=0), dict(right=float('nan'), of=48), dict(right=True, of=1)):
                self.assertEqual(self.end(facts(**{f'check__{who}': x}))['outcome'], NO_DEFINITION, x)
            for x in (None, {}, dict(tested=100, named=101, control=0), dict(tested=100, named=80, control=-1),
                      dict(tested=100, named=80), dict(tested=float('inf'), named=80, control=1)):
                self.assertEqual(self.end(facts(**{f'removal__{level}__{who}': x for level in LEVELS}))['outcome'], NOT_RESTING, x)
                self.assertEqual(self.end(facts(**{f'removal__section__{who}': x}))['window_levels'], ['paragraph'], x)
            for x in (None, {}, dict(claims=400, answered=401, given=200, repeated=40, twice=40, same=40),
                      dict(claims=0, answered=0, given=0, repeated=0, twice=0, same=0),
                      dict(claims=400, answered=400, given=200, repeated=40, twice=40, same=41)):
                d = self.end(facts(**{f'levels__section__readings__{who}': x}))
                self.assertEqual(d['repair'], [f'section-{who}'])
                d = self.end(facts(**{f'levels__section__readings__{who}': x}), [f'section-{who}'])
                self.assertEqual(d['levels']['section']['state'], 'not_measured')
        for x in (None, {}):
            self.assertEqual(self.end(facts(removal=x))['outcome'], NOT_RESTING)
            self.assertEqual(self.end(facts(removal__section=x))['window_levels'], ['paragraph'])
        empty = self.end({}, ['section-gemma'])
        self.assertEqual(empty['outcome'], NOT_MEASURED)

    def test_every_combination_has_exactly_one_end(self):
        state = {'passed': {}, 'failed': {'low': 0.0}, 'not_measured': {'readings__gemma__answered': 0}}
        for a, b, *holds in itertools.product(state, state, *[(True, False)] * 4):
            rests = dict(zip(itertools.product(LEVELS, WHO), holds))
            f = facts(**{f'levels__section__{k}': v for k, v in state[a].items()},
                      **{f'levels__paragraph__{k}': v for k, v in state[b].items()},
                      **{f'removal__{level}__{who}': None for (level, who), ok in rests.items() if not ok})
            d = self.end(f, ['section-gemma', 'paragraph-gemma'])
            window = [x for x, its in zip(LEVELS, (a, b)) if its == 'passed' and all(rests[x, who] for who in WHO)]
            want = (WINDOW if window else NOT_RESTING if 'passed' in (a, b) else NOT_MEASURED if a == b == 'not_measured'
                    else NO_DEFINITION)
            self.assertEqual((d['levels']['section']['state'], d['levels']['paragraph']['state']), (a, b))
            self.assertEqual((d['outcome'], d['window_levels']), (want, window))
            self.assertIn(d['outcome'], exp.OUTCOMES)
        self.assertEqual(set(exp.OUTCOMES), {WINDOW, NOT_RESTING, NO_DEFINITION, NOT_MEASURED})

    def test_kappa_is_exact(self):
        self.assertEqual(exp.kappa_of(dict(both=20, only_gemma=5, only_qwen=10, neither=15)), Fraction(2, 5))
        self.assertIsNone(exp.kappa_of(dict(both=5, only_gemma=0, only_qwen=0, neither=0)))

    def test_counts_of_a_reading(self):
        y, n = {'observation': [1], 'source': [], 'reason': []}, dict.fromkeys(KINDS, [])
        z = {'observation': [], 'source': [2], 'reason': []}
        got = exp.reading_counts([y, n, None, y, y], [(0, z), (1, y), (2, y), (3, None), (4, y)])
        self.assertEqual(got, dict(claims=5, answered=4, given=3, repeated=5, twice=3, same=2))


# --- an invented world --------------------------------------------------------------------------------------------

def draw(*key) -> float:
    return int(hashlib.sha256(repr(key).encode()).hexdigest()[:12], 16) / 2 ** 48


class World:
    """Invented stores in the place of MV-127's and MV-128's: 24 papers, 10 books and one private document."""

    def __init__(self, case, tmp, agreed_yes=0.5, big=(0, 1)):
        self.case, self.output = case, tmp / 'output'
        self.at = exp.At(output=self.output, out=self.output / 'moves/mv130-r313', record=tmp / 'record/d163.json')
        docs = [(f'p{k:02d}', 'arxiv') for k in range(24)] + [(f'b{k:02d}', 'gutenberg') for k in range(10)] + [('z00', 'private')]
        self.sections, self.rows = [], []
        for n, (doc, source) in enumerate(docs):
            for s in range(2):
                pars = [[f'Statement {doc} {s} {p} {i} is written here.' for i in range(1 + int(draw(doc, s, p) * 8))] for p in range(4)]
                sec = {'doc': doc, 'section': f's{s}', 'heading': 'H', 'domain': source, 'source': source,
                       'paragraphs': [{'text': ' '.join(p), 'frame': p} for p in pars]}
                total = sum(map(len, pars))
                self.sections.append(sec)
                self.rows.append(d132._row(sec, (0, total if n in big else min(total, 8)), source))
        self.yes = {}
        for k, r in enumerate(self.rows):
            for i in range(*r['stretch']):
                a, b = draw('a', k, i) < agreed_yes or r['doc'] == 'p00', draw('b', k, i) < 0.9 or r['doc'] == 'p00'
                self.yes[k, i] = dict(gemma=a, qwen=b if a else draw('c', k, i) < 0.2)  # each reader also says yes alone
        self.write()
        patches = [mock.patch.dict(exp.INPUTS, self.hashes(), clear=True),
                   mock.patch.dict(exp.DESIGN, repeats=2, draws=20),
                   mock.patch.object(exp, '_main_bytes', lambda path: Path(path).read_bytes() if Path(path).is_file() else None)]
        for p in patches:
            p.start()
            case.addCleanup(p.stop)

    def file(self, name, data):
        path = self.output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def write(self, public=None):
        public = public or [s for s in self.sections if s['source'] != 'private']
        self.file('moves/mv127-r313/round-1.jsonl', d132.row_bytes(self.rows))
        self.file('public-mv127/sections.jsonl', d132.row_bytes(public))
        self.file('public-mv127/manifest.json', d132._json_bytes({'documents': [
            {'doc_id': d, 'source': s} for d, s in sorted({(x['doc'], x['source']) for x in public})]}))
        self.file('moves/mv40-r313/freeze.json', json.dumps({'test': {'order': [
            {'section': [f'locked{k}', 's']} for k in range(29)]}}).encode())
        self.file('moves/mv33-r313/freeze.json', json.dumps({'sections': [{'key': ['other', 's']}]}).encode())
        for who in WHO:
            its = []
            for j in d135.build_jobs('main', self.rows):
                span = range(*j['chunk'])
                yes = [self.yes[j['row'], i][who] if j['task'] == d135.CANDIDATE else False for i in span]
                its.append({**j, 'event': 'job', 'status': 'ok', 'labels': ['yes' if y else 'no' for y in yes],
                            'model': MODEL[who]})
            self.file(f'moves/mv128-r313/run/main-{who}.jsonl', d132.row_bytes(its))

    def hashes(self):
        return {name: hashlib.sha256((self.output / name).read_bytes()).hexdigest() for name in (
            'moves/mv127-r313/round-1.jsonl', 'moves/mv128-r313/run/main-gemma.jsonl', 'moves/mv128-r313/run/main-qwen.jsonl',
            'public-mv127/manifest.json', 'public-mv127/sections.jsonl')}

    def again(self):
        exp.INPUTS.update(self.hashes())


class Fake:
    """One reader. ``say(view)`` gets the sentences, the claim's number and the nth reading, and gives numbers by kind, or a
    string that is sent as it is."""

    def __init__(self, who, say, stop_after=None, model=None):
        self.who, self.say, self.stop_after, self.calls, self.seen, self.model = who, say, stop_after, [], Counter(), model

    def probe_model(self, alias):
        return {'max_model_len': 32768}

    def chat(self, alias, prompt, *, max_tokens, timeout):
        if self.stop_after is not None and len(self.calls) >= self.stop_after:
            raise KeyboardInterrupt
        self.calls.append(prompt)
        self.seen[prompt] += 1
        lines = re.findall(r'^(\d+)\. (.*)$', prompt.split('Sentences:\n', 1)[1], re.M)
        assert [int(k) for k, _ in lines] == list(range(1, len(lines) + 1))
        at = next(k for k, (_, s) in enumerate(lines, 1) if s.startswith('>>> '))
        got = self.say(self.who, [s.removeprefix('>>> ').removesuffix(' <<<') for _, s in lines], at, self.seen[prompt])
        if not isinstance(got, str):
            got = '\n'.join(f"{k}: {', '.join(map(str, got.get(k, []))) or 'none'}" for k in KINDS)
        return {'text': got, 'finish_reason': 'stop', 'cut': False, 'seconds': 0.25,
                'model': self.model or (alias if 'gemma' in alias else 'qwen3.8-27b')}


KEYS = {next(s for k, s in enumerate((s for p in x['paragraphs'] for s in p)) if k == x['at']): x['grounds'] for x in exp.CHECK}


def steady(agree=0.95, share=0.10, always=False, check=1.0):
    """A sentence is a ground of a claim by a draw both readers share; now and then a reader says nothing is given."""
    def say(who, sentences, at, nth):
        claim = sentences[at - 1]
        if claim in KEYS:
            return KEYS[claim] if draw(claim, who, 'check') < check else {'reason': [1]} if not exp.given(KEYS[claim]) else {}
        if draw(claim, who, 'agree') > agree:
            return {}
        named = [k for k, s in enumerate(sentences, 1) if draw(claim, s) < share]
        if always:
            named = sorted({*named, at})
        return {'observation': named[:2], 'source': named[1:2], 'reason': named[2:]}
    return say


class Claims(Offline):
    def setUp(self):
        super().setUp()
        self.world = World(self, self.tmp)
        self.at = self.world.at

    def test_only_public_sentences_with_yes_from_both_readers(self):
        got = exp.agreed_claims(self.at)
        want = {(r['doc'], r['section'], i) for k, r in enumerate(self.world.rows) for i in range(*r['stretch'])
                if r['source'] != 'private' and all(self.world.yes[k, i].values())}
        place = {(c['doc'], c['section'], sum(map(len, c['paragraphs'][:c['home']])) + c['place']) for c in got}
        self.assertEqual((place, len(got)), (want, len(want)))
        for c in got:
            frames = next(s for s in self.world.sections if (s['doc'], s['section']) == (c['doc'], c['section']))['paragraphs']
            self.assertEqual(c['paragraphs'], [p['frame'] for p in frames])
        self.assertTrue(any(all(y.values()) for (k, _), y in self.world.yes.items() if self.world.rows[k]['source'] == 'private'))
        self.assertEqual({tuple(y.values()) for y in self.world.yes.values()}, set(itertools.product((True, False), repeat=2)))

    def test_at_most_fifteen_a_document_by_seed(self):
        every = exp.agreed_claims(self.at)
        got = exp.draw_claims(every)
        have, kept = (Counter(c['doc'] for c in x) for x in (every, got))
        self.assertGreater(max(have.values()), 15)
        self.assertEqual(kept, Counter({d: min(n, 15) for d, n in have.items()}))
        self.assertEqual([c['claim'] for c in got], list(range(len(got))))
        keys = [(c['doc'], c['section'], c['home'], c['place']) for c in got]
        self.assertEqual(len(set(keys)), len(keys))
        self.assertLessEqual(set(keys), {(c['doc'], c['section'], c['home'], c['place']) for c in every})
        self.assertEqual(got, exp.draw_claims(every))
        with mock.patch.dict(exp.SEED, claims=7):
            self.assertNotEqual([(c['doc'], c['home'], c['place']) for c in exp.draw_claims(every)],
                                [(c['doc'], c['home'], c['place']) for c in got])
        first = next(d for d, n in have.items() if n > 15)
        its = [k for k in keys if k[0] == first]
        self.assertNotEqual(its, [(c['doc'], c['section'], c['home'], c['place']) for c in every if c['doc'] == first][:15])

    def test_a_planted_private_row_is_refused_before_any_prompt(self):
        with mock.patch.object(exp, 'build_prompt', side_effect=AssertionError('a prompt was built')):
            for plant in ('label', 'text'):
                world = World(self, self.tmp / plant)
                if plant == 'label':  # the private document passes for a paper
                    for r in world.rows:
                        r['source'] = 'arxiv' if r['doc'] == 'z00' else r['source']
                else:  # a private sentence in a section with a public name
                    row = next(r for k, r in enumerate(world.rows) if r['doc'] == 'p00')
                    row['paragraphs'][0] = {'text': 'A private sentence.', 'frame': ['A private sentence.'] * len(
                        row['paragraphs'][0]['frame'])}
                world.file('moves/mv127-r313/round-1.jsonl', d132.row_bytes(world.rows))
                world.again()
                self.refuses('public', exp.agreed_claims, world.at)
                self.refuses('public', exp.freeze, world.at)
                self.assertFalse(world.at.out.exists())

    def test_a_document_the_manifest_does_not_name_is_not_public(self):
        path = self.world.output / 'public-mv127/manifest.json'
        held = json.loads(path.read_bytes())
        held['documents'] = [d for d in held['documents'] if d['doc_id'] != 'p00']
        path.write_bytes(json.dumps(held).encode())
        self.world.again()
        self.refuses('public', exp.agreed_claims, self.at)

    def test_test_half_is_refused_by_document_id_wherever_it_stands_among_the_claims(self):
        path, docs = self.world.output / 'moves/mv40-r313/freeze.json', sorted({c['doc'] for c in exp.agreed_claims(self.at)})
        plain = path.read_bytes()
        for doc in (docs[0], docs[len(docs) // 2], docs[-1]):
            held = json.loads(plain)
            held['test']['order'][0]['section'][0] = doc
            path.write_bytes(json.dumps(held).encode())
            self.refuses('test_half', exp.freeze, self.at)
            self.assertFalse(self.at.out.exists())

    def test_other_bytes_of_an_input_are_refused(self):
        for name in exp.INPUTS:
            path = self.world.output / name
            held = path.read_bytes()
            path.write_bytes(held + b'\n')
            self.refuses('differs', exp.agreed_claims, self.at)
            path.unlink()
            self.refuses('missing', exp.agreed_claims, self.at)
            path.write_bytes(held)

    def test_the_jobs(self):
        rows = [dict(self.world.rows[0], paragraphs=[['a', 'b']], at=0)] * 41
        for level in LEVELS:
            jobs = exp.build_jobs(level, rows)
            self.assertEqual([j['row'] for j in jobs[:41]], list(range(41)))
            again = [j['row'] for j in jobs[41:]]
            self.assertEqual((len(again), len(set(again)), {j['stage'] for j in jobs[41:]}), (5, 5, {'again'}))
            self.assertEqual(len({j['job_key'] for j in jobs}), 46)
            self.assertEqual({tuple(j['chunk']) for j in jobs}, {(0, 2)})
            self.assertEqual(exp.build_jobs(f'{level}-repair', rows), jobs)
        self.assertEqual(*[[j['row'] for j in exp.build_jobs(level, rows)] for level in LEVELS])
        for stage in ('check', 'removal-section', 'removal-paragraph'):
            self.assertEqual(len(exp.build_jobs(stage, rows)), 41)


# --- a small reference, written from D-163 ------------------------------------------------------------------------

def reference(at, repaired=()):
    """D-163 items 4 to 6 with Amendment 1, read again from the stored files, with nothing of the module but its seeds."""
    def rows(name):
        return [json.loads(x) for x in (at.out / name).read_text().splitlines()]

    def journal(stage, who):
        return {r['job_key']: r['labels'][0] for r in rows(f'run/{stage}-{who}.jsonl') if r['event'] == 'job'}

    def numbers(a):
        return set(a['observation']) | set(a['source']) | set(a['reason'])
    out = {'levels': {}, 'removal': {}}
    for level in LEVELS:
        its, said, res = rows(f'{level}.jsonl'), {}, {}
        for who in WHO:
            j = journal(f'{level}-repair' if f'{level}-{who}' in repaired else level, who)
            first = [j[f'first:{k}:grounds'] for k in range(len(its))]
            again = [(int(k.split(':')[1]), a) for k, a in j.items() if k.startswith('again')]
            pairs = [(bool(numbers(first[k])), bool(numbers(a))) for k, a in again if first[k] is not None and a is not None]
            valid = (sum(a is not None for a in first) >= 0.95 * len(first) and len(pairs) >= 0.95 * len(again)
                     and sum(x == y for x, y in pairs) >= 0.9 * len(pairs))
            given = [bool(numbers(a)) for a in first if a is not None]
            res[who] = dict(valid=valid, share=sum(given) / len(given) if given else None)
            said[who] = first
        res['valid'] = all(res[who]['valid'] for who in WHO)
        two = [(r, numbers(g), numbers(q)) for r, g, q in zip(its, said['gemma'], said['qwen']) if None not in (g, q)]

        def kappa(x):
            n = len(x)
            po = sum(bool(g) == bool(q) for _, g, q in x) / n
            a, b = sum(bool(g) for _, g, _ in x) / n, sum(bool(q) for _, _, q in x) / n
            pe = a * b + (1 - a) * (1 - b)
            return (po - pe) / (1 - pe) if pe < 1 else math.nan
        res['kappa'] = kappa(two)
        docs = sorted({r['doc'] for r in its})
        source = {r['doc']: r['source'] for r in its}
        by = {d: [x for x in two if x[0]['doc'] == d] for d in docs}
        rng, boot = np.random.default_rng(exp.SEED['bootstrap']), [[] for _ in range(200)]
        for s in sorted(set(source.values())):
            inside = [d for d in docs if source[d] == s]
            for k, pick in enumerate(rng.integers(0, len(inside), size=(200, len(inside)))):
                boot[k] += [x for i in pick for x in by[inside[i]]]
        boot = [kappa(x) for x in boot]
        res['low'] = None if any(map(math.isnan, boot)) else float(np.percentile(boot, 2.5))
        common = [bool(g & q) for _, g, q in two if g and q]
        res['common'] = sum(common) / len(common) if common else None
        beside = [bool((g & q) - {r['at'] + 1}) for r, g, q in two if g and q]
        res['location'] = (NOT_LOCATED if not common or res['common'] < 0.6 else NEARBY if sum(beside) / len(beside) >= 0.6 else HERE)
        res['passed'] = res['valid'] and res['kappa'] >= 0.6 and res['low'] is not None and res['low'] >= 0.5 and all(
            0.1 <= res[who]['share'] <= 0.9 for who in WHO)
        out['levels'][level] = res
    for level in LEVELS:
        shown, out['removal'][level] = rows(f'{level}.jsonl'), {}
        texts = [[s for p in r['paragraphs'] for s in p] for r in shown]
        for who in WHO:
            if not out['levels'][level][who]['valid']:
                out['removal'][level][who] = None
                continue
            j = journal(f'{level}-repair' if f'{level}-{who}' in repaired else level, who)
            asked, answers, changed = rows(f'removal-rows-{level}-{who}.jsonl'), journal(f'removal-{level}', who), {}
            for k, r in enumerate(asked):
                left, claim = [s for p in r['paragraphs'] for s in p], r['claim']
                at0 = shown[claim]['at']
                named = numbers(j[f'first:{claim}:grounds']) - {at0 + 1}
                gone = named if r['condition'] == 'named' else set(r['removed'])  # by place: a section can hold one text twice
                kept = [i for i in range(len(texts[claim])) if i + 1 not in gone]
                assert left == [texts[claim][i] for i in kept] and kept[r['at']] == at0
                assert gone == named if r['condition'] == 'named' else (len(gone) == len(named) and not gone & (named | {at0 + 1}))
                a = answers[f'first:{k}:grounds']
                changed.setdefault(claim, {})[r['condition']] = None if a is None else not numbers(a)
            full = [x for x in changed.values() if None not in (x['named'], x['control'])]
            out['removal'][level][who] = dict(tested=len(full), named=sum(x['named'] for x in full), control=sum(x['control'] for x in full))
    passed = [level for level in LEVELS if out['levels'][level]['passed']]
    out['window'] = [level for level in passed if all(
        x and x['tested'] >= 30 and x['named'] / x['tested'] >= 0.6 and (x['named'] - x['control']) / x['tested'] >= 0.3 - 1e-12
        for x in out['removal'][level].values())]
    out['outcome'] = (NOT_MEASURED if not any(out['levels'][level]['valid'] for level in LEVELS) else NO_DEFINITION if not passed
                      else WINDOW if out['window'] else NOT_RESTING)
    return out


class FullPass(Offline):
    def setUp(self):
        super().setUp()
        self.world = World(self, self.tmp)
        self.at = self.world.at
        exp.freeze(self.at)

    def ask(self, what, say, who=WHO, **kw):
        out = {}
        for w in who:
            self.client = Fake(w, say, **kw)
            out[w] = getattr(exp, what)(self.at, w, MODEL[w], client=self.client, pause=0)
        return out

    def run_all(self, say):
        self.ask('read', say)
        self.ask('remove', say)
        return exp.score(self.at, draws=200)

    def compare(self, got, repaired=()):
        want = reference(self.at, repaired)
        self.assertEqual((got['decision']['outcome'], got['decision']['window_levels']), (want['outcome'], want['window']))
        for level in LEVELS:
            w = want['levels'][level]
            self.assertEqual(got['decision']['levels'][level]['location'], w['location'] if w['passed'] else None)
            self.assertEqual(got['decision']['levels'][level]['state'],
                             'passed' if w['passed'] else 'failed' if w['valid'] else 'not_measured')
            if w['valid']:
                g = got['levels'][level]['figures']['all']
                self.assertAlmostEqual(g['kappa'], w['kappa'], 12)
                self.assertAlmostEqual(g['low'], w['low'], 12)
                self.assertAlmostEqual(g['common_share'], w['common'], 12)
                for who in WHO:
                    self.assertAlmostEqual(g['given'][who]['share'], w[who]['share'], 12)
            for who in WHO:
                w, g = want['removal'][level][who], got['removal'][level][who]
                self.assertEqual({k: g[k] for k in ('tested', 'named', 'control')} if g else None, w)
        return want

    def test_the_window_end_against_the_reference(self):
        got = self.run_all(steady())
        want = self.compare(got)
        self.assertEqual((want['outcome'], want['window']), (WINDOW, list(LEVELS)))
        self.assertEqual(json.loads((self.at.out / 'results.json').read_bytes()), got)
        self.assertEqual(got['check'], {who: got['check'][who] for who in WHO})
        self.assertEqual({x['right'] for x in got['check'].values()}, {len(exp.CHECK)})

    def test_readers_that_do_not_agree(self):
        def say(who, sentences, at, nth):
            return steady()(who, sentences, at, nth) if sentences[at - 1] in KEYS else (
                {'reason': [at]} if draw(who, sentences[at - 1]) < 0.5 else {})
        self.assertEqual(self.compare(self.run_all(say))['outcome'], NO_DEFINITION)

    def test_an_answer_that_does_not_hang_on_the_named_sentences(self):
        def say(who, sentences, at, nth):
            got = steady(share=0.0)(who, sentences, at, nth)
            if sentences[at - 1] in KEYS or draw(sentences[at - 1]) < 0.4:
                return got
            return {'observation': [at - 1 if at > 1 else min(2, len(sentences))]}
        self.assertEqual(self.compare(self.run_all(say))['outcome'], NOT_RESTING)

    @staticmethod
    def is_paragraph(sentences):
        return len({s.split(' ')[3] for s in sentences}) == 1

    def test_only_the_paragraph_holds_both_because_the_section_has_other_grounds_left(self):
        def say(who, sentences, at, nth):  # names the first ground it meets; without it, the next one
            claim = sentences[at - 1]
            if claim in KEYS:
                return KEYS[claim]
            its = [k for k, s in enumerate(sentences, 1) if draw(claim, s) < 0.16]
            return {'reason': its[:1]}
        got = self.run_all(say)
        want = self.compare(got)
        self.assertEqual((want['outcome'], want['window']), (WINDOW, ['paragraph']))
        for who in WHO:
            x = {level: got['removal'][level][who] for level in LEVELS}
            self.assertLess(x['section']['named_share'], 0.6)
            self.assertGreaterEqual(x['paragraph']['named_share'], 0.6)
            self.assertGreaterEqual(x['paragraph']['tested'], 30)

    def test_the_paragraph_holds_item_4_and_not_item_5_while_the_section_holds_both(self):
        base = steady()

        def say(who, sentences, at, nth):
            claim = sentences[at - 1]
            if claim in KEYS or not self.is_paragraph(sentences):
                return base(who, sentences, at, nth)
            return {'reason': [at - 1 if at > 1 else min(2, len(sentences))]} if draw(claim, 'given') < 0.5 else {}
        got = self.run_all(say)
        want = self.compare(got)
        self.assertEqual((want['outcome'], want['window']), (WINDOW, ['section']))
        self.assertEqual(got['decision']['levels']['paragraph']['state'], 'passed')
        self.assertFalse(any(x['holds'] for x in got['decision']['rests_on_the_named']['paragraph'].values()))

    def test_too_few_tested_claims_at_the_paragraph(self):
        base = steady()

        def say(who, sentences, at, nth):  # on a paragraph it names all the others, so that no control is left
            claim = sentences[at - 1]
            if claim in KEYS or not self.is_paragraph(sentences):
                return base(who, sentences, at, nth)
            return {'reason': [k for k in range(1, len(sentences) + 1) if k != at]} if draw(claim, 'given') < 0.5 else {}
        got = self.run_all(say)
        self.assertEqual(self.compare(got)['window'], ['section'])
        for who in WHO:
            self.assertEqual(got['removal']['paragraph'][who]['tested'], 0)
            self.assertGreater(got['removal']['paragraph'][who]['too_few_others'], 30)
            self.assertIn('tested', got['decision']['rests_on_the_named']['paragraph'][who]['failed'])

    def test_each_level_and_reader_has_its_own_rows_and_journal(self):
        self.ask('read', steady())
        said = self.ask('remove', steady())
        names = {f'{level}-{who}' for level in LEVELS for who in WHO}
        self.assertEqual({p.name for p in self.at.out.glob('removal-rows*')}, {f'removal-rows-{x}.jsonl' for x in names})
        self.assertEqual({p.name for p in (self.at.out / 'run').glob('removal*')}, {f'removal-{x}.jsonl' for x in names})
        for who in WHO:
            self.assertEqual({level: x['state'] for level, x in said[who]['levels'].items()}, dict.fromkeys(LEVELS, 'read'))
            for level in LEVELS:
                row, its = ({r['claim']: r for r in d132.load_rows(self.at.out / f'{level}.jsonl')},
                            d132.load_rows(self.at.out / f'removal-rows-{level}-{who}.jsonl'))
                self.assertEqual(len(its), 2 * said[who]['levels'][level]['planned'])
                for r in its:  # taken from what stands at this level, not from the other one
                    whole = [s for p in row[r['claim']]['paragraphs'] for s in p]
                    self.assertEqual([s for p in r['paragraphs'] for s in p], [s for k, s in enumerate(whole, 1) if k not in r['removed']])

    def test_how_far_the_removed_and_the_control_sentences_stand(self):
        got = self.run_all(steady())
        for who, level in itertools.product(WHO, LEVELS):
            at = {r['claim']: r['at'] + 1 for r in d132.load_rows(self.at.out / f'{level}.jsonl')}
            for what in ('named', 'control'):
                far = [k - at[r['claim']] for r in d132.load_rows(self.at.out / f'removal-rows-{level}-{who}.jsonl')
                       if r['condition'] == what for k in r['removed']]
                d = got['removal'][level][who]['distance'][what]
                self.assertEqual(d, {**{str(k): sum(abs(x) == k for x in far) for k in (1, 2, 3)}, '4 to 10': sum(4 <= abs(x) <= 10 for x in far),
                                     'more than 10': sum(abs(x) > 10 for x in far), 'before': sum(x < 0 for x in far), 'after': sum(x > 0 for x in far)})
                self.assertGreater(d['before'] + d['after'], 0)

    def test_nearly_always_given_fails_by_the_share(self):
        got = self.run_all(steady(always=True, agree=1.0))
        self.assertEqual(got['decision']['outcome'], NO_DEFINITION)
        self.assertLessEqual({'given_gemma', 'given_qwen'}, set(got['decision']['levels']['section']['failed']))

    def test_a_reader_that_fails_the_invented_passages(self):
        got = self.run_all(steady(check=0.5))
        self.assertEqual(got['decision']['outcome'], NO_DEFINITION)
        self.assertIn('check_gemma', got['decision']['levels']['section']['failed'])

    def wobbly(self, reader, only=lambda sentences: True):
        """While ``self.wobble`` is set, this reader's answer flips at the second reading of a prompt in one command."""
        base, self.wobble = steady(), True

        def say(who, sentences, at, nth):
            got = base(who, sentences, at, nth)
            if self.wobble and who == reader and nth == 2 and sentences[at - 1] not in KEYS and only(sentences):
                return {} if any(got.values()) else {'reason': [at]}
            return got
        return say

    def test_one_repair_and_then_the_new_answers_count(self):
        say = self.wobbly('gemma')
        self.ask('read', say)
        got = exp.remove(self.at, 'gemma', MODEL['gemma'], client=Fake('gemma', say), pause=0)
        self.assertEqual({k: x['state'] for k, x in got['levels'].items()}, dict.fromkeys(LEVELS, 'waits for the repair'))
        self.assertEqual(list(self.at.out.glob('removal-rows*')), [])
        first = exp.score(self.at, draws=200)
        self.assertEqual(set(first['repair']), {'section-gemma', 'paragraph-gemma'})
        self.assertFalse((self.at.out / 'results.json').exists())
        text = json.dumps(first)
        for word in ('kappa', 'table', 'given', 'common', 'low', 'check', 'removal'):
            self.assertNotIn(f'"{word}', text)
        self.refuses('no score names qwen', exp.repair, self.at, 'qwen', MODEL['qwen'])
        held = {p.name: p.read_bytes() for p in (self.at.out / 'run').iterdir()}
        self.wobble = False
        self.ask('repair', say, ('gemma',))
        self.assertEqual({k: (self.at.out / 'run' / k).read_bytes() for k in held}, held)  # the old reading is kept
        held = {p.name: p.read_bytes() for p in (self.at.out / 'run').iterdir()}
        self.assertEqual(self.ask('repair', say, ('gemma',)), {'gemma': []})  # its one repair is done: nothing is asked again
        self.assertEqual((self.client.calls, {p.name: p.read_bytes() for p in (self.at.out / 'run').iterdir()}), ([], held))
        self.refuses('remove', exp.score, self.at)
        self.ask('remove', say)
        got = exp.score(self.at, draws=200)
        self.compare(got, first['repair'])
        self.assertEqual((got['decision']['outcome'], got['repaired']), (WINDOW, first['repair']))

    def test_still_invalid_after_the_repair_is_not_measured_and_shows_no_agreement(self):
        say = self.wobbly('gemma')
        self.ask('read', say)
        self.ask('remove', say, ('qwen',))
        exp.score(self.at)
        self.ask('repair', say, ('gemma',))
        self.assertEqual({k: x['state'] for k, x in self.ask('remove', say, ('gemma',))['gemma']['levels'].items()},
                         dict.fromkeys(LEVELS, 'not measured'))
        self.assertEqual(self.client.calls, [])
        got = exp.score(self.at, draws=200)
        self.assertEqual(got['decision']['outcome'], NOT_MEASURED)
        self.assertEqual(got['decision']['repair'], [])
        for level in LEVELS:
            self.assertIsNone(got['removal'][level]['gemma'])
            self.assertNotIn('figures', got['levels'][level])
        self.ask('repair', say, ('gemma',))  # no second repair
        self.assertEqual(self.client.calls, [])

    def test_a_repair_command_stopped_in_its_second_pass_can_be_run_again(self):
        say = self.wobbly('gemma')
        self.ask('read', say)
        self.ask('remove', say, ('qwen',))
        exp.score(self.at)
        self.wobble = False
        with self.assertRaises(KeyboardInterrupt):
            self.ask('repair', say, ('gemma',), stop_after=7)
        n = len(exp.build_jobs('section', d132.load_rows(self.at.out / 'section.jsonl')))
        with self.assertRaises(KeyboardInterrupt):  # the section's repair is whole, the paragraph's is not
            self.ask('repair', say, ('gemma',), stop_after=n - 7 + 5)
        self.refuses('paragraph-repair.*not finished', exp.score, self.at)
        self.ask('repair', say, ('gemma',))  # the same command goes on with the paragraph
        self.assertEqual(len(self.client.calls), len(exp.build_jobs('paragraph', d132.load_rows(self.at.out / 'paragraph.jsonl'))) - 5)
        with self.assertRaises(KeyboardInterrupt):
            self.ask('remove', say, ('gemma',), stop_after=5)
        self.refuses('not finished', exp.score, self.at)
        self.ask('repair', say, ('gemma',))  # the same command again: repair && remove
        self.assertEqual(self.client.calls, [])
        self.ask('remove', say, ('gemma',))
        self.assertGreater(len(self.client.calls), 0)
        self.compare(exp.score(self.at, draws=200), ['section-gemma', 'paragraph-gemma'])

    def test_a_level_still_invalid_after_the_repair_is_skipped_and_the_other_is_asked(self):
        for reader, level in (('gemma', 'section'), ('qwen', 'paragraph')):
            with self.subTest(level=level):
                self.world = World(self, self.tmp / level)
                self.at = self.world.at
                exp.freeze(self.at)
                say = self.wobbly(reader, lambda sentences: self.is_paragraph(sentences) == (level == 'paragraph'))
                self.ask('read', say)
                first = self.ask('remove', say)[reader]['levels']
                other = next(x for x in LEVELS if x != level)
                self.assertEqual((first[level]['state'], first[other]['state']), ('waits for the repair', 'read'))
                self.assertEqual(exp.score(self.at)['repair'], [f'{level}-{reader}'])
                self.ask('repair', say, (reader,))
                again = self.ask('remove', say, (reader,))[reader]['levels']
                self.assertEqual((again[level]['state'], again[other]['state'], self.client.calls), ('not measured', 'read', []))
                self.assertFalse((self.at.out / f'removal-rows-{level}-{reader}.jsonl').exists())
                got = exp.score(self.at, draws=200)
                self.compare(got, [f'{level}-{reader}'])
                self.assertEqual((got['decision']['window_levels'], got['removal'][level][reader]), ([other], None))

    def test_a_paragraph_repair_leaves_the_finished_removal_of_the_section_alone(self):
        say = self.wobbly('qwen', self.is_paragraph)
        self.ask('read', say)
        self.ask('remove', say)
        self.assertEqual(exp.score(self.at)['repair'], ['paragraph-qwen'])
        self.wobble = False
        self.ask('repair', say, ('qwen',))
        names = ('removal-rows-section-qwen.jsonl', 'run/removal-section-qwen.jsonl')
        held = [d132.load_journal(self.at.out / n)[0] if n.startswith('run') else (self.at.out / n).read_bytes() for n in names]
        self.refuses('remove', exp.score, self.at)
        self.ask('remove', say, ('qwen',))
        self.assertEqual([d132.load_journal(self.at.out / n)[0] if n.startswith('run') else (self.at.out / n).read_bytes() for n in names], held)
        self.assertEqual(len(self.client.calls), len(d132.load_rows(self.at.out / 'removal-rows-paragraph-qwen.jsonl')))
        self.compare(exp.score(self.at, draws=200), ['paragraph-qwen'])

    def test_malformed_replies_are_asked_three_times_and_then_no_answer(self):
        base = steady()

        def say(who, sentences, at, nth):
            if who == 'gemma' and sentences[at - 1] not in KEYS and draw(sentences[at - 1], 'bad') < 0.02:
                return 'I cannot tell.'
            return base(who, sentences, at, nth)
        self.ask('read', say)
        self.ask('remove', say)
        jobs = d132.load_journal(self.at.out / 'run/section-gemma.jsonl')[0].values()
        bad = [r for r in jobs if r['labels'] == [None]]
        self.assertTrue(bad)
        self.assertEqual({(r['status'], r['requests']) for r in bad}, {('unanswered', 3)})
        got = exp.score(self.at, draws=200)
        self.assertEqual(got['levels']['section']['readings']['gemma']['answered'],
                         got['levels']['section']['readings']['gemma']['claims'] - sum(r['stage'] == 'first' for r in bad))
        self.compare(got)

    def test_an_unanswered_removal_is_not_tested_and_is_counted(self):
        base = steady()
        texts = {tuple(s for p in r['paragraphs'] for s in p) for level in LEVELS for r in d132.load_rows(self.at.out / f'{level}.jsonl')}

        def say(who, sentences, at, nth):
            if tuple(sentences) not in texts and sentences[at - 1] not in KEYS and draw(sentences[at - 1], len(sentences), at) < 0.1:
                return 'no idea'
            return base(who, sentences, at, nth)
        got = self.run_all(say)
        for who, level in itertools.product(WHO, LEVELS):
            x = got['removal'][level][who]
            self.assertGreater(x['unanswered'], 0)
            self.assertEqual(x['tested'] + x['unanswered'], x['planned'])
            self.assertEqual(x['planned'] + x['names_only_the_claim'] + x['too_few_others'], x['given'])
        self.compare(got)

    def test_a_stopped_reading_goes_on_and_cannot_be_scored(self):
        with self.assertRaises(KeyboardInterrupt):
            self.ask('read', steady(), ('gemma',), stop_after=100)
        self.refuses('not finished', exp.score, self.at)
        self.refuses('not finished', exp.remove, self.at, 'gemma', MODEL['gemma'], client=Fake('gemma', steady()))
        path = self.at.out / 'run/section-gemma.jsonl'
        path.write_bytes(path.read_bytes()[:-9])  # cut by a kill
        self.ask('read', steady(), ('gemma',))
        asked = len(self.client.calls)
        n = len(d132.load_rows(self.at.out / 'section.jsonl'))
        self.assertEqual(asked, len(exp.CHECK) + 2 * (n + math.ceil(n / 10)) - 99)
        self.ask('read', steady(), ('qwen',))
        self.ask('remove', steady())
        self.compare(exp.score(self.at, draws=200))

    def test_score_needs_the_removal_of_both_readers_at_both_levels(self):
        self.ask('read', steady())
        self.refuses('remove', exp.score, self.at)
        self.ask('remove', steady(), ('gemma',))
        self.refuses('remove.*qwen', exp.score, self.at)
        with self.assertRaises(KeyboardInterrupt):
            self.ask('remove', steady(), ('qwen',), stop_after=3)
        self.refuses('not finished', exp.score, self.at)
        n = len(d132.load_rows(self.at.out / 'removal-rows-section-qwen.jsonl'))
        with self.assertRaises(KeyboardInterrupt):  # the section is whole, the paragraph is not
            self.ask('remove', steady(), ('qwen',), stop_after=n - 3 + 5)
        self.refuses('paragraph.*not finished', exp.score, self.at)
        self.ask('remove', steady(), ('qwen',))
        self.compare(exp.score(self.at, draws=200))

    def test_other_removal_rows_or_records_are_refused(self):
        self.run_all(steady())
        (self.at.out / 'results.json').unlink()
        for name, change in (*((f'removal-rows-{level}-gemma.jsonl', lambda t: t.replace('"condition": "named"', '"condition": "control"', 1))
                               for level in LEVELS),
                             ('run/section-qwen.jsonl', lambda t: t.replace('"chunk": [0, ', '"chunk": [1, ', 1)),
                             ('run/section-qwen.jsonl', lambda t: re.sub(r'"observation": \[\d+', '"observation": [999', t, count=1))):
            path = self.at.out / name
            held = path.read_text()
            path.write_text(change(held))
            self.refuses('refused', exp.score, self.at)
            path.write_text(held)

    def test_the_readers_stay_on_their_cards(self):
        for who, model in (('gemma', 'c0.gemma-26b'), ('qwen', 'c2.qwen3.8-27b-hq'), ('gemma', 'gemma-26b'), ('qwen', MODEL['gemma'])):
            for f in (exp.read, exp.remove, exp.repair):
                self.refuses('D-142', f, self.at, who, model, client=Fake(who, steady()))
        self.ask('read', steady())
        path = self.at.out / 'run/check-qwen.jsonl'
        path.write_text(path.read_text().replace(MODEL['qwen'], 'c2.qwen3.8-27b-hq'))
        self.refuses('D-142', exp.score, self.at)

    def test_another_model_in_the_reply_stops(self):
        self.refuses('returned', exp.read, self.at, 'gemma', MODEL['gemma'], client=Fake('gemma', steady(), model='other'))

    def test_nothing_is_asked_before_the_record_stands_on_main(self):
        client = Fake('gemma', steady())
        for held in (None, b'{}'):
            with mock.patch.object(exp, '_main_bytes', lambda path: held):
                self.assertFalse(exp.gate(self.at)['record_on_main'])
                for f in (exp.read, exp.remove, exp.repair):
                    self.refuses('origin/main', f, self.at, 'gemma', MODEL['gemma'], client=client)
        self.assertEqual(client.calls, [])
        with mock.patch.dict(os.environ):
            del os.environ['GQ_LEASE_ID']
            os.environ.pop('GQ_LEASE', None)
            self.refuses('lease', exp.read, self.at, 'gemma', MODEL['gemma'], client=client)
        self.assertEqual(client.calls, [])

    def test_no_prompt_holds_private_text_and_no_result_holds_a_sentence(self):
        got = self.run_all(steady())
        self.assertFalse([p for p in self.client.calls if 'Statement z00' in p])
        for p in [self.at.out / 'results.json', self.at.record, *(self.at.out / 'run').iterdir()]:
            self.assertNotIn('Statement', p.read_text())
            self.assertNotIn('p00', p.read_text())
        self.assertIn('no expert', got['basis'])

    def test_what_stands_beside(self):
        got = self.run_all(steady())
        rows = {level: d132.load_rows(self.at.out / f'{level}.jsonl') for level in LEVELS}
        for level in LEVELS:
            f = got['levels'][level]['figures']
            self.assertLessEqual({'all', 'arxiv', 'gutenberg'}, set(f))
            self.assertEqual(f['all']['claims'], f['arxiv']['claims'] + f['gutenberg']['claims'])
            self.assertEqual({r['source'] for r in rows[level]}, {'arxiv', 'gutenberg'})
            said = {who: [d132.load_journal(self.at.out / f'run/{level}-{who}.jsonl')[0][f'first:{k}:grounds']['labels'][0]
                          for k in range(len(rows[level]))] for who in WHO}
            for kind in KINDS:
                t = Counter((bool(g[kind]), bool(q[kind])) for g, q in zip(said['gemma'], said['qwen']))
                k = f['all']['by_kind'][kind]
                self.assertEqual((k['both'], k['only_gemma'], k['only_qwen'], k['neither']),
                                 (t[True, True], t[True, False], t[False, True], t[False, False]))
            for who in WHO:
                at = [r['at'] + 1 for r in rows[level]]
                here = [a in exp.named(x) for a, x in zip(at, said[who])]
                some = [bool(exp.named(x)) for x in said[who]]
                p = f['all']['place'][who]
                self.assertEqual((p['here'], p['nearby_only']), (sum(here), sum(g and not h for g, h in zip(some, here))))
                far = Counter(abs(n - a) for a, x in zip(at, said[who]) for n in exp.named(x) if n != a)
                d = f['all']['distance'][who]
                self.assertEqual((d['1'], d['2'], d['3'], d['4 to 10'], d['more than 10']),
                                 (far[1], far[2], far[3], sum(far[k] for k in range(4, 11)), sum(v for k, v in far.items() if k > 10)))
                self.assertEqual(d['before'] + d['after'], sum(far.values()))
        alone = sum(len(r['paragraphs'][0]) == 1 for r in rows['paragraph'])
        self.assertGreater(alone, 0)
        self.assertEqual(got['levels']['paragraph']['figures']['claim_not_alone']['claims'], len(rows['paragraph']) - alone)


class Found(Offline):
    """Gaps that deliberate faults in the module showed."""

    def test_the_same_is_counted_of_those_answered_twice(self):
        base = dict(claims=400, answered=400, given=200, repeated=40, twice=38)  # 35 of 38 is above 0.90, 35 of 40 is not
        self.assertEqual(exp.causes(dict(base, same=35)), [])
        self.assertEqual(exp.causes(dict(base, same=34)), ['same'])

    def test_the_common_share_is_counted_of_the_claims_both_call_given(self):
        t = dict(both=100, only_gemma=10, only_qwen=10, neither=280)
        for common, want in ((60, NEARBY), (59, NOT_LOCATED)):
            d = exp.decide(facts(levels__section__table=t, levels__section__common=common, levels__section__common_besides_the_claim=common))
            self.assertEqual(d['levels']['section']['location'], want)

    def test_common_sentences_are_those_both_readers_name(self):
        def said(*its):
            return [None if x is None else {'observation': x, 'source': [], 'reason': []} for x in its]
        rows = [view([['a', 'b', 'c', 'd']], 1, 'arxiv', doc=f'd{k}') for k in range(6)]
        g = said([1, 3], [2], [2, 3], [1], [1], None)  # one shared; the claim alone; the claim beside others; none; one says no; no answer
        q = said([3], [2], [2, 4], [4], [], [1])
        f = exp.figures(rows, dict(gemma=g, qwen=q), [True] * 6, 20)
        self.assertEqual((f['table'], f['answered_by_both']), (dict(both=4, only_gemma=1, only_qwen=0, neither=0), 5))
        self.assertEqual((f['common'], f['common_share'], f['common_besides_the_claim'], f['common_besides_the_claim_share']),
                         (3, 0.75, 1, 0.25))
        self.assertEqual(f['place']['gemma'], dict(here=2, here_only=1, nearby_only=3))
        self.assertEqual({k: f['here_where_both_say_given'][k] for k in ('both', 'only_gemma', 'only_qwen', 'neither')},
                         dict(both=2, only_gemma=0, only_qwen=0, neither=2))

    def test_no_request_after_a_frozen_file_has_changed(self):
        at = World(self, self.tmp).at
        exp.freeze(at)
        path, client = at.out / 'paragraph.jsonl', Fake('gemma', steady())
        path.write_bytes(path.read_bytes() + b'\n')
        for f in (exp.read, exp.remove, exp.repair):
            self.refuses('paragraph.jsonl', f, at, 'gemma', MODEL['gemma'], client=client)
        self.refuses('paragraph.jsonl', exp.score, at)
        self.assertEqual(client.calls, [])

    def test_a_stored_answer_that_no_reply_can_give_is_refused_in_every_journal(self):
        at = World(self, self.tmp).at
        exp.freeze(at)
        exp.read(at, 'gemma', MODEL['gemma'], client=Fake('gemma', steady()), pause=0)
        for stage in ('check', *LEVELS):
            path, rows = at.out / f'run/{stage}-gemma.jsonl', d132.load_rows(at.out / f'{stage}.jsonl')
            held = path.read_text()
            exp.load_answers(at, stage, 'gemma', rows)
            for bad in ('{"observation": [999], "source": [], "reason": []}', '{"observation": [1, 1], "source": [], "reason": []}',
                        '{"observation": [], "source": []}', '{"source": [], "observation": [], "reason": []}'):
                path.write_text(re.sub(r'"labels": \[\{.*?\}\]', f'"labels": [{bad}]', held, count=1))
                self.refuses('job list', exp.load_answers, at, stage, 'gemma', rows)
            path.write_text(held)


# --- the freeze ---------------------------------------------------------------------------------------------------

class Freeze(Offline):
    def setUp(self):
        super().setUp()
        self.world = World(self, self.tmp)
        self.at = self.world.at
        self.said = exp.freeze(self.at)

    def test_a_second_freeze_is_byte_identical_and_it_verifies(self):
        held = {p: p.read_bytes() for p in (self.at.record, *self.at.out.iterdir())}
        self.assertEqual(exp.freeze(self.at), self.said)
        self.assertEqual({p: p.read_bytes() for p in (self.at.record, *self.at.out.iterdir())}, held)
        self.assertTrue(exp.verify_freeze(self.at)['ok'])

    def test_a_changed_byte_in_any_pinned_file_is_refused(self):
        record = json.loads(self.at.record.read_bytes())
        paths = [self.at.out / n for n in record['sha256']] + [self.world.output / n for n in record['inputs_sha256']]
        self.assertGreaterEqual(len(paths), 9)
        for path in paths:
            held = path.read_bytes()
            path.write_bytes(held[:-2] + bytes([held[-2] ^ 1]) + held[-1:])
            self.refuses(re.escape(path.name), exp.verify_freeze, self.at)
            path.write_bytes(held)
        read = Path.read_bytes
        for name in record['code_sha256']:
            with mock.patch.object(Path, 'read_bytes', lambda p: read(p) + (b' ' if p == REPO / name else b'')):
                self.refuses('code_sha256', exp.verify_freeze, self.at)
        self.assertTrue(exp.verify_freeze(self.at)['ok'])

    def test_other_bars_seeds_wording_or_passages_are_refused(self):
        for patch, word in ((mock.patch.dict(exp.BARS, kappa='0.59'), 'bars'), (mock.patch.dict(exp.SEED, control=3), 'seeds'),
                            (mock.patch.object(exp, 'PER_DOC', 14), 'claims_a_document'),
                            (mock.patch.object(exp, 'INTRO', exp.INTRO + ' '), 'wording'),
                            (mock.patch.object(exp, 'CHECK', exp.CHECK[:-1]), 'wording')):
            with patch:
                self.refuses(word, exp.verify_freeze, self.at)

    def test_the_record_says_what_it_is_and_holds_no_text(self):
        text = self.at.record.read_text()
        r = json.loads(text)
        self.assertEqual((r['status'], r['row'], r['decision'], r['requests_sent'], r['gpu_used'], r['cloud_spend_usd']),
                         ('frozen', 'MV-130', 'D-163', 0, False, 0.0))
        self.assertNotIn('Statement', text)
        self.assertNotIn('p00', text)
        self.assertEqual(r['isolation']['test_half_docs_overlap'], 0)
        self.assertEqual(set(r['outcomes']), set(exp.OUTCOMES))
        n = r['population']['claims']
        self.assertEqual(r['requests_a_reader'], dict(check=len(exp.CHECK), section=n + math.ceil(n / 10),
                                                      paragraph=n + math.ceil(n / 10), **{
            f'removal_{level}_at_most': 2 * sum(len(exp._flat(x)) > 2 for x in d132.load_rows(self.at.out / f'{level}.jsonl')) for level in LEVELS}))
        self.assertEqual(r['requests_at_most']['read'], sum(r['requests_a_reader'].values()))
        for level in LEVELS:
            others = [len(exp._flat(x)) - 1 for x in d132.load_rows(self.at.out / f'{level}.jsonl')]
            self.assertEqual(r['population']['claims_with_room_for_a_control'][level], {str(k): sum(x >= 2 * k for x in others) for k in (1, 2, 3)})
        self.assertIn('second freeze', r['freeze'].lower())
        self.assertIn('Amendment 1', r['freeze'])
        rows = d132.load_rows(self.at.out / 'paragraph.jsonl')
        self.assertEqual(r['population']['paragraph_holds_the_claim_alone'], sum(len(x['paragraphs'][0]) == 1 for x in rows))
        self.assertEqual(r['population']['section_cut_to_the_budget'], 0)

    def test_no_freeze_after_a_run(self):
        (self.at.out / 'run').mkdir()
        self.refuses('a run exists', exp.freeze, self.at)

    def test_an_invented_sentence_that_stands_in_the_text_is_refused(self):
        with mock.patch.object(exp, 'INTRO', exp.INTRO + '\n' + self.world.sections[0]['paragraphs'][0]['frame'][0]):
            self.refuses('stands in', exp.freeze, World(self, self.tmp / 'x').at)
        rows = copy.deepcopy(exp.CHECK)
        rows[0]['paragraphs'][0][0] = self.world.sections[0]['paragraphs'][0]['frame'][0]
        with mock.patch.object(exp, 'CHECK', rows):
            self.refuses('stands in', exp.freeze, World(self, self.tmp / 'y').at)

    def test_every_module_whose_functions_run_is_pinned(self):
        ran = set()

        def note(frame, event, arg):
            if event == 'call':
                ran.add(frame.f_code.co_filename)
        sys.setprofile(note)
        try:
            exp.verify_freeze(self.at)
            for who in WHO:
                client = d114.LocalClient()
                fake = Fake(who, steady())
                client.chat, client.probe_model = fake.chat, fake.probe_model
                exp.read(self.at, who, MODEL[who], client=client, pause=0)
                exp.remove(self.at, who, MODEL[who], client=client, pause=0)
            exp.score(self.at, draws=50)
        finally:
            sys.setprofile(None)
        ran = {f for f in repository_files(ran) if not f.startswith('tests/')}
        self.assertIn('experiments/d163_claim_grounds.py', ran)
        self.assertEqual(ran - set(exp.code_hashes()), set())
        self.assertLessEqual(set(d135.code_hashes()), set(exp.code_hashes()))

    def test_importing_opens_no_private_file(self):
        code = ("import sys; seen=[]\n"
                "sys.addaudithook(lambda e,a: seen.append(str(a[0])) if e=='open' else None)\n"
                "import experiments.d163_claim_grounds\n"
                "print(len([p for p in seen if 'embed-write/output' in p]), 'torch' in sys.modules)")
        got = subprocess.run([sys.executable, '-c', code], cwd=REPO, capture_output=True, text=True, check=True,
                             env={**os.environ, 'PYTHONPATH': str(REPO), 'PYTHONDONTWRITEBYTECODE': '1'})
        self.assertEqual(got.stdout.strip(), '0 False')


class Commands(Offline):
    def test_each_command_claims_one_thing_and_the_cards_are_named(self):
        its = exp.step2_commands()
        self.assertEqual(list(its), ['ready', 'verify', 'read_gemma', 'read_qwen', 'score', 'repair_gemma', 'repair_qwen',
                                     'score_after_repair', 'unload_gemma', 'unload_qwen'])
        for name, text in its.items():
            self.assertLessEqual(len(re.findall(r' -c (?:llm|cpu)', text)), 1)
            self.assertEqual(name == 'ready', '/gq run' not in text)
            if '/gq run' in text:
                self.assertIn('"embed-write MV-130', text)
        for who in WHO:
            for what in ('read', 'repair'):
                text = its[f'{what}_{who}']
                self.assertIn(f'-c llm={MODEL[who]} ', text)
                self.assertIn(f'{what} --reader {who} --model "$GQ_MODEL" && ', text)
                self.assertIn(f'remove --reader {who} --model "$GQ_MODEL"', text)
                self.assertIn('OMP_NUM_THREADS=1', text)

    def test_the_unload_is_the_contracts(self):
        want = D089_UNLOAD_BEFORE_D196  # the contract this closed row froze (D-196 changed the live one)
        for who in WHO:
            self.assertEqual(exp.step2_commands()[f'unload_{who}'], want.replace('<model id>', MODEL[who]).replace(
                '<row/lane>', f'embed-write MV-130 {who}'))

    def test_the_command_line(self):
        world = World(self, self.tmp)
        where = [x for k, v in world.at._asdict().items() for x in (f'--{k}', str(v))]

        def run(*args):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = exp.main([args[0], *where, *args[1:]])
            return code, json.loads(out.getvalue())
        self.assertEqual(run('freeze')[0], 0)
        self.assertEqual(run('verify-freeze')[1]['ok'], True)
        self.assertEqual(run('ready'), (0, {'record_on_main': True}))
        with mock.patch.object(exp, '_main_bytes', lambda path: None):
            self.assertEqual(run('ready'), (1, {'record_on_main': False}))
        for what in ('read', 'remove'):
            for who in WHO:
                with mock.patch.object(d114, 'LocalClient', lambda: Fake(who, steady())):
                    self.assertEqual(run(what, '--reader', who, '--model', MODEL[who])[0], 0)
        code, got = run('score')
        self.assertEqual((code, got['decision']['outcome']), (0, WINDOW))


# --- the tracked record and the document --------------------------------------------------------------------------

class Tracked(Offline):
    def setUp(self):
        super().setUp()
        self.record = json.loads(exp.PRODUCTION.record.read_bytes())
        self.text = DOCUMENT.read_text(encoding='utf-8')

    def test_the_record_fits_the_code(self):
        r = self.record
        for name, now in (('bars', exp.BARS), ('seeds', exp.SEED), ('wording_sha256', exp.wording_hashes()),
                          ('inputs_sha256', exp.INPUTS), ('code_sha256', exp.code_hashes())):
            self.assertEqual(r[name], json.loads(json.dumps(now)), name)
        self.assertEqual(r['step2_commands'], exp.step2_commands(r['estimated_minutes']))

    def test_the_inputs_are_mv127s_and_mv128s(self):
        held = (REPO / 'docs/discovery/mv128-own-conclusion-results-r313.md').read_text()
        for name, sha in exp.INPUTS.items():
            if 'mv128' in name:
                self.assertIn(f'{sha}  run/{Path(name).name}', held)
        self.assertEqual(exp.INPUTS['moves/mv127-r313/round-1.jsonl'], d132.HELD_SHA256['round-1.jsonl'])

    def test_the_document_shows_the_prompt_the_commands_and_the_record(self):
        self.assertIn(hashlib.sha256(exp.PRODUCTION.record.read_bytes()).hexdigest(), self.text)
        self.assertIn(exp.build_prompt(SMALL), self.text)
        for text in self.record['step2_commands'].values():
            self.assertIn(text, self.text)
        self.assertIn('Step 1', self.text.splitlines()[0])


if __name__ == '__main__':
    unittest.main()
