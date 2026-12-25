"""Offline tests for experiments.d162_limitation_mark (MV-136 Step 1). Invented text and fake clients; nothing leaves."""
from __future__ import annotations

from collections import Counter
import contextlib
from fractions import Fraction
import functools
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import urllib.error
import urllib.parse
import zlib

import numpy as np

from experiments import d112_v3_scheme as v3
from experiments import d114_atomic_scheme as d114
from experiments import d116_public_ood_eval as ood
from experiments import d132_definition_round as d132
from experiments import d135_own_conclusion as d135
from experiments import d162_limitation_mark as exp
from tests.test_d132_definition_round import VIEW, _asked, _grams
from tests.test_public_checkers import repository_files
from tests.test_llm_unload import D089_UNLOAD_BEFORE_D196

REPO = Path(__file__).resolve().parents[1]
ood_segment = ood.segment_sentences
MARK, LIMIT = 'states_a_limitation', 'state_limitation_or_caveat'
SCHEME = 'Scheme-Frozen: wording-M+states_own_conclusion'
ADDED = 'Mark-Added: ' + MARK
MODEL = {'gemma': 'c2.gemma-26b', 'qwen': 'c0.qwen3.8-27b-hq'}
READINGS = ['mark-gemma', 'mark-qwen', 'role-gemma', 'role-qwen']
NAMES = ['other', *(r['name'] for r in v3.build_v3_scheme()['roles'])]
TEST_HALF = [f'locked{k}' for k in range(29)]
SLICES = ('mv61', 'mv63', 'mv64', 'mv67', 'mv71', 'mv73', 'mv78')
ADVISORY = REPO / 'docs' / 'discovery' / 'd117-carbon-rubric-advisory-r313.md'
DOCUMENT = REPO / 'docs' / 'discovery' / 'mv136-limitation-mark-r313.md'


class Offline(unittest.TestCase):
    """No test can reach a reader or a site, also when a refusal in the code is broken: no socket connects, and the
    gateway's address and key are dead."""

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


# --- the wording --------------------------------------------------------------------------------------------------

class Wording(Offline):
    def setUp(self):
        super().setUp()
        self.source = next(m for m in d114.build_atomic_scheme()['marks'] if m['name'] == 'flags_limitation')
        self.mark = exp.mark_text()
        self.prompt = v3.build_mark_prompt(VIEW, (0, 2), self.mark)

    def test_name_and_form_of_the_present_marks(self):
        self.assertEqual(self.mark['name'], MARK)
        like = next(m for m in v3.build_v3_scheme()['marks'] if m['name'] == 'hedged')
        self.assertEqual(set(self.mark), set(like))

    def test_definition_test_threshold_and_examples_are_d114s_word_for_word(self):
        for field in ('definition', 'test', 'threshold_calibration', 'examples', 'yes_line'):
            self.assertEqual(self.mark[field], self.source[field])
        for text in (self.mark['definition'], self.mark['test'], self.mark['threshold_calibration'],
                     *(x['text'] for x in self.mark['examples'] + self.mark['near_misses'])):
            self.assertIn(text, self.prompt)
        self.assertEqual([x['text'] for x in self.mark['near_misses']], [x['text'] for x in self.source['near_misses']])

    def test_the_three_exclusions_are_the_advisorys_word_for_word_and_the_fourth_is_left_out(self):
        field = ADVISORY.read_text(encoding='utf-8').split('FIELD 2 —')[1].split('FIELD 3 —')[0]
        said = [x[2:] for x in field.splitlines() if x.startswith('- ')]
        self.assertEqual(len(said), 4)
        self.assertEqual(list(exp.EXCLUSIONS), said[:3])
        for text in said[:3]:
            self.assertEqual(self.mark['no'].count(text), 1)
            self.assertEqual(self.prompt.count(text), 1)
        self.assertNotIn(said[3], self.prompt)

    def test_the_no_text_is_d114s_and_the_exclusions_and_nothing_else(self):
        rest = self.mark['no']
        for text in exp.EXCLUSIONS:
            rest = rest.replace(' ' + text, '')
        self.assertEqual(rest, self.source['no'].replace(' -> scope_bounded)', ')') + ' HARD EXCLUSIONS (force "no"):')

    def test_no_mark_that_the_scheme_does_not_have_is_named(self):
        for name in ('scope_bounded', 'flags_limitation', 'scope_or_limitation', 'epistemic_certainty'):
            self.assertNotIn(name, json.dumps(self.mark))
            self.assertNotIn(name, self.prompt)
        self.assertEqual([b['against'] for b in self.mark['contrastive_boundaries']], ['evaluative'])

    def test_the_listed_differences_are_all_the_differences(self):
        made = json.loads(json.dumps(self.source))
        for e in exp.EDITS:
            self.assertTrue(e['why'])
            at = made
            for key in e['at'][:-1]:
                at = at[key]
            self.assertEqual(at[e['at'][-1]], e['old'])
            if e['new'] is None:
                del at[e['at'][-1]]
            else:
                at[e['at'][-1]] = e['new']
        self.assertEqual(made, self.mark)

    def test_the_source_is_not_changed(self):
        self.assertEqual(exp.source_mark(), self.source)
        self.assertEqual(self.source['name'], 'flags_limitation')

    def test_another_text_of_d114_is_refused(self):
        other = d114.build_atomic_scheme()
        its = next(m for m in other['marks'] if m['name'] == 'flags_limitation')
        for field in (its, its['near_misses'][0]):
            key = 'no' if field is its else 'why_not'
            held = field[key]
            field[key] = held.replace('scope_bounded', 'another_mark')
            with mock.patch.object(d114, 'build_atomic_scheme', lambda: json.loads(json.dumps(other))):
                self.refuses('D-114', exp.mark_text)
            field[key] = held

    def test_the_role_prompt_is_mv127s_arm_m(self):
        held = json.loads(d132.DEFAULT_RECORD.read_text(encoding='utf-8'))['wording_sha256']['arm M']
        self.assertEqual(exp.wording_hashes()['arm M'], held)
        arms = d132.build_arms()
        arms['M']['other'] += ' '
        with mock.patch.object(d132, 'build_arms', lambda: arms):
            self.refuses('wording', exp.wording_hashes)


class RuleCheck(Offline):
    def test_enough_sentences_of_each_kind(self):
        kinds = Counter((x['yes'], x['kind']) for x in exp.CHECK)
        self.assertGreaterEqual(len(exp.CHECK), 12)
        self.assertGreaterEqual(kinds[True, 'plain yes'], 4)
        for kind in ('outside prior work', 'problem already solved', 'neutral error, loss or noise term'):
            self.assertGreaterEqual(kinds[False, kind], 2)
        self.assertEqual({k for k, _ in kinds}, {True, False})
        self.assertEqual(len({x['text'] for x in exp.CHECK}), len(exp.CHECK))

    def test_none_stands_in_a_prompt(self):
        mark = exp.mark_text()
        asked = v3.build_mark_prompt(VIEW, (0, 2), mark) + d132.role_prompt('M', VIEW, (0, 2), d132.build_arms())
        for x in exp.CHECK:
            self.assertNotIn(x['text'], asked)
            self.assertFalse(_grams(x['text'], 5) & _grams(asked, 5), x['text'])

    def test_the_share_right(self):
        right = [int(x['yes']) for x in exp.CHECK]
        self.assertEqual(exp.check_share(right)['share'], 1.0)
        got = exp.check_share([-1, *right[1:]])
        self.assertEqual((got['right'], got['of']), (len(right) - 1, len(right)))
        self.assertEqual(got['wrong_by_kind'], {exp.CHECK[0]['kind']: 1})


# --- the one rule -------------------------------------------------------------------------------------------------

def counts(**change):
    """Every share exactly at its bar: 95 % answered, 95 % answered twice, 90 % the same."""
    return dict(sentences=14000, answered=13300, repeated=400, twice=380, same=342) | change


def figures(**change):
    """Every figure exactly at its bar: kappa 0.60, 35 % of the agreed yes, 1 % of all sentences, 10 documents."""
    return dict(both_yes=400, only_gemma=100, only_qwen=100, both_no=400, beside=140, documents=10, sentences=14000) | change


class Outcome(Offline):
    def decide(self, change=None, repaired=(), figs=None, **more):
        readings = {r: counts() for r in READINGS}
        for r, c in (change or {}).items():
            readings[r] = counts(**c)
        return exp.decide(readings, repaired, figures(**more) if figs is None else figs)

    def test_at_every_bar_the_mark_is_added(self):
        self.assertEqual(self.decide(), dict(status='measured', outcome='added', failed=[], repair=[]))

    def test_the_bars_are_those_of_d162(self):
        self.assertEqual(exp.BARS, dict(answered='0.95', twice='0.95', same='0.90', kappa='0.60', share='0.35',
                                        sentences='0.01', documents=10))

    def test_one_step_below_each_bar_is_not_added_and_names_it(self):
        for name, change in (('kappa', dict(both_yes=400, only_gemma=101)), ('share', dict(both_yes=401, both_no=500)),
                             ('documents', dict(documents=9))):
            got = self.decide(**change)
            self.assertEqual((got['status'], got['outcome'], got['failed']), ('measured', 'not_added', [name]), name)
        got = self.decide({r: dict(sentences=14001) for r in READINGS} | {}, sentences=14001)
        self.assertEqual(got['status'], 'repair')  # 13,300 of 14,001 is under 95 %
        got = self.decide({r: dict(sentences=14001, answered=13301) for r in READINGS}, sentences=14001)
        self.assertEqual((got['outcome'], got['failed']), ('not_added', ['sentences']))
        self.assertEqual(self.decide(beside=139)['failed'], ['share', 'sentences'])

    def test_all_three_conditions_are_needed(self):
        ways = dict(kappa=dict(only_gemma=200), share=dict(both_yes=4000, both_no=4000), documents=dict(documents=3))
        for n in range(1, 4):
            for names in itertools.combinations(ways, n):
                got = self.decide(**{k: v for name in names for k, v in ways[name].items()})
                self.assertEqual(got['outcome'], 'not_added')
                self.assertLessEqual(set(names) - ({'kappa'} if 'share' in names else set()), set(got['failed']))

    def test_unrounded(self):
        # 0.59999... and 0.34999... round to the bar and do not reach it
        big = 10 ** 7
        table = dict(both_yes=4 * big - 1, only_gemma=big + 1, only_qwen=big, both_no=4 * big)
        value = exp.kappa_of(table)
        self.assertLess(value, Fraction(3, 5))
        self.assertEqual(round(float(value), 6), 0.6)
        n = 14 * 10 ** 8
        readings = {r: counts(sentences=n, answered=n) for r in READINGS}
        got = exp.decide(readings, (), dict(table, beside=2 * big, documents=40, sentences=n))
        self.assertEqual(got['failed'], ['kappa'])
        near = 14 * 10 ** 6 - 1  # 0.34999997 of the agreed yes, 0.0099999993 of all sentences
        got = exp.decide(readings, (), dict(both_yes=4 * big, only_gemma=0, only_qwen=0, both_no=4 * big, beside=near, documents=40,
                                            sentences=n))
        self.assertEqual(got['failed'], ['share', 'sentences'])
        self.assertEqual(round(near / (4 * big), 6), 0.35)

    def test_each_reading_below_each_bar_asks_for_one_repair_then_ends(self):
        for r in READINGS:
            for low in (dict(answered=13299), dict(twice=379, same=379), dict(same=341)):
                first = self.decide({r: low})
                self.assertEqual(first, dict(status='repair', outcome=None, failed=first['failed'], repair=[r]))
                self.assertEqual(len(first['failed']), 1)
                self.assertIn(r, first['failed'][0])
                last = self.decide({r: low}, repaired=[r])
                self.assertEqual((last['status'], last['outcome'], last['repair']), ('not_measured', 'not_added', []))

    def test_several_invalid_readings_are_repaired_together_and_only_once(self):
        low = dict(same=0)
        self.assertEqual(self.decide({'mark-qwen': low, 'role-gemma': low})['repair'], ['mark-qwen', 'role-gemma'])
        got = self.decide({'mark-qwen': low}, repaired=['role-gemma'])  # the one repair is used
        self.assertEqual((got['status'], got['outcome']), ('not_measured', 'not_added'))
        self.assertEqual(self.decide(repaired=['role-gemma'])['outcome'], 'added')

    def test_figures_of_an_invalid_reading_are_never_looked_at(self):
        class Closed(dict):
            def __getitem__(self, k):
                raise AssertionError('looked at')
            get = __getitem__
        self.assertEqual(self.decide({'mark-gemma': dict(same=0)}, figs=Closed(x=1))['status'], 'repair')
        self.assertEqual(self.decide({'mark-gemma': dict(same=0)}, ['mark-gemma'], Closed(x=1))['status'], 'not_measured')

    def test_undefined_figures_do_not_hold(self):
        every = dict(only_gemma=0, only_qwen=0)
        self.assertEqual(self.decide(both_yes=1000, both_no=0, beside=350, **every)['failed'], ['kappa'])
        got = self.decide(both_yes=0, both_no=1000, beside=0, documents=0, **every)
        self.assertEqual(got['failed'], ['kappa', 'share', 'sentences', 'documents'])
        self.assertEqual(got['outcome'], 'not_added')
        none = {r: counts(sentences=0, answered=0, repeated=0, twice=0, same=0) for r in READINGS}
        self.assertEqual(exp.decide(none, (), None)['status'], 'repair')

    def test_no_figures_fail_closed(self):
        got = exp.decide({r: counts() for r in READINGS}, (), None)
        self.assertEqual((got['status'], got['outcome'], got['failed']),
                         ('measured', 'not_added', ['kappa', 'share', 'sentences', 'documents']))

    def test_impossible_input_is_refused(self):
        for change in (dict(beside=401), dict(documents=141), dict(both_yes=-1), dict(beside=True), dict(documents=0),
                       dict(both_no=0.5), dict(sentences=13999), dict(both_no=20000), dict(both_yes=None), dict(both_no=12701),
                       dict(beside=1, documents=True)):
            self.refuses('impossible', self.decide, **change)
        for change in (dict(answered=14001), dict(twice=401), dict(same=381), dict(same=-1), dict(answered=1.5), dict(twice=True),
                       dict(same=True)):
            self.refuses('impossible', self.decide, {'role-qwen': change})
        self.refuses('impossible', exp.decide, {r: counts() for r in READINGS[:3]}, (), figures())
        self.refuses('impossible', exp.decide, {r: counts() for r in (*READINGS, 'x')}, (), figures())
        self.refuses('impossible', self.decide, repaired=['check-gemma'])

    def test_every_input_has_exactly_one_end(self):
        seen = Counter()
        rng = np.random.default_rng(3)
        for _ in range(2000):
            readings = {r: counts(same=int(rng.choice([342, 342, 342, 300]))) for r in READINGS}
            both = int(rng.integers(0, 500))
            beside = int(rng.integers(0, both + 1))
            figs = figures(both_yes=both, only_gemma=int(rng.integers(0, 200)), beside=beside,
                           documents=min(beside, int(rng.integers(1, 41))))
            got = exp.decide(readings, ['mark-gemma'] if rng.random() < .5 else [], figs)
            seen[got['status'], got['outcome']] += 1
        self.assertEqual(set(seen), {('repair', None), ('not_measured', 'not_added'), ('measured', 'added'),
                                     ('measured', 'not_added')})

    def test_the_exact_kappa_is_mv127s(self):
        rng = np.random.default_rng(1)
        for _ in range(200):
            a, b, c, d = (int(x) for x in rng.integers(0, 60, 4))
            conf = np.zeros((9, 9))
            conf[1, 1], conf[1, 0], conf[0, 1], conf[0, 0] = a, b, c, d
            theirs = float(d132.kappas(conf)[0]) if a + b + c + d else float('nan')
            mine = exp.kappa_of(dict(both_yes=a, only_gemma=b, only_qwen=c, both_no=d))
            if mine is None:
                self.assertFalse(np.isfinite(theirs))
            else:
                self.assertAlmostEqual(float(mine), theirs, places=12)

    def test_counts_of_a_reading(self):
        got = exp.reading_counts(['yes', 'no', 'unsure', None], [(0, 'yes'), (1, 'yes'), (2, 'no'), (3, 'no'), (1, None)])
        self.assertEqual(got, dict(sentences=4, answered=2, repeated=5, twice=2, same=1))
        self.assertIsNone(exp.shares(got)['same_share'])  # D-143: too few answered twice
        self.assertEqual(exp.shares(counts())['same_share'], 0.9)


# --- the text -----------------------------------------------------------------------------------------------------

def letters(x) -> str:
    return ''.join(chr(97 + int(c)) if c.isdigit() else '' for c in str(x))


def line(doc, s, i) -> str:
    return f'Made up line {letters(doc)} {letters(s)} {letters(i)} about a pump and its valve.'


class FakeWeb:
    """arXiv and Gutenberg in small. Every page is invented; ``closed``, ``gone``, ``short``, ``two`` change some."""

    def __init__(self, closed=(), gone=(), short=(), two=(), wrong_title=(), a_category=6, empty=(), stated=None):
        self.closed, self.gone, self.short, self.two = set(closed), set(gone), set(short), set(two)
        self.empty, self.stated = empty, stated
        self.wrong_title, self.a_category, self.asked = set(wrong_title), a_category, []
        self.titles = {str(i): t for its in exp.BOOKS.values() for i, t in its}

    def papers(self, category):
        if category in self.empty:
            return []
        n = zlib.crc32(category.encode()) % 900 * 10
        return [f'2610.{n + k:05d}' for k in range(self.a_category)]

    def lines(self, doc, s):
        return [line(doc, s, i) for i in range(4 if doc in self.short else 70 if doc in self.two else 40)]

    def get(self, url):
        self.asked.append(url)
        parts = urllib.parse.urlsplit(url)
        if parts.path == '/api/query':
            q = urllib.parse.parse_qs(parts.query)['search_query'][0]
            papers = self.papers(re.match(r'cat:(\S+)', q).group(1))
            entries = ''.join(f'<entry><id>http://arxiv.org/abs/{x}v1</id><title>Invented {x}</title></entry>' for x in papers)
            return (f'<feed xmlns="http://www.w3.org/2005/Atom"><opensearch:totalResults xmlns:opensearch='
                    f'"http://a9.com/-/spec/opensearch/1.1/">{self.stated or len(papers)}</opensearch:totalResults>{entries}</feed>').encode()
        if parts.path.startswith('/abs/'):
            doc = parts.path[5:-2]
            kind = 'by-nc-nd/4.0' if doc in self.closed else 'by/4.0'
            return f'<div class="abs-license"><a href="http://creativecommons.org/licenses/{kind}/">x</a></div>'.encode()
        if parts.path.startswith('/html/'):
            doc = parts.path[6:-2]
            return None if doc in self.gone else ''.join(
                f'<section class="ltx_section"><h2>Part {letters(s)}</h2><p>{" ".join(self.lines(doc, s))}</p></section>'
                for s in ((1, 2) if doc in self.two else (1, 2, 3, 4))).encode()
        doc = re.search(r'/(\d+)/', parts.path).group(1)
        if doc in self.gone:
            return None
        title = 'Nothing at all' if doc in self.wrong_title else self.titles[doc].split(' - ', 1)[1]
        body = '\n\n'.join(f'CHAPTER {n}\n\n' + ' '.join(self.lines(doc, s)) for s, n in enumerate(('I.', 'II.', 'III.', 'IV.'), 1))
        return (f'Title: {title}\n\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\n\n{body}\n\n'
                '*** END OF THE PROJECT GUTENBERG EBOOK X ***\n').encode()


def small(test):
    """Two documents a stratum and 20 sentences each, so that a whole reading takes a moment."""
    for name, value in (('PER_STRATUM', 2), ('PER_DOC', 20)):
        patch = mock.patch.object(exp, name, value)
        patch.start()
        test.addCleanup(patch.stop)


_split = functools.lru_cache(maxsize=None)(lambda text: tuple(ood_segment(text)))


class Choice(Offline):
    def setUp(self):
        super().setUp()
        small(self)
        patch = mock.patch.object(ood, 'segment_sentences', lambda text: list(_split(text)))  # the same pages again and again
        patch.start()
        self.addCleanup(patch.stop)

    def choose(self, ids=(), hashes=(), **kw):
        self.web = FakeWeb(**kw)
        return exp.choose(self.web.get, set(ids), set(hashes))

    def test_the_rule_gives_the_same_documents_again_in_ood01s_strata(self):
        docs, secs, report = self.choose()
        self.assertEqual((docs, secs, report), self.choose())
        self.assertEqual(Counter(d['domain'] for d in docs), {s: 2 for s in ood.DOMAIN_STRATA})
        self.assertEqual({s['doc'] for s in secs}, {d['doc_id'] for d in docs})
        self.assertEqual(sum(report['left_out'].values(), Counter()), Counter())
        self.assertEqual({d['license'] for d in docs}, {'CC BY 4.0', 'Public Domain (Project Gutenberg)'})

    def test_the_order_of_a_reply_does_not_matter_and_the_seed_does(self):
        docs = [d['doc_id'] for d in self.choose()[0]]
        papers = FakeWeb.papers
        with mock.patch.object(FakeWeb, 'papers', lambda s, c: papers(s, c)[::-1]):
            self.assertEqual([d['doc_id'] for d in self.choose()[0]], docs)
        with mock.patch.dict(exp.SEED, choice=1):
            self.assertNotEqual([d['doc_id'] for d in self.choose()[0]], docs)

    def test_a_document_that_fails_is_replaced_by_the_next_and_counted(self):
        first = self.choose()[0]
        paper = next(d for d in first if d['source'] == 'arxiv')
        book = next(d for d in first if d['source'] == 'gutenberg')
        for d in (paper, book):
            key = d['doc_id'].split('__')[1].removeprefix('pg')
            ways = dict(page_missing=dict(gone=[key]), too_little_text=dict(short=[key]), read_before=dict(
                ids=[d['doc_id'].split('__')[1]]))
            ways |= (dict(no_open_licence=dict(closed=[key]), too_few_sections=dict(two=[key])) if d is paper else
                     dict(another_book=dict(wrong_title=[key])))
            for why, kw in ways.items():
                docs, _, report = self.choose(**kw)
                self.assertNotIn(d['doc_id'], [x['doc_id'] for x in docs], why)
                self.assertEqual(len(docs), 16)
                self.assertEqual(report['left_out'][d['domain']], {'too_little_text' if why == 'too_few_sections' else why: 1})
                if why == 'read_before':  # nothing of it is even asked for
                    self.assertFalse([u for u in self.web.asked if f'/{key}v' in u or f'/{key}/' in u])

    def test_a_sentence_read_before_takes_its_section_out_and_too_many_the_document(self):
        doc = next(d for d in self.choose()[0] if d['source'] == 'arxiv')
        key = doc['doc_id'].split('__')[1]
        one = {exp.sentence_hash(line(key, 1, 3).upper())}  # letter case and punctuation do not hide it
        docs, secs, report = self.choose(hashes=one)
        self.assertIn(doc['doc_id'], [d['doc_id'] for d in docs])
        self.assertEqual(len([s for s in secs if s['doc'] == doc['doc_id']]), 3)
        self.assertEqual(report['sections_left_out']['sentence_read_before'], 1)
        two = one | {exp.sentence_hash(line(key, 2, 0))}
        docs, _, report = self.choose(hashes=two)
        self.assertNotIn(doc['doc_id'], [d['doc_id'] for d in docs])
        self.assertEqual(report['left_out'][doc['domain']], {'too_little_text': 1})

    def test_a_section_with_too_long_a_prompt_is_left_out(self):
        with mock.patch.object(d132, 'MAX_PROMPT_BYTES', 10):
            self.refuses('arxiv_cs', self.choose)

    def test_one_paper_in_two_strata_is_taken_once(self):
        with mock.patch.object(FakeWeb, 'papers', lambda s, c: [f'2610.{k:05d}' for k in range(30)]):
            docs = self.choose()[0]
            self.assertEqual([c['key'] for c in exp._papers(self.web.get, 'arxiv_cs')], self.web.papers('x'))  # once each
        self.assertEqual(len({d['doc_id'].split('__')[1] for d in docs}), len(docs))

    def test_too_few_documents_stop_the_fetch(self):
        self.refuses('arxiv_cs', self.choose, a_category=0)

    def test_an_empty_category_gives_nothing_and_a_reply_with_fewer_papers_than_it_states_stops(self):
        docs = self.choose(empty=['q-fin.EC'])[0]
        self.assertEqual(len(docs), 16)
        self.refuses('cs.CL', self.choose, stated=7)
        self.refuses('cs.CL', self.choose, stated=300)
        with mock.patch.object(exp, 'A_CATEGORY', 6):  # no more than we asked for
            self.assertEqual(len(self.choose(stated=300)[0]), 16)

    def test_the_candidate_books_are_new_and_enough(self):
        known = {str(i) for its in d132.GUTENBERG.values() for i, _ in its}
        read = {'34901', '16643', '575', '9662', '4212', '1228', '3300', '815', '5116', '15776'}  # OOD-01's ten
        its = [str(i) for x in exp.BOOKS.values() for i, _ in x]
        self.assertEqual(len(set(its)), len(its))
        self.assertFalse(set(its) & (known | read))
        for x in exp.BOOKS.values():
            self.assertGreaterEqual(len(x), 10)
        self.assertEqual(list(exp.BOOKS), [s for s, m in ood.DOMAIN_STRATA.items() if m['source'] == 'gutenberg'])

    def test_the_query_names_a_closed_month_and_one_category(self):
        self.choose()
        asked = [urllib.parse.parse_qs(urllib.parse.urlsplit(u).query)['search_query'][0] for u in self.web.asked if 'api/query' in u]
        self.assertEqual(asked[0], 'cat:cs.CL AND submittedDate:[202610010000 TO 202610312359]')
        self.assertEqual(len(asked), len({c for m in ood.DOMAIN_STRATA.values() for c in m.get('categories', ())}))


class Reply(io.BytesIO):
    status = 200


class TheWeb(Offline):
    def setUp(self):
        super().setUp()
        self.sent, self.slept = [], []

    def web(self, answer):
        outer = self

        class Opener:
            def open(self, request, timeout=None):
                outer.sent.append(request)
                got = answer(request.full_url)
                if isinstance(got, Exception):
                    raise got
                return Reply(got)
        return exp.Web(self.tmp / 'w', opener=Opener(), sleep=self.slept.append)

    def test_hosts_and_client_name(self):
        self.assertEqual(set(exp.HOSTS), {'arxiv.org', 'export.arxiv.org', 'gutenberg.org', 'www.gutenberg.org'})
        web = self.web(lambda u: b'x')
        for host in exp.HOSTS:
            self.assertEqual(web.get(f'https://{host}/a'), b'x')
        for r in self.sent:
            self.assertEqual(dict(r.header_items()), {'User-agent': 'Mozilla/5.0 (compatible; text-fetch/1.0)'})
        for url in ('https://example.org/a', 'https://arxiv.org.example.org/a', 'http://127.0.0.1:9292/v1/models',
                    'https://localhost/x', 'http://arxiv.org/a',
                    'https://huggingface.co/x', 'ftp://arxiv.org/x', 'https://sub.arxiv.org/a', 'https://arxiv.org:9292/a'):
            self.refuses('host', web.get, url)
        self.assertEqual(len(self.sent), 4)
        self.assertNotEqual(exp.USER_AGENT, ood.USER_AGENT)
        self.assertEqual(exp.USER_AGENT, 'Mozilla/5.0 (compatible; text-fetch/1.0)')  # no project, person or address
        for word in ('embed', 'semantic', 'workbench', '@', 'http'):
            self.assertNotIn(word, exp.USER_AGENT.lower())

    def test_three_seconds_before_every_request_and_none_twice(self):
        web = self.web(lambda u: b'x')
        for u in ('a', 'b', 'a'):
            web.get(f'https://arxiv.org/{u}')
        self.assertEqual(len(self.sent), 2)
        self.assertEqual(self.slept, [exp.PAUSE] * 2)
        self.assertGreaterEqual(exp.PAUSE, 3)
        again = self.web(lambda u: AssertionError('asked again'))
        self.assertEqual(again.get('https://arxiv.org/a'), b'x')  # a stopped fetch goes on from its stored replies

    def test_a_missing_page_is_an_answer_and_a_refusal_stops(self):
        def status(code):
            return lambda u: urllib.error.HTTPError(u, code, 'x', {}, None)
        for code in (404, 410):
            self.assertIsNone(self.web(status(code)).get(f'https://arxiv.org/gone{code}'))
        self.assertIsNone(self.web(lambda u: b'late').get('https://arxiv.org/gone404'))  # stored as missing
        for code in (401, 403, 429, 500, 503):
            self.refuses(f'arxiv.org.*{code}', self.web(status(code)).get, f'https://arxiv.org/{code}')
        for error in (urllib.error.URLError('x'), TimeoutError('x'), ConnectionResetError('x')):
            self.refuses('arxiv.org', self.web(lambda u: error).get, 'https://arxiv.org/error')

    def test_a_redirect_stays_on_the_hosts_and_waits_too(self):
        handler = exp.Follow(self.slept.append)
        request = urllib.request.Request('https://gutenberg.org/a')
        self.assertIsNotNone(handler.redirect_request(request, None, 302, 'x', {}, 'https://www.gutenberg.org/a'))
        self.assertEqual(self.slept, [exp.PAUSE])
        for url in ('https://example.org/a', 'http://127.0.0.1:9292/v1/models', 'http://www.gutenberg.org/a',
                    'https://www.gutenberg.org:9292/a'):
            with self.assertRaises(urllib.error.URLError):
                handler.redirect_request(request, None, 302, 'x', {}, url)


# --- the files in small -------------------------------------------------------------------------------------------

def section(doc, name, n, **more):
    frame = [f'Stored sentence {letters(zlib.crc32(doc.encode()))} {name} {letters(i)} on the old wall.' for i in range(n)]
    cut = max(1, n // 2)
    return {'doc': doc, 'section': name, 'heading': 'Invented', **more, 'paragraphs': [
        {'text': ' '.join(x), 'frame': x} for x in (frame[:cut], frame[cut:]) if x]}


class World:
    """The whole output folder in small, on invented text, in a checkout whose origin/main can be set."""
    _public: dict = {}

    def __init__(self, root: Path, test_half=None, web=None):
        self.root, o = root, root / 'output'
        self.at = exp.At(output=o, out=o / 'moves/mv136-r313', public=o / 'public-mv136', record=root / 'repo/rec/d162.json',
                         decisions=root / 'repo/docs/decisions.md')
        for p in ('repo/docs', 'repo/rec'):
            (root / p).mkdir(parents=True)

        def put(name, rows):
            (o / name).parent.mkdir(parents=True, exist_ok=True)
            (o / name).write_bytes(d132.row_bytes(rows) if name.endswith('l') else json.dumps(rows).encode())
        secs = [section(f'doc{d}', s, 27, area='physics', use='main') for d in range(4) for s in ('s1', 's2')]
        self.table = [{'doc': s['doc'], 'section': s['section'], 'sentence': i} for s in secs for i in [*range(1, 12), *range(14, 24)]]
        put('moves/mv84-r313/sections_compat.jsonl', secs)
        put('moves/mv84-r313/table_compat.jsonl', self.table)
        osecs = [section(f'{x}__{d}', 'sec-1', 29, domain=x, super_domain='x', source=x.split('_')[0])
                 for x, d in (('arxiv_cs', '2612.00001'), ('arxiv_stat', '2612.00002'), ('gutenberg_essays_humanities', 'pg34901'))]
        self.otable = [{'doc': s['doc'], 'section': 'sec-1', 'index': i} for s in osecs for i in range(2, 24)]
        put('public-ood-eval/sections.jsonl', osecs)
        put('public-ood-eval/table_compat.jsonl', self.otable)
        put('public-ood-eval/manifest.json', {'documents': [{'doc_id': s['doc']} for s in osecs]})
        m127 = [section('arxiv_cs__2612.00003', 'sec-1', 9, domain='arxiv_cs', source='arxiv')]
        put('public-mv127/sections.jsonl', m127)
        put('public-mv127/manifest.json', {'documents': [{'doc_id': s['doc']} for s in m127]})
        put('public-ood-topup/topup_dataset.jsonl', osecs[:1])
        put('public-ood-rd04/pairs_manifest.json', {'all_docs': [s['doc'] for s in osecs]})
        for name in ('train', 'dev', 'test'):
            put(f'public/csabstruct/{name}.jsonl', [{'sentences': [f'An abstract of the {name} set speaks here.']}])
        put('public/scifact/corpus.jsonl', [{'doc_id': 4, 'abstract': ['A stored abstract sentence on cells.']}])
        for m in SLICES:
            put(f'moves/{m}-r313/sections.jsonl', [{**section(f'slice{m}', 's', 6), 'stretch': [1, 4]}])
        put('moves/mv40-r313/freeze.json', {'test': {'order': [{'section': [d, 's']} for d in (test_half or TEST_HALF)]}})
        put('moves/mv33-r313/freeze.json', {'sections': [{'key': ['other', 's']}]})
        self.at.decisions.write_text(f'# Decisions\n\n{SCHEME}\n')
        if web is None:
            if not World._public:  # the choice itself is tested apart; here its files are only needed
                exp.fetch(self.at, allow_network=True, web=FakeWeb())
                World._public = {p.name: p.read_bytes() for p in self.at.public.iterdir() if p.is_file()}
            self.at.public.mkdir(parents=True, exist_ok=True)
            for name, data in World._public.items():
                (self.at.public / name).write_bytes(data)

    def frozen(self):
        exp.sample(self.at)
        exp.freeze(self.at)
        return self

    def git(self, *args):
        subprocess.run(['git', '-c', 'user.name=x', '-c', 'user.email=x@example.org', '-c', 'commit.gpgsign=false', *args],
                       cwd=self.root / 'repo', check=True, capture_output=True)

    def merge(self, *lines, record=True):
        """Put the record and a decisions file with these whole lines on origin/main."""
        if not (self.root / 'repo/.git').exists():
            self.git('init', '-q')
        here = self.at.decisions.read_text()
        self.at.decisions.write_text('# Decisions\n\n' + '\n'.join(lines or (SCHEME,)) + '\n')
        held = self.at.record.read_bytes()
        if not record:
            self.at.record.unlink()
        self.git('add', '-A')
        self.git('commit', '-q', '--allow-empty', '-m', 'x')
        self.git('update-ref', 'refs/remotes/origin/main', 'HEAD')
        self.at.record.write_bytes(held)
        self.at.decisions.write_text(here)
        return self


class FakeClient:
    """Answers by ``say(label, sentence, nth reading of this request)``; ``None`` never parses."""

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


def draw(*key) -> float:
    return int(hashlib.sha256(repr(key).encode()).hexdigest()[:12], 16) / 2 ** 48


def steady(who, agree=0.95, yes=0.3, limit=0.4):
    """One fixed answer for a sentence. ``limit``: the share of sentences with the limitation role."""
    def say(label, s, nth):
        own = 'both' if who == 'gemma' or draw(s, 'same', label) < agree else who
        if label == 'mark':
            return 'yes' if draw(s, own, 'mark') < yes else 'no'
        x = draw(s, own, 'role')
        return LIMIT if x < limit else [n for n in NAMES if n != LIMIT][int((x - limit) / (1 - limit) * 8)]
    return say


class Base(Offline):
    def setUp(self):
        super().setUp()
        small(self)

    def world(self, name='w', lines=(), **kw):
        return World(self.tmp / name, **kw).frozen().merge(*lines)

    def read(self, w, say=steady):
        for who in MODEL:
            exp.read(w.at, who, MODEL[who], client=FakeClient(say(who)), pause=0)

    def label(self, w, say=steady, **kw):
        for who in MODEL:
            exp.label(w.at, who, MODEL[who], client=FakeClient(say(who)), pause=0, **kw)


class Text(Base):
    def test_fetch_needs_its_flag_and_runs_once(self):
        w = World(self.tmp / 'w', web='none')
        self.refuses('allow-network', exp.fetch, w.at, web=FakeWeb())
        self.assertFalse(w.at.public.exists())
        exp.fetch(w.at, allow_network=True, web=FakeWeb())
        self.refuses('once', exp.fetch, w.at, allow_network=True, web=FakeWeb())

    def test_the_sample_is_ood01s_stretches_of_the_chosen_documents(self):
        w = World(self.tmp / 'w')
        exp.sample(w.at)
        rows, secs = d132.load_rows(w.at.out / 'sample.jsonl'), d132.load_rows(w.at.public / 'sections.jsonl')
        want = ood.select_eval_stretches(secs, target_per_doc=20, seed=exp.SEED['stretches'])
        self.assertEqual([(r['doc'], r['section'], *r['stretch']) for r in rows],
                         [(s['doc'], s['section'], s['start'], s['end']) for s in want])
        per = Counter()
        for r in rows:
            per[r['doc']] += r['stretch'][1] - r['stretch'][0]
        self.assertEqual(set(per.values()), {20})
        self.assertEqual(len(per), 16)

    def test_every_pool_is_compared_by_id_and_by_hash(self):
        w = World(self.tmp / 'w')
        manifest = json.loads((w.at.public / 'manifest.json').read_text())
        doc = manifest['documents'][0]['doc_id']
        text = json.loads((w.at.public / 'sections.jsonl').read_text().split('\n')[0])['paragraphs'][0]['frame'][2]
        edits = {
            'public-ood-eval/manifest.json': lambda x: x['documents'].append({'doc_id': 'arxiv_stat__' + doc.split('__')[1]}),
            'public-mv127/manifest.json': lambda x: x['documents'].append({'doc_id': doc}),
            'public-ood-rd04/pairs_manifest.json': lambda x: x['all_docs'].append(doc)}
        for name, edit in edits.items():
            path = w.at.output / name
            held = path.read_bytes()
            obj = json.loads(held)
            edit(obj)
            path.write_text(json.dumps(obj))
            self.refuses('read before', exp.sample, w.at)
            path.write_bytes(held)
        para = {'doc': 'arxiv_cs__2612.00001', 'section': 'sec-9', 'paragraphs': [{'text': text, 'frame': [text.upper()]}]}
        rows = {'public-ood-eval/sections.jsonl': para, 'public-mv127/sections.jsonl': para,
                'public-ood-topup/topup_dataset.jsonl': para, 'public/csabstruct/train.jsonl': {'sentences': [text]},
                'public/csabstruct/dev.jsonl': {'sentences': [text]}, 'public/csabstruct/test.jsonl': {'sentences': [text]},
                'public/scifact/corpus.jsonl': {'abstract': [text]},
                **{f'moves/{m}-r313/sections.jsonl': {**para, 'stretch': [0, 1]} for m in SLICES}}
        new = {'doc': doc, 'section': 'sec-9', 'paragraphs': [{'text': 'x', 'frame': ['Only the document is known here.']}]}
        both = [*rows.items(), *((f'public-{n}', new) for n in ('ood-eval/sections.jsonl', 'mv127/sections.jsonl',
                                                                'ood-topup/topup_dataset.jsonl'))]
        for name, row in both:
            path = w.at.output / name
            held = path.read_bytes()
            path.write_bytes(held + json.dumps(row).encode() + b'\n')
            self.refuses('read before', exp.sample, w.at)
            path.write_bytes(held)
        self.assertFalse((w.at.out / 'sample.jsonl').exists())
        self.assertEqual(exp.sample(w.at)['overlap'], dict(documents=0, sentences=0))

    def test_changed_sections_are_refused(self):
        w = World(self.tmp / 'w')
        path = w.at.public / 'sections.jsonl'
        path.write_bytes(path.read_bytes().replace(b'pump', b'pomp', 1))
        self.refuses('manifest', exp.sample, w.at)

    def test_a_manifest_with_other_documents_or_a_short_document_is_refused(self):
        w = World(self.tmp / 'w')
        path = w.at.public / 'manifest.json'
        held = path.read_text()
        for change in (lambda x: x[0].update(doc_id=x[0]['doc_id'] + 'x'), lambda x: x[0].update(domain=x[-1]['domain'])):
            obj = json.loads(held)
            change(obj['documents'])
            path.write_text(json.dumps(obj))
            self.refuses('five a stratum', exp.sample, w.at)
        path.write_text(held)
        with mock.patch.object(exp, 'PER_DOC', 500):
            self.refuses('500 sentences', exp.sample, w.at)


class Jobs(Base):
    def test_mark_and_role_on_the_same_chunks_with_mv127s_tenth(self):
        w = self.world()
        for stage, name in (('mark', 'sample'), ('role', 'sample'), ('discovery', 'discovery'), ('public', 'public')):
            rows = d132.load_rows(w.at.out / f'{name}.jsonl')
            theirs = [(j['stage'], j['unit'], j['row'], *j['chunk']) for j in d132.build_jobs('round1', rows) if j['task'] == 'M']
            jobs = exp.build_jobs(stage, rows)
            self.assertEqual([(j['stage'], j['unit'], j['row'], *j['chunk']) for j in jobs], theirs)
            self.assertEqual({j['task'] for j in jobs}, {'M' if stage == 'role' else MARK})
            self.assertEqual(len({j['job_key'] for j in jobs}), len(jobs))
            units = len({j['unit'] for j in jobs})
            self.assertEqual(sum(j['stage'] == 'again' for j in jobs), -(-units // 10))
            self.assertEqual(jobs, exp.build_jobs(f'{stage}-repair', rows))

    def test_the_check_is_one_sentence_a_request(self):
        jobs = exp.build_jobs('check', exp.check_rows())
        self.assertEqual([(j['row'], j['chunk'], j['task']) for j in jobs], [(k, [0, 1], MARK) for k in range(len(exp.CHECK))])

    def test_the_prompts_are_the_frozen_wording_and_arm_m(self):
        w = self.world()
        client = FakeClient(steady('gemma'))
        exp.read(w.at, 'gemma', MODEL['gemma'], client=client, pause=0)
        want, arms = [], d132.build_arms()
        for stage, name in (('check', 'check'), ('mark', 'sample'), ('role', 'sample')):
            rows = d132.load_rows(w.at.out / f'{name}.jsonl')
            want += [d132.role_prompt('M', rows[j['row']], tuple(j['chunk']), arms) if stage == 'role' else
                     v3.build_mark_prompt(rows[j['row']], tuple(j['chunk']), exp.mark_text()) for j in exp.build_jobs(stage, rows)]
        self.assertEqual([p for _, p in client.calls], want)

    def test_the_label_parts_hold_every_stored_sentence_once(self):
        w = self.world()
        for part, table, place in (('discovery', w.table, 'sentence'), ('public', w.otable, 'index')):
            rows = d132.load_rows(w.at.out / f'{part}.jsonl')
            got = [(r['doc'], r['section'], i) for r in rows for i in range(*r['stretch'])]
            self.assertEqual(got, [(r['doc'], r['section'], r[place]) for r in table])

    def test_a_table_that_does_not_fit_its_sections_is_refused(self):
        rows, secs = [{'doc': 'a', 'section': 's', 'sentence': 0}], [section('a', 's', 2, area='x')]
        two = [{'doc': 'a', 'section': x, 'sentence': i} for x, i in (('s', 0), ('t', 1), ('t', 2), ('t', 4))]
        got = exp.part_rows(two, [*secs, section('a', 't', 5, area='x')], 'sentence')
        self.assertEqual([(r['section'], *r['stretch']) for r in got], [('s', 0, 1), ('t', 1, 3), ('t', 4, 5)])
        self.refuses('twice', exp.part_rows, rows * 2, secs, 'sentence')
        self.refuses('section', exp.part_rows, [{**rows[0], 'section': 't'}], secs, 'sentence')
        for bad in (2, -1):
            self.refuses('outside', exp.part_rows, [{**rows[0], 'sentence': bad}], secs, 'sentence')


# --- the refusals -------------------------------------------------------------------------------------------------

class Gate(Base):
    def go(self, w, f=None, **kw):
        client = FakeClient(steady('gemma'))
        (f or exp.read)(w.at, 'gemma', MODEL['gemma'], client=client, pause=0, **kw)
        return client

    def test_read_needs_the_merged_record_and_the_scheme_line(self):
        w = World(self.tmp / 'w').frozen()
        client = FakeClient(steady('gemma'))
        for f in (exp.read, exp.repair):
            self.refuses('record', f, w.at, 'gemma', MODEL['gemma'], client=client, pause=0)
        w.merge(record=False)
        self.refuses('record', self.go, w)
        for line_ in ('', ' ' + SCHEME, SCHEME + ' ', f'`{SCHEME}`', SCHEME.lower(), SCHEME + '.', 'Scheme-Frozen: wording-M'):
            w.merge(line_)
            self.refuses('Scheme-Frozen', self.go, w)
            self.refuses('Scheme-Frozen', self.go, w, exp.repair)
        w.merge()
        held = w.at.record.read_bytes()
        w.at.record.write_bytes(held + b'\n')
        self.refuses('record', self.go, w)
        w.at.record.write_bytes(held)
        self.assertTrue(self.go(w).calls)
        self.assertEqual(client.calls, [])

    def test_a_line_only_in_this_checkout_is_not_enough(self):
        w = self.world(lines=['nothing'])
        self.assertIn(SCHEME, w.at.decisions.read_text().split('\n'))
        self.refuses('Scheme-Frozen', self.go, w)

    def test_a_local_commit_is_not_enough(self):
        w = self.world(lines=['nothing'])
        w.at.decisions.write_text(f'{SCHEME}\n{ADDED}\n')
        w.git('commit', '-qam', 'only here')
        self.assertEqual(exp.gate(w.at), dict(record_on_main=True, scheme_frozen=False, mark_added=False))

    def test_a_changed_file_stops_the_reading(self):
        w = self.world()
        path = w.at.out / 'sample.jsonl'
        path.write_bytes(path.read_bytes() + b'\n')
        for f in (exp.read, exp.repair):
            self.refuses('sample.jsonl', self.go, w, f)

    def test_label_needs_its_own_line_and_the_scored_result(self):
        w = self.world()
        self.refuses('Mark-Added', self.go, w, exp.label)
        for line_ in (ADDED + 's', ' ' + ADDED, f'`{ADDED}`', ADDED.lower(), 'Mark-Added:'):
            w.merge(SCHEME, line_)
            self.refuses('Mark-Added', self.go, w, exp.label)
            self.refuses('Mark-Added', self.go, w, exp.label, repair=True)
            self.refuses('Mark-Added', exp.label_table, w.at)
        w.merge(SCHEME, ADDED)
        self.refuses('score', self.go, w, exp.label)  # no result says that it was added
        self.read(w, lambda who: steady(who, agree=0.2))
        self.assertEqual(exp.score(w.at, draws=20)['decision']['outcome'], 'not_added')
        self.refuses('score', self.go, w, exp.label)
        self.refuses('score', exp.label_table, w.at)

    def test_label_opens_after_the_line_and_the_result(self):
        w = self.world()
        self.read(w)
        self.assertEqual(exp.score(w.at, draws=20)['decision']['outcome'], 'added')
        self.refuses('Mark-Added', self.go, w, exp.label)
        w.merge(ADDED)
        self.refuses('Scheme-Frozen', self.go, w, exp.label)
        w.merge(SCHEME, ADDED)
        self.assertTrue(self.go(w, exp.label).calls)

    def test_the_line_stands_nowhere_on_a_line_of_its_own(self):
        for p in ('experiments/d162_limitation_mark.py', 'tests/test_d162_limitation_mark.py', 'docs/decisions.md',
                  'docs/discovery/mv136-limitation-mark-r313.md', 'experiments/preregistration/d162_limitation_mark.json'):
            if (REPO / p).exists():
                self.assertNotIn(ADDED, (REPO / p).read_text(encoding='utf-8').split('\n'), p)

    def test_only_the_named_card_and_a_lease(self):
        w = self.world()
        for model in ('gemma-26b', 'c0.gemma-26b', 'c0.qwen3.8-27b-hq'):
            self.refuses('D-142', exp.read, w.at, 'gemma', model, client=FakeClient(steady('gemma')), pause=0)
        with mock.patch.dict(os.environ):
            os.environ.pop('GQ_LEASE_ID', None)
            os.environ.pop('GQ_LEASE', None)
            self.refuses('lease', self.go, w)
        self.go(w)
        path = w.at.out / 'run/mark-gemma.jsonl'
        path.write_text(path.read_text().replace('c2.gemma', 'c0.gemma'))
        self.refuses('D-142', self.go, w)
        self.refuses('D-142', exp.score, w.at)

    def test_a_broken_gate_still_reaches_nobody(self):
        """Every refusal switched off, and the real client: no connection is made and nothing is stored."""
        w = World(self.tmp / 'w').frozen()
        for f, kw in ((exp.read, {}), (exp.label, {})):
            with mock.patch.object(exp, '_open', lambda *a, **k: None), self.assertRaisesRegex(SystemExit, 'gateway gives no reply'):
                f(w.at, 'gemma', MODEL['gemma'], pause=0, **kw)
        self.assertFalse([r for p in (w.at.out / 'run').glob('*') for r in d132.load_journal(p)[0]])

    def test_ready_says_each_condition(self):
        w = self.world()
        self.assertEqual(exp.gate(w.at), dict(record_on_main=True, scheme_frozen=True, mark_added=False))
        w.merge('x', ADDED)
        self.assertEqual(exp.gate(w.at), dict(record_on_main=True, scheme_frozen=False, mark_added=True))


# --- reading, repair, score ---------------------------------------------------------------------------------------

class Reading(Base):
    def test_an_interrupted_reading_goes_on_and_ends_the_same(self):
        whole, w = self.world('a'), self.world('b')
        self.read(whole)
        for who in MODEL:
            with self.assertRaises(KeyboardInterrupt):
                exp.read(w.at, who, MODEL[who], client=FakeClient(steady(who), stop_after=31), pause=0)
            self.refuses('not finished', exp.score, w.at)
            path = sorted((w.at.out / 'run').glob(f'*-{who}.jsonl'), key=lambda p: p.stat().st_mtime)[-1]
            path.write_bytes(path.read_bytes()[:-9])  # a kill cut the last line
            exp.read(w.at, who, MODEL[who], client=FakeClient(steady(who)), pause=0)
            client = FakeClient(steady(who))
            exp.read(w.at, who, MODEL[who], client=client, pause=0)
            self.assertEqual(client.calls, [])
        self.assertEqual(exp.score(whole.at, draws=20), exp.score(w.at, draws=20))

    def test_the_journal_holds_no_text(self):
        w = self.world()
        self.read(w)
        for p in (w.at.out / 'run').glob('*'):
            self.assertNotIn('Made up', p.read_text())

    def test_a_record_that_does_not_fit_is_refused(self):
        w = self.world()
        self.read(w)
        path = w.at.out / 'run/role-qwen.jsonl'
        rows = d132.load_rows(path)
        rows[3]['chunk'] = [0, 1]
        path.write_bytes(d132.row_bytes(rows))
        self.refuses('fit', exp.score, w.at)


def wobble(who, label='mark'):
    """This reader changes every answer of one label when it is asked again."""
    steady_ = steady(who)

    def say(la, s, nth):
        x = steady_(la, s, nth)
        if la == label and nth > 1:
            return {'yes': 'no', 'no': 'yes'}.get(x, 'other' if x != 'other' else LIMIT)
        return x
    return say


class Ends(Base):
    def test_a_reader_that_does_not_repeat_gets_one_repair_of_that_label(self):
        w = self.world()
        self.read(w, lambda who: wobble(who) if who == 'qwen' else steady(who))
        first = exp.score(w.at, draws=20)
        self.assertEqual((first['decision']['status'], first['decision']['repair']), ('repair', ['mark-qwen']))
        self.assertFalse((w.at.out / 'results.json').exists())
        shown = (w.at.out / 'needs-repair.json').read_text()
        for word in ('kappa', 'both_yes', 'beside', 'yes_share'):
            self.assertNotIn(word, shown)
        self.refuses('no score names gemma', exp.repair, w.at, 'gemma', MODEL['gemma'], client=FakeClient(steady('gemma')),
                     pause=0)
        held = (w.at.out / 'run/mark-qwen.jsonl').read_bytes()
        client = FakeClient(steady('qwen'))
        exp.repair(w.at, 'qwen', MODEL['qwen'], client=client, pause=0)
        self.assertEqual(len(client.calls), len(exp.build_jobs('mark', d132.load_rows(w.at.out / 'sample.jsonl'))))
        self.assertEqual((w.at.out / 'run/mark-qwen.jsonl').read_bytes(), held)
        self.refuses('one repair', exp.repair, w.at, 'qwen', MODEL['qwen'], client=client, pause=0)
        last = exp.score(w.at, draws=20)
        self.assertEqual((last['decision']['status'], last['repaired']), ('measured', ['mark-qwen']))
        other = self.world('b')
        self.read(other)
        self.assertEqual(exp.score(other.at, draws=20)['figures'], last['figures'])  # only the new reading counts

    def test_still_invalid_after_the_repair_is_not_measured_and_not_added(self):
        w = self.world()
        bad = {'gemma': wobble('gemma', 'role'), 'qwen': steady('qwen')}
        self.read(w, bad.get)
        self.assertEqual(exp.score(w.at)['decision']['repair'], ['role-gemma'])
        self.refuses('not finished', exp.score, w.at)  # the repair is due first
        exp.repair(w.at, 'gemma', MODEL['gemma'], client=FakeClient(bad['gemma']), pause=0)
        last = exp.score(w.at)
        self.assertEqual((last['decision']['status'], last['decision']['outcome']), ('not_measured', 'not_added'))
        self.assertNotIn('figures', last)
        self.assertNotIn('kappa', json.dumps(last))
        self.refuses('one repair', exp.repair, w.at, 'gemma', MODEL['gemma'], client=FakeClient(bad['gemma']), pause=0)

    def test_too_few_answers_have_the_one_repair_too(self):
        def shy(who):
            return lambda la, s, nth: 'unsure' if la == 'mark' and draw(s, 'shy') < .2 else steady(who)(la, s, nth)
        w = self.world()
        self.read(w, lambda who: shy(who) if who == 'gemma' else steady(who))
        self.assertEqual(exp.score(w.at)['decision']['repair'], ['mark-gemma'])
        exp.repair(w.at, 'gemma', MODEL['gemma'], client=FakeClient(shy('gemma')), pause=0)
        self.assertEqual(exp.score(w.at)['decision']['outcome'], 'not_added')

    def test_no_repair_without_a_score_that_asks_for_it(self):
        w = self.world()
        self.read(w)
        self.refuses('no score names gemma', exp.repair, w.at, 'gemma', MODEL['gemma'], client=FakeClient(steady('gemma')),
                     pause=0)

    def test_score_verifies_the_freeze_first(self):
        w = self.world()
        self.read(w)
        path = w.at.out / 'sample.jsonl'
        path.write_bytes(path.read_bytes() + b'\n')
        self.refuses('sample.jsonl', exp.score, w.at)


class FullScore(Base):
    def odd(self, who):
        """Some unsure, some roles that never parse, readers that differ."""
        base = steady(who, agree=0.93)

        def say(la, s, nth):
            if draw(s, who, la, 'none') < .02:
                return 'unsure' if la == 'mark' else 'no such role'
            return base(la, s, nth)
        return say

    def test_against_a_small_reference_written_from_d162(self):
        w = self.world()
        self.read(w, self.odd)
        got = exp.score(w.at, draws=200)
        self.assertEqual(got['decision']['status'], 'measured')
        its = []
        for r in d132.load_rows(w.at.out / 'sample.jsonl'):
            for s in d132._frames(r)[slice(*r['stretch'])]:
                x = dict(doc=r['doc'], source=r['source'])
                for who in MODEL:
                    say = self.odd(who)
                    m, role = say('mark', s, 1), say('role', s, 1)
                    x[who] = (m if m != 'unsure' else None, role if role in NAMES else None)
                its.append(x)
        names = sorted({x['doc'] for x in its})
        weights = d132.Sample([x['doc'] for x in its], [x['source'] for x in its], {
            'x': (np.zeros(len(its), int),) * 2}).weights(200, exp.SEED['bootstrap'])
        for scope, part in (('all', its), ('arxiv', [x for x in its if x['source'] == 'arxiv']),
                            ('gutenberg', [x for x in its if x['source'] == 'gutenberg'])):
            f = got['figures'][scope]
            both = [x for x in part if x['gemma'][0] and x['qwen'][0]]
            pairs = Counter((x['gemma'][0], x['qwen'][0]) for x in both)
            n = len(both)
            po = (pairs['yes', 'yes'] + pairs['no', 'no']) / n
            ga, qa = (sum(x[w_][0] == 'yes' for x in both) / n for w_ in MODEL)
            pe = ga * qa + (1 - ga) * (1 - qa)
            self.assertAlmostEqual(f['kappa'], (po - pe) / (1 - pe), places=12)
            yes = [x for x in both if x['gemma'][0] == x['qwen'][0] == 'yes']
            beside = [x for x in yes if None not in (x['gemma'][1], x['qwen'][1]) and LIMIT not in (x['gemma'][1], x['qwen'][1])]
            self.assertEqual((f['sentences'], f['answered_by_both'], f['both_yes'], f['beside'], f['documents']),
                             (len(part), n, len(yes), len(beside), len({x['doc'] for x in beside})))
            self.assertAlmostEqual(f['beside_share'], len(beside) / len(yes))
            self.assertAlmostEqual(f['beside_of_all'], len(beside) / len(part))
            agreed = [x['gemma'][1] if x['gemma'][1] == x['qwen'][1] else None for x in yes]
            self.assertEqual(f['agreed_yes_by_role'], {r: agreed.count(r) for r in NAMES})
            self.assertEqual(f['agreed_yes_without_agreed_role'], agreed.count(None))
            self.assertAlmostEqual(f['agreed_yes_with_another_agreed_role'],
                                   sum(a not in (None, LIMIT) for a in agreed) / len(yes))
            for who in MODEL:
                said = [x[who][0] for x in part if x[who][0]]
                self.assertEqual(f['yes'][who], dict(answered=len(said), yes=said.count('yes'), share=said.count('yes') / len(said)))
            self.assertEqual((f['only_gemma'], f['only_qwen'], f['both_no']),
                             (pairs['yes', 'no'], pairs['no', 'yes'], pairs['no', 'no']))
            per = {name: Counter((x['gemma'][0], x['qwen'][0]) for x in both if x['doc'] == name) for name in names}
            drawn = []
            for row in weights:  # whole documents, drawn inside arXiv and inside the books
                t = [sum(k * per[name][p] for k, name in zip(row, names)) for p in itertools.product(('yes', 'no'), repeat=2)]
                n = sum(t)
                pe = ((t[0] + t[1]) * (t[0] + t[2]) + (t[2] + t[3]) * (t[1] + t[3])) / n ** 2
                drawn.append(((t[0] + t[3]) / n - pe) / (1 - pe))
            np.testing.assert_allclose(f['ci95'], np.percentile(drawn, [2.5, 97.5]), rtol=1e-9)
        a = got['figures']['all']
        self.assertEqual(got['decision']['outcome'] == 'added', a['kappa'] >= .6 and a['beside_share'] >= .35
                         and a['beside_of_all'] >= .01 and a['documents'] >= 10)
        self.assertEqual(set(got['rule_check']), set(MODEL))
        self.assertEqual(json.loads((w.at.out / 'results.json').read_text()), got)

    def test_a_sentence_without_a_role_does_not_count_as_beside_the_role(self):
        def say(who):
            def f(la, s, nth):
                if la == 'mark':
                    return 'yes' if draw(s) < .5 else 'no'
                return 'no such role' if who == 'qwen' and draw(s, 'r') < .015 else 'other'
            return f
        w = self.world()
        self.read(w, say)
        f = exp.score(w.at, draws=20)['figures']['all']
        self.assertEqual(f['both_yes'] - f['beside'], f['agreed_yes_a_reader_gave_no_role'])
        self.assertGreater(f['agreed_yes_a_reader_gave_no_role'], 0)

    def test_one_reader_with_the_limitation_role_is_enough_to_take_it_out(self):
        for who in MODEL:
            w = self.world(who)
            self.read(w, lambda me: lambda la, s, nth: (('yes' if draw(s) < .5 else 'no') if la == 'mark' else
                                                        LIMIT if me == who else 'other'))
            got = exp.score(w.at, draws=20)
            self.assertEqual((got['figures']['all']['beside'], got['decision']['outcome']), (0, 'not_added'))

    def test_a_low_end_under_a_half_is_said_in_words(self):
        for agree, low in ((1.0, False), (0.45, True)):
            w = self.world(f'a{agree}')
            self.read(w, lambda who: steady(who, agree=agree))
            got = exp.score(w.at, draws=200)
            self.assertEqual(got['figures']['all']['ci95'][0] < .5, low)
            self.assertEqual('under 0.50' in got['said'], low)

    def test_the_words_change_at_exactly_a_half(self):
        for low, under in ((.4999, True), (.5, False), (.55, False)):
            self.assertEqual('under 0.50' in exp._in_words({'ci95': [low, .9]}), under, low)
        self.assertIn('cannot be computed', exp._in_words({'ci95': None}))

    def test_no_answer_to_the_rule_check_is_wrong_also_where_no_is_right(self):
        checked = {x['text'] for x in exp.CHECK}
        w = self.world()
        self.read(w, lambda who: lambda la, s, nth: 'unsure' if s in checked else steady(who)(la, s, nth))
        got = exp.score(w.at, draws=20)
        self.assertEqual([x['right'] for x in got['rule_check'].values()], [0, 0])

    def test_the_result_holds_no_text_and_no_document(self):
        w = self.world()
        self.read(w)
        exp.score(w.at, draws=20)
        data = (w.at.out / 'results.json').read_text()
        for word in ('Made up', '2610.', '__pg'):
            self.assertNotIn(word, data)


class Labels(Base):
    def ready(self, name='w'):
        w = self.world(name)
        self.read(w)
        exp.score(w.at, draws=20)
        return w.merge(SCHEME, ADDED)

    def test_the_label_files_by_mv84s_rule_and_keys(self):
        w = self.ready()

        odd = {}  # in each part one unsure and one unreadable answer of Gemma's and one unsure of Qwen's, none read twice
        for part in exp.PARTS:
            rows = d132.load_rows(w.at.out / f'{part}.jsonl')
            jobs = exp.build_jobs(part, rows)
            twice = {j['unit'] for j in jobs if j['stage'] == 'again'}
            once = [d132._frames(rows[j['row']])[i] for j in jobs if j['unit'] not in twice for i in range(*j['chunk'])]
            odd |= {('gemma', once[0]): 'unsure', ('gemma', once[5]): 'no such', ('qwen', once[9]): 'unsure'}

        def say(who):
            return lambda la, s, nth: odd.get((who, s)) or steady(who, agree=.8)(la, s, nth)
        self.label(w, say)
        got = exp.label_table(w.at)
        self.assertEqual({p: x['status'] for p, x in got['parts'].items()}, dict(discovery='measured', public='measured'))
        for part, table, place in (('discovery', w.table, 'sentence'), ('public', w.otable, 'index')):
            rows = d132.load_rows(w.at.out / f'label-{part}.jsonl')
            self.assertEqual([(r['doc'], r['section'], r['sentence']) for r in rows],
                             [(r['doc'], r['section'], r[place]) for r in table])
            text = {(r['doc'], r['section'], i): d132._frames(r)[i] for r in d132.load_rows(w.at.out / f'{part}.jsonl')
                    for i in range(*r['stretch'])}
            states = Counter()
            for r in rows:
                a, b = (x if x in ('yes', 'no', 'unsure') else None for x in
                        (say(who)('mark', text[r['doc'], r['section'], r['sentence']], 1) for who in MODEL))
                soft = {('yes', 'yes'): 1.0, ('no', 'no'): 0.0, ('yes', 'no'): 0.5, ('no', 'yes'): 0.5}.get((a, b))
                self.assertEqual(r['marks'], {MARK: {'A': a, 'B': b, 'soft': soft}})
                states['none' if soft is None else 'split' if soft == .5 else 'agreed'] += 1
            self.assertEqual({k: states[k] for k in ('agreed', 'split', 'none')}, got['parts'][part]['targets'])
            self.assertTrue(all(v for v in states.values()) and len(states) == 3)
            never = dict(training='never', counts=False, top_up=[], fold=None)
            for r in rows:
                self.assertEqual({k: r.get(k) for k in never}, never if part == 'public' else dict.fromkeys(never))

    def test_one_repair_for_a_part_then_no_file_for_it(self):
        w = self.ready()

        def bad(who):
            def say(la, s, nth):
                x = steady(who)(la, s, nth)
                return {'yes': 'no', 'no': 'yes'}[x] if who == 'qwen' and nth > 1 and 'arxiv' not in s and s in mine else x
            return say
        mine = {s for r in d132.load_rows(w.at.out / 'public.jsonl') for s in d132._frames(r)}
        self.label(w, bad)
        self.assertEqual(exp.label_table(w.at)['repair'], ['public-qwen'])
        self.assertFalse((w.at.out / 'label-discovery.jsonl').exists())
        self.refuses('no score names gemma', exp.label, w.at, 'gemma', MODEL['gemma'], client=FakeClient(bad('gemma')),
                     pause=0, repair=True)
        exp.label(w.at, 'qwen', MODEL['qwen'], client=FakeClient(bad('qwen')), pause=0, repair=True)
        got = exp.label_table(w.at)
        self.assertEqual({p: x['status'] for p, x in got['parts'].items()}, dict(discovery='measured', public='not_measured'))
        self.assertTrue((w.at.out / 'label-discovery.jsonl').exists())
        self.assertFalse((w.at.out / 'label-public.jsonl').exists())
        self.refuses('one repair', exp.label, w.at, 'qwen', MODEL['qwen'], client=FakeClient(bad('qwen')), pause=0, repair=True)


# --- the freeze ---------------------------------------------------------------------------------------------------

class Freeze(Base):
    def test_two_freezes_are_the_same_and_verify_is_ok(self):
        w = World(self.tmp / 'w').frozen()
        held = w.at.record.read_bytes()
        exp.sample(w.at)
        exp.freeze(w.at)
        self.assertEqual(w.at.record.read_bytes(), held)
        self.assertTrue(exp.verify_freeze(w.at)['ok'])

    def test_a_changed_byte_in_any_pinned_file_refuses(self):
        w = World(self.tmp / 'w').frozen()
        record = json.loads(w.at.record.read_text())
        files = [w.at.out / n for n in record['sha256']] + [w.at.output / n for n in record['inputs_sha256']]
        self.assertEqual({p.name for p in files[:5]} >= {'sample.jsonl', 'check.jsonl', 'discovery.jsonl', 'public.jsonl'}, True)
        self.assertGreaterEqual(len(files), 5 + 2 + 9 + 7 + 4)
        for p in files:
            data = p.read_bytes()
            p.write_bytes(data[:-2] + bytes([data[-2] ^ 1]) + data[-1:])
            self.refuses('refused', exp.verify_freeze, w.at)
            p.write_bytes(data)
        self.assertTrue(exp.verify_freeze(w.at)['ok'])

    def test_a_changed_byte_in_any_code_file_refuses(self):
        w = World(self.tmp / 'w').frozen()
        for name in exp.code_hashes():
            real = Path.read_bytes
            with mock.patch.object(Path, 'read_bytes', lambda p: real(p) + (b' ' if str(p) == str(REPO / name) else b'')):
                self.refuses('differ', exp.verify_freeze, w.at)

    def test_any_changed_field_of_the_record_refuses(self):
        w = World(self.tmp / 'w').frozen()
        held = json.loads(w.at.record.read_text())
        for key in ('bars', 'seeds', 'readers', 'population', 'jobs_a_reader', 'jobs_sha256', 'wording_sha256', 'code_sha256',
                    'sha256', 'inputs_sha256', 'overlap', 'decoding', 'choice', 'bootstrap_draws', 'scheme_line', 'mark_line'):
            w.at.record.write_text(json.dumps({**held, key: {'x': 1}}))
            with self.assertRaises(SystemExit, msg=key):
                exp.verify_freeze(w.at)

    def test_no_freeze_after_a_run(self):
        w = self.world()
        exp.read(w.at, 'gemma', MODEL['gemma'], client=FakeClient(steady('gemma')), pause=0)
        self.refuses('run', exp.freeze, w.at)

    def test_a_document_of_test_half_is_refused_before_its_text_is_opened(self):
        w = World(self.tmp / 'w', test_half=[*TEST_HALF[:-1], 'doc3'])
        exp.sample(w.at)
        opened, load = [], d132.load_rows
        with mock.patch.object(d132, 'load_rows', lambda p: opened.append(Path(p).name) or load(p)):
            self.refuses('test_half', exp.freeze, w.at)
        self.assertNotIn('sections_compat.jsonl', opened)
        self.assertFalse(w.at.record.exists())

    def test_the_record_holds_no_text_and_no_request(self):
        w = World(self.tmp / 'w').frozen()
        data = w.at.record.read_text()
        for word in ('Made up', 'Stored sentence', '2610.'):
            self.assertNotIn(word, data)
        self.assertEqual(json.loads(data)['requests_sent'], 0)


class Pins(Base):
    def test_every_repository_file_that_runs_is_pinned(self):
        ran = set()

        def answer(request, timeout):
            if request.data is None:
                return Reply(json.dumps({'data': [{'id': MODEL['gemma'], 'max_model_len': 32768}]}).encode())
            body = json.loads(request.data)
            who = 'gemma' if 'gemma' in body['model'] else 'qwen'
            got = FakeClient(steady(who)).chat(body['model'], body['messages'][0]['content'], max_tokens=1, timeout=1)
            return Reply(json.dumps({'model': got['model'], 'choices': [{'finish_reason': 'stop', 'message': {
                'content': got['text']}}]}).encode())

        def trace(frame, event, arg):
            if event == 'call' and frame.f_code.co_name != '<module>':
                ran.add(frame.f_code.co_filename)
        w = World(self.tmp / 'w', web='none')
        with mock.patch('urllib.request.OpenerDirector.open', lambda self, request, timeout=None: answer(request, timeout)):
            sys.setprofile(trace)
            try:
                exp.fetch(w.at, allow_network=True, web=FakeWeb())
                w.frozen().merge(SCHEME, ADDED)
                for f in (exp.read, exp.label):
                    for who in MODEL:
                        f(w.at, who, MODEL[who], pause=0)
                    if f is exp.read:
                        exp.score(w.at, draws=5)
                exp.label_table(w.at)
            finally:
                sys.setprofile(None)
        ran = {f for f in repository_files(ran) if not f.startswith('tests/')}
        self.assertLessEqual({'experiments/d162_limitation_mark.py', 'experiments/d132_definition_round.py',
                              'experiments/d116_public_ood_eval.py', 'service/network_guard.py', 'service/segment.py'}, ran)
        self.assertEqual(ran - set(exp.code_hashes()), set())
        self.assertLessEqual(set(d135.code_hashes()), set(exp.code_hashes()))

    def test_importing_opens_no_private_file(self):
        code = ("import sys; seen=[]\n"
                "sys.addaudithook(lambda e,a: seen.append(str(a[0])) if e=='open' else None)\n"
                "import experiments.d162_limitation_mark\n"
                "print(len([p for p in seen if 'embed-write/output' in p]), 'torch' in sys.modules)")
        got = subprocess.run([sys.executable, '-c', code], cwd=REPO, capture_output=True, text=True, check=True,
                             env={**os.environ, 'PYTHONPATH': str(REPO), 'PYTHONDONTWRITEBYTECODE': '1'})
        self.assertEqual(got.stdout.split(), ['0', 'False'])


class Commands(Base):
    def where(self, w):
        return [x for f in exp.At._fields for x in (f'--{f}', str(getattr(w.at, f)))]

    def test_the_command_line(self):
        w = World(self.tmp / 'w')
        shown = io.StringIO()
        with contextlib.redirect_stdout(shown):
            self.refuses('allow-network', exp.main, ['fetch', *self.where(w)])
            self.assertEqual(exp.main(['sample', *self.where(w)]), 0)
            self.assertEqual(exp.main(['freeze', *self.where(w)]), 0)
            self.assertEqual(exp.main(['verify-freeze', *self.where(w)]), 0)
            self.assertEqual(exp.main(['ready', *self.where(w)]), 1)
            w.merge()
            self.assertEqual(exp.main(['ready', *self.where(w)]), 0)
            self.assertEqual(exp.main(['ready', '--label', *self.where(w)]), 1)
            for name in ('read', 'repair', 'label'):
                self.refuses('D-142', exp.main, [name, '--reader', 'qwen', '--model', 'qwen3.8-27b-hq', *self.where(w)]
                             ) if name != 'label' else self.refuses('Mark-Added', exp.main, [
                                 name, '--reader', 'qwen', '--model', MODEL['qwen'], *self.where(w)])
            self.refuses('not finished', exp.main, ['score', *self.where(w)])
            self.refuses('Mark-Added', exp.main, ['label-table', *self.where(w)])

    def test_the_commands_of_steps_2_and_3(self):
        its = exp.step_commands()
        self.assertEqual(list(its), ['ready', 'verify', 'read_gemma', 'read_qwen', 'score', 'repair_gemma', 'repair_qwen',
                                     'score_after_repair', 'ready_label', 'label_gemma', 'label_qwen', 'label_table',
                                     'label_repair_gemma', 'label_repair_qwen', 'label_table_after_repair',
                                     'unload_gemma', 'unload_qwen'])
        for name, text in its.items():
            if not name.startswith('ready'):
                self.assertEqual(text.count(' -c llm=') + text.count(' -c cpu:'), 1, name)
                self.assertRegex(text, r'-e \d+m -n "embed-write MV-136 ')
            for who, model in MODEL.items():
                if name.endswith(who):
                    self.assertIn(f'-c llm={model} ', text)
            if 'read_' in name or 'repair_' in name and 'score' not in name and 'table' not in name:
                self.assertIn('--model "$GQ_MODEL"', text)
                self.assertIn('OPENBLAS_NUM_THREADS=1', text)
        unload = D089_UNLOAD_BEFORE_D196  # the contract this closed row froze (D-196 changed the live one)
        self.assertEqual(its['unload_gemma'], unload.replace('<model id>', MODEL['gemma']).replace(
            '<row/lane>', 'embed-write MV-136 gemma'))


class Record(unittest.TestCase):
    """The tracked record and document, without any private file."""

    def setUp(self):
        self.record = json.loads(exp.PRODUCTION.record.read_text(encoding='utf-8'))
        self.document = DOCUMENT.read_text(encoding='utf-8')

    def test_the_numbers_of_the_packet(self):
        n = self.record['population']
        self.assertEqual((n['sample']['documents'], n['sample']['sentences']), (40, 3360))
        self.assertEqual(n['sample']['by_source']['arxiv']['documents'], 30)
        self.assertEqual((n['discovery']['sentences'], n['public']['sentences']), (6037, 3360))
        self.assertEqual(self.record['overlap'], dict(documents=0, sentences=0))
        self.assertEqual((self.record['requests_sent'], self.record['step2_run']), (0, False))
        self.assertEqual(self.record['isolation']['test_half_docs_overlap'], 0)

    def test_the_code_and_the_rules_are_the_frozen_ones(self):
        self.assertEqual(self.record['code_sha256'], exp.code_hashes())
        self.assertEqual(self.record['wording_sha256'], exp.wording_hashes())
        self.assertEqual((self.record['bars'], self.record['readers']), (exp.BARS, MODEL))
        self.assertEqual(self.record['step_commands'], exp.step_commands(self.record['estimated_minutes']))

    def test_the_document_gives_the_commands_the_hash_and_the_wording(self):
        self.assertIn(d132._sha(exp.PRODUCTION.record.read_bytes()), self.document)
        for text in self.record['step_commands'].values():
            self.assertIn(text, self.document)
        self.assertIn(v3.build_mark_prompt(VIEW, (0, 2), exp.mark_text()), self.document)
        for e in exp.EDITS:
            self.assertIn(e['why'], self.document)


if __name__ == '__main__':
    unittest.main()
