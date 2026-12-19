"""Offline tests for experiments.d132_definition_round (MV-127 Step 1). Invented text only; no request leaves a test."""
from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import urllib.error

import numpy as np

from experiments import d112_v3_scheme as v3
from experiments import d114_atomic_scheme as d114
from experiments import d132_definition_round as exp

ROLES = [r['name'] for r in v3.build_v3_scheme()['roles']]
PROPOSE, LIMIT, COMPARE, DEFINE, METHOD, FINDING, EXPLAIN, BACKGROUND = ROLES
VIEW = {'doc': 'd', 'section': 's', 'heading': 'Invented', 'paragraphs': [
    {'text': 'The valve opened. It closed later.', 'frame': ['The valve opened.', 'It closed later.']}]}


def _grams(text, n=6):
    return set(d114._word_ngrams(text, n))


class Wording(unittest.TestCase):
    def setUp(self):
        self.arms = exp.build_arms()

    def test_three_arms_same_eight_names_in_order(self):
        self.assertEqual(list(self.arms), ['P', 'M', 'C'])
        for arm in self.arms.values():
            self.assertEqual([r['name'] for r in arm['roles']], ROLES)

    def test_p_prompt_is_v3_byte_for_byte(self):
        want = v3.build_role_prompt(VIEW, (0, 2), v3.build_v3_scheme())
        self.assertEqual(exp.role_prompt('P', VIEW, (0, 2), self.arms), want)

    def test_m_only_deletes_the_clauses_and_adds_three_rules(self):
        p, m = copy.deepcopy(self.arms['P']), copy.deepcopy(self.arms['M'])
        added = []
        for rp, rm in zip(p['roles'], m['roles']):
            extra = [b for b in rm['contrastive_boundaries'] if b not in rp['contrastive_boundaries']]
            added += [(rm['name'], b['against']) for b in extra]
            rm['contrastive_boundaries'] = [b for b in rm['contrastive_boundaries'] if b not in extra]
        self.assertEqual(sorted(added), sorted([(FINDING, BACKGROUND), (METHOD, BACKGROUND), (EXPLAIN, FINDING)]))
        text = json.dumps(p, ensure_ascii=False)
        self.assertEqual(text.count(" (or a cited study's protocol)"), 2)
        self.assertEqual(text.count(' (or cited empirical work)'), 1)
        text = text.replace(" (or a cited study's protocol)", '').replace(' (or cited empirical work)', '')
        self.assertEqual(json.loads(text), m)

    def test_contradicting_clauses_are_gone_from_m_and_c(self):
        for arm in 'MC':
            prompt = exp.role_prompt(arm, VIEW, (0, 2), self.arms)
            self.assertNotIn('cited empirical work', prompt)
            self.assertNotIn("cited study's protocol", prompt)

    def test_c_holds_its_three_rules_and_none_of_the_old_blocks(self):
        prompt = exp.role_prompt('C', VIEW, (0, 2), self.arms)
        self.assertIn(exp.HOW_TO_LABEL, prompt)
        for block in (v3.OWN_WORK_RULE, v3.LIMITATION_PRIORITY_RULE, v3.BACKGROUND_EXCLUSION_AND_CAUSAL_LINK_RULE):
            self.assertNotIn(block, prompt)
        self.assertIn('2. SENTENCE: It closed later.', prompt)

    def test_every_rule_names_a_known_role(self):
        for arm in self.arms.values():
            for r in arm['roles']:
                for b in r['contrastive_boundaries']:
                    self.assertIn(b['against'], [*ROLES, 'other', 'roles 1-7'])

    def test_corrections_are_listed_with_reasons_and_stand_in_c(self):
        self.assertGreaterEqual(len(exp.CORRECTIONS), 1)
        prompt = ' '.join(exp.role_prompt('C', VIEW, (0, 2), self.arms).split())
        for c in exp.CORRECTIONS:
            self.assertTrue(c['reason'] and c['where'])
            self.assertIn(' '.join(c['now'].split()), prompt)

    def test_every_change_of_c_is_listed(self):
        self.assertEqual(len(exp.CORRECTIONS), 17)
        self.assertTrue(any('or how one outcome changed' in c['now'] for c in exp.CORRECTIONS))
        self.assertTrue(any('short' in c['was'] and c['now'] == BACKGROUND for c in exp.CORRECTIONS))

    def test_seven_marks_are_byte_identical_to_v3(self):
        want = [m for m in v3.build_v3_scheme()['marks'] if m['name'] in exp.SEVEN_MARKS]
        self.assertEqual(len(want), 7)
        raw = json.dumps(exp.seven_marks(), ensure_ascii=False).encode()
        self.assertEqual(raw, json.dumps(want, ensure_ascii=False).encode())
        self.assertEqual(hashlib.sha256(raw).hexdigest(), exp.SEVEN_MARKS_SHA256)

    def test_pair_table_has_all_28_pairs_once(self):
        pairs = {frozenset(p['pair']) for p in exp.PAIR_TABLE}
        self.assertEqual(len(exp.PAIR_TABLE), 28)
        self.assertEqual(pairs, {frozenset(x) for x in itertools.combinations(ROLES, 2)})
        self.assertEqual(sum(p['overlap'] for p in exp.PAIR_TABLE), 25)


CITES, SIDES = 'cites_source', 'comparative_or_contrastive'


class MarkCandidates(unittest.TestCase):
    """D-134: a candidate wording N beside the present wording P for two of the seven marks."""

    def setUp(self):
        self.v3 = {m['name']: m for m in v3.build_v3_scheme()['marks']}
        self.two = exp.mark_candidates()

    def test_only_the_two_marks_have_a_candidate_and_five_have_none(self):
        self.assertEqual(list(self.two), [CITES, SIDES])
        self.assertEqual(len(set(exp.SEVEN_MARKS) - set(self.two)), 5)

    def test_p_is_v3_byte_for_byte(self):
        for name, its in self.two.items():
            self.assertEqual(list(its), ['P', 'N'])
            self.assertEqual(v3.build_mark_prompt(VIEW, (0, 2), its['P']),
                             v3.build_mark_prompt(VIEW, (0, 2), self.v3[name]))

    def test_n_adds_to_question_no_text_and_two_near_misses_and_nothing_else(self):
        for name, its in self.two.items():
            p, n = copy.deepcopy(self.v3[name]), copy.deepcopy(its['N'])
            for field in ('test', 'no'):
                self.assertTrue(n[field].startswith(p[field] + ' '), (name, field))
                self.assertGreater(len(n[field]), len(p[field]) + 20)
                n[field] = p[field]
            added = n['near_misses'][len(p['near_misses']):]
            self.assertEqual(n['near_misses'][:len(p['near_misses'])], p['near_misses'])
            self.assertTrue(1 <= len(added) <= 2)
            for x in added:
                self.assertEqual(set(x), {'text', 'why_not'})
                self.assertTrue(x['why_not'].endswith('-> no.'))
            n['near_misses'] = p['near_misses']
            self.assertEqual(n, p)

    def test_the_prompt_of_n_differs_from_p_only_by_added_text(self):
        for its in self.two.values():
            p, n = (v3.build_mark_prompt(VIEW, (0, 2), its[w]).splitlines() for w in 'PN')
            rest = iter(n)
            for line in p:
                self.assertTrue(any(x.startswith(line) for x in rest), line)

    def test_check_sentences_are_half_yes_and_cover_the_named_causes(self):
        causes = {CITES: {'a fact without its source', 'a name that is only the subject'},
                  SIDES: {'"however" without two sides', '"but" or "although" without two sides',
                          'one side is not in the sentence'}}
        self.assertEqual({x['mark'] for x in exp.MARK_CHECK}, set(causes))
        for name, want in causes.items():
            its = [x for x in exp.MARK_CHECK if x['mark'] == name]
            self.assertGreaterEqual(len(its), 12)
            self.assertEqual(sum(x['yes'] for x in its) * 2, len(its))
            self.assertEqual({x['rule'] for x in its if not x['yes']}, want)
            self.assertTrue(all(x['rule'] for x in its))
        texts = [x['text'] for x in (*exp.MARK_CHECK, *exp.RULE_CHECK)]
        self.assertEqual(len(texts), len(set(texts)))

    def test_no_check_sentence_stands_in_a_prompt(self):
        prompts = [v3.build_mark_prompt(VIEW, (0, 2), m) for its in self.two.values() for m in its.values()]
        prompts += [v3.build_mark_prompt(VIEW, (0, 2), m) for m in [*exp.seven_marks(), exp.CERTAINTY_MARK]]
        prompts += [exp.role_prompt(a, VIEW, (0, 2), exp.build_arms()) for a in 'PMC']
        grams = set().union(*map(_grams, prompts))
        for x in exp.MARK_CHECK:
            self.assertTrue(_grams(x['text']), x['text'])  # long enough to compare
            self.assertFalse(_grams(x['text']) & grams, x['text'])

    def test_check_bar_is_85_percent_and_no_answer_is_wrong(self):
        for name in (CITES, SIDES):
            right = [int(x['yes']) for x in exp.MARK_CHECK if x['mark'] == name]
            most = int(len(right) * 0.15)  # the errors the bar allows
            for wrong in (lambda r: 1 - r, lambda r: -1):
                some = [wrong(r) if k < most else r for k, r in enumerate(right)]
                self.assertTrue(exp.mark_check(name, some)['holds'])
                some[most] = wrong(right[most])
                self.assertFalse(exp.mark_check(name, some)['holds'])


def _facts(**change):
    """Every condition of D-134 item 3 exactly at its bar, or just above it where the bar is open."""
    return dict(valid=True, kappa_n=0.60, low_n=0.50, low_difference=0.001, private_difference=0.001,
                public_low_difference=-0.019, agreed_yes_p=100, agreed_yes_n=75, check_gemma=0.85, check_qwen=0.85) | change


class DecideMark(unittest.TestCase):
    def test_n_only_if_every_condition_holds(self):
        self.assertEqual(exp.decide_mark(_facts()), dict(frozen='N', failed=[]))

    def test_each_condition_alone_keeps_p(self):
        for field, value in (('valid', False), ('kappa_n', 0.599999), ('low_n', 0.499999), ('low_difference', 0.0),
                             ('private_difference', 0.0), ('public_low_difference', -0.02), ('agreed_yes_n', 74),
                             ('check_gemma', 0.849), ('check_qwen', 0.849)):
            got = exp.decide_mark(_facts(**{field: value}))
            self.assertEqual(got['frozen'], 'P', field)
            self.assertEqual(len(got['failed']), 1, field)

    def test_a_figure_that_is_missing_or_undefined_keeps_p(self):
        for field in _facts():
            for value in (None, float('nan')):
                self.assertEqual(exp.decide_mark(_facts(**{field: value}))['frozen'], 'P', (field, value))
            left = _facts()
            del left[field]
            self.assertEqual(exp.decide_mark(left)['frozen'], 'P', field)
        self.assertEqual(exp.decide_mark({})['frozen'], 'P')

    def test_no_input_falls_through_and_every_failure_is_named(self):
        good, bad = _facts(), dict(valid=False, kappa_n=0.1, low_n=None, low_difference=-1, private_difference=-1,
                                   public_low_difference=-1, agreed_yes_p=100, agreed_yes_n=0, check_gemma=0, check_qwen=0)
        fields = [f for f in good if f != 'agreed_yes_p']
        for pick in itertools.product((True, False), repeat=len(fields)):
            got = exp.decide_mark({'agreed_yes_p': 100} | {f: (good if ok else bad)[f] for f, ok in zip(fields, pick)})
            self.assertEqual(got['frozen'], 'N' if all(pick) else 'P')
            # an invalid reading names no other condition: that would tell something about the agreement (D-140)
            self.assertEqual(len(got['failed']), pick.count(False) if pick[0] else 1)
            if not pick[0]:
                self.assertEqual(got['failed'], ['the run is valid'])


class RuleCheck(unittest.TestCase):
    def test_nine_edge_cases_and_three_for_each_overlapping_pair(self):
        edge = [x for x in exp.RULE_CHECK if x['kind'] == 'edge']
        self.assertEqual(len(edge), 9)
        advisory = (exp.REPO / 'docs/discovery/d117-carbon-rubric-advisory-r313.md').read_text(encoding='utf-8')
        for x in edge:
            self.assertIn(x['text'], advisory)
        for p in exp.PAIR_TABLE:
            its = [x for x in exp.RULE_CHECK if x['kind'] == 'pair' and set(x['pair']) == set(p['pair'])]
            self.assertEqual(len(its), 3 if p['overlap'] else 0, p['pair'])
            for x in its:
                self.assertIn(x['role'], p['pair'])
                self.assertTrue(x['rule'])
        self.assertEqual(len({x['text'] for x in exp.RULE_CHECK}), 84)

    def test_none_stands_in_a_prompt(self):
        prompts = set()
        for arm in 'PMC':
            prompts |= _grams(exp.role_prompt(arm, VIEW, (0, 2), exp.build_arms()))
        for x in exp.RULE_CHECK:
            self.assertFalse(_grams(x['text']) & prompts, x['text'])

    def test_bar_is_85_percent_for_each_reader_and_no_answer_is_wrong(self):
        right = [ROLES.index(x['role']) + 1 for x in exp.RULE_CHECK]
        wrong = [1 + (r % 8) for r in right]
        ok = exp.rule_check('C', right[:72] + wrong[72:], right)
        self.assertTrue(ok['holds'])
        self.assertFalse(exp.rule_check('C', right[:71] + wrong[71:], right)['holds'])
        self.assertFalse(exp.rule_check('C', right[:71] + [-1] * 13, right)['holds'])

    def test_m_is_judged_on_the_nine_cases_its_own_text_decides(self):
        right = [ROLES.index(x['role']) + 1 for x in exp.RULE_CHECK]
        edge = [x['kind'] == 'edge' for x in exp.RULE_CHECK]
        only_edge = [r if e else -1 for r, e in zip(right, edge)]
        self.assertTrue(exp.rule_check('M', only_edge, only_edge)['holds'])
        self.assertFalse(exp.rule_check('C', only_edge, only_edge)['holds'])


    def test_c_and_c2_must_also_get_85_percent_of_the_nine_cases(self):
        right = [ROLES.index(x['role']) + 1 for x in exp.RULE_CHECK]
        edge = [k for k, x in enumerate(exp.RULE_CHECK) if x['kind'] == 'edge']
        for arm in ('C', 'C2', 'M'):
            for wrong, holds in ((1, True), (2, False), (9, False)):
                some = [-1 if k in edge[:wrong] else r for k, r in enumerate(right)]
                got = exp.rule_check(arm, some, right)
                self.assertEqual(got['holds'], holds, (arm, wrong))
                self.assertEqual((got['nine_cases']['right'], got['nine_cases']['of']), (9 - wrong, 9))
        # the gap of the audit: 75 of 84 is above 85 %, with all nine cases wrong
        self.assertGreaterEqual(exp.rule_check('C', some, right)['share'], 0.85)

    def test_the_nine_case_share_is_reported_for_every_wording(self):
        right = [ROLES.index(x['role']) + 1 for x in exp.RULE_CHECK]
        for arm in ('P', 'M', 'C', 'C2'):
            self.assertEqual(exp.rule_check(arm, right, right)['nine_cases'], {'right': 9, 'of': 9, 'share': 1.0})


class CertaintyList(unittest.TestCase):
    def test_hits(self):
        for s in ('The trial conclusively settled it.', 'Undoubtedly the dam leaked.', 'It is beyond doubt that it fell.',
                  'The logs strongly confirm this.', 'This strongly confirms the leak.', 'Figure 2 clearly shows a drop.',
                  'We have clearly demonstrated the gain.', 'It is, without doubt, the oldest bridge.',
                  'This definitively rules it out.', 'The marks unmistakably, indisputably and irrefutably agree.'):
            self.assertTrue(exp.certainty_hit(s), s)

    def test_bare_must_and_shall_are_never_hits(self):
        for s in ('The leak must have started earlier.', 'Owners must file a report.', 'The valve shall close.',
                  'It must be true.', 'MUST and SHALL are keywords.'):
            self.assertFalse(exp.certainty_hit(s), s)

    def test_other_misses(self):
        for s in ('The crack is clearly visible.', 'The rate fell sharply.', 'A highly effective filter.',
                  'We prove Theorem 1.', 'State the rule clearly.', 'This confirms the leak.'):
            self.assertFalse(exp.certainty_hit(s), s)

    def test_denied_within_three_words_before(self):
        for s in ('This does not conclusively show it.', 'It cannot be definitively settled.',
                  'The case is far from conclusively closed.', "The data don't clearly show a trend."):
            self.assertFalse(exp.certainty_hit(s), s)
        self.assertTrue(exp.certainty_hit('It did not rain, and the gauge then conclusively failed.'))
        self.assertTrue(exp.certainty_hit('It is not clearly shown here, but the second log conclusively settles it.'))

    def test_mark_goes_unless_all_three_conditions_hold(self):
        keep = dict(kappa=0.60, low=0.50, both_yes=30, list_agreement=0.79)
        self.assertEqual(exp.certainty_outcome(**keep), 'trained_mark')
        for change in (dict(kappa=0.59), dict(low=0.49), dict(both_yes=29), dict(list_agreement=0.80),
                       dict(kappa=None), dict(low=float('nan')), dict(list_agreement=None), dict(both_yes=None),
                       dict(both_yes=float('nan')), dict.fromkeys(keep)):
            self.assertEqual(exp.certainty_outcome(**{**keep, **change}), 'word_list', change)


def _sample(a, b, docs=None, source=None):
    n = len(next(iter(a.values())))
    docs = docs or [f'd{i % 4}' for i in range(n)]
    return exp.Sample(docs, source or ['x'] * n, {k: (np.array(a[k]), np.array(b[k])) for k in a})


class Measures(unittest.TestCase):
    def test_kappa_equals_the_house_function(self):
        rng = np.random.default_rng(1)
        conf = rng.integers(0, 30, size=(5, 9, 9)).astype(float)
        overall, roles = exp.kappas(conf)
        for k in range(5):
            self.assertAlmostEqual(overall[k], d114._multiclass_kappa(conf[k]), places=12)
            for r in range(9):
                want = d114._binary_kappa(conf[k][r, r], conf[k][r].sum(), conf[k][:, r].sum(), conf[k].sum())
                self.assertAlmostEqual(roles[k, r], want, places=12)

    def test_only_sentences_answered_by_both_in_every_arm_count(self):
        s = _sample({'P': [1, 2, -1, 4], 'C': [1, 2, 3, 4]}, {'P': [1, 2, 3, 4], 'C': [1, -1, 3, 4]})
        self.assertEqual(s.complete.tolist(), [True, False, False, True])
        self.assertEqual(s.coverage, 0.5)
        self.assertEqual(s.confusion('C').sum(), 2)

    def test_draws_keep_the_number_of_documents_of_each_source(self):
        docs = [f'a{i}' for i in range(6)] + [f'b{i}' for i in range(3)]
        s = _sample({'P': [1] * 9}, {'P': [1] * 9}, docs, ['a'] * 6 + ['b'] * 3)
        w = s.weights(200, 7)
        is_a = np.array([d.startswith('a') for d in s.doc_names])
        self.assertTrue((w[:, is_a].sum(1) == 6).all() and (w[:, ~is_a].sum(1) == 3).all())
        self.assertTrue((w == s.weights(200, 7)).all())

    def test_same_answers_give_a_difference_of_zero(self):
        rng = np.random.default_rng(3)
        a, b = rng.integers(0, 9, 200).tolist(), rng.integers(0, 9, 200).tolist()
        got = exp.measure(_sample({'P': a, 'C': a}, {'P': b, 'C': b}), draws=50, seed=1)
        self.assertEqual(got['difference']['C-P']['overall']['ci95'], [0.0, 0.0])

    def test_states(self):
        for k, lo, want in ((0.60, 0.50, 'pass'), (0.60, 0.49, 'weak'), (0.599, 0.55, 'weak'), (0.50, 0.1, 'weak'),
                            (0.499, 0.49, 'fail'), (None, None, 'fail'), (float('nan'), 0.6, 'fail')):
            self.assertEqual(exp.label_state(k, lo), want)

    def test_largest_pair_and_its_share(self):
        a, b = [8, 8, 8, 4, 6], [4, 4, 6, 4, 6]
        conf = exp.pooled(_sample({'C': a}, {'C': b}), 'C')
        self.assertEqual(exp.largest_pair(conf, BACKGROUND), ([BACKGROUND, DEFINE], 2 / 3))

    def test_merge_by_mapping(self):
        got = exp.merge_roles(np.array([4, 8, -1, 3]), {DEFINE: BACKGROUND, COMPARE: FINDING})
        self.assertEqual(got.tolist(), [8, 8, -1, 6])


class Guards(unittest.TestCase):
    def setUp(self):
        self.base = np.array([0.01, .1, .1, .1, .1, .1, .25, .14, .1])

    def test_no_trip_on_equal_shares(self):
        self.assertEqual(exp.collapse_guard(self.base, self.base, self.base, self.base), [])

    def test_role_below_half_trips_but_background_does_not(self):
        new = self.base.copy()
        new[4] = 0.049
        self.assertIn('half', ' '.join(exp.collapse_guard(self.base, self.base, new, new)))
        new = self.base.copy()
        new[8], new[6] = 0.04, 0.31
        self.assertEqual(exp.collapse_guard(self.base, self.base, new, new), [])

    def test_large_role_other_and_spread_trip(self):
        one = np.array([0, .08, .08, .07, .07, .07, .46, .09, .08])
        self.assertTrue(any('45' in x for x in exp.collapse_guard(self.base, self.base, self.base, one)))
        other = self.base.copy()
        other[0] = 0.06
        self.assertTrue(any('other' in x for x in exp.collapse_guard(self.base, self.base, other, other)))
        flat = np.full(9, 1 / 9)
        self.assertTrue(any('spread' in x for x in exp.collapse_guard(flat, flat, self.base, flat)))

    def test_human_guard(self):
        self.assertFalse(exp.human_trips(-0.03, [-0.06, 0.01]))
        self.assertTrue(exp.human_trips(-0.031, [-0.06, 0.01]))
        self.assertTrue(exp.human_trips(-0.01, [-0.02, -0.001]))
        self.assertTrue(exp.human_trips(None, None))

    def test_human_map(self):
        self.assertEqual(exp.HUMAN_MAP['background'], {BACKGROUND})
        self.assertEqual(exp.HUMAN_MAP['method'], {METHOD})
        self.assertEqual(exp.HUMAN_MAP['result'], {FINDING, COMPARE, EXPLAIN})


def _arm(passed=True, states=None, fell=(), kappa=None, shares=None):
    states = {r: 'pass' for r in ROLES} | (states or {})
    default = {'pass': 0.7, 'weak': 0.55, 'fail': 0.4}
    return dict(passed=passed, states=states, fell=list(fell),
                kappa={r: default[states[r]] for r in ROLES} | (kappa or {}),
                pair={r: ([r, FINDING if r != FINDING else BACKGROUND], (shares or {}).get(r, 0.2)) for r in ROLES})


class Decide(unittest.TestCase):
    def r1(self, c=None, m=None, lo=0.0, valid=True, repair=()):
        if not valid:
            return dict(valid=False, repair=list(repair), causes=['x'])  # an invalid score holds no figure
        return dict(valid=valid, C=c or _arm(), M=m or _arm(), c_minus_m_low=lo)

    def r2(self, passed=True, lo=0.0, new=0.7, old=0.5, valid=True, repair=()):
        if not valid:
            return dict(valid=False, repair=list(repair), causes=['x'])
        return dict(valid=valid, c2_passed=passed, c2_minus_best_low=lo, c2_label_kappa=new, best_label_kappa=old)

    def test_invalid_round_1_asks_for_the_one_repair_or_ends_in_m(self):
        got = exp.decide(self.r1(valid=False, repair=['qwen']))
        self.assertEqual((got['status'], got['frozen'], got['repair']), ('repair_round_1', None, ['qwen']))
        got = exp.decide(self.r1(valid=False))
        self.assertEqual((got['status'], got['frozen'], got['repair']), ('not_measured', 'M', []))
        self.assertEqual(exp.decide(dict(valid=False))['status'], 'not_measured')

    def test_invalid_round_2_asks_for_the_one_repair_or_keeps_the_best_of_round_1(self):
        for one, best in ((self.r1(c=_arm(states={COMPARE: 'fail'})), 'C'), (self.r1(c=_arm(passed=False)), 'M')):
            got = exp.decide(one, self.r2(valid=False, repair=['gemma']))
            self.assertEqual((got['status'], got['frozen'], got['repair']), ('repair_round_2', None, ['gemma']))
            got = exp.decide(one, self.r2(valid=False))
            self.assertEqual((got['status'], got['frozen'], got['repair']), ('not_measured', best, []))
            self.assertEqual(set(got), {'status', 'frozen', 'repair', 'reasons'})  # nothing of round 1's agreement

    def test_a_valid_that_is_no_boolean_and_an_unknown_state_are_refused(self):
        for bad in (None, float('nan'), 1, 0, 'yes', np.True_):
            with self.assertRaisesRegex(SystemExit, 'valid', msg=repr(bad)):
                exp.decide({**self.r1(), 'valid': bad})
            with self.assertRaisesRegex(SystemExit, 'valid', msg=repr(bad)):
                exp.decide(self.r1(c=_arm(passed=False)), {**self.r2(), 'valid': bad})
        with self.assertRaisesRegex(SystemExit, 'valid'):
            exp.decide({})
        for arm in 'CM':
            one = self.r1()
            one[arm]['states'][LIMIT] = 'good'
            with self.assertRaisesRegex(SystemExit, 'state'):
                exp.decide(one)

    def test_validity_names_the_cause_and_gives_one_repair_at_most(self):
        ok, low = {'gemma': 0.9, 'qwen': 0.95}, {'gemma': 0.899, 'qwen': 0.95}
        full = {'sample': 0.95, 'csabstruct': 0.95}
        self.assertEqual(exp.validity(full, ok), dict(valid=True, causes=[], repair=[]))
        got = exp.validity(full, low)
        self.assertEqual((got['valid'], got['repair']), (False, ['gemma']))
        self.assertEqual(exp.validity(full, {'gemma': None, 'qwen': 0.1})['repair'], ['gemma', 'qwen'])
        self.assertEqual(exp.validity(full, low, ['gemma'])['repair'], [])  # once
        for part in full:  # too few answers: no second reading, also when a reader does not repeat
            for repeat in (ok, low):
                got = exp.validity({**full, part: 0.9499}, repeat)
                self.assertEqual((got['valid'], got['repair']), (False, []))
                self.assertTrue(any(part in c for c in got['causes']))

    def test_c_frozen(self):
        got = exp.decide(self.r1())
        self.assertEqual((got['status'], got['frozen']), ('frozen', 'C'))

    def test_m_frozen_when_c_is_worse_than_m(self):
        for lo in (-0.02, -0.1, None, float('nan')):
            got = exp.decide(self.r1(lo=lo))
            self.assertEqual((got['status'], got['frozen']), ('frozen', 'M'), lo)

    def test_each_trigger_of_round_2(self):
        for c, why in ((_arm(passed=False), 'overall'), (_arm(states={COMPARE: 'fail'}), 'fails'),
                       (_arm(fell=[PROPOSE]), 'fell'),
                       (_arm(states={BACKGROUND: 'weak'}, shares={BACKGROUND: 0.25}), 'quarter'),
                       (_arm(states={DEFINE: 'weak'}, shares={DEFINE: 0.3}), 'quarter')):
            got = exp.decide(self.r1(c=c))
            self.assertEqual(got['status'], 'round_2', why)
            self.assertTrue(any(why in x for x in got['reasons']), (why, got['reasons']))

    def test_not_a_trigger(self):
        for c in (_arm(states={BACKGROUND: 'weak'}, shares={BACKGROUND: 0.2499}),
                  _arm(states={METHOD: 'weak'}, shares={METHOD: 0.9})):
            self.assertEqual(exp.decide(self.r1(c=c))['status'], 'frozen')

    def test_round_2_names_the_worst_failed_label_and_what_goes_back_to_m(self):
        c = _arm(states={COMPARE: 'fail', DEFINE: 'fail', BACKGROUND: 'weak'}, kappa={DEFINE: 0.1}, fell=[LIMIT])
        got = exp.decide(self.r1(c=c))
        self.assertEqual((got['named_label'], got['named_pair'], got['revert_to_m']),
                         (DEFINE, [DEFINE, FINDING], [LIMIT]))

    def test_only_a_fallen_role_names_no_pair(self):
        got = exp.decide(self.r1(c=_arm(fell=[PROPOSE])))
        self.assertEqual((got['named_label'], got['named_pair']), (PROPOSE, None))

    def test_round_2_arms(self):
        self.assertEqual(exp.decide(self.r1(c=_arm(states={COMPARE: 'fail'})))['best'], 'C')
        self.assertEqual(exp.decide(self.r1(c=_arm(passed=False)))['best'], 'M')
        self.assertEqual(exp.decide(self.r1(c=_arm(passed=False), m=_arm(passed=False)))['best'], 'M')

    def test_c_passes_worse_than_m_that_fails_starts_round_2_with_c(self):
        got = exp.decide(self.r1(m=_arm(passed=False), lo=-0.05))
        self.assertEqual((got['status'], got['best']), ('round_2', 'C'))

    def test_after_round_2(self):
        fail = self.r1(c=_arm(states={COMPARE: 'fail'}))
        nothing = self.r1(c=_arm(passed=False), m=_arm(passed=False))
        only_m = self.r1(c=_arm(passed=False))
        for r1, r2, want in (
                (fail, self.r2(), 'C2'), (fail, self.r2(passed=False), 'C'), (fail, self.r2(lo=-0.02), 'C'),
                (fail, self.r2(new=0.5, old=0.5), 'C'), (fail, self.r2(new=None), 'C'),
                (only_m, self.r2(), 'C2'), (only_m, self.r2(passed=False), 'M'),
                (nothing, self.r2(), 'C2'), (nothing, self.r2(passed=False), 'M'), (nothing, self.r2(lo=-0.3), 'M')):
            got = exp.decide(r1, r2)
            self.assertEqual((got['status'], got['frozen']), ('frozen', want))

    def test_round_2_without_a_trigger_is_refused(self):
        with self.assertRaises(SystemExit):
            exp.decide(self.r1(), self.r2())

    def test_no_input_falls_through(self):
        arms = [_arm(passed=p, states=s, fell=f, shares=h) for p in (True, False)
                for s in ({}, {DEFINE: 'fail'}, {BACKGROUND: 'weak'}, {METHOD: 'weak'}) for f in ((), (LIMIT,))
                for h in ({}, {BACKGROUND: 0.5})]
        seen = set()
        for c, m, lo, valid in itertools.product(arms, arms[::5], (0.0, -0.05, None), (True, False)):
            r1 = self.r1(c, m, lo, valid)
            one = exp.decide(r1)
            seen.add(one['status'])
            if one['status'] == 'frozen':
                self.assertIn(one['frozen'], ('C', 'M'))
            if one['status'] != 'round_2':
                continue
            self.assertIn(one['named_label'], ROLES)
            for args in itertools.product((True, False), (0.0, -0.02, None), (0.7, 0.5, None), (0.5, None), (True, False)):
                two = exp.decide(r1, self.r2(*args))
                seen.add(two['status'])
                self.assertIn(two['status'], ('frozen', 'not_measured'))
                self.assertIn(two['frozen'], ('C2', one['best']))
        self.assertEqual(seen, {'frozen', 'round_2', 'not_measured'})  # a repair is asked for only by name

    def test_outcome_of_every_label_and_state(self):
        merged = {DEFINE: BACKGROUND, COMPARE: FINDING, EXPLAIN: FINDING}
        for r in ROLES:
            self.assertEqual(exp.label_outcome(r, 'pass'), {'kept': True, 'shown_as_weak': False, 'merged_into': None})
            self.assertEqual(exp.label_outcome(r, 'weak'), {'kept': True, 'shown_as_weak': True, 'merged_into': None})
            got = exp.label_outcome(r, 'fail')
            self.assertEqual(got['merged_into'], merged.get(r))
            self.assertEqual(got['kept'], r not in merged)
        with self.assertRaises(SystemExit):
            exp.label_outcome(DEFINE, 'unknown')


class Amendment(unittest.TestCase):
    ONE = dict(status='round_2', named_label=DEFINE, named_pair=[DEFINE, BACKGROUND], revert_to_m=[LIMIT])

    def change(self, **over):
        arm = exp.build_arms()['C']
        role = next(r for r in arm['roles'] if r['name'] == DEFINE)
        base = dict(role=DEFINE, field='definition', old=role['definition'], new='Says what a term means.')
        return dict(changes=[{**base, **over}], why='test')

    def test_applies_the_change_and_the_return_to_m(self):
        arms = exp.build_arms()
        c2 = exp.apply_amendment(arms, self.ONE, self.change())
        by = {r['name']: r for r in c2['roles']}
        self.assertEqual(by[DEFINE]['definition'], 'Says what a term means.')
        self.assertEqual(by[LIMIT], next(r for r in arms['M']['roles'] if r['name'] == LIMIT))
        self.assertEqual(by[METHOD], next(r for r in arms['C']['roles'] if r['name'] == METHOD))

    def test_refuses_everything_outside_the_named_pair(self):
        for bad in (dict(role=METHOD), dict(field='name'), dict(old='not there'), dict(new=''),
                    dict(field='contrastive_boundaries', against=METHOD, old='x')):
            with self.assertRaises(SystemExit, msg=str(bad)):
                exp.apply_amendment(exp.build_arms(), self.ONE, self.change(**bad))
        with self.assertRaises(SystemExit):
            exp.apply_amendment(exp.build_arms(), {**self.ONE, 'status': 'frozen'}, self.change())


def _public(docs=80):
    """Invented public sections: 60 'arxiv' and 20 'gutenberg' documents over the eight strata."""
    strata = [s for s, m in exp.ood.DOMAIN_STRATA.items() for _ in range(10)]
    out = []
    for d in range(docs):
        src = exp.ood.DOMAIN_STRATA[strata[d]]
        for s in range(3):
            frame = [f'Invented sentence {d} {s} {i} tells of pump number {d * 1000 + s * 100 + i}.' for i in range(30)]
            if s == 0:
                frame[4] = f'Log {d} conclusively settles the matter of pump {d}.'
            out.append({'doc': f'{strata[d]}__{d}', 'section': f'sec-{s}', 'heading': 'H', 'domain': strata[d],
                        'super_domain': src['super_domain'], 'source': src['source'],
                        'paragraphs': [{'paragraph': 0, 'text': ' '.join(frame), 'frame': frame}]})
    return out


class Selection(unittest.TestCase):
    def test_split_is_even_in_every_stratum_and_fixed(self):
        docs = exp.split_documents(_public())
        self.assertEqual([len(docs[1]), len(docs[2])], [40, 40])
        self.assertFalse(docs[1] & docs[2])
        for s in exp.ood.DOMAIN_STRATA:
            self.assertEqual(sum(d.startswith(s + '__') for d in docs[1]), 5)
        self.assertEqual(docs, exp.split_documents(_public()[::-1]))

    def test_split_refuses_another_mix(self):
        with self.assertRaises(SystemExit):
            exp.split_documents(_public()[:-3])

    def test_public_draw_is_60_a_document_and_rounds_do_not_meet(self):
        rows, report = exp.draw_public(_public(), set(), len)
        for k in (1, 2):
            self.assertEqual(sum(r['stretch'][1] - r['stretch'][0] for r in rows[k]), 2400)
        self.assertFalse({r['doc'] for r in rows[1]} & {r['doc'] for r in rows[2]})
        self.assertEqual(report['sections_left_out_repeated_text'], 0)

    def test_a_section_that_repeats_an_earlier_sentence_is_left_out(self):
        secs = _public()
        seen = {exp.text_key(secs[0]['paragraphs'][0]['frame'][3])}
        rows, report = exp.draw_public(secs, seen, len)
        self.assertEqual(report['sections_left_out_repeated_text'], 1)
        self.assertFalse(any((r['doc'], r['section']) == (secs[0]['doc'], secs[0]['section']) for r in rows[1] + rows[2]))

    def test_cues_hold_the_hits_and_leave_round_2_stretches_alone(self):
        secs = _public()
        rows, _ = exp.draw_public(secs, set(), len)
        cues = exp.draw_cues(secs, rows[2], others=50)
        taken = {(r['doc'], r['section'], i) for r in rows[2] for i in range(*r['stretch'])}
        for r in cues:
            i, j = r['stretch']
            self.assertEqual(j, i + 1)
            self.assertNotIn((r['doc'], r['section'], i), taken)
        self.assertEqual(sum(not r['hit'] for r in cues), 50)
        self.assertGreater(sum(r['hit'] for r in cues), 40)

    def test_cues_hold_no_text_of_an_earlier_slice_or_of_round_2(self):
        secs = _public()
        rows, _ = exp.draw_public(secs, set(), len)

        def text(r):
            return exp.text_key([s for p in r['paragraphs'] for s in p['frame']][r['stretch'][0]])
        first = exp.draw_cues(secs, rows[2], others=50)
        seen = {text(r) for r in first[:20]}
        got = {text(r) for r in exp.draw_cues(secs, rows[2], seen=seen, others=50)}
        self.assertFalse(got & seen)
        self.assertFalse(got & exp._texts(rows[2]))

    def test_private_draw_caps_documents_and_gives_a_section_to_one_round(self):
        pool = [((f'doc{d}', f's{k}'), 0, 10) for d in range(3) for k in range(30 if d else 3)]
        got = exp.draw_private(pool)
        for k in (1, 2):
            per = {}
            for key, a, b in got[k]:
                per[key[0]] = per.get(key[0], 0) + b - a
            self.assertTrue(all(v <= 110 for v in per.values()))
            self.assertEqual(per['doc1'], 110)
        self.assertFalse({x[0] for x in got[1]} & {x[0] for x in got[2]})
        self.assertEqual(sum(x[0][0] == 'doc0' for x in got[1] + got[2]), 3)

    def _moves(self, root):
        def put(rel, obj):
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(obj), encoding='utf-8')

        def st(doc, sec):
            return {'section': [doc, sec], 'start': 0, 'end': 5}
        order = [st('a', f's{k}') for k in range(10)] + [st('t33', 's0'), st('m33', 's0')]
        put('mv40-r313/freeze.json', {'discovery': {'order': order, 'drawn': 1},
                                      'test': {'order': [st(f't{k}', 's0') for k in range(29)]}})
        put('mv56-r313/freeze.json', {'discovery': {'order': [st('a', 's1')], 'drawn': 1}})
        put('mv33-r313/freeze.json', {'sections': [{'key': ['m33', 's0']}]})
        put('mv42-r313/freeze.json', {'documents': []})
        put('mv43-r313/freeze.json', {'sections': []})
        for m in ('mv51', 'mv37'):
            put(f'{m}-r313/freeze.json', {'sections': [{'section': ['a', 's2']}]})
        for m in exp.CLOSED_SLICES:
            put(f'{m}/sections.jsonl', {'doc': 'a', 'section': 's3', 'stretch': [0, 5], 'paragraphs': []})
        put('zp01-r313/label.jsonl', {'doc': 'a', 'section': 's4'})
        put('odd-r313/deep/x.json', {'k': [['a', 's5']]})
        return put

    def test_pool_leaves_out_what_any_stored_file_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._moves(root)
            pool, report = exp.private_pool(root)
            self.assertEqual({x[0] for x in pool}, {('a', f's{k}') for k in range(6, 10)} | {('t33', 's0')})
            self.assertEqual(report['named_by_other_files'], {'odd-r313/deep/x.json': 1, 'zp01-r313/label.jsonl': 1})

    def test_test_half_document_is_refused_by_the_existing_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            put = self._moves(root)
            self.assertEqual(exp.check_isolation(root, {'a'})['test_half_docs_overlap'], 0)
            with self.assertRaisesRegex(SystemExit, 'test_half'):
                exp.check_isolation(root, {'a', 't3'})
            with self.assertRaisesRegex(SystemExit, 'mv33'):
                exp.check_isolation(root, {'a', 'm33'})
            put('mv40-r313/freeze.json', {'discovery': {'order': [], 'drawn': 0}, 'test': {'order': []}})
            with self.assertRaisesRegex(SystemExit, '29'):
                exp.check_isolation(root, {'a'})


class Fetch(unittest.TestCase):
    def test_refused_without_the_flag_and_when_done_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(SystemExit, 'allow-network'):
                exp.fetch(Path(tmp), allow_network=False)
            (Path(tmp) / 'manifest.json').write_text('{}')
            with self.assertRaisesRegex(SystemExit, 'once'):
                exp.fetch(Path(tmp), allow_network=True)

    def test_fetcher_changes_a_private_copy_only(self):
        before = (exp.ood.USER_AGENT, exp.ood._query_arxiv_candidates, exp.ood.DOMAIN_STRATA)
        f = exp.fetcher({'2501.00001'})
        self.assertEqual(before, (exp.ood.USER_AGENT, exp.ood._query_arxiv_candidates, exp.ood.DOMAIN_STRATA))
        self.assertNotIn('@', f.USER_AGENT)
        for word in ('semantic', 'workbench', 'embed', 'tuomo', 'kontu'):
            self.assertNotIn(word, f.USER_AGENT.lower())
        self.assertEqual(list(f.DOMAIN_STRATA), list(exp.ood.DOMAIN_STRATA))

    def test_licences_and_used_papers(self):
        f = exp.fetcher({'2501.00001'})
        page = '<div class="abs-license"><a href="https://creativecommons.org/{}">x</a></div>'
        self.assertEqual(f.verify_arxiv_license(page.format('licenses/by/4.0/'))['license'], 'CC BY 4.0')
        self.assertEqual(f.verify_arxiv_license(page.format('licenses/by-sa/4.0/'))['license'], 'CC BY-SA 4.0')
        for bad in ('publicdomain/zero/1.0/', 'licenses/by-nc/4.0/'):
            self.assertIsNone(f.verify_arxiv_license(page.format(bad)))
        feed = ('<feed xmlns="http://www.w3.org/2005/Atom">' + ''.join(
            f'<entry><id>http://arxiv.org/abs/{i}v2</id><title>T</title></entry>' for i in ('2501.00001', '2501.00002'))
            + '</feed>').encode()
        with mock.patch.object(f, '_fetch_url_bytes', return_value=feed):
            got = f._query_arxiv_candidates('cs.CL', policy=None, max_results=30)
        self.assertEqual([c['base_id'] for c in got], ['2501.00002'])

    def test_no_book_of_ood01_and_a_wrong_title_is_skipped(self):
        used = {34901, 16643, 575, 9662, 4212, 1228, 3300, 815, 5116, 15776, 816}
        ids = [i for c in exp.GUTENBERG.values() for i, _ in c]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertFalse(used & set(ids))
        self.assertTrue(exp.title_fits(b'Title: The Prince\r\n\r\nAuthor: X', 'Niccolo Machiavelli - The Prince'))
        self.assertFalse(exp.title_fits(b'Title: Moby Dick\r\n', 'Niccolo Machiavelli - The Prince'))

    def test_a_redirect_to_another_host_is_refused(self):
        h = exp.SameHosts(exp.NetworkPolicy.allow_remote(list(exp.ood.ALLOWED_FETCH_HOSTS)))
        with self.assertRaises(urllib.error.URLError):
            h.redirect_request(mock.Mock(), None, 302, 'x', {}, 'https://example.org/a')


def _asked(prompt):
    """The sentences a prompt asks about."""
    return [line.split('SENTENCE:', 1)[1].strip() for line in prompt.splitlines()
            if 'SENTENCE:' in line and (line.split('.')[0].isdigit() or line.startswith('   SENTENCE:'))]


class FakeClient:
    """Answers every prompt with one role or 'no'. ``bad``: for these sentences the reply never parses. ``silent``: no
    reply at all. ``wobble``: the same role prompt gets another role each time. ``down``: the gateway is gone."""
    def __init__(self, answer=FINDING, *, bad=lambda its: False, silent=lambda its: False, wobble=False, down=False,
                 returned=None):
        self.answer, self.bad, self.silent, self.wobble, self.down = answer, bad, silent, wobble, down
        self.returned, self.calls, self.seen, self.pings = returned, [], {}, 0

    def probe_model(self, alias):
        return {'max_model_len': 32768}

    def chat(self, alias, prompt, *, max_tokens, timeout):
        if prompt == exp.PING:
            self.pings += 1
            if self.down:
                raise d114._TransientError('connection')
            return {'text': 'yes', 'model': None}
        self.calls.append(prompt)
        its = _asked(prompt)
        if self.down or self.silent(its):
            raise d114._TransientError('timeout')
        word = self.answer if 'Inventory' in prompt else 'no'
        if self.wobble and 'Inventory' in prompt:
            self.seen[prompt] = self.seen.get(prompt, 0) + 1
            word = ROLES[self.seen[prompt] % 8]
        text = 'I cannot say.' if self.bad(its) else '\n'.join(f'{i}: {word}' for i in range(1, max(len(its), 1) + 1))
        return {'text': text, 'finish_reason': 'stop', 'cut': False, 'prompt_tokens': 1, 'seconds': 0.0,
                'model': self.returned or ('qwen3.8-27b' if 'qwen' in alias else alias)}


def _rows(docs=12, n=10, source='arxiv'):
    out = []
    for d in range(docs):
        frame = [f'Made up line {d} {i} about a pump.' for i in range(n)]
        out.append({'doc': f'{source}{d}', 'section': 's', 'area': source, 'use': 'main', 'heading': 'H',
                    'paragraphs': [{'text': ' '.join(frame), 'frame': frame}], 'stretch': [0, n], 'source': source})
    return out


class Reading(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        exp.write_rows(self.out / 'round-1.jsonl', _rows())
        env = mock.patch.dict(os.environ, {'GQ_LEASE_ID': 'test-lease'})
        env.start()
        self.addCleanup(env.stop)

    def read(self, client, reader='gemma', model='c0.gemma-26b'):
        return exp.read_stage(self.out, 'round1', reader, model, exp.build_arms(), client=client, pause=0)

    def test_orders_are_balanced_and_both_readers_get_the_same_jobs(self):
        jobs = exp.build_jobs('round1', exp.load_rows(self.out / 'round-1.jsonl'))
        self.assertEqual(jobs, exp.build_jobs('round1', exp.load_rows(self.out / 'round-1.jsonl')))
        orders = {}
        for j in jobs:
            if j['stage'] == 'first' and j['task'] in 'PMC':
                orders.setdefault(j['unit'], []).append(j['task'])
        seen = [tuple(v) for v in orders.values()]
        self.assertEqual({seen.count(o) for o in itertools.permutations('PMC')}, {2})
        again = {j['unit'] for j in jobs if j['stage'] == 'again'}
        self.assertEqual(len(again), 2)  # a tenth of 12, rounded up
        self.assertEqual(sum(j['task'] == 'signposting' for j in jobs), 12)

    def test_marks_are_read_on_the_same_chunks_as_the_roles_with_p_and_n_balanced(self):
        rows = exp.load_rows(self.out / 'round-1.jsonl')
        self.assertEqual(exp.STAGE_FILE['marks'], exp.STAGE_FILE['round1'])
        jobs, roles = exp.build_jobs('marks', rows), exp.build_jobs('round1', rows)
        self.assertEqual(jobs, exp.build_jobs('marks', rows))
        for pas in ('first', 'again'):
            self.assertEqual({(j['unit'], *j['chunk']) for j in jobs if j['stage'] == pas},
                             {(j['unit'], *j['chunk']) for j in roles if j['stage'] == pas})
        for name in (CITES, SIDES):
            orders = {}
            for j in jobs:
                if j['stage'] == 'first' and j['task'].startswith(name):
                    orders.setdefault(j['unit'], []).append(j['task'][-1])
            seen = [tuple(v) for v in orders.values()]
            self.assertEqual((seen.count(('P', 'N')), seen.count(('N', 'P'))), (6, 6))
        self.assertEqual(len(jobs), (12 + 2) * 4)

    def test_a_check_sentence_is_asked_only_for_its_own_mark_in_both_wordings(self):
        jobs = exp.build_jobs('markcheck', exp.mark_rows())
        self.assertEqual(len(jobs), 2 * len(exp.MARK_CHECK))
        for j in jobs:
            self.assertEqual(j['task'][:-2], exp.MARK_CHECK[j['unit']]['mark'])
        for name in (CITES, SIDES):
            first = [a['task'][-1] for a, b in zip(jobs[::2], jobs[1::2]) if a['task'].startswith(name)]
            self.assertEqual(first.count('P'), first.count('N'))

    def test_no_stage_of_round_2_reads_a_mark_candidate(self):
        self.assertEqual([s for s in exp.ROUND_1_STAGES if s.startswith('mark')], ['markcheck', 'marks'])
        rows = exp.load_rows(self.out / 'round-1.jsonl')
        for stage in exp.ROUND_2_STAGES:
            self.assertFalse([j for j in exp.build_jobs(stage, rows) if j['task'][:-2] in (CITES, SIDES)], stage)

    def test_each_mark_job_sends_its_own_wording(self):
        rows = exp.load_rows(self.out / 'round-1.jsonl')
        client = FakeClient()
        exp.read_stage(self.out, 'marks', 'gemma', 'c0.gemma-26b', exp.build_arms(), client=client, pause=0)
        jobs = exp.build_jobs('marks', rows)
        self.assertEqual(len(client.calls), len(jobs))
        for job, prompt in zip(jobs, client.calls):
            name, wording = job['task'].split(':')
            self.assertEqual(prompt, v3.build_mark_prompt(rows[job['row']], tuple(job['chunk']),
                                                          exp.mark_candidates()[name][wording]))

    def labels(self, stage='round1', reader='gemma'):
        return {k: r for k, r in exp.load_journal(self.out / 'run' / f'{stage}-{reader}.jsonl')[0].items()}

    def test_a_request_that_does_not_parse_is_asked_in_two_halves(self):
        client = FakeClient(bad=lambda its: len(its) == 10 and its[0].startswith('Made up line 0 '))
        got = self.read(client)
        hit = [r for r in self.labels().values() if r['row'] == 0]
        self.assertEqual({r['status'] for r in hit}, {'split'})
        self.assertFalse([r for r in hit if None in r['labels']])
        self.assertEqual(got['split'], len(hit))
        self.assertEqual(sum(got['split_by_task'].values()), len(hit))
        self.assertEqual(got['sentences_unanswered'], 0)
        self.assertEqual(len(client.calls), got['jobs'] + len(hit) * (2 + 2))  # two more attempts, then two halves
        whole = [p for p in client.calls if len(_asked(p)) == 10]
        half = [p for p in client.calls if len(_asked(p)) == 5]
        arms, view = exp.build_arms(), exp.load_rows(self.out / 'round-1.jsonl')[0]
        for a in 'PMC':  # the same section and the same wording
            self.assertIn(exp.role_prompt(a, view, (5, 10), arms), half)
            self.assertEqual(whole.count(exp.role_prompt(a, view, (0, 10), arms)) % 3, 0)

    def test_a_half_that_fails_is_asked_sentence_by_sentence_and_only_the_rest_is_unanswered(self):
        client = FakeClient(bad=lambda its: 'Made up line 0 3 about a pump.' in its)
        got = self.read(client)
        hit = [r for r in self.labels().values() if r['row'] == 0]
        for r in hit:
            self.assertEqual([k for k, x in enumerate(r['labels']) if x is None], [3])
            self.assertEqual(r['requests'], 3 + 3 + 4 + 3 + 1)  # whole, first half, its five sentences, second half
        self.assertEqual(got['sentences_unanswered'], len(hit))
        units, _ = exp.load_answers(self.out, ['round1'], 'gemma', exp.load_rows(self.out / 'round-1.jsonl'))
        self.assertEqual(sum(x == -1 for its in units.values() for v in its.values() for x in v),
                         sum(r['stage'] == 'first' for r in hit))
        again = FakeClient()
        self.read(again)
        self.assertEqual(again.calls, [])  # it is final: the same request would fail again

    def test_a_single_sentence_gets_its_three_attempts_and_no_split(self):
        exp.write_rows(self.out / 'markcheck.jsonl', exp.mark_rows())
        target = exp.MARK_CHECK[0]['text']
        client = FakeClient(bad=lambda its: its == [target])
        got = exp.read_stage(self.out, 'markcheck', 'gemma', 'c0.gemma-26b', exp.build_arms(), client=client, pause=0)
        self.assertEqual((got['split'], got['unanswered']), (0, 2))
        self.assertEqual(sum(_asked(p) == [target] for p in client.calls), 6)

    def test_a_dead_gateway_stops_the_reading_and_stores_nothing_for_the_request(self):
        client = FakeClient(down=True)
        with self.assertRaisesRegex(SystemExit, 'again'):
            self.read(client)
        self.assertEqual((len(client.calls), client.pings, self.labels()), (3, 1, {}))
        got = self.read(FakeClient())
        self.assertEqual((got['ok'], got['split']), (got['jobs'], 0))

    def test_a_request_without_reply_while_the_gateway_answers_is_asked_in_parts(self):
        got = self.read(FakeClient(silent=lambda its: len(its) == 10 and its[0].startswith('Made up line 0 ')))
        self.assertGreater(got['split'], 0)
        self.assertEqual(got['sentences_unanswered'], 0)

    def test_the_returned_model_is_the_one_the_gateway_really_names(self):
        self.read(FakeClient())
        exp.read_stage(self.out, 'round1', 'qwen', 'c2.qwen3.8-27b-hq', exp.build_arms(), client=FakeClient(), pause=0)
        for stage, reader, model, wrong in (('marks', 'gemma', 'c0.gemma-26b', 'c2.gemma-26b'),
                                            ('marks', 'qwen', 'c0.qwen3.8-27b-hq', 'c0.qwen3.8-27b-hq'),
                                            ('marks', 'gemma', 'c0.gemma-26b', 'qwen3.8-27b')):
            with self.assertRaisesRegex(SystemExit, 'returned'):
                exp.read_stage(self.out, stage, reader, model, exp.build_arms(), client=FakeClient(returned=wrong), pause=0)
            self.assertEqual(self.labels(stage, reader), {})

    def test_a_reply_without_content_is_no_answer_and_no_wrong_model(self):
        client = FakeClient()
        good, calls = client.chat, []

        def chat(alias, prompt, **k):
            calls.append(prompt)
            return {'text': None, 'model': None, 'seconds': 0.0} if len(calls) == 1 else good(alias, prompt, **k)
        client.chat = chat
        got = self.read(client)
        self.assertEqual((got['ok'], len(calls)), (got['jobs'], got['jobs'] + 1))

    def test_a_line_cut_by_a_kill_is_dropped_and_its_request_asked_again(self):
        self.read(FakeClient())
        journal = self.out / 'run' / 'round1-gemma.jsonl'
        whole, rows = journal.read_bytes(), exp.load_rows(self.out / 'round-1.jsonl')
        want = self.labels()
        for cut in (1, 40):  # only the line end is missing, or half of the line
            journal.write_bytes(whole[:-cut])
            with self.assertRaisesRegex(SystemExit, 'not finished'):
                exp.load_answers(self.out, ['round1'], 'gemma', rows)
            client = FakeClient()
            self.read(client)
            self.assertEqual(len(client.calls), 1)
            for line in journal.read_text().splitlines():
                json.loads(line)
            self.assertEqual({k: r['labels'] for k, r in self.labels().items()}, {k: r['labels'] for k, r in want.items()})

    def test_a_private_or_wrong_model_is_refused(self):
        for model in ('c0.qwen3.8-27b-hq', 'gpt-x', 'c1.gemma-26b', ''):
            with self.assertRaises(SystemExit, msg=model):
                self.read(FakeClient(), model=model)
        with mock.patch.dict(os.environ, clear=True):
            with self.assertRaisesRegex(SystemExit, 'lease'):
                self.read(FakeClient())

    def test_journal_holds_no_text(self):
        self.read(FakeClient())
        self.assertNotIn('Made up line', (self.out / 'run' / 'round1-gemma.jsonl').read_text())


class EndToEnd(unittest.TestCase):
    """Both readers, every stage of round 1 and the score, on invented rows."""

    def build(self, out, qwen=FINDING):
        exp.write_rows(out / 'round-1.jsonl', _rows(8, 20) + _rows(4, 20, 'gutenberg') + _rows(3, 20, 'private'))
        exp.write_rows(out / 'rulecheck.jsonl', exp.rule_rows())
        exp.write_rows(out / 'markcheck.jsonl', exp.mark_rows())
        csab = [{'sentences': ['We did a thing.', 'It worked.'], 'labels': ['method', 'result']}] * 6
        exp.write_rows(out / 'csabstruct.jsonl', exp.human_rows(csab))
        cues = [{**r, 'stretch': [0, 1], 'hit': k % 2 == 0} for k, r in enumerate(_rows(10))]
        exp.write_rows(out / 'cues.jsonl', cues)
        with mock.patch.dict(os.environ, {'GQ_LEASE_ID': 'test-lease'}):
            for reader, model, word in (('gemma', 'c2.gemma-26b', FINDING), ('qwen', 'c0.qwen3.8-27b-hq', qwen)):
                for stage in exp.ROUND_1_STAGES:
                    exp.read_stage(out, stage, reader, model, exp.build_arms(), client=FakeClient(word), pause=0)

    def test_score_round_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.build(out)
            got = exp.score_round(out, 1, draws=20)
            self.assertEqual(got['coverage'], 1.0)
            self.assertEqual(got['self_repeat'], {'gemma': 1.0, 'qwen': 1.0})
            self.assertTrue(any('45' in x for x in got['guards']['C']))
            self.assertEqual(got['decision']['status'], 'round_2')
            self.assertEqual(set(got['by_source']), {'arxiv', 'gutenberg', 'private'})
            self.assertEqual(got['certainty']['outcome'], 'word_list')
            self.assertEqual(set(got['marks']['candidates']), {CITES, SIDES})
            for x in got['marks']['candidates'].values():  # the fake never says yes, so nothing can win
                self.assertEqual(x['decision']['frozen'], 'P')
                self.assertEqual(set(x['scopes']), {'pooled', 'private', 'public'})
            self.assertEqual(got['marks']['stored']['evaluative']['reader_against_reader'],
                             {'MV-67': 0.626, 'MV-78': 0.648, 'OOD-01 (public)': 0.597})
            json.dumps(got, allow_nan=False)
            self.assertEqual(json.dumps(got), json.dumps(exp.score_round(out, 1, draws=20)))

    def test_score_refuses_a_missing_journal(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.build(out)
            (out / 'run' / 'cues-qwen.jsonl').unlink()
            with self.assertRaisesRegex(SystemExit, 'cues-qwen'):
                exp.score_round(out, 1, draws=20)


class Ends(unittest.TestCase):
    """D-140: the frozen commands alone lead from any reading to an end. Every step here goes through ``main``."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = out = Path(tmp.name)
        exp.write_rows(out / 'round-1.jsonl', _rows(8, 20) + _rows(4, 20, 'gutenberg') + _rows(3, 20, 'private'))
        exp.write_rows(out / 'round-2.jsonl', _rows(8, 20, 'arxiv2') + _rows(3, 20, 'private2'))
        exp.write_rows(out / 'rulecheck.jsonl', exp.rule_rows())
        exp.write_rows(out / 'markcheck.jsonl', exp.mark_rows())
        csab = [{'sentences': ['We did a thing.', 'It worked.'], 'labels': ['method', 'result']}] * 6
        exp.write_rows(out / 'csabstruct.jsonl', exp.human_rows(csab))
        exp.write_rows(out / 'cues.jsonl', [{**r, 'stretch': [0, 1], 'hit': k % 2 == 0} for k, r in enumerate(_rows(10))])
        for patch in (mock.patch.dict(os.environ, {'GQ_LEASE_ID': 'test-lease'}), mock.patch.object(exp, 'verify_freeze'),
                      mock.patch.object(exp, 'DRAWS', 20), mock.patch.object(exp.time, 'sleep'),
                      mock.patch.object(os, 'fsync')):  # thousands of small lines
            patch.start()
            self.addCleanup(patch.stop)

    def run_command(self, name, *args, client=None):
        screen = io.StringIO()
        with mock.patch.object(d114, 'LocalClient', return_value=client), contextlib.redirect_stdout(screen):
            exp.main([name, '--out', str(self.out), '--amendment-record', str(self.out / 'amendment-record.json'),
                      *map(str, args)])
        return json.loads(screen.getvalue())

    def read(self, who, number, client, command='read'):
        return self.run_command(command, '--reader', who, '--round', number, '--model', f'c0.{exp.READERS[who]}',
                                client=client)

    def amend(self):
        decision = json.loads((self.out / 'results-round-1.json').read_text())['decision']
        pair = [r for r in decision['named_pair'] or [] if r in ROLES][:1]
        old = {r['name']: r['definition'] for r in exp.build_arms()['C']['roles']}
        amendment = dict(why='test', changes=[dict(role=r, field='definition', old=old[r], new='Invented.') for r in pair])
        (self.out / 'amendment.json').write_text(json.dumps(amendment))
        return self.run_command('amend', '--amendment', self.out / 'amendment.json')

    def follow(self, clients):
        """Do what the commands say until they say it has ended. ``clients``: (round, command, reader) -> fake options."""
        def client(number, command, who):
            return FakeClient(**clients.get((number, command, who), {}))
        steps = []
        for number in (1, 2):
            for who in exp.READERS:
                self.read(who, number, client(number, 'read', who))
            got = self.run_command('score', '--round', number)
            steps.append(got['decision']['status'])
            if steps[-1] == f'repair_round_{number}':
                for who in got['decision']['repair']:
                    self.read(who, number, client(number, 'repair', who), 'repair')
                got = self.run_command('score', '--round', number)
                steps.append(got['decision']['status'])
            if steps[-1] != 'round_2':
                return steps, got
            self.amend()
        self.fail(f'no end: {steps}')

    def check_invalid_file(self, name, screen):
        held = json.loads((self.out / name).read_text())
        self.assertFalse(held['valid'])
        self.assertLessEqual(set(held), {'row', 'round', 'basis', 'valid', 'answered', 'repeated', 'repaired', 'causes',
                                         'decision', 'marks', 'epistemic_certainty'})
        for text in (json.dumps(held), json.dumps(screen)):
            for word in ('kappa', 'ci95', 'guard', 'passed', 'both', 'state', 'matches', 'named_'):
                self.assertNotIn(word, text)
        return held

    BAD_SAMPLE = dict(bad=lambda its: any(x.startswith('Made up line') and x.split()[4] in '01' for x in its))
    BAD_HUMAN = dict(bad=lambda its: 'It worked.' in its)
    WOBBLE = dict(wobble=True)

    def test_round_1_with_too_few_answers_ends_in_m_not_measured(self):
        for options, part in ((self.BAD_SAMPLE, 'sample'), (self.BAD_HUMAN, 'csabstruct'),
                              ({**self.BAD_SAMPLE, 'wobble': True}, 'sample')):
            with self.subTest(part=part, wobble='wobble' in options):
                steps, got = self.follow({(1, 'read', 'qwen'): options})
                self.assertEqual((steps, got['decision']['frozen']), (['not_measured'], 'M'))
                held = self.check_invalid_file('invalid-round-1.json', got)
                self.assertTrue(any(part in c for c in held['causes']))
                self.assertLess(held['answered'][part], 0.95)
                self.assertEqual(held['marks'], {CITES: 'P', SIDES: 'P'})
                self.assertEqual(held['epistemic_certainty'], 'word_list')
                self.assertFalse((self.out / 'results-round-1.json').exists())
                with self.assertRaisesRegex(SystemExit, 'refused'):  # no second reading, and no round 2
                    self.read('qwen', 1, FakeClient(), 'repair')
                (self.out / 'amendment.json').write_text(json.dumps(dict(why='x', changes=[])))
                with self.assertRaisesRegex(SystemExit, 'refused'):
                    self.run_command('amend', '--amendment', self.out / 'amendment.json')
                with self.assertRaisesRegex(SystemExit, 'refused'):
                    self.read('qwen', 2, FakeClient())
            (self.out / 'invalid-round-1.json').unlink()
            for p in (self.out / 'run').iterdir():
                p.unlink()

    def test_a_repair_that_helps_counts_alone_and_the_old_reading_is_kept(self):
        self.read('gemma', 1, FakeClient(wobble=True))
        self.read('qwen', 1, FakeClient())
        old = {p.name: p.read_bytes() for p in (self.out / 'run').iterdir()}
        with self.assertRaisesRegex(SystemExit, 'refused'):  # no score has named it yet
            self.read('gemma', 1, FakeClient(), 'repair')
        got = self.run_command('score', '--round', 1)
        self.assertEqual((got['decision']['status'], got['decision']['repair']), ('repair_round_1', ['gemma']))
        held = self.check_invalid_file('invalid-round-1.json', got)
        self.assertNotIn('marks', held)  # nothing has ended yet
        self.assertLess(held['repeated']['gemma'], 0.9)
        with self.assertRaisesRegex(SystemExit, 'refused'):  # the other reader is not the cause
            self.read('qwen', 1, FakeClient(), 'repair')
        with self.assertRaisesRegex(SystemExit, 'repair'):  # the repair comes before the next score
            self.run_command('score', '--round', 1)
        client = FakeClient()
        self.read('gemma', 1, client, 'repair')
        self.assertFalse([p for p in client.calls if 'Inventory' not in p])  # role requests only
        roles = sum(j['task'] not in exp.MARK_TASKS for s in exp.ROLE_STAGES[1]
                    for j in exp.build_jobs(s, exp.load_rows(self.out / exp.STAGE_FILE[s])))
        self.assertEqual(len(client.calls), roles)  # both passes, all wordings
        for name, data in old.items():
            self.assertEqual((self.out / 'run' / name).read_bytes(), data, name)
        with self.assertRaisesRegex(SystemExit, 'refused'):  # once
            self.read('gemma', 1, FakeClient(), 'repair')
        got = self.run_command('score', '--round', 1)
        self.assertTrue(got['valid'])
        held = json.loads((self.out / 'results-round-1.json').read_text())
        self.assertEqual((held['self_repeat']['gemma'], held['repaired']), (1.0, ['gemma']))
        self.assertEqual(held['pooled']['arms']['C']['roles'][FINDING]['share_gemma'], 1.0)  # only the new answers count
        self.assertTrue((self.out / 'invalid-round-1.json').exists())

    def test_a_repair_cut_by_a_kill_is_finished_and_is_not_a_second_one(self):
        self.read('gemma', 1, FakeClient(wobble=True))
        self.read('qwen', 1, FakeClient())
        self.run_command('score', '--round', 1)
        self.read('gemma', 1, FakeClient(), 'repair')
        for stage, keep in (('round1', -30), ('csabstruct', 0)):  # cut in a line, and killed before the last stage
            path = self.out / 'run' / f'{stage}-gemma-repair.jsonl'
            path.write_bytes(path.read_bytes()[:keep])
        with self.assertRaisesRegex(SystemExit, 'not finished'):
            self.run_command('score', '--round', 1)
        (self.out / 'run' / 'csabstruct-gemma-repair.jsonl').unlink()
        with self.assertRaisesRegex(SystemExit, 'not finished'):
            self.run_command('score', '--round', 1)
        self.read('gemma', 1, FakeClient(), 'repair')
        self.assertTrue(self.run_command('score', '--round', 1)['valid'])

    def test_every_way_to_an_invalid_round_1_ends(self):
        wobble = self.WOBBLE
        for clients, want in (
                ({(1, 'read', 'gemma'): wobble, (1, 'repair', 'gemma'): wobble}, ['repair_round_1', 'not_measured']),
                ({(1, 'read', w): wobble for w in exp.READERS} | {(1, 'repair', 'qwen'): wobble},
                 ['repair_round_1', 'not_measured']),
                ({(1, 'read', 'gemma'): wobble, (1, 'repair', 'gemma'): self.BAD_HUMAN}, ['repair_round_1', 'not_measured'])):
            steps, got = self.follow(clients)
            self.assertEqual((steps, got['decision']['frozen']), (want, 'M'))
            held = self.check_invalid_file('invalid-round-1-after-repair.json', got)
            self.assertEqual((held['marks'], held['epistemic_certainty']), ({CITES: 'P', SIDES: 'P'}, 'word_list'))
            for who in held['repaired']:
                with self.assertRaisesRegex(SystemExit, 'refused'):
                    self.read(who, 1, FakeClient(), 'repair')
            for p in [*(self.out / 'run').iterdir(), *self.out.glob('invalid-*')]:
                p.unlink()

    def round_2(self, clients, want):
        steps, got = self.follow(clients)
        self.assertEqual(steps, ['round_2', *want])
        return got, json.loads((self.out / 'results-round-1.json').read_text())

    def test_round_2_with_too_few_answers_keeps_the_best_of_round_1(self):
        got, first = self.round_2({(2, 'read', 'gemma'): self.BAD_SAMPLE}, ['not_measured'])
        self.assertEqual(got['decision']['frozen'], first['decision']['best'])
        held = self.check_invalid_file('invalid-round-2.json', got)
        self.assertNotIn('marks', held)  # decided in round 1
        self.assertEqual(set(first['labels_if_round_2_is_invalid']), set(ROLES))
        self.assertFalse((self.out / 'results-round-2.json').exists())

    def test_round_2_with_too_few_answers_on_csabstruct_ends(self):
        got, first = self.round_2({(2, 'read', 'qwen'): self.BAD_HUMAN}, ['not_measured'])
        self.assertTrue(any('csabstruct' in c for c in got['causes']))
        self.assertEqual(got['decision']['frozen'], first['decision']['best'])

    def test_round_2_repair_that_helps(self):
        got, _ = self.round_2({(2, 'read', 'gemma'): self.WOBBLE}, ['repair_round_2', 'frozen'])
        self.assertTrue(got['valid'])
        self.assertTrue((self.out / 'results-round-2.json').exists())

    def test_round_2_repair_that_does_not_help(self):
        got, first = self.round_2({(2, c, 'gemma'): self.WOBBLE for c in ('read', 'repair')},
                                  ['repair_round_2', 'not_measured'])
        self.assertEqual(got['decision']['frozen'], first['decision']['best'])
        self.check_invalid_file('invalid-round-2-after-repair.json', got)

    def test_each_round_has_its_own_repair(self):
        clients = {(k, 'read', 'gemma'): self.WOBBLE for k in (1, 2)}
        steps, got = self.follow(clients)
        self.assertEqual(steps, ['repair_round_1', 'round_2', 'repair_round_2', 'frozen'])

    def test_a_score_before_the_reading_is_finished_is_refused(self):
        self.read('gemma', 1, FakeClient())
        with self.assertRaisesRegex(SystemExit, 'round1-qwen'):
            self.run_command('score', '--round', 1)
        self.assertFalse(list(self.out.glob('*round-1*.json')))

    def test_split_requests_and_the_agreement_without_them_are_reported(self):
        def first_ten(its):
            return len(its) == 10 and its[0] == 'Made up line 0 0 about a pump.'
        self.read('gemma', 1, FakeClient(bad=first_ten))
        self.read('qwen', 1, FakeClient())
        self.run_command('score', '--round', 1)
        held = json.loads((self.out / 'results-round-1.json').read_text())
        for task in 'PMC':
            self.assertGreaterEqual(held['split_requests']['round1'][task]['gemma'], 3)  # one chunk in each source
            self.assertEqual(held['split_requests']['round1'][task]['qwen'], 0)
            self.assertEqual(held['without_split_requests']['arms'][task]['sentences'], 300 - 30)
        self.assertEqual(held['pooled']['arms']['C']['sentences'], 300)
        for x in held['marks']['candidates'].values():
            self.assertGreaterEqual(x['split_requests']['N']['gemma'], 3)
            self.assertEqual(x['without_split_requests']['wordings']['N']['sentences'], 300 - 30)

    def test_used_model_also_finds_a_repair(self):
        self.follow({(1, 'read', 'gemma'): self.WOBBLE, (1, 'repair', 'gemma'): self.WOBBLE})
        with contextlib.redirect_stdout(io.StringIO()) as screen:
            exp.main(['used-model', '--reader', 'gemma', '--out', str(self.out)])
        self.assertEqual(screen.getvalue().strip(), 'c0.gemma-26b')


class Background8(unittest.TestCase):
    def test_disagreements_of_p_that_became_agreed_background(self):
        f, b, m = (exp.NAMES.index(x) for x in (FINDING, BACKGROUND, METHOD))
        s = _sample({'P': [f, f, m, b, f, f], 'C': [b, b, b, b, f, b]}, {'P': [m, b, m, b, m, m], 'C': [b, b, b, b, f, -1]})
        self.assertEqual(exp.became_background(s, 'C'), {'disagreed_under_P': 3, 'now_both_background': 2})


class MarkScore(unittest.TestCase):
    """The two candidates from journals with known answers."""

    def score(self, answers, check=lambda job, right: right):
        """``answers(who, wording, sentence number)`` -> 'yes', 'no' or 'unsure' for every sentence of round 1."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rows = _rows(8, 20) + _rows(4, 20, 'gutenberg') + _rows(3, 20, 'private')
            exp.write_rows(out / 'round-1.jsonl', rows)
            exp.write_rows(out / 'markcheck.jsonl', exp.mark_rows())
            for who in exp.READERS:
                for stage, its in (('marks', rows), ('markcheck', exp.mark_rows())):
                    for job in exp.build_jobs(stage, its):
                        span = range(*job['chunk'])
                        labels = ([answers(who, job['task'][-1], 20 * job['row'] + i) for i in span] if stage == 'marks' else
                                  [{1: 'yes', 0: 'no'}[check(job, int(exp.MARK_CHECK[job['row']]['yes']))]])
                        d114._append_jsonl(out / 'run' / f'{stage}-{who}.jsonl',
                                           {**job, 'event': 'job', 'status': 'ok', 'labels': labels})
            return exp.score_marks(out, draws=100, seed=3)

    @staticmethod
    def better(who, wording, i):
        """Every fourth sentence is yes for both; under P Gemma also says yes to every fourth other one."""
        return 'yes' if i % 4 == 0 or (wording == 'P' and who == 'gemma' and i % 4 == 1) else 'no'

    def test_n_wins_when_it_removes_the_one_sided_yes(self):
        got = self.score(self.better)['candidates'][CITES]
        self.assertEqual(got['decision'], dict(frozen='N', failed=[]))
        private, public = got['scopes']['private']['wordings'], got['scopes']['public']['wordings']
        self.assertEqual((private['P']['both'], private['P']['only_gemma'], private['P']['only_qwen']), (15, 15, 0))
        self.assertEqual((public['P']['both'], public['P']['only_gemma'], public['N']['only_gemma']), (60, 60, 0))
        self.assertEqual(got['scopes']['pooled']['wordings']['N']['kappa'], 1.0)
        self.assertEqual(got['reader_against_reader']['kappa'], 1.0)

    def test_p_stays_when_nothing_changes_and_its_weakness_is_stated(self):
        got = self.score(lambda who, wording, i: self.better(who, 'P', i))['candidates'][SIDES]
        self.assertEqual(got['decision']['frozen'], 'P')
        self.assertEqual(got['scopes']['pooled']['difference']['point'], 0.0)
        self.assertEqual(got['reader_against_reader']['state'],
                         exp.label_state(got['reader_against_reader']['kappa'], got['reader_against_reader']['ci95'][0]))

    def test_the_check_under_n_decides_and_the_check_under_p_is_only_reported(self):
        for wording, want in (('N', 'P'), ('P', 'N')):
            got = self.score(self.better, lambda job, right: 0 if job['task'][-1] == wording else right)
            for x in got['candidates'].values():
                self.assertEqual(x['decision']['frozen'], want)
                self.assertFalse(x['check'][wording]['gemma']['holds'])

    def test_too_few_answers_keep_p(self):
        got = self.score(lambda who, w, i: 'unsure' if w == 'N' and i % 15 == 2 else self.better(who, w, i))
        got = got['candidates'][CITES]
        self.assertLess(got['coverage'], 0.95)
        self.assertEqual(got['decision'], dict(frozen='P', failed=['the run is valid']))
        self.assertEqual(set(got), {'decision', 'measured', 'coverage', 'self_repeat'})  # no figure of an invalid reading
        self.assertFalse(got['measured'])

    def test_one_mark_does_not_decide_for_the_other(self):
        check = (lambda job, right: 0 if job['task'] == f'{CITES}:N' else right)
        got = self.score(self.better, check)['candidates']
        self.assertEqual((got[CITES]['decision']['frozen'], got[SIDES]['decision']['frozen']), ('P', 'N'))


class Freeze(unittest.TestCase):
    def test_the_sample_is_the_one_of_the_earlier_freezes(self):
        held = json.loads(exp.DEFAULT_RECORD.read_text(encoding='utf-8'))
        self.assertEqual(set(exp.HELD_SHA256), {'arms.json', 'rulecheck.jsonl', 'round-1.jsonl', 'round-2.jsonl',
                                               'csabstruct.jsonl', 'cues.jsonl', 'marks.json', 'markcheck.jsonl'})
        self.assertEqual(held['sha256'], exp.HELD_SHA256)
        for name, now in (('arms.json', exp.arms_bytes()), ('marks.json', exp.marks_bytes()),
                          ('rulecheck.jsonl', exp.row_bytes(exp.rule_rows())),
                          ('markcheck.jsonl', exp.row_bytes(exp.mark_rows()))):
            self.assertEqual(exp._sha(now), exp.HELD_SHA256[name], name)
        self.assertEqual(held['amendment'], 'D-134, D-140')
        self.assertEqual(held['jobs_a_reader']['marks'], {'mark': 1844})

    def test_write_once_then_identical_then_refuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'x.json'
            first = exp.put(p, b'abc')
            self.assertEqual(first, exp.put(p, b'abc'))
            with self.assertRaisesRegex(SystemExit, 'differs'):
                exp.put(p, b'abd')

    def test_verify_recomputes_hashes_and_refuses_a_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, record = Path(tmp) / 'out', Path(tmp) / 'record.json'
            files = {'rulecheck.jsonl': exp.put(out / 'rulecheck.jsonl', exp.row_bytes(exp.rule_rows())),
                     'arms.json': exp.put(out / 'arms.json', exp.arms_bytes()),
                     'marks.json': exp.put(out / 'marks.json', exp.marks_bytes())}
            record.write_text(json.dumps({'sha256': files, 'public_sha256': {}, 'code_sha256': exp.code_hashes(),
                                          'wording_sha256': exp.wording_hashes()}))
            self.assertTrue(exp.check_hashes(out, record)['ok'])
            (out / 'arms.json').write_bytes(exp.arms_bytes() + b' ')
            with self.assertRaisesRegex(SystemExit, 'arms.json'):
                exp.check_hashes(out, record)

    def test_commands_hold_a_lease_and_no_fixed_card_for_a_read(self):
        cmds = exp.step2_commands()
        for name, cmd in cmds.items():
            self.assertIn('/work/gpuqueue/bin/gq run', cmd, name)
            self.assertIn('embed-write', cmd, name)
        self.assertIn('amend --amendment ', cmds['amend'])
        for reader, model in exp.READERS.items():
            for k in (1, 2):
                self.assertIn(f'-c llm={model} ', cmds[f'repair_{reader}_round_{k}'])
                self.assertIn(f'repair --reader {reader} --round {k} --model "$GQ_MODEL"', cmds[f'repair_{reader}_round_{k}'])
            self.assertIn(f'-c llm={model} ', cmds[f'read_{reader}_round_1'])
            self.assertIn('"$GQ_MODEL"', cmds[f'read_{reader}_round_1'])


if __name__ == '__main__':
    unittest.main()
