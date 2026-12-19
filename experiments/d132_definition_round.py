"""MV-127 (D-132): the definition round. Three wordings of the eight roles, read on the same sentences by two readers.

Caller: its own command line (unwired in product code by design; the frozen wording is adopted by a decision)::

    python -m experiments.d132_definition_round fetch --allow-network       (Step 1, once, public text only)
    python -m experiments.d132_definition_round freeze | verify-freeze      (Step 1, no request)
    python -m experiments.d132_definition_round read --reader gemma --round 1 --model "$GQ_MODEL"      (Step 2)
    python -m experiments.d132_definition_round score --round 1                                        (Step 2)
    python -m experiments.d132_definition_round repair --reader gemma --round 1 --model "$GQ_MODEL"    (only if the score
                                                                                                        names this reader)
    python -m experiments.d132_definition_round amend --amendment FILE      (only if round 1 asks for round 2)

Arms: P is the present v3 wording, M is v3 without its two contradicting clauses and with the three tie-breakers of
D-117 section 1(c), C is section B of the wording advice with the corrections listed in ``CORRECTIONS``. ``decide``
is the one rule that says which wording is frozen. Two marks are read beside in their present wording (P) and one new
wording (N), and ``decide_mark`` says which stays (D-134). An invalid reading ends too, as "not measured" (D-140).
LLM-built and provisional: no expert or operator judgment is in it. The locked private ``test_half`` is refused by
document id and never opened.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import http.client
import itertools
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

from experiments import closed_labelling as cl
from experiments import d112_v3_scheme as v3
from experiments import d114_atomic_scheme as d114
from experiments import d116_public_ood_eval as ood
from experiments import d119_mv122_production_checkpoint as mv122
from experiments import moves_reader_budget as budget
from experiments import moves_zones as mz
from experiments import open_labels as ol
from service.network_guard import NetworkGuardError, NetworkPolicy, check_url

REPO = Path(__file__).resolve().parents[1]
MAIN_OUTPUT = Path('/work/embed-write/output')
MOVES = MAIN_OUTPUT / 'moves'
DEFAULT_OUT = MOVES / 'mv127-r313'
DEFAULT_PUBLIC = MAIN_OUTPUT / 'public-mv127'
DEFAULT_RECORD = REPO / 'experiments' / 'preregistration' / 'd132_definition_round.json'
DEFAULT_AMENDMENT_RECORD = REPO / 'experiments' / 'preregistration' / 'd132_definition_round_amendment.json'
OOD01 = MAIN_OUTPUT / 'public-ood-eval'
CSABSTRUCT_DEV = MAIN_OUTPUT / 'public' / 'csabstruct' / 'dev.jsonl'
CSABSTRUCT_DEV_SHA256 = '37d8fc9a932516b290afacd4d294111141ce31c503260de8be145bd4b28d62f5'

READERS = {'gemma': 'gemma-26b', 'qwen': 'qwen3.8-27b-hq'}
CHUNK, MAX_TOKENS, TIMEOUT, ATTEMPTS = 10, 4096, 300.0, 3
MAX_PROMPT_BYTES = 48_000  # MV-78 read prompts of up to 47,310 bytes without a cut answer
SEED = dict(split=127001, public=127002, private=127003, cues=127004, order=127005, again=127006, bootstrap=127007,
            mark_order=127008)
DRAWS = 2000
PUBLIC_PER_DOC, PRIVATE_PER_DOC, CUE_HITS, CUE_OTHERS = 60, 110, 300, 300
CLOSED_SLICES = tuple(f'{m}-r313' for m in ('mv61', 'mv63', 'mv64', 'mv67', 'mv71', 'mv73', 'mv78'))
ROUND_1_STAGES = ('rulecheck', 'markcheck', 'round1', 'marks', 'csabstruct', 'cues')  # the rule checks first
ROUND_2_STAGES = ('rulecheck2', 'round2', 'csabstruct2')
ROLE_STAGES = {1: ('rulecheck', 'round1', 'csabstruct'), 2: ROUND_2_STAGES}  # what a repair reading reads again
PING = 'Answer with the one word yes.'  # asked only to see whether the gateway is alive; its answer is not used
STAGE_FILE = dict(rulecheck='rulecheck.jsonl', round1='round-1.jsonl', csabstruct='csabstruct.jsonl', cues='cues.jsonl',
                  markcheck='markcheck.jsonl', marks='round-1.jsonl',  # the marks are read on round 1's own sentences
                  rulecheck2='rulecheck.jsonl', round2='round-2.jsonl', csabstruct2='csabstruct.jsonl')
BARS = dict(
    O1_overall_kappa_least=0.60, O2_low_of_difference_to_P_above=-0.02, O3_guards_tripped=0,
    O4_answered_least=0.95, O4_self_repeat_least=0.90, label_pass=dict(kappa=0.60, low=0.50), label_weak=dict(kappa=0.50),
    guard_role_share_of_P_least=0.5, guard_role_share_most=0.45, guard_other_mean_most=0.05, guard_spread_fall_most=0.10,
    guard_human_match_fall_most=0.03, rule_check_least=0.85, nine_cases_least=0.85, not_worse_than=-0.02, role_fall=0.05,
    pair_share=0.25,
    certainty=dict(kappa=0.60, low=0.50, both_yes=30, list_agreement_below=0.80),
    mark=dict(kappa=0.60, low=0.50, low_of_difference_above=0.0, private_difference_above=0.0,
              public_low_of_difference_above=-0.02, agreed_yes_of_P_least=0.75, check_least=0.85))
# The private files of the two earlier freezes (A587-1, and the two of the marks from A587-2); they stay byte for byte.
HELD_SHA256 = {
    'arms.json': '6b25cf4bb5379b1144a1e65a9394dbedc8bbb78c2afd1ff149ca12a9e5016749',
    'rulecheck.jsonl': 'ab13a302eee397b91fe5e4888224dcc2038e8a5ba361823fcefce0f9f652bc2c',
    'round-1.jsonl': 'fd8ec030797e5066cb75b1811cd9b27211bc5ec1970a1e7f4d17b4eb57fdff84',
    'round-2.jsonl': '4936697fe20ef3ba7535324cc88d1654e00f52a75997cd570c83a7944e6e9e27',
    'csabstruct.jsonl': 'f98e5197fe7a6de2f5b9397d39ec9bd2a72f1e898db5d750be1215ccec79b579',
    'cues.jsonl': 'fc3af6d63bf4872046e197c9b51b86339aa7481d2c918fea4644d77cb95b801c',
    'marks.json': 'b3270bf5d2d98c36a0a6333730fa1be0c5276f5a22a9f6950345e9c29cf734f5',
    'markcheck.jsonl': '272bf95dd70f72bf4c37481af8d32bf357efe147974ea0cb22d001c4bdd40ea1'}

PROPOSE, LIMIT, COMPARE, DEFINE, METHOD, FINDING, EXPLAIN, BACKGROUND = ROLES = tuple(
    r['name'] for r in v3.build_v3_scheme()['roles'])
NAMES = ('other', *ROLES)  # the place of a name is its code in every answer array; -1 is no answer

# --- the marks ----------------------------------------------------------------------------------------------------

SEVEN_MARKS = ood.PASSING_MARKS
SEVEN_MARKS_SHA256 = 'fcfb819944f56d8a972e34e34d0b670be69629fd91a1b017d1327d532290a9f3'


def seven_marks() -> list[dict]:
    """The present wording of the seven marks, word for word as in v3. They are not equally firm (D-134)."""
    return [m for m in v3.build_v3_scheme()['marks'] if m['name'] in SEVEN_MARKS]


# D-134: what N adds to the present wording of a mark. Nothing else differs.
CITES, SIDES = 'cites_source', 'comparative_or_contrastive'
MARK_ADDED = {
    CITES: dict(
        test='Answer yes only if this sentence itself names the source as the origin of what it states.',
        no='Also do NOT mark yes for a name that is only the subject of the sentence, or for a fact whose source is not '
           'named in this sentence.',
        near_misses=[v3._nm('Harwell Pumps has run the station on the east bank since 2009.',
                            'The company is only the subject; nothing is stated on its word -> no.'),
                     v3._nm('Cast iron mains of this age have usually lost a third of their wall.',
                            'A fact without its source -> no.')]),
    SIDES: dict(
        test='Both sides must stand in this sentence.',
        no='Also do NOT mark yes if only one side stands in this sentence, or for "however", "but", or "although" alone.',
        near_misses=[v3._nm('The new strainer, however, clogs less often.',
                            'The other side is not in this sentence, and "however" alone is not enough -> no.'),
                     v3._nm('The gasket is old but still seals well.',
                            '"But" without two sides that are compared -> no.')]),
}


def mark_candidates() -> dict[str, dict[str, dict]]:
    """The two marks of D-134: the present wording P and the one candidate N."""
    out = {}
    for name, add in MARK_ADDED.items():
        p = next(m for m in seven_marks() if m['name'] == name)
        n = copy.deepcopy(p)
        for field in ('test', 'no'):
            n[field] += ' ' + add[field]
        n['near_misses'] += copy.deepcopy(add['near_misses'])
        out[name] = {'P': p, 'N': n}
    return out


# Synthetic sentences for the two marks, half yes and half no; the no half shows the causes D-134 names.
_NO_SOURCE, _ONLY_SUBJECT = 'a fact without its source', 'a name that is only the subject'
_HOWEVER, _BUT = '"however" without two sides', '"but" or "although" without two sides'
_ONE_SIDE = 'one side is not in the sentence'
MARK_CHECK = tuple(dict(mark=m, yes=yes, text=text, rule=rule) for m, yes, rule, texts in (
    (CITES, True, 'the source is named as the origin', (
        'Harbour silt doubles in volume every forty years (Brandt, 2011).',
        'According to the Danish Coastal Authority, the dike was raised twice in that decade.',
        'Ferreira and Holm (2018) report that eels avoid lit culverts.',
        'The mixing ratio was taken from the handbook of the Concrete Society.',
        'Night frost was shown to crack the glaze in earlier kiln trials [7].',
        'As the 2016 census of mills records, only nine wheels were still turning.',
        'We computed the wave height with the formula of Tanaka (1994).',
        'The limit of 3 mg per litre comes from standard EN 12566.')),
    (CITES, False, _NO_SOURCE, (
        'Harbour silt is known to double in volume every forty years.',
        'Eels usually avoid culverts that are lit during the night.',
        'It has long been established that night frost cracks this kind of glaze.',
        'Only nine mill wheels were still turning by the end of the century.')),
    (CITES, False, _ONLY_SUBJECT, (
        'The Danish Coastal Authority employs forty divers and two surveyors.',
        'Brandt moved to the harbour office in the spring of 2011.',
        'The Concrete Society holds its yearly meeting in a former grain store.',
        'Tanaka Shipyards delivered the second ferry three months late.')),
    (SIDES, True, 'both sides stand in the sentence', (
        'Oak piles lasted longer than pine piles in the brackish basin.',
        'Whereas the upper terrace drains within hours, the lower terrace stays wet for days.',
        'The north well stayed clear all summer, but the south well turned brown.',
        'However, copper gutters corroded faster than zinc gutters near the coast.',
        'Compared with the spring survey, the autumn survey found twice as many nests.',
        'Unlike the older ferry, the new ferry can turn within its own length.',
        'Although the brick kiln burns less wood, the clay kiln reaches a higher heat.',
        'Rents in the old town exceed those in the harbour district.')),
    (SIDES, False, _HOWEVER, (
        'However, the second survey had to be put off until October.',
        'The keeper, however, never wrote down the hour of the flood.',
        'However, no nests were found along the whole northern shore.')),
    (SIDES, False, _BUT, (
        'The ferry was late but reached the island before dark.',
        'Although it rained all week, the trench stayed open.',
        'The clay cracked during firing, but the crew went on with the work.')),
    (SIDES, False, _ONE_SIDE, (
        'The autumn survey found far more nests along the shore.',
        'Pine piles last for a much shorter time in this basin.')),
) for text in texts)

# Stored figures that are reported beside and decide nothing. Cohen's kappa between the two local readers, present wording.
STORED = {
    'evaluative': dict(
        reader_against_reader={'MV-67': 0.626, 'MV-78': 0.648, 'OOD-01 (public)': 0.597},
        note='Its wording stays: tightening it cost -0.072 in MV-71.'),
    CITES: dict(reader_against_reader={'MV-67': 0.694, 'MV-73': 0.617, 'MV-78': 0.520, 'OOD-01 (public)': 0.887}),
    SIDES: dict(reader_against_reader={'MV-67': 0.631, 'MV-73': 0.475, 'MV-78': 0.592, 'OOD-01 (public)': 0.598})}


CERTAINTY_MARK = {  # section D: the one wording if the mark stays
    'name': 'epistemic_certainty',
    'definition': (
        'Contains an explicit word or phrase that raises the author\'s own certainty about a claim above a plain '
        'statement ("clearly shows", "conclusively", "undoubtedly", "unmistakably", "definitely", "beyond doubt", '
        '"strongly confirms").'),
    'test': 'Does the sentence contain such a word or phrase about the truth of a claim?',
    'no': (
        'A bare "must" or "shall" is ALWAYS no, whatever it means: a duty, a requirement, a mathematical condition or an '
        'inference ("the leak must have started earlier"). Also no: size words ("sharply"), value words ("highly '
        'effective"), "clearly visible", a plain proof, a denied booster ("does not conclusively show"), "of course ..., '
        'but", and certainty that belongs to someone else. When in doubt, no.'),
    'yes_line': True,
    'examples': [
        v3._ex('The tracer runs conclusively show that the seal failed before the pump did.', 'syn-mv127-ec-1'),
        v3._ex('Undoubtedly the second flood did more harm than the first.', 'syn-mv127-ec-2'),
        v3._ex('These readings strongly confirm that the gauge was set too low.', 'syn-mv127-ec-3')],
    'near_misses': [
        v3._nm('The seal must have failed before the pump did.', 'Bare "must" -> no.'),
        v3._nm('The scratch is clearly visible on the left plate.', '"clearly" about seeing, not about a claim -> no.')],
}

_CERTAIN = re.compile(
    r"\b(?:conclusively|undoubtedly|unmistakably|indisputably|irrefutably|definitively|(?:beyond|without)\s+doubt"
    r"|strongly\s+confirm(?:s|ed|ing)?"
    r"|clearly\s+(?:show(?:s|ed|n|ing)?|demonstrat(?:e|es|ed|ing)|establish(?:es|ed|ing)?|confirm(?:s|ed|ing)?"
    r"|prove(?:s|d|n)?|proving))\b", re.I)
_DENIED = re.compile(r"\b(?:not|cannot|far\s+from|\w+n['\u2019]t)\b", re.I)


def certainty_hit(sentence: str) -> bool:
    """Section D's fixed word list. A hit does not count if a denial stands in the three words before it."""
    for m in _CERTAIN.finditer(sentence):
        if not _DENIED.search(' '.join(sentence[:m.start()].split()[-3:])):
            return True
    return False


# --- the wording of arm C (section B of the advice, corrected) ----------------------------------------------------

HOW_TO_LABEL = (
    'How to label:\n'
    'Read the sentence in its section. Ask the eight questions in order. Take the FIRST role whose question is answered '
    'yes. Where a boundary rule below names the case, that rule decides, also against the order.\n'
    '1. Limits before causes, results and background. A sentence that mainly states a limit is '
    'state_limitation_or_caveat, even if it also names a cause, a result or a background fact. If it also advises an '
    'action, it is propose_or_recommend.\n'
    '2. Whose work. Advice, results, comparisons and methods of this work are propose_or_recommend, '
    'report_finding_or_observation, compare_or_contrast and describe_method_or_procedure. Those of earlier studies, when '
    'only retold, are provide_background_or_context. For limits, definitions and explanations it does not matter whose '
    'they are.\n'
    '3. Pointers. "Table 2 shows", "in Section 4" or "Figure 3" never decides the role. Label what the sentence says '
    'besides the pointer. If it only says what a part of the document covers, it is provide_background_or_context.')

OTHER_C = (
    'ONLY for non-prose fragments, bare headings, captions, or formulas that perform none of roles 1-8. Do NOT default to '
    'other for a normal prose sentence: if no question is answered yes, take the role whose question comes closest. A '
    'sentence that leads into a formula, list or table is labelled by what it does.')


def _role(name, definition, test, rules, examples, near):
    k = ROLES.index(name) + 1
    return {'name': name, 'definition': definition, 'test': test,
            'contrastive_boundaries': [{'against': a, 'rule': r} for a, r in rules],
            'examples': [v3._ex(t, f'syn-mv127-r{k:02d}-{i}') for i, t in enumerate(examples, 1)],
            'near_misses': [v3._nm(t, why) for t, why in near]}


def _roles_c() -> list[dict]:
    return [
        _role(PROPOSE,
              'Recommends an action, policy, design choice, parameter setting, operational change, or direction for future '
              'work.',
              'Does the sentence explicitly advise, urge, or propose an action, decision, design change, or future study '
              'rather than merely describing what happened or why? (If it only diagnoses a limitation without prescribing '
              'an action, use state_limitation_or_caveat. Introducing a method that this work itself builds, also with '
              '"we propose", is describe_method_or_procedure.)',
              [(LIMIT, 'Choose propose_or_recommend only when an explicit action or future step is advised; a bare '
                       'statement of weakness or constraint belongs to state_limitation_or_caveat.'),
               (EXPLAIN, 'Choose propose_or_recommend for normative guidance ("should", "we recommend", "ought to"); choose '
                         'explain_mechanism_or_cause for descriptive causal mechanisms or implications.'),
               (BACKGROUND, 'An actionable recommendation issued by this report belongs to propose_or_recommend, NOT '
                            'provide_background_or_context. Saying that people need to do something is also '
                            'propose_or_recommend. A duty set by a law, standard or other body is '
                            'provide_background_or_context. That one thing needs another in order to work advises nobody '
                            'and is not propose_or_recommend.'),
               (METHOD, '"We propose" a method that this work itself builds or tests is describe_method_or_procedure.')],
              ['Operators should calibrate the pressure sensor every 500 operating hours to prevent baseline drift.',
               'Future studies ought to test this sampling protocol across multi-year drought cycles.',
               'We recommend adopting a two-stage filtration barrier for facilities exceeding 10,000 liters per day.'],
              [('Sensor drift remains an unresolved source of measurement error after 500 hours.',
                'States a weakness without advising an action -> state_limitation_or_caveat.'),
               ('Regular calibration reduces baseline drift by removing accumulated thermal offset.',
                'Explains why calibration works rather than recommending it -> explain_mechanism_or_cause.'),
               ('Under the dam safety act, owners must file an inspection report every two years.',
                'A duty set by a law -> provide_background_or_context.')]),
        _role(LIMIT,
              'States a constraint, caveat, boundary condition, missing data, methodological weakness, '
              'breakdown/invalidity, or scope restriction of an analysis, method, model, tool, or claim — even if it '
              'mentions a cause or background factor.',
              'Is the primary rhetorical purpose of the sentence to state a constraint, caveat, boundary condition, missing '
              'data, methodological weakness, breakdown/invalidity, or scope restriction of an analysis, method, model, '
              'tool, or claim? (If YES -> ALWAYS state_limitation_or_caveat, even if it mentions a cause or background '
              'factor. A fault or poor result that was measured is report_finding_or_observation.)',
              [(EXPLAIN, 'When a sentence explains why a method failed, cannot generalize, breaks down, or has a '
                         'caveat/data gap, its primary rhetorical purpose is flagging a limitation -> '
                         'state_limitation_or_caveat, NOT explain_mechanism_or_cause.'),
               (FINDING, 'If the sentence primarily warns that a result cannot be generalized, has missing data, or failed '
                         'to converge due to sample/design limits, choose state_limitation_or_caveat. A fault, shortfall '
                         'or poor result that was measured or observed is report_finding_or_observation, also when the '
                         'thing studied is a tool or a model. That a method, model, tool or claim does not hold, cannot be '
                         'used or cannot be generalized is state_limitation_or_caveat.'),
               (BACKGROUND, 'A weakness of an earlier study or method is also state_limitation_or_caveat.'),
               (COMPARE, 'Choose state_limitation_or_caveat when noting a breakdown, invalidity, or scope restriction; '
                         'choose compare_or_contrast when explicitly contrasting or challenging an alternative view or '
                         'prior claim side by side.')],
              ['Because the survey covered only coastal municipalities, the estimates cannot be generalized to inland '
               'regions.',
               'A key limitation of this trial is the absence of a blinded control group during the second quarter.',
               'The linear approximation breaks down above 400 K because non-linear creep invalidates the elastic '
               'assumption.'],
              [('We restricted the training set to weekday readings before fitting the baseline model.',
                'Describes a deliberate procedural step without flagging a weakness or caveat -> '
                'describe_method_or_procedure.'),
               ('Elevated ambient humidity accelerates oxidation along the copper windings.',
                'Pure causal mechanism with no caveat, breakdown, or scope restriction -> explain_mechanism_or_cause.'),
               ('Three of the nine relief valves failed to open at their rated pressure.',
                'A fault found in the thing studied -> report_finding_or_observation.')]),
        _role(COMPARE,
              'Explicitly compares, contrasts, or challenges two or more methods, groups, conditions, baselines, '
              'alternative views, or prior claims/findings.',
              'Is the primary function of the sentence to place two or more named entities, conditions, time periods, '
              'alternative views, or prior claims/studies side by side in similarity, difference, or contradiction? (If it '
              'reports a single condition\'s outcome without an explicit comparator, or how one outcome changed, use '
              'report_finding_or_observation. If it only says that a comparison was made, use '
              'describe_method_or_procedure.)',
              [(FINDING, 'Choose compare_or_contrast whenever the sentence\'s main point is an explicit comparison, '
                         'contrast, or challenge between two or more named groups, baselines, views, or prior studies; '
                         'choose report_finding_or_observation for a standalone measurement or trend of one group. Two '
                         'named groups, settings or periods set against each other ("than", "unlike", "whereas") are '
                         'compare_or_contrast. Telling how one outcome changed when a setting, dose or time changed '
                         '("rose from", "cut", "after") is report_finding_or_observation.'),
               (BACKGROUND, 'Setting earlier studies or views against each other, or against this work, is '
                            'compare_or_contrast. Retelling a comparison made inside one earlier study is '
                            'provide_background_or_context.'),
               (METHOD, '"We compared A with B", without the outcome, is describe_method_or_procedure.')],
              ['In contrast to the passive membrane, the active-pump configuration sustained stable flux for 72 hours.',
               'Mean recovery times were 18% shorter in the rural cohort than in the urban cohort.',
               'Contrary to earlier claims that sulfur deposition was negligible, our spectral measurements diverge sharply '
               'from the 2018 baseline.'],
              [('The active-pump configuration sustained a flux of 14.2 L/m2/h over 72 hours.',
                'Standalone measurement with no comparator -> report_finding_or_observation.'),
               ('The sample size was too small to detect subtle seasonal effects.',
                'States a study limitation rather than comparing two views or groups -> state_limitation_or_caveat.'),
               ('Raising the inflow to 4 L/min cut the settling time by 31%.',
                'One outcome under a changed setting -> report_finding_or_observation.')]),
        _role(DEFINE,
              'Formally defines a technical term, concept, variable, or metric, or classifies items into named categories, '
              'types, or taxonomic tiers — without asserting a causal mechanism.',
              'Does the sentence formally specify what a term/metric means, how a variable is defined, or which named '
              'classes/types a phenomenon is divided into? (If it explains why or how one factor causes/produces another, '
              'use explain_mechanism_or_cause; if it describes procedural steps taken in the study, use '
              'describe_method_or_procedure.)',
              [(EXPLAIN, 'Choose define_or_classify ONLY for formal definitions ("is defined as", "refers to", "denotes") or '
                         'taxonomy/category membership ("falls into three classes", "is classified as"). Choose '
                         'explain_mechanism_or_cause whenever the sentence explains how/why a component works or what '
                         'causal effect it produces.'),
               (METHOD, 'Choose define_or_classify when stating what a term/metric means or listing taxonomy classes; '
                        'choose describe_method_or_procedure when describing how data were gathered or processed. Saying '
                        'what a name or symbol stands for is define_or_classify, also when this work invented it. An '
                        'equation or assumption of this work\'s own model that does not say what a name or symbol stands '
                        'for is describe_method_or_procedure.'),
               (BACKGROUND, 'Choose define_or_classify for explicit definitions ("is defined as", "refers to", "falls into '
                            'three classes"); choose provide_background_or_context for general domain framing. A '
                            'definition taken from an earlier source is still define_or_classify.'),
               (FINDING, 'Counting how many cases fell into a class is report_finding_or_observation.')],
              ['Effective thermal resistance is defined as the temperature drop across the wall divided by steady-state '
               'heat flux.',
               'We classify fault events into three categories: transient spikes, sustained brownouts, and complete '
               'outages.',
               'In this report, "near-miss" refers to any unplanned valve closure that halts flow without triggering an '
               'alarm.'],
              [('Increasing wall thickness raises thermal resistance by lengthening the conductive heat-transfer path.',
                'Explains a causal mechanism (why resistance increases) rather than defining a term -> '
                'explain_mechanism_or_cause.'),
               ('We measured wall temperature every 10 seconds using four Type-K thermocouples.',
                'Describes measurement procedure rather than defining a term -> describe_method_or_procedure.'),
               ('Thermal resistance has been studied extensively in cold-climate building envelopes.',
                'General background context, not a definition -> provide_background_or_context.')]),
        _role(METHOD,
              'Describes how THIS report, study, or author collected data, sampled, filtered, modeled, configured '
              'instruments, applied criteria, or ran tests, including the design, equations and assumptions of its own '
              'model.',
              'Does the sentence describe a concrete step, tool, instrument configuration, sample selection, criterion, '
              'experimental setup, model design, assumption, or analytical procedure carried out in this investigation? (If '
              'it reports the empirical outcome of that procedure, use report_finding_or_observation.)',
              [(BACKGROUND, 'Any sentence describing how THIS study/report collected data, ran tests, configured '
                            'instruments, or applied criteria belongs to describe_method_or_procedure, NEVER '
                            'provide_background_or_context. The present tense does not change this. A cited protocol that '
                            'this work follows is describe_method_or_procedure; how an earlier study did its own work is '
                            'provide_background_or_context. Naming the method, model or data that this work builds or uses '
                            'is describe_method_or_procedure; naming only its topic, aim or question is '
                            'provide_background_or_context.'),
               (FINDING, 'Choose describe_method_or_procedure for what was done (inputs, apparatus, model setup, sample '
                         'criteria); choose report_finding_or_observation for what was observed or obtained as an output.'),
               (EXPLAIN, 'A step of this work given with its reason is still describe_method_or_procedure. What this work\'s '
                         'own model, device or algorithm does, step by step, is describe_method_or_procedure; why it has '
                         'an effect, or through what process an outcome arises, is explain_mechanism_or_cause.')],
              ['Each core sample was oven-dried at 105 C for 24 hours before weighing on an analytical balance.',
               'The controller reads the tank level once a minute and opens the inlet valve when the level falls below 40%.',
               'Following Arden (2016), wind speeds are corrected to a height of 10 m before averaging.'],
              [('Mean dry mass decreased by 6.4% after 24 hours of oven drying.',
                'Reports an observed result -> report_finding_or_observation.'),
               ('Section 3 outlines the structure of the evaluation chapters.',
                'Pure structural signposting -> provide_background_or_context.'),
               ('Okafor et al. (2018) interviewed 45 plant operators by telephone.',
                'How an earlier study did its work -> provide_background_or_context.')]),
        _role(FINDING,
              'Reports what THIS report, study, or author measured, observed, inspected, recorded, estimated, proved, or '
              'concluded — including baseline facts and current case measurements of the investigated subject.',
              'Does the sentence report what was measured, observed, inspected, recorded, estimated, proved, or concluded in '
              'this investigation (including baseline facts of the investigated case)? (If it compares two named conditions '
              'as its main point, use compare_or_contrast; if it gives an explicit causal/mechanistic link for *why*, use '
              'explain_mechanism_or_cause.)',
              [(BACKGROUND, 'Statements describing what THIS report/study/author measured, observed, inspected, or recorded '
                            'belong to report_finding_or_observation, even when stating baseline facts or descriptive '
                            'counts of the investigated case. A claim this work argues for is '
                            'report_finding_or_observation; a fact it takes as known, or a result of an earlier study, is '
                            'provide_background_or_context.'),
               (EXPLAIN, 'Choose report_finding_or_observation when stating *what* happened, was measured, or was observed '
                         'without an explicit causal link; choose explain_mechanism_or_cause ONLY when stating an explicit '
                         'causal or mechanistic link (why/how X produces Y). "Increased", "reduced" or "indicates that" '
                         'alone is not such a link.')],
              ['Across all 42 test rigs, median bearing temperature stabilized at 68.4 C within two hours.',
               'Field inspection recorded three corroded flange bolts on the intake manifold of Unit 2.',
               'As Figure 6 shows, seepage levels off once the reservoir is less than 30% full.'],
              [('Bearing temperature stabilized because oil viscosity dropped into the laminar regime.',
                'Explicit causal mechanism explaining why -> explain_mechanism_or_cause.'),
               ('National grid standards require annual thermal inspection of high-voltage flanges.',
                'Standing external regulation outside this study -> provide_background_or_context.'),
               ('Petrov (2015) measured a 9% loss of strength in similar beams.',
                'Result of an earlier study -> provide_background_or_context.')]),
        _role(EXPLAIN,
              'Explicitly explains why or how a phenomenon, system behavior, or result occurs via a stated causal or '
              'mechanistic link (how/why X produces, drives, or governs Y) — never a bare finding, taxonomic definition, or '
              'study limitation.',
              'Does the sentence state an explicit causal or mechanistic link explaining *why* or *how* X produces, drives, '
              'or governs Y? (If it merely reports an observation without a causal link -> report_finding_or_observation.)',
              [(FINDING, 'That a measured outcome changed when an input changed is report_finding_or_observation. Why it '
                         'changed, or through what process, is explain_mechanism_or_cause. A general law of how X acts on '
                         'Y, not tied to one measurement, is also explain_mechanism_or_cause.'),
               (BACKGROUND, 'Explaining how the investigated system behaves or why an outcome occurs belongs to '
                            'explain_mechanism_or_cause, NEVER provide_background_or_context. This holds for general and '
                            'cited mechanisms too.')],
              ['The sharp pressure drop occurs because dissolved gas nucleates into bubbles as flow accelerates through the '
               'nozzle.',
               'Filter cake builds up on the screen, which narrows the pores and so raises the pressure needed to push water '
               'through.',
               'Under incompressible flow conditions, narrowing the channel increases velocity and lowers static wall '
               'pressure.'],
              [('Raising the nozzle pressure to 3 bar increased the flow by 18%.',
                'An outcome under a changed input, with no reason given -> report_finding_or_observation.'),
               ('Because sensor logs were truncated during storms, the model cannot estimate peak surge loads.',
                'Primary purpose is a data-gap limitation -> state_limitation_or_caveat.'),
               ('Cavitation number is defined as the ratio of local pressure margin to dynamic pressure.',
                'Formal metric definition without a causal link -> define_or_classify.')]),
        _role(BACKGROUND,
              'Strictly reserved for what comes from OUTSIDE this work — earlier studies, historical or regulatory setting, '
              'facts this work takes as known — and for sentences that only say what this document, or a part of it, covers '
              'or aims at.',
              '(Ask ONLY after checking roles 1-7.) Does the sentence only retell earlier studies, give '
              'historical/regulatory setting or a fact taken as known, or say what this document covers or aims at?',
              [('other', 'Any coherent prose sentence introducing a topic, citing standing standards, stating framing '
                         'premises, or signposting sections belongs to provide_background_or_context, NOT other.'),
               ('roles 1-7', 'Background is not a default. Choose it only if there is an outside source or known fact, or a '
                             'part of the document that is announced.')],
              ['Urban district heating networks supply over half of residential space heating in northern Europe.',
               'In this section, we review prior sensor-placement heuristics before introducing our optimization model.',
               'Earlier surveys by Lindqvist (2014) found leaks in one of every six rural networks.'],
              [('Our audit recorded 14 unplanned transformer trips across the four monitored substations in 2023.',
                'Own-work observation of the investigated case -> report_finding_or_observation.'),
               ('Thermal expansion widens the rotor clearance and lowers compressor efficiency at high load.',
                'Explains how the investigated system behaves -> explain_mechanism_or_cause.'),
               ('Because archive records omit rural feeders, this study cannot evaluate off-grid outages.',
                'States a data-gap limitation -> state_limitation_or_caveat.')]),
    ]


# Where section B of the advice was unclear, contradicted itself or let two roles claim one sentence.
CORRECTIONS = (
    dict(where='How to label, lead', was='(nothing)',
         now='Where a boundary rule below names the case, that rule decides, also against the order.',
         reason='Seven pair rules send a sentence to a LATER role than the first yes ("we propose" an own method, "we '
                'compared A with B", a measured fault, a changed setting, counted classes, a duty set by law, a retold '
                'comparison). Without this line the order and those rules contradict each other.'),
    dict(where='How to label, rule 1', was='Limits first.',
         now='Limits before causes, results and background. A sentence that mainly states a limit is '
             'state_limitation_or_caveat, even if it also names a cause, a result or a background fact. If it also advises '
             'an action, it is propose_or_recommend.',
         reason='"Limits first" contradicts the order (propose is asked first) and the pair table (advised action wins).'),
    dict(where='How to label, rule 2', was='For advice, limits, definitions and explanations it does not matter whose they '
                                           'are.',
         now='For limits, definitions and explanations it does not matter whose they are.',
         reason='Role 1 and the pair table say that only advice issued by this document is propose. Retold advice was '
                'claimed by both roles; it is now background, like every other retold act.'),
    dict(where='1 propose, question', was='(no exception named)',
         now='Introducing a method that this work itself builds, also with "we propose", is describe_method_or_procedure.',
         reason='The question asks for "propose", so "we propose a new estimator" was answered yes at the first question '
                'although the pair rule wants method.'),
    dict(where='1 propose, against background', was='This includes saying that people need to do something.',
         now='Saying that people need to do something is also propose_or_recommend.',
         reason='"This" stood behind "NOT provide_background_or_context" and could be read either way.'),
    dict(where='1 propose, against background', was='(nothing)',
         now='That one thing needs another in order to work advises nobody and is not propose_or_recommend.',
         reason='Section A (4) of the advice names the general need "X requires Y" as unplaced; section B placed only needs '
                'of people.'),
    dict(where='2 limitation, question and against finding', was='A fault, shortfall or poor result found in the thing '
                                                                 'studied is report_finding_or_observation.',
         now='A fault, shortfall or poor result that was measured or observed is report_finding_or_observation, also when '
             'the thing studied is a tool or a model. That a method, model, tool or claim does not hold, cannot be used or '
             'cannot be generalized is state_limitation_or_caveat.',
         reason='In a paper that studies a model or a tool, a weakness of it was claimed by both roles: it limits a "model, '
                'tool" and it is a fault "in the thing studied". The test is now what is said (a measured outcome, or that '
                'something does not hold), not what the thing is.'),
    dict(where='3 compare, against finding', was='Telling what happened to one outcome when a setting, dose or time changed '
                                                 'is report_finding_or_observation.',
         now='Two named groups, settings or periods set against each other ("than", "unlike", "whereas") are '
             'compare_or_contrast. Telling how one outcome changed when a setting, dose or time changed ("rose from", '
             '"cut", "after") is report_finding_or_observation.',
         reason='The question of role 3 names "conditions, time periods", so "higher in 2020 than in 2010" was claimed by '
                'both. The form of the sentence now decides.'),
    dict(where='3 compare, question', was='(no exception named)',
         now='If it only says that a comparison was made, use describe_method_or_procedure.',
         reason='Compare is asked before method, so "we compared A with B" was answered yes too early.'),
    dict(where='4 define, against method', was='(nothing)',
         now='An equation or assumption of this work\'s own model that does not say what a name or symbol stands for is '
             'describe_method_or_procedure.',
         reason='Role 5 takes in "equations and assumptions", role 4 "how a variable is defined". Both claimed an equation.'),
    dict(where='5 method, against explain', was='(nothing)',
         now='What this work\'s own model, device or algorithm does, step by step, is describe_method_or_procedure; why it '
             'has an effect, or through what process an outcome arises, is explain_mechanism_or_cause.',
         reason='The example of the tank controller is method, but "how a component works" (role 4) and "how X governs Y" '
                '(role 7) claimed it for explain.'),
    dict(where='5 method, against background', was='(nothing)',
         now='Naming the method, model or data that this work builds or uses is describe_method_or_procedure; naming only its '
             'topic, aim or question is provide_background_or_context.',
         reason='"This paper presents a method for X" both describes own work and says what the document covers.'),
    dict(where='7 explain, against finding', was='(nothing)',
         now='A general law of how X acts on Y, not tied to one measurement, is also explain_mechanism_or_cause.',
         reason='Three kept examples ("narrowing the channel increases velocity", "humidity accelerates oxidation", "thermal '
                'expansion widens the clearance") give no why and contradicted the rule that an outcome under a changed '
                'input is a finding.'),
    dict(where='8 background, against roles 1-7', was='Before choosing it, name the outside source or known fact, or the '
                                                      'part of the document announced.',
         now='Choose it only if there is an outside source or known fact, or a part of the document that is announced.',
         reason='"Name" asks for text in the reply, which must hold one role a line.'),
    dict(where='other', was='Do NOT default to other for a normal prose sentence.',
         now='if no question is answered yes, take the role whose question comes closest.',
         reason='"Not a default" for background and "not other" for prose left a sentence with eight answers of no without '
                'a role. v3 had this way out.'),
    dict(where='3 compare, question', was='If it reports a single condition\'s outcome without an explicit comparator, use '
                                          'report_finding_or_observation.',
         now='If it reports a single condition\'s outcome without an explicit comparator, or how one outcome changed, use '
             'report_finding_or_observation.',
         reason='The question now says what the corrected rule against finding says. Listed late, after the audit; the text '
                'of C has not changed.'),
    dict(where='all boundary rules', was='short role names: background, finding and the like',
         now=BACKGROUND,
         reason='The advice shortens role names in its rules. C writes each in full, because the reply must hold the full '
                'name. Listed late, after the audit; the text of C has not changed.'),
)

# Arm M: v3 with these deletions and these three rules, nothing else.
DELETED_CLAUSES = {' (or cited empirical work)': 1, " (or a cited study's protocol)": 2}
TIE_BREAKERS = (
    (FINDING, BACKGROUND,
     'PRESENT-WORK EVIDENCE & SIGNPOST-OVERRIDE RULE: Empirical findings of external prior studies cited as literature '
     'background belong strictly to provide_background_or_context (unless explicitly juxtaposed against the present work\'s '
     'result -> compare_or_contrast). Any empirical measurement, ablation result, statistical estimate, formal/theoretical '
     'result derived in this work, or direct observational/archival fact established about this work\'s focal subject '
     'belongs to report_finding_or_observation, even in third-person prose without "we/our". A figure/table/section pointer '
     'is report_finding_or_observation whenever it states an actual result or pattern; use provide_background_or_context '
     'ONLY for content-free navigation announcing what topic a section or table covers without stating the result.'),
    (METHOD, BACKGROUND,
     'PRESENT-WORK FORMULATION & ADOPTED-PROTOCOL RULE: Summarizing how an external author ran their past study solely as '
     'related-work review belongs to provide_background_or_context. Any sentence specifying the architecture, '
     'loss/objective equation, estimator, proof strategy, simulation setup, corpus preprocessing, or cited protocol '
     'used/adopted in the present work belongs to describe_method_or_procedure, regardless of present vs. past tense.'),
    (EXPLAIN, FINDING,
     'MEDIATING-MECHANISM VS. INPUT-OUTPUT OBSERVATION RULE: Reporting what happened to an observed metric when an input, '
     'hyperparameter, condition, or covariate changed is report_finding_or_observation; transitive change verbs '
     '("increased", "reduced", "improved", "yielded") or inferential verbs ("indicates that <state>") alone do NOT make a '
     'sentence a causal explanation. Reserve explain_mechanism_or_cause strictly for sentences that explain WHY an outcome '
     'occurs or THROUGH WHAT mediating physical, algorithmic, institutional, or structural process X generates Y, or for '
     'general mechanistic laws explaining how internal components interact to produce system behavior.'),
)


def build_arms() -> dict[str, dict]:
    """The three arms: each a dict with ``other`` and the eight ``roles``."""
    p = {k: v for k, v in v3.build_v3_scheme().items() if k in ('other', 'roles')}
    text = json.dumps(p, ensure_ascii=False)
    for clause, times in DELETED_CLAUSES.items():
        if text.count(clause) != times:
            raise SystemExit(f'refused: v3 holds {clause!r} {text.count(clause)} times, not {times}')
        text = text.replace(clause, '')
    m = json.loads(text)
    for name, against, rule in TIE_BREAKERS:
        m['roles'][ROLES.index(name)]['contrastive_boundaries'].append({'against': against, 'rule': rule})
    return {'P': p, 'M': m, 'C': {'other': OTHER_C, 'roles': _roles_c()}}


def _prompt_c(view: dict, chunk: tuple[int, int], arm: dict) -> str:
    """v3's layout with the three rule blocks replaced by ``HOW_TO_LABEL``."""
    roles = arm['roles']
    lines = ['Inventory (role name: operational definition):', *(f"- {r['name']}: {r['definition']}" for r in roles),
             f"- other: {arm['other']}", '', HOW_TO_LABEL, '', 'Questions (ask in order 1..8):',
             *(f"{k}. {r['test']} Then {r['name']}." for k, r in enumerate(roles, 1)), '9. Otherwise: other.', '',
             'Boundary rules for close pairs:',
             *(f"- {r['name']} vs {b['against']}: {b['rule']}" for r in roles for b in r['contrastive_boundaries']), '',
             'Worked positive examples (role name: sentence):',
             *(f"- {r['name']}: {e['text']}" for r in roles for e in r['examples']), '',
             'Near-miss examples (do NOT confuse these):',
             *(f"- NOT {r['name']}: {n['text']} [{n['why_not']}]" for r in roles for n in r['near_misses'])]
    return cl._own.role_prompt(view, chunk, '\n'.join(lines))


def role_prompt(name: str, view: dict, chunk: tuple[int, int], arms: dict) -> str:
    return (v3.build_role_prompt if name in 'PM' else _prompt_c)(view, tuple(chunk), arms[name])


# --- which role wins for each pair, and the sentences that check it ------------------------------------------------

PAIR_TABLE = tuple(dict(pair=[a, b], overlap=o, decides=d) for a, b, o, d in (
    (PROPOSE, LIMIT, True, 'An action is advised: propose, also when a weakness is named. Only a weakness: limitation.'),
    (PROPOSE, COMPARE, True, 'Order: advice to use A rather than B is propose.'),
    (PROPOSE, DEFINE, False, 'Giving a name its meaning is define; advising an action is propose.'),
    (PROPOSE, METHOD, True, '"We propose" a method this work builds or tests: method. Advice to others or for later: '
                            'propose.'),
    (PROPOSE, FINDING, True, 'Order: a conclusion that something should be done is propose.'),
    (PROPOSE, EXPLAIN, True, '"Should" is propose, also with its reason; why it works is explain.'),
    (PROPOSE, BACKGROUND, True, 'This document urges it: propose. A law or standard demands it, or an earlier study advised '
                                'it: background.'),
    (LIMIT, COMPARE, True, 'Breakdown or scope limit: limitation. Two things side by side: compare.'),
    (LIMIT, DEFINE, False, 'Order.'),
    (LIMIT, METHOD, True, 'A weakness is stated: limitation. A choice is only described: method.'),
    (LIMIT, FINDING, True, 'Something does not hold or cannot be used: limitation. A measured fault or poor result, whatever '
                           'is studied: finding.'),
    (LIMIT, EXPLAIN, True, 'Limits first, also when the cause is named.'),
    (LIMIT, BACKGROUND, True, 'Limits first, also for earlier work.'),
    (COMPARE, DEFINE, False, 'Order.'),
    (COMPARE, METHOD, True, '"We compared A with B" without the outcome: method.'),
    (COMPARE, FINDING, True, 'Two named things set against each other: compare. One outcome that changed: finding.'),
    (COMPARE, EXPLAIN, True, 'Order: a comparison with its reason is compare.'),
    (COMPARE, BACKGROUND, True, 'The author sets the things side by side: compare. Retold from one earlier study: '
                                'background.'),
    (DEFINE, METHOD, True, 'What a name or symbol means: define. What was done, or an equation that gives no name its '
                           'meaning: method.'),
    (DEFINE, FINDING, True, 'What the classes are: define. How many fell into each: finding.'),
    (DEFINE, EXPLAIN, True, 'Meaning: define. How it works or what it causes: explain.'),
    (DEFINE, BACKGROUND, True, 'Explicit definition, from any source: define. General description: background.'),
    (METHOD, FINDING, True, 'Input and steps: method. Output: finding.'),
    (METHOD, EXPLAIN, True, 'A step of this work, also with its reason, or what its own device does: method. Why or through '
                            'what an outcome arises: explain.'),
    (METHOD, BACKGROUND, True, 'Used in this work, in any tense: method. Only how others worked, or only topic and aim: '
                               'background.'),
    (FINDING, EXPLAIN, True, 'That it changed: finding. Why or through what, or a general law: explain.'),
    (FINDING, BACKGROUND, True, 'This work measured, proved or argues it: finding. Taken as known or retold: background. A '
                                'pointer does not matter.'),
    (EXPLAIN, BACKGROUND, True, 'A causal link is stated, from any source: explain.')))

_EDGE = (  # D-117 section 1(c), word for word
    (FINDING, BACKGROUND, FINDING, 'As shown in Figure 4, test perplexity plateaus once the context window exceeds 4,096 '
                                   'tokens.', 'A pointer does not decide; a result is stated.'),
    (FINDING, BACKGROUND, BACKGROUND, 'Earlier longitudinal audits by Mercer and Sato (2020) recorded a 22% attrition rate '
                                      'among rural clinics.', 'A result of an earlier study, only retold.'),
    (FINDING, BACKGROUND, FINDING, 'Proposition 2 establishes that the regularized estimator achieves minimax squared error '
                                   'of order n^{-2/3} over Sobolev balls.', 'Proved in this work.'),
    (METHOD, BACKGROUND, METHOD, 'The encoder maps each input patch to a 512-dimensional vector via three '
                                 'depthwise-separable convolutional blocks.', 'Own model, present tense.'),
    (METHOD, BACKGROUND, METHOD, 'Following the variance-stabilizing protocol of Anscombe (1948), raw photon counts are '
                                 'square-root transformed prior to ridge regression.', 'A cited protocol this work follows.'),
    (METHOD, BACKGROUND, BACKGROUND, 'In their 2017 benchmark, Delacroix et al. collected tri-axial vibration traces from '
                                     'fourteen wind-tunnel airfoils at Mach 0.4.', 'How an earlier study did its work.'),
    (EXPLAIN, FINDING, FINDING, 'Increasing annealing temperature from 450 C to 600 C reduced sheet resistivity by 31% '
                                'across all twelve wafers.', 'That an outcome changed, without a why.'),
    (EXPLAIN, FINDING, EXPLAIN, 'Sheet resistivity drops above 550 C because grain-boundary coalescence eliminates '
                                'carrier-scattering traps along the film interface.', 'The process is stated.'),
    (EXPLAIN, FINDING, FINDING, 'The absence of a secondary endothermic peak at 320 C indicates that residual solvent fully '
                                'evaporated during vacuum drying.', '"Indicates that" a state holds is no causal link.'),
)
_PAIRS = (
    (PROPOSE, LIMIT, (
        (PROPOSE, 'Until a second gauge is fitted, treat every reading above 90 C with caution and repeat it by hand.'),
        (LIMIT, 'The gauge cannot resolve differences smaller than half a degree.'),
        (PROPOSE, 'Because the short trial missed the monsoon, the next campaign should run for a full year.'))),
    (PROPOSE, COMPARE, (
        (PROPOSE, 'Planners should prefer gravel beds to steel tanks for villages below 500 people.'),
        (COMPARE, 'Gravel beds cost less than steel tanks but need three times the land.'),
        (PROPOSE, 'Choose the screw press over the belt press wherever power is scarce.'))),
    (PROPOSE, METHOD, (
        (METHOD, 'We propose a two-level estimator that first groups the wells and then fits one curve to each group.'),
        (PROPOSE, 'Later projects should fit a separate curve to each group of wells.'),
        (PROPOSE, 'We propose that the ministry publish well depths every spring.'))),
    (PROPOSE, FINDING, (
        (PROPOSE, 'These counts lead us to conclude that the ferry timetable should be extended past midnight.'),
        (FINDING, 'Night passengers made up 22% of all ferry trips in our count.'),
        (PROPOSE, 'Our results make clear that the port needs to hire a second inspector before winter.'))),
    (PROPOSE, EXPLAIN, (
        (PROPOSE, 'Seedlings ought to be shaded during the first month, since direct sun scorches their stems.'),
        (EXPLAIN, 'Direct sun scorches the stems because young bark holds too little water to cool itself.'),
        (PROPOSE, 'Store the resin below 10 C to slow its curing.'))),
    (PROPOSE, BACKGROUND, (
        (BACKGROUND, 'The 1998 harbour ordinance obliges every captain to report fuel spills within an hour.'),
        (PROPOSE, 'Every harbour on this coast needs to adopt a common spill log.'),
        (BACKGROUND, 'National building rules demand that stairwells be ventilated.'))),
    (LIMIT, COMPARE, (
        (COMPARE, 'Unlike the field kit, the laboratory assay also detects traces of lead.'),
        (LIMIT, 'The field kit gives no valid result once the water is cloudy.'),
        (COMPARE, 'The two surveys disagree on the number of herds: the first gives 40, the second 61.'))),
    (LIMIT, METHOD, (
        (METHOD, 'We left out all wells deeper than 80 m.'),
        (LIMIT, 'Leaving out the deep wells means that our totals understate the true withdrawal.'),
        (LIMIT, 'Interviews were held in two of the nine districts only, so the views of hill farmers are missing.'))),
    (LIMIT, FINDING, (
        (FINDING, 'Four of the thirty pumps leaked during the pressure test.'),
        (FINDING, 'The forecasting model missed 17 of the 25 floods in the test years.'),
        (LIMIT, 'The forecasting model cannot be used for rivers fed by glaciers.'))),
    (LIMIT, EXPLAIN, (
        (LIMIT, 'The index loses its meaning in dry years because the reference flow drops to zero.'),
        (EXPLAIN, 'The reference flow drops to zero in dry years because the aquifer no longer feeds the stream.'),
        (LIMIT, 'Since half of the loggers froze, nothing can be said about night temperatures.'))),
    (LIMIT, BACKGROUND, (
        (LIMIT, 'Earlier village censuses did not count seasonal workers and are therefore incomplete.'),
        (BACKGROUND, 'Village censuses have been taken every ten years since 1881.'),
        (LIMIT, 'The method of Halvorsen (2011) fails for soils with more than 40% clay.'))),
    (COMPARE, METHOD, (
        (METHOD, 'We compared the clay liner with the plastic liner on twelve test plots.'),
        (COMPARE, 'The clay liner let through twice as much water as the plastic liner.'),
        (METHOD, 'Both liners were laid in the same trench and watered daily.'))),
    (COMPARE, FINDING, (
        (COMPARE, 'Trout were more abundant above the weir than below it.'),
        (FINDING, 'After the weir was lowered, trout numbers rose from 40 to 95 per kilometre.'),
        (FINDING, 'Adding lime to the soil cut seedling losses by half.'))),
    (COMPARE, EXPLAIN, (
        (COMPARE, 'The stone houses stay cooler than the timber ones because their walls hold the chill of the night.'),
        (EXPLAIN, 'Thick walls take up the chill of the night and release it slowly during the day.'),
        (COMPARE, 'Whereas sandy fields drain in a day, clay fields stay wet for a week, since their pores are finer.'))),
    (COMPARE, BACKGROUND, (
        (COMPARE, 'Rossi (2009) holds that the guilds slowed trade, while Meyer (2014) holds that they protected it.'),
        (BACKGROUND, 'Rossi (2009) found higher tolls in guild towns than in free towns.'),
        (COMPARE, 'Our toll records contradict the picture of open markets drawn by Meyer (2014).'))),
    (DEFINE, METHOD, (
        (DEFINE, 'Here S stands for the water left in the reservoir at the end of the month.'),
        (METHOD, 'At the end of each month we update the storage by adding inflow and subtracting release.'),
        (DEFINE, 'We call a week dry if less than 5 mm of rain fell.'))),
    (DEFINE, FINDING, (
        (DEFINE, 'Settlements are grouped into hamlets, villages and market towns.'),
        (FINDING, 'Of the 212 settlements we mapped, 140 were hamlets and only nine were market towns.'),
        (FINDING, 'Thirty-one of the reported faults belonged to the sensor class.'))),
    (DEFINE, EXPLAIN, (
        (DEFINE, 'Creep is the slow and lasting deformation of a solid under constant load.'),
        (EXPLAIN, 'Creep sets in because atoms migrate along the grain boundaries under load.'),
        (DEFINE, 'The term backwater denotes a reach whose level is held up by an obstacle downstream.'))),
    (DEFINE, BACKGROUND, (
        (DEFINE, 'Following Lund (1987), a commons is defined as land that no single household may fence.'),
        (BACKGROUND, 'Commons were found in most upland parishes until the nineteenth century.'),
        (DEFINE, 'Economists use the word rent for income that exceeds what is needed to keep a resource in use.'))),
    (METHOD, FINDING, (
        (METHOD, 'Each sample was weighed three times and the median was kept.'),
        (FINDING, 'The median weight of the samples was 3.1 kg.'),
        (METHOD, 'Sediment cores were cut into slices two centimetres thick.'))),
    (METHOD, EXPLAIN, (
        (METHOD, 'To avoid counting birds twice, we walked each transect in one direction only.'),
        (EXPLAIN, 'Birds are counted twice because they circle back once the observer has passed.'),
        (METHOD, 'Our scheduler assigns each lorry to the nearest free dock and then updates the queue.'))),
    (METHOD, BACKGROUND, (
        (BACKGROUND, 'Baker and Ito (2016) sampled the lake from a boat every second Tuesday.'),
        (METHOD, 'Using the sampling plan of Baker and Ito (2016), we visit the lake every second Tuesday.'),
        (METHOD, 'In our network, each router forwards a message to its two closest neighbours.'))),
    (FINDING, EXPLAIN, (
        (FINDING, 'Doubling the stirring speed shortened the reaction by nine minutes.'),
        (EXPLAIN, 'Faster stirring shortens the reaction because it brings fresh acid to the metal surface.'),
        (FINDING, 'The yellow tint indicates that the varnish has oxidised.'))),
    (FINDING, BACKGROUND, (
        (FINDING, 'Table 5 shows that rents doubled within a decade.'),
        (BACKGROUND, 'Table 5 lists the rents by district.'),
        (BACKGROUND, 'Harbour rents had already been studied by Oduya (1999), who reported a steady decline.'))),
    (EXPLAIN, BACKGROUND, (
        (EXPLAIN, 'As Varga (2003) argued, prices rose because new mines flooded the market with silver.'),
        (BACKGROUND, 'Silver was mined in the region from the twelfth century onwards.'),
        (EXPLAIN, 'Salt lowers the freezing point of water by hindering the growth of ice crystals.'))),
)
_DECIDES = {frozenset(p['pair']): p['decides'] for p in PAIR_TABLE}
RULE_CHECK = tuple(
    [dict(kind='edge', pair=[a, b], role=r, text=t, rule=why) for a, b, r, t, why in _EDGE]
    + [dict(kind='pair', pair=[a, b], role=r, text=t, rule=_DECIDES[frozenset((a, b))])
       for a, b, its in _PAIRS for r, t in its])


def rule_check(arm: str, answers, right) -> dict:
    """Share right for one reader; no answer is wrong. M is judged on the nine 1(c) cases only: its text holds those
    rules, while the pair sentences follow rules that only C states. C and C2 must hold on all sentences and on the nine
    cases taken alone (D-140). The nine-case share is reported for every wording."""
    def share(its, bar):
        good = int(sum(answers[k] > 0 and answers[k] == right[k] for k in its))
        return dict(right=good, of=len(its), share=good / len(its)), good / len(its) >= BARS[bar]
    edge = [k for k, x in enumerate(RULE_CHECK) if x['kind'] == 'edge']
    nine, nine_holds = share(edge, 'nine_cases_least')
    used, holds = share(edge if arm in 'PM' else range(len(RULE_CHECK)), 'rule_check_least')
    return dict(used, nine_cases=nine, holds=holds and nine_holds)


# --- files --------------------------------------------------------------------------------------------------------

def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_bytes(obj) -> bytes:
    return (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')


def row_bytes(rows) -> bytes:
    return ''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in rows).encode('utf-8')


def arms_bytes() -> bytes:
    return _json_bytes({'arms': build_arms(), 'seven_marks': seven_marks(), 'certainty_mark': CERTAINTY_MARK})


def marks_bytes() -> bytes:
    return _json_bytes({'mark_candidates': mark_candidates()})


def put(path: Path, data: bytes) -> str:
    """Write once. The same bytes again change nothing; other bytes are refused."""
    path = Path(path)
    if path.exists():
        if path.read_bytes() != data:
            raise SystemExit(f'refused: {path.name} exists and differs from this freeze')
        return _sha(data)
    return d114._atomic_write_text(path, data.decode('utf-8'), mode=0o600)


def write_rows(path: Path, rows) -> str:
    return put(path, row_bytes(rows))


def load_rows(path: Path) -> list[dict]:
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


# --- Step 1: the public text (one fetch) --------------------------------------------------------------------------

GUTENBERG = {  # none of OOD-01's ten books; the first ten of each list whose header title fits are taken
    'gutenberg_essays_humanities': (
        (5827, 'Bertrand Russell - The Problems of Philosophy'), (3600, 'Michel de Montaigne - Essays'),
        (3207, 'Thomas Hobbes - Leviathan'), (7370, 'John Locke - Second Treatise of Government'),
        (4363, 'Friedrich Nietzsche - Beyond Good and Evil'), (205, 'Henry David Thoreau - Walden'),
        (11224, 'John Stuart Mill - Utilitarianism'), (3420, 'Mary Wollstonecraft - Vindication of the Rights of Woman'),
        (1232, 'Niccolo Machiavelli - The Prince'), (408, 'W. E. B. Du Bois - The Souls of Black Folk'),
        (4320, 'David Hume - An Enquiry Concerning the Principles of Morals'),
        (4723, 'George Berkeley - Principles of Human Knowledge'), (2680, 'Marcus Aurelius - Meditations'),
        (5682, 'Immanuel Kant - Fundamental Principles of the Metaphysic of Morals'),
        (8438, 'Aristotle - Ethics'), (10615, 'John Locke - An Essay Concerning Humane Understanding')),
    'gutenberg_social_treatises': (
        (30107, 'John Stuart Mill - Principles of Political Economy'), (11562, 'Francis Galton - Inquiries into Human Faculty'),
        (2300, 'Charles Darwin - The Descent of Man'), (1227, 'Charles Darwin - The Expression of Emotion in Man and Animals'),
        (833, 'Thorstein Veblen - The Theory of the Leisure Class'),
        (4239, 'Thomas Malthus - An Essay on the Principle of Population'),
        (33310, 'David Ricardo - On the Principles of Political Economy and Taxation'),
        (852, 'John Dewey - Democracy and Education'), (445, 'Gustave Le Bon - The Crowd'),
        (14474, 'Michael Faraday - The Chemical History of a Candle'),
        (621, 'William James - The Varieties of Religious Experience'), (2529, 'Bertrand Russell - The Analysis of Mind'),
        (37157, 'Henri Poincare - Science and Hypothesis'), (37423, 'John Dewey - How We Think'),
        (2355, 'Charles Darwin - The Formation of Vegetable Mould'), (1404, 'Alexander Hamilton - The Federalist Papers')),
}


def title_fits(raw: bytes, label: str) -> bool:
    """Whether the file's own header title holds the words of the title we expect behind this number."""
    m = re.search(rb'^Title:[ \t]*(.+)$', raw[:20000], re.M)
    words = {w for w in re.findall(r'[a-z]{4,}', label.split(' - ', 1)[1].lower())}
    got = set(re.findall(r'[a-z]{4,}', m.group(1).decode('utf-8', 'replace').lower())) if m else set()
    return bool(words) and len(words & got) * 2 >= len(words)


class SameHosts(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only to a host the fetch may use."""
    def __init__(self, policy):
        self.policy = policy

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        try:
            check_url(newurl, self.policy)
        except NetworkGuardError as exc:
            raise urllib.error.URLError(f'redirect refused: {exc}') from None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetcher(used_arxiv: set[str]):
    """A private copy of OOD-01's fetch module: our strata, a generic client name, CC BY and CC BY-SA only, no paper
    of OOD-01, each book checked against its header title. The module other rows import is not touched."""
    m = budget._private_module(ood)
    m.ROW, m.GATE, m.DECISION, m.VERSION = 'MV-127', 'd132_definition_round', 'D-132', 'mv127-public-v1'
    m.DISCLAIMER = 'Public text for the definition round (MV-127). LLM-built use; no expert or operator judgment.'
    m.USER_AGENT = 'Mozilla/5.0 (compatible; public-text-fetch/1.0)'
    m.DOMAIN_STRATA = {s: {**meta, 'candidates': GUTENBERG[s]} if s in GUTENBERG else meta
                       for s, meta in ood.DOMAIN_STRATA.items()}
    titles = {str(i): t for its in GUTENBERG.values() for i, t in its}
    query, licence = m._query_arxiv_candidates, m.verify_arxiv_license

    def fetch_bytes(url, *, policy, timeout=30.0):
        check_url(url, policy)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), SameHosts(policy))
        request = urllib.request.Request(url, headers={'User-Agent': m.USER_AGENT})
        try:
            with opener.open(request, timeout=timeout) as resp:
                raw = resp.read()
        except (http.client.HTTPException, OSError) as exc:
            raise exc if isinstance(exc, urllib.error.URLError) else urllib.error.URLError(str(exc)) from None
        book = re.search(r'gutenberg\.org/(?:cache/epub|files)/(\d+)/', url)
        if book and not title_fits(raw, titles[book.group(1)]):
            raise urllib.error.URLError('another book stands behind this number')
        return raw

    m._fetch_url_bytes = fetch_bytes
    m._query_arxiv_candidates = lambda cat, *, policy, max_results=30: [
        c for c in query(cat, policy=policy, max_results=100) if c['base_id'] not in used_arxiv]
    m.verify_arxiv_license = lambda page: (
        got if (got := licence(page)) and got['license'] in ('CC BY 4.0', 'CC BY-SA 4.0') else None)
    return m


def fetch(public: Path = DEFAULT_PUBLIC, *, allow_network: bool = False, pause: float = 3.0) -> dict:
    """80 new documents, ten for each of OOD-01's eight strata, once."""
    if not allow_network:
        raise SystemExit('refused: fetch needs --allow-network (I9: offline by default)')
    if (Path(public) / 'manifest.json').exists():
        raise SystemExit('refused: the public text is fetched once; manifest.json exists')
    old = json.loads((OOD01 / 'manifest.json').read_text(encoding='utf-8'))['documents']
    used = {re.sub(r'v\d+$', '', d['source_id']) for d in old if d['source'] == 'arxiv'}
    return fetcher(used).fetch(Path(public), allow_network=True, target_per_stratum=10, min_docs=80,
                               min_per_stratum=10, pause_seconds=pause)


# --- Step 1: the draw ---------------------------------------------------------------------------------------------

def text_key(sentence: str) -> str:
    return ' '.join(re.findall(r'\w+', sentence.lower()))


def _frames(section: dict) -> list[str]:
    return [s for p in section['paragraphs'] for s in p['frame']]


def _texts(rows: list[dict]) -> set[str]:
    """The normalized sentences of the labelled stretches. One without a letter or digit is no text to compare."""
    return {text_key(s) for r in rows for s in _frames(r)[slice(*r['stretch'])]} - {''}


def split_documents(sections: list[dict]) -> dict[int, set[str]]:
    """40/40 by seed, even in every stratum, before any sentence is drawn."""
    by = defaultdict(set)
    for s in sections:
        by[s['domain']].add(s['doc'])
    if {k: len(v) for k, v in by.items()} != {k: 10 for k in ood.DOMAIN_STRATA}:
        raise SystemExit('refused: the public text is not ten documents in each of the eight strata')
    rng, out = np.random.default_rng(SEED['split']), {1: set(), 2: set()}
    for stratum in sorted(by):
        docs = sorted(by[stratum])
        order = rng.permutation(10)
        for k, i in enumerate(order):
            out[1 if k < 5 else 2].add(docs[int(i)])
    return out


def prompt_bytes(view: dict) -> int:
    """An upper bound of the longest role prompt any arm can make of this section."""
    frames = [len(s.encode('utf-8')) + 20 for s in _frames(view)]
    arms = build_arms()
    base = max(len(role_prompt(a, view, (0, 1), arms).encode('utf-8')) for a in arms)
    return base + sum(sorted(frames)[-CHUNK:])


def _row(section: dict, stretch, source: str) -> dict:
    return {'doc': section['doc'], 'section': section['section'], 'area': section.get('domain') or section['area'],
            'use': 'main', 'heading': section.get('heading'),
            'paragraphs': [{'text': p['text'], 'frame': p['frame']} for p in section['paragraphs']],
            'stretch': [int(stretch[0]), int(stretch[1])], 'source': source}


def draw_public(sections: list[dict], seen: set[str], size=prompt_bytes) -> tuple[dict[int, list[dict]], dict]:
    """60 sentences a document in OOD-01's stretches. A section with a sentence that an earlier slice holds, or that
    stands in documents of both rounds, or that makes too long a prompt, is left out whole."""
    halves = split_documents(sections)
    of = {d: k for k, docs in halves.items() for d in docs}
    in_round = {1: set(), 2: set()}
    for s in sections:
        in_round[of[s['doc']]].update(map(text_key, _frames(s)))
    bad = (seen | (in_round[1] & in_round[2])) - {''}
    kept, report = [], Counter(sections_left_out_repeated_text=0, sections_left_out_too_long=0)
    for s in sections:
        if any(text_key(x) in bad for x in _frames(s)):
            report['sections_left_out_repeated_text'] += 1
        elif size(s) > MAX_PROMPT_BYTES:
            report['sections_left_out_too_long'] += 1
        else:
            kept.append(s)
    by = {(s['doc'], s['section']): s for s in kept}
    rows = {1: [], 2: []}
    for st in ood.select_eval_stretches(kept, target_per_doc=PUBLIC_PER_DOC, seed=SEED['public']):
        rows[of[st['doc']]].append(_row(by[st['doc'], st['section']], (st['start'], st['end']), st['source']))
    per = Counter()
    for r in rows[1] + rows[2]:
        per[r['doc']] += r['stretch'][1] - r['stretch'][0]
    report['documents_with_fewer_than_60'] = sum(per[d] < PUBLIC_PER_DOC for d in of)
    return rows, dict(report)


def draw_cues(sections: list[dict], round_2_rows: list[dict], *, seen=frozenset(), others: int = CUE_OTHERS) -> list[dict]:
    """Every hit of the word list in the new public documents (at most 300) and 300 other sentences, one sentence a
    request. Sentences of round 2 are left alone, so that round 2 stays unread; so is text of an earlier slice."""
    taken = {(r['doc'], r['section'], i) for r in round_2_rows for i in range(*r['stretch'])}
    texts = seen | _texts(round_2_rows)
    by = {(s['doc'], s['section']): s for s in sections}
    hits, rest = [], []
    for key in sorted(by):
        for i, text in enumerate(_frames(by[key])):
            if (*key, i) not in taken and text_key(text) not in texts:
                (hits if certainty_hit(text) else rest).append((key, i))
    rng = np.random.default_rng(SEED['cues'])

    def some(pool, n):
        return sorted(pool[int(i)] for i in rng.permutation(len(pool))[:n])
    chosen = [(x, True) for x in some(hits, CUE_HITS)] + [(x, False) for x in some(rest, others)]
    return [{**_row(by[key], (i, i + 1), by[key]['source']), 'hit': hit} for (key, i), hit in chosen]


def _names(obj):
    """Every (document, section) a stored object names, as fields or as a pair at the head of a list."""
    stack = [obj]
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            d, s = x.get('doc', x.get('document', x.get('doc_id'))), x.get('section', x.get('section_id'))
            if isinstance(d, str) and isinstance(s, str):
                yield d, s
            stack.extend(x.values())
        elif isinstance(x, list):
            if len(x) >= 2 and isinstance(x[0], str) and isinstance(x[1], str):
                yield x[0], x[1]
            stack.extend(x)


def _load(path: Path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def private_pool(moves: Path = MOVES) -> tuple[list, dict]:
    """Stretches of discovery sections that nothing stored has read. The mapped order of MV-40 and MV-56 gives the
    pool; what they opened, what MV-78 left out, MV-78 itself and every section any other stored file names goes."""
    moves = Path(moves)
    held = {m: _load(moves / f'{m}-r313/freeze.json') for m in ('mv40', 'mv56', 'mv33', 'mv42', 'mv43', 'mv51', 'mv37')}
    orders = [p for p in sorted(moves.glob('mv40-r313*/freeze.json')) + [moves / 'mv56-r313/freeze.json']]
    opened = set()
    for p in orders:
        found = _load(p)['discovery']
        opened |= {v3._stretch_tuple(x)[0] for x in found['order'][:found['drawn']]}
    docs = ({x['key'][0] for x in held['mv33']['sections']} | {x['section'][0] for x in held['mv40']['test']['order']}
            | v3._extract_mv42_docs(held['mv42']) | {x['document'] for x in held['mv43']['sections']})
    secs = opened | {tuple(x['section']) for m in ('mv51', 'mv37') for x in held[m]['sections']}
    for m in CLOSED_SLICES:
        secs |= {k for k, _, _ in v3._load_sections_jsonl_stretches(moves / m / 'sections.jsonl')}
    order = [v3._stretch_tuple(x) for m in ('mv40', 'mv56') for x in held[m]['discovery']['order']]
    left = [x for x in dict.fromkeys(order) if x[0][0] not in docs and x[0] not in secs]
    pool, named = {x[0] for x in left}, {}
    for p in sorted(moves.rglob('*')):
        rel = p.relative_to(moves)
        if p.suffix not in ('.json', '.jsonl') or p in orders or rel.parts[0].startswith('mv127') or not p.is_file():
            continue
        with p.open(encoding='utf-8') as f:
            objs = (json.loads(line) for line in f if line.strip()) if p.suffix == '.jsonl' else iter([json.load(f)])
            hit = {k for o in objs for k in _names(o) if k in pool}
        if hit:
            named[str(rel)] = len(hit)
            secs |= hit
    rest = [x for x in left if x[0] not in secs]

    def count(its):
        per = Counter()
        for k, a, b in its:
            per[k[0]] += b - a
        return dict(documents=len(per), sections=len({k for k, _, _ in its}), sentences=sum(per.values()),
                    sentences_per_document=sorted(per.values(), reverse=True))
    return rest, dict(named_by_other_files=named, before_the_scan=count(left), unread=count(rest))


def draw_private(pool) -> dict[int, list]:
    """At most 110 sentences a document and round, whole stretches, each section in one round only."""
    by = defaultdict(lambda: defaultdict(list))
    for key, a, b in pool:
        by[key[0]][key].append((key, a, b))
    rng, out = np.random.default_rng(SEED['private']), {1: [], 2: []}
    for doc in sorted(by):
        keys, have = sorted(by[doc]), {1: 0, 2: 0}
        for i in rng.permutation(len(keys)):
            its = by[doc][keys[int(i)]]
            n = sum(b - a for _, a, b in its)
            k = 1 if have[1] <= have[2] else 2
            k = k if have[k] + n <= PRIVATE_PER_DOC else 3 - k
            if have[k] + n <= PRIVATE_PER_DOC:
                have[k] += n
                out[k] += its
    return {k: sorted(v) for k, v in out.items()}


def check_isolation(moves: Path, docs: set[str]) -> dict:
    """MV-122's guard: ids only, refused if one of the 29 ``test_half`` documents or of MV-33 is among ``docs``."""
    test = {s['section'][0] for s in _load(Path(moves) / 'mv40-r313/freeze.json')['test']['order']}
    if len(test) != mv122.EXPECTED_TEST_HALF_DOCS:
        raise SystemExit(f'refused: expected {mv122.EXPECTED_TEST_HALF_DOCS} locked test_half documents, found {len(test)}')
    mv33 = {s['key'][0] for s in _load(Path(moves) / 'mv33-r313/freeze.json')['sections']}
    mv122.assert_isolation(set(docs), test, mv33)
    return dict(documents=len(docs), test_half_docs_checked=len(test), test_half_docs_overlap=0, mv33_docs_overlap=0)


def rule_rows() -> list[dict]:
    return [{'doc': f'rule-{k:02d}', 'section': 'sentence', 'area': 'synthetic', 'use': 'main', 'heading': None,
             'paragraphs': [{'text': x['text'], 'frame': [x['text']]}], 'stretch': [0, 1], 'source': 'synthetic'}
            for k, x in enumerate(RULE_CHECK)]


def mark_rows() -> list[dict]:
    return [{'doc': f'mark-{k:02d}', 'section': 'sentence', 'area': 'synthetic', 'use': 'main', 'heading': None,
             'paragraphs': [{'text': x['text'], 'frame': [x['text']]}], 'stretch': [0, 1], 'source': 'synthetic',
             'mark': x['mark']} for k, x in enumerate(MARK_CHECK)]


def human_rows(abstracts: list[dict]) -> list[dict]:
    """CSAbstruct: each abstract is its own document (the file's ``abstract_id`` is the same for all)."""
    return [{'doc': f'csab-{k:03d}', 'section': 'abstract', 'area': 'csabstruct', 'use': 'main', 'heading': 'Abstract',
             'paragraphs': [{'text': ' '.join(x['sentences']), 'frame': x['sentences']}],
             'stretch': [0, len(x['sentences'])], 'source': 'csabstruct', 'human': x['labels']}
            for k, x in enumerate(abstracts)]


# --- Step 1: the freeze -------------------------------------------------------------------------------------------

_CODE = ('closed_labelling', 'candidate_test', 'd112_v3_scheme', 'd114_atomic_scheme', 'd116_public_ood_eval',
         'd119_mv122_production_checkpoint', 'd132_definition_round', 'moves_targets', 'moves_zones', 'open_labels')


def code_hashes() -> dict[str, str]:
    files = [REPO / 'experiments' / f'{n}.py' for n in _CODE] + [REPO / 'service' / f'{n}.py' for n in
                                                                  ('network_guard', 'segment')]
    return {str(p.relative_to(REPO)): _sha(p.read_bytes()) for p in files}


def wording_hashes() -> dict[str, str]:
    """Digest of every prompt on one invented section, so that a change of a word anywhere is refused."""
    view = {'doc': 'd', 'section': 's', 'heading': 'Invented', 'paragraphs': [
        {'text': 'The valve opened. It closed later.', 'frame': ['The valve opened.', 'It closed later.']}]}
    arms = build_arms()
    out = {f'arm {a}': _sha(role_prompt(a, view, (0, 2), arms).encode()) for a in arms}
    out |= {f"mark {m['name']}": _sha(v3.build_mark_prompt(view, (0, 2), m).encode())
            for m in [*seven_marks(), CERTAINTY_MARK]}
    out |= {f'mark {name} N': _sha(v3.build_mark_prompt(view, (0, 2), its['N']).encode())
            for name, its in mark_candidates().items()}
    return out | {'mark check': _sha(_json_bytes(MARK_CHECK)), 'rule check': _sha(_json_bytes(RULE_CHECK)),
                  'pair table': _sha(_json_bytes(PAIR_TABLE)),
                  'corrections': _sha(_json_bytes(CORRECTIONS)), 'word list': _sha((_CERTAIN.pattern + _DENIED.pattern).encode())}


def _count(rows) -> dict:
    out = {}
    for src in sorted({r['source'] for r in rows}):
        its = [r for r in rows if r['source'] == src]
        out[src] = dict(documents=len({r['doc'] for r in its}), sections=len({(r['doc'], r['section']) for r in its}),
                        sentences=sum(r['stretch'][1] - r['stretch'][0] for r in its))
    return out


def _earlier_text(moves: Path) -> tuple[set[str], dict]:
    """Every sentence of OOD-01's documents and every sentence a closed slice had labelled."""
    old = {text_key(s) for r in load_rows(OOD01 / 'sections.jsonl') for s in _frames(r)} - {''}
    labelled = set().union(*(_texts(load_rows(Path(moves) / m / 'sections.jsonl')) for m in CLOSED_SLICES))
    return old | labelled, dict(ood01_sentences=len(old), closed_slice_sentences=len(labelled))


def _seconds() -> dict[str, dict[str, float]]:
    """Mean seconds a job of MV-78, by reader and kind."""
    out = {}
    for name, key in (('qwen', 'A'), ('gemma', 'B')):
        t = defaultdict(list)
        for r in load_rows(MOVES / f'mv78-r313/run/requests-{key}.jsonl'):
            if r.get('event') == 'job':
                t['role' if r['task'] == 'roles' else 'mark'].append(r['seconds'])
        out[name] = {k: round(sum(v) / len(v), 2) for k, v in t.items()}
    return out


def freeze(out: Path = DEFAULT_OUT, public: Path = DEFAULT_PUBLIC, record: Path = DEFAULT_RECORD, moves: Path = MOVES) -> dict:
    """Draw, write the private files once and the tracked record. No request, no figure, no text in the record."""
    out, public = Path(out), Path(public)
    if (out / 'run').exists():
        raise SystemExit('refused: a run exists; the freeze comes before it')
    manifest = _load(public / 'manifest.json')
    if _sha((public / 'sections.jsonl').read_bytes()) != manifest['sections_sha256']:
        raise SystemExit('refused: the public sections differ from their manifest')
    old_ids = {re.sub(r'v\d+$', '', str(d['source_id'])) for d in _load(OOD01 / 'manifest.json')['documents']}
    if old_ids & {re.sub(r'v\d+$', '', str(d['source_id'])) for d in manifest['documents']}:
        raise SystemExit('refused: a document of OOD-01 is among the new ones')
    sections = load_rows(public / 'sections.jsonl')
    seen, seen_counts = _earlier_text(moves)
    rows, report = draw_public(sections, seen)

    pool, pool_report = private_pool(moves)
    drawn = draw_private(pool)
    keys = sorted({x[0] for k in drawn for x in drawn[k]})
    isolation = check_isolation(moves, {k[0] for k in keys})  # before any private text is opened
    pinned, _, mapped, paths = mz._stage_setup(Path(moves).parent, Path(moves) / 'zones2-r313', None, mz.GATE_2)
    area, views = mz.areas_of(paths['frame.jsonl']), ol._checked_views(Path(moves).parent, pinned, mapped, keys)
    repeated = 0
    for k in (1, 2):
        for key, a, b in drawn[k]:
            view = {**views[key], 'doc': key[0], 'section': key[1], 'area': area[key[0]]}
            if any(text_key(s) in seen for s in _frames(view)[a:b]) or prompt_bytes(view) > MAX_PROMPT_BYTES:
                repeated += 1
                continue
            rows[k].append(_row(view, (a, b), 'private'))
    cues = draw_cues(sections, rows[2], seen=seen)
    texts, cue_texts = {k: _texts(rows[k]) for k in rows}, _texts(cues)
    overlap = dict(round_1_and_earlier=len(texts[1] & seen), round_2_and_earlier=len(texts[2] & seen),
                   round_1_and_round_2=len(texts[1] & texts[2]), cues_and_earlier=len(cue_texts & seen),
                   cues_and_round_2=len(cue_texts & texts[2]))
    if any(overlap.values()):
        raise SystemExit(f'refused: sentence overlap {overlap}')

    raw = CSABSTRUCT_DEV.read_bytes()
    if _sha(raw) != CSABSTRUCT_DEV_SHA256:
        raise SystemExit('refused: CSAbstruct dev differs from its recorded sha256')
    human = human_rows([json.loads(x) for x in raw.decode('utf-8').splitlines() if x.strip()])
    files = {'arms.json': arms_bytes(), 'rulecheck.jsonl': row_bytes(rule_rows()), 'round-1.jsonl': row_bytes(rows[1]),
             'round-2.jsonl': row_bytes(rows[2]), 'csabstruct.jsonl': row_bytes(human), 'cues.jsonl': row_bytes(cues),
             'marks.json': marks_bytes(), 'markcheck.jsonl': row_bytes(mark_rows())}
    moved = sorted(n for n, want in HELD_SHA256.items() if _sha(files[n]) != want)
    if moved:
        raise SystemExit(f'refused: {moved} differ from the earlier freezes; an amendment draws nothing again')
    sha = {name: put(out / name, data) for name, data in files.items()}
    for name in files:
        if name.endswith('.jsonl'):
            cl.Sections(out / name, {'roles': [], 'marks': []})  # the house reader accepts every file

    jobs = {s: Counter('mark' if j['task'] in MARK_TASKS else 'role' for j in build_jobs(s, load_rows(out / STAGE_FILE[s])))
            for s in (*ROUND_1_STAGES, *ROUND_2_STAGES)}
    sec = _seconds()
    minutes = {r: {k: round(sum(jobs[s][kind] * sec[r][kind] for s in stages for kind in kinds) / 60)
                   for k, stages, kinds in (('round_1', ROUND_1_STAGES, ('role', 'mark')),
                                            ('round_2', ROUND_2_STAGES, ('role', 'mark')),
                                            ('repair_1', ROLE_STAGES[1], ('role',)), ('repair_2', ROLE_STAGES[2], ('role',)))}
               for r in READERS}
    obj = {
        'status': 'frozen', 'row': 'MV-127', 'decision': 'D-132', 'amendment': 'D-134, D-140',
        'gate': 'd132_definition_round', 'provisional': True, 'not_a_gate_pass': True,
        'basis': 'LLM-built wording, sentences and rules; no expert or operator judgment.',
        'requests_sent': 0, 'gpu_used': False, 'cloud_spend_usd': 0.0, 'step2_run': False,
        'step2_precondition': 'An independent D-034 audit of this freeze is recorded as passed and the pull request is '
                              'merged. Round 2 needs its own amendment record with its own D-034 audit.',
        'arms': {'P': 'v3, byte for byte', 'M': 'v3 without the contradicting clauses, with the 1(c) tie-breakers',
                 'C': 'section B of the advice, corrected'},
        'mark_candidates': {name: 'P: v3, byte for byte. N: P with one added rule in the question and in the no text, and '
                                  'two near misses' for name in MARK_ADDED},
        'stored_mark_figures': STORED,
        'readers': READERS, 'decoding': dict(temperature=0, max_tokens=MAX_TOKENS, attempts=ATTEMPTS, chunk=CHUNK),
        'invalid_reading': 'A request that does not parse is asked in halves, then sentence by sentence. Too few answers '
                           'end the round. A reader that does not repeat reads the role requests of the round once more. '
                           'Still invalid: M after round 1, the best of round 1 after round 2, as not measured.',
        'seeds': SEED, 'bootstrap_draws': DRAWS, 'bars': BARS,
        'public_text': dict(documents=manifest['n_documents'], licences=manifest['license_counts'],
                            strata=manifest['stratum_counts'], **report),
        'private_pool': pool_report, 'private_stretches_left_out_repeated_or_too_long': repeated, 'isolation': isolation,
        'earlier_text': seen_counts, 'sentence_overlap': overlap,
        'population': {'round_1': _count(rows[1]), 'round_2': _count(rows[2]), 'csabstruct': _count(human)['csabstruct'],
                       'rule_check': len(RULE_CHECK), 'mark_check': dict(Counter(x['mark'] for x in MARK_CHECK)),
                       'cues': dict(hits=sum(c['hit'] for c in cues), others=sum(not c['hit'] for c in cues))},
        'jobs_a_reader': {s: dict(c) for s, c in jobs.items()}, 'mv78_seconds_a_job': sec, 'estimated_minutes': minutes,
        'step2_commands': step2_commands(minutes), 'sha256': sha,
        'public_sha256': {n: _sha((public / n).read_bytes()) for n in ('manifest.json', 'sections.jsonl')},
        'wording_sha256': wording_hashes(), 'code_sha256': code_hashes()}
    data = _json_bytes(obj)
    Path(record).parent.mkdir(parents=True, exist_ok=True)
    Path(record).write_bytes(data)
    return dict(record_sha256=_sha(data), sha256=sha, population=obj['population'], sentence_overlap=overlap,
                public_text=obj['public_text'], private_pool=pool_report, jobs=obj['jobs_a_reader'], minutes=minutes)


def check_hashes(out: Path, record: Path, public: Path = DEFAULT_PUBLIC) -> dict:
    held = _load(record)
    for name, want in held['sha256'].items():
        if not (Path(out) / name).is_file() or _sha((Path(out) / name).read_bytes()) != want:
            raise SystemExit(f'refused: {name} is missing or differs from the record')
    for name, want in held['public_sha256'].items():
        if not (Path(public) / name).is_file() or _sha((Path(public) / name).read_bytes()) != want:
            raise SystemExit(f'refused: public {name} is missing or differs from the record')
    for what, now in (('code_sha256', code_hashes()), ('wording_sha256', wording_hashes())):
        changed = sorted(k for k in {*held[what], *now} if held[what].get(k) != now.get(k))
        if changed:
            raise SystemExit(f'refused: {changed} differ from the record')
    for name, now in (('arms.json', arms_bytes()), ('marks.json', marks_bytes())):
        if held['sha256'].get(name) != _sha(now):
            raise SystemExit(f'refused: {name} differs from the wording in the code')
    return dict(ok=True, files=len(held['sha256']), record_sha256=_sha(Path(record).read_bytes()))


def verify_freeze(out: Path = DEFAULT_OUT, record: Path = DEFAULT_RECORD, public: Path = DEFAULT_PUBLIC,
                  moves: Path = MOVES) -> dict:
    """Recompute every hash and the isolation from document ids; refuse on any difference."""
    got = check_hashes(out, record, public)
    docs = {r['doc'] for n in ('round-1.jsonl', 'round-2.jsonl') for r in load_rows(Path(out) / n)
            if r['source'] == 'private'}
    return got | {'isolation': check_isolation(moves, docs)}


# --- Step 2: the readers ------------------------------------------------------------------------------------------

CANDIDATE_TASKS = tuple(f'{name}:{w}' for name in MARK_ADDED for w in 'PN')
MARK_TASKS = ('signposting', 'certainty', *CANDIDATE_TASKS)


def mark_texts() -> dict[str, dict]:
    """The wording behind every mark task."""
    return {'signposting': next(m for m in seven_marks() if m['name'] == 'signposting_or_metadiscourse'),
            'certainty': CERTAINTY_MARK,
            **{f'{name}:{w}': m for name, its in mark_candidates().items() for w, m in its.items()}}


def _candidate_tasks(stage: str, rows: list[dict], units: list) -> list[list[str]]:
    """P and N of each mark for every chunk, in an order drawn by seed, half of the chunks each way for each mark. A
    check sentence is asked for its own mark only."""
    rng, out = np.random.default_rng(SEED['mark_order']), [[] for _ in units]
    for name in MARK_ADDED:
        its = [u for u, (k, _) in enumerate(units) if stage == 'marks' or rows[k]['mark'] == name]
        for u, turn in zip(its, rng.permutation(np.arange(len(its)) % 2)):
            out[u] += [f'{name}:{w}' for w in ('NP' if turn else 'PN')]
    return out


def build_jobs(stage: str, rows: list[dict], best: str = 'C') -> list[dict]:
    """One job a request, the same list for both readers. The arms of a chunk follow each other in an order drawn by
    seed, balanced over all orders; a tenth of the chunks is read again in every arm after the first pass."""
    arms = {'round2': ('P', best, 'C2'), 'rulecheck2': ('C2',), 'csabstruct2': ('C2',), 'cues': ()}.get(stage, ('P', 'M', 'C'))
    units = [(k, (a + i, a + j)) for k, (a, b) in enumerate(r['stretch'] for r in rows) for i, j in mz.chunks(b - a, CHUNK)]
    orders = list(itertools.permutations(arms))
    which = np.random.default_rng(SEED['order']).permutation(np.arange(len(units)) % len(orders))
    asked = (_candidate_tasks(stage, rows, units) if stage in ('marks', 'markcheck') else [orders[k] for k in which])
    main = stage in ('round1', 'round2')
    extra = ['signposting'] if main else ['certainty'] if stage == 'cues' else []
    again = (sorted(np.random.default_rng(SEED['again']).permutation(len(units))[:-(-len(units) // 10)])
             if main or stage == 'marks' else [])
    out = []
    for pas, places in (('first', range(len(units))), ('again', again)):
        for u in places:
            for task in [*asked[u], *(extra if pas == 'first' else [])]:
                out.append(dict(job_key=f'{pas}:{int(u)}:{task}', stage=pas, unit=int(u), task=task, row=units[u][0],
                                chunk=list(units[u][1])))
    return out


def check_model(reader: str, model: str) -> str:
    if reader not in READERS or not re.fullmatch(r'c[02]\.' + re.escape(READERS.get(reader, '')), model or ''):
        raise SystemExit(f'refused: {model!r} is not {reader} on c0 or c2; pass "$GQ_MODEL" of the lease')
    return model


def returned_model(reader: str, model: str) -> str:
    """What the gateway names in its reply, from all stored journals of MV-63 to MV-78: Gemma's alias as asked, and for
    Qwen on either card the bare name."""
    return model if reader == 'gemma' else 'qwen3.8-27b'


def load_journal(path: Path) -> tuple[dict[str, dict], list[dict]]:
    """(job key -> record, headers). A last line without its end was cut by a kill and is dropped."""
    data = Path(path).read_bytes() if Path(path).is_file() else b''
    records = [json.loads(x) for x in data[:data.rfind(b'\n') + 1].split(b'\n') if x.strip()]
    return ({r['job_key']: r for r in records if r['event'] == 'job'}, [r for r in records if r['event'] == 'header'])


def _journal_path(out: Path, stage: str, reader: str, repair: bool = False) -> Path:
    return Path(out) / 'run' / f"{stage}-{reader}{'-repair' if repair else ''}.jsonl"


def _request(client, reader: str, model: str, prompt: str, parse, n: int, pause: float, log: dict) -> list:
    """The answers of one request after at most three attempts; None where a line did not parse. If no attempt got a reply
    and the gateway is silent too, the reading stops; if the gateway answers, the request counts as not parsed."""
    answer, replied = [None] * n, False
    for attempt in range(1, ATTEMPTS + 1):
        log['requests'] += 1
        try:
            resp = client.chat(model, prompt, max_tokens=MAX_TOKENS, timeout=TIMEOUT)
        except d114._TransientError as exc:
            log['error'] = str(exc)
            time.sleep(pause * attempt)
            continue
        replied = True
        if resp.get('text') is not None and resp.get('model') != returned_model(reader, model):
            raise SystemExit(f"stopped: asked {model}, the gateway returned {resp.get('model')!r}")
        log['seconds'] += resp.get('seconds') or 0.0
        log['finish_reason'], log['cut'] = resp.get('finish_reason'), log['cut'] or bool(resp.get('cut'))
        answer = parse(resp.get('text') or '', n)
        if None not in answer:
            break
    if not replied:
        try:
            client.chat(model, PING, max_tokens=16, timeout=TIMEOUT)
        except d114._TransientError as exc:
            raise SystemExit(f'stopped: the gateway gives no reply ({exc}); run the command again to resume') from None
    return answer


def _ask(request, chunk: tuple[int, int]) -> tuple[list, str]:
    """D-140 item 1: a request that does not parse is asked in two halves, a half that fails sentence by sentence. What
    still fails is None. ``request`` takes a chunk."""
    a, b = chunk
    answer = request((a, b))
    if None not in answer:
        return answer, 'ok'
    if b - a == 1:
        return [None], 'unanswered'
    labels = []
    for i, j in mz.chunks(b - a, (b - a + 1) // 2):
        half = request((a + i, a + j))
        if None in half:
            half = [request((a + k, a + k + 1))[0] for k in range(i, j)] if j - i > 1 else [None]
        labels += half
    return labels, 'split'


def read_stage(out: Path, stage: str, reader: str, model: str, arms: dict, *, client=None, pause: float = 2.0,
               best: str = 'C', repair: bool = False) -> dict:
    """Ask every open job, or for a repair reading every role job, into its own file. Resumable: a job is stored once it is
    final, so a stop loses at most the job it was in. The journal holds answers and counts, no text."""
    check_model(reader, model)
    lease = d114._active_lease_id()
    if not lease:
        raise SystemExit('refused: an active gq lease is needed')
    rows = load_rows(Path(out) / STAGE_FILE[stage])
    jobs = [j for j in build_jobs(stage, rows, best) if not (repair and j['task'] in MARK_TASKS)]
    marks = mark_texts()
    client = client or d114.LocalClient()
    length = client.probe_model(model).get('max_model_len')
    journal = _journal_path(out, stage, reader, repair)
    done = load_journal(journal)[0]
    if journal.is_file():
        data = journal.read_bytes()
        if not data.endswith(b'\n'):  # a kill cut the last line; nothing may be appended to it
            os.truncate(journal, data.rfind(b'\n') + 1)
    d114._append_jsonl(journal, dict(event='header', stage=stage, reader=reader, model=model, lease_id=lease, repair=repair,
                                     max_model_len=length, started_at=d114._utc_now()))
    for job in jobs:
        if job['job_key'] in done:
            continue
        view, task, mark = rows[job['row']], job['task'], job['task'] in MARK_TASKS
        log = dict(requests=0, seconds=0.0, error=None, finish_reason=None, cut=False)

        def prompt(chunk):
            return v3.build_mark_prompt(view, chunk, marks[task]) if mark else role_prompt(task, view, chunk, arms)

        def request(chunk):
            return _request(client, reader, model, prompt(chunk), v3.parse_marks if mark else
                            lambda t, k: v3.parse_roles(t, k, ROLES), chunk[1] - chunk[0], pause, log)
        labels, status = _ask(request, tuple(job['chunk']))
        log['seconds'] = round(log['seconds'], 3)
        done[job['job_key']] = record = {**job, 'event': 'job', 'status': status, 'labels': labels, **log, 'model': model,
                                         'lease_id': lease, 'prompt_bytes': len(prompt(tuple(job['chunk'])).encode('utf-8'))}
        d114._append_jsonl(journal, record)
    its = [done[j['job_key']] for j in jobs]
    status = Counter(r['status'] for r in its)
    return dict(stage=stage, reader=reader, model=model, lease_id=lease, repair=repair, jobs=len(jobs),
                **{k: status[k] for k in ('ok', 'split', 'unanswered')},
                split_by_task=dict(sorted(Counter(r['task'] for r in its if r['status'] == 'split').items())),
                sentences_unanswered=sum(x is None for r in its for x in r['labels']))


def _read_jobs(out: Path, stage: str, reader: str, rows: list[dict], best: str = 'C') -> list[tuple[dict, dict]]:
    """Every job of a stage with its stored answer. After a repair reading only the new role answers count (D-140). A
    reading that is not finished is refused, so that it cannot pass for an invalid one."""
    path, fixed = _journal_path(out, stage, reader), _journal_path(out, stage, reader, True)
    old, new, its = load_journal(path)[0], load_journal(fixed)[0], []
    for job in build_jobs(stage, rows, best):
        again = fixed.is_file() and job['task'] not in MARK_TASKS
        rec = (new if again else old).get(job['job_key'])
        if rec is None:
            raise SystemExit(f'refused: {(fixed if again else path).name} is not finished; run the same command again')
        its.append((job, rec))
    return its


def load_answers(out: Path, stages, reader: str, rows: list[dict], best: str = 'C') -> tuple[dict, dict]:
    """(first reading, second reading): unit -> task -> codes. A sentence without an answer is -1."""
    got = {'first': defaultdict(dict), 'again': defaultdict(dict)}
    for stage in stages:
        for job, rec in _read_jobs(out, stage, reader, rows, best):
            labels = rec['labels']
            if job['task'] in MARK_TASKS:
                labels = [{'yes': 1, 'no': 0}.get(x) for x in labels]  # unsure counts as no answer
            got[job['stage']][job['unit']][job['task']] = [-1 if x is None else int(x) for x in labels]
    return dict(got['first']), dict(got['again'])


def split_requests(out: Path, stage: str, rows: list[dict], best: str = 'C') -> tuple[dict, dict[str, np.ndarray]]:
    """How many requests were asked in parts, for each wording and reader, both passes; and for each wording the sentences
    of the first pass that no such request touched."""
    counts, whole = defaultdict(dict), defaultdict(list)
    for who in READERS:
        sentences = defaultdict(list)
        for job, rec in _read_jobs(out, stage, who, rows, best):
            task, is_split = job['task'], rec['status'] == 'split'
            counts[task][who] = counts[task].get(who, 0) + is_split
            if job['stage'] == 'first':
                sentences[task] += [(job['unit'], not is_split)] * (job['chunk'][1] - job['chunk'][0])
        for task, its in sentences.items():
            whole[task].append([ok for _, ok in sorted(its, key=lambda x: x[0])])
    return dict(counts), {task: np.logical_and.reduce(its) for task, its in whole.items()}


# --- Step 2: the measures -----------------------------------------------------------------------------------------

class Sample:
    """Two readers' role codes for the same sentences in several arms, with the document and source of each sentence."""

    def __init__(self, docs, sources, roles: dict[str, tuple[np.ndarray, np.ndarray]]):
        self.doc_names, self.doc = np.unique(np.asarray(docs), return_inverse=True)
        self.source, self.roles = np.asarray(sources), roles
        self.complete = np.logical_and.reduce([(x >= 0) for pair in roles.values() for x in pair])
        self.coverage = float(self.complete.mean()) if len(self.complete) else 0.0

    def confusion(self, arm: str, keep=None) -> np.ndarray:
        """(document, gemma, qwen) counts over the complete sentences."""
        keep = self.complete if keep is None else self.complete & keep
        a, b = self.roles[arm]
        out = np.zeros((len(self.doc_names), 9, 9))
        np.add.at(out, (self.doc[keep], a[keep], b[keep]), 1.0)
        return out

    def weights(self, draws: int, seed: int) -> np.ndarray:
        """Whole documents drawn with replacement inside each source; one matrix serves every arm."""
        rng, out = np.random.default_rng(seed), np.zeros((draws, len(self.doc_names)))
        source = np.empty(len(self.doc_names), dtype=object)
        source[self.doc] = self.source
        for s in sorted(set(source)):
            its = np.flatnonzero(source == s)
            pick = rng.integers(0, len(its), size=(draws, len(its)))
            for k in range(len(its)):
                out[:, its[k]] = (pick == k).sum(1)
        return out


def pooled(sample: Sample, arm: str) -> np.ndarray:
    return sample.confusion(arm).sum(0)


def kappas(conf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cohen's kappa of (..., 9, 9) counts: over all roles, and for each role against the rest. NaN if undefined."""
    n = conf.sum((-1, -2))
    a, b, both = conf.sum(-1), conf.sum(-2), np.diagonal(conf, axis1=-2, axis2=-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        chance = (a * b).sum(-1) / n ** 2
        overall = np.where(chance < 1, (both.sum(-1) / n - chance) / (1 - chance), np.nan)
        m = n[..., None]
        expected = (a * b + (m - a) * (m - b)) / m ** 2
        roles = np.where(expected < 1, ((m - a - b + 2 * both) / m - expected) / (1 - expected), np.nan)
    return overall, roles


def _num(x):
    return None if x is None or not math.isfinite(x) else round(float(x), 6)


def _ci(series) -> list[float] | None:
    series = np.asarray(series, float)
    series = series[np.isfinite(series)]
    return [_num(x) for x in np.percentile(series, [2.5, 97.5])] if len(series) else None


def label_state(kappa, low) -> str:
    if kappa is None or not math.isfinite(kappa) or kappa < BARS['label_weak']['kappa']:
        return 'fail'
    good = kappa >= BARS['label_pass']['kappa'] and low is not None and low >= BARS['label_pass']['low']
    return 'pass' if good else 'weak'


def largest_pair(conf: np.ndarray, role: str) -> tuple[list[str], float]:
    """The role this one is most often confused with, and that pair's share of all its disagreements."""
    r = NAMES.index(role)
    against = conf[r] + conf[:, r]
    against[r] = 0
    k = int(against.argmax())
    return [role, NAMES[k]], float(against[k] / against.sum()) if against.sum() else 0.0


REPORTED_PAIRS = tuple([(BACKGROUND, r) for r in ROLES[:7]]
                       + [(LIMIT, FINDING), (EXPLAIN, FINDING), (COMPARE, FINDING), (DEFINE, METHOD)])


def measure(sample: Sample, *, draws: int = DRAWS, seed: int = SEED['bootstrap'], keep=None) -> dict:
    """Agreement of the two readers in every arm, and every difference between arms on the same draws."""
    w = sample.weights(draws, seed)
    point, boot, out = {}, {}, {'arms': {}, 'difference': {}}
    for arm in sample.roles:
        per_doc = sample.confusion(arm, keep)
        conf = per_doc.sum(0)
        point[arm] = kappas(conf)
        boot[arm] = kappas((w @ per_doc.reshape(len(per_doc), 81)).reshape(-1, 9, 9))
        n = conf.sum()
        share = dict(gemma=conf.sum(1) / max(n, 1), qwen=conf.sum(0) / max(n, 1))
        roles = {}
        for k, name in enumerate(NAMES):
            ci = _ci(boot[arm][1][:, k])
            kap = _num(point[arm][1][k])
            roles[name] = dict(kappa=kap, ci95=ci, state=label_state(kap, ci and ci[0]), both=int(conf[k, k]),
                               only_gemma=int(conf[k].sum() - conf[k, k]), only_qwen=int(conf[:, k].sum() - conf[k, k]),
                               share_gemma=_num(share['gemma'][k]), share_qwen=_num(share['qwen'][k]))
        out['arms'][arm] = dict(
            sentences=int(n), overall=dict(kappa=_num(point[arm][0]), ci95=_ci(boot[arm][0])), roles=roles,
            largest_pair={r: largest_pair(conf, r) for r in ROLES},
            pairs_per_1000=[dict(pair=[a, b], gemma_first=_num(1000 * conf[NAMES.index(a), NAMES.index(b)] / max(n, 1)),
                                 qwen_first=_num(1000 * conf[NAMES.index(b), NAMES.index(a)] / max(n, 1)))
                            for a, b in REPORTED_PAIRS])
    for new, old in itertools.permutations(sample.roles, 2):
        out['difference'][f'{new}-{old}'] = dict(
            overall=dict(point=_num(point[new][0] - point[old][0]), ci95=_ci(boot[new][0] - boot[old][0])),
            roles={r: dict(point=_num(point[new][1][k] - point[old][1][k]), ci95=_ci(boot[new][1][:, k] - boot[old][1][:, k]))
                   for k, r in enumerate(NAMES)})
    return out


def merge_roles(codes: np.ndarray, mapping: dict[str, str]) -> np.ndarray:
    """A merge by mapping on stored answers; no new reading."""
    table = np.arange(10)  # place 9 is -1, no answer
    table[9] = -1
    for old, new in mapping.items():
        table[NAMES.index(old)] = NAMES.index(new)
    return table[codes]


# --- Step 2: the guards -------------------------------------------------------------------------------------------

def collapse_guard(p_gemma, p_qwen, new_gemma, new_qwen) -> list[str]:
    """Agreement bought by collapsing labels: shares of the nine codes under P and under the new wording."""
    trips, p_mean, new_mean = [], (p_gemma + p_qwen) / 2, (new_gemma + new_qwen) / 2
    for k, name in enumerate(NAMES):
        if name not in ('other', BACKGROUND) and new_mean[k] < BARS['guard_role_share_of_P_least'] * p_mean[k]:
            trips.append(f'{name} fell below half of its share under P')
    for who, share in (('gemma', new_gemma), ('qwen', new_qwen)):
        trips += [f'{NAMES[k]} is above 45 % for {who}' for k in range(1, 9) if share[k] > BARS['guard_role_share_most']]
    if new_mean[0] > BARS['guard_other_mean_most']:
        trips.append('other is above 5 % on average')

    def spread(share):
        share = share[share > 0]
        return math.exp(-(share * np.log(share)).sum())
    for who, old, new in (('gemma', p_gemma, new_gemma), ('qwen', p_qwen, new_qwen)):
        if spread(new) < (1 - BARS['guard_spread_fall_most']) * spread(old):
            trips.append(f'the spread of roles fell by more than 10 % for {who}')
    return trips


def became_background(sample: Sample, arm: str) -> dict:
    """How many sentences the readers disagreed on under P and both call background under this wording. Reported beside,
    deciding nothing: the collapse guard does not see agreement bought this way."""
    (p, q), (a, b), k = sample.roles['P'], sample.roles[arm], NAMES.index(BACKGROUND)
    apart = sample.complete & (p != q)
    return dict(disagreed_under_P=int(apart.sum()), now_both_background=int((apart & (a == k) & (b == k)).sum()))


HUMAN_MAP = {'background': {BACKGROUND}, 'method': {METHOD}, 'result': {FINDING, COMPARE, EXPLAIN}}


def human_trips(change, ci) -> bool:
    """The share of answers that match the crowd label fell by more than 0.03, or its interval lies wholly below 0."""
    return change is None or ci is None or change < -BARS['guard_human_match_fall_most'] or ci[1] < 0


def human_report(sample: Sample, human: np.ndarray, draws: int, seed: int) -> dict:
    """Matches with CSAbstruct's crowd labels, for each reader and arm, and the change against P."""
    codes = {h: [NAMES.index(r) for r in its] for h, its in HUMAN_MAP.items()}
    scored = np.isin(human, list(codes)) & sample.complete
    w, out = sample.weights(draws, seed), {'sentences': int(scored.sum()), 'readers': {}}

    def per_doc(values):
        return np.bincount(sample.doc, weights=values, minlength=len(sample.doc_names))
    n = per_doc(scored.astype(float))
    for i, who in enumerate(READERS):
        hits = {arm: scored & np.logical_or.reduce([(human == h) & np.isin(x[i], c) for h, c in codes.items()])
                for arm, x in sample.roles.items()}
        with np.errstate(divide='ignore', invalid='ignore'):
            share = {a: h.sum() / max(scored.sum(), 1) for a, h in hits.items()}
            boot = {a: (w @ per_doc(h.astype(float))) / (w @ n) for a, h in hits.items()}
        out['readers'][who] = {a: dict(share=_num(share[a]), change=_num(share[a] - share['P']), ci95=_ci(boot[a] - boot['P']))
                               for a in hits}
    out['set_aside'] = {h: {who: {a: {NAMES[k]: int(v) for k, v in enumerate(np.bincount(
        x[i][(human == h) & sample.complete], minlength=9)) if v} for a, x in sample.roles.items()}
        for i, who in enumerate(READERS)} for h in ('objective', 'other')}
    return out


# --- the one rule -------------------------------------------------------------------------------------------------

def _above(x, bar) -> bool:
    return x is not None and math.isfinite(x) and x > bar


def validity(answered: dict[str, float], repeated: dict[str, float | None], repaired=()) -> dict:
    """Is the reading of a round valid, why not, and who reads again (D-140). Too few answers: nobody, it would fail in the
    same way. A reader that does not repeat: once. ``repaired``: the readers that have read again in this round; every
    reader with that cause was named together, so there is no further repair."""
    few = [part for part, x in answered.items() if not x >= BARS['O4_answered_least']]
    low = [who for who, x in repeated.items() if x is None or not x >= BARS['O4_self_repeat_least']]
    return dict(valid=not few and not low,
                causes=[f'too few sentences answered: {part}' for part in few]
                + [f'too few roles repeated: {who}' for who in low],
                repair=[] if few or repaired else low)


def _is_valid(facts: dict) -> bool:
    if not isinstance(facts.get('valid'), bool):
        raise SystemExit(f"refused: valid is {facts.get('valid')!r}, not true or false")
    return facts['valid']


def _invalid_end(facts: dict, number: int, keeps: str, text: str) -> dict:
    if facts.get('repair'):
        return dict(status=f'repair_round_{number}', frozen=None, repair=list(facts['repair']), reasons=[
            'invalid reading: the named readers read the role requests of this round once more'])
    return dict(status='not_measured', frozen=keeps, repair=[], reasons=[text])


def decide(one: dict, two: dict | None = None) -> dict:
    """Which wording is frozen (packet item 8, section G, D-140). Pure; every input gets an answer or is refused.

    ``one``: valid, c_minus_m_low, and for C and M: passed (O1 to O3), states, kappa, fell, pair (role -> (pair, share)).
    ``two``: valid, c2_passed, c2_minus_best_low, c2_label_kappa, best_label_kappa.
    If invalid, either holds only valid and repair, the readers that read again."""
    if not _is_valid(one):
        return _invalid_end(one, 1, 'M', 'invalid reading: M is frozen, not measured; there is no round 2')
    unknown = {x for a in 'CM' for x in one[a]['states'].values()} - {'pass', 'weak', 'fail'}
    if unknown:
        raise SystemExit(f'refused: unknown state {sorted(map(str, unknown))}')
    c, m, bar = one['C'], one['M'], BARS['not_worse_than']
    choice = 'C' if c['passed'] and _above(one['c_minus_m_low'], bar) else 'M' if m['passed'] else None
    # The table of section G: round 2 is read beside C if C passed overall, else M. A C that is worse than a passing M
    # has already lost to it.
    best = choice or ('C' if c['passed'] else 'M')
    look = one[best] if c['passed'] else c  # C misses the bar: C is what round 2 repairs
    failed = [r for r in ROLES if look['states'][r] == 'fail']
    weak = [r for r in (DEFINE, BACKGROUND) if look['states'][r] == 'weak' and look['pair'][r][1] >= BARS['pair_share']]
    reasons = [] if c['passed'] else ['C misses the overall bar']
    reasons += [f'{r} fails' for r in failed] + [f'{r} fell against P' for r in look['fell']]
    reasons += [f'{r} is weak and one pair holds a quarter of its disagreements' for r in weak]
    if choice is None and c['passed']:
        reasons.append('no wording is chosen: C is worse than M, and M misses the overall bar')
    if not reasons:
        if two is not None:
            raise SystemExit('refused: round 1 froze a wording, so there is no round 2')
        return dict(status='frozen', frozen=choice, reasons=[f'{choice} passed and nothing starts round 2'])

    def worst(its):
        return min(its, key=lambda r: (look['kappa'][r] if look['kappa'][r] is not None else -2.0, ROLES.index(r)))
    only_fell = bool(look['fell']) and not failed and not weak and c['passed'] and choice is not None
    label = worst(failed or weak or (look['fell'] if only_fell else ROLES))
    named = dict(named_label=label, named_pair=None if only_fell else list(look['pair'][label][0]),
                 revert_to_m=list(look['fell']), best=best)
    if two is None:
        return dict(status='round_2', frozen=None, reasons=reasons, **named)
    if not _is_valid(two):
        return _invalid_end(two, 2, best, f'invalid reading: round 2 gives no figure; {best}, the best of round 1, stays')
    old = two['best_label_kappa']
    higher = _above(two['c2_label_kappa'], old if old is not None and math.isfinite(old) else -math.inf)
    if two['c2_passed'] and _above(two['c2_minus_best_low'], bar) and higher:
        return dict(status='frozen', frozen='C2', reasons=['C2 passed, is not worse and is higher on its label'], **named)
    return dict(status='frozen', frozen=best, reasons=[
        f'C2 did not take over; {best} stays' if one[best]['passed'] else 'no wording passed; M is frozen, weak labels '
                                                                          'are shown as weak'], **named)


def label_outcome(role: str, state: str) -> dict:
    """Section G's table for a label on the last sentences read."""
    if role not in ROLES or state not in ('pass', 'weak', 'fail'):
        raise SystemExit(f'refused: no outcome for {role} {state}')
    into = {DEFINE: BACKGROUND, COMPARE: FINDING, EXPLAIN: FINDING}.get(role) if state == 'fail' else None
    return dict(kept=into is None, shown_as_weak=state != 'pass' and into is None, merged_into=into)


def decide_mark(facts: dict) -> dict:
    """D-134 item 3, pure: N replaces P for one mark only if every condition holds. A figure that is missing or undefined
    fails its condition, so every input ends in N or in the default P. An invalid reading names nothing else."""
    bar = BARS['mark']
    if facts.get('valid') is not True:
        return dict(frozen='P', failed=['the run is valid'])

    def least(name, value):
        x = facts.get(name)
        return x is not None and math.isfinite(x) and x >= value
    yes_p = facts.get('agreed_yes_p')
    held = {
        'kappa under N, pooled': least('kappa_n', bar['kappa']),
        'its lower end, pooled': least('low_n', bar['low']),
        'lower end of N minus P, pooled': _above(facts.get('low_difference'), bar['low_of_difference_above']),
        'N minus P on the private sentences': _above(facts.get('private_difference'), bar['private_difference_above']),
        'lower end of N minus P on the public sentences': _above(facts.get('public_low_difference'),
                                                                 bar['public_low_of_difference_above']),
        'agreed yes under N against P': yes_p is not None and math.isfinite(yes_p) and least(
            'agreed_yes_n', bar['agreed_yes_of_P_least'] * yes_p),
        'rule check of gemma': least('check_gemma', bar['check_least']),
        'rule check of qwen': least('check_qwen', bar['check_least'])}
    failed = [name for name, ok in held.items() if not ok]
    return dict(frozen='P' if failed else 'N', failed=failed)


def certainty_outcome(kappa, low, both_yes, list_agreement) -> str:
    """The mark stays only if all three conditions of section D hold; else the word list replaces it."""
    bar = BARS['certainty']
    real = all(x is not None and math.isfinite(x) for x in (kappa, low, both_yes, list_agreement))
    keep = (real and kappa >= bar['kappa'] and low >= bar['low'] and both_yes >= bar['both_yes']
            and list_agreement < bar['list_agreement_below'])
    return 'trained_mark' if keep else 'word_list'


# --- Step 2: the score --------------------------------------------------------------------------------------------

def _sample_of(out, stages, rows, best='C'):
    """The joined sample, the units' second readings, and the signposting or certainty answers."""
    first, again = {}, {}
    for who in READERS:
        first[who], again[who] = load_answers(out, stages, who, rows, best)
    units = sorted(first['gemma'])
    jobs = {j['unit']: j for j in build_jobs(stages[0], rows, best)}
    docs = [rows[jobs[u]['row']]['doc'] for u in units for _ in range(*jobs[u]['chunk'])]
    sources = [rows[jobs[u]['row']]['source'] for u in units for _ in range(*jobs[u]['chunk'])]
    place = [(jobs[u]['row'], i) for u in units for i in range(*jobs[u]['chunk'])]

    def column(task):
        return tuple(np.array([x for u in units for x in first[who][u][task]], dtype=int) for who in READERS)
    tasks = list(dict.fromkeys(t for u in units for t in first['gemma'][u]))
    arms = [a for a in ('P', 'M', 'C', 'C2') if a in tasks]
    marks = {t: column(t) for t in tasks if t in MARK_TASKS}
    repeat = {}
    for who in READERS:
        pairs = [(x, y) for u, its in again[who].items() for t in its for x, y in zip(first[who][u][t], its[t])
                 if x >= 0 and y >= 0]
        repeat[who] = _num(sum(x == y for x, y in pairs) / len(pairs)) if pairs else None
    return Sample(docs, sources, {a: column(a) for a in arms}) if arms else None, marks, repeat, place


def _binary(a, b, docs, draws, seed) -> dict:
    """Kappa of two yes/no columns over the sentences both answered, by whole documents."""
    s = Sample(docs, ['x'] * len(docs), {'x': (a, b)})
    conf = s.confusion('x')
    point, boot = kappas(conf.sum(0))[0], kappas((s.weights(draws, seed) @ conf.reshape(-1, 81)).reshape(-1, 9, 9))[0]
    return dict(kappa=_num(point), ci95=_ci(boot), both_yes=int(conf[:, 1, 1].sum()), sentences=int(conf.sum()))


def _named_for_repair(out: Path, number: int) -> list[str]:
    """The readers that the last invalid score of this round sent to read again."""
    path = Path(out) / f'invalid-round-{number}.json'
    return _load(path)['decision']['repair'] if path.is_file() else []


def repair_round(out: Path, number: int, reader: str, model: str, arms: dict, *, best: str = 'C') -> list[dict]:
    """D-140 item 3: all role requests of the round once more, into new files. Refused unless the last score names this
    reader, and once it is finished. One that was stopped is resumed."""
    if reader not in _named_for_repair(out, number):
        raise SystemExit(f'refused: no score of round {number} names the repeat share of {reader} as the cause')
    open_jobs = 0
    for stage in ROLE_STAGES[number]:
        done = load_journal(_journal_path(out, stage, reader, True))[0]
        open_jobs += sum(j['task'] not in MARK_TASKS and j['job_key'] not in done
                         for j in build_jobs(stage, load_rows(Path(out) / STAGE_FILE[stage]), best))
    if not open_jobs:
        raise SystemExit(f'refused: {reader} has had its one repair reading of round {number}')
    return [read_stage(out, s, reader, model, arms, best=best, repair=True) for s in ROLE_STAGES[number]]


def score_round(out: Path, number: int, *, draws: int = DRAWS, best: str = 'C') -> dict:
    """All measures, guards and bars of one round, then ``decide``. Counts and figures only. Of an invalid reading only the
    answered and the repeated shares, before any agreement is computed (D-140 item 6)."""
    out, seed = Path(out), SEED['bootstrap']
    main, rule, human_stage = (('round1',), ('rulecheck',), ('csabstruct',)) if number == 1 else (
        ('round2',), ('rulecheck', 'rulecheck2'), ('csabstruct', 'csabstruct2'))
    repaired = _named_for_repair(out, number)
    for who, stage in itertools.product(repaired, ROLE_STAGES[number]):
        if not _journal_path(out, stage, who, True).is_file():
            raise SystemExit(f'refused: the repair reading of {who} for round {number} is not finished')
    rows, hrows = load_rows(out / STAGE_FILE[main[0]]), load_rows(out / STAGE_FILE['csabstruct'])
    sample, marks, repeat, _ = _sample_of(out, main, rows, best)
    hsample, _, _, place = _sample_of(out, human_stage, hrows)
    answered = dict(sample=sample.coverage, csabstruct=hsample.coverage)
    check = validity(answered, repeat, repaired)
    head = dict(row='MV-127', round=number, basis='Two local language models; no expert or operator judgment.',
                valid=check['valid'], repaired=repaired)
    if not check['valid']:
        decision = decide(check) if number == 1 else decide(_load(out / 'results-round-1.json')['decision_input'], check)
        result = dict(head, answered={k: _num(x) for k, x in answered.items()}, repeated=repeat, causes=check['causes'],
                      decision=decision)
        if number == 1 and decision['frozen']:  # what the pure rules give without any figure: the defaults
            result |= dict(marks={name: decide_mark({})['frozen'] for name in MARK_ADDED},
                           epistemic_certainty=certainty_outcome(None, None, None, None))
        return result
    got = measure(sample, draws=draws, seed=seed)
    new = [a for a in sample.roles if a != 'P']

    right = [NAMES.index(x['role']) for x in RULE_CHECK]
    rule_sample = _sample_of(out, rule, rule_rows())[0]
    rules = {a: {who: rule_check(a, rule_sample.roles[a][i].tolist(), right) for i, who in enumerate(READERS)}
             for a in rule_sample.roles}
    humans = human_report(hsample, np.array([hrows[r]['human'][i] for r, i in place]), draws, seed)

    share = {a: (c.sum(1) / max(c.sum(), 1), c.sum(0) / max(c.sum(), 1)) for a in sample.roles for c in [pooled(sample, a)]}
    guards, passed, fell = {}, {}, {}
    for a in new:
        trips = collapse_guard(*share['P'], *share[a])
        trips += [f'CSAbstruct: {who} matches the crowd less' for who in READERS
                  if human_trips(humans['readers'][who][a]['change'], humans['readers'][who][a]['ci95'])]
        trips += [f'rule check: {who} is below 85 %' for who in READERS if not rules[a][who]['holds']]
        diff = got['difference'][f'{a}-P']
        guards[a] = trips
        kappa = got['arms'][a]['overall']['kappa']
        passed[a] = bool(kappa is not None and kappa >= BARS['O1_overall_kappa_least'] and not trips
                         and _above((diff['overall']['ci95'] or [None])[0], BARS['O2_low_of_difference_to_P_above']))
        fell[a] = [r for r in ROLES if (d := diff['roles'][r])['point'] is not None and d['ci95']
                   and d['point'] < -BARS['role_fall'] and d['ci95'][1] < 0]

    def facts(a):
        arm = got['arms'][a]
        return dict(passed=passed[a], states={r: arm['roles'][r]['state'] for r in ROLES}, fell=fell[a],
                    kappa={r: arm['roles'][r]['kappa'] for r in ROLES}, pair=arm['largest_pair'])

    def low(x, y):
        return (got['difference'][f'{x}-{y}']['overall']['ci95'] or [None])[0]

    orient = {}
    sign = marks['signposting']
    docs = sample.doc_names[sample.doc]
    for a, (g, q) in sample.roles.items():
        both = [np.where((x < 0) | (s < 0), -1, (x == NAMES.index(BACKGROUND)) & (s == 1)).astype(int)
                for x, s in ((g, sign[0]), (q, sign[1]))]
        orient[a] = _binary(*both, docs, draws, seed)
    splits = {s: split_requests(out, s, load_rows(out / STAGE_FILE[s]), best)
              for s in (ROUND_1_STAGES if number == 1 else ROUND_2_STAGES)}
    whole = np.logical_and.reduce([splits[main[0]][1][a] for a in sample.roles])
    without = measure(sample, draws=draws, seed=seed, keep=whole)
    result = dict(
        head, coverage=_num(sample.coverage), coverage_csabstruct=_num(hsample.coverage), self_repeat=repeat, pooled=got,
        split_requests={s: counts for s, (counts, _) in splits.items()},
        without_split_requests=dict(  # beside, deciding nothing
            arms={a: dict(x['overall'], sentences=x['sentences']) for a, x in without['arms'].items()},
            difference={k: x['overall'] for k, x in without['difference'].items()}),
        became_background={a: became_background(sample, a) for a in new},
        by_source={s: measure(sample, draws=draws, seed=seed, keep=sample.source == s) for s in sorted(set(sample.source))},
        orient_label=orient, rule_check=rules, csabstruct=humans, guards=guards, passed_overall=passed)
    if number == 1:
        one = dict(valid=True, C=facts('C'), M=facts('M'), c_minus_m_low=low('C', 'M'))
        result |= dict(decision_input=one, decision=decide(one), certainty=_certainty(out, draws, seed),
                       marks=score_marks(out, draws=draws, seed=seed))
    else:
        first = _load(out / 'results-round-1.json')
        label = first['decision']['named_label']
        two = dict(valid=True, c2_passed=passed['C2'], c2_minus_best_low=low('C2', best),
                   c2_label_kappa=got['arms']['C2']['roles'][label]['kappa'],
                   best_label_kappa=got['arms'][best]['roles'][label]['kappa'])
        result |= dict(decision_input=two, decision=decide(first['decision_input'], two))

    def outcomes(arm):
        return {r: dict(state=s, **label_outcome(r, s)) for r in ROLES for s in [got['arms'][arm]['roles'][r]['state']]}
    frozen = result['decision']['frozen']
    if frozen:
        result['labels'] = outcomes(frozen)
        mapping = {r: x['merged_into'] for r, x in result['labels'].items() if x['merged_into']}
        if mapping:
            merged = Sample(docs, sample.source, {a: tuple(merge_roles(x, mapping) for x in p) for a, p in sample.roles.items()})
            result['after_merge'] = measure(merged, draws=draws, seed=seed)['arms'][frozen]
    else:
        result['labels_if_round_2_is_invalid'] = outcomes(result['decision']['best'])
    return result


def write_score(out: Path, number: int, best: str, draws: int) -> dict:
    """Store the score once and return what the screen shows. An invalid one gets a name of its own."""
    res = score_round(out, number, best=best, draws=draws)
    name = (f'results-round-{number}' if res['valid'] else
            f"invalid-round-{number}{'-after-repair' if res['repaired'] else ''}") + '.json'
    sha = put(Path(out) / name, _json_bytes(res))
    if not res['valid']:
        return dict(file=name, sha256=sha, **res)
    return dict(file=name, sha256=sha, valid=True, passed=res['passed_overall'], guards=res['guards'],
                decision=res['decision'],
                marks={k: x['decision'] for k, x in res.get('marks', {}).get('candidates', {}).items()})


def mark_check(name: str, answers) -> dict:
    """Share right for one reader and wording on the mark's synthetic sentences; no answer is wrong."""
    right = [int(x['yes']) for x in MARK_CHECK if x['mark'] == name]
    good = sum(int(a) == r for a, r in zip(answers, right, strict=True))
    return dict(right=good, of=len(right), share=good / len(right), holds=good / len(right) >= BARS['mark']['check_least'])


def score_marks(out: Path, *, draws: int = DRAWS, seed: int = SEED['bootstrap']) -> dict:
    """D-134: P against N for each of the two marks, over the sentences both readers answered in both wordings. Counts for
    pooled, private and public sentences apart. The check under P is reported; the one under N is part of the rule."""
    rows, checks = load_rows(Path(out) / STAGE_FILE['marks']), load_rows(Path(out) / STAGE_FILE['markcheck'])
    jobs = {j['unit']: j for j in build_jobs('marks', rows)}
    units = sorted(jobs)
    read = {who: load_answers(out, ('marks',), who, rows) for who in READERS}
    checked = {who: load_answers(out, ('markcheck',), who, checks)[0] for who in READERS}
    where = [rows[jobs[u]['row']] for u in units for _ in range(*jobs[u]['chunk'])]
    counts, untouched = split_requests(out, 'marks', rows)
    found = {}
    for name in MARK_ADDED:
        tasks = {w: f'{name}:{w}' for w in 'PN'}
        sample = Sample([r['doc'] for r in where], [r['source'] for r in where], {
            w: tuple(np.array([x for u in units for x in read[who][0][u][t]], dtype=int) for who in READERS)
            for w, t in tasks.items()})
        repeat = {}
        for who in READERS:
            pairs = [(x, y) for u, its in read[who][1].items() for t in tasks.values()
                     for x, y in zip(read[who][0][u][t], its[t]) if x >= 0 and y >= 0]
            repeat[who] = _num(sum(x == y for x, y in pairs) / len(pairs)) if pairs else None
        valid = (sample.coverage >= BARS['O4_answered_least']
                 and all(x is not None and x >= BARS['O4_self_repeat_least'] for x in repeat.values()))
        if not valid:  # no agreement figure of an invalid reading (D-140); the present wording stays
            found[name] = dict(decision=decide_mark(dict(valid=False)), measured=False, coverage=_num(sample.coverage),
                               self_repeat=repeat)
            continue
        weights, scopes = sample.weights(draws, seed), {}
        whole = np.logical_and.reduce([untouched[t] for t in tasks.values()])
        for scope, keep in (('pooled', None), ('private', sample.source == 'private'), ('public', sample.source != 'private'),
                            ('without_split', whole)):
            per_doc = {w: sample.confusion(w, keep) for w in tasks}
            point = {w: kappas(c.sum(0))[0] for w, c in per_doc.items()}
            boot = {w: kappas((weights @ c.reshape(len(c), 81)).reshape(-1, 9, 9))[0] for w, c in per_doc.items()}
            scopes[scope] = dict(
                wordings={w: dict(kappa=_num(point[w]), ci95=_ci(boot[w]), sentences=int(c.sum()), both=int(c[:, 1, 1].sum()),
                                  only_gemma=int(c[:, 1, 0].sum()), only_qwen=int(c[:, 0, 1].sum()))
                          for w, c in per_doc.items()},
                difference=dict(point=_num(point['N'] - point['P']), ci95=_ci(boot['N'] - boot['P'])))
        check = {w: {who: mark_check(name, [checked[who][k][t][0] for k, r in enumerate(checks) if r['mark'] == name])
                     for who in READERS} for w, t in tasks.items()}
        pooled_n, yes = scopes['pooled']['wordings']['N'], {w: x['both'] for w, x in scopes['pooled']['wordings'].items()}
        facts = dict(valid=valid, kappa_n=pooled_n['kappa'], low_n=(pooled_n['ci95'] or [None])[0],
                     low_difference=(scopes['pooled']['difference']['ci95'] or [None])[0],
                     private_difference=scopes['private']['difference']['point'],
                     public_low_difference=(scopes['public']['difference']['ci95'] or [None])[0],
                     agreed_yes_p=yes['P'], agreed_yes_n=yes['N'],
                     **{f'check_{who}': check['N'][who]['share'] for who in READERS})
        decision = decide_mark(facts)
        kept = scopes['pooled']['wordings'][decision['frozen']]
        found[name] = dict(
            decision=decision, measured=True, decision_input=facts, check=check, coverage=_num(sample.coverage),
            split_requests={w: counts[t] for w, t in tasks.items()}, without_split_requests=scopes.pop('without_split'),
            scopes=scopes, self_repeat=repeat, reader_against_reader=dict(
                kappa=kept['kappa'], ci95=kept['ci95'], state=label_state(kept['kappa'], (kept['ci95'] or [None])[0])))
    return dict(candidates=found, stored=STORED)


def _certainty(out: Path, draws: int, seed: int) -> dict:
    rows = load_rows(out / STAGE_FILE['cues'])
    _, marks, _, place = _sample_of(out, ('cues',), rows)
    a, b = marks['certainty']
    hit = np.array([rows[r]['hit'] for r, _ in place])
    got = _binary(a, b, [rows[r]['doc'] for r, _ in place], draws, seed)
    same = (a >= 0) & (a == b)
    agreement = _num((hit[same] == (a[same] == 1)).mean()) if same.any() else None
    low = (got['ci95'] or [None])[0]
    return dict(got, word_list_hits=int(hit.sum()), list_agreement=agreement, shared_answers=int(same.sum()),
                outcome=certainty_outcome(got['kappa'], low, got['both_yes'], agreement))


# --- round 2: the amendment ---------------------------------------------------------------------------------------

def apply_amendment(arms: dict, decision: dict, amendment: dict) -> dict:
    """C2: C with the fallen roles back at M's text and the listed changes. A change may touch only a role of the named
    pair, its definition, question, examples, near misses, or its rule against the other role of the pair."""
    if decision.get('status') != 'round_2':
        raise SystemExit('refused: round 1 did not ask for round 2')
    pair = decision['named_pair'] or []
    c2 = copy.deepcopy(arms['C'])
    for name in decision['revert_to_m']:
        c2['roles'][ROLES.index(name)] = copy.deepcopy(arms['M']['roles'][ROLES.index(name)])
    if not amendment.get('why') or (pair and not amendment.get('changes')):
        raise SystemExit('refused: the amendment needs its reason and, for a named pair, at least one change')
    for ch in amendment.get('changes', []):
        name, field, old, new = ch['role'], ch['field'], ch['old'], ch['new']
        if name not in pair or name not in ROLES:
            raise SystemExit(f'refused: {name} is not in the named pair')
        role, spot = c2['roles'][ROLES.index(name)], None
        if field in ('definition', 'test'):
            spot = (role, field)
        elif field in ('examples', 'near_misses'):
            spot = next(((x, 'text') for x in role[field] if x['text'] == old), None)
        elif field == 'contrastive_boundaries' and ch.get('against') in pair:
            spot = next(((x, 'rule') for x in role[field] if x['against'] == ch['against'] and old in x['rule']), None)
        if spot is None or not old or not new.strip() or spot[0][spot[1]].count(old) != 1:
            raise SystemExit(f'refused: a change of {name} {field} does not fit the frozen text')
        spot[0][spot[1]] = spot[0][spot[1]].replace(old, new)
        if field == 'near_misses' and ch.get('why_not'):
            spot[0]['why_not'] = ch['why_not']
    return c2


def amend(out: Path, amendment_path: Path, record: Path = DEFAULT_AMENDMENT_RECORD) -> dict:
    """Freeze the wording of round 2. It is read only after its own D-034 audit."""
    if not (Path(out) / 'results-round-1.json').is_file():
        raise SystemExit('refused: round 1 has no valid score, so there is no round 2')
    decision, amendment = _load(Path(out) / 'results-round-1.json')['decision'], _load(amendment_path)
    c2 = apply_amendment(build_arms(), decision, amendment)
    sha = put(Path(out) / 'arm-c2.json', _json_bytes(c2))
    obj = dict(row='MV-127', status='frozen', round=2, decision=decision, amendment=amendment, arm_c2_sha256=sha,
               results_round_1_sha256=_sha((Path(out) / 'results-round-1.json').read_bytes()))
    Path(record).write_bytes(_json_bytes(obj))
    return dict(ok=True, arm_c2_sha256=sha, record=str(record))


def _arms_for(out: Path, number: int, record: Path) -> tuple[dict, str]:
    arms = build_arms()
    if number == 1:
        return arms, 'C'
    if not (Path(out) / 'arm-c2.json').is_file():
        raise SystemExit('refused: round 2 has no frozen amendment')
    held, data = _load(record), (Path(out) / 'arm-c2.json').read_bytes()
    if _sha(data) != held['arm_c2_sha256'] or _sha((Path(out) / 'results-round-1.json').read_bytes()) != held[
            'results_round_1_sha256']:
        raise SystemExit('refused: round 2 differs from its amendment record')
    return {**arms, 'C2': json.loads(data)}, held['decision']['best']


# --- the commands -------------------------------------------------------------------------------------------------

def step2_commands(minutes: dict | None = None) -> dict[str, str]:
    """Every command of Step 2 with its lease. The readers claim a model, not a card."""
    minutes = minutes or {r: dict(round_1=120, round_2=60, repair_1=60, repair_2=60) for r in READERS}
    gq, run = '/work/gpuqueue/bin/gq run', '/work/embed-write/.venv/bin/python -m experiments.d132_definition_round'

    def env(n):
        return f'PYTHONPATH=. OPENBLAS_NUM_THREADS={n} OMP_NUM_THREADS={n} MKL_NUM_THREADS={n}'
    out = {'verify': f'{gq} -c cpu:1 -e 2m -n "embed-write MV-127 verify" -- env {env(1)} {run} verify-freeze'}
    for k in (1, 2):
        if k == 2:
            out['amend'] = (f'{gq} -c cpu:1 -e 2m -n "embed-write MV-127 amend" -- env {env(1)} {run} amend --amendment '
                            f'{DEFAULT_OUT / "amendment.json"}')
        for what, name in (('read', 'round'), ('repair', 'repair')):
            for r, model in READERS.items():
                est = int(minutes[r][f'{name}_{k}'] * 1.3) + 10  # MV-78's seconds a job, 30 % more, and the load
                out[f'{what}_{r}_round_{k}'] = (
                    f'{gq} -c llm={model} -e {est}m -n "embed-write MV-127 {what} {r} round {k}" -- bash -c '
                    f'\'{env(1)} {run} {what} --reader {r} --round {k} --model "$GQ_MODEL"\'')
            if what == 'read':
                out[f'score_round_{k}'] = (f'{gq} -c cpu:2 -e 5m -n "embed-write MV-127 score {k}" -- env {env(2)} {run} '
                                           f'score --round {k}')
    for r, model in READERS.items():
        out[f'unload_{r}'] = (
            f'M=$({run} used-model --reader {r}); {gq} -c llm=$M -e 1m -n "embed-write MV-127 unload {r}" -- bash -c \''
            f'n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[0-9]+[.])?{model.replace('.', '[.]')}( |$)"); '
            '[ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }; . /work/gpuqueue/.env; '
            'printf "header = \\"Authorization: Bearer %s\\"\\n" "$LLAMASWAP_API_KEY" | '
            'curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"\' _ "$M"')
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='command', required=True)
    for name in ('fetch', 'freeze', 'verify-freeze', 'read', 'score', 'repair', 'amend', 'used-model'):
        p = sub.add_parser(name)
        p.add_argument('--out', type=Path, default=DEFAULT_OUT)
        p.add_argument('--public', type=Path, default=DEFAULT_PUBLIC)
        p.add_argument('--record', type=Path, default=DEFAULT_RECORD)
        p.add_argument('--amendment-record', type=Path, default=DEFAULT_AMENDMENT_RECORD)
        if name == 'fetch':
            p.add_argument('--allow-network', action='store_true')
        if name in ('read', 'repair', 'used-model'):
            p.add_argument('--reader', choices=list(READERS), required=True)
        if name in ('read', 'score', 'repair'):
            p.add_argument('--round', type=int, choices=(1, 2), required=True)
        if name in ('read', 'repair'):
            p.add_argument('--model', required=True)
        if name == 'amend':
            p.add_argument('--amendment', type=Path, required=True)
    a = ap.parse_args(argv)
    if a.command == 'fetch':
        got = fetch(a.public, allow_network=a.allow_network)
    elif a.command == 'freeze':
        got = freeze(a.out, a.public, a.record)
    elif a.command == 'verify-freeze':
        got = verify_freeze(a.out, a.record, a.public)
    elif a.command == 'used-model':
        heads = [h for p in sorted((a.out / 'run').glob(f'*-{a.reader}*.jsonl')) for h in load_journal(p)[1]]
        print(max(heads, key=lambda h: h['started_at'])['model'])
        return 0
    else:
        verify_freeze(a.out, a.record, a.public)
        if a.command == 'amend':
            got = amend(a.out, a.amendment, a.amendment_record)
        else:
            arms, best = _arms_for(a.out, a.round, a.amendment_record)
            if a.command == 'read':
                got = [read_stage(a.out, s, a.reader, a.model, arms, best=best)
                       for s in (ROUND_1_STAGES if a.round == 1 else ROUND_2_STAGES)]
            elif a.command == 'repair':
                got = repair_round(a.out, a.round, a.reader, a.model, arms, best=best)
            else:
                got = write_score(a.out, a.round, best, DRAWS)
    print(json.dumps(got, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
