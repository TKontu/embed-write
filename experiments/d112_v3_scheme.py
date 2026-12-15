"""MV-67 Step 1 (D-112 v3): Tightened 8-role + 9-mark Stage 1 scheme & multi-document freeze.

Caller: its own command line (unwired in product code by design; Step 2 executes the frozen plan
on c0/c2)::

    python -m experiments.d112_v3_scheme freeze [--moves-dir DIR] [--out DIR] [--prereg FILE]

Directly resolves MV-64 Step 2's audited residuals (D-112 & addendum):
- Collapses MV-64's ultra-rare ``refute_or_reject`` (1.31 % share, kappa 0.3668) into
  ``compare_or_contrast`` (contrasting/challenging an alternative view or prior claim) and
  ``state_limitation_or_caveat`` (noting a failure, breakdown, or invalidity), yielding a clean
  8-role scheme.
- Keeps ``OWN_WORK_RULE`` separating ``report_finding_or_observation`` and
  ``describe_method_or_procedure`` from ``provide_background_or_context``, and adds explicit
  **Limitation-Priority Rule**, **Background-Exclusion & Causal-Link Rule**, and tighter
  ``define_or_classify`` vs ``explain_mechanism_or_cause`` boundaries targeting MV-64's top
  cross-reader confusion pairs.
- Preserves all 7 passing Stage 1 marks from MV-64 verbatim (``hedged``, ``cites_source``,
  ``quantified``, ``evaluative``, ``comparative_or_contrastive``, ``causal_or_explanatory``,
  ``signposting_or_metadiscourse``) and adds explicit **Positive-Threshold Calibration & Strict
  Exclusion Rules** plus sharper near-miss counterexamples on the 2 remaining sub-0.60 marks
  (``boosted`` and ``scope_or_limitation``).
- Draws ``target_sentences = 1,200`` deterministically round-robin across ALL eligible non-MV-33
  discovery documents (>= 14 distinct documents), prioritizing completely unread post-MV-56
  stretches first per document and then MV-40/MV-56 open-only stretches (never closed-labelled),
  with 0 overlap against all 9 prior slices: MV-33, MV-40 test half, MV-42, MV-43, MV-51, MV-37,
  MV-61, MV-63, AND MV-64.
- Sends ZERO model requests and creates ZERO journal files (0.00 USD cloud spend).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re

from experiments import card_rule
from experiments import closed_labelling as cl
from experiments import moves_zones as mz
from experiments import open_labels as ol

REPO = Path(__file__).resolve().parents[1]
MAIN_OUTPUT = Path('/work/embed-write/output')
DEFAULT_OUTPUT = REPO / 'output' if (REPO / 'output' / 'moves' / 'mv40-r313').is_dir() else MAIN_OUTPUT
DEFAULT_MOVES_DIR = DEFAULT_OUTPUT / 'moves'
DEFAULT_OUT_DIR = DEFAULT_MOVES_DIR / 'mv67-r313'
DEFAULT_PREREG = REPO / 'experiments' / 'preregistration' / 'd112_v3_expanded_scheme.json'

TARGET_SENTENCES = 1200
MIN_DOCUMENTS = 14
READER_A_MODEL = 'c0.gemma-26b'
READER_B_MODEL = 'c2.qwen3.8-27b-hq'
LOCAL_CARD_RE = re.compile(r'^c[02]\.[A-Za-z0-9._-]+$')

OWN_WORK_RULE = (
    'Own-Work vs Prior/General-Knowledge Decision Rule (CRITICAL — apply before picking roles 5, 6, or 8):\n'
    '(a) Own findings/observations -> report_finding_or_observation: Any statement describing what THIS '
    'report, study, audit, or author measured, observed, inspected, calculated, or recorded belongs to '
    'report_finding_or_observation (NOT provide_background_or_context), even when stating baseline facts, '
    'current system conditions, or descriptive counts of the investigated case.\n'
    '(b) Own methods/procedures -> describe_method_or_procedure: Any statement describing how THIS report, '
    'study, or author collected data, ran tests, configured instruments, selected samples, or applied '
    'criteria belongs to describe_method_or_procedure (NOT provide_background_or_context or '
    'report_finding_or_observation).\n'
    '(c) Prior/general knowledge -> provide_background_or_context: Strictly reserved for prior literature, '
    'standing regulations or standards, general domain background, historical context established OUTSIDE '
    'the present investigation/analysis, document signposting, or explicit framing/background premises.'
)

LIMITATION_PRIORITY_RULE = (
    'Limitation-Priority Rule (CRITICAL — apply BEFORE roles 7 or 8):\n'
    'Any sentence whose primary rhetorical purpose is to state a constraint, caveat, boundary condition, '
    'missing data, methodological weakness, failure mode, breakdown/invalidity, or scope restriction of '
    'the analysis, system, or claim MUST be labelled state_limitation_or_caveat even if it mentions a '
    'cause, mechanism, or background factor. Do NOT route caveats or weaknesses into '
    'explain_mechanism_or_cause or provide_background_or_context.'
)

BACKGROUND_EXCLUSION_AND_CAUSAL_LINK_RULE = (
    'Background-Exclusion & Causal-Link Rule (CRITICAL — separates roles 4, 6, 7, and 8):\n'
    '(a) Background-Exclusion: provide_background_or_context is strictly for external prior literature, '
    'historical/regulatory setting, or pure scene-setting BEFORE/OUTSIDE the present investigation — '
    'NEVER for explaining how the investigated system behaves (explain_mechanism_or_cause) or reporting '
    'facts/measurements of the investigated case (report_finding_or_observation).\n'
    '(b) Causal-Link: explain_mechanism_or_cause requires an explicit causal or mechanistic link '
    '(why or how X produces, drives, or governs Y), NOT mere description of an empirical finding '
    '(report_finding_or_observation) and NOT a formal term/metric definition or taxonomic classification '
    '(define_or_classify).'
)

STEP2_CONTRACT = {
    'f1_partial_parse_handling': (
        "Chunks with any unanswered/None sentence after parsing MUST remain status='partial' "
        '(eligible for retry up to MAX_PARSE_ATTEMPTS) and are NEVER silently promoted to '
        "status='ok' in journals or collapsed into full-error-only counts in prose."
    ),
    'f2_guard_unit_tests': (
        'Unit tests for non-local provider, non-local endpoint URL, and invalid model alias MUST '
        'invoke check_dual_local_config and endpoint guards directly (bypassing freeze-hash '
        'mismatch) and assert the specific guard refusal message.'
    ),
    'gq_lease_recording': (
        'Step 2 runner MUST read both GQ_LEASE_ID and GQ_LEASE environment variables '
        '(os.environ.get("GQ_LEASE_ID") or os.environ.get("GQ_LEASE")) when recording the active '
        'gpuqueue lease id in journal headers and run summaries, so lease ids are never logged as null.'
    ),
    'pass_bars': {
        'role_kappa_least': 0.60,
        'mark_kappa_least': 0.60,
        'outside_most': 0.25,
        'relabel_least': 0.85,
    },
}


def _ex(text: str, section: str) -> dict:
    return {'text': text, 'doc': 'synthetic-d112-v3', 'section': section}


def _nm(text: str, why_not: str) -> dict:
    return {'text': text, 'why_not': why_not}


def build_v3_scheme() -> dict:
    """Build the D-112 v3 tightened Stage 1 scheme (8 roles + 9 marks).

    Clearly labelled LLM-built candidate for MV-67 testing (NOT MV-44's operator-edited scheme).
    All worked examples and near-misses are 100% synthetic technical-report sentences.
    """
    roles = [
        {
            'name': 'propose_or_recommend',
            'definition': (
                'Recommends an action, policy, design choice, parameter setting, operational change, '
                'or direction for future work.'
            ),
            'test': (
                'Does the sentence explicitly advise, urge, or propose an action, decision, design '
                'change, or future study rather than merely describing what happened or why? '
                '(If it only diagnoses a limitation without prescribing an action, use '
                'state_limitation_or_caveat.)'
            ),
            'contrastive_boundaries': [
                {
                    'against': 'state_limitation_or_caveat',
                    'rule': (
                        'Choose propose_or_recommend only when an explicit action or future step is '
                        'advised; a bare statement of weakness or constraint belongs to '
                        'state_limitation_or_caveat.'
                    ),
                },
                {
                    'against': 'explain_mechanism_or_cause',
                    'rule': (
                        'Choose propose_or_recommend for normative guidance ("should", "we recommend", '
                        '"ought to"); choose explain_mechanism_or_cause for descriptive causal '
                        'mechanisms or implications.'
                    ),
                },
                {
                    'against': 'provide_background_or_context',
                    'rule': (
                        'An actionable recommendation issued by this report belongs to '
                        'propose_or_recommend, NOT provide_background_or_context.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'Operators should calibrate the pressure sensor every 500 operating hours to prevent baseline drift.',
                    'syn-v3-r01-1',
                ),
                _ex(
                    'Future studies ought to test this sampling protocol across multi-year drought cycles.',
                    'syn-v3-r01-2',
                ),
                _ex(
                    'We recommend adopting a two-stage filtration barrier for facilities exceeding 10,000 liters per day.',
                    'syn-v3-r01-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Sensor drift remains an unresolved source of measurement error after 500 hours.',
                    'States a weakness without advising an action -> state_limitation_or_caveat.',
                ),
                _nm(
                    'Regular calibration reduces baseline drift by removing accumulated thermal offset.',
                    'Explains why calibration works rather than recommending it -> explain_mechanism_or_cause.',
                ),
            ],
        },
        {
            'name': 'state_limitation_or_caveat',
            'definition': (
                'States a constraint, caveat, boundary condition, missing data, methodological '
                'weakness, failure mode, breakdown/invalidity, or scope restriction of an analysis, '
                'system, method, or claim — even if it mentions a cause or background factor.'
            ),
            'test': (
                'LIMITATION-PRIORITY TEST: Is the primary rhetorical purpose of the sentence to '
                'state a constraint, caveat, boundary condition, missing data, methodological '
                'weakness, failure mode, breakdown/invalidity, or scope restriction of the analysis, '
                'system, or claim? (If YES -> ALWAYS state_limitation_or_caveat, even if it mentions '
                'a cause or background factor; do NOT route into explain_mechanism_or_cause or '
                'provide_background_or_context.)'
            ),
            'contrastive_boundaries': [
                {
                    'against': 'explain_mechanism_or_cause',
                    'rule': (
                        'LIMITATION-PRIORITY RULE: When a sentence explains why a method failed, '
                        'cannot generalize, breaks down, or has a caveat/data gap, its primary '
                        'rhetorical purpose is flagging a limitation -> state_limitation_or_caveat, '
                        'NOT explain_mechanism_or_cause.'
                    ),
                },
                {
                    'against': 'provide_background_or_context',
                    'rule': (
                        'LIMITATION-PRIORITY RULE: A caveat, boundary condition, data gap, or '
                        'weakness restricting the validity or scope of the analysis/system/claim '
                        'belongs to state_limitation_or_caveat, NEVER provide_background_or_context.'
                    ),
                },
                {
                    'against': 'compare_or_contrast',
                    'rule': (
                        'Choose state_limitation_or_caveat when noting a failure mode, breakdown, '
                        'invalidity, or scope restriction; choose compare_or_contrast when '
                        'explicitly contrasting or challenging an alternative view or prior claim '
                        'side by side.'
                    ),
                },
                {
                    'against': 'report_finding_or_observation',
                    'rule': (
                        'If the sentence primarily warns that a result cannot be generalized, has '
                        'missing data, or failed to converge due to sample/design limits, choose '
                        'state_limitation_or_caveat.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'Because the survey covered only coastal municipalities, the estimates cannot be generalized to inland regions.',
                    'syn-v3-r02-1',
                ),
                _ex(
                    'A key limitation of this trial is the absence of a blinded control group during the second quarter.',
                    'syn-v3-r02-2',
                ),
                _ex(
                    'The linear approximation breaks down above 400 K because non-linear creep invalidates the elastic assumption.',
                    'syn-v3-r02-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'We restricted the training set to weekday readings before fitting the baseline model.',
                    'Describes a deliberate procedural step without flagging a weakness or caveat -> describe_method_or_procedure.',
                ),
                _nm(
                    'Elevated ambient humidity accelerates oxidation along the copper windings.',
                    'Pure causal mechanism with no caveat, breakdown, or scope restriction -> explain_mechanism_or_cause.',
                ),
                _nm(
                    'Contrary to earlier models that predicted flat demand, our 2024 audit showed steeper winter peaks than the 2019 baseline.',
                    'Contrasts/challenges a prior claim against current results -> compare_or_contrast.',
                ),
            ],
        },
        {
            'name': 'compare_or_contrast',
            'definition': (
                'Explicitly compares, contrasts, or challenges two or more methods, groups, '
                'conditions, baselines, alternative views, or prior claims/findings.'
            ),
            'test': (
                'Is the primary function of the sentence to place two or more named entities, '
                'conditions, time periods, alternative views, or prior claims/studies side by side '
                'in similarity, difference, or contradiction? (If it reports a single condition\'s '
                'outcome without an explicit comparator, use report_finding_or_observation; if it '
                'states a failure mode or invalidity of a model/method without a side-by-side '
                'comparator, use state_limitation_or_caveat.)'
            ),
            'contrastive_boundaries': [
                {
                    'against': 'report_finding_or_observation',
                    'rule': (
                        'Choose compare_or_contrast whenever the sentence\'s main point is an explicit '
                        'comparison, contrast, or challenge between two or more named groups, '
                        'baselines, views, or prior studies; choose report_finding_or_observation for '
                        'a standalone measurement or trend of one group.'
                    ),
                },
                {
                    'against': 'state_limitation_or_caveat',
                    'rule': (
                        'Choose compare_or_contrast when contrasting or challenging an alternative '
                        'view or prior claim against current evidence; choose '
                        'state_limitation_or_caveat when flagging a breakdown, failure mode, or '
                        'scope restriction.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'In contrast to the passive membrane, the active-pump configuration sustained stable flux for 72 hours.',
                    'syn-v3-r03-1',
                ),
                _ex(
                    'Mean recovery times were 18% shorter in the rural cohort than in the urban cohort.',
                    'syn-v3-r03-2',
                ),
                _ex(
                    'Contrary to earlier claims that sulfur deposition was negligible, our spectral measurements diverge sharply from the 2018 baseline.',
                    'syn-v3-r03-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'The active-pump configuration sustained a flux of 14.2 L/m2/h over 72 hours.',
                    'Standalone measurement with no comparator -> report_finding_or_observation.',
                ),
                _nm(
                    'The sample size was too small to detect subtle seasonal effects.',
                    'States a study limitation rather than comparing two views or groups -> state_limitation_or_caveat.',
                ),
            ],
        },
        {
            'name': 'define_or_classify',
            'definition': (
                'Formally defines a technical term, concept, variable, or metric, or classifies '
                'items into named categories, types, or taxonomic tiers — without asserting a '
                'causal mechanism.'
            ),
            'test': (
                'Does the sentence formally specify what a term/metric means, how a variable is '
                'defined, or which named classes/types a phenomenon is divided into? (If it explains '
                'why or how one factor causes/produces another, use explain_mechanism_or_cause; if it '
                'describes procedural steps taken in the study, use describe_method_or_procedure.)'
            ),
            'contrastive_boundaries': [
                {
                    'against': 'explain_mechanism_or_cause',
                    'rule': (
                        'STRICT BOUNDARY: Choose define_or_classify ONLY for formal definitions '
                        '("is defined as", "refers to", "denotes") or taxonomy/category membership '
                        '("falls into three classes", "is classified as"). Choose '
                        'explain_mechanism_or_cause whenever the sentence explains how/why a '
                        'component works or what causal effect it produces.'
                    ),
                },
                {
                    'against': 'describe_method_or_procedure',
                    'rule': (
                        'Choose define_or_classify when stating what a term/metric means or listing '
                        'taxonomy classes; choose describe_method_or_procedure when describing how '
                        'data were gathered or processed.'
                    ),
                },
                {
                    'against': 'provide_background_or_context',
                    'rule': (
                        'Choose define_or_classify for explicit definitions ("is defined as", "refers '
                        'to", "falls into three classes"); choose provide_background_or_context for '
                        'general domain framing.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'Effective thermal resistance is defined as the temperature drop across the wall divided by steady-state heat flux.',
                    'syn-v3-r04-1',
                ),
                _ex(
                    'We classify fault events into three categories: transient spikes, sustained brownouts, and complete outages.',
                    'syn-v3-r04-2',
                ),
                _ex(
                    'In this report, "near-miss" refers to any unplanned valve closure that halts flow without triggering an alarm.',
                    'syn-v3-r04-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Increasing wall thickness raises thermal resistance by lengthening the conductive heat-transfer path.',
                    'Explains a causal mechanism (why resistance increases) rather than defining a term -> explain_mechanism_or_cause.',
                ),
                _nm(
                    'We measured wall temperature every 10 seconds using four Type-K thermocouples.',
                    'Describes measurement procedure rather than defining a term -> describe_method_or_procedure.',
                ),
                _nm(
                    'Thermal resistance has been studied extensively in cold-climate building envelopes.',
                    'General background context, not a definition -> provide_background_or_context.',
                ),
            ],
        },
        {
            'name': 'describe_method_or_procedure',
            'definition': (
                'Describes how THIS report, study, or author (or a cited study\'s protocol) collected '
                'data, sampled, filtered, modeled, configured instruments, applied criteria, or ran '
                'tests — never general domain background.'
            ),
            'test': (
                'Does the sentence describe a concrete step, tool, instrument configuration, sample '
                'selection, criterion, experimental setup, or analytical procedure carried out in '
                'this investigation (or a cited study\'s protocol)? (Own-work procedure -> ALWAYS '
                'describe_method_or_procedure, NOT provide_background_or_context; if it reports the '
                'empirical outcome of that procedure, use report_finding_or_observation.)'
            ),
            'contrastive_boundaries': [
                {
                    'against': 'provide_background_or_context',
                    'rule': (
                        'OWN-WORK RULE: Any sentence describing how THIS study/report collected data, '
                        'ran tests, configured instruments, or applied criteria belongs to '
                        'describe_method_or_procedure, NEVER provide_background_or_context. Reserve '
                        'provide_background_or_context strictly for external prior literature, '
                        'standing regulations, or general domain framing.'
                    ),
                },
                {
                    'against': 'report_finding_or_observation',
                    'rule': (
                        'Choose describe_method_or_procedure for what was done (inputs, apparatus, '
                        'model setup, sample criteria); choose report_finding_or_observation for what '
                        'was observed or obtained as an output.'
                    ),
                },
                {
                    'against': 'define_or_classify',
                    'rule': (
                        'Choose describe_method_or_procedure for operational actions performed; '
                        'choose define_or_classify when formally defining a term or taxonomy.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'Each core sample was oven-dried at 105 C for 24 hours before weighing on an analytical balance.',
                    'syn-v3-r05-1',
                ),
                _ex(
                    'We trained a five-fold cross-validated gradient-boosted tree using weather and traffic covariates.',
                    'syn-v3-r05-2',
                ),
                _ex(
                    'Inspectors audited all twelve substation logs using the standardized checklist in Appendix A.',
                    'syn-v3-r05-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Mean dry mass decreased by 6.4% after 24 hours of oven drying.',
                    'Reports an observed result -> report_finding_or_observation.',
                ),
                _nm(
                    'Section 3 outlines the structure of the evaluation chapters.',
                    'Pure structural signposting -> provide_background_or_context.',
                ),
            ],
        },
        {
            'name': 'report_finding_or_observation',
            'definition': (
                'Reports what THIS report, study, or author (or cited empirical work) measured, '
                'observed, inspected, recorded, or estimated — including baseline facts and current '
                'case measurements of the investigated subject.'
            ),
            'test': (
                'Does the sentence report what was measured, observed, inspected, recorded, or '
                'estimated empirically in this investigation (including baseline facts of the '
                'investigated case)? (Own-work observation -> ALWAYS report_finding_or_observation, '
                'NOT provide_background_or_context; if it compares two named conditions as its main '
                'point, use compare_or_contrast; if it gives an explicit causal/mechanistic link '
                'for *why*, use explain_mechanism_or_cause.)'
            ),
            'contrastive_boundaries': [
                {
                    'against': 'provide_background_or_context',
                    'rule': (
                        'OWN-WORK & BACKGROUND-EXCLUSION RULE: Statements describing what THIS '
                        'report/study/author measured, observed, inspected, or recorded belong to '
                        'report_finding_or_observation, even when stating baseline facts or '
                        'descriptive counts of the investigated case. Reserve '
                        'provide_background_or_context strictly for external prior literature, '
                        'standing regulations/standards, or scene-setting OUTSIDE the present '
                        'investigation.'
                    ),
                },
                {
                    'against': 'explain_mechanism_or_cause',
                    'rule': (
                        'CAUSAL-LINK RULE: Choose report_finding_or_observation when stating *what* '
                        'happened, was measured, or was observed without an explicit causal link; '
                        'choose explain_mechanism_or_cause ONLY when stating an explicit causal or '
                        'mechanistic link (why/how X produces Y).'
                    ),
                },
                {
                    'against': 'describe_method_or_procedure',
                    'rule': (
                        'Choose report_finding_or_observation for observed outputs/outcomes and '
                        'recorded case states; choose describe_method_or_procedure for protocol setup.'
                    ),
                },
                {
                    'against': 'compare_or_contrast',
                    'rule': (
                        'Choose report_finding_or_observation for a single group/system measurement '
                        'or overall pattern; choose compare_or_contrast when contrasting two or more '
                        'named conditions or baselines.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'Across all 42 test rigs, median bearing temperature stabilized at 68.4 C within two hours.',
                    'syn-v3-r06-1',
                ),
                _ex(
                    'Field inspection recorded three corroded flange bolts on the intake manifold of Unit 2.',
                    'syn-v3-r06-2',
                ),
                _ex(
                    'Only 12% of surveyed operators reported using automated backup alerts in daily operations.',
                    'syn-v3-r06-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Bearing temperature stabilized because oil viscosity dropped into the laminar regime.',
                    'Explicit causal mechanism explaining why -> explain_mechanism_or_cause.',
                ),
                _nm(
                    'National grid standards require annual thermal inspection of high-voltage flanges.',
                    'Standing external regulation outside this study -> provide_background_or_context.',
                ),
            ],
        },
        {
            'name': 'explain_mechanism_or_cause',
            'definition': (
                'Explicitly explains why or how a phenomenon, system behavior, or result occurs via '
                'a stated causal or mechanistic link (how/why X produces, drives, or governs Y) — '
                'never a bare finding, taxonomic definition, or study limitation.'
            ),
            'test': (
                'CAUSAL-LINK TEST: Does the sentence state an explicit causal or mechanistic link '
                'explaining *why* or *how* X produces, drives, or governs Y in the investigated '
                'system or phenomenon? (If it states a caveat/failure/limitation -> '
                'state_limitation_or_caveat; if it merely reports an observation without a causal '
                'link -> report_finding_or_observation; if it formally defines a term or class -> '
                'define_or_classify.)'
            ),
            'contrastive_boundaries': [
                {
                    'against': 'report_finding_or_observation',
                    'rule': (
                        'CAUSAL-LINK RULE: Choose explain_mechanism_or_cause ONLY when an explicit '
                        'causal or mechanistic link (why/how X produces Y) is stated; mere '
                        'description of an empirical finding or trend belongs to '
                        'report_finding_or_observation.'
                    ),
                },
                {
                    'against': 'state_limitation_or_caveat',
                    'rule': (
                        'LIMITATION-PRIORITY RULE: If the sentence\'s primary purpose is to flag a '
                        'constraint, caveat, failure mode, or scope restriction (even while naming '
                        'its cause), choose state_limitation_or_caveat, NOT '
                        'explain_mechanism_or_cause.'
                    ),
                },
                {
                    'against': 'define_or_classify',
                    'rule': (
                        'Choose explain_mechanism_or_cause for causal/mechanistic relationships '
                        '(how/why X affects Y); choose define_or_classify for formal definitions or '
                        'taxonomic categories.'
                    ),
                },
                {
                    'against': 'provide_background_or_context',
                    'rule': (
                        'BACKGROUND-EXCLUSION RULE: Explaining how the investigated system behaves '
                        'or why an outcome occurs belongs to explain_mechanism_or_cause, NEVER '
                        'provide_background_or_context.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'The sharp pressure drop occurs because dissolved gas nucleates into bubbles as flow accelerates through the nozzle.',
                    'syn-v3-r07-1',
                ),
                _ex(
                    'This pattern indicates that storage bottlenecks, rather than CPU throughput, drive tail latency at high concurrency.',
                    'syn-v3-r07-2',
                ),
                _ex(
                    'Under incompressible flow conditions, narrowing the channel increases velocity and lowers static wall pressure.',
                    'syn-v3-r07-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Pressure dropped by 34 kPa across the nozzle throat.',
                    'Reports the measurement without a causal link -> report_finding_or_observation.',
                ),
                _nm(
                    'Because sensor logs were truncated during storms, the model cannot estimate peak surge loads.',
                    'Primary purpose is a data-gap limitation -> state_limitation_or_caveat.',
                ),
                _nm(
                    'Cavitation number is defined as the ratio of local pressure margin to dynamic pressure.',
                    'Formal metric definition without a causal link -> define_or_classify.',
                ),
            ],
        },
        {
            'name': 'provide_background_or_context',
            'definition': (
                'Strictly reserved for external prior literature, historical or regulatory setting, '
                'pure scene-setting BEFORE/OUTSIDE the present investigation, or document '
                'signposting — never own findings, own methods, system mechanisms, or limitations.'
            ),
            'test': (
                'BACKGROUND-EXCLUSION TEST (ask ONLY after checking roles 1-7): Does the sentence '
                'strictly provide external prior literature, historical/regulatory setting, pure '
                'scene-setting BEFORE/OUTSIDE the present investigation, or document signposting? '
                '(NEVER use for limitations -> state_limitation_or_caveat; NEVER use for system '
                'mechanisms -> explain_mechanism_or_cause; NEVER use for THIS study\'s measurements '
                '-> report_finding_or_observation or methods -> describe_method_or_procedure.)'
            ),
            'contrastive_boundaries': [
                {
                    'against': 'report_finding_or_observation',
                    'rule': (
                        'STRICT EXCLUSION: Do NOT place this study\'s own measurements, observations, '
                        'inspections, or case baseline facts in provide_background_or_context; they '
                        'belong to report_finding_or_observation.'
                    ),
                },
                {
                    'against': 'describe_method_or_procedure',
                    'rule': (
                        'STRICT EXCLUSION: Do NOT place this study\'s own data collection, testing, '
                        'instrument configuration, or analytical steps in '
                        'provide_background_or_context; they belong to describe_method_or_procedure.'
                    ),
                },
                {
                    'against': 'explain_mechanism_or_cause',
                    'rule': (
                        'BACKGROUND-EXCLUSION RULE: Strictly reserve provide_background_or_context '
                        'for external prior literature, historical/regulatory setting, or pure '
                        'scene-setting OUTSIDE the investigation — NEVER for explaining how the '
                        'investigated system behaves (explain_mechanism_or_cause).'
                    ),
                },
                {
                    'against': 'state_limitation_or_caveat',
                    'rule': (
                        'LIMITATION-PRIORITY RULE: Never place caveats, constraints, data gaps, or '
                        'methodological weaknesses in provide_background_or_context; they belong to '
                        'state_limitation_or_caveat.'
                    ),
                },
                {
                    'against': 'other',
                    'rule': (
                        'Any coherent prose sentence introducing a topic, citing standing standards, '
                        'stating framing premises, or signposting sections belongs to '
                        'provide_background_or_context, NOT other.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'Urban district heating networks supply over half of residential space heating in northern Europe.',
                    'syn-v3-r08-1',
                ),
                _ex(
                    'In this section, we review prior sensor-placement heuristics before introducing our optimization model.',
                    'syn-v3-r08-2',
                ),
                _ex(
                    'Under the 2024 regional grid code, transmission operators must publish annual reliability disclosures.',
                    'syn-v3-r08-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Our audit recorded 14 unplanned transformer trips across the four monitored substations in 2023.',
                    'Own-work observation of the investigated case -> report_finding_or_observation.',
                ),
                _nm(
                    'Thermal expansion widens the rotor clearance and lowers compressor efficiency at high load.',
                    'Explains how the investigated system behaves -> explain_mechanism_or_cause.',
                ),
                _nm(
                    'Because archive records omit rural feeders, this study cannot evaluate off-grid outages.',
                    'States a data-gap limitation -> state_limitation_or_caveat.',
                ),
            ],
        },
    ]

    marks = [
        # Mark 1: hedged (PRESERVED VERBATIM from MV-64; passed at kappa 0.7042)
        {
            'name': 'hedged',
            'definition': (
                'Contains an explicit epistemic, uncertainty, or possibility marker ("may", "might", '
                '"could", "likely", "appears", "suggests", "approximately", "tentatively", "uncertain") '
                'that modifies a claim.'
            ),
            'test': (
                'Does the sentence contain an explicit epistemic/uncertainty/possibility marker '
                '("may", "might", "could", "likely", "appears", "suggests", "approximately", '
                '"tentatively", "uncertain") modifying a claim?'
            ),
            'no': (
                'Do NOT mark yes for plain past-tense empirical reporting, polite recommendations '
                '("should", "we recommend"), physical/domain conditionals without epistemic '
                'uncertainty ("if pressure exceeds 5 bar, the valve opens"), or factual dispersion '
                'statistics ("SD = 0.4").'
            ),
            'threshold_calibration': (
                'STRICT POSITIVE THRESHOLD: Mark yes ONLY when an explicit lexical epistemic/uncertainty '
                'marker ("may", "might", "could", "likely", "appears", "suggests", "approximately", '
                '"tentatively", "uncertain") directly softens certainty of a claim. When in doubt on '
                'plain reporting, recommendations, or domain conditions without such a marker, mark NO.'
            ),
            'yes_line': True,
            'contrastive_boundaries': [
                {
                    'against': 'scope_or_limitation',
                    'rule': (
                        'hedged marks epistemic uncertainty ("may", "suggests", "likely"); '
                        'scope_or_limitation marks an explicit applicability boundary ("only for", '
                        '"limited to", "does not cover"). Both may co-occur only if both explicit '
                        'cues are present.'
                    ),
                },
                {
                    'against': 'boosted',
                    'rule': 'hedged weakens epistemic force; boosted amplifies epistemic certainty.',
                },
            ],
            'examples': [
                _ex(
                    'Elevated nitrate levels may partly account for the algal bloom observed in late summer.',
                    'syn-v3-m01-1',
                ),
                _ex(
                    'The preliminary residuals suggest that a nonlinear response curve is likely more appropriate.',
                    'syn-v3-m01-2',
                ),
                _ex(
                    'This discrepancy appears to reflect approximately two weeks of calibration drift.',
                    'syn-v3-m01-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Operators should inspect the intake valve whenever pressure exceeds 5 bar.',
                    'Polite recommendation + domain condition, NO epistemic uncertainty marker -> no.',
                ),
                _nm(
                    'The sensor recorded a mean error of 1.2% with a standard deviation of 0.3% during the trial.',
                    'Plain past-tense empirical reporting without an epistemic hedge -> no.',
                ),
            ],
        },
        # Mark 2: boosted (V3 CALIBRATED; MV-64 kappa 0.5079, A=3.45% vs B=1.31%)
        {
            'name': 'boosted',
            'definition': (
                'Contains an explicit lexical epistemic certainty or emphatic evidential booster '
                '("clearly", "undoubtedly", "conclusively", "definitely", "must", "strongly confirms", '
                '"unmistakably") that explicitly amplifies certainty or evidential force.'
            ),
            'test': (
                'Does the sentence contain an explicit lexical certainty/emphatic booster '
                '("clearly", "undoubtedly", "conclusively", "definitely", "must", "strongly confirms", '
                '"unmistakably") amplifying epistemic certainty — NOT a plain declarative assertion, '
                'ordinary strong adjective, or mere factual certainty?'
            ),
            'no': (
                'Do NOT mark yes for plain declarative assertions ("the rate rose 10%", "the catalyst '
                'remains active"), ordinary strong or value/quality adjectives ("effective", '
                '"important", "major", "substantial", "superior" -> evaluative), or mere factual '
                'certainty without an explicit lexical epistemic booster.'
            ),
            'threshold_calibration': (
                'STRICT POSITIVE THRESHOLD: Mark yes ONLY when an explicit lexical certainty or '
                'emphatic epistemic booster appears ("clearly", "undoubtedly", "conclusively", '
                '"definitely", "must", "strongly confirms", "unmistakably"). Strictly EXCLUDE plain '
                'declarative assertions, ordinary strong adjectives ("major", "large", "significant"), '
                'value judgments ("effective", "critical"), and mere factual certainty without an '
                'explicit epistemic booster — when in doubt, mark NO.'
            ),
            'yes_line': True,
            'contrastive_boundaries': [
                {
                    'against': 'evaluative',
                    'rule': (
                        'STRICT BOUNDARY: boosted = EXPLICIT LEXICAL EPISTEMIC CERTAINTY ("clearly", '
                        '"undoubtedly", "conclusively", "definitely", "must", "strongly confirms", '
                        '"unmistakably"); evaluative = VALUE/QUALITY JUDGMENT ("effective", '
                        '"important", "superior", "poor", "critical"). "This method is highly '
                        'effective" is evaluative=yes, boosted=no.'
                    ),
                },
                {
                    'against': 'hedged',
                    'rule': 'boosted explicitly raises epistemic certainty; hedged lowers certainty.',
                },
            ],
            'examples': [
                _ex(
                    'The ablation results conclusively demonstrate that attention masking is required for stability.',
                    'syn-v3-m02-1',
                ),
                _ex(
                    'These measurements clearly and strongly confirm that leakage occurs exclusively at the flange joint.',
                    'syn-v3-m02-2',
                ),
                _ex(
                    'Independent replication unmistakably shows that the pressure seal must withstand repeated thermal shock.',
                    'syn-v3-m02-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'The revised filter is a highly effective and practical solution for small plants.',
                    'Ordinary strong value/quality adjective ("highly effective"), NOT an explicit epistemic booster -> no (evaluative=yes).',
                ),
                _nm(
                    'Throughput increased by 45% after replacing the intake manifold.',
                    'Plain declarative factual assertion with no explicit epistemic booster -> no.',
                ),
                _nm(
                    'The experiment showed a major reduction in turbine vibration across all six load steps.',
                    'Plain declarative reporting + magnitude adjective ("major"), no explicit lexical epistemic booster -> no.',
                ),
            ],
        },
        # Mark 3: cites_source (PRESERVED VERBATIM from MV-64; passed at kappa 0.6029)
        {
            'name': 'cites_source',
            'definition': (
                'Explicitly attributes a claim, method, dataset, or finding to an external source via '
                'an in-text citation, reference bracket, named author/organization, or named prior study.'
            ),
            'test': (
                'Does the sentence explicitly cite or attribute information to an external '
                'publication, author, standard, or named prior study?'
            ),
            'no': (
                'Do NOT mark yes for internal self-references ("Table 2", "Section 4", "our previous '
                'experiment") or unnamed vague phrases ("some people say").'
            ),
            'yes_line': True,
            'contrastive_boundaries': [
                {
                    'against': 'signposting_or_metadiscourse',
                    'rule': (
                        'cites_source points OUTSIDE the current document to an external work/standard; '
                        'signposting_or_metadiscourse points INSIDE the current document (Section 2, '
                        'Figure 3, this paper).'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'We follow the three-stage normalization procedure introduced by Lindholm et al. (2021).',
                    'syn-v3-m03-1',
                ),
                _ex(
                    'Ambient noise thresholds were set according to ISO 1996-2 [14].',
                    'syn-v3-m03-2',
                ),
                _ex(
                    'As documented in the 2023 World Energy Outlook, grid-scale battery costs fell sharply.',
                    'syn-v3-m03-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'As shown in Figure 4, error rates plateau after 20 epochs.',
                    'Internal cross-reference, not an external source -> no (signposting=yes).',
                ),
                _nm(
                    'Previous work has often overlooked cold-start transients.',
                    'General mention without citing any specific source/author/reference -> no.',
                ),
            ],
        },
        # Mark 4: quantified (PRESERVED VERBATIM from MV-64; passed at kappa 0.7662)
        {
            'name': 'quantified',
            'definition': (
                'States a substantive quantity, measurement, count, percentage, statistical value, or '
                'numeric parameter (excluding bare calendar years, citation numbers, and '
                'section/table/figure labels).'
            ),
            'test': (
                'Does the sentence state at least one substantive numeric measurement, count, '
                'percentage, ratio, or quantitative value (ignoring bare years, reference brackets, '
                'and section/figure/table numbers)?'
            ),
            'no': (
                'Do NOT mark yes if the only numbers in the sentence are calendar years ("in 2022"), '
                'citation brackets ("[12]"), list/section/figure/table identifiers ("Section 3", '
                '"Table 1"), or model version names ("v2").'
            ),
            'yes_line': True,
            'contrastive_boundaries': [
                {
                    'against': 'cites_source',
                    'rule': 'Citation years and reference numbers ("[14]", "(2021)") do NOT count as quantified.',
                },
                {
                    'against': 'signposting_or_metadiscourse',
                    'rule': 'Section/table/figure indices ("Section 3", "Figure 2") do NOT count as quantified.',
                },
            ],
            'examples': [
                _ex(
                    'Average power consumption fell by 14.5% across the 28 monitored substations.',
                    'syn-v3-m04-1',
                ),
                _ex(
                    'Each test batch contained exactly twelve specimens cured for 48 hours.',
                    'syn-v3-m04-2',
                ),
                _ex(
                    'Correlation between soil moisture and runoff reached r = 0.81 (p < 0.001).',
                    'syn-v3-m04-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'In Section 3, we review the 2021 protocol [7].',
                    'Only section index, calendar year, and citation bracket -> no.',
                ),
                _nm(
                    'Demand rose substantially during the winter quarter.',
                    'Qualitative magnitude word ("substantially") without a quantity -> no.',
                ),
            ],
        },
        # Mark 5: evaluative (PRESERVED VERBATIM from MV-64; passed at kappa 0.6303)
        {
            'name': 'evaluative',
            'definition': (
                'Expresses a value, quality, desirability, adequacy, or importance judgment about a '
                'method, result, problem, or entity (e.g., "effective", "superior", "poor", '
                '"critical", "promising", "inadequate", "robust", "useful").'
            ),
            'test': (
                'Does the sentence express an explicit value, quality, adequacy, or importance '
                'judgment rather than a purely neutral description or pure epistemic certainty?'
            ),
            'no': (
                'Do NOT mark yes for purely epistemic certainty adverbs ("clearly", "undoubtedly" -> '
                'boosted) or neutral numerical comparisons without value words ("Group A was 2 ms '
                'faster than Group B").'
            ),
            'yes_line': True,
            'contrastive_boundaries': [
                {
                    'against': 'boosted',
                    'rule': (
                        'STRICT BOUNDARY: evaluative = VALUE/QUALITY/IMPORTANCE ("effective", "poor", '
                        '"critical", "robust", "superior"); boosted = EPISTEMIC CERTAINTY ("clearly", '
                        '"proves", "conclusively", "undoubtedly").'
                    ),
                },
                {
                    'against': 'comparative_or_contrastive',
                    'rule': (
                        'A neutral comparison ("higher than") is comparative=yes, evaluative=no; a '
                        'value-laden comparison ("far superior to") is both yes.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'The dual-membrane design offers a robust and cost-effective alternative for remote clinics.',
                    'syn-v3-m05-1',
                ),
                _ex(
                    'Current inspection intervals are inadequate for detecting early fatigue cracks.',
                    'syn-v3-m05-2',
                ),
                _ex(
                    'Maintaining cold-chain integrity is critical for vaccine stability during rural transport.',
                    'syn-v3-m05-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'These data conclusively prove that the reaction is first-order.',
                    'Epistemic certainty without value judgment -> no (boosted=yes).',
                ),
                _nm(
                    'Reactor A operated at 310 K whereas Reactor B operated at 325 K.',
                    'Neutral factual comparison without quality/value judgment -> no.',
                ),
            ],
        },
        # Mark 6: comparative_or_contrastive (PRESERVED VERBATIM from MV-64; passed at kappa 0.6280)
        {
            'name': 'comparative_or_contrastive',
            'definition': (
                'Contains an explicit comparison or contrast between at least two named entities, '
                'conditions, periods, groups, or baselines ("higher than", "compared with", '
                '"whereas", "in contrast to", "differs from", "unlike", "exceeds").'
            ),
            'test': (
                'Does the sentence explicitly compare or contrast at least TWO named entities, '
                'conditions, periods, groups, or baselines using explicit comparative/contrastive '
                'language ("higher than", "compared with", "whereas", "in contrast to", "differs '
                'from", "unlike", "exceeds")?'
            ),
            'no': (
                'Do NOT mark yes for standalone measurements, single-entity trends over time without '
                'two explicitly named comparators ("temperature rose during the test"), simple lists '
                'or enumerations ("the rig includes a pump, valve, and sensor"), or bare superlatives '
                'without an explicit comparison set.'
            ),
            'threshold_calibration': (
                'STRICT POSITIVE THRESHOLD: Mark yes ONLY when TWO distinct named comparators '
                '(entities, conditions, periods, groups, or baselines) are explicitly compared or '
                'contrasted in the sentence ("higher than", "compared with", "whereas", "in contrast '
                'to", "differs from", "unlike", "exceeds"). Standalone measurements, single-entity '
                'trends without an explicit second comparator, and simple lists MUST be marked NO.'
            ),
            'yes_line': True,
            'contrastive_boundaries': [
                {
                    'against': 'evaluative',
                    'rule': (
                        'comparative_or_contrastive requires an explicit two-sided comparison or '
                        'contrast between named comparators, whether neutral or value-laden; a '
                        'standalone quality judgment ("fast and reliable") is NO.'
                    ),
                },
                {
                    'against': 'causal_or_explanatory',
                    'rule': (
                        'A single-system cause-effect change ("cooling reduced pressure") without a '
                        'named second comparator is causal_or_explanatory=yes, '
                        'comparative_or_contrastive=no.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'Ceramic bearings exhibited 30% lower wear than steel bearings under identical loads.',
                    'syn-v3-m06-1',
                ),
                _ex(
                    'Unlike the baseline heuristic, the dynamic scheduler keeps queue depth below five jobs.',
                    'syn-v3-m06-2',
                ),
                _ex(
                    'Failure rates in 2024 differed markedly from those recorded during the 2019 pilot.',
                    'syn-v3-m06-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Outlet pressure increased steadily over the six-hour test run.',
                    'Single-entity trend with no explicit second comparator -> no.',
                ),
                _nm(
                    'The monitoring kit records flow rate, inlet temperature, and dissolved oxygen.',
                    'Simple list of items without comparing or contrasting them -> no.',
                ),
            ],
        },
        # Mark 7: scope_or_limitation (V3 CALIBRATED; MV-64 kappa 0.5207, A=7.87% vs B=3.85%)
        {
            'name': 'scope_or_limitation',
            'definition': (
                'Contains an explicit boundary, caveat, or applicability restriction limiting the '
                'validity or coverage of a claim, model, or analysis ("only applies to", "limited '
                'to", "does not cover", "caveat", "cannot be generalized", "excluding", "within the '
                'range of").'
            ),
            'test': (
                'Does the sentence contain an explicit boundary, caveat, or applicability restriction '
                '("only applies to", "limited to", "does not cover", "caveat", "cannot be '
                'generalized", "excluding", "within the range of") restricting the validity/scope of '
                'a claim — NOT ordinary technical parameters, routine method descriptions, or '
                'general conditionals?'
            ),
            'no': (
                'Do NOT mark yes for ordinary technical parameters ("tested at 20 C for 4 hours"), '
                'routine method descriptions ("we filtered out entries below 5 Hz"), general '
                'physical/operational conditionals that do not restrict a claim\'s validity ("if '
                'pressure exceeds 5 bar, the relief valve opens"), or general epistemic hedging '
                '("may", "might" -> hedged).'
            ),
            'threshold_calibration': (
                'STRICT POSITIVE THRESHOLD: Mark yes ONLY when an explicit boundary, caveat, or '
                'applicability restriction restricts the validity or coverage of a claim/model/study '
                '("only applies to", "limited to", "does not cover", "caveat", "cannot be '
                'generalized", "excluding", "within the range of"). Strictly EXCLUDE ordinary '
                'technical parameters, routine method/setup descriptions, and general conditionals '
                'that do not restrict the validity/scope of a claim — when in doubt, mark NO.'
            ),
            'yes_line': True,
            'contrastive_boundaries': [
                {
                    'against': 'hedged',
                    'rule': (
                        'scope_or_limitation names an explicit validity/applicability restriction '
                        '("only applies to", "limited to", "does not cover", "cannot be generalized", '
                        '"excluding"); hedged softens epistemic certainty ("may", "suggests").'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'This correlation only applies to laminar flows within the range of Reynolds numbers below 2,000.',
                    'syn-v3-m07-1',
                ),
                _ex(
                    'Our cost model does not cover off-grid storage, excluding decommissioning expenses as a key caveat.',
                    'syn-v3-m07-2',
                ),
                _ex(
                    'Because the dataset is limited to coastal sites, these estimates cannot be generalized to inland basins.',
                    'syn-v3-m07-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Each specimen was tested at 20 C and 50% relative humidity for four hours.',
                    'Ordinary technical parameter description, not a validity/scope restriction -> no.',
                ),
                _nm(
                    'We trained the classifier on 2022 log files using a five-fold cross-validation split.',
                    'Routine method description without restricting claim validity -> no.',
                ),
                _nm(
                    'If inlet pressure exceeds 5 bar, the bypass valve opens automatically to protect the pump.',
                    'General operational conditional that does not restrict claim validity/scope -> no.',
                ),
            ],
        },
        # Mark 8: causal_or_explanatory (PRESERVED VERBATIM from MV-64; passed at kappa 0.6805)
        {
            'name': 'causal_or_explanatory',
            'definition': (
                'Explicitly asserts a cause-effect, mechanism, or reason-consequence relation '
                '(e.g., "because", "due to", "leads to", "causes", "driven by", "results in", '
                '"therefore", "by reducing").'
            ),
            'test': (
                'Does the sentence explicitly state that one factor causes, drives, explains, or '
                'leads to another?'
            ),
            'no': (
                'Do NOT mark yes for mere temporal sequence ("after X, Y occurred") or bare '
                'statistical association ("X correlates with Y") without causal/explanatory language.'
            ),
            'yes_line': True,
            'contrastive_boundaries': [
                {
                    'against': 'comparative_or_contrastive',
                    'rule': (
                        'causal_or_explanatory requires an explicit cause/reason/mechanism link, not '
                        'merely a difference between two groups.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'Voltage sag occurred because two feeder lines tripped simultaneously during the storm.',
                    'syn-v3-m08-1',
                ),
                _ex(
                    'Preheating the substrate reduces thermal shock and consequently prevents micro-cracking.',
                    'syn-v3-m08-2',
                ),
                _ex(
                    'The sharp decline in latency is driven by eliminating lock contention in the write buffer.',
                    'syn-v3-m08-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Voltage sag was strongly correlated with afternoon ambient temperature.',
                    'Correlation only, no causal/explanatory assertion -> no.',
                ),
                _nm(
                    'First we flushed the line, and then we recorded the outlet pressure.',
                    'Temporal sequence of steps, not causal explanation -> no.',
                ),
            ],
        },
        # Mark 9: signposting_or_metadiscourse (PRESERVED VERBATIM from MV-64; passed at kappa 0.6190)
        {
            'name': 'signposting_or_metadiscourse',
            'definition': (
                'Refers explicitly to the document\'s own structure, sections, tables, figures, '
                'equations, or argument progression (e.g., "in Section 3", "as shown in Table 2", '
                '"we next examine", "this paper investigates").'
            ),
            'test': (
                'Does the sentence explicitly refer to the current document, its sections/figures/'
                'tables, or the authors\' organizational roadmap?'
            ),
            'no': (
                'Do NOT mark yes for citations to external papers ("Smith 2020" -> cites_source) or '
                'ordinary first-person experimental actions ("we dried the samples").'
            ),
            'yes_line': True,
            'contrastive_boundaries': [
                {
                    'against': 'cites_source',
                    'rule': (
                        'signposting_or_metadiscourse refers INSIDE the current document; '
                        'cites_source refers OUTSIDE to external literature or standards.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'Section 4 details the finite-element mesh and boundary conditions.',
                    'syn-v3-m09-1',
                ),
                _ex(
                    'As summarized in Table 3, all three configurations met the target tolerance.',
                    'syn-v3-m09-2',
                ),
                _ex(
                    'In the remainder of this report, we focus on long-term maintenance costs.',
                    'syn-v3-m09-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'We dried each core sample at 105 C for 24 hours.',
                    'Reports an experimental step, not document structure -> no.',
                ),
                _nm(
                    'As reported by Patel et al. (2022), corrosion accelerates above 60% humidity.',
                    'External citation, not internal signposting -> no (cites_source=yes).',
                ),
            ],
        },
    ]

    scheme = {
        'meta': {
            'status': 'LLM-built candidate for MV-67 (D-112 v3) testing (not MV-44 operator-edited scheme)',
            'row': 'MV-67',
            'decision': 'D-112',
            'version': 'v3',
            'examples_origin': 'strictly synthetic technical-report sentences (zero private corpus text)',
            'changes_from_mv64': (
                'Collapsed ultra-rare refute_or_reject (1.31% share, kappa 0.3668) into '
                'compare_or_contrast and state_limitation_or_caveat; kept OWN_WORK_RULE and added '
                'Limitation-Priority Rule, Background-Exclusion & Causal-Link Rule, and tightened '
                'define_or_classify vs explain_mechanism_or_cause boundary; preserved all 7 passing '
                'marks verbatim from MV-64 and added Positive-Threshold Calibration & Strict '
                'Exclusion Rules + sharper near-misses on boosted and scope_or_limitation.'
            ),
        },
        'other': (
            'ONLY for non-prose fragments, bare headings, captions, or formulas that perform none of '
            'roles 1-8. Do NOT default to other for a normal prose sentence: pick the closest of '
            'roles 1-8 using the Limitation-Priority, Own-Work, Background-Exclusion & Causal-Link, '
            'and contrastive boundary rules below.'
        ),
        'examples_line': False,
        'roles': roles,
        'marks': marks,
    }
    return cl.check_scheme(scheme)


# --- Prompt builders & parsers ------------------------------------------------------------------------------------

def build_role_prompt(view: dict, chunk: tuple[int, int], scheme: dict) -> str:
    """Build the D-112 v3 role prompt with Limitation-Priority, Own-Work, Background-Exclusion &
    Causal-Link rules, operational tests, contrastive boundaries, 3 positive examples, and 2-3
    near-miss examples per role."""
    lines = [
        'Inventory (role name: operational definition):',
        *(f"- {r['name']}: {r['definition']}" for r in scheme['roles']),
        f"- other: {scheme['other']}",
        '',
        LIMITATION_PRIORITY_RULE,
        '',
        OWN_WORK_RULE,
        '',
        BACKGROUND_EXCLUSION_AND_CAUSAL_LINK_RULE,
        '',
        'Decision procedure (ask in order 1..N; take the FIRST role whose binary test is answered yes):',
        *(f"{k}. {r['test']} Then {r['name']}." for k, r in enumerate(scheme['roles'], 1)),
        (
            f"{len(scheme['roles']) + 1}. Otherwise: other. IMPORTANT: Do NOT default to other for "
            'ordinary prose sentences; use provide_background_or_context for external background/'
            'signposting and other ONLY for non-prose fragments or genuinely unclassifiable items.'
        ),
        '',
        'Contrastive boundary rules for close pairs:',
    ]
    for r in scheme['roles']:
        for cb in r.get('contrastive_boundaries', []):
            lines.append(f"- {r['name']} vs {cb['against']}: {cb['rule']}")
    lines.append('')
    lines.append('Worked positive examples (role name: sentence):')
    for r in scheme['roles']:
        for ex in r['examples']:
            lines.append(f"- {r['name']}: {' '.join(ex['text'].split())}")
    lines.append('')
    lines.append('Near-miss examples (do NOT confuse these):')
    for r in scheme['roles']:
        for nm in r.get('near_misses', []):
            lines.append(f"- NOT {r['name']}: {' '.join(nm['text'].split())} [{nm['why_not']}]")
    inventory_text = '\n'.join(lines)
    return cl._own.role_prompt(view, chunk, inventory_text)


def build_mark_prompt(view: dict, chunk: tuple[int, int], mark: dict) -> str:
    """Build the D-112 v3 mark prompt with operational definition, Positive-Threshold Calibration
    rules (when present), contrastive boundaries, 3 positive examples, and 2-3 near-miss examples."""
    asked = {k: mark[k] for k in ('test', 'no', 'definition')} | (dict(source='list 2') if mark['yes_line'] else {})
    base = cl._own.mark_prompt([(view, i) for i in range(*chunk)], asked)
    extras: list[str] = []
    if mark.get('threshold_calibration'):
        extras.append('Positive-Threshold Calibration & Strict Exclusion Rules:')
        extras.append(f"- {mark['threshold_calibration']}")
    if mark.get('contrastive_boundaries'):
        extras.append('Contrastive boundary rules:')
        for cb in mark['contrastive_boundaries']:
            extras.append(f"- vs {cb['against']}: {cb['rule']}")
    extras.append('Examples of yes:')
    for ex in mark['examples']:
        extras.append(f"- {' '.join(ex['text'].split())}")
    if mark.get('near_misses'):
        extras.append('Near-miss examples of no:')
        for nm in mark['near_misses']:
            extras.append(f"- {' '.join(nm['text'].split())} [{nm['why_not']}]")
    block = '\n\n' + '\n'.join(extras)
    marker = '\n\nReply with one line per sentence'
    if marker in base:
        return base.replace(marker, block + marker, 1)
    return base + block


def parse_roles(reply: str, n: int, names: list[str] | tuple[str, ...]) -> list[int | None]:
    """Parse numbered role answers via closed_labelling._own.parse_roles (1..N, 0=other, None=unparsed)."""
    return cl._own.parse_roles(reply or '', n, list(names))


def parse_marks(reply: str, n: int) -> list[str | None]:
    """Parse numbered mark answers via closed_labelling._own.parse_marks ('yes'|'no'|'unsure'|None)."""
    return cl._own.parse_marks(reply or '', n)


# --- Dual-card local config & validation (0.00 USD cloud spend) ---------------------------------------------------

def build_config() -> dict:
    """Build MV-67 Step 2 config: independent local 3090 readers on c0 and c2 (0.00 USD cloud spend)."""
    return {
        'readers': [
            {
                'provider': 'local',
                'model': READER_A_MODEL,
                'base_url': None,
                'price': None,
                'cap_usd': None,
                'timeout': 300,
                'max_tokens': 4096,
                'roles_a_request': 10,
                'marks_a_request': 10,
                'tokens_per_byte': 0.5,
            },
            {
                'provider': 'local',
                'model': READER_B_MODEL,
                'base_url': None,
                'price': None,
                'cap_usd': None,
                'timeout': 300,
                'max_tokens': 4096,
                'roles_a_request': 10,
                'marks_a_request': 10,
                'tokens_per_byte': 0.5,
            },
        ],
        'gates': {
            'kappa': {'least': 0.60},
            'outside': {'most': 0.25},
            'bootstrap': {'resamples': 2000, 'seed': 67001, 'unit': 'whole_document', 'ci': 0.95},
            'soft': {'most_without': 0.05},
            'relabel': {'share': 0.10, 'least': 0.85, 'seed': 67002},
            'examples': {'least': 10, 'documents': 2, 'areas': 2, 'seed': 67003},
            'folds': {'number': 5, 'seed': 67004},
            'audit': {'number': 40, 'seed': 67005},
        },
        'step2_contract': STEP2_CONTRACT,
    }


def check_dual_local_config(config: dict) -> dict:
    """Validate MV-67 dual-card local config supporting independent c0 + c2 readers (D-102, D-103)."""
    cl._need(config, dict(readers=cl._list, gates=lambda x: isinstance(x, dict)), 'the config')
    readers = config['readers']
    if len(readers) != 2:
        raise SystemExit('refused: the config must name exactly two readers')
    cards = []
    for i, r in enumerate(readers, 1):
        where = f'reader {i}'
        cl._need(r, cl.READER, where)
        if r['provider'] != cl.LOCAL:
            raise SystemExit(f'refused: {where}: MV-67 requires local provider (0.00 USD cloud spend)')
        if r.get('base_url') is not None or r.get('price') is not None or r.get('cap_usd') is not None:
            raise SystemExit(
                f'refused: {where}: local reader must have base_url, price, and cap_usd set to null'
            )
        model = r['model']
        if 'split' in model.lower() or not LOCAL_CARD_RE.match(model):
            raise SystemExit(f'refused: {where}: model must be a non-split c0. or c2. alias')
        cards.append(card_rule.card_of(model))
    if readers[0]['model'] == readers[1]['model']:
        raise SystemExit('refused: both readers cannot be the same model')
    if set(cards) != {'c0', 'c2'}:
        raise SystemExit('refused: MV-67 readers must run on independent cards c0 and c2')
    for gate, fields in cl.GATES.items():
        cl._need(config['gates'].get(gate), fields, f'gate {gate}')
    cl._need(config['gates'].get('outside'), {'most': cl._share}, 'gate outside')
    cl._need(
        config['gates'].get('bootstrap'),
        {'resamples': cl._count, 'seed': cl._seed, 'unit': cl._text, 'ci': cl._share},
        'gate bootstrap',
    )
    return config


# --- Multi-document, multi-area disjoint discovery slice selection ------------------------------------------------

def _stretch_tuple(item: dict) -> tuple[tuple[str, str], int, int]:
    return (tuple(item['section']), int(item['start']), int(item['end']))


def _load_sections_jsonl_stretches(path: Path) -> set[tuple[tuple[str, str], int, int]]:
    out: set[tuple[tuple[str, str], int, int]] = set()
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        start, end = row['stretch']
        out.add(((row['doc'], row['section']), int(start), int(end)))
    return out


def _extract_mv42_docs(mv42: dict) -> set[str]:
    docs: set[str] = set()
    for sec in mv42.get('sections', []) if isinstance(mv42.get('sections'), list) else []:
        if isinstance(sec, dict):
            if isinstance(sec.get('document'), str):
                docs.add(sec['document'])
            elif isinstance(sec.get('doc'), str):
                docs.add(sec['doc'])
            elif isinstance(sec.get('section'), list) and sec['section']:
                docs.add(str(sec['section'][0]))
    if isinstance(mv42.get('documents'), list):
        for d in mv42['documents']:
            if isinstance(d, str):
                docs.add(d)
    return docs


def select_multidoc_discovery_stretches(
    moves_dir: Path,
    *,
    target_sentences: int = TARGET_SENTENCES,
    min_documents: int = MIN_DOCUMENTS,
) -> tuple[list[tuple[tuple[str, str], int, int]], dict]:
    """Select strictly disjoint non-MV-33 stretches round-robin across ALL eligible discovery documents.

    Algorithm (deterministic, zero RNG):
    1. Load and hash all 10 pinned upstream artifacts:
       mv40, mv56, mv33, mv42, mv43, mv51, mv37 freezes + mv61, mv63, mv64 sections.jsonl.
    2. Apply strict document-level exclusions: MV-33 docs, MV-40 test-half docs, MV-42 docs, MV-43 docs.
    3. Apply strict section/stretch exclusions: MV-51 sections, MV-37 sections, MV-61 stretches,
       MV-63 stretches, and MV-64 stretches.
    4. Partition eligible discovery stretches into:
       - Tier 1: completely unread post-MV-56 stretches (mv56 remainder).
       - Tier 2: MV-40/MV-56 open-only stretches (drawn in MV-40 or MV-56 discovery, NEVER closed-labelled).
    5. Order eligible documents deterministically by first appearance in mv40['discovery']['order']
       (then any remainder doc). Within each document, place Tier 1 (unread) stretches FIRST, followed
       by Tier 2 (MV-40/MV-56 open-only) stretches.
    6. Draw round-robin (1 stretch per doc per pass) across ALL eligible documents until cumulative
       sentences >= ``target_sentences``, enforcing ``documents >= min_documents`` and 0 overlap.
    """
    required_json = (
        'mv40-r313/freeze.json',
        'mv56-r313/freeze.json',
        'mv33-r313/freeze.json',
        'mv42-r313/freeze.json',
        'mv43-r313/freeze.json',
        'mv51-r313/freeze.json',
        'mv37-r313/freeze.json',
    )
    required_jsonl = (
        'mv61-r313/sections.jsonl',
        'mv63-r313/sections.jsonl',
        'mv64-r313/sections.jsonl',
    )

    freezes: dict[str, dict] = {}
    inputs_sha256: dict[str, str] = {}
    for rel in required_json:
        p = moves_dir / rel
        if not p.is_file():
            raise SystemExit(f'refused: missing required freeze {rel}')
        raw = p.read_bytes()
        inputs_sha256[rel] = hashlib.sha256(raw).hexdigest()
        freezes[rel] = json.loads(raw)

    jsonl_stretches: dict[str, set[tuple[tuple[str, str], int, int]]] = {}
    for rel in required_jsonl:
        p = moves_dir / rel
        if not p.is_file():
            raise SystemExit(f'refused: missing required sections file {rel}')
        raw = p.read_bytes()
        inputs_sha256[rel] = hashlib.sha256(raw).hexdigest()
        jsonl_stretches[rel] = _load_sections_jsonl_stretches(p)

    mv40 = freezes['mv40-r313/freeze.json']
    mv56 = freezes['mv56-r313/freeze.json']
    mv33 = freezes['mv33-r313/freeze.json']
    mv42 = freezes['mv42-r313/freeze.json']
    mv43 = freezes['mv43-r313/freeze.json']
    mv51 = freezes['mv51-r313/freeze.json']
    mv37 = freezes['mv37-r313/freeze.json']

    mv40_disc_order = [_stretch_tuple(s) for s in mv40['discovery']['order']]
    mv40_disc_drawn = set(mv40_disc_order[:mv40['discovery']['drawn']])
    mv40_test_docs = {s['section'][0] for s in mv40['test']['order']}

    mv56_order = [_stretch_tuple(s) for s in mv56['discovery']['order']]
    mv56_drawn = set(mv56_order[:mv56['discovery']['drawn']])
    mv56_remainder = mv56_order[mv56['discovery']['drawn']:]

    mv33_docs = {s['key'][0] for s in mv33['sections']}
    mv42_docs = _extract_mv42_docs(mv42)
    mv43_docs = {s['document'] for s in mv43['sections']}
    mv51_sections = {tuple(s['section']) for s in mv51['sections']}
    mv37_sections = {tuple(s['section']) for s in mv37['sections']}
    mv61_stretches = jsonl_stretches['mv61-r313/sections.jsonl']
    mv63_stretches = jsonl_stretches['mv63-r313/sections.jsonl']
    mv64_stretches = jsonl_stretches['mv64-r313/sections.jsonl']

    excl_docs = mv33_docs | mv40_test_docs | mv42_docs | mv43_docs
    excl_sections = mv51_sections | mv37_sections
    excl_stretches = mv61_stretches | mv63_stretches | mv64_stretches
    open_drawn_set = mv40_disc_drawn | mv56_drawn

    def _is_eligible(item: tuple[tuple[str, str], int, int]) -> bool:
        return (
            item[0][0] not in excl_docs
            and item[0] not in excl_sections
            and item not in excl_stretches
        )

    # Tier 1: completely unread post-MV-56 stretches (deduplicated, preserving mv56 remainder order)
    tier1_unread: list[tuple[tuple[str, str], int, int]] = []
    seen_items: set[tuple[tuple[str, str], int, int]] = set()
    for item in mv56_remainder:
        if item in seen_items or item in open_drawn_set or not _is_eligible(item):
            continue
        seen_items.add(item)
        tier1_unread.append(item)

    # Tier 2: MV-40/MV-56 open-only discovery stretches (never closed-labelled)
    tier2_open_only: list[tuple[tuple[str, str], int, int]] = []
    for item in mv40_disc_order:
        if item in seen_items or item not in open_drawn_set or not _is_eligible(item):
            continue
        seen_items.add(item)
        tier2_open_only.append(item)

    if not tier1_unread and not tier2_open_only:
        raise SystemExit('refused: no eligible discovery stretches remain after exclusions')

    # Deterministic document order: first appearance in mv40['discovery']['order'], then any remaining
    eligible_doc_set = {sec[0] for sec, _, _ in tier1_unread} | {sec[0] for sec, _, _ in tier2_open_only}
    doc_order: list[str] = []
    seen_docs: set[str] = set()
    for sec, _, _ in mv40_disc_order:
        d = sec[0]
        if d in eligible_doc_set and d not in seen_docs:
            seen_docs.add(d)
            doc_order.append(d)
    for sec, _, _ in tier1_unread:
        d = sec[0]
        if d not in seen_docs:
            seen_docs.add(d)
            doc_order.append(d)

    # Per-doc queue: Tier 1 (unread) FIRST, then Tier 2 (open-only)
    per_doc: dict[str, list[tuple[str, tuple[tuple[str, str], int, int]]]] = defaultdict(list)
    for item in tier1_unread:
        per_doc[item[0][0]].append(('unread_post_mv56', item))
    for item in tier2_open_only:
        per_doc[item[0][0]].append(('mv40_mv56_open_only', item))

    drawn: list[tuple[str, tuple[tuple[str, str], int, int]]] = []
    cum = 0
    pos = {d: 0 for d in doc_order}
    while cum < target_sentences:
        progressed = False
        for d in doc_order:
            if pos[d] < len(per_doc[d]):
                src, item = per_doc[d][pos[d]]
                pos[d] += 1
                drawn.append((src, item))
                cum += item[2] - item[1]
                progressed = True
                if cum >= target_sentences:
                    break
        if not progressed:
            break

    if cum < target_sentences:
        raise SystemExit(
            f'refused: eligible discovery pools yielded only {cum} sentences (< {target_sentences})'
        )

    selected = [item for _, item in drawn]
    sel_docs = {sec[0] for sec, _, _ in selected}
    sel_secs = {sec for sec, _, _ in selected}
    sel_set = set(selected)

    if len(sel_docs) < min_documents:
        raise SystemExit(
            f'refused: selected only {len(sel_docs)} distinct documents (< min_documents={min_documents})'
        )

    # Hard assertions of strict disjointness across all 9 excluded sources
    assert not (sel_docs & mv33_docs), 'MV-33 doc leaked'
    assert not (sel_docs & mv40_test_docs), 'MV-40 test-half doc leaked'
    assert not (sel_docs & mv42_docs), 'MV-42 doc leaked'
    assert not (sel_docs & mv43_docs), 'MV-43 doc leaked'
    assert not (sel_secs & mv51_sections), 'MV-51 section leaked'
    assert not (sel_secs & mv37_sections), 'MV-37 section leaked'
    assert not (sel_set & mv61_stretches), 'MV-61 stretch leaked'
    assert not (sel_set & mv63_stretches), 'MV-63 stretch leaked'
    assert not (sel_set & mv64_stretches), 'MV-64 stretch leaked'

    def _pool_stats(items: list[tuple[tuple[str, str], int, int]]) -> dict:
        return {
            'stretches': len(items),
            'sentences': sum(e - s for _, s, e in items),
            'documents': len({sec[0] for sec, _, _ in items}),
            'sections': len({sec for sec, _, _ in items}),
        }

    unread_sel = [item for src, item in drawn if src == 'unread_post_mv56']
    open_sel = [item for src, item in drawn if src == 'mv40_mv56_open_only']

    meta = {
        'inputs_sha256': inputs_sha256,
        'selection_rule': (
            'deterministic_round_robin_across_all_eligible_non_mv33_discovery_docs_'
            'prioritizing_unread_post_mv56_then_mv40_mv56_open_only'
        ),
        'eligible_pools': {
            'unread_post_mv56': _pool_stats(tier1_unread),
            'mv40_mv56_open_only': _pool_stats(tier2_open_only),
            'combined': _pool_stats(tier1_unread + tier2_open_only),
        },
        'selected': _pool_stats(selected),
        'source_breakdown': {
            'unread_post_mv56': _pool_stats(unread_sel),
            'mv40_mv56_open_only': _pool_stats(open_sel),
        },
        'exclusions': {
            'mv33_docs_excluded': len(mv33_docs),
            'mv33_docs_overlap': len(sel_docs & mv33_docs),
            'test_half_docs_excluded': len(mv40_test_docs),
            'test_half_docs_overlap': len(sel_docs & mv40_test_docs),
            'mv42_docs_excluded': len(mv42_docs),
            'mv42_docs_overlap': len(sel_docs & mv42_docs),
            'mv43_docs_excluded': len(mv43_docs),
            'mv43_docs_overlap': len(sel_docs & mv43_docs),
            'mv51_sections_excluded': len(mv51_sections),
            'mv51_sections_overlap': len(sel_secs & mv51_sections),
            'mv37_sections_excluded': len(mv37_sections),
            'mv37_sections_overlap': len(sel_secs & mv37_sections),
            'mv61_stretches_excluded': len(mv61_stretches),
            'mv61_stretches_overlap': len(sel_set & mv61_stretches),
            'mv63_stretches_excluded': len(mv63_stretches),
            'mv63_stretches_overlap': len(sel_set & mv63_stretches),
            'mv64_stretches_excluded': len(mv64_stretches),
            'mv64_stretches_overlap': len(sel_set & mv64_stretches),
        },
    }
    return selected, meta


# --- Hashing, atomic IO, deterministic plan, and freeze -----------------------------------------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str, mode: int | None = None) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    raw = text.encode('utf-8')
    with part.open('wb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    if mode is not None:
        os.chmod(part, mode)
    os.replace(part, path)
    return hashlib.sha256(raw).hexdigest()


def _compute_first_requests(sections: cl.Sections, scheme: dict, config: dict) -> dict[str, dict[str, int]]:
    tasks = ['roles', *(f'mark {k}' for k in range(1, len(scheme['marks']) + 1))]
    relabel_gate = config['gates']['relabel']
    out: dict[str, dict[str, int]] = {}
    for key, rcfg in zip(cl.KEYS, config['readers']):
        counts: Counter[str] = Counter()
        for t_idx, task in enumerate(tasks):
            size = rcfg['roles_a_request'] if task == 'roles' else rcfg['marks_a_request']
            jobs = [
                (i, (start + a, start + b))
                for i, (start, end) in enumerate(sections.spans)
                for a, b in mz.chunks(end - start, size)
            ]
            counts['label'] += len(jobs)
            pool = [k for k, (i, _) in enumerate(jobs) if sections.main[i]]
            again = cl.drawn(pool, cl.part_of(relabel_gate['share'], len(pool)), relabel_gate['seed'], t_idx)
            counts['relabel'] += len(again)
        out[key] = {
            'label': counts['label'],
            'relabel': counts['relabel'],
            'total': counts['label'] + counts['relabel'],
        }
    return out


def _plan_step2(scheme_path: Path, config_path: Path, sections_path: Path, run_dir: Path) -> tuple[dict, str]:
    """Deterministic MV-67 Step 2 plan (zero model requests, zero journal files)."""
    scheme = cl.check_scheme(json.loads(scheme_path.read_bytes()))
    config = check_dual_local_config(json.loads(config_path.read_bytes()))
    sections = cl.Sections(sections_path, scheme)
    first_requests = _compute_first_requests(sections, scheme, config)

    def _pop(is_main: bool) -> dict:
        its = [(k, b - a) for k, (a, b), m in zip(sections.keys, sections.spans, sections.main) if m == is_main]
        return {
            'sections': len({k for k, _ in its}),
            'stretches': len(its),
            'sentences': sum(n for _, n in its),
            'documents': len({k[0] for k, _ in its}),
            'areas': len({a for a, m in zip(sections.areas, sections.main) if m == is_main}),
        }

    plan_obj = {
        'row': 'MV-67-step2',
        'decision': 'D-112',
        'version': 'v3',
        'model_requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'files': {
            'scheme': scheme_path.name,
            'config': config_path.name,
            'sections': sections_path.name,
        },
        'sha256': {
            'scheme': _sha256_file(scheme_path),
            'config': _sha256_file(config_path),
            'sections': _sha256_file(sections_path),
        },
        'code_sha256': {
            'd112_v3_scheme.py': _sha256_file(Path(__file__)),
            'closed_labelling.py': _sha256_file(Path(cl.__file__)),
            'card_rule.py': _sha256_file(Path(card_rule.__file__)),
        },
        'readers': {
            'A': {'model': config['readers'][0]['model'], 'card': 'c0', 'provider': 'local'},
            'B': {'model': config['readers'][1]['model'], 'card': 'c2', 'provider': 'local'},
        },
        'categories': {'roles': len(scheme['roles']), 'marks': len(scheme['marks'])},
        'population': {'main': _pop(True), 'top-up': _pop(False)},
        'gates': config['gates'],
        'step2_contract': config['step2_contract'],
        'first_requests': first_requests,
    }
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    plan_path = run_dir / 'plan.json'
    plan_sha = _atomic_write_text(
        plan_path,
        json.dumps(plan_obj, indent=2, ensure_ascii=False) + '\n',
        mode=0o600,
    )
    return plan_obj, plan_sha


def freeze(
    moves_dir: Path = DEFAULT_MOVES_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    prereg_path: Path = DEFAULT_PREREG,
    *,
    target_sentences: int = TARGET_SENTENCES,
    min_documents: int = MIN_DOCUMENTS,
    views_override: dict | None = None,
    areas_override: dict | None = None,
) -> dict:
    """Freeze MV-67 Step 1 scheme, config, multi-doc sections, plan, and tracked preregistration (0 requests)."""
    scheme = build_v3_scheme()
    config = check_dual_local_config(build_config())
    selected, slice_meta = select_multidoc_discovery_stretches(
        moves_dir,
        target_sentences=target_sentences,
        min_documents=min_documents,
    )

    if views_override is not None and areas_override is not None:
        views = views_override
        area_of = areas_override
    else:
        root = moves_dir.parent
        pinned, _, sections_map, paths = mz._stage_setup(root, moves_dir / 'zones2-r313', None, mz.GATE_2)
        area_of = mz.areas_of(paths['frame.jsonl'])
        needed_keys = sorted({sec for sec, _, _ in selected})
        views = ol._checked_views(root, pinned, sections_map, needed_keys)

    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    scheme_path = out_dir / 'scheme.json'
    config_path = out_dir / 'config.json'
    sections_path = out_dir / 'sections.jsonl'
    freeze_path = out_dir / 'freeze.json'
    run_dir = out_dir / 'run'

    scheme_sha = _atomic_write_text(
        scheme_path,
        json.dumps(scheme, indent=2, ensure_ascii=False) + '\n',
        mode=0o600,
    )
    config_sha = _atomic_write_text(
        config_path,
        json.dumps(config, indent=2, ensure_ascii=False) + '\n',
        mode=0o600,
    )

    section_lines = []
    for (doc, sec), start, end in selected:
        v = views[(doc, sec)]
        row = {
            'doc': doc,
            'section': sec,
            'area': area_of[doc],
            'use': 'main',
            'heading': v.get('heading'),
            'paragraphs': v['paragraphs'],
            'stretch': [start, end],
        }
        section_lines.append(json.dumps(row, ensure_ascii=False, allow_nan=False))
    sections_sha = _atomic_write_text(sections_path, '\n'.join(section_lines) + '\n', mode=0o600)

    plan_obj, plan_sha = _plan_step2(scheme_path, config_path, sections_path, run_dir)

    if list(run_dir.glob('requests-*.jsonl')):
        raise SystemExit('refused: unexpected journal file found during Step 1 freeze')

    freeze_obj = {
        'row': 'MV-67-step1',
        'decision': 'D-112',
        'version': 'v3',
        'status': 'LLM-built candidate frozen under D-034 (zero model requests sent)',
        'model_requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'sha256': {
            'scheme.json': scheme_sha,
            'config.json': config_sha,
            'sections.jsonl': sections_sha,
            'plan.json': plan_sha,
        },
        'code_sha256': plan_obj['code_sha256'],
        'slice': slice_meta,
        'population': plan_obj['population'],
        'readers': plan_obj['readers'],
        'gates': config['gates'],
        'step2_contract': config['step2_contract'],
        'first_requests': plan_obj['first_requests'],
    }
    freeze_sha = _atomic_write_text(
        freeze_path,
        json.dumps(freeze_obj, indent=2, ensure_ascii=False) + '\n',
        mode=0o600,
    )

    # Tracked preregistration record: ZERO private corpus text, ZERO doc IDs or titles!
    prereg_obj = {
        'row': 'MV-67',
        'phase': 'Step 1 freeze / Step 2 preregistration (frozen under D-034, D-112 v3)',
        'basis': (
            'LLM-built tightened 8-role + 9-mark Stage 1 scheme; not MV-44 operator-edited '
            'scheme; zero model requests sent; decides nothing for MV-33/MV-43/MV-44'
        ),
        'model_requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'readers': {
            'A': {
                'model': READER_A_MODEL,
                'card': 'c0',
                'provider': 'local',
                'base_url': None,
                'price': None,
                'cap_usd': None,
            },
            'B': {
                'model': READER_B_MODEL,
                'card': 'c2',
                'provider': 'local',
                'base_url': None,
                'price': None,
                'cap_usd': None,
            },
        },
        'scheme_structure': {
            'version': 'v3',
            'roles_count': len(scheme['roles']),
            'role_names': [r['name'] for r in scheme['roles']],
            'dropped_from_mv64': ['refute_or_reject'],
            'marks_count': len(scheme['marks']),
            'mark_names': [m['name'] for m in scheme['marks']],
            'threshold_calibrated_marks': [
                m['name'] for m in scheme['marks'] if m.get('threshold_calibration')
            ],
            'v3_newly_calibrated_marks': ['boosted', 'scope_or_limitation'],
            'examples_per_role': [len(r['examples']) for r in scheme['roles']],
            'near_misses_per_role': [len(r['near_misses']) for r in scheme['roles']],
            'examples_per_mark': [len(m['examples']) for m in scheme['marks']],
            'near_misses_per_mark': [len(m['near_misses']) for m in scheme['marks']],
            'examples_origin': 'strictly synthetic technical-report sentences (zero private corpus text)',
        },
        'population': plan_obj['population'],
        'slice_selection_rule': slice_meta['selection_rule'],
        'slice_eligible_pools': slice_meta['eligible_pools'],
        'slice_source_breakdown': slice_meta['source_breakdown'],
        'slice_exclusions': slice_meta['exclusions'],
        'gates': config['gates'],
        'step2_contract': config['step2_contract'],
        'first_requests': plan_obj['first_requests'],
        'sha256': {
            'scheme.json': scheme_sha,
            'config.json': config_sha,
            'sections.jsonl': sections_sha,
            'plan.json': plan_sha,
            'freeze.json': freeze_sha,
        },
        'inputs_freezes_sha256': slice_meta['inputs_sha256'],
        'code_sha256': plan_obj['code_sha256'],
    }
    prereg_sha = _atomic_write_text(prereg_path, json.dumps(prereg_obj, indent=2, ensure_ascii=False) + '\n')

    return {
        'row': 'MV-67-step1',
        'stage': 'freeze',
        'model_requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'population': plan_obj['population'],
        'source_breakdown': slice_meta['source_breakdown'],
        'exclusions': slice_meta['exclusions'],
        'first_requests': plan_obj['first_requests'],
        'sha256': {
            'scheme.json': scheme_sha,
            'config.json': config_sha,
            'sections.jsonl': sections_sha,
            'plan.json': plan_sha,
            'freeze.json': freeze_sha,
            'preregistration': prereg_sha,
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-67 Step 1: freeze tightened D-112 v3 8-role + 9-mark scheme & multi-doc plan (0 requests).'
    )
    sub = parser.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('freeze')
    p.add_argument('--moves-dir', type=Path, default=DEFAULT_MOVES_DIR)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument('--prereg', type=Path, default=DEFAULT_PREREG)
    p.add_argument('--target-sentences', type=int, default=TARGET_SENTENCES)
    p.add_argument('--min-documents', type=int, default=MIN_DOCUMENTS)
    args = parser.parse_args(argv)
    result = freeze(
        moves_dir=args.moves_dir,
        out_dir=args.out,
        prereg_path=args.prereg,
        target_sentences=args.target_sentences,
        min_documents=args.min_documents,
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
