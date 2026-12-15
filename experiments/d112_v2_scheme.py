"""MV-64 Step 1 (D-112 v2): Tightened 9-role + 9-mark Stage 1 scheme & multi-document freeze.

Caller: its own command line (unwired in product code by design; Step 2 executes the frozen plan
on c0/c2)::

    python -m experiments.d112_v2_scheme freeze [--moves-dir DIR] [--out DIR] [--prereg FILE]

Directly resolves MV-63 Part B's audited residuals (D-112 & addendum):
- Drops ultra-rare ``state_assumption_or_premise`` (0.38 % prevalence, kappa 0.3319 in MV-63)
  and routes theoretical/contextual premises into ``provide_background_or_context`` and causal
  mechanisms/conditions into ``explain_mechanism_or_cause``, forming a clean 9-role scheme.
- Adds an explicit **Own-Work vs Prior/General-Knowledge Decision Rule** separating
  ``provide_background_or_context`` from ``report_finding_or_observation`` and
  ``describe_method_or_procedure`` (which drove 88 of MV-63's top disagreements).
- Retains all 9 practical Stage 1 marks while adding explicit **Positive-Threshold Calibration &
  Strict Exclusion Rules** plus sharper near-miss counterexamples on the 3 sub-0.60 marks
  (``hedged``, ``scope_or_limitation``, ``comparative_or_contrastive``).
- Draws ``target_sentences = 1,200`` deterministically round-robin across ALL eligible non-MV-33
  discovery documents (>= 20 distinct documents across all eligible corpus areas), prioritizing
  completely unread post-MV-56 stretches first per document and then MV-40/MV-56 open-only
  stretches (never closed-labelled), with 0 overlap against MV-33, MV-40 test half, MV-42, MV-43,
  MV-51, MV-37, MV-61, and MV-63.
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
DEFAULT_OUT_DIR = DEFAULT_MOVES_DIR / 'mv64-r313'
DEFAULT_PREREG = REPO / 'experiments' / 'preregistration' / 'd112_v2_expanded_scheme.json'

TARGET_SENTENCES = 1200
MIN_DOCUMENTS = 20
READER_A_MODEL = 'c0.gemma-26b'
READER_B_MODEL = 'c2.qwen3.8-27b-hq'
LOCAL_CARD_RE = re.compile(r'^c[02]\.[A-Za-z0-9._-]+$')

OWN_WORK_RULE = (
    'Own-Work vs Prior/General-Knowledge Decision Rule (CRITICAL — apply before picking roles 6, 7, or 9):\n'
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
    'pass_bars': {
        'role_kappa_least': 0.60,
        'mark_kappa_least': 0.60,
        'outside_most': 0.25,
        'relabel_least': 0.85,
    },
}


def _ex(text: str, section: str) -> dict:
    return {'text': text, 'doc': 'synthetic-d112-v2', 'section': section}


def _nm(text: str, why_not: str) -> dict:
    return {'text': text, 'why_not': why_not}


def build_v2_scheme() -> dict:
    """Build the D-112 v2 tightened Stage 1 scheme (9 roles + 9 marks).

    Clearly labelled LLM-built candidate for MV-64 testing (NOT MV-44's operator-edited scheme).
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
                        '"ought to"); choose explain_mechanism_or_cause for descriptive implications '
                        'of a result.'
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
                    'syn-v2-r01-1',
                ),
                _ex(
                    'Future studies ought to test this sampling protocol across multi-year drought cycles.',
                    'syn-v2-r01-2',
                ),
                _ex(
                    'We recommend adopting a two-stage filtration barrier for facilities exceeding 10,000 liters per day.',
                    'syn-v2-r01-3',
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
                'States a scope boundary, methodological limitation, threat to validity, missing data, '
                'or unresolved failure/weakness of an approach or study.'
            ),
            'test': (
                'Does the sentence explicitly restrict what can be concluded, flag a shortcoming or '
                'failure mode, or warn about a boundary condition of the study or method? '
                '(If it actively refutes a rival claim or hypothesis, use refute_or_reject.)'
            ),
            'contrastive_boundaries': [
                {
                    'against': 'refute_or_reject',
                    'rule': (
                        'Choose state_limitation_or_caveat for caveats on one\'s own or a general '
                        'method\'s scope; choose refute_or_reject when ruling out a specific claim, '
                        'hypothesis, or rival model.'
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
                {
                    'against': 'provide_background_or_context',
                    'rule': (
                        'A caveat or data gap restricting THIS study\'s conclusions belongs to '
                        'state_limitation_or_caveat, NOT provide_background_or_context.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'Because the survey covered only coastal municipalities, the estimates cannot be generalized to inland regions.',
                    'syn-v2-r02-1',
                ),
                _ex(
                    'A key limitation of this trial is the absence of a blinded control group during the second quarter.',
                    'syn-v2-r02-2',
                ),
                _ex(
                    'The solver failed to converge for meshes coarser than 2 mm, restricting our analysis to fine grids.',
                    'syn-v2-r02-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'These data rule out the hypothesis that thermal expansion drives the observed cracking.',
                    'Directly rejects a rival hypothesis -> refute_or_reject.',
                ),
                _nm(
                    'We restricted the training set to weekday readings before fitting the baseline model.',
                    'Describes a deliberate procedural step without flagging a weakness -> describe_method_or_procedure.',
                ),
            ],
        },
        {
            'name': 'refute_or_reject',
            'definition': (
                'Explicitly rejects, challenges, contradicts, or rules out a prior claim, hypothesis, '
                'or alternative method.'
            ),
            'test': (
                'Does the sentence explicitly argue that a specific claim, hypothesis, or alternative '
                'approach is false, unsupported, or ruled out? (If it neutrally contrasts two options '
                'without rejecting one, use compare_or_contrast.)'
            ),
            'contrastive_boundaries': [
                {
                    'against': 'compare_or_contrast',
                    'rule': (
                        'Choose refute_or_reject when a hypothesis or method is explicitly ruled out '
                        'or shown to be invalid; choose compare_or_contrast for a side-by-side '
                        'comparison of performance or traits.'
                    ),
                },
                {
                    'against': 'state_limitation_or_caveat',
                    'rule': (
                        'Choose refute_or_reject when challenging an external/rival claim or '
                        'hypothesis; choose state_limitation_or_caveat for scope caveats on the '
                        'present study.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'Our spectral measurements contradict the earlier claim that sulfur deposition was negligible.',
                    'syn-v2-r03-1',
                ),
                _ex(
                    'This null result rules out simple linear scaling as an adequate explanation for the latency spike.',
                    'syn-v2-r03-2',
                ),
                _ex(
                    'Contrary to prior assumptions, increasing batch size did not eliminate gradient oscillation.',
                    'syn-v2-r03-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Method A achieved 4% higher recall than Method B on the benchmark set.',
                    'Compares two methods without refuting a claim -> compare_or_contrast.',
                ),
                _nm(
                    'The sample size was too small to detect subtle seasonal effects.',
                    'States a study limitation rather than refuting a claim -> state_limitation_or_caveat.',
                ),
            ],
        },
        {
            'name': 'compare_or_contrast',
            'definition': (
                'Explicitly compares or contrasts two or more methods, groups, conditions, baselines, '
                'or prior findings.'
            ),
            'test': (
                'Is the primary function of the sentence to place two or more named entities, '
                'conditions, time periods, or prior studies side by side in similarity or difference? '
                '(If it reports a single condition\'s outcome without an explicit comparator, use '
                'report_finding_or_observation.)'
            ),
            'contrastive_boundaries': [
                {
                    'against': 'report_finding_or_observation',
                    'rule': (
                        'Choose compare_or_contrast whenever the sentence\'s main point is an explicit '
                        'comparison/contrast between two or more named groups, baselines, or studies; '
                        'choose report_finding_or_observation for a standalone measurement or trend of '
                        'one group.'
                    ),
                },
                {
                    'against': 'refute_or_reject',
                    'rule': (
                        'Choose compare_or_contrast when contrasting properties or scores without '
                        'explicitly invalidating a hypothesis.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'In contrast to the passive membrane, the active-pump configuration sustained stable flux for 72 hours.',
                    'syn-v2-r04-1',
                ),
                _ex(
                    'Mean recovery times were 18% shorter in the rural cohort than in the urban cohort.',
                    'syn-v2-r04-2',
                ),
                _ex(
                    'Whereas early surveys reported flat adoption, our 2024 audit matches the rapid growth seen in Nordic utilities.',
                    'syn-v2-r04-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'The active-pump configuration sustained a flux of 14.2 L/m2/h over 72 hours.',
                    'Standalone measurement with no comparator -> report_finding_or_observation.',
                ),
                _nm(
                    'These findings refute the claim that passive membranes are maintenance-free.',
                    'Explicitly refutes a claim -> refute_or_reject.',
                ),
            ],
        },
        {
            'name': 'define_or_classify',
            'definition': (
                'Defines a technical term, concept, variable, or metric, or classifies items into '
                'named categories or types.'
            ),
            'test': (
                'Does the sentence specify what a term/metric means, how a variable is formally '
                'defined, or which named classes/types a phenomenon is divided into? (If it describes '
                'procedural steps taken in the study, use describe_method_or_procedure.)'
            ),
            'contrastive_boundaries': [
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
                    'syn-v2-r05-1',
                ),
                _ex(
                    'We classify fault events into three categories: transient spikes, sustained brownouts, and complete outages.',
                    'syn-v2-r05-2',
                ),
                _ex(
                    'In this report, "near-miss" refers to any unplanned valve closure that halts flow without triggering an alarm.',
                    'syn-v2-r05-3',
                ),
            ],
            'near_misses': [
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
                    'syn-v2-r06-1',
                ),
                _ex(
                    'We trained a five-fold cross-validated gradient-boosted tree using weather and traffic covariates.',
                    'syn-v2-r06-2',
                ),
                _ex(
                    'Inspectors audited all twelve substation logs using the standardized checklist in Appendix A.',
                    'syn-v2-r06-3',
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
                'point, use compare_or_contrast; if it explains *why*, use explain_mechanism_or_cause.)'
            ),
            'contrastive_boundaries': [
                {
                    'against': 'provide_background_or_context',
                    'rule': (
                        'OWN-WORK RULE: Statements describing what THIS report/study/author measured, '
                        'observed, inspected, or recorded belong to report_finding_or_observation, '
                        'even when stating baseline facts or descriptive counts of the investigated '
                        'case. Reserve provide_background_or_context strictly for prior literature, '
                        'standing regulations/standards, or general domain background outside the '
                        'present investigation.'
                    ),
                },
                {
                    'against': 'explain_mechanism_or_cause',
                    'rule': (
                        'Choose report_finding_or_observation when stating *what* happened or was '
                        'measured; choose explain_mechanism_or_cause when stating *why* or *how* it '
                        'happened or what causal mechanism governs it.'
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
                    'syn-v2-r07-1',
                ),
                _ex(
                    'Field inspection recorded three corroded flange bolts on the intake manifold of Unit 2.',
                    'syn-v2-r07-2',
                ),
                _ex(
                    'Only 12% of surveyed operators reported using automated backup alerts in daily operations.',
                    'syn-v2-r07-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Bearing temperature stabilized because oil viscosity dropped into the laminar regime.',
                    'Explains the causal mechanism -> explain_mechanism_or_cause.',
                ),
                _nm(
                    'National grid standards require annual thermal inspection of high-voltage flanges.',
                    'Standing external regulation, not an observation of this study -> provide_background_or_context.',
                ),
            ],
        },
        {
            'name': 'explain_mechanism_or_cause',
            'definition': (
                'Explains why or how a phenomenon, result, or failure occurs, including causal '
                'mechanisms, governing physical/analytical conditions, theoretical rationales, or '
                'interpretive implications of a finding.'
            ),
            'test': (
                'Does the sentence give a causal explanation, underlying mechanism, governing '
                'physical/causal condition, theoretical rationale, or interpretive significance for '
                '*why* or *how* something occurs or what a finding means? (If it only reports an '
                'observed measurement without explaining why, use report_finding_or_observation.)'
            ),
            'contrastive_boundaries': [
                {
                    'against': 'report_finding_or_observation',
                    'rule': (
                        'Choose explain_mechanism_or_cause when the sentence explains *why* or *how* '
                        'an effect arises, states a causal condition/mechanism, or interprets its '
                        'significance; choose report_finding_or_observation when it merely states the '
                        'observed outcome.'
                    ),
                },
                {
                    'against': 'provide_background_or_context',
                    'rule': (
                        'Choose explain_mechanism_or_cause when explaining a specific causal link, '
                        'governing mechanism/condition, or interpreting a study result; choose '
                        'provide_background_or_context for general introductory domain facts, '
                        'external context, or framing premises.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'The sharp pressure drop occurs because dissolved gas nucleates into bubbles as flow accelerates through the nozzle.',
                    'syn-v2-r08-1',
                ),
                _ex(
                    'This pattern indicates that storage bottlenecks, rather than CPU throughput, govern tail latency at high concurrency.',
                    'syn-v2-r08-2',
                ),
                _ex(
                    'Under incompressible flow conditions, narrowing the channel increases velocity and lowers static wall pressure.',
                    'syn-v2-r08-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Pressure dropped by 34 kPa across the nozzle throat.',
                    'Reports the measurement without causal explanation -> report_finding_or_observation.',
                ),
                _nm(
                    'Nozzle cavitation has been a recurring design concern in marine propulsion since the 1950s.',
                    'General historical background -> provide_background_or_context.',
                ),
            ],
        },
        {
            'name': 'provide_background_or_context',
            'definition': (
                'Strictly reserved for prior literature, standing regulations or standards, general '
                'domain background, historical context established OUTSIDE the present investigation, '
                'document signposting, or explicit framing/background premises.'
            ),
            'test': (
                'Does the sentence strictly provide external prior literature, standing regulations/'
                'standards, general domain/historical background outside this investigation, document '
                'signposting, or an explicit framing premise? (Ask ONLY after checking roles 1-8; '
                'NEVER use this for what THIS study measured/observed -> report_finding_or_observation '
                'or how THIS study collected/tested data -> describe_method_or_procedure.)'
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
                        'General domain framing, historical context, or theoretical framing premises '
                        'belong to provide_background_or_context; a specific causal mechanism '
                        'explaining why/how an outcome occurs belongs to explain_mechanism_or_cause.'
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
                    'syn-v2-r09-1',
                ),
                _ex(
                    'In this section, we review prior sensor-placement heuristics before introducing our optimization model.',
                    'syn-v2-r09-2',
                ),
                _ex(
                    'For framing the regional cost forecast, this analysis takes standing 2024 tariff rules as given.',
                    'syn-v2-r09-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Our audit recorded 14 unplanned transformer trips across the four monitored substations in 2023.',
                    'Own-work observation of the investigated case -> report_finding_or_observation.',
                ),
                _nm(
                    'We extracted hourly load logs from the utility archive and removed sensor dropout intervals.',
                    'Own-work data collection and filtering procedure -> describe_method_or_procedure.',
                ),
            ],
        },
    ]

    marks = [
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
                    'syn-v2-m01-1',
                ),
                _ex(
                    'The preliminary residuals suggest that a nonlinear response curve is likely more appropriate.',
                    'syn-v2-m01-2',
                ),
                _ex(
                    'This discrepancy appears to reflect approximately two weeks of calibration drift.',
                    'syn-v2-m01-3',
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
        {
            'name': 'boosted',
            'definition': (
                'Contains an explicit epistemic certainty or evidential-force amplifier asserting high '
                'confidence or conclusiveness (e.g., "clearly", "demonstrates", "proves", '
                '"undoubtedly", "conclusively", "strongly confirms", "invariably", "unequivocally").'
            ),
            'test': (
                'Does the sentence contain an explicit epistemic booster that amplifies certainty or '
                'evidential force ("clearly", "proves", "demonstrates", "conclusively", '
                '"undoubtedly", "strongly confirms") — NOT merely a value/quality adjective?'
            ),
            'no': (
                'Do NOT mark yes for value/quality judgments ("effective", "important", "superior", '
                '"significant improvement" -> evaluative), bare factual statements ("the rate rose '
                '10%"), or quantitative intensifiers of magnitude alone ("very large tank").'
            ),
            'yes_line': True,
            'contrastive_boundaries': [
                {
                    'against': 'evaluative',
                    'rule': (
                        'STRICT BOUNDARY: boosted = EPISTEMIC CERTAINTY about truth/proof ("clearly", '
                        '"proves", "demonstrates", "conclusively", "undoubtedly"); evaluative = '
                        'VALUE/QUALITY JUDGMENT ("effective", "important", "superior", "poor", '
                        '"critical"). "This method is highly effective" is evaluative=yes, boosted=no.'
                    ),
                },
                {
                    'against': 'hedged',
                    'rule': 'boosted raises certainty; hedged lowers certainty.',
                },
            ],
            'examples': [
                _ex(
                    'The ablation results conclusively demonstrate that attention masking is required for stability.',
                    'syn-v2-m02-1',
                ),
                _ex(
                    'These measurements clearly confirm that leakage occurs exclusively at the flange joint.',
                    'syn-v2-m02-2',
                ),
                _ex(
                    'Independent replication undoubtedly proves that the catalyst remains active after 1,000 cycles.',
                    'syn-v2-m02-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'The revised filter is a highly effective and practical solution for small plants.',
                    'Value/quality judgment ("effective", "practical"), NOT epistemic certainty -> no (evaluative=yes).',
                ),
                _nm(
                    'Throughput increased by 45% after replacing the intake manifold.',
                    'Plain factual result with no epistemic booster -> no.',
                ),
            ],
        },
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
                    'syn-v2-m03-1',
                ),
                _ex(
                    'Ambient noise thresholds were set according to ISO 1996-2 [14].',
                    'syn-v2-m03-2',
                ),
                _ex(
                    'As documented in the 2023 World Energy Outlook, grid-scale battery costs fell sharply.',
                    'syn-v2-m03-3',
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
                    'syn-v2-m04-1',
                ),
                _ex(
                    'Each test batch contained exactly twelve specimens cured for 48 hours.',
                    'syn-v2-m04-2',
                ),
                _ex(
                    'Correlation between soil moisture and runoff reached r = 0.81 (p < 0.001).',
                    'syn-v2-m04-3',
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
                    'syn-v2-m05-1',
                ),
                _ex(
                    'Current inspection intervals are inadequate for detecting early fatigue cracks.',
                    'syn-v2-m05-2',
                ),
                _ex(
                    'Maintaining cold-chain integrity is critical for vaccine stability during rural transport.',
                    'syn-v2-m05-3',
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
                    'syn-v2-m06-1',
                ),
                _ex(
                    'Unlike the baseline heuristic, the dynamic scheduler keeps queue depth below five jobs.',
                    'syn-v2-m06-2',
                ),
                _ex(
                    'Failure rates in 2024 differed markedly from those recorded during the 2019 pilot.',
                    'syn-v2-m06-3',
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
        {
            'name': 'scope_or_limitation',
            'definition': (
                'Contains an explicit qualifier bounding applicability, sample/time/domain coverage, '
                'a data gap, or a methodological constraint ("only", "limited to", "excludes", '
                '"cannot determine", "does not cover", "within this sample").'
            ),
            'test': (
                'Does the sentence contain an explicit qualifier bounding applicability, coverage, '
                'data availability, or methodological validity ("only", "limited to", "excludes", '
                '"cannot determine", "does not cover", "within this sample")?'
            ),
            'no': (
                'Do NOT mark yes for ordinary parameter descriptions ("tested at 20 C for 4 hours"), '
                'general background conditions ("in northern Europe"), or general epistemic hedging '
                '("may", "might" -> hedged) that does not explicitly bound scope or state a gap/constraint.'
            ),
            'threshold_calibration': (
                'STRICT POSITIVE THRESHOLD: Mark yes ONLY when an explicit scope-bounding qualifier, '
                'exclusion, data gap, or validity constraint appears ("only", "limited to", '
                '"excludes", "cannot determine", "does not cover", "within this sample"). Ordinary '
                'experimental parameter descriptions, neutral sample counts, and general background '
                'settings MUST be marked NO.'
            ),
            'yes_line': True,
            'contrastive_boundaries': [
                {
                    'against': 'hedged',
                    'rule': (
                        'scope_or_limitation names a concrete boundary, exclusion, data gap, or '
                        'constraint ("only under dry conditions", "limited to adult patients", '
                        '"excludes"); hedged softens truth-value ("may", "suggests").'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'This correlation holds only for laminar flows with Reynolds numbers below 2,000.',
                    'syn-v2-m07-1',
                ),
                _ex(
                    'Our cost model excludes decommissioning expenses and does not cover off-grid storage.',
                    'syn-v2-m07-2',
                ),
                _ex(
                    'Because night-shift logs were missing, we cannot determine failure rates outside daytime hours.',
                    'syn-v2-m07-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Each specimen was tested at 20 C and 50% relative humidity for four hours.',
                    'Ordinary experimental parameter description, not a scope restriction or caveat -> no.',
                ),
                _nm(
                    'District heating pipelines operate underground in cold-climate cities.',
                    'General background condition without a bounding caveat or exclusion -> no.',
                ),
            ],
        },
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
                    'syn-v2-m08-1',
                ),
                _ex(
                    'Preheating the substrate reduces thermal shock and consequently prevents micro-cracking.',
                    'syn-v2-m08-2',
                ),
                _ex(
                    'The sharp decline in latency is driven by eliminating lock contention in the write buffer.',
                    'syn-v2-m08-3',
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
                    'syn-v2-m09-1',
                ),
                _ex(
                    'As summarized in Table 3, all three configurations met the target tolerance.',
                    'syn-v2-m09-2',
                ),
                _ex(
                    'In the remainder of this report, we focus on long-term maintenance costs.',
                    'syn-v2-m09-3',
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
            'status': 'LLM-built candidate for MV-64 (D-112 v2) testing (not MV-44 operator-edited scheme)',
            'row': 'MV-64',
            'decision': 'D-112',
            'version': 'v2',
            'examples_origin': 'strictly synthetic technical-report sentences (zero private corpus text)',
            'changes_from_mv63': (
                'Dropped ultra-rare state_assumption_or_premise (routed framing premises to '
                'provide_background_or_context and causal conditions to explain_mechanism_or_cause); '
                'added Own-Work vs Prior/General-Knowledge Decision Rule for roles 6/7/9; added '
                'Positive-Threshold Calibration & Strict Exclusion Rules for hedged, '
                'scope_or_limitation, and comparative_or_contrastive.'
            ),
        },
        'other': (
            'ONLY for non-prose fragments, bare headings, captions, or formulas that perform none of '
            'roles 1-9. Do NOT default to other for a normal prose sentence: pick the closest of '
            'roles 1-9 using the Own-Work Decision Rule and contrastive boundary rules below.'
        ),
        'examples_line': False,
        'roles': roles,
        'marks': marks,
    }
    return cl.check_scheme(scheme)


# --- Prompt builders & parsers ------------------------------------------------------------------------------------

def build_role_prompt(view: dict, chunk: tuple[int, int], scheme: dict) -> str:
    """Build the D-112 v2 role prompt with Own-Work vs Prior/General-Knowledge rule, operational
    tests, contrastive boundaries, 3 worked positive examples, and 2 near-miss examples per role."""
    lines = [
        'Inventory (role name: operational definition):',
        *(f"- {r['name']}: {r['definition']}" for r in scheme['roles']),
        f"- other: {scheme['other']}",
        '',
        OWN_WORK_RULE,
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
    """Build the D-112 v2 mark prompt with operational definition, Positive-Threshold Calibration
    rules (when present), contrastive boundaries, 3 positive examples, and 2 near-miss examples."""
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
    """Build MV-64 Step 2 config: independent local 3090 readers on c0 and c2 (0.00 USD cloud spend)."""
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
            'bootstrap': {'resamples': 1000, 'seed': 64001, 'unit': 'whole_document', 'ci': 0.95},
            'soft': {'most_without': 0.05},
            'relabel': {'share': 0.10, 'least': 0.85, 'seed': 64002},
            'examples': {'least': 10, 'documents': 2, 'areas': 2, 'seed': 64003},
            'folds': {'number': 5, 'seed': 64004},
            'audit': {'number': 40, 'seed': 64005},
        },
        'step2_contract': STEP2_CONTRACT,
    }


def check_dual_local_config(config: dict) -> dict:
    """Validate MV-64 dual-card local config supporting independent c0 + c2 readers (D-102, D-103)."""
    cl._need(config, dict(readers=cl._list, gates=lambda x: isinstance(x, dict)), 'the config')
    readers = config['readers']
    if len(readers) != 2:
        raise SystemExit('refused: the config must name exactly two readers')
    cards = []
    for i, r in enumerate(readers, 1):
        where = f'reader {i}'
        cl._need(r, cl.READER, where)
        if r['provider'] != cl.LOCAL:
            raise SystemExit(f'refused: {where}: MV-64 requires local provider (0.00 USD cloud spend)')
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
        raise SystemExit('refused: MV-64 readers must run on independent cards c0 and c2')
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
    1. Load and hash all 9 pinned upstream artifacts:
       mv40, mv56, mv33, mv42, mv43, mv51, mv37 freezes + mv61, mv63 sections.jsonl.
    2. Apply strict document-level exclusions: MV-33 docs, MV-40 test-half docs, MV-42 docs, MV-43 docs.
    3. Apply strict section/stretch exclusions: MV-51 sections, MV-37 sections, MV-61 stretches, MV-63 stretches.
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

    excl_docs = mv33_docs | mv40_test_docs | mv42_docs | mv43_docs
    excl_sections = mv51_sections | mv37_sections
    excl_stretches = mv61_stretches | mv63_stretches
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

    # Hard assertions of strict disjointness across all 8 excluded sources
    assert not (sel_docs & mv33_docs), 'MV-33 doc leaked'
    assert not (sel_docs & mv40_test_docs), 'MV-40 test-half doc leaked'
    assert not (sel_docs & mv42_docs), 'MV-42 doc leaked'
    assert not (sel_docs & mv43_docs), 'MV-43 doc leaked'
    assert not (sel_secs & mv51_sections), 'MV-51 section leaked'
    assert not (sel_secs & mv37_sections), 'MV-37 section leaked'
    assert not (sel_set & mv61_stretches), 'MV-61 stretch leaked'
    assert not (sel_set & mv63_stretches), 'MV-63 stretch leaked'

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
    """Deterministic MV-64 Step 2 plan (zero model requests, zero journal files)."""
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
        'row': 'MV-64-step2',
        'decision': 'D-112',
        'version': 'v2',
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
            'd112_v2_scheme.py': _sha256_file(Path(__file__)),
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
    """Freeze MV-64 Step 1 scheme, config, multi-doc sections, plan, and tracked preregistration (0 requests)."""
    scheme = build_v2_scheme()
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
        'row': 'MV-64-step1',
        'decision': 'D-112',
        'version': 'v2',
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
        'row': 'MV-64',
        'phase': 'Step 1 freeze / Step 2 preregistration (frozen under D-034, D-112 v2)',
        'basis': (
            'LLM-built tightened 9-role + 9-mark Stage 1 scheme; not MV-44 operator-edited '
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
            'version': 'v2',
            'roles_count': len(scheme['roles']),
            'role_names': [r['name'] for r in scheme['roles']],
            'dropped_from_mv63': ['state_assumption_or_premise'],
            'marks_count': len(scheme['marks']),
            'mark_names': [m['name'] for m in scheme['marks']],
            'threshold_calibrated_marks': [
                m['name'] for m in scheme['marks'] if m.get('threshold_calibration')
            ],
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
        'row': 'MV-64-step1',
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
        description='MV-64 Step 1: freeze tightened D-112 v2 9-role + 9-mark scheme & multi-doc plan (0 requests).'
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
