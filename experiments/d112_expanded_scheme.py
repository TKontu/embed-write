"""MV-63 Part A (D-112): Strengthened expanded Stage 1 role + mark scheme & Part B freeze.

Caller: its own command line (unwired by design; Part B executes the frozen plan on c0/c2)::

    python -m experiments.d112_expanded_scheme freeze [--moves-dir DIR] [--out DIR] [--prereg FILE]

Defines an LLM-built candidate expanded Stage 1 scheme (10 mutually exclusive roles + 9 binary marks)
grounded in MV-42's failure-mode diagnosis, with crisp operational definitions, explicit contrastive
boundary rules for close pairs, 3 worked synthetic positive examples + 2 explicit near-miss examples
per category, and an anti-default-``other`` decision rule. Compatible with
``experiments.closed_labelling.check_scheme`` and ``experiments.closed_labelling.Sections`` without
modifying ``closed_labelling.py`` or any earlier freeze.

Part B evaluation slice:
- Starts from MV-56's unread discovery remainder (after MV-56's stop: 870 stretches, 10,648 sentences).
- Excludes ALL documents in MV-33, MV-40's test half (which includes MV-42), and MV-43, plus ALL
  stretches drawn by MV-40 / MV-56 and ALL sections in MV-51 / MV-37.
- Restricts to the strict tail half of eligible stretches (leaving >5,000 front sentences untouched,
  mathematically disjoint from MV-61's front-of-remainder slice) and draws deterministically
  round-robin across documents from the reverse end (tail backwards) until cumulative sentences
  reach ``target_sentences = 800``.
- Freezes ``scheme.json``, ``config.json``, ``sections.jsonl``, ``freeze.json``, ``run/plan.json``
  (private, under ``output/moves/mv63-r313/``) and tracked
  ``experiments/preregistration/d112_expanded_scheme.json`` (ZERO private corpus text or doc IDs!).
- Sends ZERO model requests and creates ZERO journal files.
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
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import open_labels as ol

REPO = Path(__file__).resolve().parents[1]
MAIN_OUTPUT = Path('/work/embed-write/output')
DEFAULT_OUTPUT = REPO / 'output' if (REPO / 'output' / 'moves' / 'mv40-r313').is_dir() else MAIN_OUTPUT
DEFAULT_MOVES_DIR = DEFAULT_OUTPUT / 'moves'
DEFAULT_OUT_DIR = DEFAULT_MOVES_DIR / 'mv63-r313'
DEFAULT_PREREG = REPO / 'experiments' / 'preregistration' / 'd112_expanded_scheme.json'

TARGET_SENTENCES = 800
READER_A_MODEL = 'c0.gemma-26b'
READER_B_MODEL = 'c2.qwen3.8-27b-hq'
LOCAL_CARD_RE = re.compile(r'^c[02]\.[A-Za-z0-9._-]+$')


def _ex(text: str, section: str) -> dict:
    return {'text': text, 'doc': 'synthetic-d112', 'section': section}


def _nm(text: str, why_not: str) -> dict:
    return {'text': text, 'why_not': why_not}


def build_scheme() -> dict:
    """Build the D-112 strengthened expanded Stage 1 role (10) + mark (9) candidate scheme.

    Clearly labelled LLM-built candidate for D-112 Part B testing (NOT MV-44's operator-edited scheme).
    All worked examples and near-misses are strictly synthetic technical-report sentences.
    """
    roles = [
        {
            'name': 'propose_or_recommend',
            'definition': 'Recommends an action, policy, design choice, parameter setting, or direction for future work.',
            'test': 'Does the sentence explicitly advise, urge, or propose an action, decision, or future study rather than merely describing what happened or why? (If it only diagnoses a limitation without prescribing an action, use state_limitation_or_caveat.)',
            'contrastive_boundaries': [
                {'against': 'state_limitation_or_caveat', 'rule': 'Choose propose_or_recommend only when an explicit action or future step is advised; a bare statement of weakness or constraint belongs to state_limitation_or_caveat.'},
                {'against': 'explain_mechanism_or_cause', 'rule': 'Choose propose_or_recommend for normative guidance ("should", "we recommend"); choose explain_mechanism_or_cause for descriptive implications of a result.'},
            ],
            'examples': [
                _ex('Operators should calibrate the pressure sensor every 500 operating hours to prevent baseline drift.', 'syn-r01-1'),
                _ex('Future studies ought to test this sampling protocol across multi-year drought cycles.', 'syn-r01-2'),
                _ex('We recommend adopting a two-stage filtration barrier for facilities exceeding 10,000 liters per day.', 'syn-r01-3'),
            ],
            'near_misses': [
                _nm('Sensor drift remains an unresolved source of measurement error after 500 hours.', 'States a weakness without advising an action -> state_limitation_or_caveat.'),
                _nm('Regular calibration reduces baseline drift by removing accumulated thermal offset.', 'Explains why calibration works rather than recommending it -> explain_mechanism_or_cause.'),
            ],
        },
        {
            'name': 'state_limitation_or_caveat',
            'definition': 'States a scope boundary, methodological limitation, threat to validity, missing data, or unresolved failure/weakness of an approach or study.',
            'test': 'Does the sentence explicitly restrict what can be concluded, flag a shortcoming or failure mode, or warn about a boundary condition of the study or method? (If it actively refutes a rival claim or hypothesis, use refute_or_reject.)',
            'contrastive_boundaries': [
                {'against': 'state_assumption_or_premise', 'rule': 'A limitation flags a weakness, gap, or restricted validity; an assumption states a modeling premise or simplification adopted to run the analysis.'},
                {'against': 'refute_or_reject', 'rule': 'Choose state_limitation_or_caveat for caveats on one\'s own or a general method\'s scope; choose refute_or_reject when ruling out a specific claim, hypothesis, or rival model.'},
                {'against': 'report_finding_or_observation', 'rule': 'If the sentence primarily warns that a result cannot be generalized or failed to converge due to sample/design limits, choose state_limitation_or_caveat.'},
            ],
            'examples': [
                _ex('Because the survey covered only coastal municipalities, the estimates cannot be generalized to inland regions.', 'syn-r02-1'),
                _ex('A key limitation of this trial is the absence of a blinded control group during the second quarter.', 'syn-r02-2'),
                _ex('The solver failed to converge for meshes coarser than 2 mm, restricting our analysis to fine grids.', 'syn-r02-3'),
            ],
            'near_misses': [
                _nm('We assume constant ambient humidity throughout the drying chamber.', 'States a modeling premise taken as given -> state_assumption_or_premise.'),
                _nm('These data rule out the hypothesis that thermal expansion drives the observed cracking.', 'Directly rejects a rival hypothesis -> refute_or_reject.'),
            ],
        },
        {
            'name': 'refute_or_reject',
            'definition': 'Explicitly rejects, challenges, contradicts, or rules out a prior claim, hypothesis, or alternative method.',
            'test': 'Does the sentence explicitly argue that a specific claim, hypothesis, or alternative approach is false, unsupported, or ruled out? (If it neutrally contrasts two options without rejecting one, use compare_or_contrast.)',
            'contrastive_boundaries': [
                {'against': 'compare_or_contrast', 'rule': 'Choose refute_or_reject when a hypothesis or method is explicitly ruled out or shown to be invalid; choose compare_or_contrast for a side-by-side comparison of performance or traits.'},
                {'against': 'state_limitation_or_caveat', 'rule': 'Choose refute_or_reject when challenging an external/rival claim or hypothesis; choose state_limitation_or_caveat for scope caveats on the present study.'},
            ],
            'examples': [
                _ex('Our spectral measurements contradict the earlier claim that sulfur deposition was negligible.', 'syn-r03-1'),
                _ex('This null result rules out simple linear scaling as an adequate explanation for the latency spike.', 'syn-r03-2'),
                _ex('Contrary to prior assumptions, increasing batch size did not eliminate gradient oscillation.', 'syn-r03-3'),
            ],
            'near_misses': [
                _nm('Method A achieved 4% higher recall than Method B on the benchmark set.', 'Compares two methods without refuting a claim -> compare_or_contrast.'),
                _nm('The sample size was too small to detect subtle seasonal effects.', 'States a study limitation rather than refuting a claim -> state_limitation_or_caveat.'),
            ],
        },
        {
            'name': 'compare_or_contrast',
            'definition': 'Explicitly compares or contrasts two or more methods, groups, conditions, baselines, or prior findings.',
            'test': 'Is the primary function of the sentence to place two or more named entities, conditions, time periods, or prior studies side by side in similarity or difference? (If it reports a single condition\'s outcome without an explicit comparator, use report_finding_or_observation.)',
            'contrastive_boundaries': [
                {'against': 'report_finding_or_observation', 'rule': 'Choose compare_or_contrast whenever the sentence\'s main point is an explicit comparison/contrast between two or more groups, baselines, or studies; choose report_finding_or_observation for a standalone measurement or trend of one group.'},
                {'against': 'refute_or_reject', 'rule': 'Choose compare_or_contrast when contrasting properties or scores without explicitly invalidating a hypothesis.'},
            ],
            'examples': [
                _ex('In contrast to the passive membrane, the active-pump configuration sustained stable flux for 72 hours.', 'syn-r04-1'),
                _ex('Mean recovery times were 18% shorter in the rural cohort than in the urban cohort.', 'syn-r04-2'),
                _ex('Whereas early surveys reported flat adoption, our 2024 audit matches the rapid growth seen in Nordic utilities.', 'syn-r04-3'),
            ],
            'near_misses': [
                _nm('The active-pump configuration sustained a flux of 14.2 L/m2/h over 72 hours.', 'Standalone measurement with no comparator -> report_finding_or_observation.'),
                _nm('These findings refute the claim that passive membranes are maintenance-free.', 'Explicitly refutes a claim -> refute_or_reject.'),
            ],
        },
        {
            'name': 'define_or_classify',
            'definition': 'Defines a technical term, concept, variable, or metric, or classifies items into named categories or types.',
            'test': 'Does the sentence specify what a term/metric means, how a variable is formally defined, or which named classes/types a phenomenon is divided into? (If it describes procedural steps taken in the study, use describe_method_or_procedure.)',
            'contrastive_boundaries': [
                {'against': 'describe_method_or_procedure', 'rule': 'Choose define_or_classify when stating what a term/metric means or listing taxonomy classes; choose describe_method_or_procedure when describing how data were gathered or processed.'},
                {'against': 'provide_background_or_context', 'rule': 'Choose define_or_classify for explicit definitions ("is defined as", "refers to", "falls into three classes"); choose provide_background_or_context for general domain framing.'},
            ],
            'examples': [
                _ex('Effective thermal resistance is defined as the temperature drop across the wall divided by steady-state heat flux.', 'syn-r05-1'),
                _ex('We classify fault events into three categories: transient spikes, sustained brownouts, and complete outages.', 'syn-r05-2'),
                _ex('In this report, "near-miss" refers to any unplanned valve closure that halts flow without triggering an alarm.', 'syn-r05-3'),
            ],
            'near_misses': [
                _nm('We measured wall temperature every 10 seconds using four Type-K thermocouples.', 'Describes measurement procedure rather than defining a term -> describe_method_or_procedure.'),
                _nm('Thermal resistance has been studied extensively in cold-climate building envelopes.', 'General background context, not a definition -> provide_background_or_context.'),
            ],
        },
        {
            'name': 'state_assumption_or_premise',
            'definition': 'States an explicit assumption, axiom, modeling simplification, or prerequisite condition taken as given for the analysis.',
            'test': 'Does the sentence state a condition, simplification, or premise explicitly taken as given (e.g., "we assume", "assuming", "taken as constant", "under the premise that")? (If it warns that this weakens generalizability, use state_limitation_or_caveat.)',
            'contrastive_boundaries': [
                {'against': 'describe_method_or_procedure', 'rule': 'Choose state_assumption_or_premise when the sentence explicitly declares a simplification or condition taken as given; choose describe_method_or_procedure for concrete experimental/computational actions performed.'},
                {'against': 'state_limitation_or_caveat', 'rule': 'Choose state_assumption_or_premise when stating a premise adopted to make the model/derivation tractable; choose state_limitation_or_caveat when flagging a shortcoming or threat to validity.'},
            ],
            'examples': [
                _ex('For tractability, we assume that household electricity demand is stationary within each billing month.', 'syn-r06-1'),
                _ex('The derivation treats the fluid as incompressible and neglects radiative heat transfer at the boundary.', 'syn-r06-2'),
                _ex('This cost projection rests on the premise that grid tariffs rise by 2% per year.', 'syn-r06-3'),
            ],
            'near_misses': [
                _nm('Assuming stationary demand may bias peak-hour estimates during heatwaves.', 'Flags a bias/limitation -> state_limitation_or_caveat.'),
                _nm('We normalized monthly demand series by dividing by the number of billing days.', 'Describes a data-processing step -> describe_method_or_procedure.'),
            ],
        },
        {
            'name': 'describe_method_or_procedure',
            'definition': 'Describes how data were collected, sampled, filtered, modeled, measured, or tested (study design, protocol, apparatus, or analysis steps).',
            'test': 'Does the sentence describe a concrete step, tool, sample selection, experimental setup, or analytical procedure carried out in the study or a cited study? (If it reports the numerical/empirical outcome of that procedure, use report_finding_or_observation.)',
            'contrastive_boundaries': [
                {'against': 'report_finding_or_observation', 'rule': 'Choose describe_method_or_procedure for what was done (inputs, apparatus, model setup, sample criteria); choose report_finding_or_observation for what was observed or obtained as an output.'},
                {'against': 'provide_background_or_context', 'rule': 'Choose describe_method_or_procedure for concrete operational steps of a study; choose provide_background_or_context for general domain overview or paper roadmapping.'},
            ],
            'examples': [
                _ex('Each core sample was oven-dried at 105 C for 24 hours before weighing on an analytical balance.', 'syn-r07-1'),
                _ex('We trained a five-fold cross-validated gradient-boosted tree using weather and traffic covariates.', 'syn-r07-2'),
                _ex('Participants completed a 15-minute baseline calibration prior to the main auditory task.', 'syn-r07-3'),
            ],
            'near_misses': [
                _nm('Mean dry mass decreased by 6.4% after 24 hours of oven drying.', 'Reports an observed result -> report_finding_or_observation.'),
                _nm('Section 3 outlines the experimental protocol and evaluation metrics.', 'Pure structural signposting -> provide_background_or_context.'),
            ],
        },
        {
            'name': 'report_finding_or_observation',
            'definition': 'Reports an empirical result, measurement, experimental outcome, statistical estimate, or observed pattern from the study or cited work.',
            'test': 'Does the sentence report what was found, measured, observed, or estimated empirically? (If it explicitly compares two named conditions/methods as its main point, use compare_or_contrast; if it explains *why* the result occurred, use explain_mechanism_or_cause.)',
            'contrastive_boundaries': [
                {'against': 'explain_mechanism_or_cause', 'rule': 'Choose report_finding_or_observation when stating *what* happened or was measured; choose explain_mechanism_or_cause when stating *why* or *how* it happened or what it implies theoretically.'},
                {'against': 'compare_or_contrast', 'rule': 'Choose report_finding_or_observation for a single group/system measurement or overall pattern; choose compare_or_contrast when contrasting two or more named conditions or baselines.'},
                {'against': 'describe_method_or_procedure', 'rule': 'Choose report_finding_or_observation for outputs/outcomes, never for protocol setup.'},
            ],
            'examples': [
                _ex('Across all 42 test rigs, median bearing temperature stabilized at 68.4 C within two hours.', 'syn-r08-1'),
                _ex('Table 2 shows that annual runoff declined steadily between 2010 and 2022.', 'syn-r08-2'),
                _ex('Only 12% of respondents reported using automated backup alerts in daily operations.', 'syn-r08-3'),
            ],
            'near_misses': [
                _nm('Bearing temperature stabilized because oil viscosity dropped into the laminar regime.', 'Explains the causal mechanism -> explain_mechanism_or_cause.'),
                _nm('Bearing temperature was 9 C lower in the ceramic assembly than in the steel assembly.', 'Explicitly compares two assemblies -> compare_or_contrast.'),
            ],
        },
        {
            'name': 'explain_mechanism_or_cause',
            'definition': 'Explains why or how a phenomenon, result, or failure occurs (causal mechanism, theoretical rationale, or interpretive implication of a finding).',
            'test': 'Does the sentence give a causal explanation, underlying mechanism, theoretical rationale, or interpretive significance for *why* something occurs or what a finding means? (If it only reports an observed correlation/measurement without explaining why, use report_finding_or_observation.)',
            'contrastive_boundaries': [
                {'against': 'report_finding_or_observation', 'rule': 'Choose explain_mechanism_or_cause when the sentence explains *why* or *how* an effect arises or interprets its significance; choose report_finding_or_observation when it merely states the observed outcome.'},
                {'against': 'provide_background_or_context', 'rule': 'Choose explain_mechanism_or_cause when explaining a specific causal link or interpreting a study result; choose provide_background_or_context for general introductory domain facts or problem framing.'},
            ],
            'examples': [
                _ex('The sharp pressure drop occurs because dissolved gas nucleates into bubbles as flow accelerates through the nozzle.', 'syn-r09-1'),
                _ex('This pattern indicates that storage bottlenecks, rather than CPU throughput, govern tail latency at high concurrency.', 'syn-r09-2'),
                _ex('Higher soil salinity suppresses root uptake by lowering the osmotic potential at the root-soil interface.', 'syn-r09-3'),
            ],
            'near_misses': [
                _nm('Pressure dropped by 34 kPa across the nozzle throat.', 'Reports the measurement without causal explanation -> report_finding_or_observation.'),
                _nm('Nozzle cavitation has been a recurring design concern in marine propulsion since the 1950s.', 'General historical background -> provide_background_or_context.'),
            ],
        },
        {
            'name': 'provide_background_or_context',
            'definition': 'Establishes domain background, problem motivation, prior-literature context, or document signposting/structure without reporting a specific new finding, method step, or causal explanation.',
            'test': 'Does the sentence introduce the topic, motivate why the problem matters, summarize broad prior context, or signpost the structure/aims of the document? (Ask this ONLY after checking roles 1-9; do NOT use this for specific methods, empirical findings, or causal explanations.)',
            'contrastive_boundaries': [
                {'against': 'other', 'rule': 'Any coherent prose sentence introducing a topic, motivating a problem, citing general background, or signposting sections belongs to provide_background_or_context, NOT other.'},
                {'against': 'explain_mechanism_or_cause', 'rule': 'General domain framing or motivation belongs to provide_background_or_context; a specific mechanism explaining why an outcome occurs belongs to explain_mechanism_or_cause.'},
            ],
            'examples': [
                _ex('Urban district heating networks supply over half of residential space heating in northern Europe.', 'syn-r10-1'),
                _ex('In this section, we review prior sensor-placement heuristics before introducing our optimization model.', 'syn-r10-2'),
                _ex('Reducing unplanned transformer outages has become a central priority for regional grid operators.', 'syn-r10-3'),
            ],
            'near_misses': [
                _nm('Transformer outages increase during heatwaves because insulation degrades exponentially above 95 C.', 'Specific causal mechanism -> explain_mechanism_or_cause.'),
                _nm('We collected outage logs from four regional substations between 2019 and 2023.', 'Concrete study procedure -> describe_method_or_procedure.'),
            ],
        },
    ]

    marks = [
        {
            'name': 'hedged',
            'definition': 'Contains an explicit epistemic hedge that softens commitment, expresses uncertainty, or marks a claim as tentative (e.g., "may", "might", "could", "suggests", "appears to", "likely", "possibly", "tends to").',
            'test': 'Does the sentence use an explicit linguistic hedge to qualify certainty or soften an assertion?',
            'no': 'Do NOT mark yes for bare conditional "if" clauses defining a procedure, factual uncertainty measurements (e.g., "SD = 0.4"), or neutral reporting without a softening modal/verb.',
            'yes_line': True,
            'contrastive_boundaries': [
                {'against': 'scope_or_limitation', 'rule': 'hedged marks epistemic uncertainty ("may", "suggests", "likely"); scope_or_limitation marks an explicit applicability boundary ("only for", "limited to", "does not generalize"). Both may co-occur if both cues are present.'},
                {'against': 'boosted', 'rule': 'hedged weakens epistemic force; boosted amplifies epistemic certainty.'},
            ],
            'examples': [
                _ex('Elevated nitrate levels may partly account for the algal bloom observed in late summer.', 'syn-m01-1'),
                _ex('The preliminary residuals suggest that a nonlinear response curve is likely more appropriate.', 'syn-m01-2'),
                _ex('This discrepancy appears to reflect minor differences in calibration dates.', 'syn-m01-3'),
            ],
            'near_misses': [
                _nm('If the valve opens, fluid enters the secondary reservoir.', 'Physical/procedural conditional, not an epistemic hedge -> no.'),
                _nm('The mean error was 1.2% with a standard deviation of 0.3%.', 'Reports dispersion numerically without epistemic hedging -> no.'),
            ],
        },
        {
            'name': 'boosted',
            'definition': 'Contains an explicit epistemic certainty or evidential-force amplifier asserting high confidence or conclusiveness (e.g., "clearly", "demonstrates", "proves", "undoubtedly", "conclusively", "strongly confirms", "invariably", "unequivocally").',
            'test': 'Does the sentence contain an explicit epistemic booster that amplifies certainty or evidential force ("clearly", "proves", "demonstrates", "conclusively", "undoubtedly", "strongly confirms") — NOT merely a value/quality adjective?',
            'no': 'Do NOT mark yes for value/quality judgments ("effective", "important", "superior", "significant improvement" -> evaluative), bare factual statements ("the rate rose 10%"), or quantitative intensifiers of magnitude alone ("very large tank").',
            'yes_line': True,
            'contrastive_boundaries': [
                {'against': 'evaluative', 'rule': 'STRICT BOUNDARY (MV-42 repair): boosted = EPISTEMIC CERTAINTY about truth/proof ("clearly", "proves", "demonstrates", "conclusively", "undoubtedly"); evaluative = VALUE/QUALITY JUDGMENT ("effective", "important", "superior", "poor", "critical"). A sentence like "This method is highly effective" is evaluative=yes, boosted=no!'},
                {'against': 'hedged', 'rule': 'boosted raises certainty; hedged lowers certainty.'},
            ],
            'examples': [
                _ex('The ablation results conclusively demonstrate that attention masking is required for stability.', 'syn-m02-1'),
                _ex('These measurements clearly confirm that leakage occurs exclusively at the flange joint.', 'syn-m02-2'),
                _ex('Independent replication undoubtedly proves that the catalyst remains active after 1,000 cycles.', 'syn-m02-3'),
            ],
            'near_misses': [
                _nm('The revised filter is a highly effective and practical solution for small plants.', 'Value/quality judgment ("effective", "practical"), NOT epistemic certainty -> no (evaluative=yes).'),
                _nm('Throughput increased by 45% after replacing the intake manifold.', 'Plain factual result with no epistemic booster -> no.'),
            ],
        },
        {
            'name': 'cites_source',
            'definition': 'Explicitly attributes a claim, method, dataset, or finding to an external source via an in-text citation, reference bracket, named author/organization, or named prior study.',
            'test': 'Does the sentence explicitly cite or attribute information to an external publication, author, standard, or named prior study?',
            'no': 'Do NOT mark yes for internal self-references ("Table 2", "Section 4", "our previous experiment") or unnamed vague phrases ("some people say").',
            'yes_line': True,
            'contrastive_boundaries': [
                {'against': 'signposting_or_metadiscourse', 'rule': 'cites_source points OUTSIDE the current document to an external work/standard; signposting_or_metadiscourse points INSIDE the current document (Section 2, Figure 3, this paper).'},
            ],
            'examples': [
                _ex('We follow the three-stage normalization procedure introduced by Lindholm et al. (2021).', 'syn-m03-1'),
                _ex('Ambient noise thresholds were set according to ISO 1996-2 [14].', 'syn-m03-2'),
                _ex('As documented in the 2023 World Energy Outlook, grid-scale battery costs fell sharply.', 'syn-m03-3'),
            ],
            'near_misses': [
                _nm('As shown in Figure 4, error rates plateau after 20 epochs.', 'Internal cross-reference, not an external source -> no (signposting=yes).'),
                _nm('Previous work has often overlooked cold-start transients.', 'General mention without citing any specific source/author/reference -> no.'),
            ],
        },
        {
            'name': 'quantified',
            'definition': 'States a substantive quantity, measurement, count, percentage, statistical value, or numeric parameter (excluding bare calendar years, citation numbers, and section/table/figure labels).',
            'test': 'Does the sentence state at least one substantive numeric measurement, count, percentage, ratio, or quantitative value (ignoring bare years, reference brackets, and section/figure/table numbers)?',
            'no': 'Do NOT mark yes if the only numbers in the sentence are calendar years ("in 2022"), citation brackets ("[12]"), list/section/figure/table identifiers ("Section 3", "Table 1"), or model version names ("v2").',
            'yes_line': True,
            'contrastive_boundaries': [
                {'against': 'cites_source', 'rule': 'Citation years and reference numbers ("[14]", "(2021)") do NOT count as quantified.'},
                {'against': 'signposting_or_metadiscourse', 'rule': 'Section/table/figure indices ("Section 3", "Figure 2") do NOT count as quantified.'},
            ],
            'examples': [
                _ex('Average power consumption fell by 14.5% across the 28 monitored substations.', 'syn-m04-1'),
                _ex('Each test batch contained exactly twelve specimens cured for 48 hours.', 'syn-m04-2'),
                _ex('Correlation between soil moisture and runoff reached r = 0.81 (p < 0.001).', 'syn-m04-3'),
            ],
            'near_misses': [
                _nm('In Section 3, we review the 2021 protocol [7].', 'Only section index, calendar year, and citation bracket -> no.'),
                _nm('Demand rose substantially during the winter quarter.', 'Qualitative magnitude word ("substantially") without a quantity -> no.'),
            ],
        },
        {
            'name': 'evaluative',
            'definition': 'Expresses a value, quality, desirability, adequacy, or importance judgment about a method, result, problem, or entity (e.g., "effective", "superior", "poor", "critical", "promising", "inadequate", "robust", "useful").',
            'test': 'Does the sentence express an explicit value, quality, adequacy, or importance judgment rather than a purely neutral description or pure epistemic certainty?',
            'no': 'Do NOT mark yes for purely epistemic certainty adverbs ("clearly", "undoubtedly" -> boosted) or neutral numerical comparisons without value words ("Group A was 2 ms faster than Group B").',
            'yes_line': True,
            'contrastive_boundaries': [
                {'against': 'boosted', 'rule': 'STRICT BOUNDARY: evaluative = VALUE/QUALITY/IMPORTANCE ("effective", "poor", "critical", "robust", "superior"); boosted = EPISTEMIC CERTAINTY ("clearly", "proves", "conclusively", "undoubtedly").'},
                {'against': 'comparative_or_contrastive', 'rule': 'A neutral comparison ("higher than") is comparative=yes, evaluative=no; a value-laden comparison ("far superior to") is both yes.'},
            ],
            'examples': [
                _ex('The dual-membrane design offers a robust and cost-effective alternative for remote clinics.', 'syn-m05-1'),
                _ex('Current inspection intervals are inadequate for detecting early fatigue cracks.', 'syn-m05-2'),
                _ex('Maintaining cold-chain integrity is critical for vaccine stability during rural transport.', 'syn-m05-3'),
            ],
            'near_misses': [
                _nm('These data conclusively prove that the reaction is first-order.', 'Epistemic certainty without value judgment -> no (boosted=yes).'),
                _nm('Reactor A operated at 310 K whereas Reactor B operated at 325 K.', 'Neutral factual comparison without quality/value judgment -> no.'),
            ],
        },
        {
            'name': 'comparative_or_contrastive',
            'definition': 'Explicitly compares or contrasts two or more entities, conditions, baselines, methods, groups, or time periods (e.g., "higher than", "whereas", "in contrast to", "outperforms", "relative to", "similar to").',
            'test': 'Does the sentence explicitly compare or contrast at least two named entities, groups, baselines, methods, or time points?',
            'no': 'Do NOT mark yes for a single-entity trend ("temperature rose over time") unless two distinct periods/conditions are explicitly contrasted, or for superlatives without a comparison set.',
            'yes_line': True,
            'contrastive_boundaries': [
                {'against': 'evaluative', 'rule': 'comparative_or_contrastive requires an explicit two-sided comparison or contrast, whether neutral or value-laden.'},
            ],
            'examples': [
                _ex('Ceramic bearings exhibited 30% lower wear than steel bearings under identical loads.', 'syn-m06-1'),
                _ex('Unlike the baseline heuristic, the dynamic scheduler keeps queue depth below five jobs.', 'syn-m06-2'),
                _ex('Failure rates in 2024 were comparable to those recorded during the 2019 pilot.', 'syn-m06-3'),
            ],
            'near_misses': [
                _nm('The ceramic bearing operated at 1,800 rpm for 100 hours.', 'Single entity, no comparator -> no.'),
                _nm('The proposed scheduler is fast and easy to configure.', 'Evaluative description without an explicit comparator -> no.'),
            ],
        },
        {
            'name': 'scope_or_limitation',
            'definition': 'Explicitly restricts applicability, states a boundary condition, names an assumption/constraint, or flags a caveat/limitation (e.g., "only for", "limited to", "except when", "under the assumption that", "does not generalize").',
            'test': 'Does the sentence explicitly bound where a claim, model, or result holds, or state a methodological caveat or exclusion?',
            'no': 'Do NOT mark yes for general epistemic hedging ("may", "might" -> hedged) that does not specify a scope boundary, condition, or limitation.',
            'yes_line': True,
            'contrastive_boundaries': [
                {'against': 'hedged', 'rule': 'scope_or_limitation names a concrete boundary/constraint/caveat ("only under dry conditions", "limited to adult patients"); hedged softens truth-value ("may", "suggests").'},
            ],
            'examples': [
                _ex('This correlation holds only for laminar flows with Reynolds numbers below 2,000.', 'syn-m07-1'),
                _ex('Our cost model excludes decommissioning expenses and assumes fixed land prices.', 'syn-m07-2'),
                _ex('Because night-shift logs were incomplete, the analysis is restricted to daytime operations.', 'syn-m07-3'),
            ],
            'near_misses': [
                _nm('The model may slightly overestimate peak load.', 'Epistemic hedge without a scope boundary -> no (hedged=yes).'),
                _nm('We analyzed 1,200 daytime work orders from five depots.', 'States sample size neutrally without flagging a restriction or caveat -> no.'),
            ],
        },
        {
            'name': 'causal_or_explanatory',
            'definition': 'Explicitly asserts a cause-effect, mechanism, or reason-consequence relation (e.g., "because", "due to", "leads to", "causes", "driven by", "results in", "therefore", "by reducing").',
            'test': 'Does the sentence explicitly state that one factor causes, drives, explains, or leads to another?',
            'no': 'Do NOT mark yes for mere temporal sequence ("after X, Y occurred") or bare statistical association ("X correlates with Y") without causal/explanatory language.',
            'yes_line': True,
            'contrastive_boundaries': [
                {'against': 'comparative_or_contrastive', 'rule': 'causal_or_explanatory requires an explicit cause/reason/mechanism link, not merely a difference between two groups.'},
            ],
            'examples': [
                _ex('Voltage sag occurred because two feeder lines tripped simultaneously during the storm.', 'syn-m08-1'),
                _ex('Preheating the substrate reduces thermal shock and consequently prevents micro-cracking.', 'syn-m08-2'),
                _ex('The sharp decline in latency is driven by eliminating lock contention in the write buffer.', 'syn-m08-3'),
            ],
            'near_misses': [
                _nm('Voltage sag was strongly correlated with afternoon ambient temperature.', 'Correlation only, no causal/explanatory assertion -> no.'),
                _nm('First we flushed the line, and then we recorded the outlet pressure.', 'Temporal sequence of steps, not causal explanation -> no.'),
            ],
        },
        {
            'name': 'signposting_or_metadiscourse',
            'definition': 'Refers explicitly to the document\'s own structure, sections, tables, figures, equations, or argument progression (e.g., "in Section 3", "as shown in Table 2", "we next examine", "this paper investigates").',
            'test': 'Does the sentence explicitly refer to the current document, its sections/figures/tables, or the authors\' organizational roadmap?',
            'no': 'Do NOT mark yes for citations to external papers ("Smith 2020" -> cites_source) or ordinary first-person experimental actions ("we dried the samples").',
            'yes_line': True,
            'contrastive_boundaries': [
                {'against': 'cites_source', 'rule': 'signposting_or_metadiscourse refers INSIDE the current document; cites_source refers OUTSIDE to external literature or standards.'},
            ],
            'examples': [
                _ex('Section 4 details the finite-element mesh and boundary conditions.', 'syn-m09-1'),
                _ex('As summarized in Table 3, all three configurations met the target tolerance.', 'syn-m09-2'),
                _ex('In the remainder of this report, we focus on long-term maintenance costs.', 'syn-m09-3'),
            ],
            'near_misses': [
                _nm('We dried each core sample at 105 C for 24 hours.', 'Reports an experimental step, not document structure -> no.'),
                _nm('As reported by Patel et al. (2022), corrosion accelerates above 60% humidity.', 'External citation, not internal signposting -> no (cites_source=yes).'),
            ],
        },
    ]

    scheme = {
        'meta': {
            'status': 'LLM-built candidate for D-112 Part B testing (not MV-44 operator-edited scheme)',
            'row': 'MV-63',
            'decision': 'D-112',
            'examples_origin': 'strictly synthetic technical-report sentences (zero private corpus text)',
        },
        'other': (
            'ONLY for non-prose fragments, bare headings, captions, or formulas that perform none of roles 1-10. '
            'Do NOT default to other for a normal prose sentence: pick the closest of roles 1-10 using the '
            'contrastive boundary rules below.'
        ),
        'examples_line': False,
        'roles': roles,
        'marks': marks,
    }
    return cl.check_scheme(scheme)


# --- Strengthened prompt builders (compatible with candidate_test parsers) ----------------------------------------

def build_role_prompt(view: dict, chunk: tuple[int, int], scheme: dict) -> str:
    """Build the strengthened D-112 role prompt with operational tests, contrastive boundaries,
    worked positive examples, explicit near-miss examples, and an anti-default-other rule."""
    lines = [
        'Inventory (role name: operational definition):',
        *(f"- {r['name']}: {r['definition']}" for r in scheme['roles']),
        f"- other: {scheme['other']}",
        '',
        'Decision procedure (ask in order 1..N; take the FIRST role whose binary test is answered yes):',
        *(f"{k}. {r['test']} Then {r['name']}." for k, r in enumerate(scheme['roles'], 1)),
        f"{len(scheme['roles']) + 1}. Otherwise: other. IMPORTANT: Do NOT default to other for ordinary prose sentences; use provide_background_or_context for general framing/signposting and other ONLY for non-prose fragments or genuinely unclassifiable items.",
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
    """Build the strengthened D-112 mark prompt with operational definition, contrastive boundary rules,
    worked positive examples, and explicit near-miss (no) examples."""
    asked = {k: mark[k] for k in ('test', 'no', 'definition')} | (dict(source='list 2') if mark['yes_line'] else {})
    base = cl._own.mark_prompt([(view, i) for i in range(*chunk)], asked)
    extras = []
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


# --- Part B config & dual-card (c0 + c2) validation ---------------------------------------------------------------

def build_config() -> dict:
    """Build Part B config: two independent local 3090 readers on c0 and c2 (0.00 USD cloud spend)."""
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
            'bootstrap': {'resamples': 1000, 'seed': 63001, 'unit': 'whole_document', 'ci': 0.95},
            'soft': {'most_without': 0.05},
            'relabel': {'share': 0.10, 'least': 0.85, 'seed': 63002},
            'examples': {'least': 10, 'documents': 2, 'areas': 2, 'seed': 63003},
            'folds': {'number': 4, 'seed': 63004},
            'audit': {'number': 40, 'seed': 63005},
        },
    }


def check_dual_local_config(config: dict) -> dict:
    """Validate Part B config supporting independent c0 + c2 local 3090 readers (D-102, D-103)."""
    cl._need(config, dict(readers=cl._list, gates=lambda x: isinstance(x, dict)), 'the config')
    readers = config['readers']
    if len(readers) != 2:
        raise SystemExit('refused: the config must name exactly two readers')
    cards = []
    for i, r in enumerate(readers, 1):
        where = f'reader {i}'
        cl._need(r, cl.READER, where)
        if r['provider'] != cl.LOCAL:
            raise SystemExit(f'refused: {where}: Part B requires local provider (0.00 USD cloud spend)')
        if r.get('base_url') is not None or r.get('price') is not None or r.get('cap_usd') is not None:
            raise SystemExit(f'refused: {where}: local reader must have base_url, price, and cap_usd set to null')
        model = r['model']
        if 'split' in model.lower() or not LOCAL_CARD_RE.match(model):
            raise SystemExit(f'refused: {where}: model must be a non-split c0. or c2. alias')
        cards.append(card_rule.card_of(model))
    if readers[0]['model'] == readers[1]['model']:
        raise SystemExit('refused: both readers cannot be the same model')
    if set(cards) != {'c0', 'c2'}:
        raise SystemExit('refused: Part B readers must run on independent cards c0 and c2')
    for gate, fields in cl.GATES.items():
        cl._need(config['gates'].get(gate), fields, f'gate {gate}')
    cl._need(config['gates'].get('outside'), {'most': cl._share}, 'gate outside')
    cl._need(
        config['gates'].get('bootstrap'),
        {'resamples': cl._count, 'seed': cl._seed, 'unit': cl._text, 'ci': cl._share},
        'gate bootstrap',
    )
    return config


# --- Disjoint reverse-tail slice selection ------------------------------------------------------------------------

def _stretch_tuple(item: dict) -> tuple[tuple[str, str], int, int]:
    return (tuple(item['section']), int(item['start']), int(item['end']))


def select_disjoint_tail_stretches(
    moves_dir: Path,
    *,
    target_sentences: int = TARGET_SENTENCES,
) -> tuple[list[tuple[tuple[str, str], int, int]], dict]:
    """Select strictly disjoint non-MV-33 stretches from the reverse tail of MV-56's unread discovery remainder.

    Algorithm (deterministic, zero RNG):
    1. Load MV-40, MV-56, MV-33, MV-42, MV-43, MV-51, MV-37 freezes.
    2. Start from MV-56's unread discovery remainder (after MV-56's stop).
    3. Apply document-level exclusions: MV-33 docs, MV-40 test-half docs (which includes MV-42), MV-43 docs.
    4. Apply stretch/section exclusions: MV-40 drawn stretches, MV-56 drawn stretches, MV-51 sections, MV-37 sections.
    5. Restrict to the strict tail half (``eligible[len(eligible)//2:]``) so the entire front half of the
       unread remainder (>5,000 sentences on the real corpus, >3x MV-61's ~1,500-sentence front slice) is
       completely untouched.
    6. Draw round-robin across documents from the reverse end (tail backwards) so whole-document bootstrap
       CIs and document folds span multiple independent documents, stopping once cumulative sentences >= target.
    """
    required = (
        'mv40-r313/freeze.json',
        'mv56-r313/freeze.json',
        'mv33-r313/freeze.json',
        'mv42-r313/freeze.json',
        'mv43-r313/freeze.json',
        'mv51-r313/freeze.json',
        'mv37-r313/freeze.json',
    )
    freezes: dict[str, dict] = {}
    freeze_hashes: dict[str, str] = {}
    for rel in required:
        p = moves_dir / rel
        if not p.is_file():
            raise SystemExit(f'refused: missing required freeze {rel}')
        raw = p.read_bytes()
        freeze_hashes[rel] = hashlib.sha256(raw).hexdigest()
        freezes[rel] = json.loads(raw)

    mv40 = freezes['mv40-r313/freeze.json']
    mv56 = freezes['mv56-r313/freeze.json']
    mv33 = freezes['mv33-r313/freeze.json']
    mv43 = freezes['mv43-r313/freeze.json']
    mv51 = freezes['mv51-r313/freeze.json']
    mv37 = freezes['mv37-r313/freeze.json']

    mv40_disc_drawn = {_stretch_tuple(s) for s in mv40['discovery']['order'][:mv40['discovery']['drawn']]}
    mv40_test_docs = {s['section'][0] for s in mv40['test']['order']}
    mv56_order = [_stretch_tuple(s) for s in mv56['discovery']['order']]
    mv56_drawn = set(mv56_order[:mv56['discovery']['drawn']])
    mv56_remainder = mv56_order[mv56['discovery']['drawn']:]

    mv33_docs = {s['key'][0] for s in mv33['sections']}
    mv43_docs = {s['document'] for s in mv43['sections']}
    mv51_sections = {tuple(s['section']) for s in mv51['sections']}
    mv37_sections = {tuple(s['section']) for s in mv37['sections']}

    excl_docs = mv33_docs | mv40_test_docs | mv43_docs
    excl_stretches = mv40_disc_drawn | mv56_drawn
    excl_sections = mv51_sections | mv37_sections

    eligible = [
        item for item in mv56_remainder
        if item[0][0] not in excl_docs
        and item not in excl_stretches
        and item[0] not in excl_sections
    ]
    if not eligible:
        raise SystemExit('refused: no eligible stretches remain after exclusions')

    half = len(eligible) // 2
    tail_half = eligible[half:]
    front_untouched_sentences = sum(end - start for _, start, end in eligible[:half])

    # Group tail_half stretches by doc in reverse order (from the very tail backwards)
    by_doc: dict[str, list[tuple[int, tuple[tuple[str, str], int, int]]]] = defaultdict(list)
    doc_order: list[str] = []
    for offset in range(len(tail_half) - 1, -1, -1):
        item = tail_half[offset]
        doc = item[0][0]
        if doc not in by_doc:
            doc_order.append(doc)
        by_doc[doc].append((half + offset, item))

    drawn_indexed: list[tuple[int, tuple[tuple[str, str], int, int]]] = []
    cum = 0
    pos = {d: 0 for d in doc_order}
    while cum < target_sentences:
        progressed = False
        for d in doc_order:
            if pos[d] < len(by_doc[d]):
                idx, item = by_doc[d][pos[d]]
                pos[d] += 1
                drawn_indexed.append((idx, item))
                cum += item[2] - item[1]
                progressed = True
                if cum >= target_sentences:
                    break
        if not progressed:
            break

    if cum < target_sentences:
        raise SystemExit(f'refused: tail half yielded only {cum} sentences (< {target_sentences})')

    selected = [item for _, item in drawn_indexed]
    min_idx = min(idx for idx, _ in drawn_indexed)
    front_buffer_sentences = sum(end - start for _, start, end in eligible[:min_idx])

    sel_docs = {sec[0] for sec, _, _ in selected}
    sel_secs = {sec for sec, _, _ in selected}
    sel_set = set(selected)

    # Hard assertions of strict disjointness
    assert not (sel_docs & mv33_docs), 'MV-33 doc leaked'
    assert not (sel_docs & mv40_test_docs), 'MV-40 test-half / MV-42 doc leaked'
    assert not (sel_docs & mv43_docs), 'MV-43 doc leaked'
    assert not (sel_set & excl_stretches), 'MV-40/MV-56 drawn stretch leaked'
    assert not (sel_secs & excl_sections), 'MV-51/MV-37 section leaked'

    meta = {
        'freezes_sha256': freeze_hashes,
        'mv56_remainder': {
            'stretches': len(mv56_remainder),
            'sentences': sum(e - s for _, s, e in mv56_remainder),
        },
        'eligible_after_exclusions': {
            'stretches': len(eligible),
            'sentences': sum(e - s for _, s, e in eligible),
            'documents': len({sec[0] for sec, _, _ in eligible}),
            'sections': len({sec for sec, _, _ in eligible}),
        },
        'tail_half_rule': {
            'tail_start_index': half,
            'front_half_untouched_sentences': front_untouched_sentences,
            'min_selected_index': min_idx,
            'front_buffer_sentences_before_earliest_selected': front_buffer_sentences,
            'order': 'reverse_tail_round_robin_by_doc',
        },
        'selected': {
            'stretches': len(selected),
            'sentences': cum,
            'documents': len(sel_docs),
            'sections': len(sel_secs),
        },
        'exclusions': {
            'mv33_docs_excluded': len(mv33_docs),
            'mv33_docs_overlap': len(sel_docs & mv33_docs),
            'test_half_docs_excluded': len(mv40_test_docs),
            'test_half_docs_overlap': len(sel_docs & mv40_test_docs),
            'mv43_docs_excluded': len(mv43_docs),
            'mv43_docs_overlap': len(sel_docs & mv43_docs),
            'mv40_mv56_stretches_overlap': len(sel_set & excl_stretches),
            'mv51_mv37_sections_overlap': len(sel_secs & excl_sections),
        },
    }
    return selected, meta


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
        out[key] = {'label': counts['label'], 'relabel': counts['relabel'], 'total': counts['label'] + counts['relabel']}
    return out


def _plan_part_b(scheme_path: Path, config_path: Path, sections_path: Path, run_dir: Path) -> tuple[dict, str]:
    """Deterministic Part B plan (zero model requests, zero journal files)."""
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
        'row': 'MV-63-part-b',
        'model_requests_sent': 0,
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
            'd112_expanded_scheme.py': _sha256_file(Path(__file__)),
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
        'first_requests': first_requests,
    }
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    plan_path = run_dir / 'plan.json'
    plan_sha = _atomic_write_text(plan_path, json.dumps(plan_obj, indent=2, ensure_ascii=False) + '\n', mode=0o600)
    return plan_obj, plan_sha


def freeze(
    moves_dir: Path = DEFAULT_MOVES_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    prereg_path: Path = DEFAULT_PREREG,
    *,
    target_sentences: int = TARGET_SENTENCES,
    views_override: dict | None = None,
    areas_override: dict | None = None,
) -> dict:
    """Freeze MV-63 Part B scheme, config, disjoint sections, plan, and tracked preregistration (0 model requests)."""
    scheme = build_scheme()
    config = check_dual_local_config(build_config())
    selected, slice_meta = select_disjoint_tail_stretches(moves_dir, target_sentences=target_sentences)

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

    scheme_sha = _atomic_write_text(scheme_path, json.dumps(scheme, indent=2, ensure_ascii=False) + '\n', mode=0o600)
    config_sha = _atomic_write_text(config_path, json.dumps(config, indent=2, ensure_ascii=False) + '\n', mode=0o600)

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

    plan_obj, plan_sha = _plan_part_b(scheme_path, config_path, sections_path, run_dir)

    # Verify zero journal files exist (0 model requests)
    if list(run_dir.glob('requests-*.jsonl')):
        raise SystemExit('refused: unexpected journal file found during Part A freeze')

    freeze_obj = {
        'row': 'MV-63-part-b',
        'decision': 'D-112',
        'status': 'LLM-built candidate frozen under D-034 (zero model requests sent)',
        'model_requests_sent': 0,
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
        'first_requests': plan_obj['first_requests'],
    }
    freeze_sha = _atomic_write_text(freeze_path, json.dumps(freeze_obj, indent=2, ensure_ascii=False) + '\n', mode=0o600)

    # Tracked preregistration record: ZERO private corpus text, ZERO doc IDs or titles!
    prereg_obj = {
        'row': 'MV-63',
        'phase': 'Part B preregistration (frozen in Part A under D-034, D-112)',
        'basis': 'LLM-built candidate expanded Stage 1 scheme; not MV-44 operator-edited scheme; zero model requests sent',
        'model_requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'readers': {
            'A': {'model': READER_A_MODEL, 'card': 'c0', 'provider': 'local', 'base_url': None, 'price': None, 'cap_usd': None},
            'B': {'model': READER_B_MODEL, 'card': 'c2', 'provider': 'local', 'base_url': None, 'price': None, 'cap_usd': None},
        },
        'scheme_structure': {
            'roles_count': len(scheme['roles']),
            'role_names': [r['name'] for r in scheme['roles']],
            'marks_count': len(scheme['marks']),
            'mark_names': [m['name'] for m in scheme['marks']],
            'examples_per_role': [len(r['examples']) for r in scheme['roles']],
            'near_misses_per_role': [len(r['near_misses']) for r in scheme['roles']],
            'examples_per_mark': [len(m['examples']) for m in scheme['marks']],
            'near_misses_per_mark': [len(m['near_misses']) for m in scheme['marks']],
            'examples_origin': 'strictly synthetic technical-report sentences (zero private corpus text)',
        },
        'population': plan_obj['population'],
        'slice_exclusions': slice_meta['exclusions'],
        'tail_half_rule': slice_meta['tail_half_rule'],
        'gates': config['gates'],
        'first_requests': plan_obj['first_requests'],
        'sha256': {
            'scheme.json': scheme_sha,
            'config.json': config_sha,
            'sections.jsonl': sections_sha,
            'plan.json': plan_sha,
            'freeze.json': freeze_sha,
        },
        'inputs_freezes_sha256': slice_meta['freezes_sha256'],
        'code_sha256': plan_obj['code_sha256'],
    }
    prereg_sha = _atomic_write_text(prereg_path, json.dumps(prereg_obj, indent=2, ensure_ascii=False) + '\n')

    return {
        'row': 'MV-63-part-a',
        'stage': 'freeze',
        'model_requests_sent': 0,
        'population': plan_obj['population'],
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
    parser = argparse.ArgumentParser(description='MV-63 Part A: freeze strengthened D-112 scheme & Part B plan (0 requests).')
    sub = parser.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('freeze')
    p.add_argument('--moves-dir', type=Path, default=DEFAULT_MOVES_DIR)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument('--prereg', type=Path, default=DEFAULT_PREREG)
    p.add_argument('--target-sentences', type=int, default=TARGET_SENTENCES)
    args = parser.parse_args(argv)
    result = freeze(
        moves_dir=args.moves_dir,
        out_dir=args.out,
        prereg_path=args.prereg,
        target_sentences=args.target_sentences,
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
