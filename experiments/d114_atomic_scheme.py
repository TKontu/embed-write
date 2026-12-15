"""MV-71 (D-114): Atomic roles & marks taxonomy, deterministic MV-67 v3 rollup, freeze & local runner.

Caller: its own command line (unwired in product code by design; Step 1 runs ``freeze`` with zero
model requests and zero fits; Step 2 runs ``label``, ``read``, and ``compare`` on c0/c2 after
independent D-034 review and merge)::

    python -m experiments.d114_atomic_scheme freeze  [--moves-dir DIR] [--out DIR] [--prereg FILE]
    python -m experiments.d114_atomic_scheme label   {A,B} [--out DIR] [--prereg FILE]
    python -m experiments.d114_atomic_scheme read    [--out DIR] [--prereg FILE]
    python -m experiments.d114_atomic_scheme compare [--out DIR] [--mv67-dir DIR] [--prereg FILE]

Controlled local-3090 test of the operator's D-114 atomic-category hypothesis against MV-67 v3:
- Evaluates every MV-67 v3 ``_or_`` role and mark strictly on its own rhetorical and epistemic
  semantics (zero ``_or_`` anywhere in any atomic identifier):
  * Splits jammed two-concept roles into separate unambiguous atomic roles:
    - ``propose_or_recommend`` -> ``recommend`` + ``propose``
    - ``state_limitation_or_caveat`` -> ``state_limitation`` + ``state_caveat``
    - ``define_or_classify`` -> ``define`` + ``classify``
    - ``provide_background_or_context`` -> ``orient_document`` + ``provide_background``
  * Replaces truly synonymous two-word role doublets with one clearer descriptive atomic label:
    - ``compare_or_contrast`` -> ``compare``
    - ``describe_method_or_procedure`` -> ``describe_method``
    - ``report_finding_or_observation`` -> ``report_finding``
    - ``explain_mechanism_or_cause`` -> ``explain_cause``
  * Replaces vague/directionless ``boosted`` with explicit ``epistemic_certainty`` (excluding
    deontic ``must``, quantitative magnitude adverbs, and ``evaluative`` quality judgments), splits
    compound ``scope_or_limitation`` into ``scope_bounded`` + ``flags_limitation``, replaces
    redundant/over-broad ``_or_`` mark suffixes with single atomic labels (``comparative``,
    ``causal``, ``signposting``), and preserves ``hedged``, ``cites_source``, ``quantified``, and
    ``evaluative``.
- Provides a deterministic many-to-one parent rollup map back to MV-67 v3's 8 roles + 9 marks and
  computes atomic kappa, ``outside`` coverage, and rolled-up parent kappa with paired 14-document
  cluster bootstrap 95% CIs of ``MV-71_rolled_up - MV-67_v3`` on the exact same 1,212 sentences.
"""
from __future__ import annotations

import argparse
from collections import Counter
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

import numpy as np

from experiments import card_rule
from experiments import closed_labelling as cl
from experiments import d112_v3_scheme as v3
from experiments import moves_zones as mz
from experiments import zone_reader_local as zrl
from service.network_guard import NetworkGuardError, NetworkPolicy, check_url

REPO = Path(__file__).resolve().parents[1]
MAIN_OUTPUT = Path('/work/embed-write/output')
DEFAULT_OUTPUT = REPO / 'output' if (REPO / 'output' / 'moves' / 'mv67-r313').is_dir() else MAIN_OUTPUT
DEFAULT_MOVES_DIR = DEFAULT_OUTPUT / 'moves'
DEFAULT_MV67_DIR = DEFAULT_MOVES_DIR / 'mv67-r313'
DEFAULT_OUT_DIR = DEFAULT_MOVES_DIR / 'mv71-r313'
DEFAULT_PREREG = REPO / 'experiments' / 'preregistration' / 'd114_atomic_scheme.json'
DEFAULT_ENV_FILE = Path('/work/embed-write/.env')
DEFAULT_GATEWAY_URL = 'http://192.168.0.94:9292'
ALLOWED_REMOTE_HOST = '192.168.0.94'
ALLOWED_GATEWAY_PORT = 9292

READER_A_MODEL = 'c0.qwen3.8-27b-hq'
READER_B_MODEL = 'c2.gemma-26b'
LOCAL_CARD_RE = re.compile(r'^c[02]\.[A-Za-z0-9._-]+$')
SYNTHETIC_DOC_ID = 'synthetic-d114-v1'

PINNED_MV67_HASHES = {
    'scheme.json': '516c97ed6f1c31aa4cdb023a7e0efaa25899ca29aa6649d23848532d3cbfe55b',
    'sections.jsonl': '4123c97cc9c167ff5301155ec5bf79a823b44fc73178e83ca236b7b8846138b2',
    'freeze.json': '7544f63a4fafd0ee9e8636fc44dd48c80288fc083c31b56d098af6e1da3faa9a',
    'run/report.json': '916646d7c8d0ec4606b1fae9c6fb464ecf5a246b0b3557ba9bec8c8329081000',
    'run/table.jsonl': 'dea9631c5559f90007ca6459fe2bd221c0a0c732cb944ddd081586ea47ce1023',
}

MV67_AUDITED_BASELINE = {
    'overall_role_kappa': 0.6126,
    'overall_role_kappa_ci_95': [0.5416, 0.6803],
    'outside_mean_share': 0.0381,
    'outside_mean_ci_95': [0.0183, 0.0687],
    'both_assigned_share': 0.9494,
    'roles_passing_kappa': 6,
    'roles_total': 8,
    'marks_passing_kappa': 7,
    'marks_total': 9,
    'mean_mark_kappa': 0.6645,
    'per_role_kappa': {
        'propose_or_recommend': 0.7439,
        'state_limitation_or_caveat': 0.6178,
        'compare_or_contrast': 0.6710,
        'define_or_classify': 0.5401,
        'describe_method_or_procedure': 0.6523,
        'report_finding_or_observation': 0.6450,
        'explain_mechanism_or_cause': 0.6412,
        'provide_background_or_context': 0.5089,
    },
    'per_mark_kappa': {
        'hedged': 0.7514,
        'boosted': 0.5803,
        'cites_source': 0.6936,
        'quantified': 0.8008,
        'evaluative': 0.6255,
        'comparative_or_contrastive': 0.6312,
        'scope_or_limitation': 0.3981,
        'causal_or_explanatory': 0.7222,
        'signposting_or_metadiscourse': 0.7776,
    },
}

MAX_HTTP_RETRIES = 3
MAX_PARSE_ATTEMPTS = 3

SPLIT_CHILD_ROLES = (
    'recommend',
    'propose',
    'state_limitation',
    'state_caveat',
    'define',
    'classify',
    'orient_document',
    'provide_background',
)

PRESCRIPTION_VS_PROPOSAL_RULE = (
    'Prescription vs Proposal Rule (CRITICAL — separates roles 1 and 2):\n'
    '(a) Concrete normative guidance -> recommend: Any sentence prescribing, advising, or urging '
    'a concrete operational action, policy, engineering choice, or practice that actors should '
    'adopt ("operators should", "we recommend", "ought to") belongs to recommend.\n'
    '(b) Exploratory conjecture or candidate idea -> propose: Any sentence putting forward a '
    'hypothesis, theoretical model, candidate design/architecture, or open direction for future '
    'investigation/testing without issuing a prescriptive action mandate belongs to propose.'
)

LIMITATION_AND_DEFECT_FIRST_RULE = (
    'Limitation & Defect-First Rule (CRITICAL — separates roles 3 and 4, and takes priority over roles 8-12):\n'
    '(a) Internal defect, gap, or failure -> state_limitation: Any sentence stating a methodological '
    'weakness, missing or corrupted data, unmeasured confounder, measurement error source, or '
    'model/system failure or breakdown MUST be labelled state_limitation (even if it mentions a '
    'cause or states a resulting inability to generalize).\n'
    '(b) Pure applicability boundary or proviso -> state_caveat: Any sentence stating an applicability '
    'domain boundary, valid parameter regime, explicit scope exclusion, or interpretive caution '
    'where NO internal defect, missing data, or failure is asserted belongs to state_caveat.'
)

INTENSION_VS_TAXONOMY_RULE = (
    'Intension vs Taxonomy Rule (CRITICAL — separates roles 6, 7, and 10):\n'
    '(a) Single-term intensional meaning -> define: Specifies what one technical term, symbol, '
    'variable, or metric means or how it is mathematically defined ("is defined as", "denotes", '
    '"refers to").\n'
    '(b) Extensional set partitioning -> classify: Divides a domain into discrete named types, '
    'categories, or tiers, or assigns items to a taxonomic class ("falls into three classes", '
    '"is classified as Type II"). Neither define nor classify asserts a causal mechanism.'
)

OWN_WORK_VS_ORIENTATION_AND_BACKGROUND_RULE = (
    'Own-Work vs Internal-Orientation & External-Background Rule (CRITICAL — separates roles 8-12):\n'
    '(a) Own investigative execution -> describe_method: How THIS study or audit collected data, '
    'configured apparatus, selected samples, filtered records, or fitted models.\n'
    '(b) Own empirical results -> report_finding: What THIS study or audit measured, observed, '
    'inspected, counted, or recorded about the investigated case (including baseline case measurements).\n'
    '(c) Generative causal/mechanistic link -> explain_cause: Why or how factor/process X produces, '
    'drives, or governs outcome/behavior Y.\n'
    '(d) Internal text roadmap -> orient_document: Purely navigates or frames THIS document\'s own '
    'sections, tables, figures, or overarching topic without reporting a method step, finding, '
    'mechanism, or limitation.\n'
    '(e) External prior/world knowledge -> provide_background: Strictly external prior literature, '
    'standing regulations/standards, historical setting, or general domain facts established '
    'OUTSIDE the present investigation.'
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

PREREGISTERED_VERDICT_SPEC = {
    'preconditions': {
        'min_answered_role_share': 0.95,
        'min_n_both_roles_on_1212': 1152,
        'min_relabel_micro_share': 0.85,
        'exact_mv67_sections_sha256': PINNED_MV67_HASHES['sections.jsonl'],
    },
    'supports_atomic_hypothesis': {
        'description': (
            'All four conditions V1..V4 hold simultaneously: (V1) outside mean share <= 0.0581 '
            '(within +2.00 pp of MV-67 0.0381) and both readers <= 0.25; (V2) rolled-up overall '
            'parent role kappa >= 0.6326 (+0.0200 over MV-67 0.6126) OR (rolled-up overall parent '
            'role kappa >= 0.6126 AND rolled-up parent roles passing >= 0.60 increases from 6/8 to '
            '>= 7/8); (V3) 12-role atomic overall multi-class kappa >= 0.6000 AND >= 9/12 atomic '
            'roles achieve kappa >= 0.60; (V4) rolled-up parent marks passing >= 0.60 increases '
            'from 7/9 to >= 8/9 OR (rolled-up mean mark kappa improves by >= +0.0200 with >= 7/9 '
            'parent marks >= 0.60 and >= 8/10 atomic marks >= 0.60).'
        ),
        'max_outside_mean_share': 0.0581,
        'max_reader_outside_share': 0.25,
        'min_rolled_up_role_kappa_gain_alone': 0.0200,
        'min_rolled_up_roles_passing_if_nonnegative_gain': 7,
        'min_atomic_overall_role_kappa': 0.6000,
        'min_atomic_roles_passing_060': 9,
        'min_rolled_up_marks_passing_060': 8,
        'alt_min_rolled_up_mean_mark_kappa_gain': 0.0200,
        'alt_min_atomic_marks_passing_060': 8,
    },
    'does_not_support_atomic_hypothesis': {
        'description': (
            'Triggered if ANY failure condition F1..F4 holds (given valid run): (F1) rolled-up '
            'overall parent role kappa drops by > 0.0100 below MV-67 (< 0.6026) AND rolled-up '
            'parent roles passing >= 0.60 is <= 6/8; OR (F2) 12-role atomic overall multi-class '
            'kappa < 0.5500 OR fewer than 4/8 split child roles achieve kappa >= 0.5500; OR '
            '(F3) outside mean share increases by > +0.0500 (> 0.0881); OR (F4) neither rolled-up '
            'overall role kappa, nor rolled-up parent roles passing 0.60, nor rolled-up parent '
            'marks passing 0.60, nor atomic overall role kappa improves over MV-67 v3.'
        ),
        'max_rolled_up_role_kappa_drop': -0.0100,
        'min_atomic_overall_role_kappa_floor': 0.5500,
        'min_split_child_roles_at_055': 4,
        'max_outside_mean_share_increase': 0.0500,
    },
    'mixed_or_trade_off': {
        'description': (
            'All remaining valid runs where neither supports_atomic_hypothesis nor '
            'does_not_support_atomic_hypothesis triggers (e.g., rolled-up parent kappa or marks '
            'improve materially while 12-role atomic kappa lands in [0.5500, 0.6000), or roles '
            'advance while marks trade off).'
        ),
    },
}


def _ex(text: str, section: str) -> dict:
    return {'text': text, 'doc': SYNTHETIC_DOC_ID, 'section': section}


def _nm(text: str, why_not: str) -> dict:
    return {'text': text, 'why_not': why_not}


def build_semantic_audit() -> dict:
    """Return explicit D-114 semantic audit of all 8 MV-67 v3 roles and all 9 MV-67 v3 marks."""
    roles_audit = [
        {
            'mv67_name': 'propose_or_recommend',
            'mv67_kappa': 0.7439,
            'mv67_mean_share': 0.0439,
            'decision': 'split',
            'atomic_targets': ['recommend', 'propose'],
            'rationale': (
                'Not synonyms: recommending prescribes or urges a concrete operational action, '
                'policy, or engineering decision (deontic speech act), whereas proposing puts '
                'forward an exploratory hypothesis, conceptual model, candidate design, or future '
                'test idea without issuing an action mandate (epistemic/exploratory speech act). '
                'In MV-67, Reader A missed 22 of Reader B\'s positives largely on non-prescriptive '
                'proposals routed into background.'
            ),
        },
        {
            'mv67_name': 'state_limitation_or_caveat',
            'mv67_kappa': 0.6178,
            'mv67_mean_share': 0.0622,
            'decision': 'split',
            'atomic_targets': ['state_limitation', 'state_caveat'],
            'rationale': (
                'Not synonyms: a limitation asserts an internal defect, methodological shortcoming, '
                'missing/corrupted data, error source, or model/system breakdown, whereas a caveat '
                'states a cautionary applicability boundary, valid parameter regime, or explicit '
                'scope exclusion on an otherwise sound estimate or model. Disambiguated by the '
                'Defect-First Rule (any asserted flaw, gap, or breakdown routes to state_limitation).'
            ),
        },
        {
            'mv67_name': 'compare_or_contrast',
            'mv67_kappa': 0.6710,
            'mv67_mean_share': 0.0518,
            'decision': 'single_synonym',
            'atomic_targets': ['compare'],
            'rationale': (
                'Idiomatic English doublet for one single relational concept: juxtaposing two or '
                'more explicitly named comparators (entities, cohorts, baselines, or prior claims) '
                'on a shared dimension to evaluate relative magnitude, agreement, or divergence. '
                'Quantitative comparatives ("18% shorter than") simultaneously compare and '
                'differentiate, so splitting similarity vs difference would cut across one operation.'
            ),
        },
        {
            'mv67_name': 'define_or_classify',
            'mv67_kappa': 0.5401,
            'mv67_mean_share': 0.0518,
            'decision': 'split',
            'atomic_targets': ['define', 'classify'],
            'rationale': (
                'Mandatory D-114 split of two distinct logical operations that failed kappa >= 0.60 '
                'in MV-67 (0.5401): define specifies the intensional meaning, equivalence, or '
                'formula of a single term, symbol, or metric (X := Y), whereas classify partitions '
                'an extensional domain into discrete named types/tiers or assigns items to a '
                'taxonomic class.'
            ),
        },
        {
            'mv67_name': 'describe_method_or_procedure',
            'mv67_kappa': 0.6523,
            'mv67_mean_share': 0.0676,
            'decision': 'single_synonym',
            'atomic_targets': ['describe_method'],
            'rationale': (
                'True synonyms across computational/analytical ("method") and experimental/field '
                '("procedure") registers for one single rhetorical move: describing concrete '
                'investigative actions carried out to collect, process, configure, or analyze '
                'study evidence.'
            ),
        },
        {
            'mv67_name': 'report_finding_or_observation',
            'mv67_kappa': 0.6450,
            'mv67_mean_share': 0.3213,
            'decision': 'single_synonym',
            'atomic_targets': ['report_finding'],
            'rationale': (
                'True synonyms for one single empirical move: reporting measurements, counts, '
                'statistical outcomes, or recorded case states obtained in the present study or '
                'audit. Also removes MV-67\'s stray "(or cited empirical work)" parenthetical so '
                'external prior-literature findings stay cleanly in provide_background.'
            ),
        },
        {
            'mv67_name': 'explain_mechanism_or_cause',
            'mv67_kappa': 0.6412,
            'mv67_mean_share': 0.1223,
            'decision': 'single_synonym',
            'atomic_targets': ['explain_cause'],
            'rationale': (
                'Single generative-explanation concept: asserting why or how factor/process X '
                'produces, drives, or governs outcome/behavior Y. In single-sentence technical '
                'prose, mechanistic explanations are causal chains ("drop occurs because gas '
                'nucleates into bubbles"), making explain_cause one unified epistemic move.'
            ),
        },
        {
            'mv67_name': 'provide_background_or_context',
            'mv67_kappa': 0.5089,
            'mv67_mean_share': 0.2409,
            'decision': 'split',
            'atomic_targets': ['orient_document', 'provide_background'],
            'rationale': (
                'Lowest-agreement role in MV-67 (0.5089, A=31.43% vs B=16.75%) because MV-67 jammed '
                'internal document signposting/topic framing ("In this section, we review...") '
                'together with external domain/regulatory/prior-literature background under a vague '
                '"_or_context" catch-all. Splitting internal text navigation (orient_document) from '
                'external world/literature knowledge (provide_background) eliminates the sponge.'
            ),
        },
    ]

    marks_audit = [
        {
            'mv67_name': 'hedged',
            'mv67_kappa': 0.7514,
            'mv67_mean_share': 0.1017,
            'decision': 'preserve_atomic',
            'atomic_targets': ['hedged'],
            'rationale': (
                'Already a single, clear atomic epistemic mark (explicit lexical uncertainty, '
                'tentativeness, or possibility softening truth commitment; kappa 0.7514 in MV-67).'
            ),
        },
        {
            'mv67_name': 'boosted',
            'mv67_kappa': 0.5803,
            'mv67_mean_share': 0.0212,
            'decision': 'replace_vague',
            'atomic_targets': ['epistemic_certainty'],
            'rationale': (
                'Mandatory D-114 replacement: "boosted" is vague and directionless (failing to '
                'specify truth-certainty vs magnitude vs praise vs obligation) and MV-67\'s cue '
                'list included bare "must", leaking deontic obligation into epistemic conviction '
                '(kappa 0.5803 < 0.60). Replaced by epistemic_certainty with strict exclusions '
                'against deontic "must", magnitude adverbs, evaluative quality, and hedged claims.'
            ),
        },
        {
            'mv67_name': 'cites_source',
            'mv67_kappa': 0.6936,
            'mv67_mean_share': 0.1341,
            'decision': 'preserve_atomic',
            'atomic_targets': ['cites_source'],
            'rationale': (
                'Already a single, self-describing atomic mark (explicit external source citation '
                'or named attribution; kappa 0.6936 in MV-67).'
            ),
        },
        {
            'mv67_name': 'quantified',
            'mv67_kappa': 0.8008,
            'mv67_mean_share': 0.1597,
            'decision': 'preserve_atomic',
            'atomic_targets': ['quantified'],
            'rationale': (
                'Already a single, unambiguous atomic mark (substantive numeric measurement, count, '
                'ratio, percentage, or statistical figure; highest MV-67 kappa at 0.8008).'
            ),
        },
        {
            'mv67_name': 'evaluative',
            'mv67_kappa': 0.6255,
            'mv67_mean_share': 0.2105,
            'decision': 'preserve_atomic',
            'atomic_targets': ['evaluative'],
            'rationale': (
                'Already a single atomic concept (normative value, quality, adequacy, or importance '
                'judgment; kappa 0.6255), strengthened with explicit Positive-Threshold Calibration '
                'to curb neutral technical-adjective over-flagging.'
            ),
        },
        {
            'mv67_name': 'comparative_or_contrastive',
            'mv67_kappa': 0.6312,
            'mv67_mean_share': 0.0743,
            'decision': 'single_synonym',
            'atomic_targets': ['comparative'],
            'rationale': (
                'Two-word grammatical doublet for one single discourse feature: explicit comparison '
                'or contrast juxtaposing at least two named entities, conditions, periods, or '
                'baselines on a shared dimension.'
            ),
        },
        {
            'mv67_name': 'scope_or_limitation',
            'mv67_kappa': 0.3981,
            'mv67_mean_share': 0.0224,
            'decision': 'split',
            'atomic_targets': ['scope_bounded', 'flags_limitation'],
            'rationale': (
                'Worst-performing mark in MV-67 (kappa 0.3981, A=3.49% vs B=0.99%) because two '
                'distinct concepts were jammed together while the calibration cue list only named '
                'scope phrases: scope_bounded marks domain/regime applicability boundaries or '
                'exclusions ("only applies to", "within Re < 2,000", "excluding"), whereas '
                'flags_limitation marks methodological flaws, missing data, error sources, or '
                'system/model breakdowns ("lacks a control group", "breaks down above 400 K"). '
                'As independent binary marks, sentences containing both simply mark both yes and '
                'roll up cleanly via logical OR.'
            ),
        },
        {
            'mv67_name': 'causal_or_explanatory',
            'mv67_kappa': 0.7222,
            'mv67_mean_share': 0.2214,
            'decision': 'single_synonym',
            'atomic_targets': ['causal'],
            'rationale': (
                'Single semantic relation (explicit cause-effect, mechanism, or reason-consequence '
                'link; kappa 0.7222 in MV-67); dropping "_or_explanatory" prevents drift toward '
                'non-causal definitions or restatements.'
            ),
        },
        {
            'mv67_name': 'signposting_or_metadiscourse',
            'mv67_kappa': 0.7776,
            'mv67_mean_share': 0.0701,
            'decision': 'single_synonym',
            'atomic_targets': ['signposting'],
            'rationale': (
                'MV-67\'s operational definition strictly targeted internal document signposting '
                '(references to sections, tables, figures, equations, or roadmap progression; '
                'kappa 0.7776), whereas "metadiscourse" in linguistics is a broad super-category '
                'that overlaps hedges, boosters, and attitude markers. Renamed to signposting.'
            ),
        },
    ]
    return {'roles': roles_audit, 'marks': marks_audit}


def build_atomic_scheme() -> dict:
    """Build the D-114 atomic Stage 1 scheme (12 atomic roles + 10 atomic marks, zero ``_or_``).

    All worked examples (including ``singular_example`` for D-113 reporting) and near-misses are
    100% synthetic/invented technical sentences with zero private corpus text.
    """
    roles = [
        # 1. recommend (split 1/2 from propose_or_recommend)
        {
            'name': 'recommend',
            'parent_mv67': 'propose_or_recommend',
            'definition': (
                'Prescribes, advises, or urges a concrete operational action, policy, engineering '
                'choice, or practice that practitioners, operators, or decision-makers should adopt.'
            ),
            'test': (
                'Does the sentence explicitly prescribe, advise, or urge a concrete action, '
                'operational policy, or engineering choice that actors should adopt ("should", '
                '"ought to", "we recommend", "is advised")?'
            ),
            'contrastive_boundaries': [
                {
                    'against': 'propose',
                    'rule': (
                        'Choose recommend ONLY for prescriptive guidance urging a concrete action '
                        'or adoption decision ("operators should", "we recommend adopting"); '
                        'choose propose for putting forward a hypothesis, conceptual model, '
                        'candidate design, or exploratory future-research idea.'
                    ),
                },
                {
                    'against': 'state_limitation',
                    'rule': (
                        'Choose recommend only when a concrete remedial action is prescribed; '
                        'diagnosing a flaw or failure without prescribing action is state_limitation.'
                    ),
                },
                {
                    'against': 'provide_background',
                    'rule': (
                        'A recommendation issued by this study/report is recommend; reporting an '
                        'existing external statutory mandate ("Under the 2019 act, utilities must...") '
                        'is provide_background.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'Substation crews should recalibrate optical current transducers every six months to prevent zero-point offset.',
                    'syn-d114-r01-1',
                ),
                _ex(
                    'We recommend installing dual check valves on chemical dosing lines exceeding 4 bar working pressure.',
                    'syn-d114-r01-2',
                ),
                _ex(
                    'Procurement guidelines ought to require independent thermal-cycling certificates before qualifying new inverter vendors.',
                    'syn-d114-r01-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'We hypothesize that micro-cavitation along the impeller trailing edge initiates the 120 Hz vibration band.',
                    'Puts forward an explanatory hypothesis rather than prescribing an action -> propose.',
                ),
                _nm(
                    'Zero-point offset remains an uncompensated source of drift after six months of continuous operation.',
                    'Diagnoses an instrument weakness without advising an action -> state_limitation.',
                ),
            ],
        },
        # 2. propose (split 2/2 from propose_or_recommend)
        {
            'name': 'propose',
            'parent_mv67': 'propose_or_recommend',
            'definition': (
                'Puts forward a hypothesis, theoretical conjecture, candidate system design or '
                'conceptual framework, or open direction for future investigation without issuing '
                'a prescriptive operational mandate.'
            ),
            'test': (
                'Does the sentence put forward a hypothesis, conjecture, candidate architecture/'
                'design, or exploratory idea for consideration or future testing — without '
                'prescribing an operational action mandate?'
            ),
            'contrastive_boundaries': [
                {
                    'against': 'recommend',
                    'rule': (
                        'Choose propose when offering a hypothesis, candidate design concept, or '
                        'open research question to explore or test; choose recommend when advising '
                        'or urging a concrete practical action or policy choice.'
                    ),
                },
                {
                    'against': 'explain_cause',
                    'rule': (
                        'Choose propose when explicitly framing an untested conjecture, candidate '
                        'architecture, or future research direction ("we hypothesize", "we propose '
                        'a candidate layout", "future trials could test whether"); choose '
                        'explain_cause when asserting how or why an observed/established mechanism operates.'
                    ),
                },
                {
                    'against': 'describe_method',
                    'rule': (
                        'Choose propose for a candidate design or future experiment being put '
                        'forward; choose describe_method for procedures actually executed in this study.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'We hypothesize that cyclic pore-pressure buildup within the clay seam triggers the delayed slope creep.',
                    'syn-d114-r02-1',
                ),
                _ex(
                    'To decouple metadata lookups from bulk storage writes, we propose a two-ring speculative index layout.',
                    'syn-d114-r02-2',
                ),
                _ex(
                    'Future field campaigns could investigate whether winter ice cover alters dissolved-methane residence time.',
                    'syn-d114-r02-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Maintenance teams should replace single-ring seals with Viton gaskets during scheduled overhauls.',
                    'Prescribes a concrete operational action -> recommend.',
                ),
                _nm(
                    'We executed three field campaigns across ice-free summer reservoirs using automated gas traps.',
                    'Describes investigative steps actually carried out -> describe_method.',
                ),
            ],
        },
        # 3. state_limitation (split 1/2 from state_limitation_or_caveat)
        {
            'name': 'state_limitation',
            'parent_mv67': 'state_limitation_or_caveat',
            'definition': (
                'States an internal methodological weakness, missing or corrupted data, unmeasured '
                'confounder, measurement error source, or model/system failure or breakdown.'
            ),
            'test': (
                'DEFECT-FIRST TEST: Does the sentence state a methodological flaw, missing or '
                'corrupted data, unmeasured confounder, instrument error source, or model/system '
                'failure or breakdown (even if it also mentions a cause or resulting inability to generalize)?'
            ),
            'contrastive_boundaries': [
                {
                    'against': 'state_caveat',
                    'rule': (
                        'DEFECT-FIRST RULE: Choose state_limitation whenever an internal defect, '
                        'data omission/corruption, methodological weakness, or model breakdown is '
                        'asserted; choose state_caveat ONLY when no defect or failure is asserted '
                        'and the sentence bounds the intended applicability domain or excludes out-of-scope items.'
                    ),
                },
                {
                    'against': 'explain_cause',
                    'rule': (
                        'When a sentence explains why a model breaks down, fails to converge, or '
                        'suffers from missing data, its primary rhetorical function is flagging a '
                        'limitation -> state_limitation, NOT explain_cause.'
                    ),
                },
                {
                    'against': 'report_finding',
                    'rule': (
                        'Choose state_limitation when the primary point is a study/model weakness, '
                        'data gap, or breakdown restricting reliability; choose report_finding for '
                        'valid empirical measurements of the investigated subject.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'A primary limitation of this cohort audit is the absence of baseline spirometry prior to occupational exposure.',
                    'syn-d114-r03-1',
                ),
                _ex(
                    'The linearized stiffness matrix diverges above 420 K because plastic yielding invalidates the small-strain assumption.',
                    'syn-d114-r03-2',
                ),
                _ex(
                    'Because telemetry packets from three alpine gauges were lost during ice storms, peak winter discharge could not be reconstructed.',
                    'syn-d114-r03-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'All lifecycle cost figures in this study cover direct capital equipment only and exclude municipal land-lease taxes.',
                    'No defect or breakdown; states an intentional scope exclusion proviso -> state_caveat.',
                ),
                _nm(
                    'We excluded calibration warm-up intervals shorter than ten minutes prior to fitting the regression.',
                    'Routine procedural filtering step without flagging a weakness -> describe_method.',
                ),
            ],
        },
        # 4. state_caveat (split 2/2 from state_limitation_or_caveat)
        {
            'name': 'state_caveat',
            'parent_mv67': 'state_limitation_or_caveat',
            'definition': (
                'States a cautionary applicability boundary, valid parameter regime, explicit '
                'scope exclusion, or interpretive proviso restricting where or how an otherwise '
                'valid claim, estimate, or model holds.'
            ),
            'test': (
                'Without asserting an internal flaw, missing-data failure, or breakdown, does the '
                'sentence state an explicit applicability boundary, valid regime, scope exclusion, '
                'or caution against extrapolating a claim, estimate, or model outside its domain?'
            ),
            'contrastive_boundaries': [
                {
                    'against': 'state_limitation',
                    'rule': (
                        'Choose state_caveat ONLY for pure applicability boundaries, valid regimes, '
                        'scope exclusions, or interpretive cautions where nothing is broken or '
                        'defective; if missing data, methodological weakness, or system failure is '
                        'named, choose state_limitation.'
                    ),
                },
                {
                    'against': 'describe_method',
                    'rule': (
                        'Choose state_caveat when bounding where a published claim, correlation, or '
                        'cost estimate is valid ("this correlation holds only for Re < 2,000"); '
                        'choose describe_method when reporting test conditions used during data collection.'
                    ),
                },
                {
                    'against': 'provide_background',
                    'rule': (
                        'A proviso restricting the scope or interpretation of this study\'s claims '
                        'or models belongs to state_caveat, NEVER provide_background.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'This empirical Nusselt correlation holds strictly within laminar duct regimes below a Reynolds number of 2,100.',
                    'syn-d114-r04-1',
                ),
                _ex(
                    'Reported abatement unit costs exclude grid-interconnection tariffs and post-closure site monitoring.',
                    'syn-d114-r04-2',
                ),
                _ex(
                    'Caution is warranted when extrapolating these temperate-forest carbon fluxes to semi-arid shrublands.',
                    'syn-d114-r04-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Unblinded outcome scoring during phase two introduced potential observer bias into symptom ratings.',
                    'Asserts a methodological weakness/bias -> state_limitation.',
                ),
                _nm(
                    'Specimens were conditioned at 23 C and 50% relative humidity for 48 hours before tensile loading.',
                    'Reports experimental setup parameters rather than a claim-validity caveat -> describe_method.',
                ),
            ],
        },
        # 5. compare (single descriptive replacement for compare_or_contrast)
        {
            'name': 'compare',
            'parent_mv67': 'compare_or_contrast',
            'definition': (
                'Places two or more explicitly named entities, cohorts, conditions, baselines, or '
                'prior claims side by side to evaluate their relative magnitude, agreement, or divergence.'
            ),
            'test': (
                'Is the primary purpose of the sentence to juxtapose two or more explicitly named '
                'entities, conditions, time periods, baselines, or prior claims in similarity, '
                'relative rank, or contradiction?'
            ),
            'contrastive_boundaries': [
                {
                    'against': 'report_finding',
                    'rule': (
                        'Choose compare when the main assertion evaluates two or more named '
                        'comparators relative to one another; choose report_finding for a '
                        'standalone measurement or single-group trend without a second named comparator.'
                    ),
                },
                {
                    'against': 'state_limitation',
                    'rule': (
                        'Choose compare when contrasting current evidence against an alternative '
                        'method or prior claim; choose state_limitation when diagnosing an internal '
                        'breakdown or data gap without a side-by-side comparator.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'Median packet jitter under the token-bucket scheduler was 34% lower than under round-robin queuing.',
                    'syn-d114-r05-1',
                ),
                _ex(
                    'Unlike dry-milled alumina powders, spray-granulated feedstocks maintained uniform die fill across high-speed presses.',
                    'syn-d114-r05-2',
                ),
                _ex(
                    'Contrary to earlier dispersion models predicting rapid plume dilution, our lidar transects match near-field tracer peaks.',
                    'syn-d114-r05-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Median packet jitter stabilized at 1.8 ms across the twelve-hour soak test.',
                    'Standalone single-condition measurement with no comparator -> report_finding.',
                ),
                _nm(
                    'Packet logs lacked nanosecond hardware timestamps, preventing sub-microsecond latency decomposition.',
                    'States a measurement limitation rather than comparing two systems -> state_limitation.',
                ),
            ],
        },
        # 6. define (split 1/2 from define_or_classify)
        {
            'name': 'define',
            'parent_mv67': 'define_or_classify',
            'definition': (
                'Formally specifies the intensional meaning, equivalence, or mathematical/'
                'operational formula of a single technical term, symbol, variable, or metric.'
            ),
            'test': (
                'Does the sentence formally specify what one technical term, symbol, variable, or '
                'metric means or how its value is defined ("is defined as", "denotes", "refers to", '
                '"equals the ratio of") without asserting a causal mechanism?'
            ),
            'contrastive_boundaries': [
                {
                    'against': 'classify',
                    'rule': (
                        'STRICT SPLIT BOUNDARY: Choose define ONLY when stating the meaning, '
                        'equivalence, or formula of a single term, variable, or metric; choose '
                        'classify when partitioning a set into discrete named types/categories or '
                        'assigning items to a taxonomic tier.'
                    ),
                },
                {
                    'against': 'explain_cause',
                    'rule': (
                        'Choose define for meaning or formula equivalence ("thermal resistance is '
                        'defined as delta-T / q"); choose explain_cause whenever stating how or '
                        'why one physical or system factor alters another.'
                    ),
                },
                {
                    'against': 'describe_method',
                    'rule': (
                        'Choose define when stating what a metric or term means; choose '
                        'describe_method when recounting data-collection or experimental steps.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'Specific hydraulic capacity is defined as steady volumetric discharge divided by static drawdown head.',
                    'syn-d114-r06-1',
                ),
                _ex(
                    'Throughout this specification, "quiescent current" denotes total supply draw when all output drivers are disabled.',
                    'syn-d114-r06-2',
                ),
                _ex(
                    'Here the normalized residual R_k represents the absolute deviation from the reference curve scaled by sensor span.',
                    'syn-d114-r06-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Aquifer formations in the basin are grouped into three permeability classes: karstic, fractured-rock, and porous-alluvial.',
                    'Partitions formations into named taxonomic classes rather than defining one term -> classify.',
                ),
                _nm(
                    'Higher drawdown head increases inflow velocity by steepening the radial pore-pressure gradient.',
                    'Asserts a physical causal mechanism rather than a formal term definition -> explain_cause.',
                ),
            ],
        },
        # 7. classify (split 2/2 from define_or_classify)
        {
            'name': 'classify',
            'parent_mv67': 'define_or_classify',
            'definition': (
                'Partitions a domain or phenomenon into discrete named categories, types, or '
                'taxonomic tiers, or assigns entities to an explicit named class.'
            ),
            'test': (
                'Does the sentence divide a domain into discrete named categories, types, or tiers, '
                'or explicitly assign items/regimes to a taxonomic class ("falls into three types", '
                '"are classified into", "belongs to Class B")?'
            ),
            'contrastive_boundaries': [
                {
                    'against': 'define',
                    'rule': (
                        'STRICT SPLIT BOUNDARY: Choose classify when enumerating discrete taxonomic '
                        'categories/tiers or assigning category membership; choose define when '
                        'specifying the meaning or formula of a single term or metric.'
                    ),
                },
                {
                    'against': 'report_finding',
                    'rule': (
                        'Choose classify for stating taxonomic structure or formal category '
                        'membership rules; choose report_finding when reporting empirical counts '
                        'or measured proportions observed in the study sample ("42% of failures were transient").'
                    ),
                },
                {
                    'against': 'explain_cause',
                    'rule': (
                        'Choose classify for taxonomic grouping without causal generation; choose '
                        'explain_cause when explaining why or how a factor produces an effect.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'Grid voltage disturbances are categorized into three duration tiers: sub-cycle transients, short sags, and sustained outages.',
                    'syn-d114-r07-1',
                ),
                _ex(
                    'Under the international dam-safety taxonomy, embankments impounding over fifty million cubic meters belong to Consequence Class III.',
                    'syn-d114-r07-2',
                ),
                _ex(
                    'We group industrial heat-recovery exchangers into recuperative, regenerative, and direct-contact architectures.',
                    'syn-d114-r07-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Voltage sag depth denotes the difference between nominal RMS supply and minimum single-cycle RMS amplitude.',
                    'Defines the meaning of a single metric rather than partitioning classes -> define.',
                ),
                _nm(
                    'Field loggers recorded 38 short sags and 4 sustained outages across the twelve monitored feeders.',
                    'Reports empirical counts observed during monitoring -> report_finding.',
                ),
            ],
        },
        # 8. describe_method (single descriptive replacement for describe_method_or_procedure)
        {
            'name': 'describe_method',
            'parent_mv67': 'describe_method_or_procedure',
            'definition': (
                'Describes concrete investigative actions, experimental setup, apparatus '
                'configuration, sampling, filtering, modeling, or analytical steps carried out in '
                'this study or audit.'
            ),
            'test': (
                'Does the sentence describe how THIS study or audit collected data, configured '
                'instruments, selected or filtered samples, ran experiments, or fitted analytical '
                'models?'
            ),
            'contrastive_boundaries': [
                {
                    'against': 'report_finding',
                    'rule': (
                        'Choose describe_method for investigative setup and actions performed; '
                        'choose report_finding for empirical measurements or outcomes obtained.'
                    ),
                },
                {
                    'against': 'provide_background',
                    'rule': (
                        'OWN-WORK RULE: Any sentence describing how THIS study/audit gathered or '
                        'analyzed its evidence belongs to describe_method, NEVER provide_background.'
                    ),
                },
                {
                    'against': 'orient_document',
                    'rule': (
                        'Choose describe_method for concrete investigative operations ("we sampled '
                        'twelve wells"); choose orient_document for structural text navigation '
                        '("Section 3 describes the sampling protocol").'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'Core plugs were vacuum-saturated in synthetic brine for 36 hours prior to acoustic velocity measurement.',
                    'syn-d114-r08-1',
                ),
                _ex(
                    'We fitted a hierarchical Poisson regression with feeder-level random intercepts using five-fold cross-validation.',
                    'syn-d114-r08-2',
                ),
                _ex(
                    'Auditors verified every dispatch ticket from Q1 through Q4 against automated breaker-trip timestamps.',
                    'syn-d114-r08-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Compressional wave velocity increased by 210 m/s after brine saturation.',
                    'Reports an observed empirical outcome rather than the procedure -> report_finding.',
                ),
                _nm(
                    'Section 2 summarizes the acoustic test rig before Section 3 presents the regression results.',
                    'Navigates document sections without stating a concrete method step -> orient_document.',
                ),
            ],
        },
        # 9. report_finding (single descriptive replacement for report_finding_or_observation)
        {
            'name': 'report_finding',
            'parent_mv67': 'report_finding_or_observation',
            'definition': (
                'Reports what THIS study, report, or audit measured, observed, inspected, counted, '
                'or estimated empirically — including recorded baseline states and descriptive '
                'statistics of the investigated case.'
            ),
            'test': (
                'Does the sentence report empirical measurements, observed outcomes, inspection '
                'counts, statistical estimates, or recorded case facts from THIS study or audit '
                '(without an explicit two-entity comparison or causal mechanism as its main point)?'
            ),
            'contrastive_boundaries': [
                {
                    'against': 'provide_background',
                    'rule': (
                        'OWN-WORK RULE: What THIS study/audit measured, inspected, or recorded '
                        'about the investigated case belongs to report_finding (even baseline case '
                        'counts); external prior-literature findings and standing general facts '
                        'outside this investigation belong to provide_background.'
                    ),
                },
                {
                    'against': 'explain_cause',
                    'rule': (
                        'CAUSAL-LINK RULE: Choose report_finding when stating *what* was observed '
                        'or measured without an explicit causal/mechanistic generation link; '
                        'choose explain_cause ONLY when stating *why* or *how* X produces/drives Y.'
                    ),
                },
                {
                    'against': 'compare',
                    'rule': (
                        'Choose report_finding for single-group measurements or overall sample '
                        'patterns; choose compare when juxtaposing two or more named comparators.'
                    ),
                },
                {
                    'against': 'describe_method',
                    'rule': (
                        'Choose report_finding for empirical outputs and observed states; choose '
                        'describe_method for investigative setup and protocol steps.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'Across all 36 instrumented spans, peak mid-span deflection reached 14.8 mm under full axle load.',
                    'syn-d114-r09-1',
                ),
                _ex(
                    'Visual borescope inspection identified hairline pitting on four of the eighteen high-pressure stages.',
                    'syn-d114-r09-2',
                ),
                _ex(
                    'Only 19% of audited municipal water plants maintained automated chlorine residual telemetry in 2024.',
                    'syn-d114-r09-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Pitting concentrates near the shroud fillet because local steam condensation accelerates chloride attack.',
                    'States an explicit causal mechanism explaining why pitting occurs -> explain_cause.',
                ),
                _nm(
                    'European drinking-water directives mandate continuous residual monitoring at distribution entry points.',
                    'States an external standing regulation outside this audit -> provide_background.',
                ),
            ],
        },
        # 10. explain_cause (single descriptive replacement for explain_mechanism_or_cause)
        {
            'name': 'explain_cause',
            'parent_mv67': 'explain_mechanism_or_cause',
            'definition': (
                'Explains why or how a phenomenon, system behavior, or empirical result occurs via '
                'an explicit causal or mechanistic link showing how factor or process X produces, '
                'drives, or governs Y.'
            ),
            'test': (
                'CAUSAL-LINK TEST: Does the sentence state an explicit causal or mechanistic link '
                'explaining *why* or *how* factor/process X produces, drives, or governs outcome/'
                'behavior Y (and is NOT primarily flagging a study/model limitation or defining a term)?'
            ),
            'contrastive_boundaries': [
                {
                    'against': 'report_finding',
                    'rule': (
                        'Choose explain_cause ONLY when an explicit generative link (why/how X '
                        'produces or drives Y) is asserted; bare empirical measurements or '
                        'correlations belong to report_finding.'
                    ),
                },
                {
                    'against': 'state_limitation',
                    'rule': (
                        'DEFECT-FIRST RULE: If the sentence explains why a method failed, broke '
                        'down, or lacked data, choose state_limitation, NOT explain_cause.'
                    ),
                },
                {
                    'against': 'define',
                    'rule': (
                        'Choose explain_cause for cause-effect or functional interaction (X alters '
                        'Y); choose define for formal term or formula equivalence (X := Y).'
                    ),
                },
                {
                    'against': 'provide_background',
                    'rule': (
                        'Explaining how the investigated physical or engineered system operates or '
                        'why an outcome occurs belongs to explain_cause, NEVER provide_background.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'Exhaust backpressure rises sharply at high load because soot accumulation narrows the catalytic monolith channels.',
                    'syn-d114-r10-1',
                ),
                _ex(
                    'These latency spikes indicate that write-ahead log fsync contention, rather than network bandwidth, governs tail response.',
                    'syn-d114-r10-2',
                ),
                _ex(
                    'Lowering evaporator pressure increases refrigerant vapor specific volume and reduces mass flow per compressor stroke.',
                    'syn-d114-r10-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Exhaust backpressure reached 28 kPa after 400 hours of dynamometer operation.',
                    'Reports an empirical measurement without a causal link -> report_finding.',
                ),
                _nm(
                    'Volumetric efficiency is defined as actual intake mass per cycle divided by theoretical displacement mass.',
                    'States a formal metric definition without causal generation -> define.',
                ),
            ],
        },
        # 11. orient_document (split 1/2 from provide_background_or_context)
        {
            'name': 'orient_document',
            'parent_mv67': 'provide_background_or_context',
            'definition': (
                'Purely navigates or frames the current document itself — stating section, table, '
                'figure, or appendix roadmaps or overarching statements of what this report or '
                'section covers — without stating a concrete method step, finding, causal link, '
                'limitation, or hypothesis.'
            ),
            'test': (
                'INTERNAL-ORIENTATION TEST (ask ONLY after roles 1-10): Does the sentence purely '
                'navigate or frame THIS document\'s own structure, sections, tables/figures, or '
                'high-level topical scope without reporting a concrete method step, empirical '
                'finding, causal mechanism, definition, or limitation?'
            ),
            'contrastive_boundaries': [
                {
                    'against': 'provide_background',
                    'rule': (
                        'STRICT SPLIT BOUNDARY: Choose orient_document when the sentence refers '
                        'INTERNALLY to this document\'s own organization, sections, visual '
                        'artifacts, or overarching topic ("Section 4 examines...", "This report '
                        'evaluates..."); choose provide_background when stating EXTERNAL prior '
                        'literature, regulations, historical facts, or domain knowledge outside this text.'
                    ),
                },
                {
                    'against': 'report_finding',
                    'rule': (
                        'If a sentence cites a table/figure while stating an empirical measurement '
                        '("As shown in Table 2, error fell by 14%"), choose report_finding (and '
                        'mark signposting=yes); use orient_document ONLY when no substantive '
                        'finding, method, or mechanism is asserted.'
                    ),
                },
                {
                    'against': 'describe_method',
                    'rule': (
                        'Choose orient_document for structural roadmaps ("Section 3 details the '
                        'assay protocol"); choose describe_method for actual investigative actions '
                        '("We assayed twelve replicates at 37 C").'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'Section 3 details the finite-volume mesh topology, followed by sensitivity benchmarks in Section 4.',
                    'syn-d114-r11-1',
                ),
                _ex(
                    'Table 1 catalogs the nomenclature and unit conventions used throughout the remainder of this monograph.',
                    'syn-d114-r11-2',
                ),
                _ex(
                    'This technical assessment examines long-term corrosion pathways in coastal desalination intake structures.',
                    'syn-d114-r11-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Coastal reverse-osmosis desalination accounts for over 60% of municipal potable supply across arid peninsula states.',
                    'States external domain background outside this document\'s structure -> provide_background.',
                ),
                _nm(
                    'As shown in Figure 5, crevice corrosion depth exceeded 1.4 mm on unprotected 316L coupons.',
                    'Reports an empirical measurement (not pure navigation) -> report_finding.',
                ),
            ],
        },
        # 12. provide_background (split 2/2 from provide_background_or_context)
        {
            'name': 'provide_background',
            'parent_mv67': 'provide_background_or_context',
            'definition': (
                'Strictly reserved for external prior literature, standing regulations or '
                'standards, historical context, or established general domain facts originating '
                'OUTSIDE the present investigation.'
            ),
            'test': (
                'EXTERNAL-BACKGROUND TEST (ask ONLY after roles 1-11): Does the sentence state '
                'external prior-literature findings, standing statutory/regulatory requirements, '
                'historical context, or established domain facts originating OUTSIDE the present '
                'investigation?'
            ),
            'contrastive_boundaries': [
                {
                    'against': 'orient_document',
                    'rule': (
                        'STRICT SPLIT BOUNDARY: Choose provide_background for external world, '
                        'historical, regulatory, or prior-literature knowledge established outside '
                        'this text; choose orient_document for internal roadmaps or topic framing '
                        'of the current document.'
                    ),
                },
                {
                    'against': 'report_finding',
                    'rule': (
                        'STRICT EXCLUSION: Never place this study\'s own empirical measurements, '
                        'inspections, or case baseline facts in provide_background; they belong '
                        'to report_finding.'
                    ),
                },
                {
                    'against': 'explain_cause',
                    'rule': (
                        'STRICT EXCLUSION: Explaining how the investigated system behaves or why '
                        'an outcome occurs via a causal/mechanistic link belongs to explain_cause, '
                        'NEVER provide_background.'
                    ),
                },
                {
                    'against': 'other',
                    'rule': (
                        'Any coherent prose sentence stating external background, prior literature, '
                        'or regulatory context belongs to provide_background; reserve other strictly '
                        'for non-prose fragments, bare headings, captions, or raw formulas.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'District cogeneration plants supply nearly two-thirds of municipal space heating across Nordic metropolitan areas.',
                    'syn-d114-r12-1',
                ),
                _ex(
                    'Under the 2022 maritime emissions code, coastal bulk carriers must burn distillates below 0.10% sulfur by mass.',
                    'syn-d114-r12-2',
                ),
                _ex(
                    'Early metallurgical studies by Halvorsen et al. (2018) documented hydrogen embrittlement in cold-drawn prestressing wires.',
                    'syn-d114-r12-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Section 2 reviews prior embrittlement literature before presenting our tensile fracture tests.',
                    'Navigates the current document\'s structure -> orient_document.',
                ),
                _nm(
                    'Our audit logged seventeen unplanned boiler outages across the five municipal plants during 2023.',
                    'Reports own empirical counts of the investigated case -> report_finding.',
                ),
                _nm(
                    'Hydrogen diffusion weakens grain boundaries by lowering cohesive lattice energy under tensile stress.',
                    'Asserts an explicit physical causal mechanism -> explain_cause.',
                ),
            ],
        },
    ]

    marks = [
        # 1. hedged (parent: hedged)
        {
            'name': 'hedged',
            'parent_mv67': 'hedged',
            'definition': (
                'Contains an explicit lexical epistemic uncertainty, tentativeness, or possibility '
                'marker ("may", "might", "could", "likely", "appears", "suggests", "approximately", '
                '"tentatively", "plausibly") that softens commitment to a claim\'s truth.'
            ),
            'test': (
                'Does the sentence contain an explicit lexical epistemic uncertainty or possibility '
                'marker ("may", "might", "could", "likely", "appears", "suggests", "approximately", '
                '"tentatively", "plausibly") softening certainty of a claim?'
            ),
            'no': (
                'Do NOT mark yes for plain past-tense empirical reporting, prescriptive '
                'recommendations ("should", "ought to"), physical conditionals without epistemic '
                'uncertainty ("when pressure exceeds 5 bar, the valve opens"), or factual dispersion '
                'metrics ("SD = 0.4").'
            ),
            'threshold_calibration': (
                'STRICT POSITIVE THRESHOLD: Mark yes ONLY when an explicit lexical epistemic '
                'uncertainty or tentativeness marker ("may", "might", "could", "likely", "appears", '
                '"suggests", "approximately", "tentatively", "plausibly") directly lowers commitment '
                'to a proposition\'s truth. Plain reporting, deontic "should", and deterministic '
                'conditionals MUST be marked NO.'
            ),
            'yes_line': True,
            'contrastive_boundaries': [
                {
                    'against': 'epistemic_certainty',
                    'rule': (
                        'hedged lowers epistemic commitment ("may", "likely", "suggests"); '
                        'epistemic_certainty explicitly amplifies truth-certainty ("clearly", '
                        '"conclusively", "undoubtedly").'
                    ),
                },
                {
                    'against': 'scope_bounded',
                    'rule': (
                        'hedged softens certainty about whether a claim holds; scope_bounded '
                        'defines the exact domain/range where a claim applies ("only for Re < 2,000").'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'Subsurface brine migration may partly account for the conductivity anomaly recorded along Line 4.',
                    'syn-d114-m01-1',
                ),
                _ex(
                    'Residual diagnostics suggest that a piecewise-linear response is likely more appropriate above 80 C.',
                    'syn-d114-m01-2',
                ),
                _ex(
                    'The observed phase lag appears to reflect approximately three weeks of snowpack storage.',
                    'syn-d114-m01-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Operators should inspect relief-valve seats whenever line pressure exceeds 6 bar.',
                    'Deontic recommendation + deterministic operational trigger, zero epistemic uncertainty -> no.',
                ),
                _nm(
                    'Mean bearing vibration was 2.1 mm/s with a standard deviation of 0.4 mm/s across ten runs.',
                    'Plain empirical dispersion reporting without an epistemic hedge -> no.',
                ),
            ],
        },
        # 2. epistemic_certainty (replaces vague boosted; parent: boosted)
        {
            'name': 'epistemic_certainty',
            'parent_mv67': 'boosted',
            'definition': (
                'Contains an explicit lexical marker of high epistemic conviction or conclusive '
                'evidential certainty ("clearly", "conclusively", "undoubtedly", "unmistakably", '
                '"definitely", "beyond doubt", "strongly confirms") amplifying commitment to a '
                'proposition\'s truth.'
            ),
            'test': (
                'Does the sentence contain an explicit lexical epistemic-certainty marker '
                '("clearly", "conclusively", "undoubtedly", "unmistakably", "definitely", '
                '"beyond doubt", "strongly confirms") amplifying truth-certainty of a claim — '
                'EXCLUDING deontic obligation ("must"), magnitude adverbs, and value judgments?'
            ),
            'no': (
                'Do NOT mark yes for deontic obligation or engineering/statutory requirements '
                '("operators must publish", "seals must withstand", "shall"), quantitative '
                'magnitude words ("sharply", "dramatically", "substantially", "major"), normative '
                'value/quality adjectives ("highly effective", "critical", "superior" -> evaluative), '
                'or plain unhedged declarative facts ("output rose 12%").'
            ),
            'threshold_calibration': (
                'STRICT POSITIVE THRESHOLD: Mark yes ONLY when an explicit lexical marker of '
                'epistemic conviction or conclusive evidential truth-certainty appears ("clearly", '
                '"conclusively", "undoubtedly", "unmistakably", "definitely", "beyond doubt", '
                '"strongly confirms"). Strictly EXCLUDE deontic "must"/"shall" requirements, '
                'quantitative magnitude intensifiers ("sharply", "dramatically", "major"), '
                'evaluative praise/importance ("highly effective", "crucial"), and bare declaratives '
                '— when in doubt, mark NO.'
            ),
            'yes_line': True,
            'contrastive_boundaries': [
                {
                    'against': 'evaluative',
                    'rule': (
                        'STRICT AXIS SEPARATION: epistemic_certainty = TRUTH CONVICTION / EVIDENTIAL '
                        'CERTAINTY ("conclusively demonstrates", "undoubtedly", "clearly confirms"); '
                        'evaluative = VALUE, QUALITY, ADEQUACY, OR IMPORTANCE ("highly effective", '
                        '"critical", "robust", "inadequate"). "This barrier is highly effective" is '
                        'evaluative=yes, epistemic_certainty=no.'
                    ),
                },
                {
                    'against': 'hedged',
                    'rule': (
                        'Opposite poles of the epistemic-commitment axis: epistemic_certainty '
                        'amplifies truth conviction above a neutral declarative, whereas hedged '
                        'lowers truth conviction below a neutral declarative.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'Cross-laboratory replication conclusively demonstrates that trace chloride initiates intergranular cracking.',
                    'syn-d114-m02-1',
                ),
                _ex(
                    'High-speed schlieren frames unmistakably confirm that shock detachment precedes compressor stall.',
                    'syn-d114-m02-2',
                ),
                _ex(
                    'Isotopic mass-balance closure clearly establishes beyond doubt that groundwater recharge originates upslope.',
                    'syn-d114-m02-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Pressure vessels must withstand 1.5 times nominal design pressure during hydrostatic qualification.',
                    'Deontic engineering requirement ("must withstand"), NOT epistemic truth-certainty -> no.',
                ),
                _nm(
                    'The dual-stage membrane provides a highly effective and economical retrofit for brackish wells.',
                    'Value/quality praise ("highly effective"), NOT epistemic truth-certainty -> no (evaluative=yes).',
                ),
                _nm(
                    'Peak turbine torque rose sharply by 42% across the six load increments.',
                    'Plain declarative measurement + quantitative magnitude adverb ("sharply"), no epistemic-certainty marker -> no.',
                ),
            ],
        },
        # 3. cites_source (parent: cites_source)
        {
            'name': 'cites_source',
            'parent_mv67': 'cites_source',
            'definition': (
                'Explicitly attributes a claim, method, dataset, standard, or finding to an '
                'external source via an in-text citation, reference bracket, named author/'
                'organization, or named external publication.'
            ),
            'test': (
                'Does the sentence explicitly cite or attribute information to an external '
                'publication, named author, formal standard, or reference bracket outside this document?'
            ),
            'no': (
                'Do NOT mark yes for internal cross-references ("Table 2", "Section 4", "Figure 1" '
                '-> signposting), own current-study actions ("our measurements"), or vague unnamed '
                'mentions ("prior studies often assume") lacking a specific author, standard, or reference tag.'
            ),
            'yes_line': True,
            'contrastive_boundaries': [
                {
                    'against': 'signposting',
                    'rule': (
                        'cites_source points OUTSIDE the current document to an external work or '
                        'standard; signposting points INSIDE the current document (Section 2, Table 3).'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'Dispersion coefficients were initialized using the shear-flow formulation of Korhonen et al. (2020).',
                    'syn-d114-m03-1',
                ),
                _ex(
                    'Acoustic chamber reverberation limits complied with ISO 3741:2010 [18].',
                    'syn-d114-m03-2',
                ),
                _ex(
                    'According to the 2023 Nordic Grid Reliability Yearbook, transformer forced-outage rates remained below 0.4%.',
                    'syn-d114-m03-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'As summarized in Table 4, forced-outage durations declined across all voltage tiers.',
                    'Internal table reference rather than an external source -> no (signposting=yes).',
                ),
                _nm(
                    'Earlier analytical approximations frequently neglected radiative heat losses.',
                    'Unnamed general literature mention without a specific author, title, or citation tag -> no.',
                ),
            ],
        },
        # 4. quantified (parent: quantified)
        {
            'name': 'quantified',
            'parent_mv67': 'quantified',
            'definition': (
                'States at least one substantive numeric measurement, count, percentage, ratio, '
                'statistical value, or numeric parameter (excluding bare calendar years, citation '
                'brackets, and section/table/figure identifiers).'
            ),
            'test': (
                'Does the sentence state a substantive numeric quantity, measurement, count, '
                'percentage, ratio, or statistical value (ignoring bare calendar years, reference '
                'brackets, model version labels, and section/table/figure indices)?'
            ),
            'no': (
                'Do NOT mark yes when the only numerals are calendar years ("in 2023"), reference '
                'indices ("[14]"), structural labels ("Section 3", "Figure 2", "Class II"), or '
                'version strings ("v3").'
            ),
            'yes_line': True,
            'contrastive_boundaries': [
                {
                    'against': 'cites_source',
                    'rule': 'Publication years and bracketed reference numbers ("(2020)", "[18]") do NOT count as quantified.',
                },
                {
                    'against': 'signposting',
                    'rule': 'Section, figure, table, and equation numbers ("Section 4", "Table 1") do NOT count as quantified.',
                },
            ],
            'examples': [
                _ex(
                    'Mean permeate flux declined by 16.2% over 96 hours of continuous brackish-water filtration.',
                    'syn-d114-m04-1',
                ),
                _ex(
                    'Each calibration rack held sixteen platinum resistance probes spaced at 50 mm intervals.',
                    'syn-d114-m04-2',
                ),
                _ex(
                    'Spearman rank correlation between turbidity and filter headloss reached rho = 0.84 (p < 0.001).',
                    'syn-d114-m04-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Section 4 applies the 2021 calibration protocol [9] to the baseline archive.',
                    'Contains only a section index, calendar year, and citation bracket -> no.',
                ),
                _nm(
                    'Permeate flux dropped markedly after prolonged fouling accumulation.',
                    'Qualitative magnitude description ("markedly") with no numeric quantity -> no.',
                ),
            ],
        },
        # 5. evaluative (parent: evaluative; calibrated)
        {
            'name': 'evaluative',
            'parent_mv67': 'evaluative',
            'definition': (
                'Expresses an explicit normative value, quality, adequacy, desirability, or '
                'importance judgment about a method, result, system, or problem ("effective", '
                '"superior", "inadequate", "critical", "robust", "poor", "promising", "beneficial").'
            ),
            'test': (
                'Does the sentence express an explicit normative value, quality, adequacy, or '
                'importance judgment — rather than a neutral technical descriptor, statistical '
                'significance term, or pure epistemic truth-certainty?'
            ),
            'no': (
                'Do NOT mark yes for neutral technical/physical descriptors ("high-pressure steam", '
                '"normal incidence", "standard deviation", "statistically significant at p < 0.05"), '
                'pure quantitative comparisons ("2 ms faster"), or pure epistemic truth-certainty '
                'adverbs ("conclusively", "undoubtedly" -> epistemic_certainty).'
            ),
            'threshold_calibration': (
                'STRICT POSITIVE THRESHOLD: Mark yes ONLY when an explicit normative judgment of '
                'merit, quality, adequacy, usefulness, or importance is made ("cost-effective", '
                '"inadequate", "robust", "superior", "critical", "poor", "promising"). Neutral '
                'domain adjectives ("high-voltage", "large-scale", "standard") and formal '
                'statistical-significance phrases ("significant at alpha = 0.01") MUST be marked NO.'
            ),
            'yes_line': True,
            'contrastive_boundaries': [
                {
                    'against': 'epistemic_certainty',
                    'rule': (
                        'STRICT AXIS SEPARATION: evaluative judges MERIT/QUALITY/IMPORTANCE '
                        '("robust", "inadequate", "critical"); epistemic_certainty judges TRUTH '
                        'CONVICTION ("conclusively", "undoubtedly").'
                    ),
                },
                {
                    'against': 'comparative',
                    'rule': (
                        'A neutral metric comparison ("12% lower latency than B") is comparative=yes, '
                        'evaluative=no; a merit-laden comparison ("a far more practical design than B") '
                        'is both yes.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'Passive thermosiphon cooling offers a robust and maintenance-friendly solution for remote relay shelters.',
                    'syn-d114-m05-1',
                ),
                _ex(
                    'Quarterly manual grab sampling is inadequate for capturing short-lived industrial discharge spikes.',
                    'syn-d114-m05-2',
                ),
                _ex(
                    'Rapid fault isolation is critical for preventing cascading voltage collapse across meshed subtransmission rings.',
                    'syn-d114-m05-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Mass-balance closure conclusively proves that no secondary vapor leak occurred.',
                    'Epistemic truth-certainty without a merit or quality judgment -> no (epistemic_certainty=yes).',
                ),
                _nm(
                    'High-pressure manifold temperature differed from ambient baseline at a statistically significant level (p = 0.004).',
                    'Neutral physical descriptor + formal statistical term, no normative value judgment -> no.',
                ),
            ],
        },
        # 6. comparative (replaces comparative_or_contrastive; parent: comparative_or_contrastive)
        {
            'name': 'comparative',
            'parent_mv67': 'comparative_or_contrastive',
            'definition': (
                'Explicitly compares or contrasts at least two named entities, conditions, periods, '
                'cohorts, or baselines on a shared dimension ("higher than", "similar to", '
                '"compared with", "whereas", "unlike", "in contrast to", "differs from").'
            ),
            'test': (
                'Does the sentence explicitly compare or contrast at least TWO named entities, '
                'conditions, periods, groups, or baselines using explicit comparative or '
                'contrastive relational language?'
            ),
            'no': (
                'Do NOT mark yes for standalone single-entity measurements, single-entity trends '
                'over time without two explicitly named comparators ("pressure rose over six hours"), '
                'plain enumerations ("includes a pump, valve, and gauge"), or bare superlatives '
                'lacking an explicit comparison set.'
            ),
            'threshold_calibration': (
                'STRICT POSITIVE THRESHOLD: Mark yes ONLY when TWO distinct named comparators '
                '(entities, conditions, periods, groups, or baselines) are explicitly juxtaposed '
                '("higher than", "similar to", "compared with", "whereas", "in contrast to", '
                '"unlike", "differs from"). Single-entity trends and plain lists MUST be marked NO.'
            ),
            'yes_line': True,
            'contrastive_boundaries': [
                {
                    'against': 'evaluative',
                    'rule': (
                        'comparative requires two explicitly named comparators; a standalone '
                        'merit judgment ("compact and reliable") is comparative=no.'
                    ),
                },
                {
                    'against': 'causal',
                    'rule': (
                        'A single-system cause-effect change ("preheating reduced cracking") without '
                        'a named second comparator is causal=yes, comparative=no.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'Silicon-carbide switches incurred 38% lower switching loss than silicon IGBTs at 40 kHz.',
                    'syn-d114-m06-1',
                ),
                _ex(
                    'Unlike fixed-interval polling, adaptive interrupt coalescing held CPU utilization below 15%.',
                    'syn-d114-m06-2',
                ),
                _ex(
                    'Summer peak loads in 2024 closely matched those recorded during the 2018 heatwave baseline.',
                    'syn-d114-m06-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Winding temperature rose steadily throughout the four-hour overload test.',
                    'Single-entity temporal trend with no second named comparator -> no.',
                ),
                _nm(
                    'The sensor pod integrates an accelerometer, a tri-axial magnetometer, and a thermistor.',
                    'Plain component list without comparison -> no.',
                ),
            ],
        },
        # 7. scope_bounded (split 1/2 from scope_or_limitation; parent: scope_or_limitation)
        {
            'name': 'scope_bounded',
            'parent_mv67': 'scope_or_limitation',
            'definition': (
                'Explicitly restricts or bounds the applicability domain, target population, valid '
                'parameter regime, or excluded scope of a claim, correlation, estimate, or model '
                '("applies only to", "restricted to", "within the range of", "cannot be generalized '
                'beyond", "excluding").'
            ),
            'test': (
                'Does the sentence state an explicit applicability boundary, valid domain/range, '
                'generalizability bound, or scope exclusion restricting WHERE, TO WHOM, or TO WHICH '
                'CASES a claim, estimate, or model applies?'
            ),
            'no': (
                'Do NOT mark yes for routine experimental setup settings ("dried at 105 C for 24 h"), '
                'ordinary operational triggers ("if pressure exceeds 5 bar, the valve opens"), '
                'epistemic hedging ("may", "might" -> hedged), or internal flaws/failures that do '
                'not state an applicability domain boundary (-> flags_limitation).'
            ),
            'threshold_calibration': (
                'STRICT POSITIVE THRESHOLD: Mark yes ONLY when an explicit applicability boundary, '
                'valid regime, generalizability limit, or scope exclusion bounds the coverage of a '
                'claim, estimate, or model ("only applies to", "restricted to", "valid for Re < 2,100", '
                '"cannot be generalized to", "excludes decommissioning costs"). Routine experimental '
                'parameters and operational if/when triggers MUST be marked NO.'
            ),
            'yes_line': True,
            'contrastive_boundaries': [
                {
                    'against': 'flags_limitation',
                    'rule': (
                        'STRICT SPLIT BOUNDARY: scope_bounded marks WHERE/TO WHAT DOMAIN a claim '
                        'or model applies ("holds only for laminar flow", "excludes land taxes"); '
                        'flags_limitation marks an INTERNAL DEFECT, WEAKNESS, DATA GAP, OR FAILURE '
                        '("lacked a control group", "missing storm logs", "solver diverged"). Both '
                        'may be yes ONLY when a sentence explicitly states both a defect/gap AND a '
                        'domain/generalizability boundary.'
                    ),
                },
                {
                    'against': 'hedged',
                    'rule': (
                        'scope_bounded restricts the domain of applicability; hedged softens '
                        'epistemic truth-certainty ("may", "likely").'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'This empirical drag formula is valid strictly within subsonic Mach regimes below M = 0.6.',
                    'syn-d114-m07-1',
                ),
                _ex(
                    'Reported levelized cost estimates exclude transmission-upgrade charges and decommissioning reserves.',
                    'syn-d114-m07-2',
                ),
                _ex(
                    'Because sampling was restricted to boreal peatlands, these flux factors cannot be generalized to mineral soils.',
                    'syn-d114-m07-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Catalyst pellets were calcined at 550 C under dry nitrogen for six hours.',
                    'Routine experimental procedure parameter, not a claim-applicability boundary -> no.',
                ),
                _nm(
                    'Absence of a sham-treated control arm remains a methodological weakness of the pilot study.',
                    'Flags a methodological defect without stating a domain-applicability range -> no (flags_limitation=yes).',
                ),
                _nm(
                    'When bus voltage drops below 0.90 pu, the static compensator injects reactive current.',
                    'Normal control-system trigger, not a validity/scope restriction on a claim -> no.',
                ),
            ],
        },
        # 8. flags_limitation (split 2/2 from scope_or_limitation; parent: scope_or_limitation)
        {
            'name': 'flags_limitation',
            'parent_mv67': 'scope_or_limitation',
            'definition': (
                'Explicitly flags a methodological weakness, missing or corrupted data, unmeasured '
                'confounder, measurement error source, bias, or model/system failure or breakdown '
                '("key limitation", "lacked a control group", "missing records", "unresolved drift", '
                '"breaks down", "failed to converge").'
            ),
            'test': (
                'Does the sentence explicitly flag an internal defect, methodological shortcoming, '
                'data omission/corruption, error/bias source, or model/system failure or breakdown?'
            ),
            'no': (
                'Do NOT mark yes for neutral scope definitions or cost exclusions where nothing is '
                'defective or broken ("costs are reported in 2022 euros excluding VAT" -> '
                'scope_bounded), deliberate data-cleaning steps ("we removed duplicate headers"), '
                'or normal empirical findings without a flaw/failure.'
            ),
            'threshold_calibration': (
                'STRICT POSITIVE THRESHOLD: Mark yes ONLY when the sentence explicitly identifies '
                'a methodological weakness, missing/corrupted data, unmeasured confounder, '
                'instrument/measurement error, or model/system breakdown/invalidity. Neutral '
                'method descriptions, deliberate preprocessing filters, and defect-free scope '
                'definitions MUST be marked NO.'
            ),
            'yes_line': True,
            'contrastive_boundaries': [
                {
                    'against': 'scope_bounded',
                    'rule': (
                        'STRICT SPLIT BOUNDARY: flags_limitation marks an actual SHORTCOMING, '
                        'DEFECT, DATA GAP, OR BREAKDOWN; scope_bounded marks an APPLICABILITY '
                        'DOMAIN OR EXCLUSION BOUNDARY where nothing need be flawed. Mark both yes '
                        'only if both cues explicitly appear in the sentence.'
                    ),
                },
                {
                    'against': 'evaluative',
                    'rule': (
                        'flags_limitation specifically marks a study, data, method, or model '
                        'limitation/defect/breakdown; positive quality praise ("robust and accurate") '
                        'is evaluative=yes, flags_limitation=no.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'A key methodological limitation is the lack of blinded radiological adjudication across follow-up scans.',
                    'syn-d114-m08-1',
                ),
                _ex(
                    'The one-dimensional acoustic approximation breaks down above 3 kHz due to transverse duct modes.',
                    'syn-d114-m08-2',
                ),
                _ex(
                    'Outage logs from two regional dispatch centers were incomplete during the 2021 migration window.',
                    'syn-d114-m08-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'This heat-transfer correlation applies exclusively to smooth circular tubes above Re = 10,000.',
                    'Neutral domain-of-validity specification with no flaw or defect -> no (scope_bounded=yes).',
                ),
                _nm(
                    'We removed duplicate telemetry frames using packet sequence numbers before computing hourly means.',
                    'Routine preprocessing step rather than an unresolved weakness or failure -> no.',
                ),
            ],
        },
        # 9. causal (replaces causal_or_explanatory; parent: causal_or_explanatory)
        {
            'name': 'causal',
            'parent_mv67': 'causal_or_explanatory',
            'definition': (
                'Explicitly asserts a cause-effect, generative mechanism, or reason-consequence '
                'relation ("because", "due to", "causes", "drives", "leads to", "results in", '
                '"consequently", "by reducing").'
            ),
            'test': (
                'Does the sentence explicitly assert that one factor, event, or process causes, '
                'drives, produces, or leads to another?'
            ),
            'no': (
                'Do NOT mark yes for mere temporal sequence ("after X, Y was measured"), pure '
                'statistical association ("X correlates with Y") without causal assertion, or '
                'formal term definitions ("X is defined as Y").'
            ),
            'yes_line': True,
            'contrastive_boundaries': [
                {
                    'against': 'comparative',
                    'rule': 'causal requires an explicit cause-effect or reason-consequence link, not merely a difference between two groups.',
                },
            ],
            'examples': [
                _ex(
                    'Membrane selectivity declined because free chlorine oxidized the polyamide active layer.',
                    'syn-d114-m09-1',
                ),
                _ex(
                    'Pre-cooling intake air increases charge density and consequently raises knock margin.',
                    'syn-d114-m09-2',
                ),
                _ex(
                    'Tail-latency amplification at high load is driven by lock convoying in the shared allocator.',
                    'syn-d114-m09-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'Dissolved organic carbon was positively correlated with autumn stream discharge (r = 0.62).',
                    'Reports statistical correlation without asserting causation -> no.',
                ),
                _nm(
                    'First we purged the manifold with argon, and next we engaged the vacuum roughing pump.',
                    'Sequential procedural steps without a cause-effect claim -> no.',
                ),
            ],
        },
        # 10. signposting (replaces signposting_or_metadiscourse; parent: signposting_or_metadiscourse)
        {
            'name': 'signposting',
            'parent_mv67': 'signposting_or_metadiscourse',
            'definition': (
                'Explicitly refers to the current document\'s own internal structure, sections, '
                'tables, figures, equations, appendices, or organizational roadmap ("in Section 3", '
                '"as shown in Table 2", "Figure 4 illustrates", "Subsections 5.1 and 5.2 turn to").'
            ),
            'test': (
                'Does the sentence contain an explicit internal pointer to the current document\'s '
                'own sections, tables, figures, equations, appendices, or argument roadmap?'
            ),
            'no': (
                'Do NOT mark yes for external literature citations ("Korhonen et al. 2020", "[18]" '
                '-> cites_source), ordinary first-person investigative actions ("we dried the cores", '
                '"we fitted a model"), or epistemic hedges/certainty markers without structural pointers.'
            ),
            'threshold_calibration': (
                'STRICT POSITIVE THRESHOLD: Mark yes ONLY when the sentence explicitly references '
                'the current document\'s internal structure or artifacts ("Section 4", "Table 2", '
                '"Figure 3", "Equation (1)", "Appendix B", "this report investigates", "we next '
                'turn to"). Bare first-person pronouns in method/result clauses ("we measured", '
                '"we observed") MUST be marked NO.'
            ),
            'yes_line': True,
            'contrastive_boundaries': [
                {
                    'against': 'cites_source',
                    'rule': (
                        'signposting points INSIDE the current text (sections, figures, tables, '
                        'roadmap); cites_source points OUTSIDE to external publications or standards.'
                    ),
                },
            ],
            'examples': [
                _ex(
                    'Section 4 derives the coupled thermo-mechanical boundary conditions used in the solver.',
                    'syn-d114-m10-1',
                ),
                _ex(
                    'As summarized in Table 3, all four alloy batches satisfied the fracture-toughness floor.',
                    'syn-d114-m10-2',
                ),
                _ex(
                    'Subsections 5.1 and 5.2 next evaluate cyclic fouling resistance across dual-pass condensers.',
                    'syn-d114-m10-3',
                ),
            ],
            'near_misses': [
                _nm(
                    'We annealed all four alloy batches at 620 C for three hours.',
                    'First-person experimental action with no reference to document structure -> no.',
                ),
                _nm(
                    'As documented by Lindqvist and Mora (2021), cyclic fouling accelerates above 35 C.',
                    'External publication citation rather than internal signposting -> no (cites_source=yes).',
                ),
            ],
        },
    ]

    for cat in (*roles, *marks):
        cat['singular_example'] = dict(cat['examples'][0])

    scheme = {
        'meta': {
            'status': (
                'LLM-built atomic candidate scheme for MV-71 (D-114) controlled test against '
                'MV-67 v3 (not MV-44/MV-46 operator-edited final scheme)'
            ),
            'row': 'MV-71',
            'decision': 'D-114',
            'version': 'd114-atomic-v1',
            'baseline_compared': 'MV-67 (D-112 v3, 8 roles + 9 marks)',
            'examples_origin': 'strictly synthetic/invented technical sentences (zero private corpus text)',
            'atomic_roles_count': len(roles),
            'atomic_marks_count': len(marks),
            'zero_or_in_ids': True,
        },
        'other': (
            'ONLY for non-prose fragments, bare headings, standalone captions, or raw formulas '
            'that perform none of roles 1-12. Do NOT default to other for a coherent prose '
            'sentence: pick the matching atomic role 1-12 using the priority and contrastive '
            'boundary rules below.'
        ),
        'examples_line': False,
        'roles': roles,
        'marks': marks,
    }
    return cl.check_scheme(scheme)


def build_singular_examples_catalog(scheme: dict | None = None) -> dict:
    """Extract singular strictly synthetic showcase examples for D-113 ``embed-write-log`` reporting."""
    scheme = build_atomic_scheme() if scheme is None else scheme
    return {
        'origin': 'strictly synthetic/invented sentences (zero private corpus text, zero corpus 6-grams)',
        'roles': [
            {
                'name': r['name'],
                'parent_mv67': r['parent_mv67'],
                'definition': r['definition'],
                'example': r['singular_example']['text'],
            }
            for r in scheme['roles']
        ],
        'marks': [
            {
                'name': m['name'],
                'parent_mv67': m['parent_mv67'],
                'definition': m['definition'],
                'example': m['singular_example']['text'],
            }
            for m in scheme['marks']
        ],
    }


def build_rollup_map() -> dict:
    """Build deterministic many-to-one parent rollup map from D-114 atomic scheme to MV-67 v3."""
    scheme = build_atomic_scheme()
    v3_scheme = v3.build_v3_scheme()
    v3_role_names = [r['name'] for r in v3_scheme['roles']]
    v3_mark_names = [m['name'] for m in v3_scheme['marks']]

    role_to_parent: dict[str, str] = {'other': 'other'}
    parent_to_roles: dict[str, list[str]] = {p: [] for p in v3_role_names}
    for r in scheme['roles']:
        parent = r['parent_mv67']
        if parent not in parent_to_roles:
            raise ValueError(f"unknown MV-67 parent role {parent!r} for {r['name']!r}")
        role_to_parent[r['name']] = parent
        parent_to_roles[parent].append(r['name'])

    mark_to_parent: dict[str, str] = {}
    parent_to_marks: dict[str, list[str]] = {p: [] for p in v3_mark_names}
    for m in scheme['marks']:
        parent = m['parent_mv67']
        if parent not in parent_to_marks:
            raise ValueError(f"unknown MV-67 parent mark {parent!r} for {m['name']!r}")
        mark_to_parent[m['name']] = parent
        parent_to_marks[parent].append(m['name'])

    for p, children in parent_to_roles.items():
        if not children:
            raise ValueError(f'MV-67 parent role {p!r} has no atomic children')
    for p, children in parent_to_marks.items():
        if not children:
            raise ValueError(f'MV-67 parent mark {p!r} has no atomic children')

    return {
        'row': 'MV-71',
        'decision': 'D-114',
        'target_parent_scheme': 'MV-67 (D-112 v3)',
        'role_to_parent': role_to_parent,
        'parent_to_roles': parent_to_roles,
        'mark_to_parent': mark_to_parent,
        'parent_to_marks': parent_to_marks,
        'mark_aggregation_rule': (
            'kleene_logical_or_preserving_f1_unanswered: if any child mark is "yes" -> "yes"; '
            'else if all child marks are "no" -> "no"; else if any child mark is None -> None; '
            'else -> "unsure".'
        ),
        'semantic_audit': build_semantic_audit(),
    }


_CACHED_ROLLUP = build_rollup_map()
ROLE_TO_PARENT: dict[str, str] = dict(_CACHED_ROLLUP['role_to_parent'])
PARENT_TO_ROLES: dict[str, list[str]] = {k: list(v) for k, v in _CACHED_ROLLUP['parent_to_roles'].items()}
MARK_TO_PARENT: dict[str, str] = dict(_CACHED_ROLLUP['mark_to_parent'])
PARENT_TO_MARKS: dict[str, list[str]] = {k: list(v) for k, v in _CACHED_ROLLUP['parent_to_marks'].items()}


def rollup_role(atomic_role: str | None) -> str | None:
    """Deterministically map an atomic role (or ``other`` / ``None``) to its MV-67 v3 parent role."""
    if atomic_role is None:
        return None
    if atomic_role not in ROLE_TO_PARENT:
        raise ValueError(f'unknown atomic role {atomic_role!r}')
    return ROLE_TO_PARENT[atomic_role]


def rollup_mark_values(values: list[str | None]) -> str | None:
    """Kleene logical OR across child mark values while preserving F1 ``None`` when unconfirmed."""
    if not values:
        raise ValueError('values must be non-empty')
    for v in values:
        if v not in ('yes', 'no', 'unsure', None):
            raise ValueError(f'invalid mark value {v!r}')
    if any(v == 'yes' for v in values):
        return 'yes'
    if all(v == 'no' for v in values):
        return 'no'
    if any(v is None for v in values):
        return None
    return 'unsure'


def rollup_marks_for_reader(atomic_marks: dict[str, str | None]) -> dict[str, str | None]:
    """Deterministically map a single reader's 10 atomic marks to MV-67 v3's 9 parent marks."""
    out: dict[str, str | None] = {}
    for parent, children in PARENT_TO_MARKS.items():
        vals = []
        for ch in children:
            if ch not in atomic_marks:
                raise ValueError(f'missing atomic mark {ch!r}')
            vals.append(atomic_marks[ch])
        out[parent] = rollup_mark_values(vals)
    return out


# --- Prompt builders & parsers ------------------------------------------------------------------------------------

def build_role_prompt(view: dict, chunk: tuple[int, int], scheme: dict) -> str:
    """Build the D-114 12-role atomic prompt with cross-role priority & split boundary rules."""
    lines = [
        'Inventory (role name: operational definition):',
        *(f"- {r['name']}: {r['definition']}" for r in scheme['roles']),
        f"- other: {scheme['other']}",
        '',
        PRESCRIPTION_VS_PROPOSAL_RULE,
        '',
        LIMITATION_AND_DEFECT_FIRST_RULE,
        '',
        INTENSION_VS_TAXONOMY_RULE,
        '',
        OWN_WORK_VS_ORIENTATION_AND_BACKGROUND_RULE,
        '',
        'Decision procedure (ask in order 1..N; take the FIRST role whose binary test is answered yes):',
        *(f"{k}. {r['test']} Then {r['name']}." for k, r in enumerate(scheme['roles'], 1)),
        (
            f"{len(scheme['roles']) + 1}. Otherwise: other. IMPORTANT: Do NOT default to other for "
            'coherent prose sentences; use orient_document for internal document navigation/topic '
            'framing, provide_background for external prior literature/standards/domain facts, and '
            'other ONLY for non-prose fragments, headings, captions, or raw formulas.'
        ),
        '',
        'Contrastive boundary rules for adjacent and split pairs:',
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
    """Build the D-114 atomic mark prompt with calibration, contrastive boundaries, and near-misses."""
    asked = {k: mark[k] for k in ('test', 'no', 'definition')} | (
        dict(source='list 2') if mark['yes_line'] else {}
    )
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
    """Build MV-71 Step 2 config: c0.qwen3.8-27b-hq + c2.gemma-26b, identical MV-67 params & seeds."""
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
        'decoding': {
            'temperature': 0,
            'presence_penalty': 0,
            'max_tokens': 4096,
        },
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
    """Validate MV-71 dual-card local config supporting independent c0 + c2 readers (0.00 USD)."""
    cl._need(config, dict(readers=cl._list, gates=lambda x: isinstance(x, dict)), 'the config')
    readers = config['readers']
    if len(readers) != 2:
        raise SystemExit('refused: the config must name exactly two readers')
    cards = []
    for i, r in enumerate(readers, 1):
        where = f'reader {i}'
        cl._need(r, cl.READER, where)
        if r['provider'] != cl.LOCAL:
            raise SystemExit(f'refused: {where}: MV-71 requires local provider (0.00 USD cloud spend)')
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
        raise SystemExit('refused: MV-71 readers must run on independent cards c0 and c2')
    for gate, fields in cl.GATES.items():
        cl._need(config['gates'].get(gate), fields, f'gate {gate}')
    cl._need(config['gates'].get('outside'), {'most': cl._share}, 'gate outside')
    cl._need(
        config['gates'].get('bootstrap'),
        {'resamples': cl._count, 'seed': cl._seed, 'unit': cl._text, 'ci': cl._share},
        'gate bootstrap',
    )
    return config


# --- Hashing, atomic IO, 6-gram privacy scan, and Step 1 freeze ---------------------------------------------------

def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def _active_lease_id() -> str | None:
    return os.environ.get('GQ_LEASE_ID') or os.environ.get('GQ_LEASE')


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str, mode: int | None = None) -> str:
    path.parent.mkdir(mode=0o700 if mode is not None else 0o775, parents=True, exist_ok=True)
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


_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")


def _word_ngrams(text: str, n: int = 6) -> list[tuple[str, ...]]:
    toks = [t.lower() for t in _WORD_RE.findall(text)]
    if len(toks) < n:
        return []
    return [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]


def scan_6gram_leaks(sections_jsonl: Path, target_paths: list[Path], *, n: int = 6) -> dict:
    """Scan target files for any word 6-gram or document ID occurring in ``sections_jsonl``."""
    corpus_ngrams: set[tuple[str, ...]] = set()
    doc_ids: set[str] = set()
    with Path(sections_jsonl).open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if isinstance(row.get('doc'), str) and row['doc'].strip():
                doc_ids.add(row['doc'].strip())
            if isinstance(row.get('heading'), str):
                corpus_ngrams.update(_word_ngrams(row['heading'], n))
            for para in row.get('paragraphs', []):
                if isinstance(para, dict):
                    if isinstance(para.get('text'), str):
                        corpus_ngrams.update(_word_ngrams(para['text'], n))
                    for sent in para.get('frame', []):
                        if isinstance(sent, str):
                            corpus_ngrams.update(_word_ngrams(sent, n))

    per_file: dict[str, dict] = {}
    total_hits = 0
    for path in target_paths:
        text = Path(path).read_text(encoding='utf-8')
        file_ngrams = set(_word_ngrams(text, n))
        ngram_hits = len(file_ngrams & corpus_ngrams)
        doc_id_hits = sum(1 for d in doc_ids if len(d) >= 4 and d in text)
        hits = ngram_hits + doc_id_hits
        total_hits += hits
        per_file[str(path)] = {
            'ngram_hits': ngram_hits,
            'doc_id_hits': doc_id_hits,
            'hits': hits,
        }
    return {
        'n': n,
        'corpus_distinct_ngrams': len(corpus_ngrams),
        'corpus_distinct_docs': len(doc_ids),
        'total_hits': total_hits,
        'files': per_file,
    }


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


def _population_stats(sections: cl.Sections) -> dict:
    def _pop(is_main: bool) -> dict:
        its = [
            (k, b - a)
            for k, (a, b), m in zip(sections.keys, sections.spans, sections.main)
            if m == is_main
        ]
        return {
            'sections': len({k for k, _ in its}),
            'stretches': len(its),
            'sentences': sum(n for _, n in its),
            'documents': len({k[0] for k, _ in its}),
            'areas': len({a for a, m in zip(sections.areas, sections.main) if m == is_main}),
        }

    return {'main': _pop(True), 'top-up': _pop(False)}


def _step2_commands_plan() -> dict:
    canonical_out = '/work/embed-write/output/moves/mv71-r313'
    canonical_mv67 = '/work/embed-write/output/moves/mv67-r313'
    canonical_prereg = 'experiments/preregistration/d114_atomic_scheme.json'
    return {
        'label_A_c0': (
            f'/work/gpuqueue/bin/gq run -c llm={READER_A_MODEL} -e 90m -n "embed-write MV-71 label A" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 '
            '/work/embed-write/.venv/bin/python -m experiments.d114_atomic_scheme label A '
            f'--out {canonical_out} --prereg {canonical_prereg}'
        ),
        'label_B_c2': (
            f'/work/gpuqueue/bin/gq run -c llm={READER_B_MODEL} -e 60m -n "embed-write MV-71 label B" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 '
            '/work/embed-write/.venv/bin/python -m experiments.d114_atomic_scheme label B '
            f'--out {canonical_out} --prereg {canonical_prereg}'
        ),
        'unload_c0_d089': (
            f'/work/gpuqueue/bin/gq run -c llm={READER_A_MODEL} -e 1m -n "embed-write MV-71 unload c0" -- '
            'bash -c \'n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1"); '
            '[ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }; '
            '. /work/gpuqueue/.env; printf "header = \\"Authorization: Bearer %s\\"\\n" "$LLAMASWAP_API_KEY" | '
            'curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"\' _ '
            f'{READER_A_MODEL}'
        ),
        'unload_c2_d089': (
            f'/work/gpuqueue/bin/gq run -c llm={READER_B_MODEL} -e 1m -n "embed-write MV-71 unload c2" -- '
            'bash -c \'n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1"); '
            '[ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }; '
            '. /work/gpuqueue/.env; printf "header = \\"Authorization: Bearer %s\\"\\n" "$LLAMASWAP_API_KEY" | '
            'curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"\' _ '
            f'{READER_B_MODEL}'
        ),
        'read_atomic': (
            '/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-71 read" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 '
            '/work/embed-write/.venv/bin/python -m experiments.d114_atomic_scheme read '
            f'--out {canonical_out} --prereg {canonical_prereg}'
        ),
        'compare_vs_mv67': (
            '/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-71 compare" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 '
            '/work/embed-write/.venv/bin/python -m experiments.d114_atomic_scheme compare '
            f'--out {canonical_out} --mv67-dir {canonical_mv67} --prereg {canonical_prereg}'
        ),
    }


def freeze(
    moves_dir: Path = DEFAULT_MOVES_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    prereg_path: Path = DEFAULT_PREREG,
    *,
    expected_mv67_sections_sha256: str | None = PINNED_MV67_HASHES['sections.jsonl'],
    expected_mv67_scheme_sha256: str | None = PINNED_MV67_HASHES['scheme.json'],
    expected_mv67_freeze_sha256: str | None = PINNED_MV67_HASHES['freeze.json'],
    expected_mv67_report_sha256: str | None = PINNED_MV67_HASHES['run/report.json'],
    expected_mv67_table_sha256: str | None = PINNED_MV67_HASHES['run/table.jsonl'],
) -> dict:
    """Freeze MV-71 Step 1 atomic scheme, rollup map, SHA-verified MV-67 sections, and preregistration.

    STRICT D-034 STEP 1 DISCIPLINE: ZERO model requests, ZERO fits, $0.00 USD, ZERO run/ or
    labels-*.jsonl artifacts.
    """
    moves_dir = Path(moves_dir)
    out_dir = Path(out_dir)
    prereg_path = Path(prereg_path)
    mv67_dir = moves_dir / 'mv67-r313'

    upstream_checks = {
        'mv67-r313/sections.jsonl': (mv67_dir / 'sections.jsonl', expected_mv67_sections_sha256),
        'mv67-r313/scheme.json': (mv67_dir / 'scheme.json', expected_mv67_scheme_sha256),
        'mv67-r313/freeze.json': (mv67_dir / 'freeze.json', expected_mv67_freeze_sha256),
        'mv67-r313/run/report.json': (mv67_dir / 'run' / 'report.json', expected_mv67_report_sha256),
        'mv67-r313/run/table.jsonl': (mv67_dir / 'run' / 'table.jsonl', expected_mv67_table_sha256),
    }
    upstream_sha256: dict[str, str] = {}
    for label, (path, expected) in upstream_checks.items():
        if not path.is_file():
            raise SystemExit(f'refused: missing required upstream MV-67 file {label}')
        got = _sha256_file(path)
        if expected is not None and got != expected:
            raise SystemExit(
                f'refused: SHA-256 mismatch on {label} (expected {expected[:12]}, got {got[:12]})'
            )
        upstream_sha256[label] = got

    mv33_freeze_path = moves_dir / 'mv33-r313' / 'freeze.json'
    if not mv33_freeze_path.is_file():
        raise SystemExit('refused: missing mv33-r313/freeze.json for strict MV-33 non-overlap verification')
    upstream_sha256['mv33-r313/freeze.json'] = _sha256_file(mv33_freeze_path)
    mv33_obj = json.loads(mv33_freeze_path.read_bytes())
    mv33_docs = {s['key'][0] for s in mv33_obj.get('sections', [])}

    scheme = build_atomic_scheme()
    rollup_map = build_rollup_map()
    config = check_dual_local_config(build_config())

    # Verify sections.jsonl population & strict zero MV-33 overlap before writing anything
    src_sections_path = mv67_dir / 'sections.jsonl'
    sections_check = cl.Sections(src_sections_path, scheme)
    sel_docs = {k[0] for k in sections_check.keys}
    mv33_overlap = len(sel_docs & mv33_docs)
    if mv33_overlap != 0:
        raise SystemExit(f'refused: {mv33_overlap} MV-33 documents overlapped sections.jsonl')

    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (out_dir / 'run').exists():
        raise SystemExit('refused: unexpected run/ directory exists in Step 1 freeze target')
    if list(out_dir.rglob('labels-*.jsonl')) or list(out_dir.rglob('requests-*.jsonl')):
        raise SystemExit('refused: unexpected labels/requests journal found in Step 1 freeze target')

    scheme_path = out_dir / 'scheme.json'
    rollup_path = out_dir / 'rollup_map.json'
    sections_path = out_dir / 'sections.jsonl'
    freeze_path = out_dir / 'freeze.json'

    scheme_sha = _atomic_write_text(
        scheme_path,
        json.dumps(scheme, indent=2, ensure_ascii=False) + '\n',
        mode=0o600,
    )
    rollup_sha = _atomic_write_text(
        rollup_path,
        json.dumps(rollup_map, indent=2, ensure_ascii=False) + '\n',
        mode=0o600,
    )
    sections_sha = _atomic_write_text(
        sections_path,
        src_sections_path.read_text(encoding='utf-8'),
        mode=0o600,
    )
    if sections_sha != upstream_sha256['mv67-r313/sections.jsonl']:
        raise SystemExit('refused: copied sections.jsonl SHA-256 diverged from MV-67 sections.jsonl')

    sections = cl.Sections(sections_path, scheme)
    population = _population_stats(sections)
    first_requests = _compute_first_requests(sections, scheme, config)
    code_sha256 = {
        'd114_atomic_scheme.py': _sha256_file(Path(__file__)),
        'd112_v3_scheme.py': _sha256_file(Path(v3.__file__)),
        'closed_labelling.py': _sha256_file(Path(cl.__file__)),
        'card_rule.py': _sha256_file(Path(card_rule.__file__)),
    }
    step2_commands = _step2_commands_plan()

    exclusions_summary = {
        'mv33_docs_excluded': len(mv33_docs),
        'mv33_docs_overlap': mv33_overlap,
        'reused_population_source': 'mv67-r313/sections.jsonl (exact SHA-256 match)',
    }

    freeze_obj = {
        'row': 'MV-71-step1',
        'decision': 'D-114',
        'version': 'd114-atomic-v1',
        'status': 'LLM-built atomic candidate scheme frozen under D-034 (zero model requests, zero fits)',
        'authorized_design_model': 'gemini-4-carbon-high (explicit operator D-114 authorization)',
        'model_requests_sent': 0,
        'fits_run': 0,
        'cloud_spend_usd': 0.0,
        'sha256': {
            'scheme.json': scheme_sha,
            'rollup_map.json': rollup_sha,
            'sections.jsonl': sections_sha,
        },
        'upstream_sha256': upstream_sha256,
        'code_sha256': code_sha256,
        'population': population,
        'exclusions': exclusions_summary,
        'readers': {
            'A': {'model': READER_A_MODEL, 'card': 'c0', 'provider': 'local'},
            'B': {'model': READER_B_MODEL, 'card': 'c2', 'provider': 'local'},
        },
        'config': config,
        'categories': {
            'atomic_roles': len(scheme['roles']),
            'atomic_marks': len(scheme['marks']),
            'parent_mv67_roles': len(PARENT_TO_ROLES),
            'parent_mv67_marks': len(PARENT_TO_MARKS),
        },
        'first_requests': first_requests,
        'mv67_baseline': MV67_AUDITED_BASELINE,
        'verdict_rules': PREREGISTERED_VERDICT_SPEC,
        'step2_commands': step2_commands,
    }
    freeze_sha = _atomic_write_text(
        freeze_path,
        json.dumps(freeze_obj, indent=2, ensure_ascii=False) + '\n',
        mode=0o600,
    )

    # Tracked preregistration record: ZERO private corpus text, ZERO doc IDs or titles!
    prereg_obj = {
        'row': 'MV-71',
        'decision': 'D-114',
        'phase': 'Step 1 freeze / Step 2 preregistration (frozen under D-034, D-114 atomic hypothesis)',
        'authorized_design_model': 'gemini-4-carbon-high (explicit operator D-114 authorization)',
        'basis': (
            'LLM-built D-114 atomic 12-role + 10-mark Stage 1 taxonomy with deterministic rollup '
            'onto MV-67 v3 (8 roles + 9 marks); NOT MV-44/MV-46 operator-edited final scheme; '
            'zero model requests sent, zero fits run, $0.00 USD; decides nothing for MV-33/MV-43/MV-44/MV-46'
        ),
        'model_requests_sent': 0,
        'fits_run': 0,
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
        'decoding': config['decoding'],
        'scheme_structure': {
            'version': 'd114-atomic-v1',
            'zero_or_in_atomic_ids': True,
            'atomic_roles_count': len(scheme['roles']),
            'atomic_role_names': [r['name'] for r in scheme['roles']],
            'split_roles_from_mv67': {
                'propose_or_recommend': ['recommend', 'propose'],
                'state_limitation_or_caveat': ['state_limitation', 'state_caveat'],
                'define_or_classify': ['define', 'classify'],
                'provide_background_or_context': ['orient_document', 'provide_background'],
            },
            'single_synonym_roles_from_mv67': {
                'compare_or_contrast': 'compare',
                'describe_method_or_procedure': 'describe_method',
                'report_finding_or_observation': 'report_finding',
                'explain_mechanism_or_cause': 'explain_cause',
            },
            'atomic_marks_count': len(scheme['marks']),
            'atomic_mark_names': [m['name'] for m in scheme['marks']],
            'split_marks_from_mv67': {
                'scope_or_limitation': ['scope_bounded', 'flags_limitation'],
            },
            'replaced_vague_marks_from_mv67': {
                'boosted': 'epistemic_certainty',
            },
            'single_synonym_marks_from_mv67': {
                'comparative_or_contrastive': 'comparative',
                'causal_or_explanatory': 'causal',
                'signposting_or_metadiscourse': 'signposting',
            },
            'preserved_atomic_marks_from_mv67': [
                'hedged',
                'cites_source',
                'quantified',
                'evaluative',
            ],
            'threshold_calibrated_marks': [
                m['name'] for m in scheme['marks'] if m.get('threshold_calibration')
            ],
            'examples_per_role': [len(r['examples']) for r in scheme['roles']],
            'near_misses_per_role': [len(r['near_misses']) for r in scheme['roles']],
            'examples_per_mark': [len(m['examples']) for m in scheme['marks']],
            'near_misses_per_mark': [len(m['near_misses']) for m in scheme['marks']],
            'examples_origin': 'strictly synthetic/invented technical sentences (zero private corpus text)',
        },
        'rollup_map': {
            'role_to_parent': rollup_map['role_to_parent'],
            'parent_to_roles': rollup_map['parent_to_roles'],
            'mark_to_parent': rollup_map['mark_to_parent'],
            'parent_to_marks': rollup_map['parent_to_marks'],
            'mark_aggregation_rule': rollup_map['mark_aggregation_rule'],
        },
        'semantic_audit': rollup_map['semantic_audit'],
        'singular_synthetic_examples': build_singular_examples_catalog(scheme),
        'population': population,
        'exclusions': exclusions_summary,
        'mv67_baseline': MV67_AUDITED_BASELINE,
        'verdict_rules': PREREGISTERED_VERDICT_SPEC,
        'gates': config['gates'],
        'step2_contract': config['step2_contract'],
        'first_requests': first_requests,
        'step2_commands': step2_commands,
        'sha256': {
            'scheme.json': scheme_sha,
            'rollup_map.json': rollup_sha,
            'sections.jsonl': sections_sha,
            'freeze.json': freeze_sha,
        },
        'upstream_sha256': upstream_sha256,
        'code_sha256': code_sha256,
    }
    prereg_sha = _atomic_write_text(
        prereg_path,
        json.dumps(prereg_obj, indent=2, ensure_ascii=False) + '\n',
    )

    if (out_dir / 'run').exists() or list(out_dir.rglob('labels-*.jsonl')) or list(out_dir.rglob('requests-*.jsonl')):
        raise SystemExit('refused: unexpected run/journal artifact detected after Step 1 freeze')

    return {
        'row': 'MV-71-step1',
        'decision': 'D-114',
        'stage': 'freeze',
        'model_requests_sent': 0,
        'fits_run': 0,
        'cloud_spend_usd': 0.0,
        'population': population,
        'exclusions': exclusions_summary,
        'categories': freeze_obj['categories'],
        'first_requests': first_requests,
        'sha256': {
            'scheme.json': scheme_sha,
            'rollup_map.json': rollup_sha,
            'sections.jsonl': sections_sha,
            'freeze.json': freeze_sha,
            'preregistration': prereg_sha,
        },
    }


# --- Step 2 Freeze Verification & Local Reader Execution ----------------------------------------------------------

def verify_freeze(
    out_dir: Path,
    *,
    prereg_path: Path = DEFAULT_PREREG,
) -> tuple[Path, dict, dict, dict, cl.Sections, dict, dict[str, str]]:
    """Verify tracked preregistration & all 4 private freeze files + code SHA-256s before Step 2."""
    out_dir = Path(out_dir)
    prereg_path = Path(prereg_path)
    if not prereg_path.is_file():
        raise SystemExit(f'refused: missing preregistration file {prereg_path}')
    prereg = json.loads(prereg_path.read_bytes())

    rel_paths = {
        'scheme.json': out_dir / 'scheme.json',
        'rollup_map.json': out_dir / 'rollup_map.json',
        'sections.jsonl': out_dir / 'sections.jsonl',
        'freeze.json': out_dir / 'freeze.json',
    }
    actual_hashes: dict[str, str] = {}
    expected_hashes = prereg.get('sha256', {})
    for rel, path in rel_paths.items():
        if not path.is_file():
            raise SystemExit(f'refused: missing freeze artifact {rel}')
        got = _sha256_file(path)
        exp_sha = expected_hashes.get(rel)
        if exp_sha and got != exp_sha:
            raise SystemExit(
                f'refused: freeze hash mismatch for {rel} (expected {exp_sha[:12]}, got {got[:12]})'
            )
        actual_hashes[rel] = got

    expected_code = prereg.get('code_sha256', {})
    code_files = {
        'd114_atomic_scheme.py': Path(__file__),
        'd112_v3_scheme.py': Path(v3.__file__),
        'closed_labelling.py': Path(cl.__file__),
        'card_rule.py': Path(card_rule.__file__),
    }
    for cname, cpath in code_files.items():
        exp_csha = expected_code.get(cname)
        if exp_csha:
            got_csha = _sha256_file(cpath)
            if got_csha != exp_csha:
                raise SystemExit(
                    f'refused: code hash mismatch for {cname} '
                    f'(expected {exp_csha[:12]}, got {got_csha[:12]})'
                )

    freeze_obj = json.loads(rel_paths['freeze.json'].read_bytes())
    for k in ('scheme.json', 'rollup_map.json', 'sections.jsonl'):
        if freeze_obj.get('sha256', {}).get(k) != actual_hashes[k]:
            raise SystemExit(f'refused: internal freeze.json hash mismatch for {k}')

    scheme = cl.check_scheme(json.loads(rel_paths['scheme.json'].read_bytes()))
    rollup_obj = json.loads(rel_paths['rollup_map.json'].read_bytes())
    config = check_dual_local_config(freeze_obj['config'])
    sections = cl.Sections(rel_paths['sections.jsonl'], scheme)
    return out_dir, scheme, rollup_obj, config, sections, freeze_obj, actual_hashes


class _TransientError(Exception):
    """Transient HTTP/timeout/connection error eligible for retry."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise _TransientError('redirect refused')


def _default_base_url() -> str:
    return (
        os.environ.get('LOCAL_LLM_BASE_URL')
        or os.environ.get('LLAMASWAP_URL')
        or DEFAULT_GATEWAY_URL
    )


def _check_local_endpoint(base_url: str) -> dict:
    try:
        check_url(base_url, NetworkPolicy.allow_remote([ALLOWED_REMOTE_HOST]))
        parts = urlsplit(base_url.strip())
        port = parts.port or (443 if parts.scheme.lower() == 'https' else 80)
    except (NetworkGuardError, ValueError) as exc:
        raise SystemExit(f'refused: non-local or invalid endpoint URL: {exc}') from None
    if parts.scheme.lower() not in ('http', 'https'):
        raise SystemExit('refused: endpoint scheme must be http or https')
    host = (parts.hostname or '').lower().rstrip('.')
    is_gateway = host == ALLOWED_REMOTE_HOST
    if is_gateway and port != ALLOWED_GATEWAY_PORT:
        raise SystemExit(f'refused: gateway must use port {ALLOWED_GATEWAY_PORT}')
    root = base_url.strip().rstrip('/')
    if root.endswith('/v1'):
        root = root[:-3]
    return {'root': root, 'v1': root + '/v1', 'host': host, 'port': port, 'is_gateway': is_gateway}


def _extract_max_model_len(payload: object, alias: str) -> int | None:
    if not isinstance(payload, dict):
        return None
    items = payload.get('data') if isinstance(payload.get('data'), list) else [payload]
    for item in items:
        if not isinstance(item, dict):
            continue
        if len(items) > 1 and item.get('id') not in (alias, None):
            continue
        for key in ('max_model_len', 'n_ctx', 'context_length'):
            val = item.get(key)
            if isinstance(val, int) and val > 0:
                return val
        meta = item.get('meta')
        if isinstance(meta, dict):
            for key in ('n_ctx_train', 'n_ctx', 'max_model_len', 'context_length'):
                val = meta.get(key)
                if isinstance(val, int) and val > 0:
                    return val
    return None


class LocalClient:
    """Local-only OpenAI-compatible client for llama-swap (c0. and c2. aliases, $0.00 USD)."""

    def __init__(self, base_url: str | None = None, env_file: Path | None = None):
        self.ep = _check_local_endpoint(base_url or _default_base_url())
        env_path = (
            env_file
            if env_file is not None
            else (DEFAULT_ENV_FILE if DEFAULT_ENV_FILE.is_file() else REPO / '.env')
        )
        self.key = zrl.read_key(env_path)
        if self.ep['is_gateway'] and not self.key:
            raise SystemExit('refused: LOCAL_LLM_API_KEY missing; cannot call local gateway')
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

    def _request(self, url: str, data: bytes | None, timeout: float) -> tuple[int, bytes]:
        check_url(url, NetworkPolicy.allow_remote([ALLOWED_REMOTE_HOST]))
        headers = {'Content-Type': 'application/json'}
        if self.key:
            headers['Authorization'] = 'Bearer ' + self.key
        req = urllib.request.Request(
            url,
            data=data,
            headers=headers,
            method='POST' if data is not None else 'GET',
        )
        try:
            with self._opener.open(req, timeout=timeout) as resp:
                return resp.status, resp.read()
        except _TransientError:
            raise
        except urllib.error.HTTPError as exc:
            raise _TransientError(f'http {exc.code}') from None
        except Exception as exc:
            kind = (
                'timeout'
                if isinstance(exc, TimeoutError) or 'timed out' in str(exc).lower()
                else 'connection'
            )
            raise _TransientError(kind) from None

    def probe_model(self, alias: str, timeout: float = 120.0) -> dict:
        if 'split' in alias.lower() or not LOCAL_CARD_RE.match(alias):
            raise SystemExit(f'refused: invalid local alias {alias!r}')
        listed = False
        max_len = None
        source = 'none'
        try:
            _, raw = self._request(self.ep['v1'] + '/models', None, timeout=30.0)
            data = json.loads(raw)
            ids = [m.get('id') for m in data.get('data', []) if isinstance(m, dict)]
            listed = alias in ids
            max_len = _extract_max_model_len(data, alias)
            if max_len is not None:
                source = '/v1/models'
        except (_TransientError, ValueError):
            pass

        try:
            _, raw = self._request(f"{self.ep['root']}/upstream/{alias}/v1/models", None, timeout=timeout)
            up_data = json.loads(raw)
            up_len = _extract_max_model_len(up_data, alias)
            if up_len is not None:
                max_len = up_len
                source = f'/upstream/{alias}/v1/models'
                listed = True
        except (_TransientError, ValueError):
            pass

        return {'alias': alias, 'listed': listed, 'max_model_len': max_len, 'source': source}

    def chat(self, alias: str, prompt: str, *, max_tokens: int, timeout: float) -> dict:
        if 'split' in alias.lower() or not LOCAL_CARD_RE.match(alias):
            raise SystemExit(f'refused: invalid local alias {alias!r}')
        body = json.dumps(
            {
                'model': alias,
                'temperature': 0,
                'max_tokens': max_tokens,
                'presence_penalty': 0,
                'messages': [{'role': 'user', 'content': prompt}],
            }
        ).encode('utf-8')
        t0 = time.monotonic()
        _, raw = self._request(self.ep['v1'] + '/chat/completions', body, timeout=timeout)
        elapsed = time.monotonic() - t0
        try:
            data = json.loads(raw)
            choice = data['choices'][0]
            content = choice['message']['content']
            if not isinstance(content, str):
                raise ValueError('content is not str')
        except (ValueError, KeyError, IndexError, TypeError):
            return {
                'text': None,
                'finish_reason': None,
                'cut': False,
                'model': None,
                'seconds': elapsed,
                'prompt_tokens': None,
                'completion_tokens': None,
            }
        text = zrl._THINK.sub('', content).strip()
        if self.key:
            text = text.replace(self.key, '[REDACTED]')
        usage = data.get('usage') if isinstance(data.get('usage'), dict) else {}
        finish_reason = choice.get('finish_reason') if isinstance(choice.get('finish_reason'), str) else None
        return {
            'text': text,
            'finish_reason': finish_reason,
            'cut': finish_reason == 'length',
            'model': data.get('model') if isinstance(data.get('model'), str) else None,
            'seconds': elapsed,
            'prompt_tokens': usage.get('prompt_tokens'),
            'completion_tokens': usage.get('completion_tokens'),
        }


def _build_jobs(sections: cl.Sections, scheme: dict, config: dict, reader: str) -> list[dict]:
    rcfg = config['readers'][0 if reader == 'A' else 1]
    tasks = ['roles', *(f'mark {k}' for k in range(1, len(scheme['marks']) + 1))]
    relabel_gate = config['gates']['relabel']
    out: list[dict] = []
    for stage in ('label', 'relabel'):
        for t_idx, task in enumerate(tasks):
            size = rcfg['roles_a_request'] if task == 'roles' else rcfg['marks_a_request']
            base_jobs = [
                (i, (start + a, start + b))
                for i, (start, end) in enumerate(sections.spans)
                for a, b in mz.chunks(end - start, size)
            ]
            if stage == 'relabel':
                pool = [k for k, (i, _) in enumerate(base_jobs) if sections.main[i]]
                again = cl.drawn(pool, cl.part_of(relabel_gate['share'], len(pool)), relabel_gate['seed'], t_idx)
                selected = [(k, base_jobs[k]) for k in again]
            else:
                selected = list(enumerate(base_jobs))
            for job_idx, (sec_idx, chunk) in selected:
                out.append(
                    {
                        'job_key': f'{stage}:{task}:{job_idx}',
                        'arm': f'{stage}:{task}',
                        'stage': stage,
                        'task': task,
                        'task_index': t_idx,
                        'job_index': job_idx,
                        'section_index': sec_idx,
                        'chunk': [chunk[0], chunk[1]],
                    }
                )
    return out


def _append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n'
    with path.open('a', encoding='utf-8') as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def _load_journal(path: Path) -> tuple[dict[str, dict], list[dict]]:
    latest: dict[str, dict] = {}
    headers: list[dict] = []
    if not path.is_file():
        return latest, headers
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get('event') == 'job' and 'job_key' in rec:
                latest[rec['job_key']] = rec
            elif rec.get('event') in ('header', 'resume'):
                headers.append(rec)
    return latest, headers


def label_reader(
    reader: str,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    prereg_path: Path = DEFAULT_PREREG,
    base_url: str | None = None,
    env_file: Path | None = None,
    backoff_base: float = 2.0,
) -> dict:
    """Run resumable local Step 2 labelling for Reader A (c0) or Reader B (c2) with F1 handling."""
    if reader not in ('A', 'B'):
        raise SystemExit(f'refused: reader must be A or B, got {reader!r}')
    out_dir, scheme, _, config, sections, _, hashes = verify_freeze(out_dir, prereg_path=prereg_path)
    run_dir = out_dir / 'run'
    rcfg = config['readers'][0 if reader == 'A' else 1]
    alias = rcfg['model']
    role_names = [r['name'] for r in scheme['roles']]
    jobs = _build_jobs(sections, scheme, config, reader)

    journal_path = run_dir / f'requests-{reader}.jsonl'
    existing, headers = _load_journal(journal_path)
    done_ok = {
        k
        for k, v in existing.items()
        if v.get('status') == 'ok' and int(v.get('unanswered', 0)) == 0
    }

    client = LocalClient(base_url=base_url, env_file=env_file)
    probe = client.probe_model(alias)
    max_model_len = probe['max_model_len']
    lease_id = _active_lease_id()

    _append_jsonl(
        journal_path,
        {
            'event': 'resume' if headers else 'header',
            'reader': reader,
            'model': alias,
            'freeze_sha256': hashes['freeze.json'],
            'max_model_len': max_model_len,
            'probe_source': probe['source'],
            'probe_listed': probe['listed'],
            'lease_id': lease_id,
            'total_jobs': len(jobs),
            'already_ok': len(done_ok),
            'ts': _utc_now(),
        },
    )

    skipped = completed_now = partial_now = errors_now = unanswered_now = cut_now = 0
    t_start = time.monotonic()

    for idx, job in enumerate(jobs, 1):
        jkey = job['job_key']
        if jkey in done_ok:
            skipped += 1
            continue

        sec_idx = job['section_index']
        chunk = (job['chunk'][0], job['chunk'][1])
        n_sent = chunk[1] - chunk[0]
        view = sections.view(sec_idx)
        if job['task'] == 'roles':
            prompt = build_role_prompt(view, chunk, scheme)
            parse_fn = lambda reply, n=n_sent: parse_roles(reply, n, role_names)
        else:
            mark = scheme['marks'][job['task_index'] - 1]
            prompt = build_mark_prompt(view, chunk, mark)
            parse_fn = lambda reply, n=n_sent: parse_marks(reply, n)

        prompt_bytes = len(prompt.encode('utf-8'))
        last_labels: list = [None] * n_sent
        last_err: str | None = None
        last_meta: dict = {}
        attempts_used = 0
        status = 'error'

        for parse_try in range(1, MAX_PARSE_ATTEMPTS + 1):
            attempts_used = parse_try
            got = None
            http_err: str | None = None
            for http_try in range(MAX_HTTP_RETRIES):
                try:
                    got = client.chat(
                        alias,
                        prompt,
                        max_tokens=rcfg['max_tokens'],
                        timeout=rcfg['timeout'],
                    )
                    http_err = None
                    break
                except _TransientError as exc:
                    http_err = str(exc)
                    if http_try + 1 < MAX_HTTP_RETRIES and backoff_base > 0:
                        time.sleep(backoff_base * (2 ** http_try))
            if got is None:
                last_err = f'transport:{http_err}'
                continue

            last_meta = got
            if got['text'] is None:
                last_err = 'empty_response'
                continue

            parsed = parse_fn(got['text'])
            last_labels = parsed
            if all(x is not None for x in parsed):
                status = 'ok'
                last_err = None
                break
            n_missing = sum(x is None for x in parsed)
            last_err = f'incomplete_parse:{n_missing}/{n_sent}'

        n_unans = sum(x is None for x in last_labels)
        if status == 'ok' and n_unans > 0:
            status = 'partial'
        elif status != 'ok':
            status = 'partial' if any(x is not None for x in last_labels) else 'error'

        unanswered_now += n_unans
        is_cut = bool(last_meta.get('cut', False))
        if is_cut:
            cut_now += 1
        if status == 'ok':
            completed_now += 1
        elif status == 'partial':
            partial_now += 1
        else:
            errors_now += 1

        _append_jsonl(
            journal_path,
            {
                'event': 'job',
                'reader': reader,
                'model': alias,
                'returned_model': last_meta.get('model'),
                'job_key': jkey,
                'arm': job['arm'],
                'stage': job['stage'],
                'task': job['task'],
                'job_index': job['job_index'],
                'section_index': sec_idx,
                'chunk': job['chunk'],
                'status': status,
                'error': last_err,
                'attempts': attempts_used,
                'labels': last_labels,
                'unanswered': n_unans,
                'finish_reason': last_meta.get('finish_reason'),
                'cut': is_cut,
                'seconds': round(float(last_meta.get('seconds', 0.0)), 4),
                'prompt_bytes': prompt_bytes,
                'prompt_tokens': last_meta.get('prompt_tokens'),
                'completion_tokens': last_meta.get('completion_tokens'),
                'max_model_len': max_model_len,
                'lease_id': lease_id,
                'ts': _utc_now(),
            },
        )

        processed_now = completed_now + partial_now + errors_now
        if processed_now > 0 and (processed_now % 25 == 0 or idx == len(jobs)):
            elapsed = time.monotonic() - t_start
            print(
                f'[MV-71 label {reader}] progress={skipped + processed_now}/{len(jobs)} '
                f'new_ok={completed_now} new_partial={partial_now} new_err={errors_now} '
                f'cut={cut_now} elapsed={elapsed:.1f}s',
                file=sys.stderr,
                flush=True,
            )

    final_latest, _ = _load_journal(journal_path)
    total_ok = sum(1 for v in final_latest.values() if v.get('status') == 'ok')
    total_partial = sum(1 for v in final_latest.values() if v.get('status') == 'partial')
    total_err = sum(1 for v in final_latest.values() if v.get('status') not in ('ok', 'partial'))
    return {
        'row': 'MV-71-step2',
        'stage': 'label',
        'reader': reader,
        'model': alias,
        'lease_id': lease_id,
        'max_model_len': max_model_len,
        'total_jobs': len(jobs),
        'completed': total_ok,
        'partial': total_partial,
        'errors': total_err,
        'skipped_existing': skipped,
        'new_completed': completed_now,
        'new_partial': partial_now,
        'new_errors': errors_now,
        'unanswered_new': unanswered_now,
        'cut_new': cut_now,
        'elapsed_seconds': round(time.monotonic() - t_start, 2),
        'journal_sha256': _sha256_file(journal_path),
    }


# --- Statistics, Paired Cluster Bootstrap, & Pre-Registered Verdict Evaluation -----------------------------------

def _binary_kappa(both_yes: float, a_yes: float, b_yes: float, n: float) -> float | None:
    if n <= 0:
        return None
    chance = a_yes * b_yes + (n - a_yes) * (n - b_yes)
    denom = n * n - chance
    if denom == 0:
        return None
    agree = n - a_yes - b_yes + 2.0 * both_yes
    val = (n * agree - chance) / denom
    return float(val) if math.isfinite(val) else None


def _multiclass_kappa(mat: np.ndarray) -> float | None:
    n = float(mat.sum())
    if n <= 0:
        return None
    po = float(np.trace(mat)) / n
    pe = float(np.dot(mat.sum(axis=1), mat.sum(axis=0))) / (n * n)
    if pe >= 1.0:
        return None
    val = (po - pe) / (1.0 - pe)
    return float(val) if math.isfinite(val) else None


def _percentile_ci(samples: list[float | None], ci: float = 0.95) -> tuple[list[float] | None, int]:
    total = len(samples)
    valid = [x for x in samples if x is not None and math.isfinite(x)]
    left_out = total - len(valid)
    if not valid:
        return None, left_out
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.percentile(valid, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return [round(float(lo), 4), round(float(hi), 4)], left_out


def _doc_bootstrap_weights(docs: list[str], resamples: int, seed: int) -> tuple[list[str], np.ndarray]:
    unique_docs = sorted(set(docs))
    n_docs = len(unique_docs)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_docs, size=(resamples, n_docs))
    weights = np.array([np.bincount(d, minlength=n_docs) for d in draws], dtype=float)
    return unique_docs, weights


def _evaluate_table_rows(
    table_rows: list[dict],
    role_names: list[str],
    mark_names: list[str],
    *,
    unique_docs: list[str],
    weights: np.ndarray,
    ci_level: float = 0.95,
    kappa_bar: float = 0.60,
    outside_bar: float = 0.25,
) -> dict:
    """Compute overall role kappa, per-role kappa, outside share, per-mark kappa, and bootstrap series."""
    all_roles = ['other', *role_names]
    role_to_idx = {name: i for i, name in enumerate(all_roles)}
    doc_to_idx = {d: i for i, d in enumerate(unique_docs)}
    n_docs = len(unique_docs)
    n_total = len(table_rows)

    doc_idx = np.array([doc_to_idx[r['doc']] for r in table_rows], dtype=int)
    ra = np.array(
        [-1 if r['role']['A'] is None else role_to_idx[r['role']['A']] for r in table_rows],
        dtype=int,
    )
    rb = np.array(
        [-1 if r['role']['B'] is None else role_to_idx[r['role']['B']] for r in table_rows],
        dtype=int,
    )
    both_role = (ra >= 0) & (rb >= 0)

    n_classes = len(all_roles)
    doc_conf = np.zeros((n_docs, n_classes, n_classes), dtype=float)
    for k in range(n_total):
        if both_role[k]:
            doc_conf[doc_idx[k], ra[k], rb[k]] += 1.0
    total_conf = doc_conf.sum(axis=0)

    overall_k = _multiclass_kappa(total_conf)
    boot_overall = [_multiclass_kappa(np.tensordot(w, doc_conf, axes=(0, 0))) for w in weights]
    overall_ci, overall_lo = _percentile_ci(boot_overall, ci_level)

    roles_report = []
    boot_roles: dict[str, list[float | None]] = {}
    for r_id, r_name in enumerate(role_names, 1):
        a_is = (ra == r_id) & both_role
        b_is = (rb == r_id) & both_role
        ab = a_is & b_is
        dc = np.zeros((n_docs, 4), dtype=float)
        for d in range(n_docs):
            m = doc_idx == d
            dc[d, 0] = float(np.sum(ab & m))
            dc[d, 1] = float(np.sum(a_is & m))
            dc[d, 2] = float(np.sum(b_is & m))
            dc[d, 3] = float(np.sum(both_role & m))
        tot = dc.sum(axis=0)
        k_val = _binary_kappa(tot[0], tot[1], tot[2], tot[3])
        b_series = [_binary_kappa(*(w @ dc)) for w in weights]
        boot_roles[r_name] = b_series
        ci_val, left_out = _percentile_ci(b_series, ci_level)
        sa = float(tot[1] / tot[3]) if tot[3] > 0 else None
        sb = float(tot[2] / tot[3]) if tot[3] > 0 else None
        ms = (sa + sb) / 2.0 if sa is not None and sb is not None else None
        roles_report.append(
            {
                'number': r_id,
                'name': r_name,
                'n_both': int(tot[3]),
                'both_yes': int(tot[0]),
                'a_only': int(tot[1] - tot[0]),
                'b_only': int(tot[2] - tot[0]),
                'share_A': round(sa, 4) if sa is not None else None,
                'share_B': round(sb, 4) if sb is not None else None,
                'mean_share': round(ms, 4) if ms is not None else None,
                'kappa': round(k_val, 4) if k_val is not None else None,
                'kappa_ci_95': ci_val,
                'bootstrap_left_out': left_out,
                'holds_kappa': k_val is not None and k_val >= kappa_bar,
            }
        )

    a_other = (ra == 0) & both_role
    b_other = (rb == 0) & both_role
    both_other_mask = a_other & b_other
    a_other_b_role_mask = a_other & (~b_other) & both_role
    a_role_b_other_mask = (~a_other) & b_other & both_role
    both_assigned_mask = (~a_other) & (~b_other) & both_role
    n_both_roles = int(np.sum(both_role))
    out_a = float(np.sum(a_other) / n_both_roles) if n_both_roles else None
    out_b = float(np.sum(b_other) / n_both_roles) if n_both_roles else None
    mean_out = (out_a + out_b) / 2.0 if out_a is not None and out_b is not None else None

    dc_out = np.zeros((n_docs, 3), dtype=float)
    for d in range(n_docs):
        m = doc_idx == d
        dc_out[d, 0] = float(np.sum(a_other & m))
        dc_out[d, 1] = float(np.sum(b_other & m))
        dc_out[d, 2] = float(np.sum(both_role & m))
    boot_out = [
        float((s[0] + s[1]) / (2.0 * s[2])) if (s := w @ dc_out)[2] > 0 else None
        for w in weights
    ]
    out_ci, out_lo = _percentile_ci(boot_out, ci_level)
    both_assigned_share = float(np.sum(both_assigned_mask) / n_both_roles) if n_both_roles else None

    outside_report = {
        'n_both': n_both_roles,
        'share_A': round(out_a, 4) if out_a is not None else None,
        'share_B': round(out_b, 4) if out_b is not None else None,
        'mean_share': round(mean_out, 4) if mean_out is not None else None,
        'mean_ci_95': out_ci,
        'bootstrap_left_out': out_lo,
        'both_assigned_role': int(np.sum(both_assigned_mask)),
        'both_assigned_share': round(both_assigned_share, 4) if both_assigned_share is not None else None,
        'both_other': int(np.sum(both_other_mask)),
        'a_other_b_role': int(np.sum(a_other_b_role_mask)),
        'a_role_b_other': int(np.sum(a_role_b_other_mask)),
        'target_max': outside_bar,
        'holds_target': (
            out_a is not None and out_b is not None and out_a <= outside_bar and out_b <= outside_bar
        ),
    }

    pairs_list = []
    for i in range(n_classes):
        for j in range(i + 1, n_classes):
            ij = int(total_conf[i, j])
            ji = int(total_conf[j, i])
            if ij + ji > 0:
                pairs_list.append(
                    {
                        'role_1': all_roles[i],
                        'role_2': all_roles[j],
                        'total': ij + ji,
                        'a_as_1_b_as_2': ij,
                        'a_as_2_b_as_1': ji,
                    }
                )
    pairs_list.sort(key=lambda x: (-x['total'], x['role_1'], x['role_2']))

    marks_report = []
    boot_marks: dict[str, list[float | None]] = {}
    for m_idx, m_name in enumerate(mark_names, 1):
        ma = np.array([r['marks'][m_name]['A'] or '' for r in table_rows], dtype=object)
        mb = np.array([r['marks'][m_name]['B'] or '' for r in table_rows], dtype=object)
        in_a = (ma == 'yes') | (ma == 'no')
        in_b = (mb == 'yes') | (mb == 'no')
        both_m = in_a & in_b
        ya = (ma == 'yes') & both_m
        yb = (mb == 'yes') & both_m
        ab = ya & yb

        dc = np.zeros((n_docs, 4), dtype=float)
        for d in range(n_docs):
            m = doc_idx == d
            dc[d, 0] = float(np.sum(ab & m))
            dc[d, 1] = float(np.sum(ya & m))
            dc[d, 2] = float(np.sum(yb & m))
            dc[d, 3] = float(np.sum(both_m & m))
        tot = dc.sum(axis=0)
        k_val = _binary_kappa(tot[0], tot[1], tot[2], tot[3])
        b_series = [_binary_kappa(*(w @ dc)) for w in weights]
        boot_marks[m_name] = b_series
        ci_val, left_out = _percentile_ci(b_series, ci_level)

        na_own = int(np.sum(in_a))
        nb_own = int(np.sum(in_b))
        sa = float(np.sum(ma == 'yes') / na_own) if na_own > 0 else None
        sb = float(np.sum(mb == 'yes') / nb_own) if nb_own > 0 else None
        ms = (sa + sb) / 2.0 if sa is not None and sb is not None else None

        marks_report.append(
            {
                'number': m_idx,
                'name': m_name,
                'n_both': int(tot[3]),
                'both_yes': int(tot[0]),
                'a_yes_b_no': int(tot[1] - tot[0]),
                'a_no_b_yes': int(tot[2] - tot[0]),
                'unsure_A': int(np.sum(ma == 'unsure')),
                'unsure_B': int(np.sum(mb == 'unsure')),
                'share_A': round(sa, 4) if sa is not None else None,
                'share_B': round(sb, 4) if sb is not None else None,
                'mean_share': round(ms, 4) if ms is not None else None,
                'kappa': round(k_val, 4) if k_val is not None else None,
                'kappa_ci_95': ci_val,
                'bootstrap_left_out': left_out,
                'holds_kappa': k_val is not None and k_val >= kappa_bar,
            }
        )

    valid_mark_kappas = [m['kappa'] for m in marks_report if m['kappa'] is not None]
    mean_mark_k = float(np.mean(valid_mark_kappas)) if valid_mark_kappas else None

    return {
        'overall_role_kappa': {
            'kappa': round(overall_k, 4) if overall_k is not None else None,
            'raw_kappa': overall_k,
            'kappa_ci_95': overall_ci,
            'bootstrap_left_out': overall_lo,
            'n_both': n_both_roles,
        },
        'outside': outside_report | {'raw_mean_share': mean_out},
        'roles': roles_report,
        'roles_passing_kappa': sum(1 for r in roles_report if r['holds_kappa']),
        'marks': marks_report,
        'marks_passing_kappa': sum(1 for m in marks_report if m['holds_kappa']),
        'mean_mark_kappa': round(mean_mark_k, 4) if mean_mark_k is not None else None,
        'confusion': {
            'labels': all_roles,
            'matrix': [[int(x) for x in row] for row in total_conf.tolist()],
            'top_pairs': pairs_list[:15],
        },
        '_boot': {
            'overall_role': boot_overall,
            'outside_mean': boot_out,
            'roles': boot_roles,
            'marks': boot_marks,
        },
    }


def rollup_atomic_table_rows(atomic_rows: list[dict]) -> list[dict]:
    """Deterministically roll up MV-71 atomic sentence rows onto MV-67 v3's 8 roles + 9 marks."""
    rolled: list[dict] = []
    for row in atomic_rows:
        ra = rollup_role(row['role']['A'])
        rb = rollup_role(row['role']['B'])
        atomic_a_marks = {k: v['A'] for k, v in row['marks'].items()}
        atomic_b_marks = {k: v['B'] for k, v in row['marks'].items()}
        parent_a_marks = rollup_marks_for_reader(atomic_a_marks)
        parent_b_marks = rollup_marks_for_reader(atomic_b_marks)
        rolled.append(
            {
                'doc': row['doc'],
                'section': row['section'],
                'sentence': row['sentence'],
                'area': row['area'],
                'role': {'A': ra, 'B': rb, 'soft': cl.soft_role(ra, rb)},
                'marks': {
                    m_name: {
                        'A': parent_a_marks[m_name],
                        'B': parent_b_marks[m_name],
                        'soft': cl.soft_mark(parent_a_marks[m_name], parent_b_marks[m_name]),
                    }
                    for m_name in PARENT_TO_MARKS
                },
            }
        )
    return rolled


def _strip_card_prefix(alias: str) -> str:
    return re.sub(r'^[ac]\d+\.', '', alias or '')


def _paired_diff_ci(
    series_new: list[float | None],
    series_old: list[float | None],
    ci_level: float = 0.95,
) -> tuple[list[float] | None, int]:
    diffs: list[float | None] = []
    for a, b in zip(series_new, series_old):
        if a is None or b is None or not (math.isfinite(a) and math.isfinite(b)):
            diffs.append(None)
        else:
            diffs.append(a - b)
    return _percentile_ci(diffs, ci_level)


def compute_paired_comparison(
    mv71_atomic_rows: list[dict],
    mv67_rows: list[dict],
    *,
    resamples: int = 2000,
    seed: int = 67001,
    ci_level: float = 0.95,
    kappa_bar: float = 0.60,
    outside_bar: float = 0.25,
    mv71_models: dict[str, str] | None = None,
    mv67_models: dict[str, str] | None = None,
) -> dict:
    """Compute atomic metrics, rolled-up parent metrics, and paired 14-doc bootstrap deltas vs MV-67 v3."""
    if len(mv71_atomic_rows) != len(mv67_rows):
        raise ValueError(
            f'sentence population mismatch: MV-71 has {len(mv71_atomic_rows)}, MV-67 has {len(mv67_rows)}'
        )
    for idx, (r71, r67) in enumerate(zip(mv71_atomic_rows, mv67_rows)):
        key71 = (r71['doc'], r71['section'], r71['sentence'])
        key67 = (r67['doc'], r67['section'], r67['sentence'])
        if key71 != key67:
            raise ValueError(f'sentence alignment mismatch at row {idx}: {key71} != {key67}')

    scheme = build_atomic_scheme()
    v3_scheme = v3.build_v3_scheme()
    atomic_role_names = [r['name'] for r in scheme['roles']]
    atomic_mark_names = [m['name'] for m in scheme['marks']]
    parent_role_names = [r['name'] for r in v3_scheme['roles']]
    parent_mark_names = [m['name'] for m in v3_scheme['marks']]

    docs = [r['doc'] for r in mv71_atomic_rows]
    unique_docs, weights = _doc_bootstrap_weights(docs, resamples, seed)

    rolled_rows = rollup_atomic_table_rows(mv71_atomic_rows)

    atomic_eval = _evaluate_table_rows(
        mv71_atomic_rows,
        atomic_role_names,
        atomic_mark_names,
        unique_docs=unique_docs,
        weights=weights,
        ci_level=ci_level,
        kappa_bar=kappa_bar,
        outside_bar=outside_bar,
    )
    rolled_eval = _evaluate_table_rows(
        rolled_rows,
        parent_role_names,
        parent_mark_names,
        unique_docs=unique_docs,
        weights=weights,
        ci_level=ci_level,
        kappa_bar=kappa_bar,
        outside_bar=outside_bar,
    )
    mv67_eval = _evaluate_table_rows(
        mv67_rows,
        parent_role_names,
        parent_mark_names,
        unique_docs=unique_docs,
        weights=weights,
        ci_level=ci_level,
        kappa_bar=kappa_bar,
        outside_bar=outside_bar,
    )

    # Paired deltas: MV-71 rolled-up minus MV-67 v3 on the exact same document-cluster draws
    rk_new = rolled_eval['overall_role_kappa']['raw_kappa']
    rk_old = mv67_eval['overall_role_kappa']['raw_kappa']
    rk_delta = round(rk_new - rk_old, 4) if (rk_new is not None and rk_old is not None) else None
    rk_delta_ci, rk_delta_lo = _paired_diff_ci(
        rolled_eval['_boot']['overall_role'],
        mv67_eval['_boot']['overall_role'],
        ci_level,
    )

    ak_new = atomic_eval['overall_role_kappa']['raw_kappa']
    ak_delta = round(ak_new - rk_old, 4) if (ak_new is not None and rk_old is not None) else None
    ak_delta_ci, ak_delta_lo = _paired_diff_ci(
        atomic_eval['_boot']['overall_role'],
        mv67_eval['_boot']['overall_role'],
        ci_level,
    )

    out_new = rolled_eval['outside']['raw_mean_share']
    out_old = mv67_eval['outside']['raw_mean_share']
    out_delta = round(out_new - out_old, 4) if (out_new is not None and out_old is not None) else None
    out_delta_ci, out_delta_lo = _paired_diff_ci(
        rolled_eval['_boot']['outside_mean'],
        mv67_eval['_boot']['outside_mean'],
        ci_level,
    )

    role_deltas = []
    rolled_roles_by_name = {r['name']: r for r in rolled_eval['roles']}
    mv67_roles_by_name = {r['name']: r for r in mv67_eval['roles']}
    for p_name in parent_role_names:
        r_n = rolled_roles_by_name[p_name]
        r_o = mv67_roles_by_name[p_name]
        kn = r_n['kappa']
        ko = r_o['kappa']
        d_ci, d_lo = _paired_diff_ci(
            rolled_eval['_boot']['roles'][p_name],
            mv67_eval['_boot']['roles'][p_name],
            ci_level,
        )
        role_deltas.append(
            {
                'name': p_name,
                'atomic_children': PARENT_TO_ROLES[p_name],
                'mv71_rolled_up_kappa': kn,
                'mv67_v3_kappa': ko,
                'delta_kappa': round(kn - ko, 4) if (kn is not None and ko is not None) else None,
                'delta_ci_95': d_ci,
                'bootstrap_left_out': d_lo,
            }
        )

    mark_deltas = []
    rolled_marks_by_name = {m['name']: m for m in rolled_eval['marks']}
    mv67_marks_by_name = {m['name']: m for m in mv67_eval['marks']}
    for p_name in parent_mark_names:
        m_n = rolled_marks_by_name[p_name]
        m_o = mv67_marks_by_name[p_name]
        kn = m_n['kappa']
        ko = m_o['kappa']
        d_ci, d_lo = _paired_diff_ci(
            rolled_eval['_boot']['marks'][p_name],
            mv67_eval['_boot']['marks'][p_name],
            ci_level,
        )
        mark_deltas.append(
            {
                'name': p_name,
                'atomic_children': PARENT_TO_MARKS[p_name],
                'mv71_rolled_up_kappa': kn,
                'mv67_v3_kappa': ko,
                'delta_kappa': round(kn - ko, 4) if (kn is not None and ko is not None) else None,
                'delta_ci_95': d_ci,
                'bootstrap_left_out': d_lo,
            }
        )

    # Within-model role consistency across MV-71 rolled-up vs MV-67 v3 (aligned by model family)
    mv71_models = mv71_models or {'A': READER_A_MODEL, 'B': READER_B_MODEL}
    mv67_models = mv67_models or {'A': 'c0.gemma-26b', 'B': 'c2.qwen3.8-27b-hq'}
    fam71 = {_strip_card_prefix(v): k for k, v in mv71_models.items()}
    fam67 = {_strip_card_prefix(v): k for k, v in mv67_models.items()}
    within_model_shift: dict[str, dict] = {}
    for fam in sorted(set(fam71) & set(fam67)):
        k71 = fam71[fam]
        k67 = fam67[fam]
        pairs = [
            (r_new['role'][k71], r_old['role'][k67])
            for r_new, r_old in zip(rolled_rows, mv67_rows)
            if r_new['role'][k71] is not None and r_old['role'][k67] is not None
        ]
        same = sum(1 for a, b in pairs if a == b)
        within_model_shift[fam] = {
            'mv71_reader': k71,
            'mv67_reader': k67,
            'n_compared': len(pairs),
            'same_parent_role': same,
            'agreement_share': round(same / len(pairs), 4) if pairs else None,
        }

    for blk in (atomic_eval, rolled_eval, mv67_eval):
        blk.pop('_boot', None)
        blk['overall_role_kappa'].pop('raw_kappa', None)
        blk['outside'].pop('raw_mean_share', None)

    return {
        'population': {
            'sentences': len(mv71_atomic_rows),
            'documents': len(unique_docs),
            'bootstrap_resamples': resamples,
            'bootstrap_seed': seed,
            'bootstrap_unit': 'whole_document',
            'bootstrap_ci': ci_level,
        },
        'atomic': atomic_eval,
        'rolled_up': rolled_eval,
        'mv67_v3': mv67_eval,
        'deltas': {
            'overall_role_kappa': {
                'mv71_rolled_up': rolled_eval['overall_role_kappa']['kappa'],
                'mv67_v3': mv67_eval['overall_role_kappa']['kappa'],
                'delta': rk_delta,
                'delta_ci_95': rk_delta_ci,
                'bootstrap_left_out': rk_delta_lo,
            },
            'atomic_vs_mv67_overall_role_kappa': {
                'mv71_atomic': atomic_eval['overall_role_kappa']['kappa'],
                'mv67_v3': mv67_eval['overall_role_kappa']['kappa'],
                'delta': ak_delta,
                'delta_ci_95': ak_delta_ci,
                'bootstrap_left_out': ak_delta_lo,
            },
            'outside_mean_share': {
                'mv71': rolled_eval['outside']['mean_share'],
                'mv67_v3': mv67_eval['outside']['mean_share'],
                'delta': out_delta,
                'delta_ci_95': out_delta_ci,
                'bootstrap_left_out': out_delta_lo,
            },
            'roles': role_deltas,
            'marks': mark_deltas,
        },
        'within_model_shift': within_model_shift,
        'rolled_rows': rolled_rows,
    }


def evaluate_verdict(
    *,
    total_sentences: int,
    n_both_roles: int,
    relabel_summary: dict,
    outside_A: float | None,
    outside_B: float | None,
    outside_mean: float | None,
    atomic_overall_role_kappa: float | None,
    atomic_roles_kappas: dict[str, float | None],
    atomic_marks_kappas: dict[str, float | None],
    rolled_up_overall_role_kappa: float | None,
    rolled_up_roles_passing: int,
    rolled_up_marks_passing: int,
    rolled_up_mean_mark_kappa: float | None,
    mv67_baseline: dict = MV67_AUDITED_BASELINE,
) -> dict:
    """Mechanically evaluate the pre-registered D-034 / D-114 verdict criteria."""
    answered_share = (n_both_roles / total_sentences) if total_sentences > 0 else 0.0
    relabel_ok = bool(
        relabel_summary.get('A', {}).get('holds') and relabel_summary.get('B', {}).get('holds')
    )
    metrics_present = all(
        x is not None
        for x in (
            outside_A,
            outside_B,
            outside_mean,
            atomic_overall_role_kappa,
            rolled_up_overall_role_kappa,
            rolled_up_mean_mark_kappa,
        )
    )
    if answered_share < 0.95 or not relabel_ok or not metrics_present:
        return {
            'verdict': 'invalid_run',
            'answered_role_share': round(answered_share, 4),
            'relabel_holds': relabel_ok,
            'metrics_present': metrics_present,
        }

    base_role_k = float(mv67_baseline['overall_role_kappa'])
    base_out = float(mv67_baseline['outside_mean_share'])
    base_roles_pass = int(mv67_baseline['roles_passing_kappa'])
    base_marks_pass = int(mv67_baseline['marks_passing_kappa'])
    base_mean_mark_k = float(mv67_baseline['mean_mark_kappa'])

    delta_rolled_role_k = float(rolled_up_overall_role_kappa) - base_role_k
    delta_out = float(outside_mean) - base_out
    delta_mean_mark_k = float(rolled_up_mean_mark_kappa) - base_mean_mark_k

    atomic_roles_060 = sum(
        1 for k in atomic_roles_kappas.values() if k is not None and k >= 0.60
    )
    atomic_marks_060 = sum(
        1 for k in atomic_marks_kappas.values() if k is not None and k >= 0.60
    )
    split_children_055 = sum(
        1
        for name in SPLIT_CHILD_ROLES
        if atomic_roles_kappas.get(name) is not None and float(atomic_roles_kappas[name]) >= 0.55
    )

    v1_coverage = (
        float(outside_mean) <= base_out + 0.0200
        and float(outside_A) <= 0.25
        and float(outside_B) <= 0.25
    )
    v2_rolled_roles = (delta_rolled_role_k >= 0.0200) or (
        delta_rolled_role_k >= 0.0 and rolled_up_roles_passing >= base_roles_pass + 1
    )
    v3_atomic_roles = float(atomic_overall_role_kappa) >= 0.6000 and atomic_roles_060 >= 9
    v4_marks = (rolled_up_marks_passing >= base_marks_pass + 1) or (
        delta_mean_mark_k >= 0.0200
        and rolled_up_marks_passing >= base_marks_pass
        and atomic_marks_060 >= 8
    )

    f1_role_drop = delta_rolled_role_k < -0.0100 and rolled_up_roles_passing <= base_roles_pass
    f2_atomic_collapse = float(atomic_overall_role_kappa) < 0.5500 or split_children_055 < 4
    f3_coverage_break = delta_out > 0.0500
    f4_no_advance = (
        delta_rolled_role_k <= 0.0
        and rolled_up_roles_passing <= base_roles_pass
        and rolled_up_marks_passing <= base_marks_pass
        and float(atomic_overall_role_kappa) <= base_role_k
    )

    if v1_coverage and v2_rolled_roles and v3_atomic_roles and v4_marks:
        verdict = 'supports atomic hypothesis'
    elif f1_role_drop or f2_atomic_collapse or f3_coverage_break or f4_no_advance:
        verdict = 'does not support atomic hypothesis'
    else:
        verdict = 'mixed / trade-off'

    return {
        'verdict': verdict,
        'checks': {
            'V1_coverage_preserved': v1_coverage,
            'V2_rolled_up_roles_improved': v2_rolled_roles,
            'V3_atomic_roles_reliable': v3_atomic_roles,
            'V4_marks_improved': v4_marks,
            'F1_rolled_up_role_degradation': f1_role_drop,
            'F2_atomic_granularity_collapse': f2_atomic_collapse,
            'F3_coverage_breakdown': f3_coverage_break,
            'F4_no_metric_advance': f4_no_advance,
        },
        'summary_figures': {
            'delta_rolled_up_overall_role_kappa': round(delta_rolled_role_k, 4),
            'delta_outside_mean_share': round(delta_out, 4),
            'delta_rolled_up_mean_mark_kappa': round(delta_mean_mark_k, 4),
            'atomic_roles_passing_060': atomic_roles_060,
            'atomic_marks_passing_060': atomic_marks_060,
            'split_child_roles_at_055': split_children_055,
        },
    }


def read_atomic_report(
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    prereg_path: Path = DEFAULT_PREREG,
) -> dict:
    """Aggregate Step 2 journals into ``run/table.jsonl`` and ``run/report.json`` (atomic metrics)."""
    out_dir, scheme, _, config, sections, _, hashes = verify_freeze(out_dir, prereg_path=prereg_path)
    run_dir = out_dir / 'run'
    role_names = [r['name'] for r in scheme['roles']]
    all_role_labels = ['other', *role_names]
    mark_names = [m['name'] for m in scheme['marks']]
    tasks = ['roles', *(f'mark {k}' for k in range(1, len(mark_names) + 1))]

    journals: dict[str, dict[str, dict]] = {}
    journal_headers: dict[str, list[dict]] = {}
    journal_hashes: dict[str, str] = {}
    for reader in ('A', 'B'):
        jpath = run_dir / f'requests-{reader}.jsonl'
        if not jpath.is_file():
            raise SystemExit(f'refused: missing journal requests-{reader}.jsonl')
        journals[reader], journal_headers[reader] = _load_journal(jpath)
        journal_hashes[reader] = _sha256_file(jpath)

    rows = [(i, j) for i, span in enumerate(sections.spans) for j in range(*span)]
    row_index = {pos: idx for idx, pos in enumerate(rows)}
    n_total = len(rows)
    docs = [sections.keys[i][0] for i, _ in rows]
    areas = [sections.areas[i] for i, _ in rows]

    answers: dict[str, dict[str, list]] = {
        reader: {task: [None] * n_total for task in tasks} for reader in ('A', 'B')
    }
    relabel_pairs: dict[str, dict[str, list[tuple]]] = {
        reader: {task: [] for task in tasks} for reader in ('A', 'B')
    }
    req_stats: dict[str, dict] = {}

    for reader in ('A', 'B'):
        jobs = _build_jobs(sections, scheme, config, reader)
        jmap = journals[reader]
        ok_cnt = partial_cnt = err_cnt = attempts_sum = unans_sum = cut_cnt = 0
        sec_sum = 0.0
        max_prompt_bytes = 0
        max_prompt_tokens: int | None = None
        finish_reasons: Counter[str] = Counter()
        returned_models: set[str] = set()
        lease_ids: set[str] = set()
        max_len = None
        for h in journal_headers[reader]:
            if h.get('max_model_len') is not None:
                max_len = h['max_model_len']
            if h.get('lease_id'):
                lease_ids.add(h['lease_id'])

        for job in jobs:
            rec = jmap.get(job['job_key'])
            sec_idx = job['section_index']
            start, end = job['chunk']
            n_chunk = end - start
            if rec is None:
                err_cnt += 1
                unans_sum += n_chunk
                labels = [None] * n_chunk
            else:
                st = rec.get('status')
                if st == 'ok':
                    ok_cnt += 1
                elif st == 'partial':
                    partial_cnt += 1
                else:
                    err_cnt += 1
                attempts_sum += int(rec.get('attempts', 0))
                sec_sum += float(rec.get('seconds', 0.0))
                unans_sum += int(rec.get('unanswered', 0))
                if rec.get('cut'):
                    cut_cnt += 1
                fr = rec.get('finish_reason')
                if fr is not None:
                    finish_reasons[str(fr)] += 1
                pb_val = rec.get('prompt_bytes')
                if isinstance(pb_val, int) and pb_val > max_prompt_bytes:
                    max_prompt_bytes = pb_val
                pt_val = rec.get('prompt_tokens')
                if isinstance(pt_val, int):
                    max_prompt_tokens = (
                        pt_val if max_prompt_tokens is None else max(max_prompt_tokens, pt_val)
                    )
                if rec.get('returned_model'):
                    returned_models.add(rec['returned_model'])
                if rec.get('lease_id'):
                    lease_ids.add(rec['lease_id'])
                if rec.get('max_model_len') is not None:
                    max_len = rec['max_model_len']
                labels = rec.get('labels', [None] * n_chunk)

            if job['stage'] == 'label':
                for offset, val in enumerate(labels):
                    answers[reader][job['task']][row_index[(sec_idx, start + offset)]] = val
            else:
                for offset, val in enumerate(labels):
                    first_val = answers[reader][job['task']][row_index[(sec_idx, start + offset)]]
                    relabel_pairs[reader][job['task']].append((first_val, val))

        req_stats[reader] = {
            'model': config['readers'][0 if reader == 'A' else 1]['model'],
            'total_jobs': len(jobs),
            'ok': ok_cnt,
            'partial': partial_cnt,
            'errors': err_cnt,
            'total_attempts': attempts_sum,
            'unanswered_sentences': unans_sum,
            'cut_count': cut_cnt,
            'finish_reasons': dict(sorted(finish_reasons.items())),
            'max_prompt_bytes': max_prompt_bytes,
            'max_prompt_tokens': max_prompt_tokens,
            'total_seconds': round(sec_sum, 2),
            'max_model_len': max_len,
            'returned_models': sorted(returned_models),
            'lease_ids': sorted(lease_ids),
            'journal_sha256': journal_hashes[reader],
        }

    relabel_bar = float(config['gates']['relabel']['least'])
    relabel_tasks: dict[str, list[dict]] = {'A': [], 'B': []}
    relabel_summary: dict[str, dict] = {}
    for reader in ('A', 'B'):
        tot_pairs = tot_comp = tot_same = 0
        for task in tasks:
            ps = relabel_pairs[reader][task]
            full = [p for p in ps if p[0] is not None and p[1] is not None]
            same = sum(1 for a, b in full if a == b)
            share = same / len(ps) if ps else None
            tot_pairs += len(ps)
            tot_comp += len(full)
            tot_same += same
            relabel_tasks[reader].append(
                {
                    'task': task,
                    'total': len(ps),
                    'compared': len(full),
                    'identical': same,
                    'unanswered': len(ps) - len(full),
                    'share': round(share, 4) if share is not None else None,
                    'holds': bool(full) and share is not None and share >= relabel_bar,
                }
            )
        micro = tot_same / tot_pairs if tot_pairs > 0 else None
        relabel_summary[reader] = {
            'total': tot_pairs,
            'compared': tot_comp,
            'identical': tot_same,
            'unanswered': tot_pairs - tot_comp,
            'micro_share': round(micro, 4) if micro is not None else None,
            'all_tasks_hold': all(t['holds'] for t in relabel_tasks[reader]),
            'holds': micro is not None and micro >= relabel_bar,
            'bar': relabel_bar,
        }

    table_rows: list[dict] = []
    table_path = run_dir / 'table.jsonl'
    table_part = table_path.with_name(table_path.name + '.part')
    table_part.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with table_part.open('w', encoding='utf-8') as out_f:
        for n, (sec_idx, sent_idx) in enumerate(rows):
            a_r = answers['A']['roles'][n]
            b_r = answers['B']['roles'][n]
            a_name = None if a_r is None else all_role_labels[a_r]
            b_name = None if b_r is None else all_role_labels[b_r]
            line_obj = {
                'doc': docs[n],
                'section': sections.keys[sec_idx][1],
                'sentence': sent_idx,
                'area': areas[n],
                'role': {'A': a_name, 'B': b_name, 'soft': cl.soft_role(a_name, b_name)},
                'marks': {
                    m_name: {
                        'A': answers['A'][f'mark {m_idx}'][n],
                        'B': answers['B'][f'mark {m_idx}'][n],
                        'soft': cl.soft_mark(
                            answers['A'][f'mark {m_idx}'][n],
                            answers['B'][f'mark {m_idx}'][n],
                        ),
                    }
                    for m_idx, m_name in enumerate(mark_names, 1)
                },
            }
            table_rows.append(line_obj)
            out_f.write(json.dumps(line_obj, ensure_ascii=False, allow_nan=False) + '\n')
        out_f.flush()
        os.fsync(out_f.fileno())
    os.chmod(table_part, 0o600)
    os.replace(table_part, table_path)
    table_sha = _sha256_file(table_path)

    boot_cfg = config['gates']['bootstrap']
    resamples = int(boot_cfg['resamples'])
    seed = int(boot_cfg['seed'])
    ci_level = float(boot_cfg['ci'])
    unique_docs, weights = _doc_bootstrap_weights(docs, resamples, seed)
    eval_res = _evaluate_table_rows(
        table_rows,
        role_names,
        mark_names,
        unique_docs=unique_docs,
        weights=weights,
        ci_level=ci_level,
        kappa_bar=float(config['gates']['kappa']['least']),
        outside_bar=float(config['gates']['outside']['most']),
    )
    eval_res.pop('_boot', None)
    eval_res['overall_role_kappa'].pop('raw_kappa', None)
    eval_res['outside'].pop('raw_mean_share', None)

    # epistemic_certainty vs evaluative overlap check (replacing boosted vs evaluative)
    cert_eval_overlap: dict[str, dict] = {}
    for reader in ('A', 'B'):
        c_yes = sum(1 for r in table_rows if r['marks']['epistemic_certainty'][reader] == 'yes')
        e_yes = sum(1 for r in table_rows if r['marks']['evaluative'][reader] == 'yes')
        both = sum(
            1
            for r in table_rows
            if r['marks']['epistemic_certainty'][reader] == 'yes'
            and r['marks']['evaluative'][reader] == 'yes'
        )
        cert_eval_overlap[reader] = {
            'epistemic_certainty_yes': c_yes,
            'evaluative_yes': e_yes,
            'overlap_count': both,
            'p_evaluative_given_epistemic_certainty': round(both / c_yes, 4) if c_yes > 0 else None,
        }

    report_obj = {
        'row': 'MV-71-step2',
        'decision': 'D-114',
        'version': 'd114-atomic-v1',
        'basis': (
            'LLM-built, unaudited until D-023 clean-room audit; zero expert/operator judgment; '
            'decides nothing for MV-33/MV-43/MV-44/MV-46'
        ),
        'generated_at': _utc_now(),
        'freeze_sha256': hashes,
        'table_sha256': table_sha,
        'population': {
            'sentences': n_total,
            'documents': len(unique_docs),
            'areas': len(set(areas)),
            'sections': len(set(sections.keys)),
            'bootstrap_resamples': resamples,
            'bootstrap_seed': seed,
            'bootstrap_unit': 'whole_document',
            'bootstrap_ci': ci_level,
        },
        'overall_role_kappa': eval_res['overall_role_kappa'],
        'outside': eval_res['outside'],
        'roles': eval_res['roles'],
        'roles_passing_kappa': eval_res['roles_passing_kappa'],
        'marks': eval_res['marks'],
        'marks_passing_kappa': eval_res['marks_passing_kappa'],
        'mean_mark_kappa': eval_res['mean_mark_kappa'],
        'epistemic_certainty_vs_evaluative': cert_eval_overlap,
        'relabel': {'summary': relabel_summary, 'tasks': relabel_tasks},
        'confusion': eval_res['confusion'],
        'requests': req_stats,
    }
    report_path = run_dir / 'report.json'
    report_sha = _atomic_write_text(
        report_path,
        json.dumps(report_obj, indent=2, ensure_ascii=False) + '\n',
        mode=0o600,
    )
    report_obj['report_sha256'] = report_sha
    return report_obj


def compare_with_mv67(
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    mv67_dir: Path = DEFAULT_MV67_DIR,
    prereg_path: Path = DEFAULT_PREREG,
) -> dict:
    """Roll up MV-71 atomic predictions onto MV-67 v3, compute paired bootstrap deltas, and score verdict."""
    out_dir, _, _, config, _, freeze_obj, hashes = verify_freeze(out_dir, prereg_path=prereg_path)
    run_dir = out_dir / 'run'
    atomic_table_path = run_dir / 'table.jsonl'
    atomic_report_path = run_dir / 'report.json'
    if not atomic_table_path.is_file() or not atomic_report_path.is_file():
        raise SystemExit('refused: run read before compare (missing run/table.jsonl or run/report.json)')

    mv67_table_path = Path(mv67_dir) / 'run' / 'table.jsonl'
    if not mv67_table_path.is_file():
        raise SystemExit(f'refused: missing MV-67 baseline table {mv67_table_path}')
    exp_mv67_table_sha = freeze_obj.get('upstream_sha256', {}).get('mv67-r313/run/table.jsonl')
    got_mv67_table_sha = _sha256_file(mv67_table_path)
    if exp_mv67_table_sha and got_mv67_table_sha != exp_mv67_table_sha:
        raise SystemExit('refused: MV-67 table.jsonl SHA-256 mismatch against frozen Step 1 record')

    mv71_rows = [
        json.loads(l) for l in atomic_table_path.read_text(encoding='utf-8').splitlines() if l.strip()
    ]
    mv67_rows = [
        json.loads(l) for l in mv67_table_path.read_text(encoding='utf-8').splitlines() if l.strip()
    ]
    atomic_report = json.loads(atomic_report_path.read_bytes())

    boot_cfg = config['gates']['bootstrap']
    comp = compute_paired_comparison(
        mv71_atomic_rows=mv71_rows,
        mv67_rows=mv67_rows,
        resamples=int(boot_cfg['resamples']),
        seed=int(boot_cfg['seed']),
        ci_level=float(boot_cfg['ci']),
        kappa_bar=float(config['gates']['kappa']['least']),
        outside_bar=float(config['gates']['outside']['most']),
        mv71_models={'A': config['readers'][0]['model'], 'B': config['readers'][1]['model']},
        mv67_models={'A': 'c0.gemma-26b', 'B': 'c2.qwen3.8-27b-hq'},
    )

    rolled_rows = comp.pop('rolled_rows')
    rolled_table_path = run_dir / 'table_rolled_up.jsonl'
    rolled_lines = [json.dumps(r, ensure_ascii=False, allow_nan=False) for r in rolled_rows]
    rolled_table_sha = _atomic_write_text(
        rolled_table_path,
        '\n'.join(rolled_lines) + '\n',
        mode=0o600,
    )

    baseline_for_verdict = {
        'overall_role_kappa': comp['mv67_v3']['overall_role_kappa']['kappa'],
        'outside_mean_share': comp['mv67_v3']['outside']['mean_share'],
        'roles_passing_kappa': comp['mv67_v3']['roles_passing_kappa'],
        'marks_passing_kappa': comp['mv67_v3']['marks_passing_kappa'],
        'mean_mark_kappa': comp['mv67_v3']['mean_mark_kappa'],
    }
    verdict = evaluate_verdict(
        total_sentences=comp['population']['sentences'],
        n_both_roles=comp['atomic']['overall_role_kappa']['n_both'],
        relabel_summary=atomic_report['relabel']['summary'],
        outside_A=comp['atomic']['outside']['share_A'],
        outside_B=comp['atomic']['outside']['share_B'],
        outside_mean=comp['atomic']['outside']['mean_share'],
        atomic_overall_role_kappa=comp['atomic']['overall_role_kappa']['kappa'],
        atomic_roles_kappas={r['name']: r['kappa'] for r in comp['atomic']['roles']},
        atomic_marks_kappas={m['name']: m['kappa'] for m in comp['atomic']['marks']},
        rolled_up_overall_role_kappa=comp['rolled_up']['overall_role_kappa']['kappa'],
        rolled_up_roles_passing=comp['rolled_up']['roles_passing_kappa'],
        rolled_up_marks_passing=comp['rolled_up']['marks_passing_kappa'],
        rolled_up_mean_mark_kappa=comp['rolled_up']['mean_mark_kappa'],
        mv67_baseline=baseline_for_verdict,
    )

    comparison_obj = {
        'row': 'MV-71-step2-compare',
        'decision': 'D-114',
        'generated_at': _utc_now(),
        'freeze_sha256': hashes,
        'mv71_atomic_table_sha256': _sha256_file(atomic_table_path),
        'mv71_rolled_up_table_sha256': rolled_table_sha,
        'mv67_v3_table_sha256': got_mv67_table_sha,
        'verdict': verdict,
        **comp,
    }
    comp_path = run_dir / 'comparison.json'
    comp_sha = _atomic_write_text(
        comp_path,
        json.dumps(comparison_obj, indent=2, ensure_ascii=False) + '\n',
        mode=0o600,
    )
    comparison_obj['comparison_sha256'] = comp_sha
    return comparison_obj


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-71 (D-114): atomic roles & marks taxonomy freeze, local labelling, read & compare.'
    )
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_freeze = sub.add_parser('freeze', help='Step 1 freeze (0 model requests, 0 fits, $0.00 USD).')
    p_freeze.add_argument('--moves-dir', type=Path, default=DEFAULT_MOVES_DIR)
    p_freeze.add_argument('--out', type=Path, default=DEFAULT_OUT_DIR)
    p_freeze.add_argument('--prereg', type=Path, default=DEFAULT_PREREG)

    p_label = sub.add_parser('label', help='Step 2 local labelling for Reader A (c0) or Reader B (c2).')
    p_label.add_argument('reader', choices=('A', 'B'))
    p_label.add_argument('--out', type=Path, default=DEFAULT_OUT_DIR)
    p_label.add_argument('--prereg', type=Path, default=DEFAULT_PREREG)
    p_label.add_argument('--base-url', type=str, default=None)
    p_label.add_argument('--env-file', type=Path, default=None)

    p_read = sub.add_parser('read', help='Step 2 aggregate journals into atomic report.json and table.jsonl.')
    p_read.add_argument('--out', type=Path, default=DEFAULT_OUT_DIR)
    p_read.add_argument('--prereg', type=Path, default=DEFAULT_PREREG)

    p_comp = sub.add_parser(
        'compare',
        help='Step 2 roll up atomic predictions onto MV-67 v3, compute paired bootstrap deltas, and evaluate verdict.',
    )
    p_comp.add_argument('--out', type=Path, default=DEFAULT_OUT_DIR)
    p_comp.add_argument('--mv67-dir', type=Path, default=DEFAULT_MV67_DIR)
    p_comp.add_argument('--prereg', type=Path, default=DEFAULT_PREREG)

    args = parser.parse_args(argv)
    if args.cmd == 'freeze':
        res = freeze(moves_dir=args.moves_dir, out_dir=args.out, prereg_path=args.prereg)
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0
    if args.cmd == 'label':
        res = label_reader(
            args.reader,
            args.out,
            prereg_path=args.prereg,
            base_url=args.base_url,
            env_file=args.env_file,
        )
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if (res['errors'] == 0 and res['partial'] == 0) else 2
    if args.cmd == 'read':
        res = read_atomic_report(args.out, prereg_path=args.prereg)
        summary = {
            'row': res['row'],
            'report_sha256': res['report_sha256'],
            'table_sha256': res['table_sha256'],
            'population': res['population'],
            'overall_role_kappa': res['overall_role_kappa'],
            'outside': res['outside'],
            'roles_passing_kappa': res['roles_passing_kappa'],
            'marks_passing_kappa': res['marks_passing_kappa'],
            'relabel_summary': res['relabel']['summary'],
        }
        print(json.dumps(summary, indent=2, allow_nan=False))
        return 0
    res = compare_with_mv67(args.out, mv67_dir=args.mv67_dir, prereg_path=args.prereg)
    summary = {
        'row': res['row'],
        'comparison_sha256': res['comparison_sha256'],
        'mv71_rolled_up_table_sha256': res['mv71_rolled_up_table_sha256'],
        'verdict': res['verdict'],
        'deltas_overall_role_kappa': res['deltas']['overall_role_kappa'],
        'deltas_atomic_vs_mv67_overall_role_kappa': res['deltas']['atomic_vs_mv67_overall_role_kappa'],
        'deltas_outside_mean_share': res['deltas']['outside_mean_share'],
    }
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
