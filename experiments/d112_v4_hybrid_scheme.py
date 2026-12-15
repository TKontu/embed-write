"""MV-73 (D-112 v4): Selective Hybrid 9-role + 10-mark Stage 1 Scheme, Fresh Zero-Overlap Freeze & Evaluation.

Caller: its own command line (unwired in product code by design)::

    python -m experiments.d112_v4_hybrid_scheme freeze [--moves-dir DIR] [--out DIR] [--prereg FILE]
    python -m experiments.d112_v4_hybrid_scheme label A|B [--out DIR] [--prereg FILE]
    python -m experiments.d112_v4_hybrid_scheme read [--out DIR] [--prereg FILE]
    python -m experiments.d112_v4_hybrid_scheme compare [--out DIR] [--mv67-dir DIR] [--prereg FILE]

Scientific motivation (D-110, D-112, D-114, D-034):
- D-023-audited MV-71 (PR #1488) showed that blanket splitting to 12 atomic roles failed overall
  (rolled-up overall role kappa 0.5910 vs MV-67 v3 0.6126, driven by state_caveat collapse at
  kappa -0.0032 and over-fragmentation of classify/recommend), while identifying 4 surgical wins
  on MV-67's exact remaining weak spots:
    1. Splitting provide_background_or_context -> orient_document + provide_background (+0.0938 sig.)
    2. Tightening compare_or_contrast -> compare (+0.0919)
    3. Replacing vague boosted -> epistemic_certainty (+0.1125 -> PASS 0.6928)
    4. Splitting scope_or_limitation -> scope_bounded + flags_limitation (+0.1452 lift) plus
       adopting MV-71's quantified prompt (+0.0456 sig. -> 0.8464)
- MV-73 keeps MV-67 v3's 6 proven compact roles and 6 proven marks verbatim (avoiding MV-71's
  over-tightening on evaluative and hedged) and adopts ONLY those 4 surgical wins, tested on a
  FRESH, never-closed-labelled non-MV-33 population (0 overlap with MV-33, MV-64, MV-67/MV-71's
  75 stretches, and all prior closed slices) to eliminate post-hoc selection bias.
- Strictly LLM-built / provisional ($0.00 USD cloud spend, zero expert/operator judgment, NOT
  MV-44's or MV-46's final operator-edited scheme, decides nothing for MV-33/MV-43/MV-44/MV-46).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import time

from experiments import card_rule
from experiments import closed_labelling as cl
from experiments import d112_v3_scheme as v3
from experiments import d114_atomic_scheme as d114
from experiments import moves_zones as mz
from experiments import open_labels as ol

REPO = Path(__file__).resolve().parents[1]
MAIN_OUTPUT = Path('/work/embed-write/output')
DEFAULT_OUTPUT = REPO / 'output' if (REPO / 'output' / 'moves' / 'mv67-r313').is_dir() else MAIN_OUTPUT
DEFAULT_MOVES_DIR = DEFAULT_OUTPUT / 'moves'
DEFAULT_MV67_DIR = DEFAULT_MOVES_DIR / 'mv67-r313'
DEFAULT_OUT_DIR = DEFAULT_MOVES_DIR / 'mv73-r313'
DEFAULT_PREREG = REPO / 'experiments' / 'preregistration' / 'd112_v4_hybrid_scheme.json'

TARGET_SENTENCES = 1200
MIN_DOCUMENTS = 13
MIN_AREAS = 5

READER_A_MODEL = 'c0.qwen3.8-27b-hq'
READER_B_MODEL = 'c2.gemma-26b'
LOCAL_CARD_RE = d114.LOCAL_CARD_RE
MAX_PARSE_ATTEMPTS = d114.MAX_PARSE_ATTEMPTS
STEP2_CONTRACT = d114.STEP2_CONTRACT
MV67_AUDITED_BASELINE = d114.MV67_AUDITED_BASELINE

PINNED_MV67_HASHES = dict(d114.PINNED_MV67_HASHES)
PINNED_MV71_HASHES = {
    'scheme.json': '4eb977a0b66464533a98186caafdc122474f34f9f8ef5ebec58562f9ee7e9d0a',
    'rollup_map.json': 'e4c97fd3f305b510350624daa6cb2688f8a6b0eff785b8a485f464a490f90372',
    'sections.jsonl': '4123c97cc9c167ff5301155ec5bf79a823b44fc73178e83ca236b7b8846138b2',
    'freeze.json': '9cc0825e96b32946a652a0b3d101e92db026885ea7fb207131b5d26b335b52ab',
}

# Re-export verified helpers from d114_atomic_scheme without modifying upstream modules
_utc_now = d114._utc_now
_active_lease_id = d114._active_lease_id
_sha256_file = d114._sha256_file
_atomic_write_text = d114._atomic_write_text
scan_6gram_leaks = d114.scan_6gram_leaks
build_mark_prompt = d114.build_mark_prompt
parse_roles = d114.parse_roles
parse_marks = d114.parse_marks
rollup_mark_values = d114.rollup_mark_values
_check_local_endpoint = d114._check_local_endpoint
_default_base_url = d114._default_base_url
LocalClient = d114.LocalClient
_build_jobs = d114._build_jobs
_append_jsonl = d114._append_jsonl
_load_journal = d114._load_journal
_compute_first_requests = d114._compute_first_requests
_population_stats = d114._population_stats
_doc_bootstrap_weights = d114._doc_bootstrap_weights
_evaluate_table_rows = d114._evaluate_table_rows

HYBRID_ROLE_ORDER = (
    'propose_or_recommend',
    'state_limitation_or_caveat',
    'compare',
    'define_or_classify',
    'describe_method_or_procedure',
    'report_finding_or_observation',
    'explain_mechanism_or_cause',
    'orient_document',
    'provide_background',
)

HYBRID_MARK_ORDER = (
    'hedged',
    'epistemic_certainty',
    'cites_source',
    'quantified',
    'evaluative',
    'comparative_or_contrastive',
    'scope_bounded',
    'flags_limitation',
    'causal_or_explanatory',
    'signposting_or_metadiscourse',
)

VERBATIM_MV67_ROLES = (
    'propose_or_recommend',
    'state_limitation_or_caveat',
    'define_or_classify',
    'describe_method_or_procedure',
    'report_finding_or_observation',
    'explain_mechanism_or_cause',
)

ADOPTED_MV71_ROLES = (
    'compare',
    'orient_document',
    'provide_background',
)

VERBATIM_MV67_MARKS = (
    'hedged',
    'cites_source',
    'evaluative',
    'comparative_or_contrastive',
    'causal_or_explanatory',
    'signposting_or_metadiscourse',
)

ADOPTED_MV71_MARKS = (
    'epistemic_certainty',
    'quantified',
    'scope_bounded',
    'flags_limitation',
)

ROLE_TO_PARENT: dict[str, str] = {
    'other': 'other',
    'propose_or_recommend': 'propose_or_recommend',
    'state_limitation_or_caveat': 'state_limitation_or_caveat',
    'compare': 'compare_or_contrast',
    'define_or_classify': 'define_or_classify',
    'describe_method_or_procedure': 'describe_method_or_procedure',
    'report_finding_or_observation': 'report_finding_or_observation',
    'explain_mechanism_or_cause': 'explain_mechanism_or_cause',
    'orient_document': 'provide_background_or_context',
    'provide_background': 'provide_background_or_context',
}

PARENT_TO_ROLES: dict[str, list[str]] = {
    'propose_or_recommend': ['propose_or_recommend'],
    'state_limitation_or_caveat': ['state_limitation_or_caveat'],
    'compare_or_contrast': ['compare'],
    'define_or_classify': ['define_or_classify'],
    'describe_method_or_procedure': ['describe_method_or_procedure'],
    'report_finding_or_observation': ['report_finding_or_observation'],
    'explain_mechanism_or_cause': ['explain_mechanism_or_cause'],
    'provide_background_or_context': ['orient_document', 'provide_background'],
}

MARK_TO_PARENT: dict[str, str] = {
    'hedged': 'hedged',
    'epistemic_certainty': 'boosted',
    'cites_source': 'cites_source',
    'quantified': 'quantified',
    'evaluative': 'evaluative',
    'comparative_or_contrastive': 'comparative_or_contrastive',
    'scope_bounded': 'scope_or_limitation',
    'flags_limitation': 'scope_or_limitation',
    'causal_or_explanatory': 'causal_or_explanatory',
    'signposting_or_metadiscourse': 'signposting_or_metadiscourse',
}

PARENT_TO_MARKS: dict[str, list[str]] = {
    'hedged': ['hedged'],
    'boosted': ['epistemic_certainty'],
    'cites_source': ['cites_source'],
    'quantified': ['quantified'],
    'evaluative': ['evaluative'],
    'comparative_or_contrastive': ['comparative_or_contrastive'],
    'scope_or_limitation': ['scope_bounded', 'flags_limitation'],
    'causal_or_explanatory': ['causal_or_explanatory'],
    'signposting_or_metadiscourse': ['signposting_or_metadiscourse'],
}

OWN_WORK_HYBRID_RULE = (
    'Own-Work vs Orientation & External-Background Decision Rule (CRITICAL — apply before picking roles 5, 6, 8, or 9):\n'
    '(a) Own findings/observations -> report_finding_or_observation: Any statement describing what THIS '
    'report, study, audit, or author measured, observed, inspected, calculated, or recorded belongs to '
    'report_finding_or_observation (NOT orient_document or provide_background), even when stating baseline '
    'facts, current system conditions, or descriptive counts of the investigated case.\n'
    '(b) Own methods/procedures -> describe_method_or_procedure: Any statement describing how THIS report, '
    'study, or author collected data, ran tests, configured instruments, selected samples, or applied '
    'criteria belongs to describe_method_or_procedure (NOT orient_document, provide_background, or '
    'report_finding_or_observation).\n'
    '(c) Internal document roadmap/framing -> orient_document: Purely internal text navigation, section/table/'
    'figure roadmaps, or overarching statements of what this document or section covers.\n'
    '(d) External prior/general knowledge -> provide_background: Strictly reserved for external prior '
    'literature, standing regulations or standards, historical context, or established domain facts '
    'originating OUTSIDE the present investigation.'
)

LIMITATION_PRIORITY_HYBRID_RULE = (
    'Limitation-Priority Rule (CRITICAL — apply BEFORE roles 7, 8, or 9):\n'
    'Any sentence whose primary rhetorical purpose is to state a constraint, caveat, boundary condition, '
    'missing data, methodological weakness, failure mode, breakdown/invalidity, or scope restriction of the '
    'analysis, system, or claim MUST be labelled state_limitation_or_caveat even if it mentions a cause, '
    'mechanism, or background factor. Do NOT route caveats or weaknesses into explain_mechanism_or_cause, '
    'orient_document, or provide_background.'
)

BACKGROUND_EXCLUSION_HYBRID_RULE = (
    'Background-Exclusion & Causal-Link Rule (CRITICAL — separates roles 4, 6, 7, 8, and 9):\n'
    '(a) Background-Exclusion: provide_background is strictly for external prior literature, '
    'historical/regulatory setting, or pure scene-setting OUTSIDE the present investigation, and '
    'orient_document is strictly for internal document roadmaps/topic framing — NEVER for explaining '
    'how the investigated system behaves (explain_mechanism_or_cause) or reporting facts/measurements '
    'of the investigated case (report_finding_or_observation).\n'
    '(b) Causal-Link: explain_mechanism_or_cause requires an explicit causal or mechanistic link '
    '(why or how X produces, drives, or governs Y), NOT mere description of an empirical finding '
    '(report_finding_or_observation) and NOT a formal term/metric definition or taxonomic classification '
    '(define_or_classify).'
)

PREREGISTERED_VERDICT_SPEC = {
    'preconditions': {
        'min_answered_role_share': 0.95,
        'min_relabel_micro_share': 0.85,
        'require_all_11_relabel_tasks_hold': True,
        'population_mode': 'fresh_zero_overlap_disjoint_non_mv33_stretches',
        'comparison_mode': 'unpaired_fresh_population_vs_mv67_reference',
    },
    'supports_hybrid_v4': {
        'description': (
            'All four conditions V1..V4 hold simultaneously: '
            '(V1) outside mean share <= 0.0581 (within +2.00 pp of MV-67 0.0381) and both readers <= 0.25; '
            '(V2) rolled-up 8-role overall kappa >= 0.6326 (+0.0200 over MV-67 0.6126) OR '
            '(rolled-up 8-role overall kappa >= 0.6126 AND rolled-up parent roles >= 0.60 reaches >= 7/8); '
            '(V3) hybrid 9-role overall kappa >= 0.6000 AND >= 7/9 hybrid roles achieve kappa >= 0.60; '
            '(V4) (rolled-up parent marks >= 0.60 reaches >= 8/9 AND hybrid marks >= 0.60 reaches >= 8/10) OR '
            '(rolled-up mean mark kappa improves by >= +0.0200 with >= 7/9 rolled-up and >= 8/10 hybrid marks >= 0.60).'
        ),
        'max_outside_mean_share': 0.0581,
        'max_reader_outside_share': 0.25,
        'min_rolled_up_role_kappa_gain_alone': 0.02,
        'min_rolled_up_roles_passing_060': 7,
        'min_hybrid_overall_role_kappa': 0.60,
        'min_hybrid_roles_passing_060': 7,
        'min_rolled_up_marks_passing_060': 8,
        'min_hybrid_marks_passing_060': 8,
        'alt_min_rolled_up_mean_mark_kappa_gain': 0.02,
    },
    'does_not_advance_over_v3': {
        'description': (
            'Triggered if ANY failure condition F1..F4 holds (given valid run and V1..V4 not all met): '
            '(F1) rolled-up 8-role overall kappa < 0.6026 (delta < -0.0100 vs MV-67 0.6126) AND '
            'rolled-up parent roles >= 0.60 is <= 6/8; OR '
            '(F2) hybrid 9-role overall kappa < 0.5800 OR fewer than 6/9 hybrid roles achieve kappa >= 0.60; OR '
            '(F3) outside mean share > 0.0881 (> +5.00 pp above MV-67 0.0381) OR either reader > 0.25; OR '
            '(F4) neither rolled-up overall role kappa (delta <= 0), nor rolled-up parent roles >= 0.60 (<= 6/8), '
            'nor rolled-up parent marks >= 0.60 (<= 7/9), nor hybrid overall role kappa (<= 0.6126) improves over MV-67 v3.'
        ),
        'max_rolled_up_role_kappa_drop': -0.01,
        'min_hybrid_overall_role_kappa_floor': 0.58,
        'min_hybrid_roles_passing_floor': 6,
        'max_outside_mean_share_increase': 0.05,
    },
    'mixed_partial_advance': {
        'description': (
            'All remaining valid runs where neither supports hybrid v4 nor does not advance over v3 triggers '
            '(e.g., roles advance while marks stay flat, or marks advance while roles hold steady).'
        ),
    },
}


# --- Hybrid scheme construction & deterministic rollup onto MV-67 v3 ---------------------------------------------

def _remap_role_against(name: str) -> str:
    mapping = {
        'compare_or_contrast': 'compare',
        'provide_background_or_context': 'provide_background',
        'recommend': 'propose_or_recommend',
        'propose': 'propose_or_recommend',
        'state_limitation': 'state_limitation_or_caveat',
        'state_caveat': 'state_limitation_or_caveat',
        'define': 'define_or_classify',
        'classify': 'define_or_classify',
        'describe_method': 'describe_method_or_procedure',
        'report_finding': 'report_finding_or_observation',
        'explain_cause': 'explain_mechanism_or_cause',
    }
    return mapping.get(name, name)


def _remap_mark_against(name: str) -> str:
    mapping = {
        'boosted': 'epistemic_certainty',
        'scope_or_limitation': 'scope_bounded',
        'comparative': 'comparative_or_contrastive',
        'causal': 'causal_or_explanatory',
        'signposting': 'signposting_or_metadiscourse',
    }
    return mapping.get(name, name)


_ROLE_CROSSREF_RE = re.compile(
    r'\b('
    r'provide_background_or_context|compare_or_contrast|report_finding|explain_cause|'
    r'state_limitation|state_caveat|describe_method'
    r')\b'
)

_MARK_CROSSREF_RE = re.compile(r'\b(scope_or_limitation|boosted)\b')


def _remap_role_crossrefs(text: str, *, expand_bg: bool = False) -> str:
    """Replace stale MV-67/MV-71 role cross-reference identifiers with valid D-112 v4 hybrid names."""
    bg_target = 'orient_document or provide_background' if expand_bg else 'provide_background'
    mapping = {
        'provide_background_or_context': bg_target,
        'compare_or_contrast': 'compare',
        'report_finding': 'report_finding_or_observation',
        'explain_cause': 'explain_mechanism_or_cause',
        'state_limitation': 'state_limitation_or_caveat',
        'state_caveat': 'state_limitation_or_caveat',
        'describe_method': 'describe_method_or_procedure',
    }
    out = _ROLE_CROSSREF_RE.sub(lambda m: mapping[m.group(1)], text)
    if expand_bg:
        out = out.replace(
            'explain_mechanism_or_cause or orient_document or provide_background',
            'explain_mechanism_or_cause, orient_document, or provide_background',
        )
    out = out.replace('signposting=yes', 'signposting_or_metadiscourse=yes')
    return out


def _remap_mark_crossrefs(text: str) -> str:
    """Replace stale MV-67/MV-71 mark cross-reference identifiers with valid D-112 v4 hybrid names."""
    out = _MARK_CROSSREF_RE.sub(
        lambda m: 'scope_bounded/flags_limitation' if m.group(1) == 'scope_or_limitation' else 'epistemic_certainty',
        text,
    )
    out = out.replace('scope_bounded/flags_limitation marks', 'scope_bounded/flags_limitation mark')
    out = out.replace('comparative=yes', 'comparative_or_contrastive=yes')
    out = out.replace('signposting=yes', 'signposting_or_metadiscourse=yes')
    return out


def _normalize_boundaries(cat_name: str, boundaries: list[dict], remap_fn, rule_remap_fn) -> list[dict]:
    seen: set[str] = set()
    out: list[dict] = []
    for cb in boundaries:
        target = remap_fn(cb['against'])
        if target == cat_name or target in seen:
            continue
        seen.add(target)
        out.append({'against': target, 'rule': rule_remap_fn(cb['rule'])})
    return out


def build_hybrid_scheme() -> dict:
    """Build the D-112 v4 selective hybrid Stage 1 scheme (9 roles + other, 10 marks).

    Keeps MV-67 v3's 6 proven compact roles and 6 proven marks verbatim (core definitions & positive
    examples), and adopts ONLY MV-71's 4 surgical wins:
    (1) provide_background_or_context -> orient_document + provide_background,
    (2) compare_or_contrast -> compare, (3) boosted -> epistemic_certainty, and
    (4) scope_or_limitation -> scope_bounded + flags_limitation plus MV-71's quantified prompt.
    Cross-reference identifiers and 9-role index ranges are normalized to the hybrid inventory.
    """
    v3_scheme = v3.build_v3_scheme()
    d114_scheme = d114.build_atomic_scheme()
    v3_roles = {r['name']: copy.deepcopy(r) for r in v3_scheme['roles']}
    d114_roles = {r['name']: copy.deepcopy(r) for r in d114_scheme['roles']}
    v3_marks = {m['name']: copy.deepcopy(m) for m in v3_scheme['marks']}
    d114_marks = {m['name']: copy.deepcopy(m) for m in d114_scheme['marks']}

    roles: list[dict] = []
    for name in HYBRID_ROLE_ORDER:
        if name in VERBATIM_MV67_ROLES:
            item = v3_roles[name]
            item['source_origin'] = 'mv67_v3_verbatim'
        else:
            item = d114_roles[name]
            item['source_origin'] = 'mv71_d114_surgical_win'
        item['test'] = _remap_role_crossrefs(item['test'], expand_bg=True)
        if name == 'orient_document':
            item['test'] = item['test'].replace('ask ONLY after roles 1-10', 'ask ONLY after roles 1-7')
        elif name == 'provide_background':
            item['test'] = item['test'].replace('ask ONLY after roles 1-11', 'ask ONLY after roles 1-8')
        item['contrastive_boundaries'] = _normalize_boundaries(
            name, item.get('contrastive_boundaries', []), _remap_role_against, _remap_role_crossrefs
        )
        remapped_nms: list[dict] = []
        for nm in item.get('near_misses', []):
            why = nm['why_not']
            if name == 'describe_method_or_procedure' and 'Section 3 outlines' in nm['text']:
                why = why.replace('-> provide_background_or_context', '-> orient_document')
            remapped_nms.append({'text': nm['text'], 'why_not': _remap_role_crossrefs(why)})
        item['near_misses'] = remapped_nms
        roles.append(item)

    marks: list[dict] = []
    for name in HYBRID_MARK_ORDER:
        if name in VERBATIM_MV67_MARKS:
            item = v3_marks[name]
            item['source_origin'] = 'mv67_v3_verbatim'
        else:
            item = d114_marks[name]
            item['source_origin'] = 'mv71_d114_surgical_win'
        if 'no' in item:
            item['no'] = _remap_mark_crossrefs(item['no'])
        item['contrastive_boundaries'] = _normalize_boundaries(
            name, item.get('contrastive_boundaries', []), _remap_mark_against, _remap_mark_crossrefs
        )
        item['near_misses'] = [
            {'text': nm['text'], 'why_not': _remap_mark_crossrefs(nm['why_not'])}
            for nm in item.get('near_misses', [])
        ]
        marks.append(item)

    scheme = {
        'version': 'd112-v4-hybrid',
        'basis': (
            'LLM-built D-112 v4 selective hybrid (9 roles + 10 marks) combining MV-67 v3 proven '
            'compact core with MV-71 4 surgical wins; NOT MV-44/MV-46 operator-edited final scheme; '
            'zero expert judgment; decides nothing for MV-33/MV-43/MV-44/MV-46'
        ),
        'roles': roles,
        'marks': marks,
        'other': v3_scheme['other'].replace('roles 1-8', 'roles 1-9'),
        'examples_line': v3_scheme['examples_line'],
    }
    return cl.check_scheme(scheme)


def build_rollup_map() -> dict:
    """Return the deterministic many-to-one rollup mapping from D-112 v4 hybrid onto MV-67 v3."""
    return {
        'version': 'd112-v4-hybrid-to-mv67-v3',
        'role_to_parent': dict(ROLE_TO_PARENT),
        'parent_to_roles': {k: list(v) for k, v in PARENT_TO_ROLES.items()},
        'mark_to_parent': dict(MARK_TO_PARENT),
        'parent_to_marks': {k: list(v) for k, v in PARENT_TO_MARKS.items()},
        'mark_aggregation_rule': (
            'kleene_logical_or_preserving_f1_unanswered: '
            'if any child mark is "yes" -> "yes"; '
            'else if all child marks are "no" -> "no"; '
            'else if any child mark is None -> None; '
            'else -> "unsure".'
        ),
    }


def rollup_role(hybrid_role: str | None) -> str | None:
    """Deterministically map a D-112 v4 hybrid role (or 'other'/None) onto its MV-67 v3 parent."""
    if hybrid_role is None:
        return None
    if hybrid_role not in ROLE_TO_PARENT:
        raise ValueError(f'unknown D-112 v4 hybrid role: {hybrid_role!r}')
    return ROLE_TO_PARENT[hybrid_role]


def rollup_marks_for_reader(hybrid_marks: dict[str, str | None]) -> dict[str, str | None]:
    """Deterministically roll up one reader's 10 hybrid marks onto MV-67 v3's 9 parent marks."""
    out: dict[str, str | None] = {}
    for parent, children in PARENT_TO_MARKS.items():
        vals = [hybrid_marks.get(ch) for ch in children]
        out[parent] = rollup_mark_values(vals)
    return out


def rollup_hybrid_table_rows(hybrid_rows: list[dict]) -> list[dict]:
    """Deterministically roll up MV-73 table.jsonl rows onto MV-67 v3's 8 roles + 9 marks."""
    rolled: list[dict] = []
    for row in hybrid_rows:
        ra = rollup_role(row['role']['A'])
        rb = rollup_role(row['role']['B'])
        ma = rollup_marks_for_reader({m: row['marks'][m]['A'] for m in HYBRID_MARK_ORDER})
        mb = rollup_marks_for_reader({m: row['marks'][m]['B'] for m in HYBRID_MARK_ORDER})
        rolled.append(
            {
                'doc': row['doc'],
                'section': row['section'],
                'sentence': row['sentence'],
                'area': row['area'],
                'role': {'A': ra, 'B': rb, 'soft': cl.soft_role(ra, rb)},
                'marks': {
                    parent: {
                        'A': ma[parent],
                        'B': mb[parent],
                        'soft': cl.soft_mark(ma[parent], mb[parent]),
                    }
                    for parent in PARENT_TO_MARKS
                },
            }
        )
    return rolled


# --- Prompt builders ----------------------------------------------------------------------------------------------

def build_role_prompt(view: dict, chunk: tuple[int, int], scheme: dict) -> str:
    """Build the D-112 v4 9-role hybrid prompt preserving MV-67 priority rules + orient/background split."""
    lines = [
        'Inventory (role name: operational definition):',
        *(f"- {r['name']}: {r['definition']}" for r in scheme['roles']),
        f"- other: {scheme['other']}",
        '',
        OWN_WORK_HYBRID_RULE,
        '',
        LIMITATION_PRIORITY_HYBRID_RULE,
        '',
        BACKGROUND_EXCLUSION_HYBRID_RULE,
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
        'Contrastive boundary rules for adjacent roles:',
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


# --- Dual-card local config & validation (0.00 USD cloud spend) ---------------------------------------------------

def build_config() -> dict:
    """Build MV-73 Step 2 config: c0.qwen3.8-27b-hq + c2.gemma-26b, fresh seeds 73001..73005."""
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
            'bootstrap': {'resamples': 2000, 'seed': 73001, 'unit': 'whole_document', 'ci': 0.95},
            'soft': {'most_without': 0.05},
            'relabel': {'share': 0.10, 'least': 0.85, 'seed': 73002},
            'examples': {'least': 10, 'documents': 2, 'areas': 2, 'seed': 73003},
            'folds': {'number': 5, 'seed': 73004},
            'audit': {'number': 40, 'seed': 73005},
        },
        'step2_contract': STEP2_CONTRACT,
    }


def check_dual_local_config(config: dict) -> dict:
    """Validate MV-73 dual-card local config supporting independent c0 + c2 readers (0.00 USD)."""
    cl._need(config, dict(readers=cl._list, gates=lambda x: isinstance(x, dict)), 'the config')
    readers = config['readers']
    if len(readers) != 2:
        raise SystemExit('refused: the config must name exactly two readers')
    cards = []
    for i, r in enumerate(readers, 1):
        where = f'reader {i}'
        cl._need(r, cl.READER, where)
        if r['provider'] != cl.LOCAL:
            raise SystemExit(f'refused: {where}: MV-73 requires local provider (0.00 USD cloud spend)')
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
        raise SystemExit('refused: MV-73 readers must run on independent cards c0 and c2')
    for gate, fields in cl.GATES.items():
        cl._need(config['gates'].get(gate), fields, f'gate {gate}')
    cl._need(config['gates'].get('outside'), {'most': cl._share}, 'gate outside')
    cl._need(
        config['gates'].get('bootstrap'),
        {'resamples': cl._count, 'seed': cl._seed, 'unit': cl._text, 'ci': cl._share},
        'gate bootstrap',
    )
    return config


# --- Fresh zero-overlap discovery slice selection (excluding MV-67/MV-71 + all 9 prior slices) --------------------

def select_fresh_disjoint_stretches(
    moves_dir: Path,
    *,
    target_sentences: int = TARGET_SENTENCES,
    min_documents: int = MIN_DOCUMENTS,
) -> tuple[list[tuple[tuple[str, str], int, int]], dict]:
    """Select strictly disjoint fresh non-MV-33 stretches excluding all 9 prior slices PLUS MV-67/MV-71."""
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
        'mv67-r313/sections.jsonl',
        'mv71-r313/sections.jsonl',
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
        jsonl_stretches[rel] = v3._load_sections_jsonl_stretches(p)

    mv40 = freezes['mv40-r313/freeze.json']
    mv56 = freezes['mv56-r313/freeze.json']
    mv33 = freezes['mv33-r313/freeze.json']
    mv42 = freezes['mv42-r313/freeze.json']
    mv43 = freezes['mv43-r313/freeze.json']
    mv51 = freezes['mv51-r313/freeze.json']
    mv37 = freezes['mv37-r313/freeze.json']

    mv40_disc_order = [v3._stretch_tuple(s) for s in mv40['discovery']['order']]
    mv40_disc_drawn = set(mv40_disc_order[:mv40['discovery']['drawn']])
    mv40_test_docs = {s['section'][0] for s in mv40['test']['order']}

    mv56_order = [v3._stretch_tuple(s) for s in mv56['discovery']['order']]
    mv56_drawn = set(mv56_order[:mv56['discovery']['drawn']])
    mv56_remainder = mv56_order[mv56['discovery']['drawn']:]

    mv33_docs = {s['key'][0] for s in mv33['sections']}
    mv42_docs = v3._extract_mv42_docs(mv42)
    mv43_docs = {s['document'] for s in mv43['sections']}
    mv51_sections = {tuple(s['section']) for s in mv51['sections']}
    mv37_sections = {tuple(s['section']) for s in mv37['sections']}
    mv61_stretches = jsonl_stretches['mv61-r313/sections.jsonl']
    mv63_stretches = jsonl_stretches['mv63-r313/sections.jsonl']
    mv64_stretches = jsonl_stretches['mv64-r313/sections.jsonl']
    mv67_stretches = jsonl_stretches['mv67-r313/sections.jsonl']
    mv71_stretches = jsonl_stretches['mv71-r313/sections.jsonl']

    excl_docs = mv33_docs | mv40_test_docs | mv42_docs | mv43_docs
    excl_sections = mv51_sections | mv37_sections
    excl_stretches = mv61_stretches | mv63_stretches | mv64_stretches | mv67_stretches | mv71_stretches
    open_drawn_set = mv40_disc_drawn | mv56_drawn

    def _is_eligible(item: tuple[tuple[str, str], int, int]) -> bool:
        return (
            item[0][0] not in excl_docs
            and item[0] not in excl_sections
            and item not in excl_stretches
        )

    tier1_unread: list[tuple[tuple[str, str], int, int]] = []
    seen_items: set[tuple[tuple[str, str], int, int]] = set()
    for item in mv56_remainder:
        if item in seen_items or item in open_drawn_set or not _is_eligible(item):
            continue
        seen_items.add(item)
        tier1_unread.append(item)

    tier2_open_only: list[tuple[tuple[str, str], int, int]] = []
    for item in mv40_disc_order:
        if item in seen_items or item not in open_drawn_set or not _is_eligible(item):
            continue
        seen_items.add(item)
        tier2_open_only.append(item)

    if not tier1_unread and not tier2_open_only:
        raise SystemExit('refused: no eligible fresh discovery stretches remain after exclusions')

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
            f'refused: remaining eligible discovery pools yielded only {cum} sentences (< {target_sentences})'
        )

    selected = [item for _, item in drawn]
    sel_docs = {sec[0] for sec, _, _ in selected}
    sel_secs = {sec for sec, _, _ in selected}
    sel_set = set(selected)

    if len(sel_docs) < min_documents:
        raise SystemExit(
            f'refused: selected only {len(sel_docs)} distinct documents (< min_documents={min_documents})'
        )

    # Hard assertions of strict zero overlap across ALL prior slices + MV-67/MV-71
    if sel_docs & mv33_docs:
        raise SystemExit('refused: MV-33 document leaked into MV-73 selection')
    if sel_docs & mv40_test_docs:
        raise SystemExit('refused: MV-40 test-half document leaked into MV-73 selection')
    if sel_docs & mv42_docs:
        raise SystemExit('refused: MV-42 document leaked into MV-73 selection')
    if sel_docs & mv43_docs:
        raise SystemExit('refused: MV-43 document leaked into MV-73 selection')
    if sel_secs & mv51_sections:
        raise SystemExit('refused: MV-51 section leaked into MV-73 selection')
    if sel_secs & mv37_sections:
        raise SystemExit('refused: MV-37 section leaked into MV-73 selection')
    if sel_set & mv61_stretches:
        raise SystemExit('refused: MV-61 stretch leaked into MV-73 selection')
    if sel_set & mv63_stretches:
        raise SystemExit('refused: MV-63 stretch leaked into MV-73 selection')
    if sel_set & mv64_stretches:
        raise SystemExit('refused: MV-64 stretch leaked into MV-73 selection')
    if sel_set & mv67_stretches:
        raise SystemExit('refused: MV-67 stretch leaked into MV-73 selection')
    if sel_set & mv71_stretches:
        raise SystemExit('refused: MV-71 stretch leaked into MV-73 selection')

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
            'deterministic_round_robin_across_remaining_eligible_non_mv33_discovery_docs_'
            'excluding_mv67_mv71_prioritizing_unread_post_mv56_then_mv40_mv56_open_only'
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
            'mv33_docs_overlap': 0,
            'test_half_docs_excluded': len(mv40_test_docs),
            'test_half_docs_overlap': 0,
            'mv42_docs_excluded': len(mv42_docs),
            'mv42_docs_overlap': 0,
            'mv43_docs_excluded': len(mv43_docs),
            'mv43_docs_overlap': 0,
            'mv51_sections_excluded': len(mv51_sections),
            'mv51_sections_overlap': 0,
            'mv37_sections_excluded': len(mv37_sections),
            'mv37_sections_overlap': 0,
            'mv61_stretches_excluded': len(mv61_stretches),
            'mv61_stretches_overlap': 0,
            'mv63_stretches_excluded': len(mv63_stretches),
            'mv63_stretches_overlap': 0,
            'mv64_stretches_excluded': len(mv64_stretches),
            'mv64_stretches_overlap': 0,
            'mv67_stretches_excluded': len(mv67_stretches),
            'mv67_stretches_overlap': 0,
            'mv71_stretches_excluded': len(mv71_stretches),
            'mv71_stretches_overlap': 0,
        },
    }
    return selected, meta


def _step2_commands_plan() -> dict:
    return {
        'label_A_c0': (
            f'/work/gpuqueue/bin/gq run -c llm={READER_A_MODEL} -e 90m -n "embed-write MV-73 label A" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 '
            '/work/embed-write/.venv/bin/python -m experiments.d112_v4_hybrid_scheme label A '
            '--out /work/embed-write/output/moves/mv73-r313 '
            '--prereg experiments/preregistration/d112_v4_hybrid_scheme.json'
        ),
        'label_B_c2': (
            f'/work/gpuqueue/bin/gq run -c llm={READER_B_MODEL} -e 60m -n "embed-write MV-73 label B" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 '
            '/work/embed-write/.venv/bin/python -m experiments.d112_v4_hybrid_scheme label B '
            '--out /work/embed-write/output/moves/mv73-r313 '
            '--prereg experiments/preregistration/d112_v4_hybrid_scheme.json'
        ),
        'unload_c0_d089': (
            f'/work/gpuqueue/bin/gq run -c llm={READER_A_MODEL} -e 1m -n "embed-write MV-73 unload c0" -- bash -c \''
            'n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1"); '
            '[ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }; '
            '. /work/gpuqueue/.env; '
            'printf "header = \\"Authorization: Bearer %s\\"\\n" "$LLAMASWAP_API_KEY" | '
            'curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"\' '
            f'_ {READER_A_MODEL}'
        ),
        'unload_c2_d089': (
            f'/work/gpuqueue/bin/gq run -c llm={READER_B_MODEL} -e 1m -n "embed-write MV-73 unload c2" -- bash -c \''
            'n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1"); '
            '[ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }; '
            '. /work/gpuqueue/.env; '
            'printf "header = \\"Authorization: Bearer %s\\"\\n" "$LLAMASWAP_API_KEY" | '
            'curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"\' '
            f'_ {READER_B_MODEL}'
        ),
        'read_hybrid': (
            '/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-73 read" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 '
            '/work/embed-write/.venv/bin/python -m experiments.d112_v4_hybrid_scheme read '
            '--out /work/embed-write/output/moves/mv73-r313 '
            '--prereg experiments/preregistration/d112_v4_hybrid_scheme.json'
        ),
        'compare_vs_mv67': (
            '/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-73 compare" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 '
            '/work/embed-write/.venv/bin/python -m experiments.d112_v4_hybrid_scheme compare '
            '--out /work/embed-write/output/moves/mv73-r313 '
            '--mv67-dir /work/embed-write/output/moves/mv67-r313 '
            '--prereg experiments/preregistration/d112_v4_hybrid_scheme.json'
        ),
    }


def freeze(
    moves_dir: Path = DEFAULT_MOVES_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    prereg_path: Path = DEFAULT_PREREG,
    *,
    target_sentences: int = TARGET_SENTENCES,
    min_documents: int = MIN_DOCUMENTS,
    min_areas: int = MIN_AREAS,
    views_override: dict | None = None,
    areas_override: dict | None = None,
    verify_pinned_upstream: bool = True,
) -> dict:
    """Freeze MV-73 Step 1 hybrid scheme, rollup map, fresh zero-overlap sections, and preregistration.

    STRICT D-034 STEP 1 DISCIPLINE: ZERO model requests, ZERO fits, $0.00 USD, ZERO run/ or
    labels-*.jsonl artifacts.
    """
    moves_dir = Path(moves_dir)
    out_dir = Path(out_dir)
    prereg_path = Path(prereg_path)

    # Verify upstream MV-67 and MV-71 SHA-256s
    upstream_files: dict[str, tuple[Path, str | None]] = {
        'mv67-r313/scheme.json': (moves_dir / 'mv67-r313' / 'scheme.json', PINNED_MV67_HASHES['scheme.json']),
        'mv67-r313/sections.jsonl': (moves_dir / 'mv67-r313' / 'sections.jsonl', PINNED_MV67_HASHES['sections.jsonl']),
        'mv67-r313/freeze.json': (moves_dir / 'mv67-r313' / 'freeze.json', PINNED_MV67_HASHES['freeze.json']),
        'mv67-r313/run/report.json': (moves_dir / 'mv67-r313' / 'run' / 'report.json', PINNED_MV67_HASHES['run/report.json']),
        'mv71-r313/scheme.json': (moves_dir / 'mv71-r313' / 'scheme.json', PINNED_MV71_HASHES['scheme.json']),
        'mv71-r313/rollup_map.json': (moves_dir / 'mv71-r313' / 'rollup_map.json', PINNED_MV71_HASHES['rollup_map.json']),
        'mv71-r313/sections.jsonl': (moves_dir / 'mv71-r313' / 'sections.jsonl', PINNED_MV71_HASHES['sections.jsonl']),
        'mv71-r313/freeze.json': (moves_dir / 'mv71-r313' / 'freeze.json', PINNED_MV71_HASHES['freeze.json']),
    }
    upstream_sha256: dict[str, str] = {}
    for label, (path, expected) in upstream_files.items():
        if not path.is_file():
            raise SystemExit(f'refused: missing required upstream file {label}')
        got = _sha256_file(path)
        if verify_pinned_upstream and expected is not None and got != expected:
            raise SystemExit(
                f'refused: SHA-256 mismatch on {label} (expected {expected[:12]}, got {got[:12]})'
            )
        upstream_sha256[label] = got

    scheme = build_hybrid_scheme()
    rollup_map = build_rollup_map()
    config = check_dual_local_config(build_config())

    selected, slice_meta = select_fresh_disjoint_stretches(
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
    sections_sha = _atomic_write_text(
        sections_path,
        '\n'.join(section_lines) + '\n',
        mode=0o600,
    )

    sections = cl.Sections(sections_path, scheme)
    population = _population_stats(sections)
    if population['main']['areas'] < min_areas:
        raise SystemExit(
            f"refused: selected only {population['main']['areas']} areas (< min_areas={min_areas})"
        )

    first_requests = _compute_first_requests(sections, scheme, config)
    code_sha256 = {
        'd112_v4_hybrid_scheme.py': _sha256_file(Path(__file__)),
        'd114_atomic_scheme.py': _sha256_file(Path(d114.__file__)),
        'd112_v3_scheme.py': _sha256_file(Path(v3.__file__)),
        'closed_labelling.py': _sha256_file(Path(cl.__file__)),
        'card_rule.py': _sha256_file(Path(card_rule.__file__)),
    }
    step2_commands = _step2_commands_plan()

    freeze_obj = {
        'row': 'MV-73-step1',
        'decision': 'D-112',
        'version': 'd112-v4-hybrid',
        'status': 'LLM-built selective hybrid candidate frozen under D-034 (zero model requests, zero fits)',
        'model_requests_sent': 0,
        'fits_run': 0,
        'cloud_spend_usd': 0.0,
        'sha256': {
            'scheme.json': scheme_sha,
            'rollup_map.json': rollup_sha,
            'sections.jsonl': sections_sha,
        },
        'upstream_sha256': upstream_sha256,
        'inputs_freezes_sha256': slice_meta['inputs_sha256'],
        'code_sha256': code_sha256,
        'population': population,
        'slice': slice_meta,
        'readers': {
            'A': {'model': READER_A_MODEL, 'card': 'c0', 'provider': 'local'},
            'B': {'model': READER_B_MODEL, 'card': 'c2', 'provider': 'local'},
        },
        'config': config,
        'categories': {
            'hybrid_roles': len(scheme['roles']),
            'hybrid_marks': len(scheme['marks']),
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

    prereg_obj = {
        'row': 'MV-73',
        'decision': 'D-112',
        'phase': 'Step 1 freeze / Step 2 preregistration (frozen under D-034, D-112 v4 selective hybrid)',
        'basis': (
            'LLM-built D-112 v4 selective hybrid 9-role + 10-mark Stage 1 scheme with deterministic '
            'rollup onto MV-67 v3 (8 roles + 9 marks) on fresh zero-overlap non-MV-33 stretches; '
            'NOT MV-44/MV-46 operator-edited final scheme; zero model requests, zero fits, $0.00 USD; '
            'decides nothing for MV-33/MV-43/MV-44/MV-46'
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
            'version': 'd112-v4-hybrid',
            'hybrid_roles_count': len(scheme['roles']),
            'hybrid_role_names': [r['name'] for r in scheme['roles']],
            'verbatim_mv67_roles': list(VERBATIM_MV67_ROLES),
            'adopted_mv71_roles': list(ADOPTED_MV71_ROLES),
            'hybrid_marks_count': len(scheme['marks']),
            'hybrid_mark_names': [m['name'] for m in scheme['marks']],
            'verbatim_mv67_marks': list(VERBATIM_MV67_MARKS),
            'adopted_mv71_marks': list(ADOPTED_MV71_MARKS),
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
        'population': population,
        'slice_selection_rule': slice_meta['selection_rule'],
        'slice_eligible_pools': slice_meta['eligible_pools'],
        'slice_source_breakdown': slice_meta['source_breakdown'],
        'slice_exclusions': slice_meta['exclusions'],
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
        'inputs_freezes_sha256': slice_meta['inputs_sha256'],
        'code_sha256': code_sha256,
    }
    prereg_sha = _atomic_write_text(
        prereg_path,
        json.dumps(prereg_obj, indent=2, ensure_ascii=False) + '\n',
    )

    if (out_dir / 'run').exists() or list(out_dir.rglob('labels-*.jsonl')) or list(out_dir.rglob('requests-*.jsonl')):
        raise SystemExit('refused: unexpected run/journal artifact detected after Step 1 freeze')

    return {
        'row': 'MV-73-step1',
        'decision': 'D-112',
        'stage': 'freeze',
        'model_requests_sent': 0,
        'fits_run': 0,
        'cloud_spend_usd': 0.0,
        'population': population,
        'source_breakdown': slice_meta['source_breakdown'],
        'exclusions': slice_meta['exclusions'],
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
        if not exp_sha or got != exp_sha:
            raise SystemExit(
                f'refused: freeze hash mismatch for {rel} '
                f'(expected {str(exp_sha or "<missing>")[:12]}, got {got[:12]})'
            )
        actual_hashes[rel] = got

    expected_code = prereg.get('code_sha256', {})
    code_files = {
        'd112_v4_hybrid_scheme.py': Path(__file__),
        'd114_atomic_scheme.py': Path(d114.__file__),
        'd112_v3_scheme.py': Path(v3.__file__),
        'closed_labelling.py': Path(cl.__file__),
        'card_rule.py': Path(card_rule.__file__),
    }
    for name, path in code_files.items():
        exp_c = expected_code.get(name)
        got_c = _sha256_file(path)
        if not exp_c or got_c != exp_c:
            raise SystemExit(
                f'refused: code hash mismatch for {name} '
                f'(expected {str(exp_c or "<missing>")[:12]}, got {got_c[:12]})'
            )

    scheme = cl.check_scheme(json.loads(rel_paths['scheme.json'].read_bytes()))
    rollup_map = json.loads(rel_paths['rollup_map.json'].read_bytes())
    freeze_obj = json.loads(rel_paths['freeze.json'].read_bytes())
    config = check_dual_local_config(freeze_obj['config'])
    sections = cl.Sections(rel_paths['sections.jsonl'], scheme)
    return out_dir, scheme, rollup_map, config, sections, freeze_obj, actual_hashes


def label_reader(
    reader: str,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    prereg_path: Path = DEFAULT_PREREG,
    base_url: str | None = None,
    env_file: Path | None = None,
    backoff_base: float = 2.0,
) -> dict:
    """Run Step 2 local labelling for Reader A (c0) or Reader B (c2) with strict gq lease & F1 guards."""
    if reader not in ('A', 'B'):
        raise SystemExit(f'refused: reader must be A or B, got {reader!r}')

    lease_id = _active_lease_id()
    if not lease_id:
        raise SystemExit('refused: active gq lease required (set GQ_LEASE_ID or GQ_LEASE via gq run)')

    out_dir, scheme, _, config, sections, _, hashes = verify_freeze(out_dir, prereg_path=prereg_path)
    rcfg = config['readers'][0 if reader == 'A' else 1]
    model = rcfg['model']
    url = base_url or _default_base_url()
    _check_local_endpoint(url)

    client = LocalClient(url, env_file=env_file)
    probe = client.probe_model(model)
    max_model_len = probe.get('max_model_len')

    run_dir = out_dir / 'run'
    run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    journal_path = run_dir / f'requests-{reader}.jsonl'
    done, _ = _load_journal(journal_path)

    _append_jsonl(
        journal_path,
        {
            'event': 'header',
            'row': 'MV-73-step2',
            'reader': reader,
            'model': model,
            'lease_id': lease_id,
            'max_model_len': max_model_len,
            'freeze_sha256': hashes,
            'started_at': _utc_now(),
        },
    )

    jobs = _build_jobs(sections, scheme, config, reader)
    role_names = [r['name'] for r in scheme['roles']]
    marks_by_task = {f'mark {k}': m for k, m in enumerate(scheme['marks'], 1)}

    ok_cnt = partial_cnt = err_cnt = skipped_cnt = unans_new = 0
    t_start = time.monotonic()

    for job in jobs:
        jkey = job['job_key']
        prev = done.get(jkey)
        if prev is not None and prev.get('status') == 'ok':
            ok_cnt += 1
            skipped_cnt += 1
            continue

        sec_idx = job['section_index']
        start, end = job['chunk']
        n_chunk = end - start
        view = sections.view(sec_idx)
        if job['task'] == 'roles':
            prompt = build_role_prompt(view, (start, end), scheme)
        else:
            prompt = build_mark_prompt(view, (start, end), marks_by_task[job['task']])

        prompt_bytes = len(prompt.encode('utf-8'))
        labels: list = [None] * n_chunk
        status = 'error'
        err_msg: str | None = None
        finish_reason: str | None = None
        returned_model: str | None = None
        prompt_tokens: int | None = None
        cut = False
        attempts = 0
        req_seconds = 0.0

        for attempt in range(1, MAX_PARSE_ATTEMPTS + 1):
            attempts = attempt
            t0 = time.monotonic()
            try:
                resp = client.chat(
                    model,
                    prompt,
                    max_tokens=int(rcfg['max_tokens']),
                    timeout=float(rcfg['timeout']),
                )
            except Exception as exc:  # noqa: BLE001
                req_seconds += time.monotonic() - t0
                err_msg = f'request_error:{type(exc).__name__}:{exc}'
                status = 'error'
                if backoff_base > 0:
                    time.sleep(backoff_base * attempt)
                continue
            req_seconds += float(resp.get('seconds', time.monotonic() - t0))
            reply = resp.get('text') or ''
            finish_reason = resp.get('finish_reason')
            returned_model = resp.get('model')
            prompt_tokens = resp.get('prompt_tokens')
            cut = bool(resp.get('cut'))

            parsed = (
                parse_roles(reply, n_chunk, role_names)
                if job['task'] == 'roles'
                else parse_marks(reply, n_chunk)
            )
            labels = parsed
            n_none = sum(1 for x in parsed if x is None)
            if n_none == 0:
                status = 'ok'
                err_msg = None
                break
            elif n_none < n_chunk:
                status = 'partial'
                err_msg = f'incomplete_parse:{n_none}/{n_chunk}'
            else:
                status = 'error'
                err_msg = f'incomplete_parse:{n_none}/{n_chunk}'

        n_unans = sum(1 for x in labels if x is None)
        unans_new += n_unans
        if status == 'ok':
            ok_cnt += 1
        elif status == 'partial':
            partial_cnt += 1
        else:
            err_cnt += 1

        rec = {
            'event': 'job',
            'job_key': jkey,
            'stage': job['stage'],
            'task': job['task'],
            'section_index': sec_idx,
            'chunk': [start, end],
            'status': status,
            'attempts': attempts,
            'unanswered': n_unans,
            'labels': labels,
            'error': err_msg,
            'finish_reason': finish_reason,
            'cut': cut,
            'prompt_bytes': prompt_bytes,
            'prompt_tokens': prompt_tokens,
            'returned_model': returned_model,
            'max_model_len': max_model_len,
            'lease_id': lease_id,
            'seconds': round(req_seconds, 3),
            'finished_at': _utc_now(),
        }
        _append_jsonl(journal_path, rec)

    return {
        'row': 'MV-73-step2',
        'stage': 'label',
        'reader': reader,
        'model': model,
        'lease_id': lease_id,
        'total_jobs': len(jobs),
        'ok': ok_cnt,
        'partial': partial_cnt,
        'errors': err_cnt,
        'skipped_ok': skipped_cnt,
        'unanswered_new': unans_new,
        'elapsed_seconds': round(time.monotonic() - t_start, 2),
        'journal_sha256': _sha256_file(journal_path),
    }


# --- Evaluation, Pre-Registered Verdict Rules, Read & Compare -----------------------------------------------------

def evaluate_verdict(
    *,
    total_sentences: int,
    n_both_roles: int,
    relabel_summary: dict,
    outside_A: float | None,
    outside_B: float | None,
    outside_mean: float | None,
    hybrid_overall_role_kappa: float | None,
    hybrid_roles_kappas: dict[str, float | None],
    hybrid_marks_kappas: dict[str, float | None],
    rolled_up_overall_role_kappa: float | None,
    rolled_up_roles_passing: int,
    rolled_up_marks_passing: int,
    rolled_up_mean_mark_kappa: float | None,
    mv67_baseline: dict = MV67_AUDITED_BASELINE,
) -> dict:
    """Mechanically evaluate the exhaustive, mutually exclusive D-034 / MV-73 verdict rules."""
    answered_share = (n_both_roles / total_sentences) if total_sentences > 0 else 0.0
    rel_a = relabel_summary.get('A', {})
    rel_b = relabel_summary.get('B', {})
    relabel_ok = bool(
        rel_a.get('holds')
        and rel_b.get('holds')
        and rel_a.get('all_tasks_hold', False)
        and rel_b.get('all_tasks_hold', False)
    )
    metrics_present = all(
        x is not None
        for x in (
            outside_A,
            outside_B,
            outside_mean,
            hybrid_overall_role_kappa,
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

    delta_rolled_role_k = round(float(rolled_up_overall_role_kappa) - base_role_k, 6)
    delta_out = round(float(outside_mean) - base_out, 6)
    delta_mean_mark_k = round(float(rolled_up_mean_mark_kappa) - base_mean_mark_k, 6)

    hybrid_roles_060 = sum(
        1 for k in hybrid_roles_kappas.values() if k is not None and float(k) >= 0.60
    )
    hybrid_marks_060 = sum(
        1 for k in hybrid_marks_kappas.values() if k is not None and float(k) >= 0.60
    )

    v1_coverage = (
        delta_out <= 0.0200
        and float(outside_A) <= 0.25
        and float(outside_B) <= 0.25
    )
    v2_rolled_roles = (delta_rolled_role_k >= 0.0200) or (
        delta_rolled_role_k >= 0.0 and rolled_up_roles_passing >= base_roles_pass + 1
    )
    v3_hybrid_roles = float(hybrid_overall_role_kappa) >= 0.6000 and hybrid_roles_060 >= 7
    v4_marks = (rolled_up_marks_passing >= base_marks_pass + 1 and hybrid_marks_060 >= 8) or (
        delta_mean_mark_k >= 0.0200
        and rolled_up_marks_passing >= base_marks_pass
        and hybrid_marks_060 >= 8
    )

    f1_role_drop = delta_rolled_role_k < -0.0100 and rolled_up_roles_passing <= base_roles_pass
    f2_hybrid_collapse = float(hybrid_overall_role_kappa) < 0.5800 or hybrid_roles_060 < 6
    f3_coverage_break = delta_out > 0.0500 or float(outside_A) > 0.25 or float(outside_B) > 0.25
    f4_no_advance = (
        delta_rolled_role_k <= 0.0
        and rolled_up_roles_passing <= base_roles_pass
        and rolled_up_marks_passing <= base_marks_pass
        and float(hybrid_overall_role_kappa) <= base_role_k
    )

    if v1_coverage and v2_rolled_roles and v3_hybrid_roles and v4_marks:
        verdict = 'supports hybrid v4'
    elif f1_role_drop or f2_hybrid_collapse or f3_coverage_break or f4_no_advance:
        verdict = 'does not advance over v3'
    else:
        verdict = 'mixed / partial advance'

    return {
        'verdict': verdict,
        'checks': {
            'V1_coverage_preserved': v1_coverage,
            'V2_rolled_up_roles_improved': v2_rolled_roles,
            'V3_hybrid_roles_reliable': v3_hybrid_roles,
            'V4_marks_improved': v4_marks,
            'F1_rolled_up_role_degradation': f1_role_drop,
            'F2_hybrid_role_collapse': f2_hybrid_collapse,
            'F3_coverage_breakdown': f3_coverage_break,
            'F4_no_metric_advance': f4_no_advance,
        },
        'summary_figures': {
            'delta_rolled_up_overall_role_kappa': round(delta_rolled_role_k, 4),
            'delta_outside_mean_share': round(delta_out, 4),
            'delta_rolled_up_mean_mark_kappa': round(delta_mean_mark_k, 4),
            'hybrid_roles_passing_060': hybrid_roles_060,
            'hybrid_marks_passing_060': hybrid_marks_060,
            'rolled_up_roles_passing_060': rolled_up_roles_passing,
            'rolled_up_marks_passing_060': rolled_up_marks_passing,
        },
    }


def read_hybrid_report(
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    prereg_path: Path = DEFAULT_PREREG,
) -> dict:
    """Aggregate Step 2 journals into ``run/table.jsonl`` and ``run/report.json`` (hybrid metrics)."""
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
        'row': 'MV-73-step2',
        'decision': 'D-112',
        'version': 'd112-v4-hybrid',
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
    """Roll up MV-73 hybrid predictions onto MV-67 v3, benchmark against MV-67 reference, and score verdict."""
    out_dir, _, _, config, _, freeze_obj, hashes = verify_freeze(out_dir, prereg_path=prereg_path)
    run_dir = out_dir / 'run'
    hybrid_table_path = run_dir / 'table.jsonl'
    hybrid_report_path = run_dir / 'report.json'
    if not hybrid_table_path.is_file() or not hybrid_report_path.is_file():
        raise SystemExit('refused: run read before compare (missing run/table.jsonl or run/report.json)')

    mv67_report_path = Path(mv67_dir) / 'run' / 'report.json'
    if not mv67_report_path.is_file():
        raise SystemExit(f'refused: missing MV-67 baseline report {mv67_report_path}')
    exp_mv67_rep_sha = freeze_obj.get('upstream_sha256', {}).get('mv67-r313/run/report.json')
    got_mv67_rep_sha = _sha256_file(mv67_report_path)
    if exp_mv67_rep_sha and got_mv67_rep_sha != exp_mv67_rep_sha:
        raise SystemExit('refused: MV-67 report.json SHA-256 mismatch against frozen Step 1 record')

    hybrid_rows = [
        json.loads(line)
        for line in hybrid_table_path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    hybrid_report = json.loads(hybrid_report_path.read_bytes())

    rolled_rows = rollup_hybrid_table_rows(hybrid_rows)
    rolled_table_path = run_dir / 'table_rolled_up.jsonl'
    rolled_lines = [json.dumps(r, ensure_ascii=False, allow_nan=False) for r in rolled_rows]
    rolled_table_sha = _atomic_write_text(
        rolled_table_path,
        '\n'.join(rolled_lines) + '\n',
        mode=0o600,
    )

    boot_cfg = config['gates']['bootstrap']
    resamples = int(boot_cfg['resamples'])
    seed = int(boot_cfg['seed'])
    ci_level = float(boot_cfg['ci'])
    docs = [r['doc'] for r in rolled_rows]
    unique_docs, weights = _doc_bootstrap_weights(docs, resamples, seed)

    parent_roles = list(PARENT_TO_ROLES.keys())
    parent_marks = list(PARENT_TO_MARKS.keys())
    rolled_eval = _evaluate_table_rows(
        rolled_rows,
        parent_roles,
        parent_marks,
        unique_docs=unique_docs,
        weights=weights,
        ci_level=ci_level,
        kappa_bar=float(config['gates']['kappa']['least']),
        outside_bar=float(config['gates']['outside']['most']),
    )
    rolled_eval.pop('_boot', None)
    rolled_eval['overall_role_kappa'].pop('raw_kappa', None)
    rolled_eval['outside'].pop('raw_mean_share', None)

    def _diff(a: float | None, b: float | None) -> float | None:
        return None if (a is None or b is None) else round(float(a) - float(b), 4)

    rolled_role_by_name = {r['name']: r for r in rolled_eval['roles']}
    rolled_mark_by_name = {m['name']: m for m in rolled_eval['marks']}
    base = MV67_AUDITED_BASELINE

    deltas = {
        'overall_role_kappa_rolled_up_vs_mv67': _diff(
            rolled_eval['overall_role_kappa']['kappa'], base['overall_role_kappa']
        ),
        'overall_role_kappa_hybrid_vs_mv67': _diff(
            hybrid_report['overall_role_kappa']['kappa'], base['overall_role_kappa']
        ),
        'outside_mean_share_vs_mv67': _diff(
            hybrid_report['outside']['mean_share'], base['outside_mean_share']
        ),
        'mean_mark_kappa_rolled_up_vs_mv67': _diff(
            rolled_eval['mean_mark_kappa'], base['mean_mark_kappa']
        ),
        'per_parent_role_kappa': {
            rname: _diff(rolled_role_by_name[rname]['kappa'], base['per_role_kappa'][rname])
            for rname in parent_roles
        },
        'per_parent_mark_kappa': {
            mname: _diff(rolled_mark_by_name[mname]['kappa'], base['per_mark_kappa'][mname])
            for mname in parent_marks
        },
    }

    verdict = evaluate_verdict(
        total_sentences=hybrid_report['population']['sentences'],
        n_both_roles=hybrid_report['overall_role_kappa']['n_both'],
        relabel_summary=hybrid_report['relabel']['summary'],
        outside_A=hybrid_report['outside']['share_A'],
        outside_B=hybrid_report['outside']['share_B'],
        outside_mean=hybrid_report['outside']['mean_share'],
        hybrid_overall_role_kappa=hybrid_report['overall_role_kappa']['kappa'],
        hybrid_roles_kappas={r['name']: r['kappa'] for r in hybrid_report['roles']},
        hybrid_marks_kappas={m['name']: m['kappa'] for m in hybrid_report['marks']},
        rolled_up_overall_role_kappa=rolled_eval['overall_role_kappa']['kappa'],
        rolled_up_roles_passing=rolled_eval['roles_passing_kappa'],
        rolled_up_marks_passing=rolled_eval['marks_passing_kappa'],
        rolled_up_mean_mark_kappa=rolled_eval['mean_mark_kappa'],
        mv67_baseline=base,
    )

    comparison_obj = {
        'row': 'MV-73-step2-compare',
        'decision': 'D-112',
        'version': 'd112-v4-hybrid',
        'comparison_mode': 'unpaired_fresh_population_vs_mv67_reference',
        'generated_at': _utc_now(),
        'freeze_sha256': hashes,
        'mv73_hybrid_table_sha256': _sha256_file(hybrid_table_path),
        'mv73_rolled_up_table_sha256': rolled_table_sha,
        'mv67_v3_report_sha256': got_mv67_rep_sha,
        'population': hybrid_report['population'],
        'hybrid': {
            'overall_role_kappa': hybrid_report['overall_role_kappa'],
            'outside': hybrid_report['outside'],
            'roles': hybrid_report['roles'],
            'roles_passing_kappa': hybrid_report['roles_passing_kappa'],
            'marks': hybrid_report['marks'],
            'marks_passing_kappa': hybrid_report['marks_passing_kappa'],
            'mean_mark_kappa': hybrid_report['mean_mark_kappa'],
        },
        'rolled_up': rolled_eval,
        'mv67_reference': base,
        'deltas': deltas,
        'verdict': verdict,
    }
    comp_path = run_dir / 'comparison.json'
    comp_sha = _atomic_write_text(
        comp_path,
        json.dumps(comparison_obj, indent=2, ensure_ascii=False) + '\n',
        mode=0o600,
    )
    comparison_obj['comparison_sha256'] = comp_sha
    return comparison_obj


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-73 (D-112 v4): selective hybrid 9-role + 10-mark freeze, local labelling, read & compare.'
    )
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_freeze = sub.add_parser('freeze', help='Step 1 freeze (0 model requests, 0 fits, $0.00 USD).')
    p_freeze.add_argument('--moves-dir', type=Path, default=DEFAULT_MOVES_DIR)
    p_freeze.add_argument('--out', type=Path, default=DEFAULT_OUT_DIR)
    p_freeze.add_argument('--prereg', type=Path, default=DEFAULT_PREREG)
    p_freeze.add_argument('--target-sentences', type=int, default=TARGET_SENTENCES)
    p_freeze.add_argument('--min-documents', type=int, default=MIN_DOCUMENTS)

    p_label = sub.add_parser('label', help='Step 2 local labelling for Reader A (c0) or Reader B (c2).')
    p_label.add_argument('reader', choices=('A', 'B'))
    p_label.add_argument('--out', type=Path, default=DEFAULT_OUT_DIR)
    p_label.add_argument('--prereg', type=Path, default=DEFAULT_PREREG)
    p_label.add_argument('--base-url', type=str, default=None)
    p_label.add_argument('--env-file', type=Path, default=None)

    p_read = sub.add_parser('read', help='Step 2 aggregate journals into hybrid report.json and table.jsonl.')
    p_read.add_argument('--out', type=Path, default=DEFAULT_OUT_DIR)
    p_read.add_argument('--prereg', type=Path, default=DEFAULT_PREREG)

    p_comp = sub.add_parser(
        'compare',
        help='Step 2 roll up hybrid predictions onto MV-67 v3, benchmark against MV-67 reference, and score verdict.',
    )
    p_comp.add_argument('--out', type=Path, default=DEFAULT_OUT_DIR)
    p_comp.add_argument('--mv67-dir', type=Path, default=DEFAULT_MV67_DIR)
    p_comp.add_argument('--prereg', type=Path, default=DEFAULT_PREREG)

    args = parser.parse_args(argv)
    if args.cmd == 'freeze':
        res = freeze(
            moves_dir=args.moves_dir,
            out_dir=args.out,
            prereg_path=args.prereg,
            target_sentences=args.target_sentences,
            min_documents=args.min_documents,
        )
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
        res = read_hybrid_report(args.out, prereg_path=args.prereg)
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
        'mv73_rolled_up_table_sha256': res['mv73_rolled_up_table_sha256'],
        'verdict': res['verdict'],
        'deltas': res['deltas'],
    }
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
