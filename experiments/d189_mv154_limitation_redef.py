"""MV-154 (D-188 / D-189): Refined 3-gate ``states_a_limitation`` definition and zero-leakage
held-out agreement evaluation on ``output/moves/mv136-r313/public.jsonl`` (40 docs, 3,360 sentences).

Cleanly reuses prompt-building, local-reader, repeat-slice, validity, and ``Fraction`` kappa
helpers from ``experiments/d162_limitation_mark.py``, ``experiments/d112_v3_scheme.py``,
``experiments/d132_definition_round.py``, and ``experiments/d114_atomic_scheme.py`` without
modifying any prior ``experiments/*.py`` file.

Strictly LLM-built and provisional (D-188, D-189, D-167, D-162, D-161, D-034, D-023, D-050,
D-069, D-081, D-089, D-102): no person judged a held-out sentence in Step 1/2, unwired in product
code by design, changes no flag/gate/default, ``$0.00`` USD cloud spend, and locked private
``test_half`` (29 docs) and ``MV-33`` (7 docs) are completely untouched.

Strict Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash pinned upstream
files as raw bytes and verify structural metadata (doc/section/sentence counts, exact coordinate
alignment with ``table-public.jsonl`` with ``table_oob = 0``, deterministic job-plan counts and
digests, and 6-pair document-ID isolation with ``0`` overlap). They NEVER read, inspect, print,
or summarize real sentence texts or real role/mark label values, and NEVER make LLM, GPU, or
network calls. Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv154-r313/freeze.json``.

Caller: its own command line, unwired in product code by design::

    python -m experiments.d189_mv154_limitation_redef freeze
    python -m experiments.d189_mv154_limitation_redef verify-freeze [--allow-step2]
    python -m experiments.d189_mv154_limitation_redef read-gemma [--model "$GQ_MODEL"] [--repair]
    python -m experiments.d189_mv154_limitation_redef read-qwen [--model "$GQ_MODEL"] [--repair]
    python -m experiments.d189_mv154_limitation_redef score
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import NamedTuple

import numpy as np

from experiments import d112_v3_scheme as v3
from experiments import d114_atomic_scheme as d114
from experiments import d132_definition_round as d132
from experiments import d162_limitation_mark as d162

ROW = 'MV-154'
DECISION = 'D-189'
RULINGS = ('D-188', 'D-189')
GATE = 'd189_mv154_limitation_redef'
VERSION = 'd189-mv154-limitation-redef-v1'
REPO = Path(__file__).resolve().parents[1]

MARK = 'states_a_limitation'
ARMS = ('V1', 'V2')
ARM_LABELS = {'V1': 'mv136_baseline', 'V2': 'mv154_refined'}
READERS = ('gemma', 'qwen')
MODELS = dict(d162.MODELS)  # {'gemma': 'c2.gemma-26b', 'qwen': 'c0.qwen3.8-27b-hq'}
READINGS = tuple(f'{who}-{arm}' for who in READERS for arm in ARMS)
STAGES = ('check-v2', 'v1', 'v2')

BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 154001

# Exact Fraction bars (D-189)
BARS = {
    'answered': '0.95',
    'twice': '0.95',
    'same': '0.90',
    'synthetic_overall_right': 21,
    'synthetic_overall_total': 24,
    'synthetic_ext_pol_right': 5,
    'synthetic_ext_pol_total': 6,
    'kappa_v2': '0.60',
    'delta_kappa': '0.10',
    'delta_ci_lo_gt': '0.0',
    'mean_yes_rate_lo': '0.02',
    'mean_yes_rate_hi': '0.15',
    'yes_rate_ratio_max': '2.0',
    'beside_share': '0.35',
    'beside_of_all': '0.01',
    'beside_docs': 10,
}

EXPECTED_UPSTREAM_SHA256: dict[str, str] = {
    'mv136/public.jsonl': '81f2d74e5b5c9d16e0c9815518b11faea723e1458a32e753e4a112f92d23d4e7',
    'mv136/wording.json': '1c991c8ce8695a6ffbd3ca5fc5ce6ba124e2fab0d71f5495b892a525bf9764fb',
    'mv134/table-public.jsonl': '665f29fd790b0f57d6f99db3c4a081fbbd0542ee23e7a547e8e09c9344bde2c7',
}

STEP1_FILES = frozenset({'freeze.json'})
STEP2_ALLOWED_TOP = frozenset({'freeze.json', 'results.json', 'needs-repair.json', 'run'})

DISCLAIMER = (
    'Strictly LLM-built and provisional (D-188, D-189, D-167, D-162, D-161, D-034, D-023, D-050, '
    'D-069, D-081, D-089, D-102): no person judged a held-out sentence in Step 1/2, unwired by '
    'design in product code, changes no flag/gate/default, $0.00 USD cloud spend, and locked '
    'private test_half (29 docs) and MV-33 (7 docs) are completely untouched.'
)

VERDICT_RULES = {
    'not_measured': (
        'Any (reader, arm) fails validity (answered >= 0.95, repeat_answered_twice >= 0.95, '
        'repeat_same >= 0.90 after at most 1 repair) OR either reader fails the 24-item Arm V2 '
        'synthetic rule-check gate (>= 21/24 overall AND >= 5/6 external-work + polemic).'
    ),
    'definition_agreed_and_adds_beyond_role': (
        'Valid & synthetic checks pass, kappa(V2) >= 0.60, paired delta_kappa >= +0.10 with '
        '95% CI lo > 0.0, mean_yes_rate(V2) in [0.02, 0.15], yes_rate_ratio(V2) <= 2.0, AND '
        'role complementarity holds (beside_share >= 0.35, beside_of_all >= 0.01, beside_docs >= 10).'
    ),
    'definition_agreed_largely_covered_by_role': (
        'Valid & synthetic checks pass and all primary agreement/delta/base-rate bars hold, '
        'but role complementarity does not hold.'
    ),
    'definition_below_agreement_bar': 'Otherwise.',
    'trigger_operator_page': (
        'verdict in {"definition_agreed_and_adds_beyond_role", "definition_agreed_largely_covered_by_role"}'
    ),
}

# Frozen Arm V2 (mv154_refined) states_a_limitation dict — EXACT, drop-in mv136_limitation_wording.json schema
ARM_V2_MARK: dict = {
    'name': 'states_a_limitation',
    'definition': (
        "States an unresolved constraint, weakness, gap, or ceiling of THIS work's study, data, "
        'model, estimator, or claims, or an intrinsic mathematical, statistical, inferential, or '
        'operational bound of a procedure analyzed in this work — including non-systematic '
        'sampling, missing/noisy records, unmeasured confounders, restrictive assumptions limiting '
        'generalization, formal non-invariance ("standardizes A but leaves B sensitive to C"), '
        'inferential ceilings ("can show plausibility, never causal truth"), or demonstrated '
        'runtime/memory bottlenecks.'
    ),
    'test': (
        'Does SENTENCE itself state an unresolved methodological, data, formal/mathematical, '
        "inferential, generalizability, or operational limitation of this work's inquiry or of an "
        "analytical procedure evaluated in it (rather than criticizing other people's work or "
        'describing problems in the external world)?'
    ),
    'no': (
        'HARD EXCLUSIONS (force "no"): '
        '(1) EXTERNAL-WORK & RIVAL CRITICISM: Faulting other people\'s papers, cited literature, '
        'external baselines motivating this work, or rival critics/schools ("Prior studies [4, 8] '
        'ignore sensor noise", "Published surveys rarely test drift", "My opponent\'s accounting is '
        'flawed"). '
        '(2) PHENOMENON, HISTORICAL, OR TARGET-SUBJECT TROUBLE: Scarcity, uncertainty, conflict, '
        'moral/institutional failings, macro risks, specimen discrepancies, or classified failure '
        'modes inside the real-world phenomenon or target system studied rather than in the '
        "inquiry's own data, method, or inference. "
        '(3) RESOLVED OR CHECKED ISSUES: Obstacles overcome in the same sentence ("Standard proofs '
        'fail locally, but global stability is certified"), active safeguards ("Clipping prevents '
        'divergence"), or reasons for a completed robustness check ("Construct Z had the widest '
        'error, so we added a fourth item"). '
        '(4) NEUTRAL SCOPE, PREPROCESSING, & METRICS: Defect-free domain/unit exclusions ("Prices '
        'exclude tax"), routine cleaning steps ("We dropped duplicate frames"), and neutral '
        'loss/error/failure-rate measurements ("We minimize L2 loss", "Outages fell 12%"). '
        '(5) CONTEXT BLEED: Never mark "yes" when the limitation appears only in Context before or '
        'Context after while SENTENCE itself is neutral setup.'
    ),
    'threshold_calibration': (
        'THREE-GATE CHECKLIST (all three must pass on SENTENCE itself, else answer "no"): '
        '[Gate 1: Apparatus vs. World] The constraint must limit epistemological or analytical '
        'machinery (study design, dataset, model, estimator, proof, or inferential reach), NOT '
        'actors, institutions, history, or classified error modes of the phenomenon studied. '
        "[Gate 2: Ownership] It must bound this work's own study/claims/benchmarks or state an "
        'intrinsic formal/inferential ceiling of an analyzed procedure, NOT critique external '
        'prior studies, motivating baselines, or rival authors. '
        '[Gate 3: Unresolved] It must remain an open constraint in SENTENCE, NOT be overcome in a '
        '"but/yet" clause, prevented by design, or merely motivate a completed sensitivity check. '
        'Formal ceilings and operational bottlenecks count as "yes" even without catastrophic '
        'failure words.'
    ),
    'yes_line': True,
    'contrastive_boundaries': [
        {
            'against': 'evaluative',
            'rule': (
                'Positive praise ("accurate and stable") and polemical or normative criticism of '
                'rival authors, doctrines, or social institutions are evaluative=yes, '
                'states_a_limitation=no; states_a_limitation requires an unresolved analytical, '
                'data, formal, or operational constraint of this inquiry.'
            ),
        },
        {
            'against': 'causal_or_explanatory',
            'rule': (
                'Explaining how real-world hardships arise or classifying failure mechanisms of a '
                'benchmarked target system is causal_or_explanatory=yes, states_a_limitation=no; '
                'mark states_a_limitation=yes only when the sentence states an unresolved '
                "constraint of the inquiry's own study, data, model, or inference."
            ),
        },
        {
            'against': 'comparative_or_contrastive',
            'rule': (
                'Contrasting flaws or omissions of cited prior studies/baselines against the '
                'present work to motivate it is comparative_or_contrastive=yes, '
                'states_a_limitation=no; mark states_a_limitation=yes only when the unresolved '
                "constraint or trade-off applies to this work's own method, analysis, or "
                'conclusions.'
            ),
        },
    ],
    'examples': [
        {
            'text': (
                'Because our archival audit sampled only three coastal clinics as illustrative '
                'cases, we make no claim about national prevalence.'
            ),
            'doc': 'synthetic-mv154-v1',
            'section': 'syn-mv154-lim-1',
        },
        {
            'text': (
                'Rank rescaling aligns marginal medians across batches but leaves tail quantiles '
                'sensitive to the chosen reference distribution.'
            ),
            'doc': 'synthetic-mv154-v1',
            'section': 'syn-mv154-lim-2',
        },
        {
            'text': (
                'Extrapolating from unverified intermediate premises can at best show internal '
                'plausibility, never establish causal truth.'
            ),
            'doc': 'synthetic-mv154-v1',
            'section': 'syn-mv154-lim-3',
        },
        {
            'text': (
                'As our latency measurements show, sequential token decoding exceeds the 15 ms '
                'feedback budget even on current accelerators.'
            ),
            'doc': 'synthetic-mv154-v1',
            'section': 'syn-mv154-lim-4',
        },
    ],
    'near_misses': [
        {
            'text': (
                'Earlier network studies [6, 11] assume ideal sensors and do not certify '
                'stability under packet loss.'
            ),
            'why_not': (
                'Critiques external prior studies to motivate the paper rather than stating a '
                'limitation of this work -> no.'
            ),
        },
        {
            'text': (
                "My opponent's valuation scheme disregards annual maintenance and rests on a "
                'muddled notion of capital.'
            ),
            'why_not': (
                "Criticism of another author's argument rather than a constraint of this inquiry "
                '-> no.'
            ),
        },
        {
            'text': (
                'During the 1921 drought, valley irrigators lacked sufficient reservoir water to '
                'flush canals, leaving downstream salinity highly uncertain.'
            ),
            'why_not': (
                'Historical scarcity and uncertainty in the phenomenon studied, not a flaw in '
                "the author's data or method -> no."
            ),
        },
        {
            'text': (
                "A routing agent may fail either by misclassifying the user's intent or by "
                'calling an incompatible backend tool.'
            ),
            'why_not': (
                'Analytical taxonomy of failure modes in the target system under study, not a '
                "limitation of this paper's method -> no."
            ),
        },
        {
            'text': (
                'Standard convex bounds fail near the switching surface, but our piecewise '
                'barrier certificate verifies global convergence across all tested loads.'
            ),
            'why_not': (
                'Local proof obstacle overcome within the same sentence to establish a positive '
                'result -> no.'
            ),
        },
        {
            'text': (
                'Subscale D had the widest standard error in the three-item model, so we added a '
                'fourth questionnaire item to confirm that estimates stayed stable.'
            ),
            'why_not': (
                'Motivates a completed robustness check rather than flagging an unresolved '
                'limitation -> no.'
            ),
        },
    ],
}

# Binding 24-item Synthetic Rule-Check Suite (0 5-gram overlap with ARM_V2_MARK or MV-139)
SYNTHETIC_CHECKS: tuple[dict, ...] = (
    # 8 positives: 2 own_study_sampling_data, 2 formal_non_invariance, 2 inferential_ceiling, 2 runtime_bottleneck
    {
        'id': 'syn-pos-01',
        'yes': True,
        'kind': 'own_study_sampling_data',
        'external_or_polemic': False,
        'frame': (
            'Our harbor logbook covers only four summer piers, so we cannot generalize the salinity trends to winter estuaries.',
        ),
    },
    {
        'id': 'syn-pos-02',
        'yes': True,
        'kind': 'own_study_sampling_data',
        'external_or_polemic': False,
        'frame': (
            'Several orchard thermometers failed during the April frost, leaving unrecorded temperature gaps in our field dataset.',
        ),
    },
    {
        'id': 'syn-pos-03',
        'yes': True,
        'kind': 'formal_non_invariance',
        'external_or_polemic': False,
        'frame': (
            'Log-ratio normalization stabilizes geometric means across runs while leaving higher-order variance components dependent on baseline scaling.',
        ),
    },
    {
        'id': 'syn-pos-04',
        'yes': True,
        'kind': 'formal_non_invariance',
        'external_or_polemic': False,
        'frame': (
            'The spectral projection preserves pairwise distances among cluster centers yet remains sensitive to arbitrary rotation of the nuisance subspace.',
        ),
    },
    {
        'id': 'syn-pos-05',
        'yes': True,
        'kind': 'inferential_ceiling',
        'external_or_polemic': False,
        'frame': (
            'Cross-sectional survey correlations alone can demonstrate temporal coincidence, never prove directional mediation.',
        ),
    },
    {
        'id': 'syn-pos-06',
        'yes': True,
        'kind': 'inferential_ceiling',
        'external_or_polemic': False,
        'frame': (
            'Without randomized exposure assignment, our observational regression identifies predictive association rather than true treatment efficacy.',
        ),
    },
    {
        'id': 'syn-pos-07',
        'yes': True,
        'kind': 'runtime_bottleneck',
        'external_or_polemic': False,
        'frame': (
            'Our profiling runs confirm that dense pairwise graph inversion exhausts host memory once node counts pass fifty thousand.',
        ),
    },
    {
        'id': 'syn-pos-08',
        'yes': True,
        'kind': 'runtime_bottleneck',
        'external_or_polemic': False,
        'frame': (
            'Even after kernel fusion, our exact dynamic-programming decoder takes forty seconds per audio clip, precluding live deployment.',
        ),
    },
    # 16 negatives: 3 cited_prior_work, 3 opponent_polemic, 3 world_trouble, 3 target_system_error_mode,
    # 2 overcome_or_completed_check, 2 no_context_bleed
    {
        'id': 'syn-neg-01',
        'yes': False,
        'kind': 'cited_prior_work',
        'external_or_polemic': True,
        'frame': (
            'Previous acoustic trackers [3, 14] neglect reverberation indoors and fail to evaluate multi-speaker overlap.',
        ),
    },
    {
        'id': 'syn-neg-02',
        'yes': False,
        'kind': 'cited_prior_work',
        'external_or_polemic': True,
        'frame': (
            'Existing soil-moisture atlases [9] rely on coarse satellite grids and omit subsurface drainage altogether.',
        ),
    },
    {
        'id': 'syn-neg-03',
        'yes': False,
        'kind': 'cited_prior_work',
        'external_or_polemic': True,
        'frame': (
            'Conventional traffic simulators [2, 17] assume uniform driver reaction times, which motivates our stochastic formulation.',
        ),
    },
    {
        'id': 'syn-neg-04',
        'yes': False,
        'kind': 'opponent_polemic',
        'external_or_polemic': True,
        'frame': (
            'The rival commentator confuses municipal debt with private insolvency and ignores basic ledger arithmetic.',
        ),
    },
    {
        'id': 'syn-neg-05',
        'yes': False,
        'kind': 'opponent_polemic',
        'external_or_polemic': True,
        'frame': (
            'Critics of the guild charter offer only hollow rhetoric while overlooking decades of apprentice testimony.',
        ),
    },
    {
        'id': 'syn-neg-06',
        'yes': False,
        'kind': 'opponent_polemic',
        'external_or_polemic': True,
        'frame': (
            'His treatise on maritime tariffs rests on contradictory premises and misreads every customs statute it cites.',
        ),
    },
    {
        'id': 'syn-neg-07',
        'yes': False,
        'kind': 'world_trouble',
        'external_or_polemic': False,
        'frame': (
            'After the 1894 blizzard, mountain rail crews lacked coal reserves to clear the pass, delaying timber shipments for weeks.',
        ),
    },
    {
        'id': 'syn-neg-08',
        'yes': False,
        'kind': 'world_trouble',
        'external_or_polemic': False,
        'frame': (
            'Chronic underfunding in rural ferry districts left dock pilings corroded and schedules unreliable throughout the decade.',
        ),
    },
    {
        'id': 'syn-neg-09',
        'yes': False,
        'kind': 'world_trouble',
        'external_or_polemic': False,
        'frame': (
            'Provincial weavers struggled with erratic flax harvests and volatile guild levies during the post-war slump.',
        ),
    },
    {
        'id': 'syn-neg-10',
        'yes': False,
        'kind': 'target_system_error_mode',
        'external_or_polemic': False,
        'frame': (
            'A kiln controller malfunctions either when the thermocouple lead opens or when the relay contacts weld shut.',
        ),
    },
    {
        'id': 'syn-neg-11',
        'yes': False,
        'kind': 'target_system_error_mode',
        'external_or_polemic': False,
        'frame': (
            'Automated parcel sorters typically err by misreading smeared barcodes or diverting oversized crates down narrow chutes.',
        ),
    },
    {
        'id': 'syn-neg-12',
        'yes': False,
        'kind': 'target_system_error_mode',
        'external_or_polemic': False,
        'frame': (
            'A marine autopilot loses heading lock under two mechanisms: compass magnetic interference or hydraulic rudder lag.',
        ),
    },
    {
        'id': 'syn-neg-13',
        'yes': False,
        'kind': 'overcome_or_completed_check',
        'external_or_polemic': False,
        'frame': (
            'Explicit Euler steps oscillate near stiff boundaries, yet our implicit midpoint solver guarantees unconditional damping across every regime.',
        ),
    },
    {
        'id': 'syn-neg-14',
        'yes': False,
        'kind': 'overcome_or_completed_check',
        'external_or_polemic': False,
        'frame': (
            'Cluster three showed the highest leave-one-out variance, so we ran a jackknife sensitivity check confirming identical rank ordering.',
        ),
    },
    {
        'id': 'syn-neg-15',
        'yes': False,
        'kind': 'no_context_bleed',
        'external_or_polemic': False,
        'frame': (
            'We recorded hourly buoy drift across twelve Baltic stations using standard GPS transponders.',
            'However, ice cover disabled half the receivers in February, severely limiting winter coverage.',
        ),
    },
    {
        'id': 'syn-neg-16',
        'yes': False,
        'kind': 'no_context_bleed',
        'external_or_polemic': False,
        'frame': (
            'The pottery catalog lists vessel diameters, clay temper, and firing temperatures for each excavated trench.',
            'However, missing stratigraphic notes prevent us from assigning reliable dates to the lower layers.',
        ),
    },
)


class At(NamedTuple):
    """All pinned input and output paths for MV-154. Only ``out`` is ever written."""
    out: Path
    public_jsonl: Path
    v1_wording_json: Path
    table_public_jsonl: Path
    mv139b_key_json: Path
    mv136_sample_jsonl: Path
    discovery_table_jsonl: Path
    mv40_freeze_json: Path
    mv33_freeze_json: Path
    expected_sha256: dict[str, str] | None = EXPECTED_UPSTREAM_SHA256


PRODUCTION = At(
    out=d132.MOVES / 'mv154-r313',
    public_jsonl=d132.MOVES / 'mv136-r313' / 'public.jsonl',
    v1_wording_json=d132.MOVES / 'mv136-r313' / 'wording.json',
    table_public_jsonl=d132.MOVES / 'mv134-r313' / 'table-public.jsonl',
    mv139b_key_json=d132.MOVES / 'mv139b-r313' / 'key-limitation-public-r313-b-e58c307aa357.json',
    mv136_sample_jsonl=d132.MOVES / 'mv136-r313' / 'sample.jsonl',
    discovery_table_jsonl=d132.MOVES / 'mv84-r313' / 'table_compat.jsonl',
    mv40_freeze_json=d132.MOVES / 'mv40-r313' / 'freeze.json',
    mv33_freeze_json=d132.MOVES / 'mv33-r313' / 'freeze.json',
)

_CODE_MODULES = (
    'd112_v3_scheme',
    'd114_atomic_scheme',
    'd132_definition_round',
    'd162_limitation_mark',
    'd189_mv154_limitation_redef',
)

# Mean seconds per short mark request (from stored MV-128/MV-136 timings)
SECONDS_PER_MARK_CALL = {'gemma': 0.35, 'qwen': 1.47}


def _refuse(text: str) -> SystemExit:
    return SystemExit(f'refused: {text}')


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text.lower())


def _ngrams(texts: list[str], n: int = 5) -> set[tuple[str, ...]]:
    out: set[tuple[str, ...]] = set()
    for text in texts:
        toks = _tokens(text)
        for i in range(len(toks) - n + 1):
            out.add(tuple(toks[i:i + n]))
    return out


def extract_mark_texts(mark: dict) -> list[str]:
    """Collect every text string inside a mark schema dict for n-gram overlap verification."""
    out: list[str] = []
    for k in ('definition', 'test', 'no', 'threshold_calibration'):
        if mark.get(k):
            out.append(str(mark[k]))
    for cb in mark.get('contrastive_boundaries', ()):
        if cb.get('rule'):
            out.append(str(cb['rule']))
    for ex in mark.get('examples', ()):
        if ex.get('text'):
            out.append(str(ex['text']))
    for nm in mark.get('near_misses', ()):
        if nm.get('text'):
            out.append(str(nm['text']))
        if nm.get('why_not'):
            out.append(str(nm['why_not']))
    return out


def ngram_overlaps(texts_a: list[str], texts_b: list[str], n: int = 5) -> set[tuple[str, ...]]:
    return _ngrams(texts_a, n) & _ngrams(texts_b, n)


def synthetic_check_rows() -> list[dict]:
    """Build v3-compatible view rows for all 24 synthetic checks (target sentence is index 0)."""
    rows = []
    for k, item in enumerate(SYNTHETIC_CHECKS):
        frame = list(item['frame'])
        rows.append({
            'doc': f'mv154-check-{k:02d}',
            'section': item['id'],
            'area': 'synthetic',
            'use': 'main',
            'heading': None,
            'paragraphs': [{'text': ' '.join(frame), 'frame': frame}],
            'stretch': [0, 1],
            'source': 'synthetic',
        })
    return rows


def build_jobs(stage: str, rows: list[dict]) -> list[dict]:
    """Deterministic job list per stage (matching d162_limitation_mark chunking & 10% repeat slice)."""
    base = stage.removesuffix('-repair')
    if base == 'check-v2':
        return [
            dict(job_key=f'first:{k}:V2', stage='first', unit=k, task='V2', row=k, chunk=[0, 1])
            for k in range(len(rows))
        ]
    if base not in ('v1', 'v2'):
        raise _refuse(f'unknown stage {stage!r}')
    task = base.upper()
    return [
        dict(j, task=task, job_key=f"{j['stage']}:{j['unit']}:{task}")
        for j in d132.build_jobs('round1', rows)
        if j['task'] == 'M'
    ]


def code_hashes() -> dict[str, str]:
    files = [REPO / 'experiments' / f'{name}.py' for name in _CODE_MODULES]
    return {str(p.relative_to(REPO)): d132._sha(p.read_bytes()) for p in files}


def _input_paths(at: At) -> dict[str, Path]:
    return {
        'mv136/public.jsonl': at.public_jsonl,
        'mv136/wording.json': at.v1_wording_json,
        'mv134/table-public.jsonl': at.table_public_jsonl,
        'mv139b/key.json': at.mv139b_key_json,
        'mv136/sample.jsonl': at.mv136_sample_jsonl,
        'mv84/table_compat.jsonl': at.discovery_table_jsonl,
        'mv40/freeze.json': at.mv40_freeze_json,
        'mv33/freeze.json': at.mv33_freeze_json,
    }


def _hash_inputs(at: At) -> dict[str, str]:
    out: dict[str, str] = {}
    for key, path in _input_paths(at).items():
        if not path.is_file():
            raise _refuse(f'missing pinned input {key}: {path}')
        digest = d132._sha(path.read_bytes())
        if at.expected_sha256 is not None and key in at.expected_sha256:
            if digest != at.expected_sha256[key]:
                raise _refuse(f'pinned input {key} differs from expected sha256 ({digest} != {at.expected_sha256[key]})')
        out[key] = digest
    return out


def _blind_structural_inspection(at: At) -> dict:
    """Strictly structural inspection of public.jsonl, table-public.jsonl, and isolation doc IDs.

    NEVER inspects, prints, or aggregates real sentence text strings or real role/mark label values.
    """
    pub_rows = d132.load_rows(at.public_jsonl)
    tbl_rows = d132.load_rows(at.table_public_jsonl)

    pub_coords: list[tuple[str, str, int]] = []
    pub_docs: set[str] = set()
    by_source: dict[str, dict[str, set | int]] = {}
    table_oob = 0

    for r in pub_rows:
        doc = str(r['doc'])
        sec = str(r['section'])
        src = str(r['source'])
        a, b = int(r['stretch'][0]), int(r['stretch'][1])
        # Structural length only: count frame list lengths without touching any sentence string
        n_frame = sum(len(p['frame']) for p in r['paragraphs'])
        if not (0 <= a < b <= n_frame):
            table_oob += 1
        pub_docs.add(doc)
        bucket = by_source.setdefault(src, {'docs': set(), 'sections': set(), 'sentences': 0})
        bucket['docs'].add(doc)
        bucket['sections'].add((doc, sec))
        bucket['sentences'] += (b - a)
        for i in range(a, b):
            pub_coords.append((doc, sec, i))

    tbl_coords = [(str(r['doc']), str(r['section']), int(r['sentence'])) for r in tbl_rows]
    if table_oob > 0 or pub_coords != tbl_coords:
        raise _refuse(
            f'structural alignment mismatch between public.jsonl ({len(pub_coords)} sents, oob={table_oob}) '
            f'and table-public.jsonl ({len(tbl_coords)} rows)'
        )

    # 6-pair zero-leakage document-ID isolation (doc IDs only, never written to freeze.json)
    mv139b_obj = d132._load(at.mv139b_key_json)
    mv139b_docs = {str(v['doc']) for v in mv139b_obj['items'].values()}
    sample_docs = {str(r['doc']) for r in d132.load_rows(at.mv136_sample_jsonl)}
    disc24_docs = {str(r['doc']) for r in d132.load_rows(at.discovery_table_jsonl)}
    mv40_obj = d132._load(at.mv40_freeze_json)
    disc33_docs = {str(s['section'][0]) for s in mv40_obj['discovery']['order']}
    test_half_docs = {str(s['section'][0]) for s in mv40_obj['test']['order']}
    mv33_docs = {str(s['key'][0]) for s in d132._load(at.mv33_freeze_json)['sections']}

    pools = {
        'mv139b': mv139b_docs,
        'mv136_sample': sample_docs,
        'discovery_24': disc24_docs,
        'discovery_33_superset': disc33_docs,
        'test_half': test_half_docs,
        'mv33': mv33_docs,
    }
    isolation: dict[str, dict[str, int]] = {}
    for name, docs in pools.items():
        ov = len(pub_docs & docs)
        isolation[name] = {'pool_docs': len(docs), 'overlap': ov}
        if ov != 0:
            raise _refuse(f'data-leakage overlap detected: public.jsonl overlaps {name} by {ov} docs')

    # Deterministic job plans (structural only: uses stretch bounds, never reads sentence text)
    v1_jobs = build_jobs('v1', pub_rows)
    v2_jobs = build_jobs('v2', pub_rows)
    check_jobs = build_jobs('check-v2', synthetic_check_rows())

    def _job_summary(jobs: list[dict]) -> dict:
        first = [j for j in jobs if j['stage'] == 'first']
        again = [j for j in jobs if j['stage'] == 'again']
        return {
            'total_requests': len(jobs),
            'first_requests': len(first),
            'repeat_requests': len(again),
            'sentences_read_twice': sum(j['chunk'][1] - j['chunk'][0] for j in again),
            'jobs_sha256': d132._sha(d132._json_bytes(jobs)),
        }

    # Verify 0 5-gram overlap between SYNTHETIC_CHECKS and ARM_V2_MARK
    v2_texts = extract_mark_texts(ARM_V2_MARK)
    check_texts = [s for c in SYNTHETIC_CHECKS for s in c['frame']]
    v2_check_overlap = ngram_overlaps(check_texts, v2_texts, n=5)
    if v2_check_overlap:
        raise _refuse(f'5-gram overlap between SYNTHETIC_CHECKS and ARM_V2_MARK: {len(v2_check_overlap)}')

    by_source_counts = {
        src: {
            'documents': len(info['docs']),
            'sections': len(info['sections']),
            'sentences': int(info['sentences']),
        }
        for src, info in sorted(by_source.items())
    }
    total_calls_per_reader = len(v1_jobs) + len(v2_jobs) + len(check_jobs)
    return {
        'population': {
            'documents': len(pub_docs),
            'stretches': len(pub_rows),
            'sentences': len(pub_coords),
            'by_source': by_source_counts,
            'table_public_rows': len(tbl_coords),
            'table_aligned': len(pub_coords),
            'table_oob': table_oob,
        },
        'isolation': isolation,
        'job_plan': {
            'v1': _job_summary(v1_jobs),
            'v2': _job_summary(v2_jobs),
            'check_v2': _job_summary(check_jobs),
            'total_calls_per_reader': total_calls_per_reader,
        },
        'synthetic_suite': {
            'total_items': len(SYNTHETIC_CHECKS),
            'positives': sum(1 for c in SYNTHETIC_CHECKS if c['yes']),
            'negatives': sum(1 for c in SYNTHETIC_CHECKS if not c['yes']),
            'external_or_polemic': sum(1 for c in SYNTHETIC_CHECKS if c['external_or_polemic']),
            'no_context_bleed': sum(1 for c in SYNTHETIC_CHECKS if c['kind'] == 'no_context_bleed'),
            'five_gram_overlap_with_arm_v2': len(v2_check_overlap),
        },
    }


def _arm_v2_digests() -> dict[str, str]:
    view = {
        'doc': 'syn-d',
        'section': 'syn-s',
        'heading': 'Invented',
        'paragraphs': [{'text': 'The valve opened. It closed later.', 'frame': ['The valve opened.', 'It closed later.']}],
    }
    return {
        'arm_v2_mark_sha256': d132._sha(d132._json_bytes(ARM_V2_MARK)),
        'arm_v2_prompt_probe_sha256': d132._sha(v3.build_mark_prompt(view, (0, 2), ARM_V2_MARK).encode('utf-8')),
        'synthetic_checks_sha256': d132._sha(d132._json_bytes(SYNTHETIC_CHECKS)),
    }


def _build_freeze_payload(at: At) -> dict:
    inputs_sha = _hash_inputs(at)
    structural = _blind_structural_inspection(at)
    calls = structural['job_plan']['total_calls_per_reader']
    est_min = {who: max(1, round(calls * sec / 60)) for who, sec in SECONDS_PER_MARK_CALL.items()}
    return {
        'status': 'frozen',
        'row': ROW,
        'decision': DECISION,
        'rulings': list(RULINGS),
        'gate': GATE,
        'version': VERSION,
        'disclaimer': DISCLAIMER,
        'provisional': True,
        'not_a_gate_pass': True,
        'step2_run': False,
        'llm_calls_made': 0,
        'gpu_used': False,
        'cloud_spend_usd': 0.0,
        'real_text_inspected': False,
        'real_labels_inspected': False,
        'arms': ARM_LABELS,
        'readers': MODELS,
        'bars': BARS,
        'verdict_rules': VERDICT_RULES,
        'bootstrap': {'draws': BOOTSTRAP_DRAWS, 'seed': BOOTSTRAP_SEED, 'stratified_by': 'source', 'unit': 'whole_document'},
        'decoding': {'temperature': 0, 'max_tokens': d132.MAX_TOKENS, 'attempts': d132.ATTEMPTS, 'chunk': d132.CHUNK},
        'estimated_minutes': est_min,
        'step2_commands': step2_commands(est_min, out_dir=at.out),
        'wording_digests': _arm_v2_digests(),
        'inputs_sha256': inputs_sha,
        'code_sha256': code_hashes(),
        **structural,
    }


def freeze(at: At = PRODUCTION) -> dict:
    """Step 1 blind freeze: pure CPU, zero text/label peeking, writes strictly freeze.json."""
    if at.out.exists():
        existing = sorted(p.name for p in at.out.iterdir())
        unexpected = [name for name in existing if name not in STEP1_FILES]
        if unexpected:
            raise _refuse(f'unexpected files already exist in {at.out}: {unexpected}')
    payload = _build_freeze_payload(at)
    data = d132._json_bytes(payload)
    freeze_path = at.out / 'freeze.json'
    freeze_sha = d132.put(freeze_path, data)
    files = sorted(p.name for p in at.out.iterdir())
    if set(files) != STEP1_FILES:
        raise _refuse(f'expected only freeze.json in {at.out}, found {files}')
    return {
        'ok': True,
        'freeze_sha256': freeze_sha,
        'files': files,
        'step2_run': payload['step2_run'],
        'llm_calls_made': payload['llm_calls_made'],
        'real_text_inspected': payload['real_text_inspected'],
        'real_labels_inspected': payload['real_labels_inspected'],
        'table_oob': payload['population']['table_oob'],
        'population': payload['population'],
        'isolation': payload['isolation'],
        'job_plan': payload['job_plan'],
    }


def verify_freeze(at: At = PRODUCTION, *, allow_step2: bool = False) -> dict:
    """Re-verify freeze.json against live inputs, code closure, isolation, and file hygiene."""
    freeze_path = at.out / 'freeze.json'
    if not freeze_path.is_file():
        raise _refuse(f'missing freeze.json at {freeze_path}')
    present = sorted(p.name for p in at.out.iterdir())
    allowed = STEP2_ALLOWED_TOP if allow_step2 else STEP1_FILES
    unexpected = [name for name in present if name not in allowed]
    if unexpected:
        raise _refuse(f'unexpected files in {at.out}: {unexpected}')

    held = d132._load(freeze_path)
    expected = json.loads(d132._json_bytes(_build_freeze_payload(at)).decode('utf-8'))
    if held != expected:
        diff_keys = sorted(k for k in ({*held, *expected}) if held.get(k) != expected.get(k))
        raise _refuse(f'freeze.json differs from recomputed blind freeze on keys: {diff_keys}')

    return {
        'ok': True,
        'freeze_sha256': d132._sha(freeze_path.read_bytes()),
        'files': present,
        'allow_step2': allow_step2,
        'inputs': len(held['inputs_sha256']),
        'code_files': len(held['code_sha256']),
        'isolation': held['isolation'],
        'table_oob': held['population']['table_oob'],
    }


# --- Exact Fraction metrics, synthetic check gate, bootstrap, complementarity, verdicts ---------------------------

def score_synthetic_checks(answers: list[str | None]) -> dict:
    """Score the 24-item synthetic rule-check suite on Arm V2 for one reader."""
    if len(answers) != len(SYNTHETIC_CHECKS):
        raise _refuse(f'expected {len(SYNTHETIC_CHECKS)} synthetic check answers, got {len(answers)}')
    overall_right = 0
    ext_pol_right = 0
    ext_pol_total = 0
    wrong_by_kind: Counter[str] = Counter()
    for item, ans in zip(SYNTHETIC_CHECKS, answers, strict=True):
        want = 'yes' if item['yes'] else 'no'
        ok = ans == want
        if ok:
            overall_right += 1
        else:
            wrong_by_kind[item['kind']] += 1
        if item['external_or_polemic']:
            ext_pol_total += 1
            if ok:
                ext_pol_right += 1
    overall_frac = Fraction(overall_right, len(SYNTHETIC_CHECKS))
    ext_pol_frac = Fraction(ext_pol_right, ext_pol_total)
    passed = (
        overall_right >= BARS['synthetic_overall_right']
        and ext_pol_right >= BARS['synthetic_ext_pol_right']
    )
    return {
        'passed': passed,
        'overall_right': overall_right,
        'overall_total': len(SYNTHETIC_CHECKS),
        'overall_share': float(overall_frac),
        'external_polemic_right': ext_pol_right,
        'external_polemic_total': ext_pol_total,
        'external_polemic_share': float(ext_pol_frac),
        'wrong_by_kind': dict(sorted(wrong_by_kind.items())),
    }


def check_validity(readings: dict[str, dict], repaired: list[str] | tuple[str, ...] = ()) -> dict:
    """Exact Fraction validity across all 4 (reader, arm) readings using d162.validity."""
    if set(readings) != set(READINGS) or not set(repaired) <= set(READINGS):
        raise _refuse(f'unexpected readings keys: {sorted(readings)}')
    return d162.validity({k: readings[k] for k in READINGS}, repaired)


def kappa_fraction(table: dict[str, int]) -> Fraction | None:
    """Exact Fraction Cohen's kappa via d162.kappa_of."""
    return d162.kappa_of(table)


def _confusion_by_doc(
    docs: list[str],
    sources: list[str],
    marks: dict[str, list[str | None]],
    scope: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Per-document 2x2 confusion counts (n_docs, 2, 2) over sentences both readers answered."""
    keep = [k for k, s in enumerate(sources) if scope in ('all', s)]
    doc_names = sorted({docs[k] for k in keep})
    doc_idx = {d: i for i, d in enumerate(doc_names)}
    doc_src = {}
    for k in keep:
        doc_src[docs[k]] = sources[k]
    src_arr = np.asarray([doc_src[d] for d in doc_names])
    conf = np.zeros((len(doc_names), 2, 2), dtype=np.float64)
    code = {'no': 0, 'yes': 1}
    g, q = marks['gemma'], marks['qwen']
    for k in keep:
        cg, cq = code.get(g[k]), code.get(q[k])
        if cg is not None and cq is not None:
            conf[doc_idx[docs[k]], cg, cq] += 1.0
    return conf, src_arr, doc_names


def _stratified_doc_weights(doc_sources: np.ndarray, draws: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    weights = np.zeros((draws, len(doc_sources)), dtype=np.float64)
    for src in sorted(set(doc_sources.tolist())):
        idx = np.flatnonzero(doc_sources == src)
        picks = rng.integers(0, len(idx), size=(draws, len(idx)))
        for d in range(draws):
            counts = np.bincount(picks[d], minlength=len(idx))
            weights[d, idx] = counts
    return weights


def _kappa_vec_2x2(mats: np.ndarray) -> np.ndarray:
    """Vectorized Cohen's kappa on (draws, 2, 2) confusion matrices; NaN when undefined."""
    n = mats.sum(axis=(1, 2))
    po = mats[:, 0, 0] + mats[:, 1, 1]
    r0 = mats[:, 0, 0] + mats[:, 0, 1]
    r1 = mats[:, 1, 0] + mats[:, 1, 1]
    c0 = mats[:, 0, 0] + mats[:, 1, 0]
    c1 = mats[:, 0, 1] + mats[:, 1, 1]
    chance = r0 * c0 + r1 * c1
    denom = n * n - chance
    out = np.full(len(mats), np.nan, dtype=np.float64)
    valid = denom > 0
    out[valid] = (po[valid] * n[valid] - chance[valid]) / denom[valid]
    return out


def _ci95(vals: np.ndarray) -> tuple[list[float] | None, int]:
    fine = vals[np.isfinite(vals)]
    if len(fine) == 0:
        return None, len(vals)
    lo, hi = np.percentile(fine, [2.5, 97.5])
    return [float(lo), float(hi)], int(len(vals) - len(fine))


def paired_stratified_bootstrap(
    docs: list[str],
    sources: list[str],
    *,
    v1: dict[str, list[str | None]],
    v2: dict[str, list[str | None]],
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Paired 2,000-draw stratified whole-document cluster bootstrap for kappa(V1), kappa(V2), delta_kappa."""
    scopes = ('all', *sorted(set(sources)))
    out: dict[str, dict] = {}
    for scope in scopes:
        keep = [k for k, s in enumerate(sources) if scope in ('all', s)]
        t1 = d162.table_of({who: [v1[who][k] for k in keep] for who in READERS})
        t2 = d162.table_of({who: [v2[who][k] for k in keep] for who in READERS})
        k1 = kappa_fraction(t1)
        k2 = kappa_fraction(t2)
        dk = (k2 - k1) if (k1 is not None and k2 is not None) else None

        conf1, doc_src, _ = _confusion_by_doc(docs, sources, v1, scope)
        conf2, _, _ = _confusion_by_doc(docs, sources, v2, scope)
        weights = _stratified_doc_weights(doc_src, draws, seed)
        m1 = (weights @ conf1.reshape(len(conf1), 4)).reshape(draws, 2, 2)
        m2 = (weights @ conf2.reshape(len(conf2), 4)).reshape(draws, 2, 2)
        b1 = _kappa_vec_2x2(m1)
        b2 = _kappa_vec_2x2(m2)
        bd = b2 - b1
        ci1, nan1 = _ci95(b1)
        ci2, nan2 = _ci95(b2)
        cid, nand = _ci95(bd)
        out[scope] = {
            'sentences': len(keep),
            'v1_table': t1,
            'v2_table': t2,
            'kappa_v1': None if k1 is None else float(k1),
            'kappa_v1_exact': None if k1 is None else f'{k1.numerator}/{k1.denominator}',
            'kappa_v1_ci95': ci1,
            'kappa_v1_nan_draws': nan1,
            'kappa_v2': None if k2 is None else float(k2),
            'kappa_v2_exact': None if k2 is None else f'{k2.numerator}/{k2.denominator}',
            'kappa_v2_ci95': ci2,
            'kappa_v2_nan_draws': nan2,
            'delta_kappa': None if dk is None else float(dk),
            'delta_kappa_exact': None if dk is None else f'{dk.numerator}/{dk.denominator}',
            'delta_ci95': cid,
            'delta_nan_draws': nand,
            '_exact': {'kappa_v1': k1, 'kappa_v2': k2, 'delta_kappa': dk},
        }
    return out


def compute_yes_rate_stats(marks: dict[str, list[str | None]]) -> dict:
    """Exact Fraction per-reader yes rates, mean_yes_rate, and max/min yes_rate_ratio."""
    per_reader: dict[str, dict] = {}
    rates: dict[str, Fraction | None] = {}
    for who in READERS:
        ans = [x for x in marks[who] if d162._answered(x)]
        yes_n = ans.count('yes')
        rate = Fraction(yes_n, len(ans)) if ans else None
        rates[who] = rate
        per_reader[who] = {
            'answered': len(ans),
            'yes': yes_n,
            'yes_rate': None if rate is None else float(rate),
            'yes_rate_exact': None if rate is None else f'{rate.numerator}/{rate.denominator}',
        }
    rg, rq = rates['gemma'], rates['qwen']
    mean_rate = (rg + rq) / 2 if (rg is not None and rq is not None) else None
    if rg is not None and rq is not None and min(rg, rq) > 0:
        ratio: Fraction | None = max(rg, rq) / min(rg, rq)
    else:
        ratio = None
    return {
        'by_reader': per_reader,
        'mean_yes_rate': None if mean_rate is None else float(mean_rate),
        'mean_yes_rate_exact': None if mean_rate is None else f'{mean_rate.numerator}/{mean_rate.denominator}',
        'yes_rate_ratio': None if ratio is None else float(ratio),
        'yes_rate_ratio_exact': None if ratio is None else f'{ratio.numerator}/{ratio.denominator}',
        '_exact': {'mean_yes_rate': mean_rate, 'yes_rate_ratio': ratio},
    }


def compute_complementarity(
    docs: list[str],
    v2_gemma: list[str | None],
    v2_qwen: list[str | None],
    roles_a: list[str | None],
    roles_b: list[str | None],
) -> dict:
    """D-162 role complementarity on Arm V2 against stored MV-134 table-public.jsonl roles."""
    n = len(docs)
    if not (len(v2_gemma) == len(v2_qwen) == len(roles_a) == len(roles_b) == n):
        raise _refuse('length mismatch in compute_complementarity')
    yes_idx = [k for k in range(n) if v2_gemma[k] == 'yes' and v2_qwen[k] == 'yes']
    no_role = [k for k in yes_idx if roles_a[k] is None or roles_b[k] is None]
    no_role_set = set(no_role)
    beside_idx = [k for k in yes_idx if k not in no_role_set and d132.LIMIT not in (roles_a[k], roles_b[k])]
    beside_docs = len({docs[k] for k in beside_idx})
    both_yes = len(yes_idx)
    beside = len(beside_idx)
    b_share = Fraction(beside, both_yes) if both_yes > 0 else None
    b_all = Fraction(beside, n) if n > 0 else None
    return {
        'sentences': n,
        'both_yes': both_yes,
        'agreed_yes_a_reader_gave_no_role': len(no_role),
        'beside': beside,
        'beside_docs': beside_docs,
        'beside_share': None if b_share is None else float(b_share),
        'beside_share_exact': b_share,
        'beside_of_all': None if b_all is None else float(b_all),
        'beside_of_all_exact': b_all,
    }


def evaluate_verdict(
    *,
    validity_ok: bool,
    synthetic_ok: bool,
    kappa_v2: Fraction | None,
    delta_kappa: Fraction | None,
    delta_ci_lo: float | None,
    mean_yes_rate_v2: Fraction | None,
    yes_rate_ratio_v2: Fraction | None,
    beside_share: Fraction | None,
    beside_of_all: Fraction | None,
    beside_docs: int,
) -> dict:
    """Exhaustive frozen Step-2 verdict rule (D-189), evaluated unrounded."""
    if not (validity_ok and synthetic_ok):
        verdict = 'not_measured'
        checks = {'validity_ok': validity_ok, 'synthetic_ok': synthetic_ok}
    else:
        primary_checks = {
            'kappa_v2_ge_0_60': kappa_v2 is not None and kappa_v2 >= Fraction(BARS['kappa_v2']),
            'delta_kappa_ge_0_10': delta_kappa is not None and delta_kappa >= Fraction(BARS['delta_kappa']),
            'delta_ci_lo_gt_0': delta_ci_lo is not None and math.isfinite(delta_ci_lo) and delta_ci_lo > 0.0,
            'mean_yes_rate_in_range': (
                mean_yes_rate_v2 is not None
                and Fraction(BARS['mean_yes_rate_lo']) <= mean_yes_rate_v2 <= Fraction(BARS['mean_yes_rate_hi'])
            ),
            'yes_rate_ratio_le_2_0': (
                yes_rate_ratio_v2 is not None and yes_rate_ratio_v2 <= Fraction(BARS['yes_rate_ratio_max'])
            ),
        }
        comp_checks = {
            'beside_share_ge_0_35': beside_share is not None and beside_share >= Fraction(BARS['beside_share']),
            'beside_of_all_ge_0_01': beside_of_all is not None and beside_of_all >= Fraction(BARS['beside_of_all']),
            'beside_docs_ge_10': beside_docs >= BARS['beside_docs'],
        }
        checks = {
            'validity_ok': validity_ok,
            'synthetic_ok': synthetic_ok,
            **primary_checks,
            **comp_checks,
        }
        if all(primary_checks.values()):
            if all(comp_checks.values()):
                verdict = 'definition_agreed_and_adds_beyond_role'
            else:
                verdict = 'definition_agreed_largely_covered_by_role'
        else:
            verdict = 'definition_below_agreement_bar'

    trigger_operator_page = verdict in {
        'definition_agreed_and_adds_beyond_role',
        'definition_agreed_largely_covered_by_role',
    }
    return {
        'verdict': verdict,
        'trigger_operator_page': trigger_operator_page,
        'checks': checks,
    }


# --- Step 2: local reader execution & scoring ---------------------------------------------------------------------

def _journal_path(out: Path, stage: str, reader: str) -> Path:
    return out / 'run' / f'{stage}-{reader}.jsonl'


def _check_model(reader: str, model: str | None) -> str:
    want = MODELS[reader]
    if not model or model != want:
        raise _refuse(f'model {model!r} is not {want!r} for reader {reader} (D-142); pass "$GQ_MODEL"')
    return model


def _check_journal_models(at: At, reader: str) -> None:
    run_dir = at.out / 'run'
    if not run_dir.is_dir():
        return
    want = MODELS[reader]
    for p in sorted(run_dir.glob(f'*-{reader}.jsonl')):
        jobs, heads = d132.load_journal(p)
        bad = {r.get('model') for r in (*jobs.values(), *heads)} - {want}
        if bad:
            raise _refuse(f'{p.name} records model(s) {sorted(bad)}, expected {want}')


def _load_v1_mark(at: At) -> dict:
    obj = d132._load(at.v1_wording_json)
    mark = obj.get(f'mark {MARK}')
    if not isinstance(mark, dict):
        raise _refuse(f'{at.v1_wording_json} does not contain "mark {MARK}"')
    return mark


def _run_stage(
    at: At,
    stage: str,
    reader: str,
    model: str,
    rows: list[dict],
    mark_dict: dict,
    *,
    client=None,
    pause: float = 2.0,
) -> dict:
    lease = d114._active_lease_id()
    if not lease:
        raise _refuse('an active gq lease is needed (GQ_LEASE_ID / GQ_LEASE)')
    jobs = build_jobs(stage, rows)
    client = client or d114.LocalClient()
    max_len = client.probe_model(model).get('max_model_len')
    journal = _journal_path(at.out, stage, reader)
    done = d132.load_journal(journal)[0]
    if journal.is_file():
        data = journal.read_bytes()
        if not data.endswith(b'\n'):
            os.truncate(journal, data.rfind(b'\n') + 1)
    d114._append_jsonl(journal, {
        'event': 'header',
        'stage': stage,
        'reader': reader,
        'model': model,
        'lease_id': lease,
        'max_model_len': max_len,
        'started_at': d114._utc_now(),
    })
    for job in jobs:
        if job['job_key'] in done:
            continue
        view = rows[job['row']]
        log = dict(requests=0, seconds=0.0, error=None, finish_reason=None, cut=False)

        def prompt(chunk: tuple[int, int]) -> str:
            return v3.build_mark_prompt(view, chunk, mark_dict)

        def request(chunk: tuple[int, int]) -> list:
            return d132._request(client, reader, model, prompt(chunk), v3.parse_marks, chunk[1] - chunk[0], pause, log)

        labels, status = d132._ask(request, tuple(job['chunk']))
        log['seconds'] = round(log['seconds'], 3)
        rec = {
            **job,
            'event': 'job',
            'status': status,
            'labels': labels,
            **log,
            'model': model,
            'lease_id': lease,
            'prompt_bytes': len(prompt(tuple(job['chunk'])).encode('utf-8')),
        }
        done[job['job_key']] = rec
        d114._append_jsonl(journal, rec)

    its = [done[j['job_key']] for j in jobs]
    counts = Counter(r['status'] for r in its)
    return {
        'stage': stage,
        'reader': reader,
        'model': model,
        'lease_id': lease,
        'jobs': len(jobs),
        'ok': counts['ok'],
        'split': counts['split'],
        'unanswered': counts['unanswered'],
        'sentences_unanswered': sum(x is None for r in its for x in r['labels']),
    }


def _named_repairs(at: At) -> list[str]:
    path = at.out / 'needs-repair.json'
    return d132._load(path)['repair'] if path.is_file() else []


def read_reader(
    at: At,
    reader: str,
    model: str | None = None,
    *,
    repair: bool = False,
    client=None,
    pause: float = 2.0,
) -> list[dict]:
    """Run all Step-2 stages (check-v2, v1, v2) or named repair stages for one reader."""
    verify_freeze(at, allow_step2=True)
    chosen = _check_model(reader, model or os.environ.get('GQ_MODEL'))
    _check_journal_models(at, reader)
    pub_rows = d132.load_rows(at.public_jsonl)
    chk_rows = synthetic_check_rows()
    marks = {'check-v2': ARM_V2_MARK, 'v1': _load_v1_mark(at), 'v2': ARM_V2_MARK}
    rows_by = {'check-v2': chk_rows, 'v1': pub_rows, 'v2': pub_rows}

    if repair:
        repaired_keys = _named_repairs(at)
        stages = [f'{arm.lower()}-repair' for who, arm in (x.split('-') for x in repaired_keys) if who == reader]
        if not stages:
            raise _refuse(f'no needs-repair.json entry names {reader}')
    else:
        stages = list(STAGES)

    results = []
    for st in stages:
        base = st.removesuffix('-repair')
        results.append(_run_stage(at, st, reader, chosen, rows_by[base], marks[base], client=client, pause=pause))
    return results


def _load_stage_answers(at: At, stage: str, reader: str, rows: list[dict]) -> tuple[list[str | None], list[tuple[int, str | None]]]:
    path = _journal_path(at.out, stage, reader)
    done = d132.load_journal(path)[0]
    jobs = build_jobs(stage, rows)
    first: list[str | None] = []
    again: list[tuple[int, str | None]] = []
    start: dict[int, int] = {}
    for job in jobs:
        rec = done.get(job['job_key'])
        if rec is None:
            raise _refuse(f'{path.name} is incomplete (missing {job["job_key"]})')
        if len(rec['labels']) != job['chunk'][1] - job['chunk'][0]:
            raise _refuse(f'length mismatch in {path.name} for {job["job_key"]}')
        if job['stage'] == 'first':
            start[job['unit']] = len(first)
            first.extend(rec['labels'])
        else:
            again.extend((start[job['unit']] + i, x) for i, x in enumerate(rec['labels']))
    return first, again


def score(at: At = PRODUCTION, *, draws: int = BOOTSTRAP_DRAWS) -> dict:
    """Pure CPU Step-2 scorer; refuses unless verify-freeze --allow-step2 passes."""
    ver = verify_freeze(at, allow_step2=True)
    for who in READERS:
        _check_journal_models(at, who)

    repaired = _named_repairs(at)
    pub_rows = d132.load_rows(at.public_jsonl)
    chk_rows = synthetic_check_rows()

    said: dict[str, tuple[list, list]] = {}
    for who in READERS:
        for arm in ARMS:
            key = f'{who}-{arm}'
            st = f'{arm.lower()}-repair' if key in repaired else arm.lower()
            said[key] = _load_stage_answers(at, st, who, pub_rows)

    counts = {k: d162.reading_counts(*v) for k, v in said.items()}
    val = check_validity(counts, repaired)
    readings_out = {k: d162.shares(c) for k, c in counts.items()}

    if val['status'] == 'repair':
        repair_payload = {
            'row': ROW,
            'decision': DECISION,
            'freeze_sha256': ver['freeze_sha256'],
            'status': 'needs_repair',
            'repair': val['repair'],
            'validity': val,
            'readings': readings_out,
        }
        d132.put(at.out / 'needs-repair.json', d132._json_bytes(repair_payload))
        return json.loads(json.dumps(repair_payload))

    # Synthetic check gate on Arm V2
    syn_results = {}
    for who in READERS:
        chk_first, _ = _load_stage_answers(at, 'check-v2', who, chk_rows)
        syn_results[who] = score_synthetic_checks(chk_first)
    synthetic_ok = all(r['passed'] for r in syn_results.values())
    validity_ok = val['status'] == 'measured'

    where = [r for r in pub_rows for _ in range(*r['stretch'])]
    docs = [str(r['doc']) for r in where]
    sources = [str(r['source']) for r in where]
    v1_marks = {who: said[f'{who}-V1'][0] for who in READERS}
    v2_marks = {who: said[f'{who}-V2'][0] for who in READERS}

    boot = paired_stratified_bootstrap(docs, sources, v1=v1_marks, v2=v2_marks, draws=draws, seed=BOOTSTRAP_SEED)
    yr_v1 = compute_yes_rate_stats(v1_marks)
    yr_v2 = compute_yes_rate_stats(v2_marks)

    tbl_rows = d132.load_rows(at.table_public_jsonl)
    roles_a = [r['role'].get('A') for r in tbl_rows]
    roles_b = [r['role'].get('B') for r in tbl_rows]
    comp = compute_complementarity(docs, v2_marks['gemma'], v2_marks['qwen'], roles_a, roles_b)

    all_exact = boot['all']['_exact']
    verdict_out = evaluate_verdict(
        validity_ok=validity_ok,
        synthetic_ok=synthetic_ok,
        kappa_v2=all_exact['kappa_v2'],
        delta_kappa=all_exact['delta_kappa'],
        delta_ci_lo=None if boot['all']['delta_ci95'] is None else boot['all']['delta_ci95'][0],
        mean_yes_rate_v2=yr_v2['_exact']['mean_yes_rate'],
        yes_rate_ratio_v2=yr_v2['_exact']['yes_rate_ratio'],
        beside_share=comp['beside_share_exact'],
        beside_of_all=comp['beside_of_all_exact'],
        beside_docs=comp['beside_docs'],
    )

    # Strip internal Fraction objects before JSON serialization
    boot_clean = {s: {k: v for k, v in d.items() if k != '_exact'} for s, d in boot.items()}
    yr_v1_clean = {k: v for k, v in yr_v1.items() if k != '_exact'}
    yr_v2_clean = {k: v for k, v in yr_v2.items() if k != '_exact'}
    comp_clean = {
        k: (f'{v.numerator}/{v.denominator}' if isinstance(v, Fraction) else v)
        for k, v in comp.items()
    }

    result = {
        'row': ROW,
        'decision': DECISION,
        'rulings': list(RULINGS),
        'disclaimer': DISCLAIMER,
        'freeze_sha256': ver['freeze_sha256'],
        'models': MODELS,
        'repaired': repaired,
        'validity': val,
        'readings': readings_out,
        'synthetic_checks': syn_results,
        'agreement': boot_clean,
        'yes_rates': {'V1': yr_v1_clean, 'V2': yr_v2_clean},
        'complementarity_v2': comp_clean,
        'verdict': verdict_out['verdict'],
        'trigger_operator_page': verdict_out['trigger_operator_page'],
        'verdict_checks': verdict_out['checks'],
    }
    d132.put(at.out / 'results.json', d132._json_bytes(result))
    return json.loads(json.dumps(result))


# --- Step 2 parallel c0 + c2 gq commands with D-089 unloads ------------------------------------------------------

_UNLOAD_TMPL = r"""/work/gpuqueue/bin/gq run -c llm=<model_id> -e 1m -n "<label> unload" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ <model_id>"""


def step2_commands(minutes: dict[str, int] | None = None, *, out_dir: Path = PRODUCTION.out) -> dict[str, str]:
    """Exact Step-2 parallel c0 + c2 gq commands with D-089 unloads and CPU score."""
    minutes = minutes or {'gemma': 11, 'qwen': 27}
    gq = '/work/gpuqueue/bin/gq run'
    py = '/work/embed-write/.venv/bin/python -m experiments.d189_mv154_limitation_redef'
    cpu_env = (
        'PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO '
        'OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
        'LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none'
    )
    llm_env = (
        'PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO '
        'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1'
    )
    cmds: dict[str, str] = {
        'verify_freeze': (
            f'{gq} -c cpu:2 -e 5m -n "embed-write MV-154 verify-freeze" -- '
            f'env {cpu_env} {py} verify-freeze --out {out_dir}'
        ),
    }
    for who, model in MODELS.items():
        est = max(15, int(minutes[who] * 1.5) + 10)
        cmds[f'read_{who}'] = (
            f'{gq} -c llm={model} -e {est}m -n "embed-write MV-154 read-{who}" -- '
            f'bash -c \'{llm_env} {py} read-{who} --out {out_dir} --model "$GQ_MODEL"\''
        )
        cmds[f'unload_{who}'] = (
            _UNLOAD_TMPL.replace('<label>', f'embed-write MV-154 {who}').replace('<model_id>', model)
        )
    cmds['score'] = (
        f'{gq} -c cpu:2 -e 10m -n "embed-write MV-154 score" -- '
        f'env {cpu_env} {py} score --out {out_dir}'
    )
    cmds['verify_freeze_step2'] = (
        f'{gq} -c cpu:2 -e 5m -n "embed-write MV-154 verify-freeze step2" -- '
        f'env {cpu_env} {py} verify-freeze --allow-step2 --out {out_dir}'
    )
    return cmds


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='MV-154 (D-188 / D-189) limitation redefinition evaluation')
    sub = ap.add_subparsers(dest='command', required=True)
    for name in ('freeze', 'verify-freeze', 'read-gemma', 'read-qwen', 'score'):
        p = sub.add_parser(name)
        p.add_argument('--out', type=Path, default=PRODUCTION.out)
        if name == 'verify-freeze':
            p.add_argument('--allow-step2', action='store_true')
        if name in ('read-gemma', 'read-qwen'):
            p.add_argument('--model', default=None)
            p.add_argument('--repair', action='store_true')
    args = ap.parse_args(argv)
    at = PRODUCTION._replace(out=args.out)

    if args.command == 'freeze':
        got = freeze(at)
    elif args.command == 'verify-freeze':
        got = verify_freeze(at, allow_step2=args.allow_step2)
    elif args.command == 'read-gemma':
        got = read_reader(at, 'gemma', args.model, repair=args.repair)
    elif args.command == 'read-qwen':
        got = read_reader(at, 'qwen', args.model, repair=args.repair)
    elif args.command == 'score':
        got = score(at)
    else:
        raise _refuse(f'unknown command {args.command}')
    print(json.dumps(got, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
