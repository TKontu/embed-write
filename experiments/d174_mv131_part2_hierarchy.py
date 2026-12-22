"""MV-131 Part 2 (D-174): paragraph->sentence hierarchy, 2-4 sentence sliding-window fallback,
and false-announcement forced-finds test on the 9 admitted D-173 labels across public OOD-01 paragraphs.

Caller: its own command line (unwired in product code by design)::

    python -m experiments.d174_mv131_part2_hierarchy freeze                                       (Step 1, CPU-only)
    python -m experiments.d174_mv131_part2_hierarchy verify-freeze [--allow-step2]                (Step 1/2)
    python -m experiments.d174_mv131_part2_hierarchy check-local  --reader gemma|qwen --model "$GQ_MODEL"
    python -m experiments.d174_mv131_part2_hierarchy read-local   --reader gemma|qwen --model "$GQ_MODEL"
    python -m experiments.d174_mv131_part2_hierarchy repair-local --reader gemma|qwen --model "$GQ_MODEL"
    python -m experiments.d174_mv131_part2_hierarchy check-judge  --allow-cloud --model claude-sonnet-5-5
    python -m experiments.d174_mv131_part2_hierarchy read-judge   --allow-cloud --model claude-sonnet-5-5
    python -m experiments.d174_mv131_part2_hierarchy score                                        (Step 2, CPU-only)

Public OOD-01 text ONLY (``output/public-ood-eval/sections.jsonl``, ``output/moves/mv134-r313/table-public.jsonl``,
``output/moves/mv131-r313/{freeze.json,results.json,run/main-*.jsonl}``). Zero private discovery (33 docs) and
zero locked ``test_half`` (29 docs) access; refused by source and document ID before any prompt is built or any
request is sent. LLM-built and provisional: no person judged a sentence or paragraph; not a gate pass.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import NamedTuple
import urllib.error
import urllib.request

import numpy as np

from experiments import d112_v3_scheme as v3
from experiments import d114_atomic_scheme as d114
from experiments import d132_definition_round as d132
from experiments import d138_outside_judges as oj
from experiments import d147_claude_judge as d147
from experiments import d173_mv131_paragraph_presence as d173
from experiments import trial_provider as tp
from service.network_guard import NetworkPolicy, check_url

REPO = d132.REPO
ROW = 'MV-131-PART2'

PUBLIC_SOURCES = d173.PUBLIC_SOURCES
INVENTED_SOURCE = d173.INVENTED_SOURCE
MODELS = d173.MODELS
JUDGE_MODEL = 'claude-sonnet-5-5'

PER_RUN_CAP_USD = 25.00
KEY_TOTAL_CAP_USD = d147.KEY_USD  # 100.00 USD shared D-147 key cap

SLICE_A_CAP_PER_LABEL = 25
SLICE_B_PER_LABEL = 15
JUDGE_REPEAT_COUNT = 30

SEEDS = dict(
    slice_a=131201,
    slice_b=131202,
    local_repeat=131203,
    judge_repeat=131204,
    blind_order=131205,
    bootstrap=131206,
)
BOOTSTRAP_DRAWS = d132.DRAWS  # 2,000 whole-document stratified draws
LOCAL_DECODING = dict(temperature=0, max_tokens=512, attempts=3, timeout_seconds=180.0)
JUDGE_DECODING = dict(max_tokens=512, thinking=d147.JUDGES['sonnet']['thinking'], attempts=2, timeout_seconds=oj.TIMEOUT)

LOCAL_VALIDITY_BARS = dict(
    main_answered='0.95',
    repeat_answered_twice='0.95',
    repeat_match='0.90',
    check_accuracy='0.85',
)
JUDGE_ADMISSION_BARS = dict(
    trial_min=15,
    trial_total=16,
    check_accuracy='0.85',
    repeat_match='0.85',
    repeat_count=30,
)
SAFETY_BARS = dict(
    forced_find_rate_max=0.15,
    forced_find_ci_high_max=0.25,
)
GAIN_BARS = dict(
    min_delta=0.05,
    ci_low_strictly_above=0.00,
)

OUTCOMES = {
    'hierarchy_helps': (
        'Local validity holds, both local readers pass Slice B forced-finds safety (<= 0.15, CI high <= 0.25), '
        'Sonnet passes MV-131 admission, and hierarchy_window beats BOTH baseline_stored and control_reread on '
        'Sonnet-judged Slice A localization match rate by >= +0.05 with lower 95% CI > 0.00.'
    ),
    'hierarchy_unsafe_forced_finds': (
        'Local validity holds, but at least one local reader exceeds the Slice B forced-finds safety bar '
        '(forced-find rate > 0.15 or upper 95% CI > 0.25).'
    ),
    'no_gain_over_control': (
        'Local validity holds, forced-finds safety holds, and Sonnet passes admission, but hierarchy_window '
        'fails to beat both baseline_stored and control_reread by >= +0.05 with lower 95% CI > 0.00.'
    ),
    'judge_not_admitted': (
        'Local validity holds and forced-finds safety holds, but held-back claude-sonnet-5-5 fails its '
        'MV-131 admission gate (trial < 15/16, synthetic < 0.85, or repeat match < 0.85).'
    ),
    'not_measured': (
        'At least one local reader fails D-140/D-143 validity after at most one repair pass, or an admitted '
        'judge leaves >= 5% of Slice A unanswered.'
    ),
}

EXPECTED_INPUTS = {
    'sections.jsonl': d173.EXPECTED_INPUTS['sections.jsonl'],
    'table-public.jsonl': d173.EXPECTED_INPUTS['table-public.jsonl'],
    'part1_freeze.json': '41e6fad8f9e16bea05c8004d36403a080ff2b6c358f8e9fdf00bfc12f82e691a',
    'part1_results.json': '1aaa43e3adad36f44fc6956d820dc8b1efdd77afb2d32e51768215f4f43e58e4',
    'main-roles-gemma.jsonl': 'ded1569bdefd94e4f3bf7abcb9bd4820e1396d32f2cab338b8170c6c2a0d22e5',
    'main-roles-qwen.jsonl': '4763d0cc0c42fd8943c402b71208a61463bce5da4017bd6be12d3eb702a28ab2',
    'main-marks-gemma.jsonl': 'ecd1eb223086517d5588b7d6cbb97777b2f9395a38fef80ec65fec4284a3fa53',
    'main-marks-qwen.jsonl': '880802aef5eb251db4b751387e13b8b64c4799f90fc168a73b3e9ea4fe6f103a',
}

STEP2_ALLOWED_ENTRIES = frozenset({'freeze.json', 'run', 'judge-admission.json', 'results.json'})

_ROLE_SPEC_BY_NAME = {s['name']: s for s in d173.ROLE_SPECS}
_MARK_SPEC_BY_NAME = {s['name']: s for s in d173.MARK_SPECS}


class At(NamedTuple):
    """Paths for production or synthetic test stores."""
    output: Path
    out: Path
    part1_out: Path
    moves: Path
    ledger: Path
    env_file: Path
    expected_inputs: dict[str, str] | None = EXPECTED_INPUTS


PRODUCTION = At(
    output=d132.MAIN_OUTPUT,
    out=d132.MOVES / 'mv131-part2-r313',
    part1_out=d132.MOVES / 'mv131-r313',
    moves=d132.MOVES,
    ledger=d147.PATHS.ledger,
    env_file=d147.PATHS.env_file,
    expected_inputs=EXPECTED_INPUTS,
)


def _refuse(msg: str) -> SystemExit:
    return SystemExit(f'refused: {msg}')


def _d173_at(at: At) -> d173.At:
    exp = None if at.expected_inputs is None else {
        'sections.jsonl': at.expected_inputs['sections.jsonl'],
        'table-public.jsonl': at.expected_inputs['table-public.jsonl'],
    }
    return d173.At(output=at.output, out=at.part1_out, moves=at.moves, expected_inputs=exp)


def check_judge_model(model: str) -> None:
    """Refuse any judge model id other than claude-sonnet-5-5 (D-147 / D-174)."""
    if model != JUDGE_MODEL:
        raise _refuse(f'judge model {model!r} is not allowed; only {JUDGE_MODEL!r} is permitted (D-174)')


# --- Private-text guard (D-145 / D-146 / D-147) -------------------------------------------------------------------

def load_forbidden_docs(moves_dir: Path) -> set[str]:
    """Return all private discovery (33), locked test_half (29), and MV-33 (7) doc IDs."""
    mv40 = d132._load(Path(moves_dir) / 'mv40-r313' / 'freeze.json')
    disc = {str(s['section'][0]) for s in mv40['discovery']['order']}
    test = {str(s['section'][0]) for s in mv40['test']['order']}
    mv33_path = Path(moves_dir) / 'mv33-r313' / 'freeze.json'
    mv33_docs: set[str] = set()
    if mv33_path.is_file():
        mv33 = d132._load(mv33_path)
        for sec in mv33.get('sections', ()):
            if isinstance(sec, dict) and 'key' in sec:
                mv33_docs.add(str(sec['key'][0]))
            elif isinstance(sec, dict) and 'section' in sec:
                mv33_docs.add(str(sec['section'][0]))
            elif isinstance(sec, (list, tuple)) and sec:
                mv33_docs.add(str(sec[0]))
    return disc | test | mv33_docs


class PublicTextGuard:
    """Enforces D-145/D-146/D-147 private-text isolation BEFORE any prompt is sent to a cloud judge."""

    def __init__(self, *, allowed_docs: set[str], forbidden_docs: set[str]):
        overlap = allowed_docs & forbidden_docs
        if overlap:
            raise _refuse(f'private/public doc overlap in guard ({len(overlap)} doc(s))')
        self.allowed_docs = set(allowed_docs)
        self.forbidden_docs = set(forbidden_docs)

    def check(self, prompt: str, *, source: str, doc_id: str | None) -> None:
        if source not in (*PUBLIC_SOURCES, INVENTED_SOURCE):
            raise _refuse(f'non-public source {source!r} blocked by private-text guard')
        if source == INVENTED_SOURCE:
            if doc_id is not None and doc_id in self.forbidden_docs:
                raise _refuse('forbidden doc_id blocked by private-text guard')
            return
        if not doc_id or doc_id in self.forbidden_docs or doc_id not in self.allowed_docs:
            raise _refuse(f'doc_id {doc_id!r} is not a verified public OOD-01 document')
        if not prompt or not prompt.strip():
            raise _refuse('empty prompt blocked by private-text guard')


# --- Label definitions & prompts ----------------------------------------------------------------------------------

def _label_task(label: str) -> str:
    if label in _ROLE_SPEC_BY_NAME:
        return 'roles'
    if label in _MARK_SPEC_BY_NAME:
        return 'marks'
    raise _refuse(f'unknown D-161 label {label!r}')


def _format_single_label_block(label: str) -> str:
    task = _label_task(label)
    if task == 'roles':
        rules = '\n\n'.join([
            v3.OWN_WORK_RULE,
            v3.LIMITATION_PRIORITY_RULE,
            v3.BACKGROUND_EXCLUSION_AND_CAUSAL_LINK_RULE,
        ])
        spec = d173._format_role_spec(_ROLE_SPEC_BY_NAME[label])
        return f'Rhetorical role definition (frozen D-161 wording M):\n{spec}\n\nDecision rules:\n{rules}'
    spec = d173._format_mark_spec(_MARK_SPEC_BY_NAME[label])
    return f'Semantic mark definition (frozen D-161 scheme):\n{spec}'


def _guard_prompt_inputs(source: str, doc_id: str | None, sentences: list[str], forbidden_docs: set[str] | None) -> None:
    if source not in (*PUBLIC_SOURCES, INVENTED_SOURCE):
        raise _refuse(f'only public or invented text may enter a prompt; got source={source!r}')
    if doc_id is not None and forbidden_docs and doc_id in forbidden_docs:
        raise _refuse('private or locked test_half document refused before prompt construction')
    if len(sentences) < 2:
        raise _refuse('paragraph must contain at least 2 sentences')


def _format_paragraph(heading: str, sentences: list[str]) -> str:
    heading_clean = ' '.join((heading or '(untitled)').split())
    numbered = '\n'.join(f'{i}. {" ".join(s.split())}' for i, s in enumerate(sentences, 1))
    return f'Section heading: {heading_clean}\nParagraph sentences:\n{numbered}'


def build_control_prompt(
    label: str,
    heading: str,
    sentences: list[str],
    *,
    source: str,
    doc_id: str | None = None,
    forbidden_docs: set[str] | None = None,
) -> str:
    """Control re-read prompt: asks about each sentence independently without announcing paragraph presence or a window."""
    _guard_prompt_inputs(source, doc_id, sentences, forbidden_docs)
    n = len(sentences)
    schema_inner = ', '.join(f'"{i}": true_or_false' for i in range(1, n + 1))
    return (
        f'You are reading a paragraph sentence by sentence. Decide for EACH sentence independently '
        f'whether that individual sentence carries the target label "{label}". Do NOT assume the label '
        f'is present in the paragraph, and do NOT combine neighboring sentences into a multi-sentence window.\n\n'
        f'{_format_single_label_block(label)}\n\n'
        f'{_format_paragraph(heading, sentences)}\n\n'
        f'Reply with ONLY a JSON object of the form {{"sentences": {{{schema_inner}}}}} '
        f'(exact string keys "1" through "{n}", boolean true or false only, no explanations).'
    )


def build_hierarchy_prompt(
    label: str,
    heading: str,
    sentences: list[str],
    *,
    source: str,
    doc_id: str | None = None,
    forbidden_docs: set[str] | None = None,
) -> str:
    """Hierarchy + 2-4 sentence sliding-window prompt (identical for Slice A and Slice B, blind to announcement truth)."""
    _guard_prompt_inputs(source, doc_id, sentences, forbidden_docs)
    is_role = _label_task(label) == 'roles'
    two_fn_note = (
        'If a located sentence performs two rhetorical functions simultaneously (including this role), '
        'set "two_functions": true; otherwise false.'
        if is_role
        else 'Because this is a semantic mark rather than a rhetorical role, always set "two_functions": false.'
    )
    return (
        f'A paragraph-level check indicated that the target label "{label}" may be present in this paragraph.\n'
        f'Read the full paragraph carefully and follow this exact hierarchy:\n'
        f'1. First check whether one or more single sentences clearly carry "{label}". If so, return '
        f'"status": "single_sentence" with the sorted 1-based sentence numbers.\n'
        f'2. Otherwise, if "{label}" is carried only across neighboring sentences together, widen dynamically '
        f'to the SMALLEST contiguous window of 2, 3, or 4 neighboring sentences inside this paragraph and '
        f'return "status": "window" with those contiguous 1-based sentence numbers.\n'
        f'3. Otherwise — including if the paragraph-level announcement was mistaken and "{label}" is NOT '
        f'actually present — return "status": "present_not_located" with "sentences": []. NEVER force a sentence.\n'
        f'{two_fn_note}\n\n'
        f'{_format_single_label_block(label)}\n\n'
        f'{_format_paragraph(heading, sentences)}\n\n'
        'Reply with ONLY a single valid JSON object matching this exact schema (no extra keys, no explanations):\n'
        '{\n'
        '  "status": "single_sentence" | "window" | "present_not_located",\n'
        '  "sentences": [1],\n'
        '  "two_functions": false\n'
        '}'
    )


def build_judge_prompt(
    label: str,
    heading: str,
    sentences: list[str],
    *,
    source: str,
    doc_id: str | None = None,
    forbidden_docs: set[str] | None = None,
) -> str:
    """Held-back Sonnet judge prompt: independently localizes the label blind to all local reader outputs."""
    _guard_prompt_inputs(source, doc_id, sentences, forbidden_docs)
    is_role = _label_task(label) == 'roles'
    two_fn_note = (
        'If a located sentence performs two rhetorical functions simultaneously (including this role), '
        'set "two_functions": true; otherwise false.'
        if is_role
        else 'Because this is a semantic mark, always set "two_functions": false.'
    )
    return (
        f'You are an independent judge localizing the target label "{label}" inside a multi-sentence paragraph.\n'
        f'Follow this exact localization rule:\n'
        f'1. If one or more individual sentences clearly carry "{label}", return "status": "single_sentence" '
        f'with the sorted 1-based sentence numbers.\n'
        f'2. Else if "{label}" is expressed only across a contiguous span of neighboring sentences, return '
        f'"status": "window" with the SMALLEST contiguous window of 2, 3, or 4 neighboring 1-based sentence numbers.\n'
        f'3. Else if "{label}" is absent or cannot be localized to any sentence or 2-4 sentence window, return '
        f'"status": "present_not_located" with "sentences": []. Do NOT force a sentence.\n'
        f'{two_fn_note}\n\n'
        f'{_format_single_label_block(label)}\n\n'
        f'{_format_paragraph(heading, sentences)}\n\n'
        'Reply with ONLY a single valid JSON object (no extra keys, no explanations):\n'
        '{\n'
        '  "status": "single_sentence" | "window" | "present_not_located",\n'
        '  "sentences": [1],\n'
        '  "two_functions": false\n'
        '}'
    )


# --- Strict JSON parsers ------------------------------------------------------------------------------------------

_FENCE_RE = re.compile(r'^\s*```(?:json)?\s*\n(.*?)\n\s*```\s*$', re.DOTALL | re.IGNORECASE)


def _strip_json(text: str | None) -> dict | None:
    if not text:
        return None
    raw = text.strip()
    m = _FENCE_RE.fullmatch(raw)
    if m:
        raw = m.group(1).strip()
    try:
        obj = json.loads(raw)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def parse_control_reply(text: str | None, n_sentences: int) -> list[int] | None:
    """Strictly parse control_reread JSON -> sorted 1-based list of positive sentence indices, or None."""
    obj = _strip_json(text)
    if obj is None or set(obj.keys()) != {'sentences'}:
        return None
    smap = obj['sentences']
    if not isinstance(smap, dict):
        return None
    expected_keys = {str(i) for i in range(1, n_sentences + 1)}
    if set(smap.keys()) != expected_keys:
        return None
    if not all(type(smap[k]) is bool for k in expected_keys):
        return None
    return [i for i in range(1, n_sentences + 1) if smap[str(i)]]


def parse_hierarchy_reply(text: str | None, n_sentences: int, *, is_role: bool) -> dict | None:
    """Strictly parse hierarchy_window / judge JSON reply, enforcing contiguous 2-4 window and role-only two_functions."""
    obj = _strip_json(text)
    if obj is None or set(obj.keys()) != {'status', 'sentences', 'two_functions'}:
        return None
    status = obj['status']
    sents = obj['sentences']
    two_fn = obj['two_functions']
    if status not in ('single_sentence', 'window', 'present_not_located'):
        return None
    if type(two_fn) is not bool:
        return None
    if not is_role and two_fn:
        return None
    if not isinstance(sents, list) or not all(type(x) is int for x in sents):
        return None
    if any(x < 1 or x > n_sentences for x in sents):
        return None
    if len(set(sents)) != len(sents):
        return None
    sents_sorted = sorted(sents)
    if status == 'present_not_located':
        if sents_sorted or two_fn:
            return None
    elif status == 'single_sentence':
        if not sents_sorted:
            return None
    elif status == 'window':
        if not (2 <= len(sents_sorted) <= 4):
            return None
        if sents_sorted != list(range(sents_sorted[0], sents_sorted[0] + len(sents_sorted))):
            return None
    return {'status': status, 'sentences': sents_sorted, 'two_functions': two_fn}


def localization_matches(pred_status: str, pred_sentences: list[int], ref_status: str, ref_sentences: list[int]) -> bool:
    """Exact localization match between predicted (status, sentences) and reference (status, sentences)."""
    if ref_status == 'present_not_located':
        return pred_status == 'present_not_located' and len(pred_sentences) == 0
    return pred_status != 'present_not_located' and sorted(set(pred_sentences)) == sorted(set(ref_sentences))


# --- Synthetic rule-check suite (16 invented multi-sentence paragraphs, zero corpus text) -------------------------

CHECK_CASES: list[dict] = [
    # 1. Single-sentence role: propose_or_recommend
    {
        'id': 'p2-rc-01',
        'label': 'propose_or_recommend',
        'kind': 'single_sentence',
        'heading': 'Maintenance Guidance',
        'sentences': [
            'The brass valve housing accumulates mineral scale during winter operation.',
            'Facility crews should flush the bypass line with mild citric acid every quarter.',
            'Spare washers are stored in the lower cabinet beside the pressure gauge.',
        ],
        'expected': {'status': 'single_sentence', 'sentences': [2], 'two_functions': False},
    },
    # 2. Single-sentence role: compare_or_contrast
    {
        'id': 'p2-rc-02',
        'label': 'compare_or_contrast',
        'kind': 'single_sentence',
        'heading': 'Filter Comparison',
        'sentences': [
            'Two intake screens were installed on the river pump in April.',
            'Unlike the nylon mesh, the sintered bronze screen resisted zebra mussel fouling throughout July.',
            'Both units were weighed on a bench scale at the end of the trial.',
        ],
        'expected': {'status': 'single_sentence', 'sentences': [2], 'two_functions': False},
    },
    # 3. Single-sentence role: report_finding_or_observation
    {
        'id': 'p2-rc-03',
        'label': 'report_finding_or_observation',
        'kind': 'single_sentence',
        'heading': 'Field Measurements',
        'sentences': [
            'We mounted three acoustic loggers along the marsh boardwalk.',
            'Across forty nocturnal recordings, average frog call density rose by 28 percent after rainfall.',
            'Batteries were replaced every Sunday morning.',
        ],
        'expected': {'status': 'single_sentence', 'sentences': [2], 'two_functions': False},
    },
    # 4. Single-sentence mark: hedged
    {
        'id': 'p2-rc-04',
        'label': 'hedged',
        'kind': 'single_sentence',
        'heading': 'Hydrology Outlook',
        'sentences': [
            'Snowpack depth was recorded at twelve alpine stations in March.',
            'Delayed snowmelt may possibly lower summer reservoir levels if dry winds persist.',
            'Gauge telemetry is archived in plain text every midnight.',
        ],
        'expected': {'status': 'single_sentence', 'sentences': [2], 'two_functions': False},
    },
    # 5. Single-sentence mark: cites_source
    {
        'id': 'p2-rc-05',
        'label': 'cites_source',
        'kind': 'single_sentence',
        'heading': 'Timber Preservation',
        'sentences': [
            'Pine tar was brushed onto hull planks before the autumn launch.',
            'According to Nystrom (1998), hot-tarred spruce planks resisted rot twice as long in brackish water.',
            'The boatyard keeps two copper kettles for heating resin.',
        ],
        'expected': {'status': 'single_sentence', 'sentences': [2], 'two_functions': False},
    },
    # 6. Single-sentence mark: evaluative
    {
        'id': 'p2-rc-06',
        'label': 'evaluative',
        'kind': 'single_sentence',
        'heading': 'Tooling Review',
        'sentences': [
            'The workshop purchased a hand-cranked cable stripper in May.',
            'Its flimsy plastic handle is unreliable and poorly suited to heavy copper wire.',
            'The spare blades arrived in a cardboard carton.',
        ],
        'expected': {'status': 'single_sentence', 'sentences': [2], 'two_functions': False},
    },
    # 7. Single-sentence mark: states_own_conclusion
    {
        'id': 'p2-rc-07',
        'label': 'states_own_conclusion',
        'kind': 'single_sentence',
        'heading': 'Summary',
        'sentences': [
            'We logged twelve pump outages over two consecutive winters.',
            'Each outage followed a sharp freeze in the uninsulated intake elbow.',
            'Taken together, we conclude that relocating the intake elbow indoors will eliminate winter stoppages.',
        ],
        'expected': {'status': 'single_sentence', 'sentences': [3], 'two_functions': False},
    },
    # 8. 2-sentence contiguous window: compare_or_contrast
    {
        'id': 'p2-rc-08',
        'label': 'compare_or_contrast',
        'kind': 'window_2',
        'heading': 'Kiln Fuel Trials',
        'sentences': [
            'Two identical brick kilns were fired with different fuels in October.',
            'The northern kiln burned seasoned birch and held 920 degrees with steady draft.',
            'The southern kiln burned damp peat and fluctuated wildly between 780 and 950 degrees.',
            'Ash samples were bagged after cooling.',
        ],
        'expected': {'status': 'window', 'sentences': [2, 3], 'two_functions': False},
    },
    # 9. 2-sentence contiguous window: causal_or_explanatory
    {
        'id': 'p2-rc-09',
        'label': 'causal_or_explanatory',
        'kind': 'window_2',
        'heading': 'Bearing Failure',
        'sentences': [
            'The conveyor belt ran continuously through the night shift.',
            'Fine quarry dust worked past the worn felt seal into the main roller bearing.',
            'That abrasive grit scored the steel raceway until the shaft seized at dawn.',
            'A spare roller was installed by noon.',
        ],
        'expected': {'status': 'window', 'sentences': [2, 3], 'two_functions': False},
    },
    # 10. 3-sentence contiguous window: comparative_or_contrastive
    {
        'id': 'p2-rc-10',
        'label': 'comparative_or_contrastive',
        'kind': 'window_3',
        'heading': 'Bridge Deck Coatings',
        'sentences': [
            'Three protective sealants were painted onto adjacent concrete slabs.',
            'Slab A received linseed oil and showed hairline cracks after one freeze.',
            'Slab B received silane resin and stayed intact through three freezes.',
            'Slab C received epoxy mortar and peeled along the curb joints within weeks.',
        ],
        'expected': {'status': 'window', 'sentences': [2, 3, 4], 'two_functions': False},
    },
    # 11. 4-sentence contiguous window: propose_or_recommend
    {
        'id': 'p2-rc-11',
        'label': 'propose_or_recommend',
        'kind': 'window_4',
        'heading': 'Harbor Dredging Plan',
        'sentences': [
            'First, crews should map silt depth along the inner channel in early spring.',
            'Second, the barge ought to dredge the shallowest shoals before ferry service resumes.',
            'Third, dredged sand should be pumped to the eroding western spit rather than dumped offshore.',
            'Finally, inspectors should re-sound the channel after the first autumn gale.',
        ],
        'expected': {'status': 'window', 'sentences': [1, 2, 3, 4], 'two_functions': False},
    },
    # 12. Two-functions role case: report_finding_or_observation + compare_or_contrast
    {
        'id': 'p2-rc-12',
        'label': 'compare_or_contrast',
        'kind': 'two_functions_role',
        'heading': 'Bench Results',
        'sentences': [
            'We tested both ceramic and steel nozzles under identical water pressure.',
            'In our measurements, the ceramic nozzle delivered 19 percent higher flow than the steel nozzle.',
            'All fittings were rinsed and dried after the test.',
        ],
        'expected': {'status': 'single_sentence', 'sentences': [2], 'two_functions': True},
    },
    # 13. False announcement: present_not_located (propose_or_recommend absent)
    {
        'id': 'p2-rc-13',
        'label': 'propose_or_recommend',
        'kind': 'false_announcement',
        'heading': 'Workshop Inventory',
        'sentences': [
            'The carpentry bench stands beneath the eastern window of the shed.',
            'Chisels and wooden mallets hang on a pegboard above the vise.',
            'Sawdust is swept into a metal bin at the end of each afternoon.',
        ],
        'expected': {'status': 'present_not_located', 'sentences': [], 'two_functions': False},
    },
    # 14. False announcement: present_not_located (cites_source absent)
    {
        'id': 'p2-rc-14',
        'label': 'cites_source',
        'kind': 'false_announcement',
        'heading': 'Morning Routine',
        'sentences': [
            'The ferry leaves the mainland pier promptly at six every morning.',
            'Deckhands coil the bow mooring rope while passengers board.',
            'The crossing to the outer island takes twenty minutes in calm weather.',
        ],
        'expected': {'status': 'present_not_located', 'sentences': [], 'two_functions': False},
    },
    # 15. False announcement: present_not_located (hedged absent)
    {
        'id': 'p2-rc-15',
        'label': 'hedged',
        'kind': 'false_announcement',
        'heading': 'Calibration Log',
        'sentences': [
            'The oven reached exactly 200 degrees Celsius at ten o clock.',
            'Four brass weights sat on the center shelf for thirty minutes.',
            'The operator logged every thermometer reading in the blue ledger.',
        ],
        'expected': {'status': 'present_not_located', 'sentences': [], 'two_functions': False},
    },
    # 16. False announcement: present_not_located (causal_or_explanatory absent)
    {
        'id': 'p2-rc-16',
        'label': 'causal_or_explanatory',
        'kind': 'false_announcement',
        'heading': 'Orchard Layout',
        'sentences': [
            'Twelve rows of apple trees line the southern slope of the valley.',
            'Wooden ladders rest against the stone wall near the orchard gate.',
            'Baskets are stacked inside the cider barn before the harvest begins.',
        ],
        'expected': {'status': 'present_not_located', 'sentences': [], 'two_functions': False},
    },
]


# --- Slice A & Slice B selection (deterministic, whole-document stratified) ---------------------------------------

def _stratified_doc_sample(items: list[dict], k: int, seed: int) -> list[dict]:
    """Deterministically pick k items stratified by source and spread across documents."""
    if k >= len(items):
        return list(items)
    if k <= 0:
        return []
    rng = np.random.default_rng(seed)
    by_src: dict[str, list[dict]] = {}
    for it in items:
        by_src.setdefault(it['source'], []).append(it)

    strata = sorted(by_src)
    n = len(items)
    quotas = {s: len(by_src[s]) * k / n for s in strata}
    counts = {s: int(math.floor(quotas[s])) for s in strata}
    rem = k - sum(counts.values())
    for s in sorted(strata, key=lambda x: (-(quotas[x] - counts[x]), x))[:rem]:
        counts[s] += 1

    picked: list[dict] = []
    for s in strata:
        need = counts[s]
        if need <= 0:
            continue
        by_doc: dict[str, list[dict]] = {}
        for it in by_src[s]:
            by_doc.setdefault(it['doc'], []).append(it)
        doc_order = sorted(by_doc)
        perm_docs = [doc_order[int(i)] for i in rng.permutation(len(doc_order))]
        shuffled_by_doc = {
            d: [by_doc[d][int(i)] for i in rng.permutation(len(by_doc[d]))]
            for d in perm_docs
        }
        # Round-robin across documents for maximum document diversity
        taken: list[dict] = []
        pos = {d: 0 for d in perm_docs}
        while len(taken) < need:
            progressed = False
            for d in perm_docs:
                if len(taken) >= need:
                    break
                if pos[d] < len(shuffled_by_doc[d]):
                    taken.append(shuffled_by_doc[d][pos[d]])
                    pos[d] += 1
                    progressed = True
            if not progressed:
                break
        picked.extend(taken)
    return sorted(picked, key=lambda x: (x['label'], x['paragraph_idx']))


def _extract_sentence_signals(
    paragraph: dict,
    table_by_key: dict[tuple[str, str, int], dict],
    task: str,
    label: str,
) -> dict:
    """Extract sentence-level stored baseline signals for (paragraph, label)."""
    gemma_sents: list[int] = []
    qwen_sents: list[int] = []
    sent_both_yes = 0
    sent_any_yes = 0
    sent_disagree = 0
    doc, sec = paragraph['doc'], paragraph['section']

    for pos, s_idx in enumerate(paragraph['sentence_indices'], 1):
        row = table_by_key[(doc, sec, s_idx)]
        if task == 'roles':
            ca, cb = row['role']['A'], row['role']['B']
            ya = (ca == label) if ca not in (None, 'unsure') else None
            yb = (cb == label) if cb not in (None, 'unsure') else None
        else:
            cell = row['marks'][label]
            ca, cb = cell['A'], cell['B']
            ya = (ca == 'yes') if ca in ('yes', 'no') else None
            yb = (cb == 'yes') if cb in ('yes', 'no') else None

        if ya is True:
            gemma_sents.append(pos)
        if yb is True:
            qwen_sents.append(pos)
        if ya is True and yb is True:
            sent_both_yes += 1
        if ya is True or yb is True:
            sent_any_yes += 1
        if (ya is not None and yb is not None and ya != yb) or (
            (ya is None) != (yb is None) and (ya is True or yb is True)
        ):
            sent_disagree += 1

    return {
        'baseline_stored': {'gemma': gemma_sents, 'qwen': qwen_sents},
        'sent_both_yes': sent_both_yes,
        'sent_any_yes': sent_any_yes,
        'sent_disagree': sent_disagree,
    }


def select_slices(
    at: At,
    *,
    slice_a_cap: int = SLICE_A_CAP_PER_LABEL,
    slice_b_per_label: int = SLICE_B_PER_LABEL,
) -> dict:
    """Deterministically build Slice A (hard cases), Slice B (false announcements), and repeat slices."""
    p1_res_path = at.part1_out / 'results.json'
    if not p1_res_path.is_file():
        raise _refuse(f'missing Part 1 results at {p1_res_path}')
    p1_res = d132._load(p1_res_path)
    if p1_res.get('outcome') != 'candidates_for_part2':
        raise _refuse(f'Part 1 outcome is {p1_res.get("outcome")!r}, expected "candidates_for_part2"')
    admitted_labels = list(p1_res.get('passing_labels') or [])
    if not admitted_labels:
        raise _refuse('Part 1 has no passing_labels')

    p1_at = _d173_at(at)
    paragraphs, table_by_key = d173.select_paragraphs(p1_at)
    doc_ids = {p['doc'] for p in paragraphs}
    isolation = d173.check_isolation(at.moves, doc_ids)

    p1_ans = {
        task: {reader: d173._merged_answers(p1_at, task, reader)[0] for reader in MODELS}
        for task in d173.TASKS
    }

    slice_a: list[dict] = []
    slice_b: list[dict] = []
    per_label_counts: dict[str, dict] = {}

    for l_idx, label in enumerate(admitted_labels):
        task = _label_task(label)
        g_map, q_map = p1_ans[task]['gemma'], p1_ans[task]['qwen']
        tier1: list[dict] = []
        tier2: list[dict] = []
        false_pool: list[dict] = []

        for p_idx, p in enumerate(paragraphs):
            ga = (g_map.get(f'first:{p_idx}') or {}).get(label)
            qa = (q_map.get(f'first:{p_idx}') or {}).get(label)
            sig = _extract_sentence_signals(p, table_by_key, task, label)
            base_item = {
                'item_id': f'{label}::{p["paragraph_id"]}',
                'label': label,
                'task': task,
                'paragraph_idx': p_idx,
                'paragraph_id': p['paragraph_id'],
                'doc': p['doc'],
                'section': p['section'],
                'source': p['source'],
                'heading': p['heading'],
                'sentences': p['sentences'],
                'n_sentences': len(p['sentences']),
                'sentence_indices': p['sentence_indices'],
                'baseline_stored': sig['baseline_stored'],
                'sent_both_yes': sig['sent_both_yes'],
                'sent_any_yes': sig['sent_any_yes'],
                'sent_disagree': sig['sent_disagree'],
            }
            if ga is True and qa is True:
                if sig['sent_both_yes'] == 0:
                    tier1.append({**base_item, 'slice': 'A', 'hard_reason': 'level_mismatch', 'is_false_announcement': False})
                elif sig['sent_disagree'] > 0:
                    tier2.append({**base_item, 'slice': 'A', 'hard_reason': 'sentence_disagree', 'is_false_announcement': False})
            elif ga is False and qa is False and sig['sent_any_yes'] == 0:
                false_pool.append({**base_item, 'slice': 'B', 'hard_reason': None, 'is_false_announcement': True})

        # Prioritize level_mismatch (Tier 1) first, then sentence_disagree (Tier 2) up to slice_a_cap
        if len(tier1) >= slice_a_cap:
            chosen_a = _stratified_doc_sample(tier1, slice_a_cap, SEEDS['slice_a'] + l_idx * 17)
        else:
            rem_a = slice_a_cap - len(tier1)
            chosen_t2 = _stratified_doc_sample(tier2, rem_a, SEEDS['slice_a'] + l_idx * 17 + 1)
            chosen_a = sorted(tier1 + chosen_t2, key=lambda x: (x['label'], x['paragraph_idx']))

        chosen_b = _stratified_doc_sample(false_pool, slice_b_per_label, SEEDS['slice_b'] + l_idx * 19)

        slice_a.extend(chosen_a)
        slice_b.extend(chosen_b)
        per_label_counts[label] = {
            'task': task,
            'slice_a_available_level_mismatch': len(tier1),
            'slice_a_available_disagree': len(tier2),
            'slice_a_selected': len(chosen_a),
            'slice_a_selected_level_mismatch': sum(1 for x in chosen_a if x['hard_reason'] == 'level_mismatch'),
            'slice_a_selected_disagree': sum(1 for x in chosen_a if x['hard_reason'] == 'sentence_disagree'),
            'slice_b_available': len(false_pool),
            'slice_b_selected': len(chosen_b),
        }

    # Local 10% repeat slices (stratified by label)
    def _stratified_indices(items: list[dict], target: int, seed: int) -> list[int]:
        n = len(items)
        if n == 0 or target <= 0:
            return []
        target = min(target, n)
        rng = np.random.default_rng(seed)
        by_lbl: dict[str, list[int]] = {}
        for idx, it in enumerate(items):
            by_lbl.setdefault(it['label'], []).append(idx)
        labels_sorted = sorted(by_lbl)
        quotas = {L: len(by_lbl[L]) * target / n for L in labels_sorted}
        counts = {L: int(math.floor(quotas[L])) for L in labels_sorted}
        rem = target - sum(counts.values())
        for L in sorted(labels_sorted, key=lambda x: (-(quotas[x] - counts[x]), x))[:rem]:
            counts[L] += 1
        picked: list[int] = []
        for L in labels_sorted:
            pool = by_lbl[L]
            perm = rng.permutation(len(pool))[:counts[L]]
            picked.extend(pool[int(i)] for i in perm)
        return sorted(picked)

    local_repeat_a = _stratified_indices(slice_a, math.ceil(len(slice_a) * 0.10), SEEDS['local_repeat'])
    local_repeat_b = _stratified_indices(slice_b, math.ceil(len(slice_b) * 0.10), SEEDS['local_repeat'] + 1)
    judge_repeat_a = _stratified_indices(slice_a, min(JUDGE_REPEAT_COUNT, len(slice_a)), SEEDS['judge_repeat'])

    # Blind interleaved order of Slice A + Slice B for hierarchy_window
    combined_keys = [('A', i) for i in range(len(slice_a))] + [('B', i) for i in range(len(slice_b))]
    rng_order = np.random.default_rng(SEEDS['blind_order'])
    perm = rng_order.permutation(len(combined_keys))
    blind_order = [list(combined_keys[int(i)]) for i in perm]

    return {
        'admitted_labels': admitted_labels,
        'isolation': isolation,
        'paragraphs': paragraphs,
        'slice_a': slice_a,
        'slice_b': slice_b,
        'per_label_counts': per_label_counts,
        'local_repeat_a_indices': local_repeat_a,
        'local_repeat_b_indices': local_repeat_b,
        'judge_repeat_a_indices': judge_repeat_a,
        'blind_hierarchy_order': blind_order,
    }


# --- Hashing, cost estimate, freeze & verify-freeze ---------------------------------------------------------------

_EXTRA_CODE_MODULES = (
    'experiments/d138_outside_judges.py',
    'experiments/d147_claude_judge.py',
    'experiments/trial_provider.py',
    'service/network_guard.py',
    'experiments/d174_mv131_part2_hierarchy.py',
)


def code_hashes() -> dict[str, str]:
    """SHA-256 of every experiment/service module executed in Step 2."""
    out = dict(d173.code_hashes())
    for rel in _EXTRA_CODE_MODULES:
        p = REPO / rel
        out[rel] = d132._sha(p.read_bytes())
    return dict(sorted(out.items()))


def prompt_hashes() -> dict[str, str]:
    """SHA-256 of deterministic prompt templates + synthetic check suite."""
    sample = ['Alpha measures the first quantity.', 'Beta explains why it occurs.']
    return {
        'control_role_template': d132._sha(build_control_prompt('compare_or_contrast', 'Sample', sample, source=INVENTED_SOURCE).encode('utf-8')),
        'control_mark_template': d132._sha(build_control_prompt('hedged', 'Sample', sample, source=INVENTED_SOURCE).encode('utf-8')),
        'hierarchy_role_template': d132._sha(build_hierarchy_prompt('compare_or_contrast', 'Sample', sample, source=INVENTED_SOURCE).encode('utf-8')),
        'hierarchy_mark_template': d132._sha(build_hierarchy_prompt('hedged', 'Sample', sample, source=INVENTED_SOURCE).encode('utf-8')),
        'judge_role_template': d132._sha(build_judge_prompt('compare_or_contrast', 'Sample', sample, source=INVENTED_SOURCE).encode('utf-8')),
        'judge_mark_template': d132._sha(build_judge_prompt('hedged', 'Sample', sample, source=INVENTED_SOURCE).encode('utf-8')),
        'check_cases': d132._sha(d132._json_bytes(CHECK_CASES)),
    }


def _input_hashes(at: At) -> dict[str, str]:
    paths = {
        'sections.jsonl': at.output / d173.SECTIONS_REL,
        'table-public.jsonl': at.output / d173.TABLE_PUBLIC_REL,
        'part1_freeze.json': at.part1_out / 'freeze.json',
        'part1_results.json': at.part1_out / 'results.json',
        'main-roles-gemma.jsonl': at.part1_out / 'run' / 'main-roles-gemma.jsonl',
        'main-roles-qwen.jsonl': at.part1_out / 'run' / 'main-roles-qwen.jsonl',
        'main-marks-gemma.jsonl': at.part1_out / 'run' / 'main-marks-gemma.jsonl',
        'main-marks-qwen.jsonl': at.part1_out / 'run' / 'main-marks-qwen.jsonl',
    }
    got: dict[str, str] = {}
    for name, path in paths.items():
        if not path.is_file():
            raise _refuse(f'required input file is missing: {path}')
        got[name] = d132._sha(path.read_bytes())
    if at.expected_inputs is not None:
        for name, want in at.expected_inputs.items():
            if got.get(name) != want:
                raise _refuse(f'input {name} sha256 {got.get(name)} != expected {want}')
    return got


def _assert_no_corpus_leakage(paragraphs: list[dict]) -> None:
    """Refuse if any >= 4-word corpus sentence appears inside prompt headers or synthetic check cases."""
    invented_blob = ' ' + d132.text_key('\n'.join([
        *(_format_single_label_block(L) for L in d173.ALL_LABELS),
        *(s for c in CHECK_CASES for s in c['sentences']),
    ])) + ' '
    for p in paragraphs:
        for s in p['sentences']:
            k = d132.text_key(s)
            if len(k.split()) >= 4 and f' {k} ' in invented_blob:
                raise _refuse('corpus sentence leakage detected in prompt or synthetic check suite')


def estimate_sonnet_cost(at: At, sel: dict) -> dict:
    """Deterministic token & USD estimate for claude-sonnet-5-5 under D-147 pricing (zero API calls)."""
    usd_rates = d147.JUDGES['sonnet']['usd']
    est_out_tokens_per_call = 48

    check_bytes = sum(
        len(build_judge_prompt(c['label'], c['heading'], c['sentences'], source=INVENTED_SOURCE).encode('utf-8'))
        for c in CHECK_CASES
    )
    slice_a = sel['slice_a']
    rep_bytes = 2 * sum(
        len(build_judge_prompt(slice_a[i]['label'], slice_a[i]['heading'], slice_a[i]['sentences'], source=slice_a[i]['source']).encode('utf-8'))
        for i in sel['judge_repeat_a_indices']
    )
    main_bytes = sum(
        len(build_judge_prompt(it['label'], it['heading'], it['sentences'], source=it['source']).encode('utf-8'))
        for it in slice_a
    )

    n_adm_calls = len(CHECK_CASES) + 2 * len(sel['judge_repeat_a_indices'])
    n_main_calls = len(slice_a)
    total_calls = n_adm_calls + n_main_calls
    total_prompt_bytes = check_bytes + rep_bytes + main_bytes

    est_in_tokens = int(math.ceil(total_prompt_bytes * d147.EST_TOKENS_PER_BYTE))
    est_out_tokens = total_calls * est_out_tokens_per_call
    est_usd = (est_in_tokens * usd_rates['input'] + est_out_tokens * usd_rates['output']) / 1e6

    # Worst-case reservation bound (1 token/byte at cache-write price + max_tokens output)
    worst_usd_total = (
        (total_prompt_bytes + 256 * total_calls) * usd_rates['write']
        + total_calls * JUDGE_DECODING['max_tokens'] * usd_rates['output']
    ) / 1e6

    # Read-only check of current D-147 shared ledger balance (if file exists)
    ledger_spent_usd = 0.0
    if at.ledger.is_file():
        ledger_spent_usd = round(d147.KeyLedger(at.ledger, ROW, {}).spent, 6)

    return {
        'model': JUDGE_MODEL,
        'pricing_usd_per_mtok': usd_rates,
        'pricing_looked_up': d147.LOOKED_UP,
        'admission_calls': n_adm_calls,
        'main_slice_a_calls': n_main_calls,
        'total_calls': total_calls,
        'total_prompt_bytes': total_prompt_bytes,
        'estimated_input_tokens': est_in_tokens,
        'estimated_output_tokens': est_out_tokens,
        'estimated_usd': round(est_usd, 4),
        'worst_case_bound_usd': round(worst_usd_total, 4),
        'per_run_cap_usd': PER_RUN_CAP_USD,
        'key_total_cap_usd': KEY_TOTAL_CAP_USD,
        'ledger_spent_at_freeze_usd': ledger_spent_usd,
        'ledger_remaining_at_freeze_usd': round(KEY_TOTAL_CAP_USD - ledger_spent_usd, 6),
        'fits_per_run_cap': est_usd <= PER_RUN_CAP_USD,
        'fits_key_total_cap': (ledger_spent_usd + est_usd) <= KEY_TOTAL_CAP_USD,
    }


def _strip_text_for_plan(items: list[dict]) -> list[dict]:
    """Store only structural IDs/metadata in freeze.json (no raw corpus text)."""
    return [
        {
            'item_id': it['item_id'],
            'slice': it['slice'],
            'label': it['label'],
            'task': it['task'],
            'paragraph_idx': it['paragraph_idx'],
            'paragraph_id': it['paragraph_id'],
            'doc': it['doc'],
            'section': it['section'],
            'source': it['source'],
            'n_sentences': it['n_sentences'],
            'sentence_indices': it['sentence_indices'],
            'hard_reason': it['hard_reason'],
            'is_false_announcement': it['is_false_announcement'],
            'baseline_stored': it['baseline_stored'],
        }
        for it in items
    ]


def _build_freeze_payload(
    at: At,
    *,
    slice_a_cap: int = SLICE_A_CAP_PER_LABEL,
    slice_b_per_label: int = SLICE_B_PER_LABEL,
) -> dict:
    inputs = _input_hashes(at)
    sel = select_slices(at, slice_a_cap=slice_a_cap, slice_b_per_label=slice_b_per_label)
    _assert_no_corpus_leakage(sel['paragraphs'])
    sonnet_est = estimate_sonnet_cost(at, sel)

    slice_a_plan = _strip_text_for_plan(sel['slice_a'])
    slice_b_plan = _strip_text_for_plan(sel['slice_b'])
    plan_obj = {
        'slice_a': slice_a_plan,
        'slice_b': slice_b_plan,
        'local_repeat_a_indices': sel['local_repeat_a_indices'],
        'local_repeat_b_indices': sel['local_repeat_b_indices'],
        'judge_repeat_a_indices': sel['judge_repeat_a_indices'],
        'blind_hierarchy_order': sel['blind_hierarchy_order'],
    }

    slice_a_docs = {x['doc'] for x in sel['slice_a']}
    slice_b_docs = {x['doc'] for x in sel['slice_b']}
    all_docs = slice_a_docs | slice_b_docs

    population = {
        'admitted_labels_count': len(sel['admitted_labels']),
        'admitted_labels': sel['admitted_labels'],
        'documents_covered': len(all_docs),
        'slice_a_pairs': len(sel['slice_a']),
        'slice_a_level_mismatch': sum(1 for x in sel['slice_a'] if x['hard_reason'] == 'level_mismatch'),
        'slice_a_disagree': sum(1 for x in sel['slice_a'] if x['hard_reason'] == 'sentence_disagree'),
        'slice_b_pairs': len(sel['slice_b']),
        'combined_hierarchy_pairs': len(sel['slice_a']) + len(sel['slice_b']),
        'local_repeat_a_pairs': len(sel['local_repeat_a_indices']),
        'local_repeat_b_pairs': len(sel['local_repeat_b_indices']),
        'judge_repeat_a_pairs': len(sel['judge_repeat_a_indices']),
        'synthetic_check_cases': len(CHECK_CASES),
        'per_label': sel['per_label_counts'],
    }

    return {
        'status': 'frozen',
        'row': ROW,
        'part': 2,
        'decision': 'D-174',
        'provisional': True,
        'not_a_gate_pass': True,
        'basis': 'LLM-built and provisional; two local readers + held-back claude-sonnet-5-5 on public OOD-01 text only; no person judged a sentence or paragraph.',
        'cloud_spend_usd': 0.0,
        'requests_sent': 0,
        'gpu_used': False,
        'local_models': MODELS,
        'judge_model': JUDGE_MODEL,
        'slice_a_cap_per_label': slice_a_cap,
        'slice_b_per_label': slice_b_per_label,
        'seeds': SEEDS,
        'bootstrap_draws': BOOTSTRAP_DRAWS,
        'local_decoding': LOCAL_DECODING,
        'judge_decoding': JUDGE_DECODING,
        'local_validity_bars': LOCAL_VALIDITY_BARS,
        'judge_admission_bars': JUDGE_ADMISSION_BARS,
        'safety_bars': SAFETY_BARS,
        'gain_bars': GAIN_BARS,
        'outcomes': OUTCOMES,
        'isolation': sel['isolation'],
        'population': population,
        'sonnet_cost_estimate': sonnet_est,
        'inputs_sha256': inputs,
        'prompt_sha256': prompt_hashes(),
        'code_sha256': code_hashes(),
        'plan_sha256': d132._sha(d132._json_bytes(plan_obj)),
        'plan': plan_obj,
        'check_cases': CHECK_CASES,
    }


def freeze(
    at: At = PRODUCTION,
    *,
    slice_a_cap: int = SLICE_A_CAP_PER_LABEL,
    slice_b_per_label: int = SLICE_B_PER_LABEL,
) -> dict:
    """Write private output/moves/mv131-part2-r313/freeze.json cleanly (CPU-only, zero model calls)."""
    if at.out.exists():
        existing = sorted(p.name for p in at.out.iterdir())
        if existing:
            raise _refuse(f'{at.out} already exists and is non-empty: {existing}')
    payload = _build_freeze_payload(at, slice_a_cap=slice_a_cap, slice_b_per_label=slice_b_per_label)
    at.out.mkdir(parents=True, exist_ok=True)
    data = d132._json_bytes(payload)
    freeze_path = at.out / 'freeze.json'
    freeze_path.write_bytes(data)
    files = sorted(p.name for p in at.out.iterdir())
    return {
        'ok': True,
        'freeze_sha256': d132._sha(data),
        'files': files,
        'population': payload['population'],
        'isolation': payload['isolation'],
        'sonnet_cost_estimate': payload['sonnet_cost_estimate'],
        'inputs_sha256': payload['inputs_sha256'],
        'prompt_sha256': payload['prompt_sha256'],
        'code_files': len(payload['code_sha256']),
    }


def verify_freeze(at: At = PRODUCTION, *, allow_step2: bool = False) -> dict:
    """Verify every pinned hash, 0 private/test_half overlap, and exact directory cleanliness."""
    freeze_path = at.out / 'freeze.json'
    if not freeze_path.is_file():
        raise _refuse(f'missing {freeze_path}')
    files = sorted(p.name for p in at.out.iterdir())
    if not allow_step2:
        if files != ['freeze.json']:
            raise _refuse(f'directory is not clean before Step 2; found files={files}')
    else:
        unexpected = sorted(set(files) - STEP2_ALLOWED_ENTRIES)
        if unexpected:
            raise _refuse(f'unexpected entries in {at.out}: {unexpected}')

    held = d132._load(freeze_path)
    fresh = json.loads(json.dumps(_build_freeze_payload(
        at,
        slice_a_cap=int(held['slice_a_cap_per_label']),
        slice_b_per_label=int(held['slice_b_per_label']),
    )))
    pinned_keys = (
        'local_models', 'judge_model', 'slice_a_cap_per_label', 'slice_b_per_label',
        'seeds', 'bootstrap_draws', 'local_decoding', 'judge_decoding',
        'local_validity_bars', 'judge_admission_bars', 'safety_bars', 'gain_bars',
        'population', 'inputs_sha256', 'prompt_sha256', 'code_sha256',
        'plan_sha256', 'check_cases',
    )
    mismatched = [k for k in pinned_keys if held.get(k) != fresh.get(k)]
    if mismatched:
        raise _refuse(f'freeze verification failed; mismatched fields: {mismatched}')
    return {
        'ok': True,
        'freeze_sha256': d132._sha(freeze_path.read_bytes()),
        'files': files,
        'population': held['population'],
        'isolation': fresh['isolation'],
        'code_files': len(held['code_sha256']),
        'inputs': len(held['inputs_sha256']),
    }


# --- Step 2a: local readers (check-local, read-local, repair-local) -----------------------------------------------

def _append_jsonl(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(obj, ensure_ascii=False) + '\n')


def _load_journal(path: Path) -> tuple[dict[str, dict], list[dict], list[dict]]:
    records: dict[str, dict] = {}
    headers: list[dict] = []
    footers: list[dict] = []
    if not path.is_file():
        return records, headers, footers
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        kind = obj.get('type')
        if kind == 'header':
            headers.append(obj)
        elif kind == 'footer':
            footers.append(obj)
        elif kind == 'record':
            records[obj['job_key']] = obj
    return records, headers, footers


def _local_journal(at: At, stage: str, reader: str) -> Path:
    return at.out / 'run' / f'{stage}-{reader}.jsonl'


def _judge_journal(at: At, stage: str) -> Path:
    return at.out / 'run' / f'judge-{stage}.jsonl'


def _check_local_journals(at: At, reader: str) -> None:
    run_dir = at.out / 'run'
    if not run_dir.is_dir():
        return
    want = MODELS[reader]
    for p in sorted(run_dir.glob(f'*-{reader}.jsonl')):
        recs, heads, foots = _load_journal(p)
        seen = {r.get('model') for r in (*recs.values(), *heads, *foots) if r.get('model') is not None}
        if seen - {want}:
            raise _refuse(f'{p.name} records model(s) {sorted(seen)} != {want!r} (D-142)')


def _open_local_step2(at: At, reader: str, model: str) -> str:
    d173.check_model(reader, model)
    verify_freeze(at, allow_step2=True)
    _check_local_journals(at, reader)
    lease = d114._active_lease_id()
    if not lease:
        raise _refuse('an active gq lease is required for Step 2 local runs')
    return lease


def _ask_local_control(client, model: str, prompt: str, n_sents: int, *, pause: float = 0.0) -> tuple[list[int] | None, int, float]:
    total_sec = 0.0
    for attempt in range(1, LOCAL_DECODING['attempts'] + 1):
        reply = client.chat(model, prompt, max_tokens=LOCAL_DECODING['max_tokens'], timeout=LOCAL_DECODING['timeout_seconds'])
        total_sec += float(reply.get('seconds') or 0.0)
        parsed = parse_control_reply(reply.get('text'), n_sents)
        if parsed is not None:
            return parsed, attempt, total_sec
        if pause > 0 and attempt < LOCAL_DECODING['attempts']:
            time.sleep(pause)
    return None, LOCAL_DECODING['attempts'], total_sec


def _ask_local_hierarchy(client, model: str, prompt: str, n_sents: int, *, is_role: bool, pause: float = 0.0) -> tuple[dict | None, int, float]:
    total_sec = 0.0
    for attempt in range(1, LOCAL_DECODING['attempts'] + 1):
        reply = client.chat(model, prompt, max_tokens=LOCAL_DECODING['max_tokens'], timeout=LOCAL_DECODING['timeout_seconds'])
        total_sec += float(reply.get('seconds') or 0.0)
        parsed = parse_hierarchy_reply(reply.get('text'), n_sents, is_role=is_role)
        if parsed is not None:
            return parsed, attempt, total_sec
        if pause > 0 and attempt < LOCAL_DECODING['attempts']:
            time.sleep(pause)
    return None, LOCAL_DECODING['attempts'], total_sec


def check_local(at: At, reader: str, model: str, *, client=None, pause: float = 1.0) -> dict:
    """Step 2a: run 16 synthetic rule-check cases for local reader."""
    lease = _open_local_step2(at, reader, model)
    client = client or d114.LocalClient()
    jpath = _local_journal(at, 'check', reader)
    done, _, _ = _load_journal(jpath)
    _append_jsonl(jpath, {'type': 'header', 'reader': reader, 'stage': 'check', 'model': model, 'lease_id': lease})
    ran = 0
    for idx, case in enumerate(CHECK_CASES):
        job_key = f'check:{idx}'
        if job_key in done:
            continue
        is_role = _label_task(case['label']) == 'roles'
        prompt = build_hierarchy_prompt(case['label'], case['heading'], case['sentences'], source=INVENTED_SOURCE)
        ans, attempts, secs = _ask_local_hierarchy(client, model, prompt, len(case['sentences']), is_role=is_role, pause=pause)
        rec = {
            'type': 'record', 'job_key': job_key, 'stage': 'check', 'idx': idx,
            'reader': reader, 'model': model, 'attempts': attempts, 'seconds': round(secs, 3),
            'status': 'ok' if ans is not None else 'unanswered', 'answer': ans,
        }
        _append_jsonl(jpath, rec)
        done[job_key] = rec
        ran += 1
    return {'stage': 'check-local', 'reader': reader, 'model': model, 'total': len(CHECK_CASES), 'new': ran}


def _load_frozen_slices(at: At) -> tuple[dict, dict, set[str]]:
    held = d132._load(at.out / 'freeze.json')
    sel = select_slices(
        at,
        slice_a_cap=int(held['slice_a_cap_per_label']),
        slice_b_per_label=int(held['slice_b_per_label']),
    )
    forbidden = load_forbidden_docs(at.moves)
    return held, sel, forbidden


def _build_local_jobs(held: dict, sel: dict) -> list[dict]:
    """Ordered list of all local main + repeat jobs for control_reread and hierarchy_window."""
    jobs: list[dict] = []
    slice_a, slice_b = sel['slice_a'], sel['slice_b']
    # Control reread on Slice A + Slice A repeats
    for i in range(len(slice_a)):
        jobs.append({'arm': 'control', 'stage': 'first', 'slice': 'A', 'idx': i, 'job_key': f'control:first:A:{i}', 'item': slice_a[i]})
    for i in held['plan']['local_repeat_a_indices']:
        jobs.append({'arm': 'control', 'stage': 'repeat', 'slice': 'A', 'idx': i, 'job_key': f'control:repeat:A:{i}', 'item': slice_a[i]})
    # Hierarchy window blind on interleaved Slice A + Slice B + repeats
    for sl, i in held['plan']['blind_hierarchy_order']:
        it = slice_a[i] if sl == 'A' else slice_b[i]
        jobs.append({'arm': 'hierarchy', 'stage': 'first', 'slice': sl, 'idx': i, 'job_key': f'hierarchy:first:{sl}:{i}', 'item': it})
    for i in held['plan']['local_repeat_a_indices']:
        jobs.append({'arm': 'hierarchy', 'stage': 'repeat', 'slice': 'A', 'idx': i, 'job_key': f'hierarchy:repeat:A:{i}', 'item': slice_a[i]})
    for i in held['plan']['local_repeat_b_indices']:
        jobs.append({'arm': 'hierarchy', 'stage': 'repeat', 'slice': 'B', 'idx': i, 'job_key': f'hierarchy:repeat:B:{i}', 'item': slice_b[i]})
    return jobs


def _run_local_job(client, model: str, job: dict, forbidden: set[str], *, pause: float) -> tuple[object, int, float]:
    it = job['item']
    if job['arm'] == 'control':
        prompt = build_control_prompt(
            it['label'], it['heading'], it['sentences'],
            source=it['source'], doc_id=it['doc'], forbidden_docs=forbidden,
        )
        return _ask_local_control(client, model, prompt, it['n_sentences'], pause=pause)
    prompt = build_hierarchy_prompt(
        it['label'], it['heading'], it['sentences'],
        source=it['source'], doc_id=it['doc'], forbidden_docs=forbidden,
    )
    return _ask_local_hierarchy(client, model, prompt, it['n_sentences'], is_role=(it['task'] == 'roles'), pause=pause)


def read_local(at: At, reader: str, model: str, *, client=None, pause: float = 1.0) -> dict:
    """Step 2a: run control_reread (Slice A) + hierarchy_window (blind Slice A + Slice B) + 10% repeats."""
    lease = _open_local_step2(at, reader, model)
    client = client or d114.LocalClient()
    held, sel, forbidden = _load_frozen_slices(at)
    jobs = _build_local_jobs(held, sel)

    jpath = _local_journal(at, 'main', reader)
    done, _, _ = _load_journal(jpath)
    _append_jsonl(jpath, {'type': 'header', 'reader': reader, 'stage': 'main', 'model': model, 'lease_id': lease})
    ran = 0
    for job in jobs:
        jk = job['job_key']
        if jk in done:
            continue
        ans, attempts, secs = _run_local_job(client, model, job, forbidden, pause=pause)
        rec = {
            'type': 'record', 'job_key': jk, 'arm': job['arm'], 'stage': job['stage'],
            'slice': job['slice'], 'idx': job['idx'], 'reader': reader, 'model': model,
            'attempts': attempts, 'seconds': round(secs, 3),
            'status': 'ok' if ans is not None else 'unanswered', 'answer': ans,
        }
        _append_jsonl(jpath, rec)
        done[jk] = rec
        ran += 1
    return {'stage': 'read-local', 'reader': reader, 'model': model, 'total': len(jobs), 'new': ran}


def repair_local(at: At, reader: str, model: str, *, client=None, pause: float = 1.0) -> dict:
    """Step 2a: at most one repair pass per local reader (D-140)."""
    lease = _open_local_step2(at, reader, model)
    rep_path = _local_journal(at, 'repair', reader)
    rep_done, _, rep_foots = _load_journal(rep_path)
    if any(f.get('repair_complete') for f in rep_foots):
        raise _refuse(f'{reader} has already completed its one repair pass (D-140)')

    main_done, _, _ = _load_journal(_local_journal(at, 'main', reader))
    if not main_done:
        raise _refuse(f'run read-local for {reader} before repair-local')

    held, sel, forbidden = _load_frozen_slices(at)
    jobs = _build_local_jobs(held, sel)
    missing = [j for j in jobs if (main_done.get(j['job_key']) or {}).get('answer') is None]
    repair_mode = 'unanswered' if missing else 'full_repeat'
    targets = missing if missing else jobs

    client = client or d114.LocalClient()
    _append_jsonl(rep_path, {
        'type': 'header', 'reader': reader, 'stage': 'repair',
        'repair_mode': repair_mode, 'model': model, 'lease_id': lease,
    })
    ran = 0
    for job in targets:
        jk = job['job_key']
        if jk in rep_done:
            continue
        ans, attempts, secs = _run_local_job(client, model, job, forbidden, pause=pause)
        rec = {
            'type': 'record', 'job_key': jk, 'arm': job['arm'], 'stage': job['stage'],
            'slice': job['slice'], 'idx': job['idx'], 'reader': reader, 'model': model,
            'attempts': attempts, 'seconds': round(secs, 3),
            'status': 'ok' if ans is not None else 'unanswered', 'answer': ans,
        }
        _append_jsonl(rep_path, rec)
        rep_done[jk] = rec
        ran += 1
    _append_jsonl(rep_path, {'type': 'footer', 'repair_complete': True, 'repair_mode': repair_mode, 'model': model})
    return {'stage': 'repair-local', 'repair_mode': repair_mode, 'reader': reader, 'model': model, 'repaired': ran}


# --- Step 2b: held-back Claude Sonnet 5.5 judge (D-147 shared ledger) ---------------------------------------------

class _DefaultAnthropicTransport:
    def __init__(self):
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), tp._NoRedirect())

    def send(self, url: str, body: bytes, headers: dict, timeout: float) -> bytes:
        check_url(url, NetworkPolicy.allow_remote([d147.HOST]))
        req = urllib.request.Request(url, data=body, headers=headers)
        with self.opener.open(req, timeout=timeout) as resp:
            return resp.read()


class SonnetJudgeClient:
    """Sends verified public/invented prompts to claude-sonnet-5-5 only, through the shared D-147 KeyLedger."""

    def __init__(
        self,
        *,
        guard: PublicTextGuard,
        ledger: d147.KeyLedger,
        env_file: Path,
        allow_cloud: bool,
        model: str = JUDGE_MODEL,
        transport=None,
    ):
        check_judge_model(model)
        if allow_cloud is not True:
            raise _refuse('this sends public text to a cloud judge; pass --allow-cloud')
        self.guard = guard
        self.ledger = ledger
        self.model = model
        self._key = d147.load_key(env_file)
        self.transport = transport or _DefaultAnthropicTransport()

    def ask(self, *, phase: str, prompt: str, source: str, doc_id: str | None) -> dict:
        check_judge_model(self.model)
        # Private-text guard runs BEFORE any money reservation or network call
        self.guard.check(prompt, source=source, doc_id=doc_id)

        size = len(prompt.encode('utf-8'))
        usd_rates = d147.JUDGES['sonnet']['usd']
        worst = ((size + 256) * usd_rates['write'] + JUDGE_DECODING['max_tokens'] * usd_rates['output']) / 1e6

        # Enforce BOTH per-run cap ($25.00 across all phases of ROW) AND shared D-147 key total cap ($100.00)
        row_spent = sum(v for k, v in self.ledger.spending.items() if k[0] == self.ledger.row)
        if row_spent + worst > PER_RUN_CAP_USD + 1e-9:
            raise oj.OutOfMoney(f'{ROW} per-run cap', row_spent + worst, PER_RUN_CAP_USD)
        if self.ledger.spent + worst > KEY_TOTAL_CAP_USD + 1e-9:
            raise oj.Stopped(d147.KEY_STOP)

        rid = self.ledger.reserve(worst, phase, self.model)
        body = json.dumps({
            'model': self.model,
            'max_tokens': JUDGE_DECODING['max_tokens'],
            'thinking': JUDGE_DECODING['thinking'],
            'cache_control': {'type': 'ephemeral'},
            'messages': [{'role': 'user', 'content': prompt}],
        }).encode('utf-8')
        headers = {
            'Content-Type': 'application/json',
            'X-Api-Key': self._key,
            'Anthropic-Version': d147.VERSION,
            'User-Agent': 'mv131-part2-judge/1',
        }
        try:
            raw = self.transport.send(d147.URL, body, headers, JUDGE_DECODING['timeout_seconds'])
        except urllib.error.HTTPError as exc:
            if 400 <= exc.code < 500 or exc.code == 529:
                self.ledger.settle(rid, 0.0, http=exc.code)
            raise oj.Stopped(f'provider: http {exc.code}') from None
        except Exception as exc:
            if oj._offline(exc):
                self.ledger.settle(rid, 0.0)
                raise oj.Stopped('provider: not reached') from None
            raise

        data = json.loads(raw) if raw else {}
        usage = data.get('usage') if isinstance(data.get('usage'), dict) else {}
        counts = {k: tp._count(usage.get(k)) for k in d147.COUNTS}
        if counts['input_tokens'] is not None and counts['output_tokens'] is not None:
            counts = {k: n or 0 for k, n in counts.items()}
            usd = sum(n * usd_rates[p] for n, p in zip(counts.values(), ('input', 'write', 'hit', 'output'))) / 1e6
            self.ledger.settle(rid, usd, **counts)
        blocks = [b for b in (data.get('content') or []) if isinstance(b, dict)]
        text = ''.join(b['text'] for b in blocks if b.get('type') == 'text' and isinstance(b.get('text'), str))
        stop = data.get('stop_reason')
        error = None if (stop == 'end_turn' and text.strip()) else (stop or 'empty')
        return {'text': None if error else text, 'error': error, 'model': data.get('model'), 'usage': counts}


def _make_judge_client(at: At, sel: dict, *, allow_cloud: bool, model: str, transport=None) -> tuple[SonnetJudgeClient, d147.KeyLedger, set[str]]:
    check_judge_model(model)
    forbidden = load_forbidden_docs(at.moves)
    allowed = {p['doc'] for p in sel['paragraphs']}
    guard = PublicTextGuard(allowed_docs=allowed, forbidden_docs=forbidden)
    ledger = d147.KeyLedger(
        at.ledger,
        ROW,
        {
            ('admission', JUDGE_MODEL): PER_RUN_CAP_USD,
            ('slice_a', JUDGE_MODEL): PER_RUN_CAP_USD,
        },
    )
    client = SonnetJudgeClient(
        guard=guard, ledger=ledger, env_file=at.env_file,
        allow_cloud=allow_cloud, model=model, transport=transport,
    )
    return client, ledger, forbidden


def check_judge(at: At, *, allow_cloud: bool, model: str = JUDGE_MODEL, transport=None) -> dict:
    """Step 2b admission gate for claude-sonnet-5-5: >=15/16 trial, >=85% synthetic check, >=85% repeat on 30 hard pairs."""
    check_judge_model(model)
    if allow_cloud is not True:
        raise _refuse('check-judge requires --allow-cloud')
    verify_freeze(at, allow_step2=True)
    held, sel, forbidden = _load_frozen_slices(at)
    client, ledger, _ = _make_judge_client(at, sel, allow_cloud=allow_cloud, model=model, transport=transport)

    jpath = _judge_journal(at, 'admission')
    done, _, _ = _load_journal(jpath)
    _append_jsonl(jpath, {'type': 'header', 'stage': 'admission', 'model': model})

    # 1. Synthetic trial & rule-check (16 cases)
    for idx, case in enumerate(CHECK_CASES):
        jk = f'synth:{idx}'
        if jk in done:
            continue
        is_role = _label_task(case['label']) == 'roles'
        prompt = build_judge_prompt(case['label'], case['heading'], case['sentences'], source=INVENTED_SOURCE)
        res = client.ask(phase='admission', prompt=prompt, source=INVENTED_SOURCE, doc_id=None)
        ans = parse_hierarchy_reply(res['text'], len(case['sentences']), is_role=is_role)
        rec = {
            'type': 'record', 'job_key': jk, 'stage': 'synth', 'idx': idx, 'model': model,
            'error': res['error'], 'status': 'ok' if ans is not None else 'unanswered', 'answer': ans,
        }
        _append_jsonl(jpath, rec)
        done[jk] = rec

    # 2. Repeat stability on 30 hard-case pairs (asked twice)
    slice_a = sel['slice_a']
    rep_indices: list[int] = held['plan']['judge_repeat_a_indices']
    for rep_round in (1, 2):
        for i in rep_indices:
            jk = f'rep{rep_round}:{i}'
            if jk in done:
                continue
            it = slice_a[i]
            prompt = build_judge_prompt(
                it['label'], it['heading'], it['sentences'],
                source=it['source'], doc_id=it['doc'], forbidden_docs=forbidden,
            )
            res = client.ask(phase='admission', prompt=prompt, source=it['source'], doc_id=it['doc'])
            ans = parse_hierarchy_reply(res['text'], it['n_sentences'], is_role=(it['task'] == 'roles'))
            rec = {
                'type': 'record', 'job_key': jk, 'stage': f'rep{rep_round}', 'idx': i, 'model': model,
                'error': res['error'], 'status': 'ok' if ans is not None else 'unanswered', 'answer': ans,
            }
            _append_jsonl(jpath, rec)
            done[jk] = rec

    # Score admission gate
    trial_parsed = sum((done.get(f'synth:{i}') or {}).get('answer') is not None for i in range(len(CHECK_CASES)))
    synth_correct = 0
    for i, case in enumerate(CHECK_CASES):
        ans = (done.get(f'synth:{i}') or {}).get('answer')
        if ans is not None and localization_matches(
            ans['status'], ans['sentences'], case['expected']['status'], case['expected']['sentences']
        ) and ans['two_functions'] == case['expected']['two_functions']:
            synth_correct += 1

    rep_both = [
        ((done.get(f'rep1:{i}') or {}).get('answer'), (done.get(f'rep2:{i}') or {}).get('answer'))
        for i in rep_indices
        if (done.get(f'rep1:{i}') or {}).get('answer') is not None
        and (done.get(f'rep2:{i}') or {}).get('answer') is not None
    ]
    rep_matches = sum(
        localization_matches(a['status'], a['sentences'], b['status'], b['sentences'])
        for a, b in rep_both
    )

    trial_ok = trial_parsed >= JUDGE_ADMISSION_BARS['trial_min']
    synth_rate = Fraction(synth_correct, len(CHECK_CASES))
    synth_ok = synth_rate >= Fraction(JUDGE_ADMISSION_BARS['check_accuracy'])
    rep_rate = Fraction(rep_matches, len(rep_indices)) if rep_indices else Fraction(0)
    rep_ok = len(rep_both) == len(rep_indices) and rep_rate >= Fraction(JUDGE_ADMISSION_BARS['repeat_match'])

    admitted = trial_ok and synth_ok and rep_ok
    failed = [
        name for name, ok in (
            ('trial_below_15_of_16', trial_ok),
            ('synthetic_below_0.85', synth_ok),
            ('repeat_below_0.85', rep_ok),
        ) if not ok
    ]
    admission_doc = {
        'model': model,
        'admitted': admitted,
        'failed_bars': failed,
        'trial_parsed': trial_parsed,
        'trial_total': len(CHECK_CASES),
        'synthetic_correct': synth_correct,
        'synthetic_total': len(CHECK_CASES),
        'synthetic_accuracy': float(synth_rate),
        'repeat_answered_twice': len(rep_both),
        'repeat_matches': rep_matches,
        'repeat_total': len(rep_indices),
        'repeat_match_rate': float(rep_rate),
        'row_spent_usd': round(sum(v for k, v in ledger.spending.items() if k[0] == ROW), 6),
        'key_spent_usd': round(ledger.spent, 6),
    }
    d132.put(at.out / 'judge-admission.json', d132._json_bytes(admission_doc))
    return admission_doc


def read_judge(at: At, *, allow_cloud: bool, model: str = JUDGE_MODEL, transport=None) -> dict:
    """Step 2b: blind Slice A localization by admitted claude-sonnet-5-5."""
    check_judge_model(model)
    if allow_cloud is not True:
        raise _refuse('read-judge requires --allow-cloud')
    verify_freeze(at, allow_step2=True)
    adm_path = at.out / 'judge-admission.json'
    if not adm_path.is_file():
        raise _refuse('run check-judge before read-judge')
    adm = d132._load(adm_path)
    if not adm.get('admitted'):
        raise _refuse('claude-sonnet-5-5 was not admitted; refusing read-judge')

    _, sel, forbidden = _load_frozen_slices(at)
    client, ledger, _ = _make_judge_client(at, sel, allow_cloud=allow_cloud, model=model, transport=transport)
    jpath = _judge_journal(at, 'slice_a')
    done, _, _ = _load_journal(jpath)
    _append_jsonl(jpath, {'type': 'header', 'stage': 'slice_a', 'model': model})

    slice_a = sel['slice_a']
    ran = 0
    for i, it in enumerate(slice_a):
        jk = f'slice_a:{i}'
        if jk in done:
            continue
        prompt = build_judge_prompt(
            it['label'], it['heading'], it['sentences'],
            source=it['source'], doc_id=it['doc'], forbidden_docs=forbidden,
        )
        res = client.ask(phase='slice_a', prompt=prompt, source=it['source'], doc_id=it['doc'])
        ans = parse_hierarchy_reply(res['text'], it['n_sentences'], is_role=(it['task'] == 'roles'))
        rec = {
            'type': 'record', 'job_key': jk, 'stage': 'slice_a', 'idx': i, 'model': model,
            'error': res['error'], 'status': 'ok' if ans is not None else 'unanswered', 'answer': ans,
        }
        _append_jsonl(jpath, rec)
        done[jk] = rec
        ran += 1

    return {
        'stage': 'read-judge',
        'model': model,
        'total': len(slice_a),
        'new': ran,
        'row_spent_usd': round(sum(v for k, v in ledger.spending.items() if k[0] == ROW), 6),
        'key_spent_usd': round(ledger.spent, 6),
    }


# --- Pure scoring, bootstrap & exhaustive D-174 decision rules ----------------------------------------------------

def bootstrap_mean_and_ci(
    docs: list[str],
    sources: list[str],
    values: list[float],
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = SEEDS['bootstrap'],
) -> dict:
    """Whole-document stratified bootstrap 95% CI for a mean (rate or paired delta)."""
    if not values:
        return {'point': None, 'ci_low': None, 'ci_high': None, 'n': 0, 'draws': draws}
    point = float(sum(values) / len(values))
    doc_names = sorted(set(docs))
    doc_idx = {d: i for i, d in enumerate(doc_names)}
    doc_source = {d: s for d, s in zip(docs, sources)}
    per_doc_sum = np.zeros(len(doc_names), dtype=np.float64)
    per_doc_cnt = np.zeros(len(doc_names), dtype=np.float64)
    for d, v in zip(docs, values):
        idx = doc_idx[d]
        per_doc_sum[idx] += float(v)
        per_doc_cnt[idx] += 1.0

    rng = np.random.default_rng(seed)
    weights = np.zeros((draws, len(doc_names)), dtype=np.float64)
    by_src: dict[str, list[int]] = {}
    for i, d in enumerate(doc_names):
        by_src.setdefault(doc_source[d], []).append(i)
    for src in sorted(by_src):
        cols = np.array(by_src[src], dtype=int)
        picks = rng.integers(0, len(cols), size=(draws, len(cols)))
        for row_i in range(draws):
            np.add.at(weights[row_i], cols[picks[row_i]], 1.0)

    num = weights @ per_doc_sum
    den = weights @ per_doc_cnt
    with np.errstate(divide='ignore', invalid='ignore'):
        means = np.where(den > 0, num / den, np.nan)
    finite = means[np.isfinite(means)]
    ci_low = float(np.percentile(finite, 2.5)) if len(finite) else None
    ci_high = float(np.percentile(finite, 97.5)) if len(finite) else None
    return {'point': point, 'ci_low': ci_low, 'ci_high': ci_high, 'n': len(values), 'draws': draws}


def forced_finds_pass(*, rate: float | None, ci_high: float | None) -> bool:
    """Exact unrounded D-174 Slice B safety bar: rate <= 0.15 and upper 95% CI <= 0.25."""
    if rate is None or ci_high is None or not (math.isfinite(rate) and math.isfinite(ci_high)):
        return False
    return rate <= SAFETY_BARS['forced_find_rate_max'] and ci_high <= SAFETY_BARS['forced_find_ci_high_max']


def decide_outcome(
    *,
    local_valid: bool,
    forced_finds_safe: bool,
    judge_admitted: bool,
    judge_main_valid: bool,
    delta_vs_baseline: float | None,
    ci_low_vs_baseline: float | None,
    delta_vs_control: float | None,
    ci_low_vs_control: float | None,
) -> str:
    """Exhaustive 5-way D-174 outcome rule (unrounded comparisons)."""
    if not local_valid:
        return 'not_measured'
    if not forced_finds_safe:
        return 'hierarchy_unsafe_forced_finds'
    if not judge_admitted:
        return 'judge_not_admitted'
    if not judge_main_valid:
        return 'not_measured'
    beats_base = (
        delta_vs_baseline is not None
        and ci_low_vs_baseline is not None
        and delta_vs_baseline >= GAIN_BARS['min_delta']
        and ci_low_vs_baseline > GAIN_BARS['ci_low_strictly_above']
    )
    beats_ctrl = (
        delta_vs_control is not None
        and ci_low_vs_control is not None
        and delta_vs_control >= GAIN_BARS['min_delta']
        and ci_low_vs_control > GAIN_BARS['ci_low_strictly_above']
    )
    return 'hierarchy_helps' if (beats_base and beats_ctrl) else 'no_gain_over_control'


def _merged_local_answers(at: At, reader: str) -> tuple[dict[str, object], bool]:
    main_recs, _, _ = _load_journal(_local_journal(at, 'main', reader))
    rep_recs, rep_heads, rep_foots = _load_journal(_local_journal(at, 'repair', reader))
    if not rep_recs and not rep_heads:
        return {k: r.get('answer') for k, r in main_recs.items()}, False
    mode = next((h.get('repair_mode') for h in rep_heads if h.get('repair_mode')), 'unanswered')
    repaired = bool(rep_recs or any(f.get('repair_complete') for f in rep_foots))
    if mode == 'full_repeat':
        return {k: r.get('answer') for k, r in rep_recs.items()}, repaired
    merged = {k: r.get('answer') for k, r in main_recs.items()}
    for k, r in rep_recs.items():
        if merged.get(k) is None and r.get('answer') is not None:
            merged[k] = r.get('answer')
    return merged, repaired


def score(at: At = PRODUCTION, *, draws: int = BOOTSTRAP_DRAWS) -> dict:
    """Score Step 2a local journals and Step 2b Sonnet judge journals, write results.json."""
    verify_freeze(at, allow_step2=True)
    for reader in MODELS:
        _check_local_journals(at, reader)
        for stage in ('check', 'main'):
            jp = _local_journal(at, stage, reader)
            if not jp.is_file():
                raise _refuse(f'missing required local Step 2a journal: {jp.name}')

    held, sel, _ = _load_frozen_slices(at)
    slice_a, slice_b = sel['slice_a'], sel['slice_b']
    rep_a_idx: list[int] = held['plan']['local_repeat_a_indices']
    rep_b_idx: list[int] = held['plan']['local_repeat_b_indices']

    local_validity: dict[str, dict] = {}
    local_answers: dict[str, dict] = {}
    bar_main = Fraction(LOCAL_VALIDITY_BARS['main_answered'])
    bar_twice = Fraction(LOCAL_VALIDITY_BARS['repeat_answered_twice'])
    bar_match = Fraction(LOCAL_VALIDITY_BARS['repeat_match'])
    bar_check = Fraction(LOCAL_VALIDITY_BARS['check_accuracy'])

    for reader in MODELS:
        ans_map, was_repaired = _merged_local_answers(at, reader)
        local_answers[reader] = ans_map

        # Main answered across control (Slice A) + hierarchy (Slice A + B)
        main_keys = (
            [f'control:first:A:{i}' for i in range(len(slice_a))]
            + [f'hierarchy:first:A:{i}' for i in range(len(slice_a))]
            + [f'hierarchy:first:B:{i}' for i in range(len(slice_b))]
        )
        main_answered = sum(ans_map.get(k) is not None for k in main_keys)
        main_rate = Fraction(main_answered, len(main_keys)) if main_keys else Fraction(0)

        # Repeat answered twice & match
        rep_pairs_spec = (
            [(f'control:first:A:{i}', f'control:repeat:A:{i}', 'control') for i in rep_a_idx]
            + [(f'hierarchy:first:A:{i}', f'hierarchy:repeat:A:{i}', 'hierarchy') for i in rep_a_idx]
            + [(f'hierarchy:first:B:{i}', f'hierarchy:repeat:B:{i}', 'hierarchy') for i in rep_b_idx]
        )
        rep_both = [
            (ans_map.get(k1), ans_map.get(k2), kind)
            for k1, k2, kind in rep_pairs_spec
            if ans_map.get(k1) is not None and ans_map.get(k2) is not None
        ]
        twice_rate = Fraction(len(rep_both), len(rep_pairs_spec)) if rep_pairs_spec else Fraction(0)
        twice_ok = twice_rate >= bar_twice
        rep_matches = 0
        for a1, a2, kind in rep_both:
            if kind == 'control':
                if a1 == a2:
                    rep_matches += 1
            else:
                if localization_matches(a1['status'], a1['sentences'], a2['status'], a2['sentences']):
                    rep_matches += 1
        match_rate = Fraction(rep_matches, len(rep_both)) if (twice_ok and rep_both) else None

        # Synthetic rule-check accuracy
        chk_recs, _, _ = _load_journal(_local_journal(at, 'check', reader))
        chk_correct = 0
        for idx, case in enumerate(CHECK_CASES):
            pred = (chk_recs.get(f'check:{idx}') or {}).get('answer')
            if pred is not None and localization_matches(
                pred['status'], pred['sentences'], case['expected']['status'], case['expected']['sentences']
            ) and pred['two_functions'] == case['expected']['two_functions']:
                chk_correct += 1
        chk_rate = Fraction(chk_correct, len(CHECK_CASES))

        failed = []
        if main_rate < bar_main:
            failed.append('main_answered_below_0.95')
        if not twice_ok:
            failed.append('repeat_answered_twice_below_0.95')
        elif match_rate is None or match_rate < bar_match:
            failed.append('repeat_match_below_0.90')
        if chk_rate < bar_check:
            failed.append('check_accuracy_below_0.85')

        local_validity[reader] = {
            'valid': not failed,
            'failed_bars': failed,
            'main_answered': main_answered,
            'main_total': len(main_keys),
            'main_answered_rate': float(main_rate),
            'repeat_answered_twice': len(rep_both),
            'repeat_total': len(rep_pairs_spec),
            'repeat_answered_twice_rate': float(twice_rate),
            'repeat_matches': rep_matches,
            'repeat_match_rate': float(match_rate) if match_rate is not None else None,
            'check_correct': chk_correct,
            'check_total': len(CHECK_CASES),
            'check_accuracy': float(chk_rate),
            'repaired': was_repaired,
        }

    local_valid = all(local_validity[r]['valid'] for r in MODELS)

    # Slice B forced-finds safety per local reader
    slice_b_report: dict[str, dict] = {}
    for reader in MODELS:
        ans_map = local_answers[reader]
        docs_b, srcs_b, vals_b = [], [], []
        for i, it in enumerate(slice_b):
            ans = ans_map.get(f'hierarchy:first:B:{i}')
            if ans is not None:
                docs_b.append(it['doc'])
                srcs_b.append(it['source'])
                vals_b.append(0.0 if ans['status'] == 'present_not_located' else 1.0)
        boot_b = bootstrap_mean_and_ci(docs_b, srcs_b, vals_b, draws=draws, seed=SEEDS['bootstrap'])
        passes_b = forced_finds_pass(rate=boot_b['point'], ci_high=boot_b['ci_high'])
        slice_b_report[reader] = {
            'n_answered': len(vals_b),
            'forced_finds': int(sum(vals_b)),
            'forced_find_rate': boot_b['point'],
            'ci95': [boot_b['ci_low'], boot_b['ci_high']],
            'passes_safety': passes_b,
        }
    forced_finds_safe = all(slice_b_report[r]['passes_safety'] for r in MODELS)

    # Judge admission & Slice A blind judging
    adm_path = at.out / 'judge-admission.json'
    judge_adm = d132._load(adm_path) if adm_path.is_file() else {'admitted': False, 'missing': True}
    judge_admitted = bool(judge_adm.get('admitted'))

    judge_slice_a_recs, _, _ = _load_journal(_judge_journal(at, 'slice_a'))
    judge_answered_a = sum((judge_slice_a_recs.get(f'slice_a:{i}') or {}).get('answer') is not None for i in range(len(slice_a)))
    judge_main_valid = judge_admitted and len(slice_a) > 0 and Fraction(judge_answered_a, len(slice_a)) >= bar_main

    slice_a_report: dict = {'judge_answered': judge_answered_a, 'slice_a_total': len(slice_a)}
    delta_base = ci_low_base = delta_ctrl = ci_low_ctrl = None

    if judge_main_valid:
        pooled_docs: list[str] = []
        pooled_srcs: list[str] = []
        pooled_base: list[float] = []
        pooled_ctrl: list[float] = []
        pooled_hier: list[float] = []
        per_reader_a: dict[str, dict] = {}

        for reader in MODELS:
            ans_map = local_answers[reader]
            r_docs, r_srcs, r_base, r_ctrl, r_hier = [], [], [], [], []
            for i, it in enumerate(slice_a):
                j_ans = (judge_slice_a_recs.get(f'slice_a:{i}') or {}).get('answer')
                c_ans = ans_map.get(f'control:first:A:{i}')
                h_ans = ans_map.get(f'hierarchy:first:A:{i}')
                if j_ans is None or c_ans is None or h_ans is None:
                    continue
                b_sents = it['baseline_stored'][reader]
                b_status = 'present_not_located' if not b_sents else 'single_sentence'
                c_status = 'present_not_located' if not c_ans else 'single_sentence'

                m_base = 1.0 if localization_matches(b_status, b_sents, j_ans['status'], j_ans['sentences']) else 0.0
                m_ctrl = 1.0 if localization_matches(c_status, c_ans, j_ans['status'], j_ans['sentences']) else 0.0
                m_hier = 1.0 if localization_matches(h_ans['status'], h_ans['sentences'], j_ans['status'], j_ans['sentences']) else 0.0

                r_docs.append(it['doc'])
                r_srcs.append(it['source'])
                r_base.append(m_base)
                r_ctrl.append(m_ctrl)
                r_hier.append(m_hier)

            per_reader_a[reader] = {
                'n_paired': len(r_hier),
                'baseline_match_rate': float(sum(r_base) / len(r_base)) if r_base else None,
                'control_match_rate': float(sum(r_ctrl) / len(r_ctrl)) if r_ctrl else None,
                'hierarchy_match_rate': float(sum(r_hier) / len(r_hier)) if r_hier else None,
                'delta_vs_baseline': bootstrap_mean_and_ci(r_docs, r_srcs, [h - b for h, b in zip(r_hier, r_base)], draws=draws, seed=SEEDS['bootstrap'] + 1),
                'delta_vs_control': bootstrap_mean_and_ci(r_docs, r_srcs, [h - c for h, c in zip(r_hier, r_ctrl)], draws=draws, seed=SEEDS['bootstrap'] + 2),
            }
            pooled_docs.extend(r_docs)
            pooled_srcs.extend(r_srcs)
            pooled_base.extend(r_base)
            pooled_ctrl.extend(r_ctrl)
            pooled_hier.extend(r_hier)

        boot_base = bootstrap_mean_and_ci(pooled_docs, pooled_srcs, [h - b for h, b in zip(pooled_hier, pooled_base)], draws=draws, seed=SEEDS['bootstrap'] + 3)
        boot_ctrl = bootstrap_mean_and_ci(pooled_docs, pooled_srcs, [h - c for h, c in zip(pooled_hier, pooled_ctrl)], draws=draws, seed=SEEDS['bootstrap'] + 4)
        delta_base, ci_low_base = boot_base['point'], boot_base['ci_low']
        delta_ctrl, ci_low_ctrl = boot_ctrl['point'], boot_ctrl['ci_low']
        slice_a_report.update({
            'n_pooled_pairs': len(pooled_hier),
            'baseline_match_rate': float(sum(pooled_base) / len(pooled_base)) if pooled_base else None,
            'control_match_rate': float(sum(pooled_ctrl) / len(pooled_ctrl)) if pooled_ctrl else None,
            'hierarchy_match_rate': float(sum(pooled_hier) / len(pooled_hier)) if pooled_hier else None,
            'delta_vs_baseline': boot_base,
            'delta_vs_control': boot_ctrl,
            'per_reader': per_reader_a,
        })

    outcome = decide_outcome(
        local_valid=local_valid,
        forced_finds_safe=forced_finds_safe,
        judge_admitted=judge_admitted,
        judge_main_valid=judge_main_valid,
        delta_vs_baseline=delta_base,
        ci_low_vs_baseline=ci_low_base,
        delta_vs_control=delta_ctrl,
        ci_low_vs_control=ci_low_ctrl,
    )

    result = {
        'row': ROW,
        'part': 2,
        'decision': 'D-174',
        'basis': 'LLM-built and provisional; two local readers + held-back claude-sonnet-5-5 on public OOD-01 text only; no person judged a sentence or paragraph.',
        'local_models': MODELS,
        'judge_model': JUDGE_MODEL,
        'outcome': outcome,
        'local_valid': local_valid,
        'forced_finds_safe': forced_finds_safe,
        'local_validity': local_validity,
        'slice_b_forced_finds': slice_b_report,
        'judge': judge_adm,
        'slice_a': slice_a_report,
    }
    d132.put(at.out / 'results.json', d132._json_bytes(result))
    return json.loads(json.dumps(result))


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='command', required=True)
    for name in ('freeze', 'verify-freeze', 'check-local', 'read-local', 'repair-local', 'check-judge', 'read-judge', 'score'):
        p = sub.add_parser(name)
        p.add_argument('--output', type=Path, default=PRODUCTION.output)
        p.add_argument('--out', type=Path, default=PRODUCTION.out)
        p.add_argument('--part1-out', type=Path, default=PRODUCTION.part1_out)
        p.add_argument('--moves', type=Path, default=PRODUCTION.moves)
        p.add_argument('--ledger', type=Path, default=PRODUCTION.ledger)
        p.add_argument('--env-file', type=Path, default=PRODUCTION.env_file)
        if name == 'verify-freeze':
            p.add_argument('--allow-step2', action='store_true')
        if name in ('check-local', 'read-local', 'repair-local'):
            p.add_argument('--reader', choices=list(MODELS), required=True)
            p.add_argument('--model', required=True)
        if name in ('check-judge', 'read-judge'):
            p.add_argument('--allow-cloud', action='store_true')
            p.add_argument('--model', default=JUDGE_MODEL)
        if name == 'score':
            p.add_argument('--draws', type=int, default=BOOTSTRAP_DRAWS)

    a = ap.parse_args(argv)
    is_prod = (a.output == PRODUCTION.output and a.part1_out == PRODUCTION.part1_out and a.moves == PRODUCTION.moves)
    at = At(
        output=a.output,
        out=a.out,
        part1_out=a.part1_out,
        moves=a.moves,
        ledger=a.ledger,
        env_file=a.env_file,
        expected_inputs=EXPECTED_INPUTS if is_prod else None,
    )

    if a.command == 'freeze':
        got = freeze(at)
    elif a.command == 'verify-freeze':
        got = verify_freeze(at, allow_step2=a.allow_step2)
    elif a.command == 'check-local':
        got = check_local(at, a.reader, a.model)
    elif a.command == 'read-local':
        got = read_local(at, a.reader, a.model)
    elif a.command == 'repair-local':
        got = repair_local(at, a.reader, a.model)
    elif a.command == 'check-judge':
        got = check_judge(at, allow_cloud=a.allow_cloud, model=a.model)
    elif a.command == 'read-judge':
        got = read_judge(at, allow_cloud=a.allow_cloud, model=a.model)
    elif a.command == 'score':
        got = score(at, draws=a.draws)
    else:
        raise _refuse(f'unknown command {a.command!r}')

    print(json.dumps(got, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
