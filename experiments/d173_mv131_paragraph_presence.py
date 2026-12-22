"""MV-131 Part 1 (D-173): paragraph-presence agreement and base-rate gate on the 16 frozen D-161 labels across public OOD-01 paragraphs.

Caller: its own command line (unwired in product code by design; Part 2 only runs if Part 1 admits >= 1 label)::

    python -m experiments.d173_mv131_paragraph_presence freeze                                           (Step 1, CPU-only)
    python -m experiments.d173_mv131_paragraph_presence verify-freeze [--allow-step2]                    (Step 1/2)
    python -m experiments.d173_mv131_paragraph_presence check  --reader gemma|qwen --task roles|marks --model "$GQ_MODEL"
    python -m experiments.d173_mv131_paragraph_presence read   --reader gemma|qwen --task roles|marks --model "$GQ_MODEL"
    python -m experiments.d173_mv131_paragraph_presence repair --reader gemma|qwen --task roles|marks --model "$GQ_MODEL"
    python -m experiments.d173_mv131_paragraph_presence score                                            (Step 2)

Public OOD-01 text ONLY (``output/public-ood-eval/sections.jsonl`` and ``output/moves/mv134-r313/table-public.jsonl``).
Zero private discovery (24/33 docs) and zero locked ``test_half`` (29 docs) access; refused by document ID before any
prompt is built. LLM-built and provisional: no expert or operator judged a sentence; $0.00 USD cloud spend.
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

import numpy as np

from experiments import d112_v3_scheme as v3
from experiments import d114_atomic_scheme as d114
from experiments import d132_definition_round as d132
from experiments import d135_own_conclusion as d135

REPO = d132.REPO

SECTIONS_REL = 'public-ood-eval/sections.jsonl'
TABLE_PUBLIC_REL = 'moves/mv134-r313/table-public.jsonl'
EXPECTED_INPUTS = {
    'sections.jsonl': '9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc',
    'table-public.jsonl': '665f29fd790b0f57d6f99db3c4a081fbbd0542ee23e7a547e8e09c9344bde2c7',
}

PUBLIC_SOURCES = ('arxiv', 'gutenberg')
INVENTED_SOURCE = 'invented'
TASKS = ('roles', 'marks')

# Exact D-142 card pinning from d132.READERS and d135.CARD
MODELS = {who: f'{d135.CARD[who]}.{name}' for who, name in d132.READERS.items()}

# Exact 16 frozen D-161 labels imported verbatim without rewording
_ARM_M = d132.build_arms()['M']
ROLE_SPECS: list[dict] = list(_ARM_M['roles'])
ROLE_LABELS: tuple[str, ...] = tuple(r['name'] for r in ROLE_SPECS)

_V3_MARKS = {m['name']: m for m in v3.build_v3_scheme()['marks']}
MARK_SPECS: list[dict] = [_V3_MARKS[name] for name in d132.SEVEN_MARKS] + [d135.OWN_CONCLUSION]
MARK_LABELS: tuple[str, ...] = tuple(m['name'] for m in MARK_SPECS)

ALL_LABELS: tuple[str, ...] = ROLE_LABELS + MARK_LABELS
TASK_LABELS: dict[str, tuple[str, ...]] = {'roles': ROLE_LABELS, 'marks': MARK_LABELS}

SEED = dict(repeat=131001, bootstrap=131002)
BOOTSTRAP_DRAWS = d132.DRAWS  # 2,000 whole-document stratified draws
DECODING = dict(temperature=0, max_tokens=1024, attempts=3, timeout_seconds=180.0)

VALIDITY_BARS = dict(
    main_answered='0.95',
    repeat_answered_twice='0.95',
    repeat_match='0.90',
    check_accuracy='0.85',
)
ADMISSION_BARS = dict(
    kappa_para_min=0.60,
    ci_low_min=0.50,
    kappa_para_strictly_above_sent=True,
    mean_yes_rate_min=0.05,
    mean_yes_rate_max=0.85,
)
OUTCOMES = {
    'candidates_for_part2': '>= 1 label passes all D-173 admission criteria on its valid task; those labels advance to Part 2.',
    'no_label_advances': '0 labels pass with both tasks valid; ends MV-131 without building the hierarchy.',
    'not_measured': 'At least one task fails validity after at most one repair and 0 labels pass.',
}

STEP2_ALLOWED_ENTRIES = frozenset({'freeze.json', 'run', 'needs-repair.json', 'results.json'})


class At(NamedTuple):
    """Paths for production or synthetic test stores."""
    output: Path
    out: Path
    moves: Path
    expected_inputs: dict[str, str] | None = EXPECTED_INPUTS


PRODUCTION = At(
    output=d132.MAIN_OUTPUT,
    out=d132.MOVES / 'mv131-r313',
    moves=d132.MOVES,
    expected_inputs=EXPECTED_INPUTS,
)


def _refuse(msg: str) -> SystemExit:
    return SystemExit(f'refused: {msg}')


def check_model(reader: str, model: str) -> None:
    """Enforce D-142 card pinning: refuse any unpinned or mismatched model ID."""
    if reader not in MODELS:
        raise _refuse(f'unknown reader {reader!r}; expected one of {sorted(MODELS)}')
    if model != MODELS[reader]:
        raise _refuse(f'{model!r} is not {MODELS[reader]!r}; reader must stay on its pinned card (D-142)')


# --- Verbatim D-161 prompt formatting & strict JSON parsing -------------------------------------------------------

def _fmt_boundary(b) -> str:
    if isinstance(b, dict):
        return f"vs {b['against']}: {b['rule']}"
    return str(b)


def _fmt_near_miss(e) -> str:
    if isinstance(e, dict):
        why = f" [{e['why_not']}]" if e.get('why_not') else ''
        return f"{e['text']}{why}"
    return str(e)


def _format_role_spec(spec: dict) -> str:
    lines = [
        f"- {spec['name']}: {spec['definition']}",
        f"  Test: {spec['test']}",
    ]
    if spec.get('contrastive_boundaries'):
        lines.append('  Boundaries: ' + ' | '.join(_fmt_boundary(b) for b in spec['contrastive_boundaries']))
    if spec.get('examples'):
        ex_texts = [e['text'] if isinstance(e, dict) else str(e) for e in spec['examples'][:2]]
        lines.append('  Examples: ' + ' / '.join(ex_texts))
    if spec.get('near_misses'):
        nm_texts = [_fmt_near_miss(e) for e in spec['near_misses'][:1]]
        lines.append('  Near-miss (no): ' + ' / '.join(nm_texts))
    return '\n'.join(lines)


def _format_mark_spec(spec: dict) -> str:
    lines = [
        f"- {spec['name']}: {spec['definition']}",
        f"  Test: {spec['test']}",
    ]
    if spec.get('no'):
        lines.append(f"  No: {spec['no']}")
    if spec.get('threshold_calibration'):
        lines.append(f"  Calibration: {spec['threshold_calibration']}")
    if spec.get('yes_line'):
        lines.append(f"  Yes rule: {spec['yes_line']}")
    if spec.get('examples'):
        ex_texts = [e['text'] if isinstance(e, dict) else str(e) for e in spec['examples'][:2]]
        lines.append('  Examples: ' + ' / '.join(ex_texts))
    if spec.get('near_misses'):
        nm_texts = [_fmt_near_miss(e) for e in spec['near_misses'][:1]]
        lines.append('  Near-miss (no): ' + ' / '.join(nm_texts))
    return '\n'.join(lines)


def _task_header(task: str) -> str:
    if task == 'roles':
        rules = '\n\n'.join([
            v3.OWN_WORK_RULE,
            v3.LIMITATION_PRIORITY_RULE,
            v3.BACKGROUND_EXCLUSION_AND_CAUSAL_LINK_RULE,
        ])
        specs = '\n\n'.join(_format_role_spec(s) for s in ROLE_SPECS)
        return (
            'You are reading a single multi-sentence paragraph from a document. For each of the 8 rhetorical '
            'roles below, decide whether AT LEAST ONE sentence in this paragraph performs that role '
            '(true = present in at least one sentence of the paragraph, false = absent from all sentences).\n\n'
            f'{rules}\n\n'
            f'Roles (frozen D-161 wording M):\n\n{specs}'
        )
    if task == 'marks':
        specs = '\n\n'.join(_format_mark_spec(s) for s in MARK_SPECS)
        return (
            'You are reading a single multi-sentence paragraph from a document. For each of the 8 semantic '
            'marks below, decide whether AT LEAST ONE sentence in this paragraph carries that mark '
            '(true = present in at least one sentence of the paragraph, false = absent from all sentences).\n\n'
            f'Marks (frozen D-161 scheme):\n\n{specs}'
        )
    raise _refuse(f'unknown task {task!r}')


def build_prompt(task: str, heading: str, sentences: list[str], source: str) -> str:
    """Build deterministic paragraph-presence prompt. Refuses non-public/non-invented sources."""
    if source not in (*PUBLIC_SOURCES, INVENTED_SOURCE):
        raise _refuse(f'only public or invented text may enter a prompt; got source={source!r}')
    if task not in TASKS:
        raise _refuse(f'unknown task {task!r}')
    if len(sentences) < 2:
        raise _refuse('paragraph must contain at least 2 sentences')
    labels = TASK_LABELS[task]
    numbered = '\n'.join(f'{i}. {" ".join(s.split())}' for i, s in enumerate(sentences, 1))
    heading_clean = ' '.join((heading or '(untitled)').split())
    schema_lines = ',\n'.join(f'  "{name}": true_or_false' for name in labels)
    return (
        f'{_task_header(task)}\n\n'
        f'Section heading: {heading_clean}\n'
        f'Paragraph sentences:\n{numbered}\n\n'
        'Reply with ONLY a single valid JSON object mapping each of the 8 exact label names below to '
        'boolean true or false (no extra keys, no missing keys, no explanations, no null):\n'
        f'{{\n{schema_lines}\n}}'
    )


_FENCE_RE = re.compile(r'^\s*```(?:json)?\s*\n(.*?)\n\s*```\s*$', re.DOTALL | re.IGNORECASE)


def parse_reply(text: str | None, task: str) -> dict[str, bool] | None:
    """Strictly parse a JSON object mapping the 8 exact task labels to Python bools, or return None."""
    if not text or task not in TASKS:
        return None
    raw = text.strip()
    m = _FENCE_RE.fullmatch(raw)
    if m:
        raw = m.group(1).strip()
    try:
        obj = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    labels = TASK_LABELS[task]
    if set(obj.keys()) != set(labels):
        return None
    if not all(type(obj[k]) is bool for k in labels):
        return None
    return {k: obj[k] for k in labels}


# --- Synthetic rule-check suite (>= 16 invented multi-sentence paragraphs per task, zero corpus text) -------------

def _role_truth(*present: str) -> dict[str, bool]:
    s = set(present)
    if not s.issubset(ROLE_LABELS):
        raise ValueError(f'unknown roles: {s - set(ROLE_LABELS)}')
    return {k: (k in s) for k in ROLE_LABELS}


def _mark_truth(*present: str) -> dict[str, bool]:
    s = set(present)
    if not s.issubset(MARK_LABELS):
        raise ValueError(f'unknown marks: {s - set(MARK_LABELS)}')
    return {k: (k in s) for k in MARK_LABELS}


CHECK_CASES: dict[str, list[dict]] = {
    'roles': [
        {
            'id': 'rc-roles-01',
            'heading': 'Recommendations',
            'sentences': [
                'Operators should replace rubber gaskets every six months to prevent pressure leaks.',
                'We recommend installing a secondary relief valve on every high-pressure manifold.',
            ],
            'expected': _role_truth('propose_or_recommend'),
        },
        {
            'id': 'rc-roles-02',
            'heading': 'Threats to Validity',
            'sentences': [
                'Our sensor log covers only winter months and lacks summer temperature peaks.',
                'A second limitation is that three gauges were uncalibrated during the first week.',
            ],
            'expected': _role_truth('state_limitation_or_caveat'),
        },
        {
            'id': 'rc-roles-03',
            'heading': 'Comparison of Solvers',
            'sentences': [
                'Unlike the greedy scheduler, the dynamic planner reduces peak queue delay by half.',
                'In contrast to the legacy pump, the brushless unit runs quietly under full load.',
            ],
            'expected': _role_truth('compare_or_contrast'),
        },
        {
            'id': 'rc-roles-04',
            'heading': 'Terminology',
            'sentences': [
                'We define thermal drift as the shift in zero-point voltage per degree Celsius.',
                'Under this taxonomy, valves fall into two classes: spring-loaded and pilot-operated.',
            ],
            'expected': _role_truth('define_or_classify'),
        },
        {
            'id': 'rc-roles-05',
            'heading': 'Experimental Procedure',
            'sentences': [
                'We rinsed each ceramic plate in distilled water and dried it at 80 degrees for two hours.',
                'Next, we sampled forty random tiles from each kiln batch and weighed them on a microbalance.',
            ],
            'expected': _role_truth('describe_method_or_procedure'),
        },
        {
            'id': 'rc-roles-06',
            'heading': 'Measured Results',
            'sentences': [
                'In our test rig, average throughput reached 412 packets per second across all trials.',
                'We observed zero frame drops during the twelve-hour endurance run.',
            ],
            'expected': _role_truth('report_finding_or_observation'),
        },
        {
            'id': 'rc-roles-07',
            'heading': 'Physical Mechanism',
            'sentences': [
                'Salt crystallization expands inside the pore network, which fractures the sandstone surface.',
                'Because trapped moisture freezes rapidly at night, internal stress rises until the mortar spalls.',
            ],
            'expected': _role_truth('explain_mechanism_or_cause'),
        },
        {
            'id': 'rc-roles-08',
            'heading': 'Historical Background',
            'sentences': [
                'Since the nineteenth century, coastal lighthouses have relied on Fresnel lenses to focus beams.',
                'Prior maritime regulations required every harbour beacon to remain visible at twelve nautical miles.',
            ],
            'expected': _role_truth('provide_background_or_context'),
        },
        {
            'id': 'rc-roles-09',
            'heading': 'Method and Findings',
            'sentences': [
                'We filtered the audio recordings with a 200 Hz high-pass filter before computing pitch tracks.',
                'Across the 50 speakers we recorded, mean pitch variance dropped by 18 percent after filtering.',
            ],
            'expected': _role_truth('describe_method_or_procedure', 'report_finding_or_observation'),
        },
        {
            'id': 'rc-roles-10',
            'heading': 'Findings and Caveat',
            'sentences': [
                'Our field survey counted 142 nesting pairs along the northern marsh.',
                'However, dense fog prevented us from inspecting the eastern reed beds, so this count is incomplete.',
            ],
            'expected': _role_truth('report_finding_or_observation', 'state_limitation_or_caveat'),
        },
        {
            'id': 'rc-roles-11',
            'heading': 'Mechanism and Recommendation',
            'sentences': [
                'Excessive clutch slip overheats the friction plates and warps the steel carrier.',
                'Maintenance teams should therefore adjust cable tension after every 500 operating hours.',
            ],
            'expected': _role_truth('explain_mechanism_or_cause', 'propose_or_recommend'),
        },
        {
            'id': 'rc-roles-12',
            'heading': 'Background and Definition',
            'sentences': [
                'Earlier forestry manuals treated soil compaction as a minor byproduct of timber hauling.',
                'Here, bulk density is defined as the dry mass of soil per unit of undisturbed volume.',
            ],
            'expected': _role_truth('provide_background_or_context', 'define_or_classify'),
        },
        {
            'id': 'rc-roles-13',
            'heading': 'Comparison and Caveat',
            'sentences': [
                'The braided copper strap dissipated heat faster than the solid aluminum bar in every cycle.',
                'Nevertheless, our bench fixture tested only short five-minute bursts and cannot speak to long-term fatigue.',
            ],
            'expected': _role_truth('compare_or_contrast', 'state_limitation_or_caveat'),
        },
        {
            'id': 'rc-roles-14',
            'heading': 'Definition and Method',
            'sentences': [
                'A cold start is defined as any engine ignition occurring after at least eight hours at ambient air.',
                'We logged exhaust temperature every two seconds for the first ten minutes of each cold start.',
            ],
            'expected': _role_truth('define_or_classify', 'describe_method_or_procedure'),
        },
        {
            'id': 'rc-roles-15',
            'heading': 'Background and Comparison',
            'sentences': [
                'Traditional brick kilns in the valley have operated with wood fuel for over two centuries.',
                'Compared with wood-fired kilns, modern gas tunnels maintain far tighter temperature uniformity.',
            ],
            'expected': _role_truth('provide_background_or_context', 'compare_or_contrast'),
        },
        {
            'id': 'rc-roles-16',
            'heading': 'Findings, Mechanism, and Advice',
            'sentences': [
                'Our audit recorded a 34 percent drop in battery capacity after ninety fast-charge cycles.',
                'This decline occurs because lithium plating permanently removes active ions from the electrolyte.',
                'Fleet managers should limit routine daily charging to 80 percent state of charge.',
            ],
            'expected': _role_truth('report_finding_or_observation', 'explain_mechanism_or_cause', 'propose_or_recommend'),
        },
    ],
    'marks': [
        {
            'id': 'rc-marks-01',
            'heading': 'Uncertain Outlook',
            'sentences': [
                'The coastal aquifer may recover slowly if rainfall remains below average.',
                'This seasonal shift could possibly alter groundwater salinity near the estuary.',
            ],
            'expected': _mark_truth('hedged'),
        },
        {
            'id': 'rc-marks-02',
            'heading': 'Prior Literature',
            'sentences': [
                'According to Lindholm (1994), timber bridges in the north lasted longer when tarred annually.',
                'A similar inventory was compiled by Alvarez and Chen [12] for alpine viaducts.',
            ],
            'expected': _mark_truth('cites_source'),
        },
        {
            'id': 'rc-marks-03',
            'heading': 'Measurements',
            'sentences': [
                'The test chamber held 48 bronze specimens at 120 degrees Celsius.',
                'Each specimen weighed 14.5 grams before the salt-spray cycle began.',
            ],
            'expected': _mark_truth('quantified'),
        },
        {
            'id': 'rc-marks-04',
            'heading': 'Assessment',
            'sentences': [
                'The manual indexing workflow is cumbersome and poorly suited to daily updates.',
                'A clear, reliable layout is essential for operators working under time pressure.',
            ],
            'expected': _mark_truth('evaluative'),
        },
        {
            'id': 'rc-marks-05',
            'heading': 'Contrast',
            'sentences': [
                'Unlike the woven linen filter, the sintered glass disc resists alkaline solvents.',
                'The winter schedule differs sharply from the summer timetable in both frequency and route.',
            ],
            'expected': _mark_truth('comparative_or_contrastive'),
        },
        {
            'id': 'rc-marks-06',
            'heading': 'Causation',
            'sentences': [
                'The intake pipe froze because the insulation sleeve tore during the storm.',
                'As a result of the blockage, downstream pressure fell until the safety switch tripped.',
            ],
            'expected': _mark_truth('causal_or_explanatory'),
        },
        {
            'id': 'rc-marks-07',
            'heading': 'Roadmap',
            'sentences': [
                'Section 3 describes the calibration bench and its wiring layout.',
                'Table 2 lists the full set of nozzle dimensions discussed in the next section.',
            ],
            'expected': _mark_truth('signposting_or_metadiscourse'),
        },
        {
            'id': 'rc-marks-08',
            'heading': 'Conclusion',
            'sentences': [
                'Taken together, these patterns indicate that the harbor breakwater requires structural redesign.',
                'We therefore conclude that piecemeal patching cannot restore long-term stability.',
            ],
            'expected': _mark_truth('states_own_conclusion'),
        },
        {
            'id': 'rc-marks-09',
            'heading': 'Plain Narrative',
            'sentences': [
                'The workshop opens at dawn and closes before dusk.',
                'Apprentices sweep the timber floor and stack the finished oars along the wall.',
            ],
            'expected': _mark_truth(),
        },
        {
            'id': 'rc-marks-10',
            'heading': 'Cited Quantities',
            'sentences': [
                'Kowalski (2008) reported a mean bridge span of 34 meters across the district.',
                'In the same survey [4], 19 of the 25 arches were built of local granite.',
            ],
            'expected': _mark_truth('cites_source', 'quantified'),
        },
        {
            'id': 'rc-marks-11',
            'heading': 'Hedged Cause',
            'sentences': [
                'Fine silt may clog the intake screen because spring runoff carries loose clay from the hills.',
                'This buildup might gradually reduce turbine efficiency.',
            ],
            'expected': _mark_truth('hedged', 'causal_or_explanatory'),
        },
        {
            'id': 'rc-marks-12',
            'heading': 'Evaluative Comparison',
            'sentences': [
                'The titanium housing is far more durable than the cast-iron shell.',
                'Whereas the old latch was fragile, the redesigned clasp is robust and dependable.',
            ],
            'expected': _mark_truth('evaluative', 'comparative_or_contrastive'),
        },
        {
            'id': 'rc-marks-13',
            'heading': 'Signposting and Quantity',
            'sentences': [
                'Figure 4 plots the 300 voltage readings recorded during the morning shift.',
                'Appendix B provides the 12 raw calibration curves.',
            ],
            'expected': _mark_truth('signposting_or_metadiscourse', 'quantified'),
        },
        {
            'id': 'rc-marks-14',
            'heading': 'Evaluative Conclusion',
            'sentences': [
                'These results demonstrate that the current routing policy is inadequate for peak demand.',
                'Overall, our findings show that a decentralized schedule is the superior architecture.',
            ],
            'expected': _mark_truth('evaluative', 'states_own_conclusion'),
        },
        {
            'id': 'rc-marks-15',
            'heading': 'Comparative Quantity',
            'sentences': [
                'The north kiln consumed 220 kilograms of coal, whereas the south kiln burned 310 kilograms.',
                'Cooling took 6 hours in the north unit compared with 9 hours in the south unit.',
            ],
            'expected': _mark_truth('quantified', 'comparative_or_contrastive'),
        },
        {
            'id': 'rc-marks-16',
            'heading': 'Causal Conclusion with Citation',
            'sentences': [
                'Because the valve seal hardens below freezing, overnight leakage rises sharply (Mori, 2011).',
                'We conclude that cold-weather seal failure explains the recurring winter pressure loss.',
            ],
            'expected': _mark_truth('causal_or_explanatory', 'cites_source', 'states_own_conclusion'),
        },
    ],
}


# --- Privacy isolation & population selection ---------------------------------------------------------------------

def check_isolation(moves_dir: Path, doc_ids: set[str]) -> dict:
    """Verify 0 doc-ID overlap with locked test_half (29 docs), private discovery (33 docs), and MV-33 (7 docs)."""
    # First run MV-122's standard test_half + mv33 guard via d132
    base = d132.check_isolation(moves_dir, doc_ids)
    mv40_freeze = d132._load(Path(moves_dir) / 'mv40-r313' / 'freeze.json')
    disc_docs = {s['section'][0] for s in mv40_freeze['discovery']['order']}
    test_docs = {s['section'][0] for s in mv40_freeze['test']['order']}
    disc_overlap = doc_ids & disc_docs
    test_overlap = doc_ids & test_docs
    if disc_overlap:
        raise _refuse(f'private discovery doc-ID overlap detected ({len(disc_overlap)} doc(s))')
    if test_overlap:
        raise _refuse(f'locked test_half doc-ID overlap detected ({len(test_overlap)} doc(s))')
    return {
        **base,
        'discovery_docs_checked': len(disc_docs),
        'discovery_docs_overlap': 0,
    }


def select_paragraphs(at: At) -> tuple[list[dict], dict[tuple[str, str, int], dict]]:
    """Select all multi-sentence (>= 2) public OOD-01 paragraphs 100% covered by table-public.jsonl."""
    sec_path = at.output / SECTIONS_REL
    tab_path = at.output / TABLE_PUBLIC_REL
    if not sec_path.is_file() or not tab_path.is_file():
        raise _refuse('required public input file is missing')

    table_rows = d132.load_rows(tab_path)
    table_by_key: dict[tuple[str, str, int], dict] = {}
    table_docs: set[str] = set()
    for r in table_rows:
        if r.get('source') not in PUBLIC_SOURCES:
            raise _refuse(f'non-public row in table-public.jsonl: source={r.get("source")!r}')
        key = (str(r['doc']), str(r['section']), int(r['sentence']))
        if key in table_by_key:
            raise _refuse(f'duplicate sentence key in table-public.jsonl: {key}')
        table_by_key[key] = r
        table_docs.add(str(r['doc']))

    sections = d132.load_rows(sec_path)
    sec_docs: set[str] = set()
    paragraphs: list[dict] = []
    for s in sorted(sections, key=lambda x: (str(x['doc']), str(x['section']))):
        if s.get('source') not in PUBLIC_SOURCES:
            raise _refuse(f'non-public section in sections.jsonl: source={s.get("source")!r}')
        doc_s, sec_s = str(s['doc']), str(s['section'])
        sec_docs.add(doc_s)
        sent_cursor = 0
        for p_idx, p in enumerate(s['paragraphs']):
            frames = list(p['frame'])
            n = len(frames)
            keys = [(doc_s, sec_s, sent_cursor + j) for j in range(n)]
            if n >= 2 and all(k in table_by_key for k in keys):
                paragraphs.append({
                    'paragraph_id': f'{doc_s}::{sec_s}::p{p_idx}',
                    'doc': doc_s,
                    'section': sec_s,
                    'paragraph': p_idx,
                    'heading': s.get('heading') or '',
                    'source': s['source'],
                    'sentence_indices': [sent_cursor + j for j in range(n)],
                    'sentences': frames,
                    'length_stratum': '2-3' if n <= 3 else '4+',
                })
            sent_cursor += n

    # Verify isolation against all private discovery + test_half + mv33 doc IDs
    check_isolation(at.moves, table_docs | sec_docs)
    return paragraphs, table_by_key


def select_repeat_indices(paragraphs: list[dict]) -> list[int]:
    """Deterministic 10% repeat slice (ceil(0.10 * N)), stratified across (source, length_stratum)."""
    n = len(paragraphs)
    if n == 0:
        return []
    target = math.ceil(n * 0.10)
    rng = np.random.default_rng(SEED['repeat'])
    by_stratum: dict[tuple[str, str], list[int]] = {}
    for idx, p in enumerate(paragraphs):
        by_stratum.setdefault((p['source'], p['length_stratum']), []).append(idx)

    # Proportional allocation with largest-remainder rounding
    strata = sorted(by_stratum)
    quotas = {k: len(by_stratum[k]) * target / n for k in strata}
    counts = {k: int(math.floor(quotas[k])) for k in strata}
    rem = target - sum(counts.values())
    order = sorted(strata, key=lambda k: (-(quotas[k] - counts[k]), k))
    for k in order[:rem]:
        counts[k] += 1

    picked: list[int] = []
    for k in strata:
        pool = by_stratum[k]
        perm = rng.permutation(len(pool))[:counts[k]]
        picked.extend(pool[int(i)] for i in perm)
    return sorted(picked)


# --- Hashing, freeze & verify-freeze ------------------------------------------------------------------------------

_EXTRA_CODE_MODULES = (
    'experiments/card_rule.py',
    'experiments/d112_v3_scheme.py',
    'experiments/d114_atomic_scheme.py',
    'experiments/moves_inventory.py',
    'experiments/zone_reader_local.py',
    'experiments/d173_mv131_paragraph_presence.py',
)


def code_hashes() -> dict[str, str]:
    """SHA-256 of every imported experiment module that runs in Step 2."""
    out = dict(d135.code_hashes())
    for rel in _EXTRA_CODE_MODULES:
        p = REPO / rel
        out[rel] = d132._sha(p.read_bytes())
    return dict(sorted(out.items()))


def prompt_hashes() -> dict[str, str]:
    """SHA-256 of deterministic prompt templates on a fixed invented paragraph + check suites."""
    sample_sents = ['Alpha measures the first quantity.', 'Beta explains why it occurs.']
    return {
        'roles_template': d132._sha(build_prompt('roles', 'Sample Heading', sample_sents, INVENTED_SOURCE).encode('utf-8')),
        'marks_template': d132._sha(build_prompt('marks', 'Sample Heading', sample_sents, INVENTED_SOURCE).encode('utf-8')),
        'check_cases_roles': d132._sha(d132._json_bytes(CHECK_CASES['roles'])),
        'check_cases_marks': d132._sha(d132._json_bytes(CHECK_CASES['marks'])),
    }


def _input_hashes(at: At) -> dict[str, str]:
    sec_path = at.output / SECTIONS_REL
    tab_path = at.output / TABLE_PUBLIC_REL
    if not sec_path.is_file() or not tab_path.is_file():
        raise _refuse('required public input file is missing')
    got = {
        'sections.jsonl': d132._sha(sec_path.read_bytes()),
        'table-public.jsonl': d132._sha(tab_path.read_bytes()),
    }
    if at.expected_inputs is not None:
        for name, want in at.expected_inputs.items():
            if got.get(name) != want:
                raise _refuse(f'input {name} sha256 {got.get(name)} != expected {want}')
    return got


def _assert_no_corpus_leakage(paragraphs: list[dict]) -> None:
    """Refuse if any >= 4-word corpus sentence appears inside prompt headers or synthetic check cases."""
    invented_blob = ' ' + d132.text_key('\n'.join([
        _task_header('roles'),
        _task_header('marks'),
        *(s for task in TASKS for c in CHECK_CASES[task] for s in c['sentences']),
    ])) + ' '
    for p in paragraphs:
        for s in p['sentences']:
            k = d132.text_key(s)
            if len(k.split()) >= 4 and f' {k} ' in invented_blob:
                raise _refuse('corpus sentence leakage detected in prompt or synthetic check suite')


def _build_freeze_payload(at: At) -> dict:
    inputs = _input_hashes(at)
    paragraphs, _ = select_paragraphs(at)
    _assert_no_corpus_leakage(paragraphs)
    doc_ids = {p['doc'] for p in paragraphs}
    isolation = check_isolation(at.moves, doc_ids)
    repeat_indices = select_repeat_indices(paragraphs)

    by_source = Counter(p['source'] for p in paragraphs)
    by_stratum = Counter(p['length_stratum'] for p in paragraphs)
    population = {
        'documents': len(doc_ids),
        'paragraphs': len(paragraphs),
        'sentences': sum(len(p['sentences']) for p in paragraphs),
        'repeat_paragraphs': len(repeat_indices),
        'by_source': {s: by_source[s] for s in PUBLIC_SOURCES},
        'by_length_stratum': {'2-3': by_stratum['2-3'], '4+': by_stratum['4+']},
    }
    plan = [
        {
            'idx': idx,
            'paragraph_id': p['paragraph_id'],
            'doc': p['doc'],
            'section': p['section'],
            'paragraph': p['paragraph'],
            'source': p['source'],
            'sentence_indices': p['sentence_indices'],
            'length_stratum': p['length_stratum'],
        }
        for idx, p in enumerate(paragraphs)
    ]
    return {
        'status': 'frozen',
        'row': 'MV-131',
        'part': 1,
        'decision': 'D-173',
        'provisional': True,
        'not_a_gate_pass': True,
        'basis': 'LLM-built and provisional; two local readers on public OOD-01 text; no person judged a sentence.',
        'cloud_spend_usd': 0.0,
        'requests_sent': 0,
        'gpu_used': False,
        'models': MODELS,
        'tasks': list(TASKS),
        'labels': {'roles': list(ROLE_LABELS), 'marks': list(MARK_LABELS)},
        'seeds': SEED,
        'bootstrap_draws': BOOTSTRAP_DRAWS,
        'decoding': DECODING,
        'validity_bars': VALIDITY_BARS,
        'admission_bars': ADMISSION_BARS,
        'outcomes': OUTCOMES,
        'isolation': isolation,
        'population': population,
        'inputs_sha256': inputs,
        'prompt_sha256': prompt_hashes(),
        'code_sha256': code_hashes(),
        'plan_sha256': d132._sha(d132._json_bytes(plan)),
        'repeat_indices': repeat_indices,
        'repeat_paragraph_ids': [paragraphs[i]['paragraph_id'] for i in repeat_indices],
        'paragraph_plan': plan,
        'check_cases': CHECK_CASES,
    }


def freeze(at: At = PRODUCTION) -> dict:
    """Write private output/moves/mv131-r313/freeze.json cleanly (CPU-only, zero LLM calls)."""
    if at.out.exists():
        existing = sorted(p.name for p in at.out.iterdir())
        if existing:
            raise _refuse(f'{at.out} already exists and is non-empty: {existing}')
    payload = _build_freeze_payload(at)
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
        'inputs_sha256': payload['inputs_sha256'],
        'prompt_sha256': payload['prompt_sha256'],
        'code_files': len(payload['code_sha256']),
        'repeat_indices': payload['repeat_indices'],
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
    fresh = json.loads(json.dumps(_build_freeze_payload(at)))
    pinned_keys = (
        'models', 'tasks', 'labels', 'seeds', 'bootstrap_draws', 'decoding',
        'validity_bars', 'admission_bars', 'population', 'inputs_sha256',
        'prompt_sha256', 'code_sha256', 'plan_sha256', 'repeat_indices',
        'repeat_paragraph_ids', 'check_cases',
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


# --- Step 2: journals, check, read, repair ------------------------------------------------------------------------

def _journal_path(at: At, stage: str, task: str, reader: str) -> Path:
    return at.out / 'run' / f'{stage}-{task}-{reader}.jsonl'


def _load_journal(path: Path) -> tuple[dict[str, dict], list[dict], list[dict]]:
    """Return (records_by_job_key, headers, footers)."""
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


def _check_reader_journals(at: At, reader: str) -> None:
    run_dir = at.out / 'run'
    if not run_dir.is_dir():
        return
    want = MODELS[reader]
    for p in sorted(run_dir.glob(f'*-{reader}.jsonl')):
        recs, heads, foots = _load_journal(p)
        models_seen = {r.get('model') for r in (*recs.values(), *heads, *foots) if r.get('model') is not None}
        if models_seen - {want}:
            raise _refuse(f'{p.name} records model(s) {sorted(models_seen)} != {want!r} (D-142)')


def _ask_one(client, model: str, prompt: str, task: str, *, pause: float = 0.0) -> tuple[dict[str, bool] | None, int, float]:
    """Query local reader up to DECODING['attempts'] times; return (parsed_answer_or_None, attempts_used, total_seconds)."""
    total_sec = 0.0
    for attempt in range(1, DECODING['attempts'] + 1):
        reply = client.chat(
            model, prompt,
            max_tokens=DECODING['max_tokens'],
            timeout=DECODING['timeout_seconds'],
        )
        total_sec += float(reply.get('seconds') or 0.0)
        parsed = parse_reply(reply.get('text'), task)
        if parsed is not None:
            return parsed, attempt, total_sec
        if pause > 0 and attempt < DECODING['attempts']:
            time.sleep(pause)
    return None, DECODING['attempts'], total_sec


def _open_step2(at: At, reader: str, task: str, model: str) -> str:
    if task not in TASKS:
        raise _refuse(f'unknown task {task!r}')
    check_model(reader, model)
    verify_freeze(at, allow_step2=True)
    _check_reader_journals(at, reader)
    lease = d114._active_lease_id()
    if not lease:
        raise _refuse('an active gq lease is required for Step 2')
    return lease


def _append_jsonl(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(obj, ensure_ascii=False) + '\n')


def check(at: At, reader: str, task: str, model: str, *, client=None, pause: float = 1.0) -> dict:
    """Step 2: run synthetic rule-check suite for (reader, task)."""
    lease = _open_step2(at, reader, task, model)
    client = client or d114.LocalClient()
    jpath = _journal_path(at, 'check', task, reader)
    done, _, _ = _load_journal(jpath)
    _append_jsonl(jpath, {'type': 'header', 'reader': reader, 'task': task, 'stage': 'check', 'model': model, 'lease_id': lease})
    cases = CHECK_CASES[task]
    ran = 0
    for idx, case in enumerate(cases):
        job_key = f'check:{idx}'
        if job_key in done:
            continue
        prompt = build_prompt(task, case['heading'], case['sentences'], INVENTED_SOURCE)
        ans, attempts, secs = _ask_one(client, model, prompt, task, pause=pause)
        rec = {
            'type': 'record', 'job_key': job_key, 'stage': 'check', 'idx': idx,
            'task': task, 'reader': reader, 'model': model, 'attempts': attempts,
            'seconds': round(secs, 3), 'status': 'ok' if ans is not None else 'unanswered', 'answer': ans,
        }
        _append_jsonl(jpath, rec)
        done[job_key] = rec
        ran += 1
    return {'stage': 'check', 'reader': reader, 'task': task, 'model': model, 'total': len(cases), 'new': ran}


def read(at: At, reader: str, task: str, model: str, *, client=None, pause: float = 1.0) -> dict:
    """Step 2: read all main paragraphs + 10% repeat slice for (reader, task). Resumable."""
    lease = _open_step2(at, reader, task, model)
    client = client or d114.LocalClient()
    paragraphs, _ = select_paragraphs(at)
    held = d132._load(at.out / 'freeze.json')
    repeat_indices: list[int] = held['repeat_indices']
    jpath = _journal_path(at, 'main', task, reader)
    done, _, _ = _load_journal(jpath)
    _append_jsonl(jpath, {'type': 'header', 'reader': reader, 'task': task, 'stage': 'main', 'model': model, 'lease_id': lease})

    jobs = [('first', idx) for idx in range(len(paragraphs))] + [('repeat', idx) for idx in repeat_indices]
    ran = 0
    for stage, idx in jobs:
        job_key = f'{stage}:{idx}'
        if job_key in done:
            continue
        p = paragraphs[idx]
        prompt = build_prompt(task, p['heading'], p['sentences'], p['source'])
        ans, attempts, secs = _ask_one(client, model, prompt, task, pause=pause)
        rec = {
            'type': 'record', 'job_key': job_key, 'stage': stage, 'idx': idx,
            'task': task, 'reader': reader, 'model': model, 'attempts': attempts,
            'seconds': round(secs, 3), 'status': 'ok' if ans is not None else 'unanswered', 'answer': ans,
        }
        _append_jsonl(jpath, rec)
        done[job_key] = rec
        ran += 1
    return {'stage': 'main', 'reader': reader, 'task': task, 'model': model, 'total': len(jobs), 'new': ran}


def repair(at: At, reader: str, task: str, model: str, *, client=None, pause: float = 1.0) -> dict:
    """Step 2: at most one repair pass for unanswered/malformed items (or full repeat pass on low repeat match)."""
    if task not in TASKS:
        raise _refuse(f'unknown task {task!r}')
    check_model(reader, model)
    verify_freeze(at, allow_step2=True)
    _check_reader_journals(at, reader)

    rep_path = _journal_path(at, 'repair', task, reader)
    rep_done, _, rep_footers = _load_journal(rep_path)
    if any(f.get('repair_complete') for f in rep_footers):
        raise _refuse(f'{reader}/{task} has already completed its one repair pass (D-140)')

    main_path = _journal_path(at, 'main', task, reader)
    main_done, _, _ = _load_journal(main_path)
    if not main_done:
        raise _refuse(f'run read for {reader}/{task} before repair')

    lease = d114._active_lease_id()
    if not lease:
        raise _refuse('an active gq lease is required for Step 2')

    paragraphs, _ = select_paragraphs(at)
    held = d132._load(at.out / 'freeze.json')
    repeat_indices: list[int] = held['repeat_indices']
    all_keys = [f'first:{i}' for i in range(len(paragraphs))] + [f'repeat:{i}' for i in repeat_indices]

    missing_keys = [k for k in all_keys if (main_done.get(k) or {}).get('answer') is None]
    if missing_keys:
        repair_mode = 'unanswered'
        target_keys = missing_keys
    else:
        repair_mode = 'full_repeat'
        target_keys = all_keys

    client = client or d114.LocalClient()
    _append_jsonl(rep_path, {
        'type': 'header', 'reader': reader, 'task': task, 'stage': 'repair',
        'repair_mode': repair_mode, 'model': model, 'lease_id': lease,
    })
    ran = 0
    for job_key in target_keys:
        if job_key in rep_done:
            continue
        stage, idx_s = job_key.split(':')
        idx = int(idx_s)
        p = paragraphs[idx]
        prompt = build_prompt(task, p['heading'], p['sentences'], p['source'])
        ans, attempts, secs = _ask_one(client, model, prompt, task, pause=pause)
        rec = {
            'type': 'record', 'job_key': job_key, 'stage': stage, 'idx': idx,
            'task': task, 'reader': reader, 'model': model, 'attempts': attempts,
            'seconds': round(secs, 3), 'status': 'ok' if ans is not None else 'unanswered', 'answer': ans,
        }
        _append_jsonl(rep_path, rec)
        rep_done[job_key] = rec
        ran += 1
    _append_jsonl(rep_path, {'type': 'footer', 'repair_complete': True, 'repair_mode': repair_mode, 'model': model})
    return {'stage': 'repair', 'repair_mode': repair_mode, 'reader': reader, 'task': task, 'model': model, 'repaired': ran}


# --- Pure scoring, validity, kappa, bootstrap & D-173 admission rule ----------------------------------------------

def binary_kappa(a: list[bool], b: list[bool]) -> float | None:
    """Exact binary Cohen's kappa over paired booleans; None if undefined (n==0 or zero chance denominator)."""
    if len(a) != len(b) or not a:
        return None
    n = len(a)
    both = sum(x and y for x, y in zip(a, b))
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(not x and y for x, y in zip(a, b))
    neither = n - both - only_a - only_b
    chance = (both + only_a) * (both + only_b) + (only_b + neither) * (only_a + neither)
    denom = n * n - chance
    if denom == 0:
        return None
    return float(Fraction((both + neither) * n - chance, denom))


def bootstrap_binary_kappa(
    docs: list[str],
    sources: list[str],
    a: list[bool],
    b: list[bool],
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = SEED['bootstrap'],
) -> dict:
    """Whole-document stratified bootstrap 95% CI for binary Cohen's kappa."""
    point = binary_kappa(a, b)
    if not a:
        return {'kappa': None, 'ci_low': None, 'ci_high': None, 'draws': draws, 'draws_without_kappa': draws}

    # Build per-document 2x2 counts [both, only_a, only_b, neither]
    doc_names = sorted(set(docs))
    doc_idx = {d: i for i, d in enumerate(doc_names)}
    doc_source = {}
    for d, s in zip(docs, sources):
        doc_source[d] = s
    per_doc = np.zeros((len(doc_names), 4), dtype=np.float64)
    for d, x, y in zip(docs, a, b):
        col = 0 if (x and y) else 1 if (x and not y) else 2 if (not x and y) else 3
        per_doc[doc_idx[d], col] += 1.0

    # Stratified whole-document weights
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

    totals = weights @ per_doc  # (draws, 4)
    both = totals[:, 0]
    only_a = totals[:, 1]
    only_b = totals[:, 2]
    neither = totals[:, 3]
    n = totals.sum(axis=1)
    chance = (both + only_a) * (both + only_b) + (only_b + neither) * (only_a + neither)
    denom = n * n - chance
    with np.errstate(divide='ignore', invalid='ignore'):
        ks = np.where(denom > 0, ((both + neither) * n - chance) / denom, np.nan)
    finite = ks[np.isfinite(ks)]
    without = int(draws - len(finite))
    if len(finite) == 0:
        ci_low, ci_high = None, None
    else:
        ci_low = float(np.percentile(finite, 2.5))
        ci_high = float(np.percentile(finite, 97.5))
    return {
        'kappa': point,
        'ci_low': ci_low,
        'ci_high': ci_high,
        'draws': draws,
        'draws_without_kappa': without,
    }


def compute_reader_validity(
    *,
    n_main: int,
    main_answered: int,
    n_repeat: int,
    repeat_answered_twice: int,
    repeat_label_matches: int,
    repeat_label_total: int,
    check_correct: int,
    check_total: int,
) -> dict:
    """Apply exact D-140 / D-143 / D-173 validity bars using exact Fractions."""
    bar_main = Fraction(VALIDITY_BARS['main_answered'])
    bar_twice = Fraction(VALIDITY_BARS['repeat_answered_twice'])
    bar_match = Fraction(VALIDITY_BARS['repeat_match'])
    bar_check = Fraction(VALIDITY_BARS['check_accuracy'])

    main_rate = Fraction(main_answered, n_main) if n_main > 0 else None
    twice_rate = Fraction(repeat_answered_twice, n_repeat) if n_repeat > 0 else None
    twice_ok = twice_rate is not None and twice_rate >= bar_twice
    # D-143: repeat match share is only defined/counted when repeat answered-twice >= 95%
    match_rate = Fraction(repeat_label_matches, repeat_label_total) if (twice_ok and repeat_label_total > 0) else None
    check_rate = Fraction(check_correct, check_total) if check_total > 0 else None

    failed: list[str] = []
    if main_rate is None or main_rate < bar_main:
        failed.append('main_answered_below_0.95')
    if not twice_ok:
        failed.append('repeat_answered_twice_below_0.95')
    elif match_rate is None or match_rate < bar_match:
        failed.append('repeat_match_below_0.90')
    if check_rate is None or check_rate < bar_check:
        failed.append('check_accuracy_below_0.85')

    return {
        'valid': not failed,
        'failed_bars': failed,
        'n_main': n_main,
        'main_answered': main_answered,
        'main_answered_rate': float(main_rate) if main_rate is not None else None,
        'n_repeat': n_repeat,
        'repeat_answered_twice': repeat_answered_twice,
        'repeat_answered_twice_rate': float(twice_rate) if twice_rate is not None else None,
        'repeat_label_matches': repeat_label_matches,
        'repeat_label_total': repeat_label_total,
        'repeat_match_rate': float(match_rate) if match_rate is not None else None,
        'check_correct': check_correct,
        'check_total': check_total,
        'check_accuracy': float(check_rate) if check_rate is not None else None,
    }


def evaluate_label_admission(
    *,
    task_valid: bool,
    kappa_para: float | None,
    ci_low: float | None,
    kappa_sent: float | None,
    mean_yes_rate: float | None,
) -> dict:
    """Exact D-173 admission rule (unrounded)."""
    failed: list[str] = []
    if not task_valid:
        failed.append('task_invalid')
    if kappa_para is None or not math.isfinite(kappa_para) or kappa_para < ADMISSION_BARS['kappa_para_min']:
        failed.append('kappa_para_below_0.60')
    if ci_low is None or not math.isfinite(ci_low) or ci_low < ADMISSION_BARS['ci_low_min']:
        failed.append('ci_low_below_0.50')
    if kappa_para is None or kappa_sent is None or not math.isfinite(kappa_sent) or not (kappa_para > kappa_sent):
        failed.append('kappa_para_not_above_kappa_sent')
    if (
        mean_yes_rate is None
        or not math.isfinite(mean_yes_rate)
        or not (ADMISSION_BARS['mean_yes_rate_min'] <= mean_yes_rate <= ADMISSION_BARS['mean_yes_rate_max'])
    ):
        failed.append('mean_yes_rate_out_of_range')
    return {'passes': not failed, 'failed_reasons': failed}


def _merged_answers(at: At, task: str, reader: str) -> tuple[dict[str, dict[str, bool] | None], bool]:
    """Load main + optional repair journal for (reader, task). Returns (job_key -> answer, repaired_bool)."""
    main_recs, _, _ = _load_journal(_journal_path(at, 'main', task, reader))
    rep_recs, rep_heads, rep_foots = _load_journal(_journal_path(at, 'repair', task, reader))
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


def _sentence_level_kappa_and_implied(
    paragraphs: list[dict],
    table_by_key: dict[tuple[str, str, int], dict],
    task: str,
    label: str,
) -> tuple[float | None, dict[str, list[bool | None]], list[bool], list[bool]]:
    """Compute paired sentence-level binary kappa on the exact paragraph sentences AND implied paragraph presence."""
    sent_a: list[bool] = []
    sent_b: list[bool] = []
    implied: dict[str, list[bool | None]] = {'gemma': [], 'qwen': []}

    for p in paragraphs:
        doc, sec = p['doc'], p['section']
        p_a_vals: list[bool] = []
        p_b_vals: list[bool] = []
        for s_idx in p['sentence_indices']:
            row = table_by_key[(doc, sec, s_idx)]
            if task == 'roles':
                ca, cb = row['role']['A'], row['role']['B']
                if ca not in (None, 'unsure'):
                    p_a_vals.append(ca == label)
                if cb not in (None, 'unsure'):
                    p_b_vals.append(cb == label)
                if ca not in (None, 'unsure') and cb not in (None, 'unsure'):
                    sent_a.append(ca == label)
                    sent_b.append(cb == label)
            else:
                cell = row['marks'][label]
                ca, cb = cell['A'], cell['B']
                if ca in ('yes', 'no'):
                    p_a_vals.append(ca == 'yes')
                if cb in ('yes', 'no'):
                    p_b_vals.append(cb == 'yes')
                if ca in ('yes', 'no') and cb in ('yes', 'no'):
                    sent_a.append(ca == 'yes')
                    sent_b.append(cb == 'yes')
        implied['gemma'].append(any(p_a_vals) if len(p_a_vals) == len(p['sentence_indices']) else None)
        implied['qwen'].append(any(p_b_vals) if len(p_b_vals) == len(p['sentence_indices']) else None)

    return binary_kappa(sent_a, sent_b), implied, sent_a, sent_b


def score(at: At = PRODUCTION, *, draws: int = BOOTSTRAP_DRAWS) -> dict:
    """Score Step 2 journals, apply D-140/D-143 validity gates and D-173 admission rule, write results.json."""
    verify_freeze(at, allow_step2=True)
    for who in MODELS:
        _check_reader_journals(at, who)
    for task in TASKS:
        for reader in MODELS:
            for stage in ('check', 'main'):
                jp = _journal_path(at, stage, task, reader)
                if not jp.is_file():
                    raise _refuse(f'missing required Step 2 journal: {jp.name}')

    paragraphs, table_by_key = select_paragraphs(at)
    held = d132._load(at.out / 'freeze.json')
    repeat_indices: list[int] = held['repeat_indices']
    n_main = len(paragraphs)
    n_repeat = len(repeat_indices)

    validity: dict[str, dict] = {}
    task_valid: dict[str, bool] = {}
    answers: dict[str, dict[str, dict[str, dict[str, bool] | None]]] = {t: {} for t in TASKS}
    repaired_flags: dict[str, dict[str, bool]] = {t: {} for t in TASKS}

    for task in TASKS:
        validity[task] = {}
        labels = TASK_LABELS[task]
        cases = CHECK_CASES[task]
        for reader in MODELS:
            ans_map, was_repaired = _merged_answers(at, task, reader)
            answers[task][reader] = ans_map
            repaired_flags[task][reader] = was_repaired

            main_answered = sum(ans_map.get(f'first:{i}') is not None for i in range(n_main))
            repeat_both = [
                (ans_map.get(f'first:{i}'), ans_map.get(f'repeat:{i}'))
                for i in repeat_indices
                if ans_map.get(f'first:{i}') is not None and ans_map.get(f'repeat:{i}') is not None
            ]
            rep_matches = sum(
                first[L] == second[L]
                for first, second in repeat_both
                for L in labels
            )
            rep_total = len(repeat_both) * len(labels)

            chk_recs, _, _ = _load_journal(_journal_path(at, 'check', task, reader))
            chk_correct = 0
            for c_idx, case in enumerate(cases):
                pred = (chk_recs.get(f'check:{c_idx}') or {}).get('answer')
                if pred is not None:
                    chk_correct += sum(pred[L] == case['expected'][L] for L in labels)
            chk_total = len(cases) * len(labels)

            validity[task][reader] = {
                **compute_reader_validity(
                    n_main=n_main,
                    main_answered=main_answered,
                    n_repeat=n_repeat,
                    repeat_answered_twice=len(repeat_both),
                    repeat_label_matches=rep_matches,
                    repeat_label_total=rep_total,
                    check_correct=chk_correct,
                    check_total=chk_total,
                ),
                'repaired': was_repaired,
            }
        task_valid[task] = all(validity[task][r]['valid'] for r in MODELS)

    labels_report: dict[str, dict] = {}
    passing_labels: list[str] = []

    for task in TASKS:
        is_valid = task_valid[task]
        for label in TASK_LABELS[task]:
            if not is_valid:
                adm = evaluate_label_admission(
                    task_valid=False, kappa_para=None, ci_low=None, kappa_sent=None, mean_yes_rate=None
                )
                labels_report[label] = {'task': task, 'task_valid': False, 'admission': adm}
                continue

            g_map, q_map = answers[task]['gemma'], answers[task]['qwen']
            both_idx = [i for i in range(n_main) if g_map.get(f'first:{i}') is not None and q_map.get(f'first:{i}') is not None]
            g_vals = [g_map[f'first:{i}'][label] for i in both_idx]
            q_vals = [q_map[f'first:{i}'][label] for i in both_idx]
            docs = [paragraphs[i]['doc'] for i in both_idx]
            sources = [paragraphs[i]['source'] for i in both_idx]

            boot = bootstrap_binary_kappa(docs, sources, g_vals, q_vals, draws=draws)
            kappa_para = boot['kappa']
            ci_low = boot['ci_low']

            # Per-reader yes-rates over each reader's answered main paragraphs
            per_reader_yes = {}
            for r_name in MODELS:
                r_ans = [answers[task][r_name].get(f'first:{i}') for i in range(n_main)]
                valid_r = [x[label] for x in r_ans if x is not None]
                per_reader_yes[r_name] = sum(valid_r) / len(valid_r) if valid_r else None
            mean_yes_rate = (
                0.5 * (per_reader_yes['gemma'] + per_reader_yes['qwen'])
                if None not in per_reader_yes.values()
                else None
            )
            agreed_yes_rate = sum(x and y for x, y in zip(g_vals, q_vals)) / len(both_idx) if both_idx else None

            kappa_sent, implied, _, _ = _sentence_level_kappa_and_implied(paragraphs, table_by_key, task, label)
            adm = evaluate_label_admission(
                task_valid=True,
                kappa_para=kappa_para,
                ci_low=ci_low,
                kappa_sent=kappa_sent,
                mean_yes_rate=mean_yes_rate,
            )
            if adm['passes']:
                passing_labels.append(label)

            # Implied paragraph-presence kappa from stored sentence labels
            imp_pairs = [
                (implied['gemma'][i], implied['qwen'][i])
                for i in range(n_main)
                if implied['gemma'][i] is not None and implied['qwen'][i] is not None
            ]
            implied_kappa = binary_kappa([x for x, _ in imp_pairs], [y for _, y in imp_pairs])

            # Strata diagnostics: by source and by length stratum
            def _stratum_stats(filter_fn) -> dict:
                sub = [k for k, i in enumerate(both_idx) if filter_fn(paragraphs[i])]
                sub_g = [g_vals[k] for k in sub]
                sub_q = [q_vals[k] for k in sub]
                sub_paras = [paragraphs[both_idx[k]] for k in sub]
                k_sent_sub, _, _, _ = _sentence_level_kappa_and_implied(sub_paras, table_by_key, task, label)
                return {
                    'n_paragraphs': len(sub),
                    'kappa_para': binary_kappa(sub_g, sub_q),
                    'kappa_sent': k_sent_sub,
                    'mean_yes_rate': (0.5 * (sum(sub_g) + sum(sub_q)) / len(sub)) if sub else None,
                }

            by_source = {s: _stratum_stats(lambda p, s=s: p['source'] == s) for s in PUBLIC_SOURCES}
            by_length = {st: _stratum_stats(lambda p, st=st: p['length_stratum'] == st) for st in ('2-3', '4+')}

            # Paragraph vs implied-sentence mismatch rate per reader
            mismatch = {}
            for r_name in MODELS:
                comp = [
                    (answers[task][r_name][f'first:{i}'][label], implied[r_name][i])
                    for i in range(n_main)
                    if answers[task][r_name].get(f'first:{i}') is not None and implied[r_name][i] is not None
                ]
                n_c = len(comp)
                p_yes_s_no = sum(p_v and not s_v for p_v, s_v in comp)
                p_no_s_yes = sum(not p_v and s_v for p_v, s_v in comp)
                mismatch[r_name] = {
                    'n_compared': n_c,
                    'mismatch_rate': (p_yes_s_no + p_no_s_yes) / n_c if n_c else None,
                    'para_yes_sent_no_rate': p_yes_s_no / n_c if n_c else None,
                    'para_no_sent_yes_rate': p_no_s_yes / n_c if n_c else None,
                }

            labels_report[label] = {
                'task': task,
                'task_valid': True,
                'n_paragraphs_both_answered': len(both_idx),
                'kappa_para': kappa_para,
                'ci95': [ci_low, boot['ci_high']],
                'draws_without_kappa': boot['draws_without_kappa'],
                'kappa_sent': kappa_sent,
                'mean_yes_rate': mean_yes_rate,
                'admission': adm,
                'diagnostics': {
                    'per_reader_yes_rate': per_reader_yes,
                    'agreed_yes_rate': agreed_yes_rate,
                    'implied_kappa': implied_kappa,
                    'by_source': by_source,
                    'by_length_stratum': by_length,
                    'mismatch': mismatch,
                },
            }

    all_tasks_valid = all(task_valid.values())
    if passing_labels:
        outcome = 'candidates_for_part2'
    elif not all_tasks_valid:
        outcome = 'not_measured'
    else:
        outcome = 'no_label_advances'

    result = {
        'row': 'MV-131',
        'part': 1,
        'decision': 'D-173',
        'basis': 'LLM-built and provisional; two local readers on public OOD-01 text; no person judged a sentence.',
        'models': MODELS,
        'outcome': outcome,
        'passing_labels': passing_labels,
        'valid_tasks': [t for t in TASKS if task_valid[t]],
        'invalid_tasks': [t for t in TASKS if not task_valid[t]],
        'validity': validity,
        'labels': labels_report,
    }
    d132.put(at.out / 'results.json', d132._json_bytes(result))
    return json.loads(json.dumps(result))


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='command', required=True)
    for name in ('freeze', 'verify-freeze', 'check', 'read', 'repair', 'score'):
        p = sub.add_parser(name)
        p.add_argument('--output', type=Path, default=PRODUCTION.output)
        p.add_argument('--out', type=Path, default=PRODUCTION.out)
        p.add_argument('--moves', type=Path, default=PRODUCTION.moves)
        if name == 'verify-freeze':
            p.add_argument('--allow-step2', action='store_true')
        if name in ('check', 'read', 'repair'):
            p.add_argument('--reader', choices=list(MODELS), required=True)
            p.add_argument('--task', choices=list(TASKS), required=True)
            p.add_argument('--model', required=True)
        if name == 'score':
            p.add_argument('--draws', type=int, default=BOOTSTRAP_DRAWS)

    a = ap.parse_args(argv)
    exp = EXPECTED_INPUTS if (a.output == PRODUCTION.output and a.moves == PRODUCTION.moves) else None
    at = At(output=a.output, out=a.out, moves=a.moves, expected_inputs=exp)

    if a.command == 'freeze':
        got = freeze(at)
    elif a.command == 'verify-freeze':
        got = verify_freeze(at, allow_step2=a.allow_step2)
    elif a.command == 'score':
        got = score(at, draws=a.draws)
    else:
        fn = {'check': check, 'read': read, 'repair': repair}[a.command]
        got = fn(at, a.reader, a.task, a.model)

    print(json.dumps(got, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
