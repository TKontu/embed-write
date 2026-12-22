"""MV-146 (D-180): Stage-1 slow-layer local-LLM cross-paragraph misplacement flagging and
clean-section false-flag check on external Public OOD-01 (40 docs).

Reuses the exact Public OOD-01 section/sentence loading, teacher-agreed Part B eligible
multi-paragraph section selection, deterministic planted-relocation draw, and local llama-swap
JSON-client primitives from ``experiments/d179_mv145_operational_placement_flagging.py``,
``experiments/d176_mv142_d161_structure_placement.py``,
``experiments/d173_mv131_paragraph_presence.py``, and ``experiments/d114_atomic_scheme.py``
without modifying any prior module.

Strictly LLM-built and provisional (D-034, D-023, D-039, D-050, D-069, D-081, D-089, D-102,
D-161, D-176, D-179, D-180): public OOD-01 text only, ``$0.00`` USD, local ``c0.qwen3.8-27b-hq``
and ``c2.gemma-26b`` via ``gq`` with D-089 unloads, locked ``test_half`` (29 docs), private
discovery (24/33 docs), and ``MV-33`` (7 docs) completely untouched. No person judged a sentence,
NOT a ``G-05`` pass, unwired by design, changes no flag/gate/default.

Strict Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` NEVER call any local or remote
LLM, NEVER open or inspect any private discovery / ``test_half`` / ``MV-33`` sentence text, and
NEVER compute any real-text placement score or verdict. Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv146-r313/freeze.json``.

Caller: its own command line, unwired in product code by design::

    python -m experiments.d180_mv146_slow_placement_flagging freeze
    python -m experiments.d180_mv146_slow_placement_flagging verify-freeze [--allow-step2]
    python -m experiments.d180_mv146_slow_placement_flagging read-qwen [--model "$GQ_MODEL"]
    python -m experiments.d180_mv146_slow_placement_flagging read-gemma [--model "$GQ_MODEL"]
    python -m experiments.d180_mv146_slow_placement_flagging score

Memory: O(N) over 40 Public OOD-01 documents / 181 eligible sections (<50 MB RAM).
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
import time
from typing import NamedTuple

import numpy as np

from experiments import d112_placement_discovery as pd
from experiments import d112_structure_discovery as sd
from experiments import d114_atomic_scheme as d114
from experiments import d119_mv122_production_checkpoint as mv122
from experiments import d132_definition_round as d132
from experiments import d173_mv131_paragraph_presence as d173
from experiments import d176_mv142_d161_structure_placement as mv142
from experiments import d177_mv143_hybrid_placement as mv143
from experiments import d178_mv144_centered_pca_placement as mv144
from experiments import d179_mv145_operational_placement_flagging as mv145
from experiments import move_tagger_multi as mtm

ROW = 'MV-146'
GATE = 'd180_mv146_slow_placement_flagging'
DECISION = 'D-180'
VERSION = 'd180-mv146-slow-placement-flagging-v1'
REPO = Path(__file__).resolve().parents[1]

PUBLIC_SOURCES = ('arxiv', 'gutenberg')
INVENTED_SOURCE = 'invented'

# Exact D-142 card pinning imported from d173
MODELS: dict[str, str] = {
    'qwen': d173.MODELS['qwen'],    # c0.qwen3.8-27b-hq
    'gemma': d173.MODELS['gemma'],  # c2.gemma-26b
}

DECODING = {
    'temperature': 0,
    'max_tokens': 1024,
    'attempts': 2,
    'timeout_seconds': 180.0,
}

# Deterministic seeds
INTRUDER_SEED = mv145.PUBLIC_INTRUDER_SEED  # 145201: exact MV-145 Public OOD-01 intruder draw
SLOT_SEED = 146001
SHUFFLE_SEED = 146002
REPEAT_SEED = 146003
BOOT_SEED_QWEN = 146100
BOOT_SEED_GEMMA = 146101
BOOT_SEED_CONSENSUS = 146102
BOOT_SEED_DESC = 146103
BOOTSTRAP_DRAWS = 2000

N_REPEATS_PER_KIND = 15  # 15 perturbed + 15 clean = 30 repeats

# Exact D-180 validity & operational bars (unrounded)
VALIDITY_BARS = {
    'synthetic_parsed_min_frac': '15/16',
    'synthetic_accuracy_min': '0.85',
    'main_parsed_min': '0.95',
    'repeat_parsed_min_frac': '29/30',
    'repeat_agreement_min': '0.85',
}
G05_MIN_PRECISION = 0.70
G05_MIN_RECALL = 0.50
G05_MAX_FF_CLEAN_PER_DOC = 1.0
PARTIAL_MIN_R_EXACT_CI_LO = 0.30
PARTIAL_MIN_P_OP_CI_LO = 0.50

STEP1_FILES = frozenset({'freeze.json'})
STEP2_ALLOWED_FILES = frozenset({'freeze.json', 'qwen_reads.jsonl', 'gemma_reads.jsonl', 'results.json'})

DEFAULT_EXPECTED_SHA256: dict[str, str] = {
    'ood01/sections.jsonl': '9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc',
    'mv134/table-public.jsonl': '665f29fd790b0f57d6f99db3c4a081fbbd0542ee23e7a547e8e09c9344bde2c7',
    'mv134/table-discovery.jsonl': '1c7eb69cb35ba4326d9809c795f2402a856661ad3163880ecc25afb64b1f3c9e',
    'mv145/freeze.json': 'a921b53a0eb85121ecf6880fe065126f86e0d6f6811d5e20e8018d77f2191e95',
    'mv145/results.json': '9b999b8b73a430f0e02ec897a972c2038e940c63d6ea4a93792d634e9f79fe99',
    'mv40/freeze.json': 'dcb842787fd07815689e31095e7984c8f64a74a64ef4621620661181f7bc2588',
    'mv33/freeze.json': 'a6baae5f0973c22e0b95c72c83221c1b58390742d4a271b08ed08107cea32e7b',
}

DISCLAIMER = (
    'LLM-built and provisional (D-034, D-023, D-039, D-050, D-069, D-081, D-089, D-102, D-161, '
    'D-176, D-179, D-180): Public OOD-01 text only, $0.00 USD, local c0.qwen3.8-27b-hq and '
    'c2.gemma-26b via gq with D-089 unloads, locked test_half (29 docs), private discovery '
    '(24/33 docs), and MV-33 (7 docs) completely untouched. No person judged a sentence, NOT a '
    'G-05 pass, unwired by design, and changes no flag, gate, or default.'
)

VERDICT_RULES = {
    'reader_validity_verdict': {
        'both_readers_valid': 'both qwen and gemma clear all 5 validity bars (unrounded)',
        'one_reader_valid': 'exactly one of qwen or gemma clears all 5 validity bars (unrounded)',
        'neither_reader_valid': 'neither reader clears all 5 validity bars',
    },
    'slow_operational_bar_verdict': {
        'not_measured': 'neither_reader_valid (zero valid primary arms)',
        'slow_clears_g05_bar': (
            'at least one valid primary arm (qwen_slow, gemma_slow, or two_reader_consensus when both valid) '
            'clears P_op >= 0.70 AND R_exact >= 0.50 AND FF_clean_per_doc <= 1.0 on Public OOD-01'
        ),
        'slow_partial_signal': (
            'not slow_clears_g05_bar AND at least one valid primary arm achieves '
            'R_exact lower 95% CI > 0.30 AND P_op lower 95% CI > 0.50'
        ),
        'slow_insufficient_for_g05': 'otherwise',
    },
}

_REQUIRED_JSON_KEYS = frozenset({'has_misplaced', 'sentence_id', 'suggested_paragraph', 'confidence'})
_VALID_CONFIDENCES = frozenset({'high', 'medium', 'low'})
_FENCE_RE = re.compile(r'^\s*```(?:json)?\s*\n(.*?)\n\s*```\s*$', re.DOTALL | re.IGNORECASE)


class At(NamedTuple):
    """All pinned input and output paths for MV-146. Only ``out`` is ever written."""
    out: Path
    ood_sections: Path
    table_public: Path
    table_discovery: Path
    mv145_freeze: Path
    mv145_results: Path
    mv40_freeze: Path
    mv33_freeze: Path
    expected_sha256: dict[str, str] | None = DEFAULT_EXPECTED_SHA256
    n_repeats_per_kind: int = N_REPEATS_PER_KIND


PRODUCTION = At(
    out=mv122.MOVES / 'mv146-r313',
    ood_sections=Path('/work/embed-write/output/public-ood-eval/sections.jsonl'),
    table_public=mv122.MOVES / 'mv134-r313' / 'table-public.jsonl',
    table_discovery=mv122.MOVES / 'mv134-r313' / 'table-discovery.jsonl',
    mv145_freeze=mv122.MOVES / 'mv145-r313' / 'freeze.json',
    mv145_results=mv122.MOVES / 'mv145-r313' / 'results.json',
    mv40_freeze=mv122.MOVES / 'mv40-r313' / 'freeze.json',
    mv33_freeze=mv122.MOVES / 'mv33-r313' / 'freeze.json',
)


def _refuse(msg: str) -> SystemExit:
    return SystemExit(f'refused: {msg}')


def _is_finite_num(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _slot_bucket(insert_slot: int, target_len_before: int) -> str:
    if insert_slot <= 0:
        return 'start'
    if insert_slot >= target_len_before:
        return 'end'
    return 'middle'


def render_section_display(paragraphs: list[list[str]]) -> dict:
    """Renumber paragraphs P1..Pm and sentences S1..Sk sequentially in display order."""
    if len(paragraphs) < 2:
        raise _refuse('section must contain at least 2 paragraphs')
    valid_pids: set[str] = set()
    valid_sids: set[str] = set()
    sid_to_pid: dict[str, str] = {}
    sentences_by_sid: dict[str, str] = {}
    para_sentence_counts: list[int] = []
    blocks: list[str] = []
    s_num = 1
    for p_idx, p_sents in enumerate(paragraphs, 1):
        if not p_sents:
            raise _refuse(f'empty paragraph at display index {p_idx}')
        pid = f'P{p_idx}'
        valid_pids.add(pid)
        para_sentence_counts.append(len(p_sents))
        lines = [f'[{pid}]']
        for sent in p_sents:
            sid = f'S{s_num}'
            s_num += 1
            clean_s = ' '.join(str(sent).split())
            valid_sids.add(sid)
            sid_to_pid[sid] = pid
            sentences_by_sid[sid] = clean_s
            lines.append(f'{sid}: {clean_s}')
        blocks.append('\n'.join(lines))
    return {
        'display_text': '\n\n'.join(blocks),
        'valid_pids': valid_pids,
        'valid_sids': valid_sids,
        'sid_to_pid': sid_to_pid,
        'sentences_by_sid': sentences_by_sid,
        'para_sentence_counts': para_sentence_counts,
        'n_paragraphs': len(paragraphs),
        'n_sentences': s_num - 1,
    }


def apply_relocation(
    paragraphs: list[list[str]],
    *,
    p_src: int,
    src_local_idx: int,
    p_dest: int,
    insert_slot: int,
) -> tuple[list[list[str]], dict]:
    """Remove sentence (p_src, src_local_idx) and insert into p_dest at insert_slot."""
    if p_src == p_dest:
        raise _refuse('source and destination paragraph must differ')
    new_paras = [list(p) for p in paragraphs]
    if not (0 <= p_src < len(new_paras)) or not (0 <= p_dest < len(new_paras)):
        raise _refuse('paragraph index out of range')
    if len(new_paras[p_src]) < 2:
        raise _refuse('source paragraph must have at least 2 sentences before relocation')
    if not (0 <= src_local_idx < len(new_paras[p_src])):
        raise _refuse('source sentence local index out of range')
    target_len_before = len(new_paras[p_dest])
    if not (0 <= insert_slot <= target_len_before):
        raise _refuse(f'insert_slot {insert_slot} out of range [0, {target_len_before}]')

    moved_sent = new_paras[p_src].pop(src_local_idx)
    new_paras[p_dest].insert(insert_slot, moved_sent)

    # Compute sequential display ID of the relocated sentence
    prior_sents = sum(len(new_paras[i]) for i in range(p_dest))
    planted_display_sid = f'S{prior_sents + insert_slot + 1}'
    planted_current_pid = f'P{p_dest + 1}'
    true_home_pid = f'P{p_src + 1}'
    bucket = _slot_bucket(insert_slot, target_len_before)
    return new_paras, {
        'planted_display_sid': planted_display_sid,
        'planted_current_pid': planted_current_pid,
        'true_home_pid': true_home_pid,
        'insert_slot': int(insert_slot),
        'target_para_len_before': int(target_len_before),
        'slot_bucket': bucket,
    }


# --- 16 code-authored synthetic multi-paragraph mini-sections (8 clean + 8 clearly perturbed, zero corpus text) ----

def _make_clean_synthetic(case_id: str, heading: str, paragraphs: list[list[str]]) -> dict:
    return {
        'item_id': case_id,
        'kind': 'clean',
        'heading': heading,
        'source': INVENTED_SOURCE,
        'paragraphs': paragraphs,
        'planted_display_sid': None,
        'planted_current_pid': None,
        'true_home_pid': None,
        'insert_slot': None,
        'slot_bucket': None,
    }


def _make_perturbed_synthetic(
    case_id: str,
    heading: str,
    clean_paragraphs: list[list[str]],
    *,
    p_src: int,
    src_local_idx: int,
    p_dest: int,
    insert_slot: int,
) -> dict:
    pert_paras, meta = apply_relocation(
        clean_paragraphs,
        p_src=p_src,
        src_local_idx=src_local_idx,
        p_dest=p_dest,
        insert_slot=insert_slot,
    )
    return {
        'item_id': case_id,
        'kind': 'perturbed',
        'heading': heading,
        'source': INVENTED_SOURCE,
        'paragraphs': pert_paras,
        **meta,
    }


SYNTHETIC_CASES: list[dict] = [
    # 8 clean coherent multi-paragraph mini-sections
    _make_clean_synthetic(
        'syn-01',
        'Sand Filtration Stages',
        [
            [
                'Raw river water first passes through a coarse gravel bed that traps twigs and leaves.',
                'This initial screening keeps large debris from fouling the finer layers downstream.',
                'Operators backwash the coarse bed every evening to restore steady flow.',
            ],
            [
                'Fine quartz sand in the lower chamber removes suspended clay particles by mechanical straining.',
                'Over several days a thin biological film forms on the upper sand grains and digests dissolved organics.',
                'Clean filtrate then collects in perforated underdrain pipes at the tank floor.',
            ],
        ],
    ),
    _make_clean_synthetic(
        'syn-02',
        'Steel Bridge Inspection Protocol',
        [
            [
                'Inspectors begin each annual review by checking the expansion joints for packed grit and torn seals.',
                'Blocked joints prevent thermal movement during summer heat and push stress into the abutments.',
                'Any cracked elastomer strip is logged with photographs for replacement before winter.',
            ],
            [
                'Beneath the deck, ultrasonic thickness gauges measure corrosion loss along the lower flange plates.',
                'Technicians wire-brush loose rust flakes before applying acoustic couplant gel to the steel.',
                'Readings below the minimum design thickness trigger an immediate load-rating review.',
            ],
        ],
    ),
    _make_clean_synthetic(
        'syn-03',
        'Greenhouse Drip Irrigation',
        [
            [
                'Pressure-compensating emitters deliver two liters per hour to each tomato root zone.',
                'Maintaining uniform pressure along sloping rows prevents lower benches from receiving excess water.',
                'A small inline screen filter protects the narrow emitter channels from mineral scale.',
            ],
            [
                'Soil moisture tensiometers buried at fifteen centimeters signal when irrigation cycles should start.',
                'Short morning pulses keep the root zone aerated while avoiding runoff into the drainage gravel.',
                'During cloudy weeks the controller cuts cycle frequency in half to prevent root rot.',
            ],
        ],
    ),
    _make_clean_synthetic(
        'syn-04',
        'Sourdough Fermentation Control',
        [
            [
                'Wild yeast cells in the starter convert maltose into carbon dioxide that inflates the dough network.',
                'Warm proofing temperatures around twenty-six degrees accelerate gas production noticeably.',
                'Bakers track dough volume rise in straight-sided tubs to judge when bulk fermentation is complete.',
            ],
            [
                'Lactic acid bacteria thrive alongside the yeast and gradually lower the dough acidity.',
                'Longer cold retarding in a refrigerator shifts the flavor profile toward sharper acetic notes.',
                'This mild acidity also strengthens gluten elasticity and slows staling after baking.',
            ],
        ],
    ),
    _make_clean_synthetic(
        'syn-05',
        'Coastal Lighthouse Optics',
        [
            [
                'Stepped Fresnel prisms bend stray lamp rays into a narrow horizontal beam visible far offshore.',
                'Each glass ring is ground to a precise focal radius so light exits parallel to the sea surface.',
                'Compared with older parabolic mirrors, the glass lens assembly wastes far less candlepower.',
            ],
            [
                'A clockwork weight falling down the central tower shaft rotates the lens carriage smoothly.',
                'Floating the heavy brass frame in a circular mercury bath nearly eliminates rotational friction.',
                'Regular flash intervals let mariners distinguish one headland beacon from neighboring harbors.',
            ],
        ],
    ),
    _make_clean_synthetic(
        'syn-06',
        'Railway Block Signaling',
        [
            [
                'Track circuits send a low-voltage current through the running rails to detect occupied blocks.',
                'When a locomotive axle bridges the two rails, the relay drops and sets the entry signal to red.',
                'Broken rails interrupt the same circuit and automatically trigger a fail-safe stop aspect.',
            ],
            [
                'Interlocking cabinets prevent dispatchers from clearing conflicting routes across a junction.',
                'Mechanical or electronic locks verify that switch points are fully seated before a green aspect appears.',
                'Every route release is delayed by a timer so signals cannot change directly ahead of an approaching train.',
            ],
        ],
    ),
    _make_clean_synthetic(
        'syn-07',
        'Wood-Fired Pottery Kilns',
        [
            [
                'Potters stack glazed stoneware bowls on silicon carbide shelves separated by refractory posts.',
                'Leaving open flue channels between stacks allows hot flames to circulate evenly through the chamber.',
                'Pyrometric cones placed beside the spyhole bend visibly when the target heat work is reached.',
            ],
            [
                'Split oak logs fed steadily into the firebox raise the chamber above twelve hundred degrees.',
                'Closing the damper slightly creates a reducing atmosphere that pulls oxygen from iron oxide glazes.',
                'After the final stoking, the brick door stays sealed for three days so vessels cool without cracking.',
            ],
        ],
    ),
    _make_clean_synthetic(
        'syn-08',
        'Island Solar Microgrid',
        [
            [
                'South-facing photovoltaic arrays mounted on galvanized frames supply daytime power to the village.',
                'String inverters convert direct current from the panels into synchronized alternating current.',
                'Salt-mist washdowns twice a month keep the tempered glass surfaces clear of crusted spray.',
            ],
            [
                'Lithium iron phosphate battery racks absorb midday surplus and discharge steadily after sunset.',
                'An automated energy controller curtails nonessential water pumps whenever state of charge falls low.',
                'Backup diesel generators start automatically only during multi-day winter storms.',
            ],
        ],
    ),
    # 8 clearly perturbed multi-paragraph mini-sections (varied start / middle / end insertion slots)
    _make_perturbed_synthetic(
        'syn-09',
        'Harbor Dredging and Buoy Maintenance',
        [
            [
                'Suction hopper dredgers pump accumulated river silt from the main shipping channel.',
                'Depth soundings taken before and after each pass verify that twelve meters of draft remain clear.',
                'Dredged sand is barged to an offshore disposal site approved by maritime authorities.',
            ],
            [
                'Navigation buoys are hoisted onto the tender deck every spring to scrape away barnacles.',
                'Crews replace weathered solar lanterns and test radar reflectors before resetting the anchor chain.',
                'Fresh red and green marine enamel restores daytime visibility across the harbor entrance.',
            ],
        ],
        p_src=0, src_local_idx=1, p_dest=1, insert_slot=0,  # start
    ),
    _make_perturbed_synthetic(
        'syn-10',
        'Beehive Ventilation and Honey Extraction',
        [
            [
                'Worker bees fan their wings at the hive entrance to draw cool night air across the brood combs.',
                'Slatted bottom boards and upper vent holes help humid vapor escape during hot August afternoons.',
                'Steady airflow keeps the wooden frames dry and prevents fungal spores from colonizing the wax.',
            ],
            [
                'Beekeepers slice thin wax cappings off ripe honey frames using a heated stainless knife.',
                'Spinning the uncapped frames inside a radial extractor flings liquid honey onto the drum wall.',
                'Warm honey drains through a double nylon strainer into food-grade settling buckets.',
            ],
        ],
        p_src=1, src_local_idx=1, p_dest=0, insert_slot=1,  # middle
    ),
    _make_perturbed_synthetic(
        'syn-11',
        'Library Bookbinding and Climate Storage',
        [
            [
                'Conservators sew loose signatures back onto linen tapes using archival unbleached thread.',
                'Archival rice glue fastens new neutral-pH endleaves without yellowing the fragile cotton sheets.',
                'Finished volumes rest under cast-iron nipping presses overnight until the spine adhesive dries flat.',
            ],
            [
                'Vault air handlers hold rare manuscript rooms at eighteen degrees and forty-five percent humidity.',
                'Activated carbon filters strip sulfur dioxide and urban soot from incoming makeup air.',
                'Data loggers placed on upper shelves record any sudden moisture spike after heavy rainstorms.',
            ],
        ],
        p_src=0, src_local_idx=0, p_dest=1, insert_slot=3,  # end
    ),
    _make_perturbed_synthetic(
        'syn-12',
        'Orchard Frost Protection and Cider Pressing',
        [
            [
                'Diesel wind machines pull warmer inversion air downward over blossoming apple branches before dawn.',
                'Under-tree micro-sprinklers release latent heat as a thin coat of ice freezes around delicate buds.',
                'Growers monitor wet-bulb thermometers across low-lying hollows whenever spring skies clear at dusk.',
            ],
            [
                'Washed autumn apples are crushed into coarse pomace inside a stainless hammer mill.',
                'Layered cloth cheeses stacked between oak racks squeeze clear juice under hydraulic pressure.',
                'Freshly pressed cider is chilled immediately to four degrees before pitching wine yeast.',
            ],
        ],
        p_src=1, src_local_idx=2, p_dest=0, insert_slot=0,  # start
    ),
    _make_perturbed_synthetic(
        'syn-13',
        'Observatory Dome Mechanics and Camera Cooling',
        [
            [
                'Rubber drive wheels turn the hemispherical aluminum dome to keep the slit aligned with the telescope.',
                'Limit switches along the circular rail halt rotation automatically if a shutter cable jams.',
                'Technicians grease the azimuth bogie bearings before winter frost stiffens the gearboxes.',
            ],
            [
                'Thermoelectric coolers hold the charge-coupled imaging sensor at minus forty degrees Celsius.',
                'Low detector temperature suppresses dark-current noise during twenty-minute deep-sky exposures.',
                'A dry nitrogen purge across the camera window stops condensation from frosting the optics.',
            ],
        ],
        p_src=0, src_local_idx=2, p_dest=1, insert_slot=2,  # middle
    ),
    _make_perturbed_synthetic(
        'syn-14',
        'Geothermal Well Drilling and Turbine Scaling',
        [
            [
                'Rotary tricone bits bore through fractured basalt while circulating bentonite drilling mud.',
                'Steel casing strings are cemented along the borehole wall to isolate shallow drinking aquifers.',
                'Directional survey tools log inclination every thirty meters so the well intersects the fault zone.',
            ],
            [
                'Mineral-rich brine flashes to steam inside the separator vessel and drives the axial turbine blades.',
                'Dissolved silica precipitates as hard scale on nozzle vanes if brine temperature drops too rapidly.',
                'Acid dosing skids keep fluid acidity balanced so heat exchangers stay clean between overhauls.',
            ],
        ],
        p_src=1, src_local_idx=0, p_dest=0, insert_slot=3,  # end
    ),
    _make_perturbed_synthetic(
        'syn-15',
        'Timber Kiln Drying and Acoustic Grading',
        [
            [
                'Freshly sawn spruce boards are stacked with wooden stickers so heated air reaches every face.',
                'Steam sprays maintain high kiln humidity during early stages to keep board ends from splitting.',
                'Moisture probes confirm when heartwood water content falls to eight percent for indoor joinery.',
            ],
            [
                'Luthiers tap each seasoned soundboard and measure its fundamental resonant frequency with a microphone.',
                'High longitudinal stiffness paired with low density yields bright projection across the treble range.',
                'Boards with runout grain or hidden pitch pockets are rejected before final thickness planing.',
            ],
        ],
        p_src=0, src_local_idx=1, p_dest=1, insert_slot=1,  # middle
    ),
    _make_perturbed_synthetic(
        'syn-16',
        'Aquaculture Biofilters and Feed Pelleting',
        [
            [
                'Moving-bed biofilters tumble thousands of buoyant plastic media chips inside aerated sumps.',
                'Nitrifying bacteria coating the plastic surfaces oxidize toxic fish ammonia into harmless nitrate.',
                'Daily alkalinity checks ensure sufficient carbonate buffer remains for steady bacterial growth.',
            ],
            [
                'Extruder barrels cook ground fishmeal and wheat starch under steam before forcing dough through dies.',
                'Rotating knives slice the emerging strands into uniform sinking pellets sized for juvenile trout.',
                'Vacuum coaters spray cold marine oil onto dried pellets to boost digestible energy density.',
            ],
        ],
        p_src=1, src_local_idx=1, p_dest=0, insert_slot=0,  # start
    ),
]


# --- Prompt builder & strict JSON parser/validator ---------------------------------------------------------------

_PROMPT_HEADER = (
    'You are reviewing a multi-paragraph section from a document for cross-paragraph sentence '
    'misplacement.\n\n'
    'Instructions:\n'
    '- Many or most sections have NO misplaced sentence.\n'
    '- Return "has_misplaced": false (with "sentence_id": null and "suggested_paragraph": null) '
    'UNLESS a specific sentence clearly does not fit its current paragraph and clearly belongs in '
    'a different paragraph of this same section.\n'
    '- Minor stylistic issues, weak transitions, or ordinary topic shifts are NOT misplacements.\n'
    '- If one specific sentence is clearly misplaced into the wrong paragraph, return '
    '"has_misplaced": true, its exact "sentence_id" (e.g. "S7"), and the "suggested_paragraph" '
    '(e.g. "P1") where it belongs (which MUST differ from its current paragraph).\n'
    '- Reply with ONLY a single valid JSON object matching this exact schema (no extra keys, '
    'no missing keys, no explanations):\n'
    '{\n'
    '  "has_misplaced": true_or_false,\n'
    '  "sentence_id": "S#" or null,\n'
    '  "suggested_paragraph": "P#" or null,\n'
    '  "confidence": "high" | "medium" | "low"\n'
    '}'
)


def build_prompt(heading: str, display_text: str, source: str) -> str:
    """Build neutral section-level misplacement prompt. Refuses non-public/non-invented sources."""
    if source not in (*PUBLIC_SOURCES, INVENTED_SOURCE):
        raise _refuse(f'only public or invented text may enter a prompt; got source={source!r}')
    heading_clean = ' '.join((heading or '(untitled)').split())
    return (
        f'{_PROMPT_HEADER}\n\n'
        f'Section heading: {heading_clean}\n\n'
        f'{display_text}\n\n'
        'JSON response:'
    )


def _extract_single_json_object(raw: str) -> dict | None:
    """Accept pure JSON, single fenced block, or a single unambiguous top-level {...} object."""
    text = raw.strip()
    if not text:
        return None
    m = _FENCE_RE.fullmatch(text)
    if m:
        text = m.group(1).strip()

    # Fast path: entire string is one JSON object
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        pass

    # Fallback: find unambiguous single top-level {...} JSON object
    dec = json.JSONDecoder()
    found: list[dict] = []
    pos = 0
    n = len(text)
    while pos < n:
        idx = text.find('{', pos)
        if idx == -1:
            break
        try:
            val, end = dec.raw_decode(text, idx)
        except ValueError:
            pos = idx + 1
            continue
        if isinstance(val, dict):
            found.append(val)
            if len(found) > 1:
                return None
        pos = end
    return found[0] if len(found) == 1 else None


def parse_reply(
    text: str | None,
    *,
    valid_sids: set[str],
    valid_pids: set[str],
    sid_to_pid: dict[str, str],
) -> dict | None:
    """Strictly parse and validate the 4-key JSON schema; return normalized dict or None."""
    if not isinstance(text, str) or not text.strip():
        return None
    obj = _extract_single_json_object(text)
    if not isinstance(obj, dict):
        return None
    if set(obj.keys()) != _REQUIRED_JSON_KEYS:
        return None

    has_m = obj['has_misplaced']
    sid = obj['sentence_id']
    pid = obj['suggested_paragraph']
    conf = obj['confidence']

    if type(has_m) is not bool:
        return None
    if not isinstance(conf, str) or conf not in _VALID_CONFIDENCES:
        return None

    if has_m is False:
        if sid is not None or pid is not None:
            return None
        return {
            'has_misplaced': False,
            'sentence_id': None,
            'suggested_paragraph': None,
            'confidence': conf,
        }

    # has_m is True
    if not isinstance(sid, str) or sid not in valid_sids:
        return None
    if not isinstance(pid, str) or pid not in valid_pids:
        return None
    if sid_to_pid.get(sid) == pid:
        return None
    return {
        'has_misplaced': True,
        'sentence_id': sid,
        'suggested_paragraph': pid,
        'confidence': conf,
    }


# --- Pinned paths, code closure, isolation, and benchmark manifest construction -----------------------------------

def _pinned_paths(at: At) -> dict[str, Path]:
    return {
        'ood01/sections.jsonl': Path(at.ood_sections),
        'mv134/table-public.jsonl': Path(at.table_public),
        'mv134/table-discovery.jsonl': Path(at.table_discovery),
        'mv145/freeze.json': Path(at.mv145_freeze),
        'mv145/results.json': Path(at.mv145_results),
        'mv40/freeze.json': Path(at.mv40_freeze),
        'mv33/freeze.json': Path(at.mv33_freeze),
    }


def _code_hashes() -> dict[str, str]:
    modules = (
        Path(__file__),
        Path(mv145.__file__),
        Path(mv144.__file__),
        Path(mv143.__file__),
        Path(mv142.__file__),
        Path(d173.__file__),
        Path(d132.__file__),
        Path(d114.__file__),
        Path(pd.__file__),
        Path(sd.__file__),
        Path(mv122.__file__),
        Path(mtm.__file__),
    )
    out: dict[str, str] = {}
    for p in modules:
        try:
            rel = str(p.resolve().relative_to(REPO))
        except ValueError:
            rel = p.name
        out[rel] = mtm._sha256_file(p)
    return dict(sorted(out.items()))


def _prompt_hashes() -> dict[str, str]:
    sample = render_section_display([['Alpha one.', 'Alpha two.'], ['Beta one.', 'Beta two.']])
    return {
        'prompt_template': d132._sha(build_prompt('Sample Heading', sample['display_text'], INVENTED_SOURCE).encode('utf-8')),
        'synthetic_cases': d132._sha(d132._json_bytes(SYNTHETIC_CASES)),
    }


def _load_public_sections(path: Path) -> dict[tuple[str, str], dict]:
    """Load Public OOD-01 sections.jsonl; refuse any non-public source."""
    p = Path(path)
    if not p.is_file():
        raise _refuse(f'public sections file missing: {p}')
    out: dict[tuple[str, str], dict] = {}
    with p.open('r', encoding='utf-8') as fh:
        for line_no, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            obj = json.loads(raw)
            src = obj.get('source')
            if src not in PUBLIC_SOURCES:
                raise _refuse(f'non-public section at line {line_no}: source={src!r}')
            key = (str(obj['doc']), str(obj['section']))
            if key in out:
                raise _refuse(f'duplicate public section key {key}')
            paras = [list(para['frame']) for para in obj['paragraphs']]
            if any(len(f) == 0 for f in paras):
                raise _refuse(f'empty paragraph in public section {key}')
            out[key] = {
                'doc': key[0],
                'section': key[1],
                'heading': str(obj.get('heading') or ''),
                'source': src,
                'paragraphs': paras,
            }
    if not out:
        raise _refuse('public sections.jsonl is empty')
    return out


def _read_doc_ids_only_jsonl(path: Path, label: str) -> set[str]:
    """Read ONLY the 'doc' string field from a JSONL file (NEVER touches text, roles, or marks)."""
    p = Path(path)
    if not p.is_file():
        raise _refuse(f'{label} is missing')
    docs: set[str] = set()
    with p.open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            obj = json.loads(raw)
            docs.add(str(obj['doc']))
    if not docs:
        raise _refuse(f'{label} contains no doc IDs')
    return docs


def _check_isolation(at: At, pub_docs: set[str]) -> dict:
    """Assert 0 doc-ID overlap with test_half (29), private discovery (24 & 33), and MV-33 (7)."""
    mv40_doc = mtm._load_json(at.mv40_freeze, 'mv40/freeze.json')
    test_order = (mv40_doc.get('test') or {}).get('order') or []
    test_half_docs = {str(s['section'][0]) for s in test_order}
    if not test_half_docs:
        raise _refuse('mv40/freeze.json missing test.order')

    mv40_disc_order = (mv40_doc.get('discovery') or {}).get('order') or []
    mv40_disc_docs = {str(s['section'][0]) for s in mv40_disc_order}

    disc24_docs = _read_doc_ids_only_jsonl(at.table_discovery, 'mv134/table-discovery.jsonl')

    mv33_doc = mtm._load_json(at.mv33_freeze, 'mv33/freeze.json')
    mv33_docs = {str(s['key'][0]) for s in (mv33_doc.get('sections') or [])}
    if not mv33_docs:
        raise _refuse('mv33/freeze.json missing sections')

    th_ov = len(pub_docs & test_half_docs)
    disc24_ov = len(pub_docs & disc24_docs)
    disc33_ov = len(pub_docs & mv40_disc_docs)
    mv33_ov = len(pub_docs & mv33_docs)

    if th_ov != 0:
        raise _refuse(f'Public OOD-01 overlaps locked test_half by {th_ov} doc(s)')
    if disc24_ov != 0 or disc33_ov != 0:
        raise _refuse(f'Public OOD-01 overlaps private discovery by {max(disc24_ov, disc33_ov)} doc(s)')
    if mv33_ov != 0:
        raise _refuse(f'Public OOD-01 overlaps MV-33 by {mv33_ov} doc(s)')

    return {
        'public_docs': len(pub_docs),
        'test_half_docs_checked': len(test_half_docs),
        'discovery_docs_checked': len(disc24_docs),
        'mv40_discovery_docs_checked': len(mv40_disc_docs),
        'mv33_docs_checked': len(mv33_docs),
        'test_half_overlap': th_ov,
        'discovery_overlap': disc24_ov,
        'mv40_discovery_overlap': disc33_ov,
        'mv33_overlap': mv33_ov,
    }


def _assert_no_corpus_leakage(public_sections: dict[tuple[str, str], dict]) -> None:
    """Refuse if any >= 4-word Public OOD-01 sentence appears in prompt header or synthetic cases."""
    invented_blob = ' ' + d132.text_key('\n'.join([
        _PROMPT_HEADER,
        *(s for c in SYNTHETIC_CASES for p in c['paragraphs'] for s in p),
    ])) + ' '
    for sec in public_sections.values():
        for para in sec['paragraphs']:
            for s in para:
                k = d132.text_key(s)
                if len(k.split()) >= 4 and f' {k} ' in invented_blob:
                    raise _refuse('corpus sentence leakage detected in prompt header or synthetic cases')


def _locate_local_sent_idx(paragraphs: list[list[str]], orig_sent_idx: int) -> tuple[int, int]:
    """Map section-level 0-based sentence index to (para_idx, local_idx)."""
    cur = 0
    for p_idx, para in enumerate(paragraphs):
        plen = len(para)
        if orig_sent_idx < cur + plen:
            return p_idx, orig_sent_idx - cur
        cur += plen
    raise _refuse(f'orig_sent_idx {orig_sent_idx} out of range for section')


def _build_manifest(at: At) -> dict:
    """Verify pinned SHA-256s, isolation, and build the deterministic Public OOD-01 manifest."""
    paths = _pinned_paths(at)
    upstream_sha256: dict[str, str] = {}
    for key, path in paths.items():
        if not path.is_file():
            raise _refuse(f'pinned input {key} is missing: {path}')
        digest = mtm._sha256_file(path)
        upstream_sha256[key] = digest
        if at.expected_sha256 is not None and key in at.expected_sha256:
            want = at.expected_sha256[key]
            if digest != want:
                raise _refuse(f'pinned input {key} sha256 {digest} != expected {want}')

    public_sections = _load_public_sections(at.ood_sections)
    _assert_no_corpus_leakage(public_sections)

    # Verify table-public rows are all public
    pub_table_docs: set[str] = set()
    with Path(at.table_public).open('r', encoding='utf-8') as fh:
        for line_no, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            obj = json.loads(raw)
            if obj.get('source') not in PUBLIC_SOURCES:
                raise _refuse(f'non-public row in table-public.jsonl line {line_no}')
            pub_table_docs.add(str(obj['doc']))

    pub_sec_docs = {k[0] for k in public_sections}
    isolation = _check_isolation(at, pub_sec_docs | pub_table_docs)

    # Exact MV-142--MV-145 Part B teacher-agreed eligible multi-paragraph sections
    records = mv142._load_split_records(at.ood_sections, at.table_public, has_folds=False, label='public_ood')
    eligible_sections, elig_keys = mv145._build_aligned_eligible(records)
    intruders = mv145._sample_intruders(eligible_sections, seed=INTRUDER_SEED)

    slot_rng = np.random.default_rng(SLOT_SEED)
    perturbed_items: list[dict] = []
    clean_items: list[dict] = []

    displayed_paras_total = 0
    displayed_sents_total = 0

    for idx, (sec_key, paras_elig) in enumerate(eligible_sections):
        sec_obj = public_sections[sec_key]
        full_paras = sec_obj['paragraphs']
        p_src, intr_idx, p_dest = intruders[sec_key]
        orig_sent_idx = int(paras_elig[p_src][intr_idx]['sentence'])
        found_p_src, src_local_idx = _locate_local_sent_idx(full_paras, orig_sent_idx)
        if found_p_src != p_src:
            raise _refuse(f'paragraph index mismatch for {sec_key}: {found_p_src} != {p_src}')

        target_len = len(full_paras[p_dest])
        insert_slot = int(slot_rng.integers(0, target_len + 1))

        pert_paras, reloc_meta = apply_relocation(
            full_paras,
            p_src=p_src,
            src_local_idx=src_local_idx,
            p_dest=p_dest,
            insert_slot=insert_slot,
        )
        pert_disp = render_section_display(pert_paras)
        clean_disp = render_section_display(full_paras)

        displayed_paras_total += clean_disp['n_paragraphs']
        displayed_sents_total += clean_disp['n_sentences']

        perturbed_items.append({
            'item_id': f'main-p-{idx:03d}',
            'kind': 'perturbed',
            'doc': sec_key[0],
            'section': sec_key[1],
            'source': sec_obj['source'],
            'n_paragraphs': pert_disp['n_paragraphs'],
            'n_sentences': pert_disp['n_sentences'],
            'para_sentence_counts': pert_disp['para_sentence_counts'],
            'orig_sent_idx': orig_sent_idx,
            'orig_p_src': int(p_src),
            'src_local_idx': int(src_local_idx),
            'orig_p_dest': int(p_dest),
            **reloc_meta,
        })
        clean_items.append({
            'item_id': f'main-c-{idx:03d}',
            'kind': 'clean',
            'doc': sec_key[0],
            'section': sec_key[1],
            'source': sec_obj['source'],
            'n_paragraphs': clean_disp['n_paragraphs'],
            'n_sentences': clean_disp['n_sentences'],
            'para_sentence_counts': clean_disp['para_sentence_counts'],
            'planted_display_sid': None,
            'planted_current_pid': None,
            'true_home_pid': None,
            'insert_slot': None,
            'slot_bucket': None,
        })

    # Deterministic blind randomized presentation order over the 362 main items
    all_main = perturbed_items + clean_items
    shuf_rng = np.random.default_rng(SHUFFLE_SEED)
    perm = shuf_rng.permutation(len(all_main))
    main_items = [all_main[int(i)] for i in perm]

    # Deterministic 30 repeat items (15 perturbed + 15 clean)
    n_rep = int(at.n_repeats_per_kind)
    if n_rep > len(perturbed_items) or n_rep > len(clean_items):
        raise _refuse(f'n_repeats_per_kind={n_rep} exceeds available sections ({len(perturbed_items)})')
    rep_rng = np.random.default_rng(REPEAT_SEED)
    p_rep_idx = sorted(int(i) for i in rep_rng.choice(len(perturbed_items), size=n_rep, replace=False))
    c_rep_idx = sorted(int(i) for i in rep_rng.choice(len(clean_items), size=n_rep, replace=False))
    repeat_items = [
        {'item_id': f"rep-{perturbed_items[i]['item_id']}", 'ref_item_id': perturbed_items[i]['item_id'], 'kind': 'perturbed'}
        for i in p_rep_idx
    ] + [
        {'item_id': f"rep-{clean_items[i]['item_id']}", 'ref_item_id': clean_items[i]['item_id'], 'kind': 'clean'}
        for i in c_rep_idx
    ]

    slot_counts = Counter(item['slot_bucket'] for item in perturbed_items)
    elig_docs = sorted({k[0] for k, _ in eligible_sections})

    counts = {
        'public_docs_total': len(pub_sec_docs),
        'public_docs_with_eligible_sections': len(elig_docs),
        'eligible_sections': len(eligible_sections),
        'eligible_paragraphs_part_b': sum(len(p) for _, p in eligible_sections),
        'eligible_sentences_part_b': len(elig_keys),
        'displayed_paragraphs_per_arm': displayed_paras_total,
        'displayed_sentences_per_arm': displayed_sents_total,
        'main_perturbed': len(perturbed_items),
        'main_clean': len(clean_items),
        'main_total': len(main_items),
        'repeat_perturbed': n_rep,
        'repeat_clean': n_rep,
        'repeat_items': len(repeat_items),
        'synthetic_cases': len(SYNTHETIC_CASES),
        'total_calls_per_reader': len(SYNTHETIC_CASES) + len(main_items) + len(repeat_items),
        'slot_buckets': {k: int(slot_counts.get(k, 0)) for k in ('start', 'middle', 'end')},
    }

    return {
        'upstream_sha256': upstream_sha256,
        'isolation': isolation,
        'counts': counts,
        'main_items': main_items,
        'repeat_items': repeat_items,
        'manifest_sha256': d132._sha(d132._json_bytes({'main_items': main_items, 'repeat_items': repeat_items})),
    }


def _unload_cmd(model_id: str, label: str) -> str:
    return (
        f'/work/gpuqueue/bin/gq run -c llm={model_id} -e 1m -n "embed-write MV-146 {label} unload" -- '
        'bash -c \''
        'n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1"); '
        '[ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }; '
        '. /work/gpuqueue/.env; '
        'printf "header = \\"Authorization: Bearer %s\\"\\n" "$LLAMASWAP_API_KEY" | '
        f'curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"\' _ {model_id}'
    )


def _step2_commands(out: Path) -> dict[str, str]:
    q_model = MODELS['qwen']
    g_model = MODELS['gemma']
    return {
        'verify_freeze': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-146 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
            'PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze --out {out}'
        ),
        'read_qwen': (
            f'/work/gpuqueue/bin/gq run -c llm={q_model} -e 45m -n "embed-write MV-146 Step 2 read-qwen" -- '
            'env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} read-qwen --out {out} --model {q_model}'
        ),
        'unload_qwen': _unload_cmd(q_model, 'qwen'),
        'read_gemma': (
            f'/work/gpuqueue/bin/gq run -c llm={g_model} -e 45m -n "embed-write MV-146 Step 2 read-gemma" -- '
            'env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} read-gemma --out {out} --model {g_model}'
        ),
        'unload_gemma': _unload_cmd(g_model, 'gemma'),
        'score': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-146 Step 2 score" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
            'PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} score --out {out}'
        ),
        'verify_freeze_step2': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-146 verify-freeze step2" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
            'PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze --allow-step2 --out {out}'
        ),
    }


def _seeds_dict() -> dict[str, int]:
    return {
        'intruder': INTRUDER_SEED,
        'slot': SLOT_SEED,
        'shuffle': SHUFFLE_SEED,
        'repeat': REPEAT_SEED,
        'boot_qwen': BOOT_SEED_QWEN,
        'boot_gemma': BOOT_SEED_GEMMA,
        'boot_consensus': BOOT_SEED_CONSENSUS,
        'boot_desc': BOOT_SEED_DESC,
    }


def _freeze_body(at: At) -> dict:
    manifest = _build_manifest(at)
    return {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'version': VERSION,
        'provisional': True,
        'not_g05_pass': True,
        'disclaimer': DISCLAIMER,
        'step2_run': False,
        'llm_calls_made': 0,
        'cloud_spend_usd': 0.0,
        'models': MODELS,
        'decoding': DECODING,
        'bootstrap_draws': BOOTSTRAP_DRAWS,
        'seeds': _seeds_dict(),
        'validity_bars': VALIDITY_BARS,
        'operational_bars': {
            'g05_min_precision': G05_MIN_PRECISION,
            'g05_min_recall': G05_MIN_RECALL,
            'g05_max_ff_clean_per_doc': G05_MAX_FF_CLEAN_PER_DOC,
            'partial_min_r_exact_ci_lo': PARTIAL_MIN_R_EXACT_CI_LO,
            'partial_min_p_op_ci_lo': PARTIAL_MIN_P_OP_CI_LO,
        },
        'isolation': manifest['isolation'],
        'counts': manifest['counts'],
        'upstream_sha256': manifest['upstream_sha256'],
        'code_sha256': _code_hashes(),
        'prompt_sha256': _prompt_hashes(),
        'manifest_sha256': manifest['manifest_sha256'],
        'verdict_rules': VERDICT_RULES,
        'step2_commands': _step2_commands(Path(at.out)),
        'main_items': manifest['main_items'],
        'repeat_items': manifest['repeat_items'],
        'synthetic_cases': SYNTHETIC_CASES,
    }


def freeze(at: At = PRODUCTION) -> dict:
    """Execute MV-146 Step 1 blind freeze (pure CPU, ZERO LLM calls, 1 file only)."""
    out = Path(at.out)
    resolved_out = out.resolve()
    if resolved_out.is_relative_to(REPO) and not resolved_out.is_relative_to(REPO / 'output'):
        raise _refuse('output folder must lie outside tracked repository files (use output/...)')
    frz_path = out / 'freeze.json'
    if frz_path.exists():
        raise _refuse('freeze.json already exists')
    if out.exists() and any(out.iterdir()):
        raise _refuse(f'output folder {out} is non-empty before freeze')

    body = _freeze_body(at)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    mtm._atomic_json(frz_path, body)
    files = sorted(p.name for p in out.iterdir())
    if set(files) != STEP1_FILES:
        raise _refuse(f'unexpected files in {out}: {files}')
    return {
        'ok': True,
        'row': ROW,
        'gate': GATE,
        'out': str(out),
        'files': files,
        'freeze_sha256': mtm._sha256_file(frz_path),
        'manifest_sha256': body['manifest_sha256'],
        'prompt_sha256': body['prompt_sha256'],
        'code_sha256': body['code_sha256'],
        'upstream_sha256': body['upstream_sha256'],
        'isolation': body['isolation'],
        'counts': body['counts'],
        'step2_run': False,
        'llm_calls_made': 0,
        'cloud_spend_usd': 0.0,
    }


def verify_freeze(at: At = PRODUCTION, *, allow_step2: bool = False) -> dict:
    """Fail-closed verification of MV-146 Step 1 freeze (pure CPU, ZERO LLM calls)."""
    out = Path(at.out)
    frz_path = out / 'freeze.json'
    if not frz_path.is_file():
        raise _refuse('freeze.json is missing')
    files = sorted(p.name for p in out.iterdir())
    allowed = STEP2_ALLOWED_FILES if allow_step2 else STEP1_FILES
    unexpected = sorted(set(files) - allowed)
    if unexpected:
        raise _refuse(f'unexpected file(s) in {out}: {unexpected}')

    stored = mtm._load_json(frz_path, 'mv146/freeze.json')
    if stored.get('row') != ROW or stored.get('gate') != GATE:
        raise _refuse('freeze.json row/gate mismatch')
    if stored.get('step2_run') is not False or stored.get('llm_calls_made') != 0:
        raise _refuse('freeze.json blindness flags violated')

    current = _freeze_body(at)
    if stored != current:
        diffs = [k for k in sorted(set(stored) | set(current)) if stored.get(k) != current.get(k)]
        raise _refuse(f'freeze.json drift detected in section(s): {diffs}')

    return {
        'ok': True,
        'row': ROW,
        'gate': GATE,
        'out': str(out),
        'files': files,
        'freeze_sha256': mtm._sha256_file(frz_path),
        'manifest_sha256': stored['manifest_sha256'],
        'isolation': stored['isolation'],
        'counts': stored['counts'],
        'step2_run': False,
        'llm_calls_made': 0,
    }


# --- Step 2: Resumable local-LLM readers (NEVER called in Step 1) ------------------------------------------------

def _reader_journal_path(at: At, reader: str) -> Path:
    if reader not in MODELS:
        raise _refuse(f'unknown reader {reader!r}')
    return Path(at.out) / f'{reader}_reads.jsonl'


def _check_model(reader: str, model: str | None) -> str:
    if reader not in MODELS:
        raise _refuse(f'unknown reader {reader!r}')
    want = MODELS[reader]
    env_model = os.environ.get('GQ_MODEL')
    chosen = model or env_model or want
    if chosen != want:
        raise _refuse(f'model {chosen!r} != pinned {want!r} for reader {reader!r} (D-142)')
    if env_model and env_model != want:
        raise _refuse(f'GQ_MODEL={env_model!r} != pinned {want!r} for reader {reader!r} (D-142)')
    return chosen


def _load_reads_jsonl(path: Path, expected_model: str) -> dict[str, dict]:
    records: dict[str, dict] = {}
    if not path.is_file():
        return records
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        m = obj.get('model')
        if m is not None and m != expected_model:
            raise _refuse(f'{path.name} contains model {m!r} != pinned {expected_model!r}')
        if obj.get('type') == 'record':
            records[str(obj['item_id'])] = obj
    return records


def _append_jsonl(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as fh:
        fh.write(json.dumps(obj, ensure_ascii=False) + '\n')


def _render_manifest_item(item: dict, public_sections: dict[tuple[str, str], dict]) -> dict:
    sec_key = (item['doc'], item['section'])
    sec_obj = public_sections[sec_key]
    full_paras = sec_obj['paragraphs']
    if item['kind'] == 'perturbed':
        paras, meta = apply_relocation(
            full_paras,
            p_src=int(item['orig_p_src']),
            src_local_idx=int(item['src_local_idx']),
            p_dest=int(item['orig_p_dest']),
            insert_slot=int(item['insert_slot']),
        )
        if meta['planted_display_sid'] != item['planted_display_sid']:
            raise _refuse(f"display SID drift on {item['item_id']}")
    else:
        paras = full_paras
    rendered = render_section_display(paras)
    if rendered['para_sentence_counts'] != item['para_sentence_counts']:
        raise _refuse(f"paragraph sentence count drift on {item['item_id']}")
    rendered['heading'] = sec_obj['heading']
    rendered['source'] = sec_obj['source']
    return rendered


def _ask_one(
    client,
    model: str,
    prompt: str,
    *,
    valid_sids: set[str],
    valid_pids: set[str],
    sid_to_pid: dict[str, str],
    pause: float = 0.0,
) -> tuple[dict | None, int, float]:
    total_sec = 0.0
    for attempt in range(1, DECODING['attempts'] + 1):
        try:
            reply = client.chat(
                model,
                prompt,
                max_tokens=DECODING['max_tokens'],
                timeout=DECODING['timeout_seconds'],
            )
            total_sec += float(reply.get('seconds') or 0.0)
            parsed = parse_reply(
                reply.get('text'),
                valid_sids=valid_sids,
                valid_pids=valid_pids,
                sid_to_pid=sid_to_pid,
            )
            if parsed is not None:
                return parsed, attempt, total_sec
        except Exception:
            pass
        if pause > 0 and attempt < DECODING['attempts']:
            time.sleep(pause)
    return None, DECODING['attempts'], total_sec


def read_reader(
    at: At,
    reader: str,
    *,
    model: str | None = None,
    client=None,
    pause: float = 0.5,
) -> dict:
    """Step 2: resumable append-only reader pass over all 408 items (16 synthetic + 362 main + 30 repeats)."""
    pinned_model = _check_model(reader, model)
    vf = verify_freeze(at, allow_step2=True)
    lease = d114._active_lease_id()
    if not lease:
        raise _refuse('an active gq lease is required for Step 2')

    frz = mtm._load_json(Path(at.out) / 'freeze.json', 'mv146/freeze.json')
    public_sections = _load_public_sections(at.ood_sections)
    jpath = _reader_journal_path(at, reader)
    done = _load_reads_jsonl(jpath, pinned_model)

    _append_jsonl(jpath, {
        'type': 'header',
        'row': ROW,
        'reader': reader,
        'model': pinned_model,
        'lease_id': lease,
        'freeze_sha256': vf['freeze_sha256'],
    })

    client = client or d114.LocalClient()
    main_by_id = {item['item_id']: item for item in frz['main_items']}

    # Ordered queue: 16 synthetic -> 362 main (shuffled) -> 30 repeats
    jobs: list[tuple[str, str, dict]] = []
    for c in frz['synthetic_cases']:
        jobs.append(('synthetic', c['item_id'], c))
    for item in frz['main_items']:
        jobs.append(('main', item['item_id'], item))
    for rep in frz['repeat_items']:
        jobs.append(('repeat', rep['item_id'], main_by_id[rep['ref_item_id']]))

    ran = 0
    parsed_new = 0
    for stage, item_id, spec in jobs:
        if item_id in done:
            continue
        if stage == 'synthetic':
            rendered = render_section_display(spec['paragraphs'])
            heading = spec['heading']
            source = spec['source']
        else:
            rendered = _render_manifest_item(spec, public_sections)
            heading = rendered['heading']
            source = rendered['source']
        prompt = build_prompt(heading, rendered['display_text'], source)
        parsed, attempts, secs = _ask_one(
            client,
            pinned_model,
            prompt,
            valid_sids=rendered['valid_sids'],
            valid_pids=rendered['valid_pids'],
            sid_to_pid=rendered['sid_to_pid'],
            pause=pause,
        )
        rec = {
            'type': 'record',
            'stage': stage,
            'item_id': item_id,
            'reader': reader,
            'model': pinned_model,
            'attempts': attempts,
            'seconds': round(secs, 3),
            'status': 'ok' if parsed is not None else 'unparsed',
            'parsed': parsed,
        }
        _append_jsonl(jpath, rec)
        done[item_id] = rec
        ran += 1
        if parsed is not None:
            parsed_new += 1

    total_parsed = sum(1 for _, iid, _ in jobs if (done.get(iid) or {}).get('parsed') is not None)
    return {
        'ok': True,
        'reader': reader,
        'model': pinned_model,
        'lease_id': lease,
        'journal': str(jpath),
        'total_items': len(jobs),
        'new': ran,
        'new_parsed': parsed_new,
        'total_parsed': total_parsed,
    }


# --- Validity, whole-document cluster bootstrap, scoring, and exhaustive D-180 verdicts --------------------------

def compute_reader_validity(
    *,
    syn_total: int,
    syn_parsed: int,
    syn_correct: int,
    main_total: int,
    main_parsed: int,
    rep_total: int,
    rep_parsed_both: int,
    rep_agree: int,
) -> dict:
    """Apply all 5 exact unrounded D-180 per-reader validity bars using exact Fractions."""
    bar_syn_parsed = Fraction(VALIDITY_BARS['synthetic_parsed_min_frac'])
    bar_syn_acc = Fraction(VALIDITY_BARS['synthetic_accuracy_min'])
    bar_main_parsed = Fraction(VALIDITY_BARS['main_parsed_min'])
    bar_rep_parsed = Fraction(VALIDITY_BARS['repeat_parsed_min_frac'])
    bar_rep_agree = Fraction(VALIDITY_BARS['repeat_agreement_min'])

    syn_parsed_rate = Fraction(syn_parsed, syn_total) if syn_total > 0 else None
    syn_acc = Fraction(syn_correct, syn_total) if syn_total > 0 else None
    main_parsed_rate = Fraction(main_parsed, main_total) if main_total > 0 else None
    rep_parsed_rate = Fraction(rep_parsed_both, rep_total) if rep_total > 0 else None
    rep_agree_rate = Fraction(rep_agree, rep_parsed_both) if rep_parsed_both > 0 else None

    failed: list[str] = []
    if syn_parsed_rate is None or syn_parsed_rate < bar_syn_parsed:
        failed.append('synthetic_parsed_below_15_of_16')
    if syn_acc is None or syn_acc < bar_syn_acc:
        failed.append('synthetic_accuracy_below_0.85')
    if main_parsed_rate is None or main_parsed_rate < bar_main_parsed:
        failed.append('main_parsed_below_0.95')
    if rep_parsed_rate is None or rep_parsed_rate < bar_rep_parsed:
        failed.append('repeat_parsed_below_29_of_30')
    if rep_agree_rate is None or rep_agree_rate < bar_rep_agree:
        failed.append('repeat_agreement_below_0.85')

    return {
        'valid': not failed,
        'failed_bars': failed,
        'synthetic_total': syn_total,
        'synthetic_parsed': syn_parsed,
        'synthetic_parsed_rate': float(syn_parsed_rate) if syn_parsed_rate is not None else None,
        'synthetic_correct': syn_correct,
        'synthetic_accuracy': float(syn_acc) if syn_acc is not None else None,
        'main_total': main_total,
        'main_parsed': main_parsed,
        'main_parsed_rate': float(main_parsed_rate) if main_parsed_rate is not None else None,
        'repeat_total': rep_total,
        'repeat_parsed_both': rep_parsed_both,
        'repeat_parsed_rate': float(rep_parsed_rate) if rep_parsed_rate is not None else None,
        'repeat_agree': rep_agree,
        'repeat_decision_agreement': float(rep_agree_rate) if rep_agree_rate is not None else None,
    }


def evaluate_verdicts(
    *,
    qwen_valid: bool,
    gemma_valid: bool,
    arms: dict[str, dict],
) -> dict[str, str]:
    """Apply exhaustive pre-registered D-180 verdicts in strict order (unrounded, fail-closed on NaN/None)."""
    if qwen_valid and gemma_valid:
        validity_verdict = 'both_readers_valid'
        valid_arm_names = ('qwen_slow', 'gemma_slow', 'two_reader_consensus')
    elif qwen_valid or gemma_valid:
        validity_verdict = 'one_reader_valid'
        valid_arm_names = ('qwen_slow',) if qwen_valid else ('gemma_slow',)
    else:
        return {
            'reader_validity_verdict': 'neither_reader_valid',
            'slow_operational_bar_verdict': 'not_measured',
        }

    def _ge(val: object, bar: float) -> bool:
        return _is_finite_num(val) and float(val) >= bar

    def _le(val: object, bar: float) -> bool:
        return _is_finite_num(val) and float(val) <= bar

    def _gt(val: object, bar: float) -> bool:
        return _is_finite_num(val) and float(val) > bar

    clears_g05 = False
    partial_sig = False
    for name in valid_arm_names:
        m = arms.get(name) or {}
        if (
            _ge(m.get('p_op'), G05_MIN_PRECISION)
            and _ge(m.get('r_exact'), G05_MIN_RECALL)
            and _le(m.get('ff_clean_per_doc'), G05_MAX_FF_CLEAN_PER_DOC)
        ):
            clears_g05 = True
        if (
            _gt(m.get('r_exact_ci_lo'), PARTIAL_MIN_R_EXACT_CI_LO)
            and _gt(m.get('p_op_ci_lo'), PARTIAL_MIN_P_OP_CI_LO)
        ):
            partial_sig = True

    if clears_g05:
        bar_verdict = 'slow_clears_g05_bar'
    elif partial_sig:
        bar_verdict = 'slow_partial_signal'
    else:
        bar_verdict = 'slow_insufficient_for_g05'

    return {
        'reader_validity_verdict': validity_verdict,
        'slow_operational_bar_verdict': bar_verdict,
    }


def _cluster_bootstrap_ratio_vec(
    num_doc: np.ndarray,
    den_doc: np.ndarray,
    weights: np.ndarray,
) -> dict:
    """Point estimate + linear 95% CI from pre-drawn whole-document bootstrap weights."""
    tot_den = float(den_doc.sum())
    point = float(num_doc.sum() / tot_den) if tot_den > 0.0 else None
    b_num = weights @ num_doc
    b_den = weights @ den_doc
    with np.errstate(divide='ignore', invalid='ignore'):
        vals = np.where(b_den > 0.0, b_num / b_den, np.nan)
    finite = vals[np.isfinite(vals)]
    draws = int(weights.shape[0])
    undef = draws - int(len(finite))
    if len(finite) == 0:
        ci_lo, ci_hi = None, None
    else:
        q = np.quantile(finite, [0.025, 0.975], method='linear')
        ci_lo, ci_hi = float(q[0]), float(q[1])
    return {
        'figure': point,
        'ci_lo': ci_lo,
        'ci_hi': ci_hi,
        'draws': draws,
        'draws_undefined': undef,
    }


def _evaluate_arm(
    main_items: list[dict],
    decisions: dict[str, tuple[bool, str | None, str | None]],
    *,
    all_docs: list[str],
    bootstrap_draws: int,
    bootstrap_seed: int,
    union_preds: tuple[dict[str, dict | None], dict[str, dict | None]] | None = None,
) -> dict:
    """Compute operational metrics, slot_bucket breakdown, and whole-doc cluster bootstrap CIs."""
    n_docs = len(all_docs)
    doc_to_idx = {d: i for i, d in enumerate(all_docs)}

    tp_doc = np.zeros(n_docs, dtype=np.float64)
    tp_home_doc = np.zeros(n_docs, dtype=np.float64)
    fp_wrong_doc = np.zeros(n_docs, dtype=np.float64)
    fp_clean_doc = np.zeros(n_docs, dtype=np.float64)
    n_pert_doc = np.zeros(n_docs, dtype=np.float64)
    ones_doc = np.ones(n_docs, dtype=np.float64)

    buckets: dict[str, dict[str, int]] = {
        b: {'n': 0, 'tp': 0, 'tp_home': 0, 'fp_wrong': 0}
        for b in ('start', 'middle', 'end')
    }

    for item in main_items:
        iid = item['item_id']
        d_i = doc_to_idx[item['doc']]
        if item['kind'] == 'perturbed':
            n_pert_doc[d_i] += 1.0
            b = item['slot_bucket']
            buckets[b]['n'] += 1
            if union_preds is not None:
                pa, pb = union_preds[0].get(iid), union_preds[1].get(iid)
                fa = bool(pa and pa['has_misplaced'])
                fb = bool(pb and pb['has_misplaced'])
                hit_a = fa and pa['sentence_id'] == item['planted_display_sid']
                hit_b = fb and pb['sentence_id'] == item['planted_display_sid']
                home_a = hit_a and pa['suggested_paragraph'] == item['true_home_pid']
                home_b = hit_b and pb['suggested_paragraph'] == item['true_home_pid']
                if hit_a or hit_b:
                    tp_doc[d_i] += 1.0
                    buckets[b]['tp'] += 1
                    if home_a or home_b:
                        tp_home_doc[d_i] += 1.0
                        buckets[b]['tp_home'] += 1
                elif fa or fb:
                    fp_wrong_doc[d_i] += 1.0
                    buckets[b]['fp_wrong'] += 1
            else:
                flagged, sid, pid = decisions.get(iid, (False, None, None))
                if flagged:
                    if sid == item['planted_display_sid']:
                        tp_doc[d_i] += 1.0
                        buckets[b]['tp'] += 1
                        if pid == item['true_home_pid']:
                            tp_home_doc[d_i] += 1.0
                            buckets[b]['tp_home'] += 1
                    else:
                        fp_wrong_doc[d_i] += 1.0
                        buckets[b]['fp_wrong'] += 1
        else:
            if union_preds is not None:
                pa, pb = union_preds[0].get(iid), union_preds[1].get(iid)
                if (pa and pa['has_misplaced']) or (pb and pb['has_misplaced']):
                    fp_clean_doc[d_i] += 1.0
            else:
                flagged, _, _ = decisions.get(iid, (False, None, None))
                if flagged:
                    fp_clean_doc[d_i] += 1.0

    rng = np.random.default_rng(bootstrap_seed)
    picks = rng.integers(0, n_docs, size=(bootstrap_draws, n_docs))
    weights = np.zeros((bootstrap_draws, n_docs), dtype=np.float64)
    for row_i in range(bootstrap_draws):
        np.add.at(weights[row_i], picks[row_i], 1.0)

    fp_total_doc = fp_clean_doc + fp_wrong_doc
    flagged_total_doc = tp_doc + fp_total_doc

    slot_summary = {
        b: {
            'n': v['n'],
            'tp': v['tp'],
            'tp_exact_and_home': v['tp_home'],
            'fp_wrong_sent': v['fp_wrong'],
            'r_exact': (v['tp'] / v['n']) if v['n'] > 0 else None,
            'r_exact_and_home': (v['tp_home'] / v['n']) if v['n'] > 0 else None,
        }
        for b, v in buckets.items()
    }

    return {
        'counts': {
            'n_docs': n_docs,
            'n_perturbed': int(n_pert_doc.sum()),
            'n_clean': sum(1 for item in main_items if item['kind'] == 'clean'),
            'tp': int(tp_doc.sum()),
            'tp_exact_and_home': int(tp_home_doc.sum()),
            'fp_clean': int(fp_clean_doc.sum()),
            'fp_wrong_sent_in_perturbed': int(fp_wrong_doc.sum()),
            'total_flagged': int(flagged_total_doc.sum()),
        },
        'r_exact': _cluster_bootstrap_ratio_vec(tp_doc, n_pert_doc, weights),
        'p_op': _cluster_bootstrap_ratio_vec(tp_doc, flagged_total_doc, weights),
        'ff_clean_per_doc': _cluster_bootstrap_ratio_vec(fp_clean_doc, ones_doc, weights),
        'ff_total_per_doc': _cluster_bootstrap_ratio_vec(fp_total_doc, ones_doc, weights),
        'r_exact_and_home': _cluster_bootstrap_ratio_vec(tp_home_doc, n_pert_doc, weights),
        'slot_bucket_breakdown': slot_summary,
    }


def _decisions_from_reader(
    recs: dict[str, dict],
    main_items: list[dict],
    *,
    high_conf_only: bool = False,
) -> dict[str, tuple[bool, str | None, str | None]]:
    out: dict[str, tuple[bool, str | None, str | None]] = {}
    for item in main_items:
        iid = item['item_id']
        parsed = (recs.get(iid) or {}).get('parsed')
        if parsed and parsed['has_misplaced']:
            if high_conf_only and parsed['confidence'] != 'high':
                out[iid] = (False, None, None)
            else:
                out[iid] = (True, parsed['sentence_id'], parsed['suggested_paragraph'])
        else:
            out[iid] = (False, None, None)
    return out


def _consensus_decisions(
    q_recs: dict[str, dict],
    g_recs: dict[str, dict],
    main_items: list[dict],
) -> dict[str, tuple[bool, str | None, str | None]]:
    out: dict[str, tuple[bool, str | None, str | None]] = {}
    for item in main_items:
        iid = item['item_id']
        qp = (q_recs.get(iid) or {}).get('parsed')
        gp = (g_recs.get(iid) or {}).get('parsed')
        if (
            qp and gp
            and qp['has_misplaced'] and gp['has_misplaced']
            and qp['sentence_id'] == gp['sentence_id']
        ):
            same_pid = qp['suggested_paragraph'] if qp['suggested_paragraph'] == gp['suggested_paragraph'] else None
            out[iid] = (True, qp['sentence_id'], same_pid)
        else:
            out[iid] = (False, None, None)
    return out


def _reader_validity_from_records(frz: dict, recs: dict[str, dict]) -> dict:
    syn_cases = frz['synthetic_cases']
    syn_parsed = 0
    syn_correct = 0
    for c in syn_cases:
        p = (recs.get(c['item_id']) or {}).get('parsed')
        if p is not None:
            syn_parsed += 1
            if c['kind'] == 'clean':
                if p['has_misplaced'] is False:
                    syn_correct += 1
            else:
                if p['has_misplaced'] is True and p['sentence_id'] == c['planted_display_sid']:
                    syn_correct += 1

    main_items = frz['main_items']
    main_parsed = sum(1 for item in main_items if (recs.get(item['item_id']) or {}).get('parsed') is not None)

    rep_items = frz['repeat_items']
    rep_parsed_both = 0
    rep_agree = 0
    for rep in rep_items:
        p1 = (recs.get(rep['ref_item_id']) or {}).get('parsed')
        p2 = (recs.get(rep['item_id']) or {}).get('parsed')
        if p1 is not None and p2 is not None:
            rep_parsed_both += 1
            if (p1['has_misplaced'], p1['sentence_id']) == (p2['has_misplaced'], p2['sentence_id']):
                rep_agree += 1

    return compute_reader_validity(
        syn_total=len(syn_cases),
        syn_parsed=syn_parsed,
        syn_correct=syn_correct,
        main_total=len(main_items),
        main_parsed=main_parsed,
        rep_total=len(rep_items),
        rep_parsed_both=rep_parsed_both,
        rep_agree=rep_agree,
    )


def score(at: At = PRODUCTION, *, bootstrap_draws: int = BOOTSTRAP_DRAWS) -> dict:
    """Step 2 (pure CPU): score qwen_reads.jsonl and gemma_reads.jsonl, write results.json."""
    vf = verify_freeze(at, allow_step2=True)
    frz = mtm._load_json(Path(at.out) / 'freeze.json', 'mv146/freeze.json')

    q_path = _reader_journal_path(at, 'qwen')
    g_path = _reader_journal_path(at, 'gemma')
    if not q_path.is_file() or not g_path.is_file():
        raise _refuse('both qwen_reads.jsonl and gemma_reads.jsonl must exist before score')

    q_recs = _load_reads_jsonl(q_path, MODELS['qwen'])
    g_recs = _load_reads_jsonl(g_path, MODELS['gemma'])

    validity = {
        'qwen': _reader_validity_from_records(frz, q_recs),
        'gemma': _reader_validity_from_records(frz, g_recs),
    }

    main_items = frz['main_items']
    all_docs = sorted({item['doc'] for item in main_items})

    q_dec = _decisions_from_reader(q_recs, main_items)
    g_dec = _decisions_from_reader(g_recs, main_items)
    cons_dec = _consensus_decisions(q_recs, g_recs, main_items)

    arms = {
        'qwen_slow': _evaluate_arm(
            main_items, q_dec, all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED_QWEN,
        ),
        'gemma_slow': _evaluate_arm(
            main_items, g_dec, all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED_GEMMA,
        ),
        'two_reader_consensus': _evaluate_arm(
            main_items, cons_dec, all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED_CONSENSUS,
        ),
    }

    q_parsed_map = {item['item_id']: (q_recs.get(item['item_id']) or {}).get('parsed') for item in main_items}
    g_parsed_map = {item['item_id']: (g_recs.get(item['item_id']) or {}).get('parsed') for item in main_items}

    descriptive_arms = {
        'qwen_high_confidence_only': _evaluate_arm(
            main_items,
            _decisions_from_reader(q_recs, main_items, high_conf_only=True),
            all_docs=all_docs,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=BOOT_SEED_DESC,
        ),
        'gemma_high_confidence_only': _evaluate_arm(
            main_items,
            _decisions_from_reader(g_recs, main_items, high_conf_only=True),
            all_docs=all_docs,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=BOOT_SEED_DESC,
        ),
        'two_reader_union': _evaluate_arm(
            main_items,
            {},
            all_docs=all_docs,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=BOOT_SEED_DESC,
            union_preds=(q_parsed_map, g_parsed_map),
        ),
    }

    verdict_inputs = {
        name: {
            'p_op': arm['p_op']['figure'],
            'r_exact': arm['r_exact']['figure'],
            'ff_clean_per_doc': arm['ff_clean_per_doc']['figure'],
            'r_exact_ci_lo': arm['r_exact']['ci_lo'],
            'p_op_ci_lo': arm['p_op']['ci_lo'],
        }
        for name, arm in arms.items()
    }
    verdicts = evaluate_verdicts(
        qwen_valid=validity['qwen']['valid'],
        gemma_valid=validity['gemma']['valid'],
        arms=verdict_inputs,
    )

    mv145_ref = None
    if Path(at.mv145_results).is_file():
        m145 = mtm._load_json(at.mv145_results, 'mv145/results.json')
        pub_fast = (((m145.get('splits') or {}).get('public_ood') or {}).get('arms') or {}).get('fast_oof_logistic')
        if isinstance(pub_fast, dict):
            mv145_ref = {
                'pr_auc': pub_fast.get('pr_auc'),
                'precision_at_r50': pub_fast.get('precision_at_r50'),
                'recall_at_r50': pub_fast.get('recall_at_r50'),
                'ff_per_doc_at_r50': pub_fast.get('ff_per_doc_at_r50'),
            }

    results_obj = {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'version': VERSION,
        'provisional': True,
        'not_g05_pass': True,
        'disclaimer': DISCLAIMER,
        'freeze_sha256': vf['freeze_sha256'],
        'code_sha256': _code_hashes(),
        'models': MODELS,
        'bootstrap_draws': bootstrap_draws,
        'seeds': _seeds_dict(),
        'isolation': vf['isolation'],
        'counts': vf['counts'],
        'cloud_spend_usd': 0.0,
        'validity': validity,
        'arms': arms,
        'descriptive_arms': descriptive_arms,
        'mv145_fast_oof_reference': mv145_ref,
        'verdicts': verdicts,
    }
    results_obj = json.loads(json.dumps(results_obj, allow_nan=False))
    res_path = Path(at.out) / 'results.json'
    mtm._atomic_json(res_path, results_obj)
    results_obj['results_sha256'] = mtm._sha256_file(res_path)
    return results_obj


# --- CLI ----------------------------------------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='MV-146 (D-180): Stage-1 slow-layer local-LLM cross-paragraph misplacement flagging.',
    )
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('freeze', 'verify-freeze', 'read-qwen', 'read-gemma', 'score'):
        sp = sub.add_parser(name)
        sp.add_argument('--out', type=Path, default=PRODUCTION.out)
        if name == 'verify-freeze':
            sp.add_argument('--allow-step2', action='store_true')
        if name in ('read-qwen', 'read-gemma'):
            sp.add_argument('--model', type=str, default=None)
        if name == 'score':
            sp.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    at = PRODUCTION._replace(out=args.out)
    if args.cmd == 'freeze':
        res = freeze(at)
    elif args.cmd == 'verify-freeze':
        res = verify_freeze(at, allow_step2=args.allow_step2)
    elif args.cmd == 'read-qwen':
        res = read_reader(at, 'qwen', model=args.model)
    elif args.cmd == 'read-gemma':
        res = read_reader(at, 'gemma', model=args.model)
    else:
        res = score(at, bootstrap_draws=args.bootstrap_draws)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
