"""MV-147 (D-181): Stage-1 two-layer (MV-145 fast-propose + local-LLM slow-verify)
cross-paragraph misplacement flagging and clean-section false-flag check on external Public OOD-01 (40 docs).

Reuses the exact Public OOD-01 section/sentence loading, frozen MV-145 5-feature fast scoring
primitives, MV-146 deterministic perturbed/clean section construction, and local llama-swap
JSON-client helpers from ``experiments/d179_mv145_operational_placement_flagging.py`` and
``experiments/d180_mv146_slow_placement_flagging.py`` without modifying any prior module.

Strictly LLM-built and provisional (D-034, D-023, D-039, D-050, D-069, D-081, D-089, D-102,
D-161, D-176, D-179, D-180, D-181): public OOD-01 text only, ``$0.00`` USD, zero retraining,
local ``c0.qwen3.8-27b-hq`` and ``c2.gemma-26b`` via ``gq`` with D-089 unloads, locked
``test_half`` (29 docs), private discovery (24/33 docs), and ``MV-33`` (7 docs) completely
untouched. No person judged a sentence, NOT a ``G-05`` pass, unwired by design, changes no
flag/gate/default.

Strict Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` NEVER call any local or remote
LLM, NEVER open or inspect any private discovery / ``test_half`` / ``MV-33`` sentence text, and
NEVER compute, store, print, or report any real-data fast-proposer recall ceiling or hit count
against planted intruders. Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv147-r313/freeze.json``.

Caller: its own command line, unwired in product code by design::

    python -m experiments.d181_mv147_two_layer_placement_verify freeze
    python -m experiments.d181_mv147_two_layer_placement_verify verify-freeze [--allow-step2]
    python -m experiments.d181_mv147_two_layer_placement_verify read-qwen [--model "$GQ_MODEL"]
    python -m experiments.d181_mv147_two_layer_placement_verify read-gemma [--model "$GQ_MODEL"]
    python -m experiments.d181_mv147_two_layer_placement_verify score

Memory: O(N) over 40 Public OOD-01 documents / 181 eligible sections (<100 MB RAM).
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import json
import math
import os
from pathlib import Path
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
from experiments import d180_mv146_slow_placement_flagging as mv146
from experiments import move_tagger_multi as mtm

ROW = 'MV-147'
GATE = 'd181_mv147_two_layer_placement_verify'
DECISION = 'D-181'
VERSION = 'd181-mv147-two-layer-placement-verify-v1'
REPO = Path(__file__).resolve().parents[1]

PUBLIC_SOURCES = mv146.PUBLIC_SOURCES
INVENTED_SOURCE = mv146.INVENTED_SOURCE
MARKS = tuple(mv145.MARKS)

# Exact D-142 card pinning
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
SHUFFLE_SEED = 147002
REPEAT_SEED = 147003
BOOT_SEED_QWEN_TOP1 = 147100
BOOT_SEED_GEMMA_TOP1 = 147101
BOOT_SEED_CONSENSUS_TOP1 = 147102
BOOT_SEED_QWEN_TOP2 = 147103
BOOT_SEED_GEMMA_TOP2 = 147104
BOOT_SEED_CONSENSUS_TOP2 = 147105
BOOT_SEED_DESC = 147106
BOOTSTRAP_DRAWS = 2000

N_REPEATS_PER_KIND = 15  # 15 perturbed-section candidates + 15 clean-section candidates = 30 repeats

PRIMARY_ARMS = (
    'qwen_top1',
    'gemma_top1',
    'consensus_top1',
    'qwen_top2',
    'gemma_top2',
    'consensus_top2',
)

# Exact D-181 validity & operational bars (unrounded)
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
    'mv146/freeze.json': '366755801a5b0702b75b0e365b5ba727d9390ca96d3971cab46401e66a1392d8',
    'mv145/results.json': '9b999b8b73a430f0e02ec897a972c2038e940c63d6ea4a93792d634e9f79fe99',
    'ood01/sections.jsonl': '9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc',
    'mv134/table-public.jsonl': '665f29fd790b0f57d6f99db3c4a081fbbd0542ee23e7a547e8e09c9344bde2c7',
    'mv141/predictions.npz': '50283f3a8488f3ae6922bcff2e5fb96b37287760323f3e761de36f6ac1ac9320',
    'mv141/score_meta.json': '8b2d34be3c531f61e0c7124240df272ed77f52e7eec5d1ffb081d1df14d79de7',
    'ood_rd04/ood_bge_vectors.npz': 'a6e18bdb3230a59ec91e480b9297f93cc164aeaa8da4e7f38a110658e36a14c4',
    'mv134/table-discovery.jsonl': '1c7eb69cb35ba4326d9809c795f2402a856661ad3163880ecc25afb64b1f3c9e',
    'mv40/freeze.json': 'dcb842787fd07815689e31095e7984c8f64a74a64ef4621620661181f7bc2588',
    'mv33/freeze.json': 'a6baae5f0973c22e0b95c72c83221c1b58390742d4a271b08ed08107cea32e7b',
}

DISCLAIMER = (
    'LLM-built and provisional (D-034, D-023, D-039, D-050, D-069, D-081, D-089, D-102, D-161, '
    'D-176, D-179, D-180, D-181): Public OOD-01 text only, $0.00 USD, zero retraining, local '
    'c0.qwen3.8-27b-hq and c2.gemma-26b via gq with D-089 unloads, locked test_half (29 docs), '
    'private discovery (24/33 docs), and MV-33 (7 docs) completely untouched. No person judged a '
    'sentence, NOT a G-05 pass, unwired by design, and changes no flag, gate, or default.'
)

VERDICT_RULES = {
    'verifier_validity_verdict': {
        'both_verifiers_valid': 'both qwen and gemma clear all 5 validity bars (unrounded)',
        'one_verifier_valid': 'exactly one of qwen or gemma clears all 5 validity bars (unrounded)',
        'neither_verifier_valid': 'neither verifier clears all 5 validity bars',
    },
    'two_layer_operational_bar_verdict': {
        'not_measured': 'neither_verifier_valid (zero valid primary arms)',
        'two_layer_clears_g05_bar': (
            'at least one valid primary arm (from qwen_top1, gemma_top1, consensus_top1, qwen_top2, '
            'gemma_top2, consensus_top2) clears P_op >= 0.70 AND R_exact >= 0.50 AND '
            'FF_clean_per_doc <= 1.0 on Public OOD-01'
        ),
        'two_layer_partial_signal': (
            'not two_layer_clears_g05_bar AND at least one valid primary arm achieves '
            'R_exact lower 95% CI > 0.30 AND P_op lower 95% CI > 0.50'
        ),
        'two_layer_insufficient_for_g05': 'otherwise',
    },
}

_REQUIRED_JSON_KEYS = frozenset({'is_misplaced', 'suggested_paragraph', 'confidence'})
_VALID_CONFIDENCES = frozenset({'high', 'medium', 'low'})
_CONF_RANK = {'high': 3, 'medium': 2, 'low': 1}


class At(NamedTuple):
    """All pinned input and output paths for MV-147. Only ``out`` is ever written."""
    out: Path
    mv146_freeze: Path
    mv145_results: Path
    ood_sections: Path
    table_public: Path
    mv141_predictions: Path
    mv141_score_meta: Path
    ood_bge_vectors: Path
    table_discovery: Path
    mv40_freeze: Path
    mv33_freeze: Path
    expected_sha256: dict[str, str] | None = DEFAULT_EXPECTED_SHA256
    n_repeats_per_kind: int = N_REPEATS_PER_KIND


PRODUCTION = At(
    out=mv122.MOVES / 'mv147-r313',
    mv146_freeze=mv122.MOVES / 'mv146-r313' / 'freeze.json',
    mv145_results=mv122.MOVES / 'mv145-r313' / 'results.json',
    ood_sections=Path('/work/embed-write/output/public-ood-eval/sections.jsonl'),
    table_public=mv122.MOVES / 'mv134-r313' / 'table-public.jsonl',
    mv141_predictions=mv122.MOVES / 'mv141-r313' / 'predictions.npz',
    mv141_score_meta=mv122.MOVES / 'mv141-r313' / 'score_meta.json',
    ood_bge_vectors=Path('/work/embed-write/output/public-ood-rd04/ood_bge_vectors.npz'),
    table_discovery=mv122.MOVES / 'mv134-r313' / 'table-discovery.jsonl',
    mv40_freeze=mv122.MOVES / 'mv40-r313' / 'freeze.json',
    mv33_freeze=mv122.MOVES / 'mv33-r313' / 'freeze.json',
)


def _refuse(msg: str) -> SystemExit:
    return SystemExit(f'refused: {msg}')


def _is_finite_num(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


# --- 16 code-authored synthetic candidate-verification mini-sections (8 clean + 8 misplaced, zero corpus text) ----

def _build_synthetic_cases() -> list[dict]:
    """Build 16 candidate-verification synthetic cases from MV-146's code-authored mini-sections."""
    cases: list[dict] = []
    # Deterministic varied candidate positions across P1 and P2 for the 8 clean cases
    clean_pick_sids = ('S2', 'S5', 'S1', 'S6', 'S3', 'S4', 'S2', 'S5')
    clean_idx = 0
    for base in mv146.SYNTHETIC_CASES:
        rendered = mv146.render_section_display(base['paragraphs'])
        is_pert = base['kind'] == 'perturbed'
        if is_pert:
            cand_sid = str(base['planted_display_sid'])
            cand_pid = str(base['planted_current_pid'])
            planted_sid: str | None = cand_sid
            home_pid: str | None = str(base['true_home_pid'])
            slot_bucket: str | None = str(base['slot_bucket'])
        else:
            cand_sid = clean_pick_sids[clean_idx]
            clean_idx += 1
            cand_pid = rendered['sid_to_pid'][cand_sid]
            planted_sid = None
            home_pid = None
            slot_bucket = None
        cases.append({
            'item_id': base['item_id'],
            'heading': base['heading'],
            'source': INVENTED_SOURCE,
            'is_perturbed': is_pert,
            'display_text': rendered['display_text'],
            'valid_pids': sorted(rendered['valid_pids']),
            'candidate_display_sid': cand_sid,
            'candidate_current_pid': cand_pid,
            'candidate_sentence_text': rendered['sentences_by_sid'][cand_sid],
            'planted_display_sid': planted_sid,
            'true_home_pid': home_pid,
            'slot_bucket': slot_bucket,
        })
    return cases


SYNTHETIC_CASES: list[dict] = _build_synthetic_cases()


# --- Focused blind candidate-verification prompt & strict 3-key JSON parser/validator -----------------------------

_PROMPT_HEADER = (
    'You are reviewing a single highlighted candidate sentence inside a multi-paragraph section '
    'from a document to judge whether that specific sentence is misplaced across paragraphs.\n\n'
    'Instructions:\n'
    '- Many candidate sentences fit fine in their current paragraph.\n'
    '- Return "is_misplaced": false (with "suggested_paragraph": null) UNLESS the highlighted '
    'candidate sentence clearly does not fit its current paragraph and clearly belongs in a '
    'different paragraph of this same section.\n'
    '- Minor stylistic issues, weak transitions, or ordinary topic shifts are NOT misplacements.\n'
    '- If the highlighted sentence is clearly misplaced into the wrong paragraph, return '
    '"is_misplaced": true and the "suggested_paragraph" (e.g. "P1") where it belongs '
    '(which MUST differ from its current paragraph).\n'
    '- Reply with ONLY a single valid JSON object matching this exact schema (no extra keys, '
    'no missing keys, no explanations):\n'
    '{\n'
    '  "is_misplaced": true_or_false,\n'
    '  "suggested_paragraph": "P#" or null,\n'
    '  "confidence": "high" | "medium" | "low"\n'
    '}'
)


def build_prompt(
    *,
    heading: str,
    display_text: str,
    candidate_display_sid: str,
    candidate_current_pid: str,
    candidate_sentence_text: str,
    source: str,
) -> str:
    """Build neutral candidate-verification prompt. Refuses non-public/non-invented sources."""
    if source not in (*PUBLIC_SOURCES, INVENTED_SOURCE):
        raise _refuse(f'only public or invented text may enter a prompt; got source={source!r}')
    heading_clean = ' '.join((heading or '(untitled)').split())
    cand_clean = ' '.join(str(candidate_sentence_text).split())
    return (
        f'{_PROMPT_HEADER}\n\n'
        f'Section heading: {heading_clean}\n\n'
        f'{display_text}\n\n'
        f'Candidate sentence to evaluate: {candidate_display_sid} (currently in {candidate_current_pid}):\n'
        f'"{cand_clean}"\n\n'
        'JSON response:'
    )


def parse_reply(
    text: str | None,
    *,
    valid_pids: set[str],
    candidate_current_pid: str,
) -> dict | None:
    """Strictly parse and validate the 3-key JSON schema; return normalized dict or None."""
    if not isinstance(text, str) or not text.strip():
        return None
    obj = mv146._extract_single_json_object(text)
    if not isinstance(obj, dict):
        return None
    if set(obj.keys()) != _REQUIRED_JSON_KEYS:
        return None

    is_m = obj['is_misplaced']
    pid = obj['suggested_paragraph']
    conf = obj['confidence']

    if type(is_m) is not bool:
        return None
    if not isinstance(conf, str) or conf not in _VALID_CONFIDENCES:
        return None

    if is_m is False:
        if pid is not None:
            return None
        return {
            'is_misplaced': False,
            'suggested_paragraph': None,
            'confidence': conf,
        }

    # is_m is True
    if not isinstance(pid, str) or pid not in valid_pids:
        return None
    if pid == candidate_current_pid:
        return None
    return {
        'is_misplaced': True,
        'suggested_paragraph': pid,
        'confidence': conf,
    }


# --- Blind fast-layer 5-feature scoring & deterministic top-2 candidate selection --------------------------------

def _section_arm_features(
    paras_by_pid: dict[int, list[dict]],
    arm_key: str,
) -> tuple[list[dict], np.ndarray, np.ndarray, np.ndarray]:
    """Compute (own_sim, margin, margin_sec_z) for every Part B eligible sentence in a section.

    Completely blind to perturbed/clean status: scores each sentence in its current paragraph
    using LOO own-paragraph centroid (when len(p) >= 2; 0.0 when len(p) == 1) vs max cosine
    similarity to every other eligible paragraph centroid in the section.
    """
    para_ids = sorted(p_id for p_id, recs in paras_by_pid.items() if recs)
    if len(para_ids) < 2:
        raise _refuse('section must contain at least 2 non-empty eligible paragraphs for fast scoring')
    para_sums = {
        p_id: np.sum([np.asarray(r['vectors'][arm_key], dtype=np.float64) for r in paras_by_pid[p_id]], axis=0)
        for p_id in para_ids
    }
    para_lens = {p_id: float(len(paras_by_pid[p_id])) for p_id in para_ids}

    ordered_recs: list[dict] = []
    own_sims: list[float] = []
    margins: list[float] = []
    for p_id in para_ids:
        for rec in paras_by_pid[p_id]:
            u_s = np.asarray(rec['vectors'][arm_key], dtype=np.float64)
            if para_lens[p_id] >= 2.0:
                own_centroid = (para_sums[p_id] - u_s) / (para_lens[p_id] - 1.0)
                own_sim = mv143._cosine_sim(u_s, own_centroid)
            else:
                own_sim = 0.0
            best_other = max(
                mv143._cosine_sim(u_s, para_sums[q] / para_lens[q])
                for q in para_ids
                if q != p_id
            )
            ordered_recs.append(rec)
            own_sims.append(own_sim)
            margins.append(best_other - own_sim)

    m_arr = np.asarray(margins, dtype=np.float64)
    m_mean = float(np.mean(m_arr))
    m_std = float(np.std(m_arr, ddof=0))
    if m_std <= 1e-12:
        z_arr = np.zeros_like(m_arr, dtype=np.float64)
    else:
        z_arr = (m_arr - m_mean) / m_std
    return ordered_recs, np.asarray(own_sims, dtype=np.float64), m_arr, z_arr


def select_top2_fast_candidates(
    paras_by_pid: dict[int, list[dict]],
    frozen_fit: dict,
) -> list[dict]:
    """Score Part B eligible sentences with the frozen MV-145 5-feature L2 logistic model and select top-2.

    Deterministic ranking: (-score, display_sent_idx). Asserts >= 2 eligible sentences.
    """
    recs_bge, bge_own, bge_margin, bge_z = _section_arm_features(paras_by_pid, 'bge_centered')
    recs_d161, d161_own, d161_margin, _ = _section_arm_features(paras_by_pid, 'roles_plus_marks')
    if len(recs_bge) != len(recs_d161):
        raise _refuse('sentence alignment mismatch between bge_centered and roles_plus_marks')
    if len(recs_bge) < 2:
        raise _refuse(f'eligible section has fewer than 2 eligible sentences ({len(recs_bge)})')

    X = np.column_stack([bge_margin, bge_own, bge_z, d161_margin, d161_own])
    scores = mv145._predict_fast_logistic(frozen_fit, X)
    if not np.all(np.isfinite(scores)):
        raise _refuse('non-finite fast logistic scores')

    ranked = sorted(
        zip(recs_bge, scores.tolist(), strict=True),
        key=lambda pair: (-float(pair[1]), int(pair[0]['display_sent_idx'])),
    )
    out: list[dict] = []
    for rank, (rec, sc) in enumerate(ranked[:2], 1):
        out.append({
            'fast_rank': rank,
            'fast_score': float(sc),
            'display_sent_idx': int(rec['display_sent_idx']),
            'display_sid': str(rec['display_sid']),
            'display_pid': str(rec['display_pid']),
        })
    return out


# --- Pinned paths, code closure, Public OOD-01 vector loading, isolation, and manifest construction --------------

def _pinned_paths(at: At) -> dict[str, Path]:
    return {
        'mv146/freeze.json': Path(at.mv146_freeze),
        'mv145/results.json': Path(at.mv145_results),
        'ood01/sections.jsonl': Path(at.ood_sections),
        'mv134/table-public.jsonl': Path(at.table_public),
        'mv141/predictions.npz': Path(at.mv141_predictions),
        'mv141/score_meta.json': Path(at.mv141_score_meta),
        'ood_rd04/ood_bge_vectors.npz': Path(at.ood_bge_vectors),
        'mv134/table-discovery.jsonl': Path(at.table_discovery),
        'mv40/freeze.json': Path(at.mv40_freeze),
        'mv33/freeze.json': Path(at.mv33_freeze),
    }


def _code_hashes() -> dict[str, str]:
    modules = (
        Path(__file__),
        Path(mv146.__file__),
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
    c = SYNTHETIC_CASES[0]
    sample_prompt = build_prompt(
        heading=c['heading'],
        display_text=c['display_text'],
        candidate_display_sid=c['candidate_display_sid'],
        candidate_current_pid=c['candidate_current_pid'],
        candidate_sentence_text=c['candidate_sentence_text'],
        source=INVENTED_SOURCE,
    )
    return {
        'prompt_template': d132._sha(sample_prompt.encode('utf-8')),
        'synthetic_cases': d132._sha(d132._json_bytes(SYNTHETIC_CASES)),
    }


def _check_isolation(at: At, pub_docs: set[str]) -> dict:
    """Assert 0 doc-ID overlap with test_half (29), private discovery (24 & 33), and MV-33 (7)."""
    mv40_doc = mtm._load_json(at.mv40_freeze, 'mv40/freeze.json')
    test_order = (mv40_doc.get('test') or {}).get('order') or []
    test_half_docs = {str(s['section'][0]) for s in test_order}
    if not test_half_docs:
        raise _refuse('mv40/freeze.json missing test.order')

    mv40_disc_order = (mv40_doc.get('discovery') or {}).get('order') or []
    mv40_disc_docs = {str(s['section'][0]) for s in mv40_disc_order}

    disc24_docs = mv146._read_doc_ids_only_jsonl(at.table_discovery, 'mv134/table-discovery.jsonl')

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
        *(c['display_text'] for c in SYNTHETIC_CASES),
    ])) + ' '
    for sec in public_sections.values():
        for para in sec['paragraphs']:
            for s in para:
                k = d132.text_key(s)
                if len(k.split()) >= 4 and f' {k} ' in invented_blob:
                    raise _refuse('corpus sentence leakage detected in prompt header or synthetic cases')


def _load_public_feature_records(at: At) -> list[dict]:
    """Load ONLY Public OOD-01 records with MV-141 9-head probabilities and BGE-M3 vectors (zero private data)."""
    pub_records = mv142._load_split_records(
        at.ood_sections, at.table_public, has_folds=False, label='public_ood',
    )
    with np.load(at.mv141_predictions, allow_pickle=False) as npz141:
        pub_role_probs = np.asarray(npz141['role'], dtype=np.float64)
        pub_mark_cols = [np.asarray(npz141[m], dtype=np.float64)[:, 1] for m in MARKS]
        pub_mark_probs = np.stack(pub_mark_cols, axis=1)

    pub_sec_lens, _ = sd._read_structural_sections(at.ood_sections, 'ood01/sections.jsonl')
    pub_sent_to_p_in: dict[tuple[str, str, int], tuple[int, int]] = {}
    for (doc, sec), para_lens in pub_sec_lens.items():
        cur = 0
        for p_idx, plen in enumerate(para_lens):
            for in_p_idx in range(plen):
                pub_sent_to_p_in[(doc, sec, cur)] = (p_idx, in_p_idx)
                cur += 1

    with np.load(at.ood_bge_vectors, allow_pickle=False) as npz_ood:
        sids = [str(x) for x in npz_ood['sent_ids'].tolist()]
        sid_to_idx = {sid: idx for idx, sid in enumerate(sids)}
        ood_vecs = np.asarray(npz_ood['vectors'], dtype=np.float64)

    pub_bge_indices: list[int] = []
    for r in pub_records:
        p_idx, in_p_idx = pub_sent_to_p_in[(r['doc'], r['section'], r['sentence'])]
        sid = f"{r['doc']}::{r['section']}::p{p_idx}::s{in_p_idx}"
        if sid not in sid_to_idx:
            raise _refuse(f'missing public OOD BGE vector for {sid}')
        pub_bge_indices.append(sid_to_idx[sid])
    pub_bge = ood_vecs[np.asarray(pub_bge_indices, dtype=np.int64)]
    return mv143._attach_feature_vectors(pub_records, pub_role_probs, pub_mark_probs, pub_bge)


def _display_index_map(
    full_paras: list[list[str]],
    *,
    relocation: tuple[int, int, int, int] | None = None,
) -> tuple[list[list[str]], dict[int, dict]]:
    """Return (display_paragraphs, orig_sent_idx -> {display_sid, display_pid, display_sent_idx})."""
    indexed: list[list[tuple[int, str]]] = []
    cursor = 0
    for para in full_paras:
        p_list: list[tuple[int, str]] = []
        for s in para:
            p_list.append((cursor, s))
            cursor += 1
        indexed.append(p_list)

    if relocation is not None:
        p_src, src_local_idx, p_dest, insert_slot = relocation
        moved = indexed[p_src].pop(src_local_idx)
        indexed[p_dest].insert(insert_slot, moved)

    out_paras: list[list[str]] = []
    orig_to_display: dict[int, dict] = {}
    s_num = 1
    for p_idx, p_list in enumerate(indexed):
        out_paras.append([text for _, text in p_list])
        pid = f'P{p_idx + 1}'
        for orig_idx, _ in p_list:
            orig_to_display[orig_idx] = {
                'display_sid': f'S{s_num}',
                'display_pid': pid,
                'display_sent_idx': s_num - 1,
            }
            s_num += 1
    return out_paras, orig_to_display


def _load_frozen_transfer_fit(path: Path) -> dict:
    m145 = mtm._load_json(path, 'mv145/results.json')
    fit = (((m145.get('splits') or {}).get('public_ood') or {}).get('fast_oof_logistic_frozen_transfer_fit'))
    if not isinstance(fit, dict):
        raise _refuse('mv145/results.json missing splits.public_ood.fast_oof_logistic_frozen_transfer_fit')
    for req in ('mean', 'std', 'b', 'w'):
        if req not in fit:
            raise _refuse(f'frozen transfer fit missing key {req!r}')
    if len(fit['mean']) != 5 or len(fit['std']) != 5 or len(fit['w']) != 5:
        raise _refuse('frozen transfer fit must have exactly 5 fast features')
    return fit


def _build_manifest(at: At) -> dict:
    """Verify pinned SHA-256s, isolation, and build the deterministic 724-candidate + 30-repeat manifest."""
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

    public_sections = mv146._load_public_sections(at.ood_sections)
    _assert_no_corpus_leakage(public_sections)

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

    # Load frozen MV-145 transfer fit (zero retraining) & pinned MV-146 section/relocation manifest
    frozen_fit = _load_frozen_transfer_fit(at.mv145_results)
    mv146_frz = mtm._load_json(at.mv146_freeze, 'mv146/freeze.json')
    if mv146_frz.get('row') != 'MV-146':
        raise _refuse('mv146/freeze.json row mismatch')

    mv146_pert_by_key: dict[tuple[str, str], dict] = {}
    mv146_clean_keys: set[tuple[str, str]] = set()
    for it in mv146_frz.get('main_items') or []:
        skey = (str(it['doc']), str(it['section']))
        if it.get('kind') == 'perturbed':
            mv146_pert_by_key[skey] = it
        elif it.get('kind') == 'clean':
            mv146_clean_keys.add(skey)

    pub_records = _load_public_feature_records(at)
    eligible_sections, elig_keys = mv145._build_aligned_eligible(pub_records)
    elig_sec_keys = {k for k, _ in eligible_sections}
    if set(mv146_pert_by_key.keys()) != elig_sec_keys or mv146_clean_keys != elig_sec_keys:
        raise _refuse('MV-146 frozen section set does not match Public OOD-01 Part B eligible sections')

    pert_candidates: list[dict] = []
    clean_candidates: list[dict] = []
    slot_counts: Counter[str] = Counter()

    for sec_idx, (sec_key, paras_elig) in enumerate(eligible_sections):
        sec_obj = public_sections[sec_key]
        full_paras = sec_obj['paragraphs']
        m146_p = mv146_pert_by_key[sec_key]
        p_src = int(m146_p['orig_p_src'])
        src_local_idx = int(m146_p['src_local_idx'])
        p_dest = int(m146_p['orig_p_dest'])
        insert_slot = int(m146_p['insert_slot'])
        orig_sent_idx = int(m146_p['orig_sent_idx'])
        slot_bucket = str(m146_p['slot_bucket'])
        slot_counts[slot_bucket] += 1

        # 1. Clean section (unperturbed)
        clean_paras_disp, clean_idx_map = _display_index_map(full_paras, relocation=None)
        clean_rendered = mv146.render_section_display(clean_paras_disp)
        clean_elig_by_pid: dict[int, list[dict]] = {}
        for p_id, recs in paras_elig.items():
            clean_elig_by_pid[p_id] = [
                {**r, **clean_idx_map[int(r['sentence'])]}
                for r in recs
            ]
        clean_top2 = select_top2_fast_candidates(clean_elig_by_pid, frozen_fit)
        for cand in clean_top2:
            rank = cand['fast_rank']
            sid = cand['display_sid']
            clean_candidates.append({
                'item_id': f'main-c-{sec_idx:03d}-r{rank}',
                'section_item_id': f'sec-c-{sec_idx:03d}',
                'doc_id': sec_key[0],
                'section': sec_key[1],
                'heading': sec_obj['heading'],
                'source': sec_obj['source'],
                'is_perturbed': False,
                'fast_rank': rank,
                'display_text': clean_rendered['display_text'],
                'valid_pids': sorted(clean_rendered['valid_pids']),
                'candidate_display_sid': sid,
                'candidate_current_pid': cand['display_pid'],
                'candidate_sentence_text': clean_rendered['sentences_by_sid'][sid],
                'planted_display_sid': None,
                'true_home_pid': None,
                'slot_bucket': None,
            })

        # 2. Perturbed section (exact MV-146 relocation applied before blind fast scoring)
        pert_paras_disp, pert_idx_map = _display_index_map(
            full_paras, relocation=(p_src, src_local_idx, p_dest, insert_slot),
        )
        pert_rendered = mv146.render_section_display(pert_paras_disp)
        if pert_idx_map[orig_sent_idx]['display_sid'] != m146_p['planted_display_sid']:
            raise _refuse(f'planted_display_sid mismatch on {sec_key}')
        if pert_idx_map[orig_sent_idx]['display_pid'] != m146_p['planted_current_pid']:
            raise _refuse(f'planted_current_pid mismatch on {sec_key}')

        # Move the relocated Part B eligible sentence from p_src to p_dest in paras_elig
        pert_elig_by_pid: dict[int, list[dict]] = {p_id: [] for p_id in sorted(paras_elig)}
        moved_elig_rec: dict | None = None
        for p_id, recs in paras_elig.items():
            for r in recs:
                enriched = {**r, **pert_idx_map[int(r['sentence'])]}
                if p_id == p_src and int(r['sentence']) == orig_sent_idx:
                    moved_elig_rec = enriched
                else:
                    pert_elig_by_pid[p_id].append(enriched)
        if moved_elig_rec is None:
            raise _refuse(f'relocated sentence {orig_sent_idx} not found in paras_elig[{p_src}] for {sec_key}')
        pert_elig_by_pid[p_dest].append(moved_elig_rec)

        pert_top2 = select_top2_fast_candidates(pert_elig_by_pid, frozen_fit)
        for cand in pert_top2:
            rank = cand['fast_rank']
            sid = cand['display_sid']
            pert_candidates.append({
                'item_id': f'main-p-{sec_idx:03d}-r{rank}',
                'section_item_id': f'sec-p-{sec_idx:03d}',
                'doc_id': sec_key[0],
                'section': sec_key[1],
                'heading': sec_obj['heading'],
                'source': sec_obj['source'],
                'is_perturbed': True,
                'fast_rank': rank,
                'display_text': pert_rendered['display_text'],
                'valid_pids': sorted(pert_rendered['valid_pids']),
                'candidate_display_sid': sid,
                'candidate_current_pid': cand['display_pid'],
                'candidate_sentence_text': pert_rendered['sentences_by_sid'][sid],
                'planted_display_sid': str(m146_p['planted_display_sid']),
                'true_home_pid': str(m146_p['true_home_pid']),
                'slot_bucket': slot_bucket,
            })

    # Blind deterministic shuffle over all 724 main candidate items
    all_main = pert_candidates + clean_candidates
    shuf_rng = np.random.default_rng(SHUFFLE_SEED)
    perm = shuf_rng.permutation(len(all_main))
    main_items = [all_main[int(i)] for i in perm]

    # Deterministic 30 repeat items (15 perturbed-section candidates + 15 clean-section candidates)
    n_rep = int(at.n_repeats_per_kind)
    if n_rep > len(pert_candidates) or n_rep > len(clean_candidates):
        raise _refuse(f'n_repeats_per_kind={n_rep} exceeds available candidates ({len(pert_candidates)})')
    rep_rng = np.random.default_rng(REPEAT_SEED)
    p_rep_idx = sorted(int(i) for i in rep_rng.choice(len(pert_candidates), size=n_rep, replace=False))
    c_rep_idx = sorted(int(i) for i in rep_rng.choice(len(clean_candidates), size=n_rep, replace=False))
    repeat_items = [
        {'item_id': f"rep-{pert_candidates[i]['item_id']}", 'ref_item_id': pert_candidates[i]['item_id'], 'is_perturbed': True}
        for i in p_rep_idx
    ] + [
        {'item_id': f"rep-{clean_candidates[i]['item_id']}", 'ref_item_id': clean_candidates[i]['item_id'], 'is_perturbed': False}
        for i in c_rep_idx
    ]

    elig_docs = sorted({k[0] for k, _ in eligible_sections})
    counts = {
        'public_docs_total': len(pub_sec_docs),
        'public_docs_with_eligible_sections': len(elig_docs),
        'eligible_sections': len(eligible_sections),
        'eligible_paragraphs_part_b': sum(len(p) for _, p in eligible_sections),
        'eligible_sentences_part_b': len(elig_keys),
        'main_perturbed_sections': len(eligible_sections),
        'main_clean_sections': len(eligible_sections),
        'main_perturbed_candidates': len(pert_candidates),
        'main_clean_candidates': len(clean_candidates),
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
        f'/work/gpuqueue/bin/gq run -c llm={model_id} -e 1m -n "embed-write MV-147 {label} unload" -- '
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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-147 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
            'PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze --out {out}'
        ),
        'read_qwen': (
            f'/work/gpuqueue/bin/gq run -c llm={q_model} -e 45m -n "embed-write MV-147 Step 2 read-qwen" -- '
            'env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} read-qwen --out {out} --model {q_model}'
        ),
        'unload_qwen': _unload_cmd(q_model, 'qwen'),
        'read_gemma': (
            f'/work/gpuqueue/bin/gq run -c llm={g_model} -e 45m -n "embed-write MV-147 Step 2 read-gemma" -- '
            'env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} read-gemma --out {out} --model {g_model}'
        ),
        'unload_gemma': _unload_cmd(g_model, 'gemma'),
        'score': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-147 Step 2 score" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
            'PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} score --out {out}'
        ),
        'verify_freeze_step2': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-147 verify-freeze step2" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
            'PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze --allow-step2 --out {out}'
        ),
    }


def _seeds_dict() -> dict[str, int]:
    return {
        'shuffle': SHUFFLE_SEED,
        'repeat': REPEAT_SEED,
        'boot_qwen_top1': BOOT_SEED_QWEN_TOP1,
        'boot_gemma_top1': BOOT_SEED_GEMMA_TOP1,
        'boot_consensus_top1': BOOT_SEED_CONSENSUS_TOP1,
        'boot_qwen_top2': BOOT_SEED_QWEN_TOP2,
        'boot_gemma_top2': BOOT_SEED_GEMMA_TOP2,
        'boot_consensus_top2': BOOT_SEED_CONSENSUS_TOP2,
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
        'primary_arms': list(PRIMARY_ARMS),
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
    """Execute MV-147 Step 1 blind freeze (pure CPU, ZERO LLM calls, ZERO ceiling computation, 1 file only)."""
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
    """Fail-closed verification of MV-147 Step 1 freeze (pure CPU, ZERO LLM calls)."""
    out = Path(at.out)
    frz_path = out / 'freeze.json'
    if not frz_path.is_file():
        raise _refuse('freeze.json is missing')
    files = sorted(p.name for p in out.iterdir())
    allowed = STEP2_ALLOWED_FILES if allow_step2 else STEP1_FILES
    unexpected = sorted(set(files) - allowed)
    if unexpected:
        raise _refuse(f'unexpected file(s) in {out}: {unexpected}')

    stored = mtm._load_json(frz_path, 'mv147/freeze.json')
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


# --- Step 2: Resumable local-LLM verifiers (NEVER called in Step 1) ----------------------------------------------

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


def _ask_one(
    client,
    model: str,
    prompt: str,
    *,
    valid_pids: set[str],
    candidate_current_pid: str,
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
                valid_pids=valid_pids,
                candidate_current_pid=candidate_current_pid,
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
    """Step 2: resumable append-only verifier pass over all 770 items (16 synthetic + 724 main + 30 repeats)."""
    pinned_model = _check_model(reader, model)
    vf = verify_freeze(at, allow_step2=True)
    lease = d114._active_lease_id()
    if not lease:
        raise _refuse('an active gq lease is required for Step 2')

    frz = mtm._load_json(Path(at.out) / 'freeze.json', 'mv147/freeze.json')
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

    # Ordered queue: 16 synthetic -> 724 main (shuffled) -> 30 repeats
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
        prompt = build_prompt(
            heading=spec['heading'],
            display_text=spec['display_text'],
            candidate_display_sid=spec['candidate_display_sid'],
            candidate_current_pid=spec['candidate_current_pid'],
            candidate_sentence_text=spec['candidate_sentence_text'],
            source=spec['source'],
        )
        parsed, attempts, secs = _ask_one(
            client,
            pinned_model,
            prompt,
            valid_pids=set(spec['valid_pids']),
            candidate_current_pid=spec['candidate_current_pid'],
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


# --- Validity, section-level 6 primary arms, descriptive diagnostics, and exhaustive D-181 verdicts ---------------

def compute_verifier_validity(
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
    """Apply all 5 exact unrounded D-181 per-verifier validity bars using exact Fractions."""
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
    """Apply exhaustive pre-registered D-181 verdicts in strict order (unrounded, fail-closed on NaN/None)."""
    if qwen_valid and gemma_valid:
        validity_verdict = 'both_verifiers_valid'
        valid_arm_names = PRIMARY_ARMS
    elif qwen_valid or gemma_valid:
        validity_verdict = 'one_verifier_valid'
        valid_arm_names = ('qwen_top1', 'qwen_top2') if qwen_valid else ('gemma_top1', 'gemma_top2')
    else:
        return {
            'verifier_validity_verdict': 'neither_verifier_valid',
            'two_layer_operational_bar_verdict': 'not_measured',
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
        bar_verdict = 'two_layer_clears_g05_bar'
    elif partial_sig:
        bar_verdict = 'two_layer_partial_signal'
    else:
        bar_verdict = 'two_layer_insufficient_for_g05'

    return {
        'verifier_validity_verdict': validity_verdict,
        'two_layer_operational_bar_verdict': bar_verdict,
    }


def _group_sections_from_main_items(main_items: list[dict]) -> list[dict]:
    """Group rank-1 and rank-2 candidate items into section-level records in deterministic order."""
    by_sec: dict[str, dict[int, dict]] = {}
    for item in main_items:
        sid = str(item['section_item_id'])
        rank = int(item['fast_rank'])
        by_sec.setdefault(sid, {})[rank] = item
    sections: list[dict] = []
    for sec_id in sorted(by_sec):
        ranks = by_sec[sec_id]
        if 1 not in ranks or 2 not in ranks:
            raise _refuse(f'section {sec_id} missing rank 1 or rank 2 candidate')
        c1, c2 = ranks[1], ranks[2]
        sections.append({
            'section_item_id': sec_id,
            'doc_id': c1['doc_id'],
            'is_perturbed': bool(c1['is_perturbed']),
            'planted_display_sid': c1['planted_display_sid'],
            'true_home_pid': c1['true_home_pid'],
            'slot_bucket': c1['slot_bucket'],
            'c1': c1,
            'c2': c2,
        })
    return sections


def _reader_section_decisions(
    sections: list[dict],
    recs: dict[str, dict],
    *,
    top_k: int,
    high_conf_only: bool = False,
) -> dict[str, tuple[bool, str | None, str | None]]:
    """Map each section_item_id to at most 1 flagged (bool, candidate_sid, suggested_pid).

    For top_k == 2: if both rank-1 and rank-2 are flagged, pick higher confidence (high > medium > low),
    tie-breaking to rank = 1.
    """
    out: dict[str, tuple[bool, str | None, str | None]] = {}
    for sec in sections:
        cands = (sec['c1'],) if top_k == 1 else (sec['c1'], sec['c2'])
        flagged: list[tuple[int, int, str, str | None]] = []
        for cand in cands:
            parsed = (recs.get(cand['item_id']) or {}).get('parsed')
            if parsed and parsed['is_misplaced']:
                if high_conf_only and parsed['confidence'] != 'high':
                    continue
                flagged.append((
                    _CONF_RANK[parsed['confidence']],
                    -int(cand['fast_rank']),
                    str(cand['candidate_display_sid']),
                    parsed['suggested_paragraph'],
                ))
        if not flagged:
            out[sec['section_item_id']] = (False, None, None)
        else:
            flagged.sort(reverse=True)
            _, _, sid, pid = flagged[0]
            out[sec['section_item_id']] = (True, sid, pid)
    return out


def _consensus_section_decisions(
    sections: list[dict],
    q_recs: dict[str, dict],
    g_recs: dict[str, dict],
    *,
    top_k: int,
) -> dict[str, tuple[bool, str | None, str | None]]:
    """Flag a section iff both readers independently flag the exact same candidate sentence (tie-break rank=1)."""
    out: dict[str, tuple[bool, str | None, str | None]] = {}
    for sec in sections:
        cands = (sec['c1'],) if top_k == 1 else (sec['c1'], sec['c2'])
        chosen: tuple[bool, str | None, str | None] = (False, None, None)
        for cand in cands:
            qp = (q_recs.get(cand['item_id']) or {}).get('parsed')
            gp = (g_recs.get(cand['item_id']) or {}).get('parsed')
            if qp and gp and qp['is_misplaced'] and gp['is_misplaced']:
                same_pid = qp['suggested_paragraph'] if qp['suggested_paragraph'] == gp['suggested_paragraph'] else None
                chosen = (True, str(cand['candidate_display_sid']), same_pid)
                break  # cands ordered rank=1 then rank=2 -> tie-breaks to rank=1
        out[sec['section_item_id']] = chosen
    return out


def _evaluate_section_arm(
    sections: list[dict],
    decisions: dict[str, tuple[bool, str | None, str | None]],
    *,
    all_docs: list[str],
    bootstrap_draws: int,
    bootstrap_seed: int,
    union_decisions: tuple[
        dict[str, tuple[bool, str | None, str | None]],
        dict[str, tuple[bool, str | None, str | None]],
    ] | None = None,
) -> dict:
    """Compute exact MV-146/MV-147 operational metrics, slot_bucket breakdown, and whole-doc cluster bootstrap CIs."""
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

    for sec in sections:
        sid = sec['section_item_id']
        d_i = doc_to_idx[sec['doc_id']]
        if sec['is_perturbed']:
            n_pert_doc[d_i] += 1.0
            b = sec['slot_bucket']
            buckets[b]['n'] += 1
            if union_decisions is not None:
                fa, sa, pa = union_decisions[0].get(sid, (False, None, None))
                fb, sb, pb = union_decisions[1].get(sid, (False, None, None))
                hit_a = fa and sa == sec['planted_display_sid']
                hit_b = fb and sb == sec['planted_display_sid']
                home_a = hit_a and pa == sec['true_home_pid']
                home_b = hit_b and pb == sec['true_home_pid']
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
                flagged, cand_sid, sug_pid = decisions.get(sid, (False, None, None))
                if flagged:
                    if cand_sid == sec['planted_display_sid']:
                        tp_doc[d_i] += 1.0
                        buckets[b]['tp'] += 1
                        if sug_pid == sec['true_home_pid']:
                            tp_home_doc[d_i] += 1.0
                            buckets[b]['tp_home'] += 1
                    else:
                        fp_wrong_doc[d_i] += 1.0
                        buckets[b]['fp_wrong'] += 1
        else:
            if union_decisions is not None:
                fa, _, _ = union_decisions[0].get(sid, (False, None, None))
                fb, _, _ = union_decisions[1].get(sid, (False, None, None))
                if fa or fb:
                    fp_clean_doc[d_i] += 1.0
            else:
                flagged, _, _ = decisions.get(sid, (False, None, None))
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
            'n_clean': sum(1 for sec in sections if not sec['is_perturbed']),
            'tp': int(tp_doc.sum()),
            'tp_exact_and_home': int(tp_home_doc.sum()),
            'fp_clean': int(fp_clean_doc.sum()),
            'fp_wrong_sent_in_perturbed': int(fp_wrong_doc.sum()),
            'total_flagged': int(flagged_total_doc.sum()),
        },
        'r_exact': mv146._cluster_bootstrap_ratio_vec(tp_doc, n_pert_doc, weights),
        'p_op': mv146._cluster_bootstrap_ratio_vec(tp_doc, flagged_total_doc, weights),
        'ff_clean_per_doc': mv146._cluster_bootstrap_ratio_vec(fp_clean_doc, ones_doc, weights),
        'ff_total_per_doc': mv146._cluster_bootstrap_ratio_vec(fp_total_doc, ones_doc, weights),
        'r_exact_and_home': mv146._cluster_bootstrap_ratio_vec(tp_home_doc, n_pert_doc, weights),
        'slot_bucket_breakdown': slot_summary,
    }


def _verifier_validity_from_records(frz: dict, recs: dict[str, dict]) -> dict:
    syn_cases = frz['synthetic_cases']
    syn_parsed = 0
    syn_correct = 0
    for c in syn_cases:
        p = (recs.get(c['item_id']) or {}).get('parsed')
        if p is not None:
            syn_parsed += 1
            if not c['is_perturbed']:
                if p['is_misplaced'] is False:
                    syn_correct += 1
            else:
                if p['is_misplaced'] is True and p['suggested_paragraph'] == c['true_home_pid']:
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
            if p1['is_misplaced'] == p2['is_misplaced']:
                rep_agree += 1

    return compute_verifier_validity(
        syn_total=len(syn_cases),
        syn_parsed=syn_parsed,
        syn_correct=syn_correct,
        main_total=len(main_items),
        main_parsed=main_parsed,
        rep_total=len(rep_items),
        rep_parsed_both=rep_parsed_both,
        rep_agree=rep_agree,
    )


def _compute_descriptive_diagnostics(
    sections: list[dict],
    main_items: list[dict],
    q_recs: dict[str, dict],
    g_recs: dict[str, dict],
) -> dict:
    """Compute descriptive-only fast-proposer ceiling & conditional verifier metrics (Step 2 ONLY)."""
    pert_secs = [s for s in sections if s['is_perturbed']]
    n_pert = len(pert_secs)
    top1_hits = sum(1 for s in pert_secs if s['c1']['candidate_display_sid'] == s['planted_display_sid'])
    top2_hits = sum(
        1 for s in pert_secs
        if s['c1']['candidate_display_sid'] == s['planted_display_sid']
        or s['c2']['candidate_display_sid'] == s['planted_display_sid']
    )

    def _cond_for(recs: dict[str, dict]) -> dict:
        n_true = 0
        n_true_flagged = 0
        n_distractor = 0
        n_distractor_flagged = 0
        n_clean = 0
        n_clean_flagged = 0
        for it in main_items:
            p = (recs.get(it['item_id']) or {}).get('parsed')
            fl = bool(p and p['is_misplaced'])
            if it['is_perturbed'] and it['candidate_display_sid'] == it['planted_display_sid']:
                n_true += 1
                if fl:
                    n_true_flagged += 1
            elif it['is_perturbed']:
                n_distractor += 1
                if fl:
                    n_distractor_flagged += 1
            else:
                n_clean += 1
                if fl:
                    n_clean_flagged += 1
        tot_fl = n_true_flagged + n_distractor_flagged + n_clean_flagged
        return {
            'proposed_true_intruders': n_true,
            'true_intruders_flagged': n_true_flagged,
            'conditional_recall_on_proposed_intruders': (n_true_flagged / n_true) if n_true > 0 else None,
            'perturbed_distractors': n_distractor,
            'perturbed_distractors_flagged': n_distractor_flagged,
            'distractor_false_flag_rate': (n_distractor_flagged / n_distractor) if n_distractor > 0 else None,
            'clean_candidates': n_clean,
            'clean_candidates_flagged': n_clean_flagged,
            'clean_candidate_false_flag_rate': (n_clean_flagged / n_clean) if n_clean > 0 else None,
            'candidate_level_precision': (n_true_flagged / tot_fl) if tot_fl > 0 else None,
        }

    return {
        'fast_proposer_ceiling': {
            'n_perturbed_sections': n_pert,
            'top1_hits': top1_hits,
            'top1_recall_ceiling': (top1_hits / n_pert) if n_pert > 0 else None,
            'top2_hits': top2_hits,
            'top2_recall_ceiling': (top2_hits / n_pert) if n_pert > 0 else None,
        },
        'conditional_verifier_metrics': {
            'qwen': _cond_for(q_recs),
            'gemma': _cond_for(g_recs),
        },
    }


def score(at: At = PRODUCTION, *, bootstrap_draws: int = BOOTSTRAP_DRAWS) -> dict:
    """Step 2 (pure CPU): score qwen_reads.jsonl and gemma_reads.jsonl, write results.json."""
    vf = verify_freeze(at, allow_step2=True)
    frz = mtm._load_json(Path(at.out) / 'freeze.json', 'mv147/freeze.json')

    q_path = _reader_journal_path(at, 'qwen')
    g_path = _reader_journal_path(at, 'gemma')
    if not q_path.is_file() or not g_path.is_file():
        raise _refuse('both qwen_reads.jsonl and gemma_reads.jsonl must exist before score')

    q_recs = _load_reads_jsonl(q_path, MODELS['qwen'])
    g_recs = _load_reads_jsonl(g_path, MODELS['gemma'])

    validity = {
        'qwen': _verifier_validity_from_records(frz, q_recs),
        'gemma': _verifier_validity_from_records(frz, g_recs),
    }

    main_items = frz['main_items']
    sections = _group_sections_from_main_items(main_items)
    all_docs = sorted({sec['doc_id'] for sec in sections})

    q_t1 = _reader_section_decisions(sections, q_recs, top_k=1)
    g_t1 = _reader_section_decisions(sections, g_recs, top_k=1)
    c_t1 = _consensus_section_decisions(sections, q_recs, g_recs, top_k=1)

    q_t2 = _reader_section_decisions(sections, q_recs, top_k=2)
    g_t2 = _reader_section_decisions(sections, g_recs, top_k=2)
    c_t2 = _consensus_section_decisions(sections, q_recs, g_recs, top_k=2)

    arms = {
        'qwen_top1': _evaluate_section_arm(
            sections, q_t1, all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED_QWEN_TOP1,
        ),
        'gemma_top1': _evaluate_section_arm(
            sections, g_t1, all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED_GEMMA_TOP1,
        ),
        'consensus_top1': _evaluate_section_arm(
            sections, c_t1, all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED_CONSENSUS_TOP1,
        ),
        'qwen_top2': _evaluate_section_arm(
            sections, q_t2, all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED_QWEN_TOP2,
        ),
        'gemma_top2': _evaluate_section_arm(
            sections, g_t2, all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED_GEMMA_TOP2,
        ),
        'consensus_top2': _evaluate_section_arm(
            sections, c_t2, all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED_CONSENSUS_TOP2,
        ),
    }

    descriptive_arms = {
        'qwen_top1_high_confidence_only': _evaluate_section_arm(
            sections,
            _reader_section_decisions(sections, q_recs, top_k=1, high_conf_only=True),
            all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED_DESC,
        ),
        'gemma_top1_high_confidence_only': _evaluate_section_arm(
            sections,
            _reader_section_decisions(sections, g_recs, top_k=1, high_conf_only=True),
            all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED_DESC,
        ),
        'qwen_top2_high_confidence_only': _evaluate_section_arm(
            sections,
            _reader_section_decisions(sections, q_recs, top_k=2, high_conf_only=True),
            all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED_DESC,
        ),
        'gemma_top2_high_confidence_only': _evaluate_section_arm(
            sections,
            _reader_section_decisions(sections, g_recs, top_k=2, high_conf_only=True),
            all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED_DESC,
        ),
        'union_top1': _evaluate_section_arm(
            sections, {}, all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED_DESC,
            union_decisions=(q_t1, g_t1),
        ),
        'union_top2': _evaluate_section_arm(
            sections, {}, all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED_DESC,
            union_decisions=(q_t2, g_t2),
        ),
    }

    descriptive_diagnostics = _compute_descriptive_diagnostics(sections, main_items, q_recs, g_recs)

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
        'descriptive_diagnostics': descriptive_diagnostics,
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
        description='MV-147 (D-181): Stage-1 two-layer (fast-propose + local-LLM slow-verify) placement flagging.',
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
