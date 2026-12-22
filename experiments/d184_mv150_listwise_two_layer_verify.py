"""MV-150 (D-184): Stage-1 two-layer (MV-148 top-4 fast-propose + listwise comparative local-LLM
slow-verify) cross-paragraph misplacement flagging and clean-section false-flag check on external
Public OOD-01 (40 docs).

Reuses the exact pinned Public OOD-01 sections and deterministic MV-148 top-4 candidate sentence
IDs from ``output/moves/mv149-r313/freeze.json`` and local llama-swap JSON-client helpers
(``experiments/d180_mv146_slow_placement_flagging.py``,
``experiments/d183_mv149_graded_two_layer_verify.py``) without modifying any prior module.

Strictly LLM-built and provisional (D-034, D-023, D-039, D-050, D-069, D-081, D-089, D-102,
D-161, D-176, D-179, D-180, D-181, D-182, D-183, D-184): Public OOD-01 text only, ``$0.00`` USD,
zero retraining, local ``c0.qwen3.8-27b-hq`` and ``c2.gemma-26b`` via ``gq`` with D-089 unloads,
locked ``test_half`` (29 docs), private discovery (24/33 docs), and ``MV-33`` (7 docs) completely
untouched. No person judged a sentence, NOT a ``G-05`` pass, unwired by design, changes no
flag/gate/default.

Strict Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` NEVER call any local or remote
LLM, NEVER open or inspect any private discovery / ``test_half`` / ``MV-33`` sentence text, and
NEVER compute, store, print, or report any real-data fast-proposer recall ceiling or hit count
against planted intruders. Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv150-r313/freeze.json``.

Caller: its own command line, unwired in product code by design::

    python -m experiments.d184_mv150_listwise_two_layer_verify freeze
    python -m experiments.d184_mv150_listwise_two_layer_verify verify-freeze [--allow-step2]
    python -m experiments.d184_mv150_listwise_two_layer_verify read-qwen [--model "$GQ_MODEL"]
    python -m experiments.d184_mv150_listwise_two_layer_verify read-gemma [--model "$GQ_MODEL"]
    python -m experiments.d184_mv150_listwise_two_layer_verify score

Memory: O(N) over 40 Public OOD-01 documents / 362 main sections (<100 MB RAM).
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

from experiments import d112_5x_g05_operational_discovery as g05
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
from experiments import d181_mv147_two_layer_placement_verify as mv147
from experiments import d182_mv148_local_coherence_proposer as mv148
from experiments import d183_mv149_graded_two_layer_verify as mv149
from experiments import move_tagger_multi as mtm

ROW = 'MV-150'
GATE = 'd184_mv150_listwise_two_layer_verify'
DECISION = 'D-184'
VERSION = 'd184-mv150-listwise-two-layer-verify-v1'
REPO = Path(__file__).resolve().parents[1]

PUBLIC_SOURCES = mv146.PUBLIC_SOURCES
INVENTED_SOURCE = mv146.INVENTED_SOURCE

TOP_K = 4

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
CANDIDATE_SHUFFLE_SEED = 150001
SECTION_SHUFFLE_SEED = 150002
REPEAT_SEED = 150003
SYNTHETIC_CAND_SEED = 150004
BOOT_SEED_QWEN = 150100
BOOT_SEED_GEMMA = 150101
BOOT_SEED_CONSENSUS = 150102
BOOT_SEED_DESC = 150103
BOOTSTRAP_DRAWS = 2000

N_REPEATS_PER_KIND = 15  # 15 perturbed sections + 15 clean sections = 30 repeats

PRIMARY_ARMS = (
    'qwen_listwise_top4',
    'gemma_listwise_top4',
    'consensus_listwise_top4',
)

# Exact D-184 validity & operational bars (unrounded)
VALIDITY_BARS = {
    'main_parse_rate_min': '0.98',
    'synthetic_accuracy_min': '0.85',
    'repeat_answered_twice_min': '0.90',
    'repeat_decision_agreement_min': '0.85',
    'zero_unmapped_ids_required': True,
}
G05_MIN_PRECISION = 0.70
G05_MIN_RECALL = 0.50
G05_MAX_FF_CLEAN_PER_DOC = 1.0
IMPROVES_MIN_RECALL = 0.35

STEP1_FILES = frozenset({'freeze.json'})
STEP2_ALLOWED_FILES = frozenset({'freeze.json', 'qwen_reads.jsonl', 'gemma_reads.jsonl', 'results.json'})

DEFAULT_EXPECTED_SHA256: dict[str, str] = {
    'mv149/freeze.json': '57e10de12a31fe5410a9a243ea4f98e0e1cc375782b4a33fad78ccea829df6b7',
    'mv149/results.json': '6b8f63c76b7ff2ef511cbc58111d3f546830d4200c4fa7f75a3c071a779bffdc',
    'mv149/qwen_reads.jsonl': '2f955510fea0b3bb5d29c3d451f1801dd39610656173c3a8df336cea2c054b0b',
    'mv134/table-discovery.jsonl': '1c7eb69cb35ba4326d9809c795f2402a856661ad3163880ecc25afb64b1f3c9e',
    'mv40/freeze.json': 'dcb842787fd07815689e31095e7984c8f64a74a64ef4621620661181f7bc2588',
    'mv33/freeze.json': 'a6baae5f0973c22e0b95c72c83221c1b58390742d4a271b08ed08107cea32e7b',
}

DISCLAIMER = (
    'LLM-built and provisional (D-034, D-023, D-039, D-050, D-069, D-081, D-089, D-102, D-161, '
    'D-176, D-179, D-180, D-181, D-182, D-183, D-184): Public OOD-01 text only, $0.00 USD, zero '
    'retraining, local c0.qwen3.8-27b-hq and c2.gemma-26b via gq with D-089 unloads, locked '
    'test_half (29 docs), private discovery (24/33 docs), and MV-33 (7 docs) completely untouched. '
    'No person judged a sentence, NOT a G-05 pass, unwired by design, and changes no flag, gate, '
    'or default.'
)

VERDICT_RULES = {
    'verifier_validity_verdict': {
        'both_verifiers_valid': 'both qwen and gemma clear all 5 validity bars (unrounded)',
        'one_verifier_valid': 'exactly one of qwen or gemma clears all 5 validity bars (unrounded)',
        'neither_verifier_valid': 'neither verifier clears all 5 validity bars',
    },
    'listwise_two_layer_operational_verdict': {
        'not_measured': 'neither_verifier_valid (zero valid primary arms)',
        'listwise_two_layer_clears_g05_bar': (
            'any valid primary arm clears P_op >= 0.70 AND R_exact >= 0.50 AND '
            'FF_clean_per_doc <= 1.0 on Public OOD-01'
        ),
        'listwise_two_layer_improves_over_mv149': (
            'not listwise_two_layer_clears_g05_bar AND any valid primary arm achieves '
            'P_op >= 0.70 AND FF_clean_per_doc <= 1.0 AND R_exact >= 0.35 AND '
            'paired delta_R_exact over MV-149 qwen_top4_argmax_fixed_ge6 has 95% CI lo > 0.0'
        ),
        'listwise_two_layer_insufficient_for_g05': 'otherwise',
    },
}

_REQUIRED_JSON_KEYS = frozenset({
    'has_misplaced',
    'misplaced_sentence_id',
    'target_paragraph',
    'confidence',
    'reason',
})
_VALID_CONFIDENCES = frozenset({'high', 'medium', 'low'})
_MAX_REASON_CHARS = 500


class At(NamedTuple):
    """All pinned input and output paths for MV-150. Only ``out`` is ever written."""
    out: Path
    mv149_freeze: Path
    mv149_results: Path
    mv149_qwen_reads: Path
    table_discovery: Path
    mv40_freeze: Path
    mv33_freeze: Path
    expected_sha256: dict[str, str] | None = DEFAULT_EXPECTED_SHA256
    n_repeats_per_kind: int = N_REPEATS_PER_KIND


PRODUCTION = At(
    out=mv122.MOVES / 'mv150-r313',
    mv149_freeze=mv122.MOVES / 'mv149-r313' / 'freeze.json',
    mv149_results=mv122.MOVES / 'mv149-r313' / 'results.json',
    mv149_qwen_reads=mv122.MOVES / 'mv149-r313' / 'qwen_reads.jsonl',
    table_discovery=mv122.MOVES / 'mv134-r313' / 'table-discovery.jsonl',
    mv40_freeze=mv122.MOVES / 'mv40-r313' / 'freeze.json',
    mv33_freeze=mv122.MOVES / 'mv33-r313' / 'freeze.json',
)


def _refuse(msg: str) -> SystemExit:
    return SystemExit(f'refused: {msg}')


def _is_finite_num(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _sid_sort_key(sid: str) -> tuple[int, str]:
    if isinstance(sid, str) and sid.startswith('S') and sid[1:].isdigit():
        return (int(sid[1:]), sid)
    return (10**9, str(sid))


# --- 16 code-authored synthetic listwise controls (8 clean + 8 misplaced, zero corpus text) ----------------------

def _build_synthetic_cases() -> list[dict]:
    """Build 16 code-authored synthetic listwise controls (8 clean + 8 misplaced, 4 candidates each)."""
    rng = np.random.default_rng(SYNTHETIC_CAND_SEED)
    cases: list[dict] = []
    for base in mv146.SYNTHETIC_CASES:
        rendered = mv146.render_section_display(base['paragraphs'])
        all_sids = sorted(rendered['sentences_by_sid'].keys(), key=_sid_sort_key)
        is_pert = base['kind'] == 'perturbed'
        if is_pert:
            planted_sid: str | None = str(base['planted_display_sid'])
            home_pid: str | None = str(base['true_home_pid'])
            slot_bucket: str | None = str(base['slot_bucket'])
            others = [s for s in all_sids if s != planted_sid]
            chosen_others = [others[int(i)] for i in rng.choice(len(others), size=TOP_K - 1, replace=False)]
            cands = [planted_sid, *chosen_others]
        else:
            planted_sid = None
            home_pid = None
            slot_bucket = None
            cands = [all_sids[int(i)] for i in rng.choice(len(all_sids), size=TOP_K, replace=False)]
        perm = rng.permutation(len(cands))
        cands_shuffled = [cands[int(i)] for i in perm]
        cand_pids = {sid: rendered['sid_to_pid'][sid] for sid in cands_shuffled}
        cases.append({
            'item_id': str(base['item_id']),
            'heading': str(base['heading']),
            'source': INVENTED_SOURCE,
            'is_perturbed': is_pert,
            'display_text': rendered['display_text'],
            'valid_pids': sorted(rendered['valid_pids']),
            'candidate_sids': cands_shuffled,
            'candidate_current_pids': cand_pids,
            'planted_display_sid': planted_sid,
            'true_home_pid': home_pid,
            'slot_bucket': slot_bucket,
        })
    return cases


SYNTHETIC_CASES: list[dict] = _build_synthetic_cases()


# --- Neutral listwise comparative top-4 prompt & strict 5-key JSON parser/validator ------------------------------

_PROMPT_HEADER = (
    'You are reviewing a multi-paragraph section from a document along with a shortlist of '
    '4 candidate sentences (C1 to C4) to judge whether any one of those 4 candidates is '
    'misplaced from another paragraph of this same section.\n\n'
    'Instructions:\n'
    '- Compare the 4 shortlisted candidate sentences side-by-side against their current '
    'paragraphs and against the other paragraphs of the section.\n'
    '- Clean sections have NO misplaced sentence: if all 4 candidates fit acceptably in their '
    'current paragraphs, return "has_misplaced": false, "misplaced_sentence_id": null, and '
    '"target_paragraph": null.\n'
    '- Minor stylistic awkwardness or ordinary topic progression is NOT a misplacement.\n'
    '- If one of the 4 shortlisted candidates clearly does not fit its current paragraph and '
    'clearly belongs in a different paragraph of this same section, return "has_misplaced": true, '
    'set "misplaced_sentence_id" to that exact sentence ID (which MUST be one of the 4 listed '
    'candidates), and set "target_paragraph" to the different valid paragraph ID (e.g. "P1") '
    'where it belongs (MUST differ from its current paragraph).\n'
    '- Set "confidence" to "high", "medium", or "low" and provide a short, concrete "reason".\n'
    '- Reply with ONLY a single valid JSON object matching this exact schema (no extra keys, '
    'no missing keys, no text outside the JSON object):\n'
    '{\n'
    '  "has_misplaced": true_or_false,\n'
    '  "misplaced_sentence_id": "S#" or null,\n'
    '  "target_paragraph": "P#" or null,\n'
    '  "confidence": "high" | "medium" | "low",\n'
    '  "reason": "<short reason>"\n'
    '}'
)


def build_prompt(
    *,
    heading: str,
    display_text: str,
    candidate_sids: list[str],
    candidate_current_pids: dict[str, str],
    source: str,
) -> str:
    """Build neutral listwise comparative top-4 prompt. Refuses non-public/non-invented sources."""
    if source not in (*PUBLIC_SOURCES, INVENTED_SOURCE):
        raise _refuse(f'only public or invented text may enter a prompt; got source={source!r}')
    if len(candidate_sids) != TOP_K or len(set(candidate_sids)) != TOP_K:
        raise _refuse(f'expected {TOP_K} distinct candidate_sids; got {candidate_sids!r}')
    heading_clean = ' '.join((heading or '(untitled)').split())
    cand_lines = [
        f'C{idx}: {sid} (currently in {candidate_current_pids[sid]})'
        for idx, sid in enumerate(candidate_sids, 1)
    ]
    cand_block = '\n'.join(cand_lines)
    return (
        f'{_PROMPT_HEADER}\n\n'
        f'Section heading: {heading_clean}\n\n'
        f'{display_text}\n\n'
        f'Shortlisted candidate sentences to compare side-by-side:\n'
        f'{cand_block}\n\n'
        'JSON response:'
    )


def parse_reply(
    text: str | None,
    *,
    valid_pids: set[str],
    candidate_sids: list[str] | set[str],
    candidate_current_pids: dict[str, str],
) -> dict | None:
    """Strictly parse and validate the listwise 5-key JSON schema; return normalized dict or None."""
    if not isinstance(text, str) or not text.strip():
        return None
    obj = mv146._extract_single_json_object(text)
    if not isinstance(obj, dict):
        return None
    if set(obj.keys()) != _REQUIRED_JSON_KEYS:
        return None

    has_m = obj['has_misplaced']
    sid = obj['misplaced_sentence_id']
    pid = obj['target_paragraph']
    conf = obj['confidence']
    reason = obj['reason']

    if type(has_m) is not bool:
        return None
    if not isinstance(conf, str) or conf not in _VALID_CONFIDENCES:
        return None
    if not isinstance(reason, str):
        return None
    reason_clean = ' '.join(reason.split())
    if not reason_clean or len(reason_clean) > _MAX_REASON_CHARS:
        return None

    if has_m is False:
        if sid is not None or pid is not None:
            return None
        return {
            'has_misplaced': False,
            'misplaced_sentence_id': None,
            'target_paragraph': None,
            'confidence': conf,
            'reason': reason_clean,
        }

    # has_m is True
    allowed_sids = set(candidate_sids)
    if not isinstance(sid, str) or sid not in allowed_sids:
        return None
    cur_pid = candidate_current_pids.get(sid)
    if not isinstance(pid, str) or pid not in valid_pids or pid == cur_pid:
        return None
    return {
        'has_misplaced': True,
        'misplaced_sentence_id': sid,
        'target_paragraph': pid,
        'confidence': conf,
        'reason': reason_clean,
    }


# --- Pinned paths, code closure, isolation, and blind Step 1 manifest construction -------------------------------

def _pinned_paths(at: At) -> dict[str, Path]:
    return {
        'mv149/freeze.json': Path(at.mv149_freeze),
        'mv149/results.json': Path(at.mv149_results),
        'mv149/qwen_reads.jsonl': Path(at.mv149_qwen_reads),
        'mv134/table-discovery.jsonl': Path(at.table_discovery),
        'mv40/freeze.json': Path(at.mv40_freeze),
        'mv33/freeze.json': Path(at.mv33_freeze),
    }


def _code_hashes() -> dict[str, str]:
    modules = (
        Path(__file__),
        Path(mv149.__file__),
        Path(mv148.__file__),
        Path(mv147.__file__),
        Path(mv146.__file__),
        Path(mv145.__file__),
        Path(mv144.__file__),
        Path(mv143.__file__),
        Path(mv142.__file__),
        Path(d173.__file__),
        Path(d132.__file__),
        Path(d114.__file__),
        Path(g05.__file__),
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
        candidate_sids=c['candidate_sids'],
        candidate_current_pids=c['candidate_current_pids'],
        source=INVENTED_SOURCE,
    )
    return {
        'prompt_template': d132._sha(sample_prompt.encode('utf-8')),
        'synthetic_cases': d132._sha(d132._json_bytes(SYNTHETIC_CASES)),
    }


def _check_isolation(at: At, pub_docs: set[str]) -> dict:
    """Assert 0 doc-ID overlap with locked test_half (29), discovery (24/33), and MV-33 (7)."""
    disc_docs: set[str] = set()
    with Path(at.table_discovery).open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            obj = json.loads(raw)
            disc_docs.add(str(obj['doc']))

    mv40 = mtm._load_json(at.mv40_freeze, 'mv40/freeze.json')
    mv40_disc_docs = {str(x['section'][0]) for x in ((mv40.get('discovery') or {}).get('order') or [])}
    test_half_docs = {str(x['section'][0]) for x in ((mv40.get('test') or {}).get('order') or [])}

    mv33 = mtm._load_json(at.mv33_freeze, 'mv33/freeze.json')
    mv33_docs = {str(x['key'][0]) for x in (mv33.get('sections') or [])}

    th_ov = len(pub_docs & test_half_docs)
    d24_ov = len(pub_docs & disc_docs)
    d33_ov = len(pub_docs & mv40_disc_docs)
    m33_ov = len(pub_docs & mv33_docs)

    if th_ov or d24_ov or d33_ov or m33_ov:
        raise _refuse(
            f'isolation violation: test_half={th_ov}, discovery_24={d24_ov}, '
            f'discovery_33={d33_ov}, mv33={m33_ov}'
        )
    return {
        'public_docs': len(pub_docs),
        'test_half_docs_checked': len(test_half_docs),
        'discovery_docs_checked': len(disc_docs),
        'mv40_discovery_docs_checked': len(mv40_disc_docs),
        'mv33_docs_checked': len(mv33_docs),
        'test_half_overlap': th_ov,
        'discovery_overlap': d24_ov,
        'mv40_discovery_overlap': d33_ov,
        'mv33_overlap': m33_ov,
    }


def _assert_no_corpus_leakage(display_texts: list[str]) -> None:
    """Refuse if any >= 4-word Public OOD-01 sentence line appears in prompt header or synthetic cases."""
    invented_blob = ' ' + d132.text_key('\n'.join([
        _PROMPT_HEADER,
        *(c['display_text'] for c in SYNTHETIC_CASES),
    ])) + ' '
    for dt in display_texts:
        for line in dt.splitlines():
            if not line.startswith('[S'):
                continue
            parts = line.split('] ', 1)
            sent = parts[1] if len(parts) == 2 else line
            k = d132.text_key(sent)
            if len(k.split()) >= 4 and f' {k} ' in invented_blob:
                raise _refuse('corpus sentence leakage detected in prompt header or synthetic cases')


def _build_manifest(at: At) -> dict:
    """Verify pinned SHA-256s, isolation, and build the deterministic blind listwise top-4 manifest.

    NEVER computes, stores, or prints any fast-proposer recall ceiling or intruder hit count.
    """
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

    mv149_frz = mtm._load_json(at.mv149_freeze, 'mv149/freeze.json')
    if mv149_frz.get('row') != 'MV-149':
        raise _refuse('mv149/freeze.json row mismatch')
    m149_main = mv149_frz.get('main_items') or []
    if not m149_main:
        raise _refuse('mv149/freeze.json has no main_items')

    # Group MV-149 candidate items by ((doc_id, section), is_perturbed)
    grouped: dict[tuple[str, str, bool], list[dict]] = {}
    pub_docs: set[str] = set()
    for it in m149_main:
        src = it.get('source')
        if src not in PUBLIC_SOURCES:
            raise _refuse(f'non-public source in mv149/freeze.json: {src!r}')
        doc_id = str(it['doc_id'])
        sec_name = str(it['section'])
        is_pert = bool(it['is_perturbed'])
        pub_docs.add(doc_id)
        grouped.setdefault((doc_id, sec_name, is_pert), []).append(it)

    isolation = _check_isolation(at, pub_docs)

    # Sort deterministically by (is_perturbed, doc_id, section) before seeded candidate/section shuffles
    cand_rng = np.random.default_rng(CANDIDATE_SHUFFLE_SEED)
    pert_sections: list[dict] = []
    clean_sections: list[dict] = []
    slot_counts: Counter[str] = Counter()
    display_texts_for_leak_check: list[str] = []

    for gkey in sorted(grouped.keys()):
        doc_id, sec_name, is_pert = gkey
        rows = grouped[gkey]
        if len(rows) != TOP_K:
            raise _refuse(f'section {gkey} has {len(rows)} candidates != {TOP_K}')

        c0 = rows[0]
        sec_item_id = str(c0['section_item_id'])
        heading = str(c0['heading'])
        source = str(c0['source'])
        display_text = str(c0['display_text'])
        valid_pids = sorted(str(p) for p in c0['valid_pids'])
        planted_sid = str(c0['planted_display_sid']) if c0['planted_display_sid'] is not None else None
        true_home_pid = str(c0['true_home_pid']) if c0['true_home_pid'] is not None else None
        slot_bucket = str(c0['slot_bucket']) if c0['slot_bucket'] is not None else None

        # Assert identical section display text and metadata across all 4 candidate records
        for r in rows[1:]:
            if (
                str(r['section_item_id']) != sec_item_id
                or str(r['display_text']) != display_text
                or sorted(str(p) for p in r['valid_pids']) != valid_pids
                or str(r['heading']) != heading
                or str(r['source']) != source
                or r['planted_display_sid'] != c0['planted_display_sid']
                or r['true_home_pid'] != c0['true_home_pid']
                or r['slot_bucket'] != c0['slot_bucket']
            ):
                raise _refuse(f'inconsistent section fields across candidates for {gkey}')

        raw_sids = [str(r['candidate_display_sid']) for r in rows]
        if len(set(raw_sids)) != TOP_K:
            raise _refuse(f'duplicate candidate_display_sid in {gkey}: {raw_sids}')

        # Sort by natural sentence index BEFORE seeded shuffle so candidate order is 100% blind to fast_rank
        pid_by_sid = {str(r['candidate_display_sid']): str(r['candidate_current_pid']) for r in rows}
        ordered_sids = sorted(raw_sids, key=_sid_sort_key)
        c_perm = cand_rng.permutation(TOP_K)
        shuffled_sids = [ordered_sids[int(i)] for i in c_perm]
        cand_current_pids = {sid: pid_by_sid[sid] for sid in shuffled_sids}

        if is_pert:
            if planted_sid is None or true_home_pid is None or slot_bucket is None:
                raise _refuse(f'perturbed section {gkey} missing ground-truth metadata')
            slot_counts[slot_bucket] += 1
        else:
            if planted_sid is not None or true_home_pid is not None or slot_bucket is not None:
                raise _refuse(f'clean section {gkey} unexpectedly has perturbation metadata')

        display_texts_for_leak_check.append(display_text)
        rec = {
            'item_id': sec_item_id,
            'section_item_id': sec_item_id,
            'doc_id': doc_id,
            'section': sec_name,
            'heading': heading,
            'source': source,
            'is_perturbed': is_pert,
            'display_text': display_text,
            'valid_pids': valid_pids,
            'candidate_sids': shuffled_sids,
            'candidate_current_pids': cand_current_pids,
            'planted_display_sid': planted_sid,
            'true_home_pid': true_home_pid,
            'slot_bucket': slot_bucket,
        }
        if is_pert:
            pert_sections.append(rec)
        else:
            clean_sections.append(rec)

    if len(pert_sections) != len(clean_sections):
        raise _refuse(f'perturbed/clean section count mismatch: {len(pert_sections)} vs {len(clean_sections)}')

    _assert_no_corpus_leakage(display_texts_for_leak_check)

    # Blind deterministic shuffle over all main section items (seed 150002)
    all_main = pert_sections + clean_sections
    sec_rng = np.random.default_rng(SECTION_SHUFFLE_SEED)
    sec_perm = sec_rng.permutation(len(all_main))
    main_items = [all_main[int(i)] for i in sec_perm]

    # Deterministic 30 repeat sections (15 perturbed + 15 clean, seed 150003)
    n_rep = int(at.n_repeats_per_kind)
    if n_rep > len(pert_sections) or n_rep > len(clean_sections):
        raise _refuse(f'n_repeats_per_kind={n_rep} exceeds available sections ({len(pert_sections)})')
    rep_rng = np.random.default_rng(REPEAT_SEED)
    p_rep_idx = sorted(int(i) for i in rep_rng.choice(len(pert_sections), size=n_rep, replace=False))
    c_rep_idx = sorted(int(i) for i in rep_rng.choice(len(clean_sections), size=n_rep, replace=False))
    repeat_items = [
        {'item_id': f"rep-{pert_sections[i]['item_id']}", 'ref_item_id': pert_sections[i]['item_id'], 'is_perturbed': True}
        for i in p_rep_idx
    ] + [
        {'item_id': f"rep-{clean_sections[i]['item_id']}", 'ref_item_id': clean_sections[i]['item_id'], 'is_perturbed': False}
        for i in c_rep_idx
    ]

    counts = {
        'public_docs_total': len(pub_docs),
        'main_perturbed_sections': len(pert_sections),
        'main_clean_sections': len(clean_sections),
        'main_total': len(main_items),
        'candidates_per_section': TOP_K,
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
        f'/work/gpuqueue/bin/gq run -c llm={model_id} -e 1m -n "embed-write MV-150 {label} unload" -- '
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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-150 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
            'PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze --out {out}'
        ),
        'read_qwen': (
            f'/work/gpuqueue/bin/gq run -c llm={q_model} -e 45m -n "embed-write MV-150 Step 2 read-qwen" -- '
            'env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} read-qwen --out {out} --model {q_model}'
        ),
        'unload_qwen': _unload_cmd(q_model, 'qwen'),
        'read_gemma': (
            f'/work/gpuqueue/bin/gq run -c llm={g_model} -e 30m -n "embed-write MV-150 Step 2 read-gemma" -- '
            'env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} read-gemma --out {out} --model {g_model}'
        ),
        'unload_gemma': _unload_cmd(g_model, 'gemma'),
        'score': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-150 Step 2 score" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
            'PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} score --out {out}'
        ),
        'verify_freeze_step2': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-150 verify-freeze step2" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
            'PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze --allow-step2 --out {out}'
        ),
    }


def _seeds_dict() -> dict[str, int]:
    return {
        'candidate_shuffle': CANDIDATE_SHUFFLE_SEED,
        'section_shuffle': SECTION_SHUFFLE_SEED,
        'repeat': REPEAT_SEED,
        'synthetic_candidates': SYNTHETIC_CAND_SEED,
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
        'top_k': TOP_K,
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
            'improves_min_recall': IMPROVES_MIN_RECALL,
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
    """Execute MV-150 Step 1 blind freeze (pure CPU, ZERO LLM calls, ZERO ceiling computation, 1 file only)."""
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
    """Fail-closed verification of MV-150 Step 1 freeze (pure CPU, ZERO LLM calls)."""
    out = Path(at.out)
    frz_path = out / 'freeze.json'
    if not frz_path.is_file():
        raise _refuse('freeze.json is missing')
    files = sorted(p.name for p in out.iterdir())
    allowed = STEP2_ALLOWED_FILES if allow_step2 else STEP1_FILES
    unexpected = sorted(set(files) - allowed)
    if unexpected:
        raise _refuse(f'unexpected file(s) in {out}: {unexpected}')

    stored = mtm._load_json(frz_path, 'mv150/freeze.json')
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
    candidate_sids: list[str],
    candidate_current_pids: dict[str, str],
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
                candidate_sids=candidate_sids,
                candidate_current_pids=candidate_current_pids,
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
    """Step 2: resumable append-only verifier pass over all items (16 synthetic + 362 main + 30 repeats)."""
    pinned_model = _check_model(reader, model)
    vf = verify_freeze(at, allow_step2=True)
    lease = d114._active_lease_id()
    if not lease:
        raise _refuse('an active gq lease is required for Step 2')

    frz = mtm._load_json(Path(at.out) / 'freeze.json', 'mv150/freeze.json')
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

    # Ordered queue: 16 synthetic -> main (shuffled) -> 30 repeats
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
            candidate_sids=spec['candidate_sids'],
            candidate_current_pids=spec['candidate_current_pids'],
            source=spec['source'],
        )
        parsed, attempts, secs = _ask_one(
            client,
            pinned_model,
            prompt,
            valid_pids=set(spec['valid_pids']),
            candidate_sids=spec['candidate_sids'],
            candidate_current_pids=spec['candidate_current_pids'],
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


# --- Validity, operational arms, MV-149 paired delta, verdicts ---------------------------------------------------

def compute_verifier_validity(
    *,
    syn_total: int,
    syn_correct: int,
    main_total: int,
    main_parsed: int,
    rep_total: int,
    rep_parsed_both: int,
    rep_agree_dec: int,
    unmapped_ids: int,
) -> dict:
    """Apply all 5 exact unrounded D-184 per-verifier validity bars using exact Fractions."""
    bar_main_parsed = Fraction(VALIDITY_BARS['main_parse_rate_min'])
    bar_syn_acc = Fraction(VALIDITY_BARS['synthetic_accuracy_min'])
    bar_rep_twice = Fraction(VALIDITY_BARS['repeat_answered_twice_min'])
    bar_rep_dec = Fraction(VALIDITY_BARS['repeat_decision_agreement_min'])

    main_parse_rate = Fraction(main_parsed, main_total) if main_total > 0 else None
    syn_acc = Fraction(syn_correct, syn_total) if syn_total > 0 else None
    rep_twice_rate = Fraction(rep_parsed_both, rep_total) if rep_total > 0 else None
    rep_dec_rate = Fraction(rep_agree_dec, rep_parsed_both) if rep_parsed_both > 0 else None

    failed: list[str] = []
    if main_parse_rate is None or main_parse_rate < bar_main_parsed:
        failed.append('main_parse_rate_below_0.98')
    if syn_acc is None or syn_acc < bar_syn_acc:
        failed.append('synthetic_accuracy_below_0.85')
    if rep_twice_rate is None or rep_twice_rate < bar_rep_twice:
        failed.append('repeat_answered_twice_below_0.90')
    if rep_dec_rate is None or rep_dec_rate < bar_rep_dec:
        failed.append('repeat_decision_agreement_below_0.85')
    if unmapped_ids != 0:
        failed.append('unmapped_ids_nonzero')

    return {
        'valid': not failed,
        'failed_bars': failed,
        'main_total': main_total,
        'main_parsed': main_parsed,
        'main_parse_rate': float(main_parse_rate) if main_parse_rate is not None else None,
        'synthetic_total': syn_total,
        'synthetic_correct': syn_correct,
        'synthetic_accuracy': float(syn_acc) if syn_acc is not None else None,
        'repeat_total': rep_total,
        'repeat_parsed_both': rep_parsed_both,
        'repeat_answered_twice_rate': float(rep_twice_rate) if rep_twice_rate is not None else None,
        'repeat_agree_decision': rep_agree_dec,
        'repeat_decision_agreement': float(rep_dec_rate) if rep_dec_rate is not None else None,
        'unmapped_ids': unmapped_ids,
        'zero_unmapped_ids': unmapped_ids == 0,
    }


def evaluate_verdicts(
    *,
    qwen_valid: bool,
    gemma_valid: bool,
    arms: dict[str, dict],
) -> dict[str, str]:
    """Apply exhaustive pre-registered D-184 verdicts in strict order (unrounded, fail-closed on NaN/None)."""
    if qwen_valid and gemma_valid:
        validity_verdict = 'both_verifiers_valid'
        valid_arm_names: tuple[str, ...] = PRIMARY_ARMS
    elif qwen_valid or gemma_valid:
        validity_verdict = 'one_verifier_valid'
        prefix = 'qwen' if qwen_valid else 'gemma'
        valid_arm_names = (f'{prefix}_listwise_top4',)
    else:
        return {
            'verifier_validity_verdict': 'neither_verifier_valid',
            'listwise_two_layer_operational_verdict': 'not_measured',
        }

    def _ge(val: object, bar: float) -> bool:
        return _is_finite_num(val) and float(val) >= bar

    def _le(val: object, bar: float) -> bool:
        return _is_finite_num(val) and float(val) <= bar

    def _gt(val: object, bar: float) -> bool:
        return _is_finite_num(val) and float(val) > bar

    clears_g05 = False
    improves_mv149 = False
    for name in valid_arm_names:
        m = arms.get(name) or {}
        if (
            _ge(m.get('p_op'), G05_MIN_PRECISION)
            and _ge(m.get('r_exact'), G05_MIN_RECALL)
            and _le(m.get('ff_clean_per_doc'), G05_MAX_FF_CLEAN_PER_DOC)
        ):
            clears_g05 = True
        if (
            _ge(m.get('p_op'), G05_MIN_PRECISION)
            and _le(m.get('ff_clean_per_doc'), G05_MAX_FF_CLEAN_PER_DOC)
            and _ge(m.get('r_exact'), IMPROVES_MIN_RECALL)
            and _gt(m.get('delta_r_exact_ci_lo'), 0.0)
        ):
            improves_mv149 = True

    if clears_g05:
        op_verdict = 'listwise_two_layer_clears_g05_bar'
    elif improves_mv149:
        op_verdict = 'listwise_two_layer_improves_over_mv149'
    else:
        op_verdict = 'listwise_two_layer_insufficient_for_g05'

    return {
        'verifier_validity_verdict': validity_verdict,
        'listwise_two_layer_operational_verdict': op_verdict,
    }


def _reader_decisions(
    main_items: list[dict],
    recs: dict[str, dict],
    *,
    high_conf_only: bool = False,
) -> dict[str, tuple[bool, str | None, str | None]]:
    out: dict[str, tuple[bool, str | None, str | None]] = {}
    for item in main_items:
        iid = item['item_id']
        p = (recs.get(iid) or {}).get('parsed')
        if p is not None and p['has_misplaced']:
            if high_conf_only and p['confidence'] != 'high':
                out[iid] = (False, None, None)
            else:
                out[iid] = (True, str(p['misplaced_sentence_id']), str(p['target_paragraph']))
        else:
            out[iid] = (False, None, None)
    return out


def _consensus_decisions(
    main_items: list[dict],
    q_dec: dict[str, tuple[bool, str | None, str | None]],
    g_dec: dict[str, tuple[bool, str | None, str | None]],
) -> dict[str, tuple[bool, str | None, str | None]]:
    """Flag iff both readers return has_misplaced=True with the exact same misplaced_sentence_id."""
    out: dict[str, tuple[bool, str | None, str | None]] = {}
    for item in main_items:
        iid = item['item_id']
        qf, qsid, qpid = q_dec.get(iid, (False, None, None))
        gf, gsid, gpid = g_dec.get(iid, (False, None, None))
        if qf and gf and qsid == gsid and qsid is not None:
            pid = qpid if (qpid == gpid or qpid is not None) else gpid
            out[iid] = (True, qsid, pid)
        else:
            out[iid] = (False, None, None)
    return out


def _union_decisions(
    main_items: list[dict],
    q_dec: dict[str, tuple[bool, str | None, str | None]],
    g_dec: dict[str, tuple[bool, str | None, str | None]],
) -> dict[str, tuple[bool, str | None, str | None]]:
    """Descriptive: flag if either reader flags; tie-break to qwen when both flag."""
    out: dict[str, tuple[bool, str | None, str | None]] = {}
    for item in main_items:
        iid = item['item_id']
        qf, qsid, qpid = q_dec.get(iid, (False, None, None))
        gf, gsid, gpid = g_dec.get(iid, (False, None, None))
        if qf:
            out[iid] = (True, qsid, qpid)
        elif gf:
            out[iid] = (True, gsid, gpid)
        else:
            out[iid] = (False, None, None)
    return out


def _evaluate_section_arm(
    main_items: list[dict],
    decisions: dict[str, tuple[bool, str | None, str | None]],
    *,
    all_docs: list[str],
    bootstrap_draws: int,
    bootstrap_seed: int,
    mv149_tp_doc: np.ndarray | None = None,
) -> dict:
    """Compute exact operational metrics, slot_bucket breakdown, and paired delta vs MV-149."""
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

    for sec in main_items:
        iid = sec['item_id']
        d_i = doc_to_idx[sec['doc_id']]
        flagged, cand_sid, sug_pid = decisions.get(iid, (False, None, None))
        if sec['is_perturbed']:
            n_pert_doc[d_i] += 1.0
            b = sec['slot_bucket']
            buckets[b]['n'] += 1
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

    tp_tot = int(tp_doc.sum())
    tp_home_tot = int(tp_home_doc.sum())

    out: dict = {
        'counts': {
            'n_docs': n_docs,
            'n_perturbed': int(n_pert_doc.sum()),
            'n_clean': sum(1 for sec in main_items if not sec['is_perturbed']),
            'tp': tp_tot,
            'tp_exact_and_home': tp_home_tot,
            'target_home_accuracy_given_tp': (tp_home_tot / tp_tot) if tp_tot > 0 else None,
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

    if mv149_tp_doc is not None:
        diff_doc = tp_doc - mv149_tp_doc
        out['delta_r_exact_vs_mv149_qwen_top4_argmax_fixed_ge6'] = mv146._cluster_bootstrap_ratio_vec(
            diff_doc, n_pert_doc, weights,
        )

    return out


def _reconstruct_mv149_qwen_baseline_per_doc(at: At, all_docs: list[str]) -> tuple[np.ndarray, dict]:
    """Reconstruct per-doc TP vector for audited MV-149 qwen_top4_argmax_fixed_ge6 and verify exact match."""
    m149_frz = mtm._load_json(at.mv149_freeze, 'mv149/freeze.json')
    m149_res = mtm._load_json(at.mv149_results, 'mv149/results.json')
    m149_q_recs = mv149._load_reads_jsonl(at.mv149_qwen_reads, MODELS['qwen'])

    m149_secs = mv149._group_sections_from_main_items(m149_frz['main_items'])
    m149_argmax = mv149._section_argmax_candidates(m149_secs, m149_q_recs, max_rank=mv149.TOP_K)
    m149_dec = mv149._decisions_from_argmax_threshold(m149_secs, m149_argmax, mv149.FIXED_CUTOFF)

    doc_to_idx = {d: i for i, d in enumerate(all_docs)}
    tp_doc = np.zeros(len(all_docs), dtype=np.float64)
    n_pert_total = 0
    for sec in m149_secs:
        if not sec['is_perturbed']:
            continue
        n_pert_total += 1
        d_id = sec['doc_id']
        if d_id not in doc_to_idx:
            raise _refuse(f'MV-149 doc {d_id!r} not in MV-150 Public OOD-01 docs')
        flagged, cand_sid, _ = m149_dec.get(sec['section_item_id'], (False, None, None))
        if flagged and cand_sid == sec['planted_display_sid']:
            tp_doc[doc_to_idx[d_id]] += 1.0

    rec_tp = int(tp_doc.sum())
    want_arm = ((m149_res.get('arms') or {}).get('qwen_top4_argmax_fixed_ge6') or {})
    want_tp = (want_arm.get('counts') or {}).get('tp')
    want_r = (want_arm.get('r_exact') or {}).get('figure')
    if want_tp is not None and rec_tp != int(want_tp):
        raise _refuse(
            f'reconstructed MV-149 qwen_top4_argmax_fixed_ge6 TP={rec_tp} != pinned results.json TP={want_tp}'
        )
    rec_r = (rec_tp / n_pert_total) if n_pert_total > 0 else 0.0
    if want_r is not None and abs(rec_r - float(want_r)) > 1e-12:
        raise _refuse(
            f'reconstructed MV-149 qwen_top4_argmax_fixed_ge6 R_exact={rec_r} != pinned results.json {want_r}'
        )

    mv149_q_secs = sum(float(r.get('seconds') or 0.0) for r in m149_q_recs.values())
    return tp_doc, {
        'qwen_top4_argmax_fixed_ge6_tp': rec_tp,
        'qwen_top4_argmax_fixed_ge6_n_perturbed': n_pert_total,
        'qwen_top4_argmax_fixed_ge6_r_exact': rec_r,
        'mv149_qwen_total_seconds': round(mv149_q_secs, 3),
    }


def _verifier_validity_from_records(frz: dict, recs: dict[str, dict]) -> dict:
    syn_cases = frz['synthetic_cases']
    main_items = frz['main_items']
    rep_items = frz['repeat_items']

    known_ids = (
        {c['item_id'] for c in syn_cases}
        | {it['item_id'] for it in main_items}
        | {r['item_id'] for r in rep_items}
    )
    spec_by_id = {c['item_id']: c for c in syn_cases}
    main_by_id = {it['item_id']: it for it in main_items}
    spec_by_id.update(main_by_id)
    for r in rep_items:
        spec_by_id[r['item_id']] = main_by_id[r['ref_item_id']]

    unmapped_ids = 0
    for iid, rec in recs.items():
        if iid not in known_ids:
            unmapped_ids += 1
            continue
        p = rec.get('parsed')
        if p is not None and p.get('has_misplaced'):
            sp = spec_by_id[iid]
            sid = p.get('misplaced_sentence_id')
            pid = p.get('target_paragraph')
            if (
                sid not in set(sp['candidate_sids'])
                or pid not in set(sp['valid_pids'])
                or pid == sp['candidate_current_pids'].get(sid)
            ):
                unmapped_ids += 1

    syn_correct = 0
    for c in syn_cases:
        p = (recs.get(c['item_id']) or {}).get('parsed')
        if p is not None:
            if not c['is_perturbed']:
                if p['has_misplaced'] is False and p['misplaced_sentence_id'] is None and p['target_paragraph'] is None:
                    syn_correct += 1
            else:
                sid = p['misplaced_sentence_id']
                pid = p['target_paragraph']
                if (
                    p['has_misplaced'] is True
                    and sid == c['planted_display_sid']
                    and pid in set(c['valid_pids'])
                    and pid != c['candidate_current_pids'].get(sid)
                ):
                    syn_correct += 1

    main_parsed = sum(1 for item in main_items if (recs.get(item['item_id']) or {}).get('parsed') is not None)

    rep_parsed_both = 0
    rep_agree_dec = 0
    for rep in rep_items:
        p1 = (recs.get(rep['ref_item_id']) or {}).get('parsed')
        p2 = (recs.get(rep['item_id']) or {}).get('parsed')
        if p1 is not None and p2 is not None:
            rep_parsed_both += 1
            if (
                p1['has_misplaced'] == p2['has_misplaced']
                and p1['misplaced_sentence_id'] == p2['misplaced_sentence_id']
            ):
                rep_agree_dec += 1

    return compute_verifier_validity(
        syn_total=len(syn_cases),
        syn_correct=syn_correct,
        main_total=len(main_items),
        main_parsed=main_parsed,
        rep_total=len(rep_items),
        rep_parsed_both=rep_parsed_both,
        rep_agree_dec=rep_agree_dec,
        unmapped_ids=unmapped_ids,
    )


def _compute_descriptive_diagnostics(
    main_items: list[dict],
    q_recs: dict[str, dict],
    g_recs: dict[str, dict],
    mv149_qwen_seconds: float,
) -> dict:
    """Compute descriptive-only top-4 ceiling, confidence counts, and wall-clock speedup (Step 2 ONLY)."""
    pert_secs = [s for s in main_items if s['is_perturbed']]
    n_pert = len(pert_secs)
    hits_top4 = sum(1 for s in pert_secs if s['planted_display_sid'] in set(s['candidate_sids']))

    def _conf_counts(recs: dict[str, dict]) -> dict[str, int]:
        c: Counter[str] = Counter()
        for it in main_items:
            p = (recs.get(it['item_id']) or {}).get('parsed')
            if p is not None:
                c[str(p['confidence'])] += 1
        return {k: int(c.get(k, 0)) for k in ('high', 'medium', 'low')}

    q_secs = sum(float(r.get('seconds') or 0.0) for r in q_recs.values())
    g_secs = sum(float(r.get('seconds') or 0.0) for r in g_recs.values())

    return {
        'fast_proposer_ceiling': {
            'top4': {
                'hits': hits_top4,
                'n_perturbed_sections': n_pert,
                'recall_ceiling': (hits_top4 / n_pert) if n_pert > 0 else None,
            },
        },
        'confidence_distribution': {
            'qwen': _conf_counts(q_recs),
            'gemma': _conf_counts(g_recs),
        },
        'wall_clock_speedup_vs_mv149': {
            'mv150_qwen_total_seconds': round(q_secs, 3),
            'mv150_gemma_total_seconds': round(g_secs, 3),
            'mv149_qwen_total_seconds': round(mv149_qwen_seconds, 3),
            'qwen_speedup_ratio': (mv149_qwen_seconds / q_secs) if q_secs > 0 else None,
        },
    }


def score(at: At = PRODUCTION, *, bootstrap_draws: int = BOOTSTRAP_DRAWS) -> dict:
    """Step 2 (pure CPU): score qwen_reads.jsonl and gemma_reads.jsonl, write results.json."""
    vf = verify_freeze(at, allow_step2=True)
    frz = mtm._load_json(Path(at.out) / 'freeze.json', 'mv150/freeze.json')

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
    all_docs = sorted({sec['doc_id'] for sec in main_items})

    mv149_tp_doc, mv149_baseline = _reconstruct_mv149_qwen_baseline_per_doc(at, all_docs)

    q_dec = _reader_decisions(main_items, q_recs)
    g_dec = _reader_decisions(main_items, g_recs)
    c_dec = _consensus_decisions(main_items, q_dec, g_dec)

    arms = {
        'qwen_listwise_top4': _evaluate_section_arm(
            main_items,
            q_dec,
            all_docs=all_docs,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=BOOT_SEED_QWEN,
            mv149_tp_doc=mv149_tp_doc,
        ),
        'gemma_listwise_top4': _evaluate_section_arm(
            main_items,
            g_dec,
            all_docs=all_docs,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=BOOT_SEED_GEMMA,
            mv149_tp_doc=mv149_tp_doc,
        ),
        'consensus_listwise_top4': _evaluate_section_arm(
            main_items,
            c_dec,
            all_docs=all_docs,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=BOOT_SEED_CONSENSUS,
            mv149_tp_doc=mv149_tp_doc,
        ),
    }

    # Descriptive beside (deciding nothing): high-confidence-only per reader, union (tie-break to qwen)
    q_hi = _reader_decisions(main_items, q_recs, high_conf_only=True)
    g_hi = _reader_decisions(main_items, g_recs, high_conf_only=True)
    u_dec = _union_decisions(main_items, q_dec, g_dec)

    descriptive_arms = {
        'qwen_listwise_top4_high_conf': _evaluate_section_arm(
            main_items,
            q_hi,
            all_docs=all_docs,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=BOOT_SEED_DESC,
            mv149_tp_doc=mv149_tp_doc,
        ),
        'gemma_listwise_top4_high_conf': _evaluate_section_arm(
            main_items,
            g_hi,
            all_docs=all_docs,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=BOOT_SEED_DESC,
            mv149_tp_doc=mv149_tp_doc,
        ),
        'union_listwise_top4': _evaluate_section_arm(
            main_items,
            u_dec,
            all_docs=all_docs,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=BOOT_SEED_DESC,
            mv149_tp_doc=mv149_tp_doc,
        ),
    }

    descriptive_diagnostics = _compute_descriptive_diagnostics(
        main_items,
        q_recs,
        g_recs,
        mv149_baseline['mv149_qwen_total_seconds'],
    )

    verdict_inputs = {
        name: {
            'p_op': arm['p_op']['figure'],
            'r_exact': arm['r_exact']['figure'],
            'ff_clean_per_doc': arm['ff_clean_per_doc']['figure'],
            'delta_r_exact_ci_lo': (
                arm.get('delta_r_exact_vs_mv149_qwen_top4_argmax_fixed_ge6') or {}
            ).get('ci_lo'),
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
        'mv149_baseline': mv149_baseline,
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
        description=(
            'MV-150 (D-184): Stage-1 two-layer (MV-148 top-4 fast-propose + listwise comparative '
            'local-LLM slow-verify) placement flagging.'
        ),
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
