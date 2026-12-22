"""MV-149 (D-183): Stage-1 two-layer (MV-148 top-4 fast-propose + graded 0-10 local-LLM slow-verify)
cross-paragraph misplacement flagging and clean-section false-flag check on external Public OOD-01 (40 docs).

Reuses the exact Public OOD-01 section/sentence loading, frozen MV-148 10-feature fast scoring
primitives (``experiments/d182_mv148_local_coherence_proposer.py``), MV-146/MV-147 deterministic
perturbed/clean section construction, synthetic control items, and local llama-swap JSON-client
helpers (``experiments/d180_mv146_slow_placement_flagging.py``,
``experiments/d181_mv147_two_layer_placement_verify.py``) without modifying any prior module.

Strictly LLM-built and provisional (D-034, D-023, D-039, D-050, D-069, D-081, D-089, D-102,
D-161, D-176, D-179, D-180, D-181, D-182, D-183): public OOD-01 text only, ``$0.00`` USD,
zero retraining, local ``c0.qwen3.8-27b-hq`` and ``c2.gemma-26b`` via ``gq`` with D-089 unloads,
locked ``test_half`` (29 docs), private discovery (24/33 docs), and ``MV-33`` (7 docs) completely
untouched. No person judged a sentence, NOT a ``G-05`` pass, unwired by design, changes no
flag/gate/default.

Strict Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` NEVER call any local or remote
LLM, NEVER open or inspect any private discovery / ``test_half`` / ``MV-33`` sentence text, and
NEVER compute, store, print, or report any real-data fast-proposer recall ceiling or hit count
against planted intruders. Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv149-r313/freeze.json``.

Caller: its own command line, unwired in product code by design::

    python -m experiments.d183_mv149_graded_two_layer_verify freeze
    python -m experiments.d183_mv149_graded_two_layer_verify verify-freeze [--allow-step2]
    python -m experiments.d183_mv149_graded_two_layer_verify read-qwen [--model "$GQ_MODEL"]
    python -m experiments.d183_mv149_graded_two_layer_verify read-gemma [--model "$GQ_MODEL"]
    python -m experiments.d183_mv149_graded_two_layer_verify score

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
from experiments import move_tagger_multi as mtm

ROW = 'MV-149'
GATE = 'd183_mv149_graded_two_layer_verify'
DECISION = 'D-183'
VERSION = 'd183-mv149-graded-two-layer-verify-v1'
REPO = Path(__file__).resolve().parents[1]

PUBLIC_SOURCES = mv146.PUBLIC_SOURCES
INVENTED_SOURCE = mv146.INVENTED_SOURCE
MARKS = tuple(mv145.MARKS)
SYNTHETIC_CASES = mv147.SYNTHETIC_CASES

TOP_K = 4
FIXED_CUTOFF = 6
TAU_GRID: tuple[float, ...] = tuple(i * 0.5 for i in range(21))  # 0.0, 0.5, ..., 10.0
N_OOF_FOLDS = 5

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
SHUFFLE_SEED = 149002
REPEAT_SEED = 149003
FOLD_SEED = 149004
BOOT_SEED_QWEN_FIXED = 149100
BOOT_SEED_GEMMA_FIXED = 149101
BOOT_SEED_MEAN_FIXED = 149102
BOOT_SEED_QWEN_OOF = 149103
BOOT_SEED_GEMMA_OOF = 149104
BOOT_SEED_MEAN_OOF = 149105
BOOT_SEED_DESC = 149106
BOOTSTRAP_DRAWS = 2000

N_REPEATS_PER_KIND = 15  # 15 perturbed-section candidates + 15 clean-section candidates = 30 repeats

PRIMARY_ARMS = (
    'qwen_top4_argmax_fixed_ge6',
    'gemma_top4_argmax_fixed_ge6',
    'mean_top4_argmax_fixed_ge6',
    'qwen_top4_argmax_tau_oof',
    'gemma_top4_argmax_tau_oof',
    'mean_top4_argmax_tau_oof',
)

# Exact D-183 validity & operational bars (unrounded)
VALIDITY_BARS = {
    'main_parse_rate_min': '0.98',
    'synthetic_accuracy_min': '0.85',
    'repeat_answered_twice_min': '0.90',
    'repeat_binary_agreement_min': '0.85',
    'repeat_score_within_2_min': '0.85',
    'zero_unmapped_ids_required': True,
}
G05_MIN_PRECISION = 0.70
G05_MIN_RECALL = 0.50
G05_MAX_FF_CLEAN_PER_DOC = 1.0
IMPROVES_MIN_RECALL = 0.35

STEP1_FILES = frozenset({'freeze.json'})
STEP2_ALLOWED_FILES = frozenset({'freeze.json', 'qwen_reads.jsonl', 'gemma_reads.jsonl', 'results.json'})

DEFAULT_EXPECTED_SHA256: dict[str, str] = {
    'mv146/freeze.json': '366755801a5b0702b75b0e365b5ba727d9390ca96d3971cab46401e66a1392d8',
    'mv148/results.json': 'be223d386e48438649b388c750c9d9b449f3bab0c5bcb44a3d65f93d0293e5b8',
    'mv147/freeze.json': '450f163d110342160f02dcb9f3afda61653f4819e319cb2ec0fff560baecfe36',
    'mv147/qwen_reads.jsonl': '959be74c19070a8cd2517a3e751d006c01a3d41d8a71c2b282cb4050e53651f0',
    'mv147/results.json': '9488c88e10ae74f8e4a740c692cca8ab320d43bf199fcdfed706f0a288c0bd28',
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
    'D-176, D-179, D-180, D-181, D-182, D-183): Public OOD-01 text only, $0.00 USD, zero retraining, '
    'local c0.qwen3.8-27b-hq and c2.gemma-26b via gq with D-089 unloads, locked test_half (29 docs), '
    'private discovery (24/33 docs), and MV-33 (7 docs) completely untouched. No person judged a '
    'sentence, NOT a G-05 pass, unwired by design, and changes no flag, gate, or default.'
)

VERDICT_RULES = {
    'verifier_validity_verdict': {
        'both_verifiers_valid': 'both qwen and gemma clear all 5 validity bars (unrounded)',
        'one_verifier_valid': 'exactly one of qwen or gemma clears all 5 validity bars (unrounded)',
        'neither_verifier_valid': 'neither verifier clears all 5 validity bars',
    },
    'two_layer_graded_operational_verdict': {
        'not_measured': 'neither_verifier_valid (zero valid primary arms)',
        'graded_two_layer_clears_g05_bar': (
            'any valid primary arm (at fixed_ge6 or tau_oof) clears P_op >= 0.70 AND '
            'R_exact >= 0.50 AND FF_clean_per_doc <= 1.0 on Public OOD-01'
        ),
        'graded_two_layer_improves_over_mv147': (
            'not graded_two_layer_clears_g05_bar AND any valid primary arm achieves '
            'P_op >= 0.70 AND FF_clean_per_doc <= 1.0 AND R_exact >= 0.35 AND '
            'paired delta_R_exact over MV-147 qwen_top2 has 95% CI lo > 0.0'
        ),
        'graded_two_layer_insufficient_for_g05': 'otherwise',
    },
}

_REQUIRED_JSON_KEYS = frozenset({'misplacement_score', 'target_paragraph', 'reason'})
_MAX_REASON_CHARS = 500


class At(NamedTuple):
    """All pinned input and output paths for MV-149. Only ``out`` is ever written."""
    out: Path
    mv146_freeze: Path
    mv148_results: Path
    mv147_freeze: Path
    mv147_qwen_reads: Path
    mv147_results: Path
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
    out=mv122.MOVES / 'mv149-r313',
    mv146_freeze=mv122.MOVES / 'mv146-r313' / 'freeze.json',
    mv148_results=mv122.MOVES / 'mv148-r313' / 'results.json',
    mv147_freeze=mv122.MOVES / 'mv147-r313' / 'freeze.json',
    mv147_qwen_reads=mv122.MOVES / 'mv147-r313' / 'qwen_reads.jsonl',
    mv147_results=mv122.MOVES / 'mv147-r313' / 'results.json',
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


# --- Focused graded 0-10 blind candidate-verification prompt & strict 3-key JSON parser/validator ----------------

_PROMPT_HEADER = (
    'You are reviewing a single highlighted candidate sentence inside a multi-paragraph section '
    'from a document to judge how likely it is that this specific sentence is misplaced from '
    'another paragraph of the same section.\n\n'
    'Instructions:\n'
    '- Many candidate sentences fit fine in their current paragraph and should score 0-5.\n'
    '- Rate the highlighted candidate sentence on an integer scale from 0 to 10:\n'
    '  * 0-2 = clearly fits its current paragraph\n'
    '  * 3-5 = somewhat awkward or ambiguous but acceptable in its current paragraph\n'
    '  * 6-8 = likely belongs in another paragraph of this section\n'
    '  * 9-10 = clearly misplaced intruder that belongs in another paragraph of this section\n'
    '- When misplacement_score >= 6, "target_paragraph" is REQUIRED and MUST be a different valid '
    'paragraph ID (e.g. "P1") from the candidate\'s current paragraph.\n'
    '- When misplacement_score <= 5, "target_paragraph" MUST be null.\n'
    '- Provide a short, concrete "reason" string explaining your score.\n'
    '- Reply with ONLY a single valid JSON object matching this exact schema (no extra keys, '
    'no missing keys, no text outside the JSON object):\n'
    '{\n'
    '  "misplacement_score": 0,\n'
    '  "target_paragraph": "P#" or null,\n'
    '  "reason": "<short reason>"\n'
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
    """Build neutral graded 0-10 candidate-verification prompt. Refuses non-public/non-invented sources."""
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
    """Strictly parse and validate the graded 0-10 3-key JSON schema; return normalized dict or None."""
    if not isinstance(text, str) or not text.strip():
        return None
    obj = mv146._extract_single_json_object(text)
    if not isinstance(obj, dict):
        return None
    if set(obj.keys()) != _REQUIRED_JSON_KEYS:
        return None

    score = obj['misplacement_score']
    pid = obj['target_paragraph']
    reason = obj['reason']

    # Strict integer 0..10 (reject bools, floats, strings, None)
    if type(score) is not int or score < 0 or score > 10:
        return None
    if not isinstance(reason, str):
        return None
    reason_clean = ' '.join(reason.split())
    if not reason_clean or len(reason_clean) > _MAX_REASON_CHARS:
        return None

    if score <= 5:
        if pid is not None:
            return None
        return {
            'misplacement_score': score,
            'target_paragraph': None,
            'reason': reason_clean,
        }

    # score >= 6
    if not isinstance(pid, str) or pid not in valid_pids or pid == candidate_current_pid:
        return None
    return {
        'misplacement_score': score,
        'target_paragraph': pid,
        'reason': reason_clean,
    }


# --- Blind fast-layer MV-148 10-feature scoring & deterministic top-4 candidate selection ------------------------

def select_top4_fast_candidates(
    paras_by_pid: dict[int, list[dict]],
    frozen_fit: dict,
    *,
    top_k: int = TOP_K,
) -> list[dict]:
    """Score Part B eligible sentences with frozen MV-148 10-feature logistic fit and select top-k.

    Each paragraph's records MUST be in exact reading order (ascending ``display_sent_idx``).
    Deterministic ranking: ``(-score, display_sent_idx)``. Selects ``k = min(top_k, n_eligible)``.
    """
    ordered_paras: dict[int, list[dict]] = {}
    flat_recs: list[dict] = []
    for p_id in sorted(p for p, recs in paras_by_pid.items() if recs):
        sorted_recs = sorted(paras_by_pid[p_id], key=lambda r: int(r['display_sent_idx']))
        ordered_paras[p_id] = sorted_recs
        flat_recs.extend(sorted_recs)

    if len(ordered_paras) < 2:
        raise _refuse('section must contain at least 2 non-empty eligible paragraphs for fast scoring')
    if len(flat_recs) < 2:
        raise _refuse(f'eligible section has fewer than 2 eligible sentences ({len(flat_recs)})')

    sf = mv148.extract_section_features(ordered_paras)
    X = sf['X']
    if X.shape[0] != len(flat_recs) or X.shape[1] != 10:
        raise _refuse(f'unexpected MV-148 feature matrix shape {X.shape}')
    scores = mv145._predict_fast_logistic(frozen_fit, X)
    if not np.all(np.isfinite(scores)):
        raise _refuse('non-finite MV-148 fast logistic scores')

    ranked = sorted(
        zip(flat_recs, scores.tolist(), strict=True),
        key=lambda pair: (-float(pair[1]), int(pair[0]['display_sent_idx'])),
    )
    k = min(int(top_k), len(ranked))
    out: list[dict] = []
    for rank, (rec, sc) in enumerate(ranked[:k], 1):
        out.append({
            'fast_rank': rank,
            'fast_score': float(sc),
            'display_sent_idx': int(rec['display_sent_idx']),
            'display_sid': str(rec['display_sid']),
            'display_pid': str(rec['display_pid']),
        })
    return out


# --- Pinned paths, code closure, isolation, and blind Step 1 manifest construction -------------------------------

def _pinned_paths(at: At) -> dict[str, Path]:
    return {
        'mv146/freeze.json': Path(at.mv146_freeze),
        'mv148/results.json': Path(at.mv148_results),
        'mv147/freeze.json': Path(at.mv147_freeze),
        'mv147/qwen_reads.jsonl': Path(at.mv147_qwen_reads),
        'mv147/results.json': Path(at.mv147_results),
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
        candidate_display_sid=c['candidate_display_sid'],
        candidate_current_pid=c['candidate_current_pid'],
        candidate_sentence_text=c['candidate_sentence_text'],
        source=INVENTED_SOURCE,
    )
    return {
        'prompt_template': d132._sha(sample_prompt.encode('utf-8')),
        'synthetic_cases': d132._sha(d132._json_bytes(SYNTHETIC_CASES)),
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


def _load_mv148_frozen_transfer_fit(path: Path) -> dict:
    m148 = mtm._load_json(path, 'mv148/results.json')
    if m148.get('row') != 'MV-148':
        raise _refuse('mv148/results.json row mismatch')
    fit = (
        ((m148.get('splits') or {}).get('public_ood') or {})
        .get('frozen_transfer_fits', {})
        .get('fast_local_coherence_logistic')
    )
    if not isinstance(fit, dict):
        raise _refuse('mv148/results.json missing splits.public_ood.frozen_transfer_fits.fast_local_coherence_logistic')
    for req in ('mean', 'std', 'b', 'w'):
        if req not in fit:
            raise _refuse(f'MV-148 frozen transfer fit missing key {req!r}')
    if len(fit['mean']) != 10 or len(fit['std']) != 10 or len(fit['w']) != 10:
        raise _refuse('MV-148 frozen transfer fit must have exactly 10 features')
    return fit


def _to_mv147_at_for_loading(at: At) -> mv147.At:
    return mv147.At(
        out=at.out,
        mv146_freeze=at.mv146_freeze,
        mv145_results=at.mv148_results,
        ood_sections=at.ood_sections,
        table_public=at.table_public,
        mv141_predictions=at.mv141_predictions,
        mv141_score_meta=at.mv141_score_meta,
        ood_bge_vectors=at.ood_bge_vectors,
        table_discovery=at.table_discovery,
        mv40_freeze=at.mv40_freeze,
        mv33_freeze=at.mv33_freeze,
        expected_sha256=None,
        n_repeats_per_kind=at.n_repeats_per_kind,
    )


def _build_manifest(at: At) -> dict:
    """Verify pinned SHA-256s, isolation, and build the deterministic blind top-4 + 30-repeat manifest.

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
    loading_at = _to_mv147_at_for_loading(at)
    isolation = mv147._check_isolation(loading_at, pub_sec_docs | pub_table_docs)

    # Load frozen MV-148 10-feature transfer fit (zero retraining) & pinned MV-146 section/relocation manifest
    frozen_fit = _load_mv148_frozen_transfer_fit(at.mv148_results)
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

    pub_records = mv147._load_public_feature_records(loading_at)
    eligible_sections, elig_keys = mv145._build_aligned_eligible(pub_records)
    elig_sec_keys = {k for k, _ in eligible_sections}
    if set(mv146_pert_by_key.keys()) != elig_sec_keys or mv146_clean_keys != elig_sec_keys:
        raise _refuse('MV-146 frozen section set does not match Public OOD-01 Part B eligible sections')

    pert_candidates: list[dict] = []
    clean_candidates: list[dict] = []
    slot_counts: Counter[str] = Counter()
    secs_lt_4 = 0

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
        clean_paras_disp, clean_idx_map = mv147._display_index_map(full_paras, relocation=None)
        clean_rendered = mv146.render_section_display(clean_paras_disp)
        clean_elig_by_pid: dict[int, list[dict]] = {}
        for p_id, recs in paras_elig.items():
            clean_elig_by_pid[p_id] = sorted(
                ({**r, **clean_idx_map[int(r['sentence'])], 'is_intruder': 0} for r in recs),
                key=lambda r: int(r['display_sent_idx']),
            )
        clean_top4 = select_top4_fast_candidates(clean_elig_by_pid, frozen_fit, top_k=TOP_K)
        if len(clean_top4) < TOP_K:
            secs_lt_4 += 1
        for cand in clean_top4:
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

        # 2. Perturbed section (exact MV-146 relocation applied before blind MV-148 10-feature fast scoring)
        pert_paras_disp, pert_idx_map = mv147._display_index_map(
            full_paras, relocation=(p_src, src_local_idx, p_dest, insert_slot),
        )
        pert_rendered = mv146.render_section_display(pert_paras_disp)
        if pert_idx_map[orig_sent_idx]['display_sid'] != m146_p['planted_display_sid']:
            raise _refuse(f'planted_display_sid mismatch on {sec_key}')
        if pert_idx_map[orig_sent_idx]['display_pid'] != m146_p['planted_current_pid']:
            raise _refuse(f'planted_current_pid mismatch on {sec_key}')

        pert_elig_by_pid: dict[int, list[dict]] = {p_id: [] for p_id in sorted(paras_elig)}
        moved_elig_rec: dict | None = None
        for p_id, recs in paras_elig.items():
            for r in recs:
                enriched = {**r, **pert_idx_map[int(r['sentence'])], 'is_intruder': 0}
                if p_id == p_src and int(r['sentence']) == orig_sent_idx:
                    moved_elig_rec = enriched
                else:
                    pert_elig_by_pid[p_id].append(enriched)
        if moved_elig_rec is None:
            raise _refuse(f'relocated sentence {orig_sent_idx} not found in paras_elig[{p_src}] for {sec_key}')
        pert_elig_by_pid[p_dest].append(moved_elig_rec)
        for p_id in pert_elig_by_pid:
            pert_elig_by_pid[p_id].sort(key=lambda r: int(r['display_sent_idx']))

        pert_top4 = select_top4_fast_candidates(pert_elig_by_pid, frozen_fit, top_k=TOP_K)
        for cand in pert_top4:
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

    # Blind deterministic shuffle over all main candidate items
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
        'sections_with_fewer_than_4_candidates': secs_lt_4,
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
        f'/work/gpuqueue/bin/gq run -c llm={model_id} -e 1m -n "embed-write MV-149 {label} unload" -- '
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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-149 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
            'PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze --out {out}'
        ),
        'read_qwen': (
            f'/work/gpuqueue/bin/gq run -c llm={q_model} -e 90m -n "embed-write MV-149 Step 2 read-qwen" -- '
            'env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} read-qwen --out {out} --model {q_model}'
        ),
        'unload_qwen': _unload_cmd(q_model, 'qwen'),
        'read_gemma': (
            f'/work/gpuqueue/bin/gq run -c llm={g_model} -e 90m -n "embed-write MV-149 Step 2 read-gemma" -- '
            'env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} read-gemma --out {out} --model {g_model}'
        ),
        'unload_gemma': _unload_cmd(g_model, 'gemma'),
        'score': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-149 Step 2 score" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
            'PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} score --out {out}'
        ),
        'verify_freeze_step2': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-149 verify-freeze step2" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
            'PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze --allow-step2 --out {out}'
        ),
    }


def _seeds_dict() -> dict[str, int]:
    return {
        'shuffle': SHUFFLE_SEED,
        'repeat': REPEAT_SEED,
        'fold': FOLD_SEED,
        'boot_qwen_fixed': BOOT_SEED_QWEN_FIXED,
        'boot_gemma_fixed': BOOT_SEED_GEMMA_FIXED,
        'boot_mean_fixed': BOOT_SEED_MEAN_FIXED,
        'boot_qwen_oof': BOOT_SEED_QWEN_OOF,
        'boot_gemma_oof': BOOT_SEED_GEMMA_OOF,
        'boot_mean_oof': BOOT_SEED_MEAN_OOF,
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
        'fixed_cutoff': FIXED_CUTOFF,
        'tau_grid': list(TAU_GRID),
        'n_oof_folds': N_OOF_FOLDS,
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
    """Execute MV-149 Step 1 blind freeze (pure CPU, ZERO LLM calls, ZERO ceiling computation, 1 file only)."""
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
    """Fail-closed verification of MV-149 Step 1 freeze (pure CPU, ZERO LLM calls)."""
    out = Path(at.out)
    frz_path = out / 'freeze.json'
    if not frz_path.is_file():
        raise _refuse('freeze.json is missing')
    files = sorted(p.name for p in out.iterdir())
    allowed = STEP2_ALLOWED_FILES if allow_step2 else STEP1_FILES
    unexpected = sorted(set(files) - allowed)
    if unexpected:
        raise _refuse(f'unexpected file(s) in {out}: {unexpected}')

    stored = mtm._load_json(frz_path, 'mv149/freeze.json')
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
    """Step 2: resumable append-only verifier pass over all items (16 synthetic + main + 30 repeats)."""
    pinned_model = _check_model(reader, model)
    vf = verify_freeze(at, allow_step2=True)
    lease = d114._active_lease_id()
    if not lease:
        raise _refuse('an active gq lease is required for Step 2')

    frz = mtm._load_json(Path(at.out) / 'freeze.json', 'mv149/freeze.json')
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


# --- Validity, section-level argmax, nested 5-fold doc-level OOF tau, MV-147 paired delta, verdicts --------------

def compute_verifier_validity(
    *,
    syn_total: int,
    syn_correct: int,
    main_total: int,
    main_parsed: int,
    rep_total: int,
    rep_parsed_both: int,
    rep_agree_bin: int,
    rep_within_2: int,
    unmapped_ids: int,
) -> dict:
    """Apply all 5 exact unrounded D-183 per-verifier validity bars using exact Fractions."""
    bar_main_parsed = Fraction(VALIDITY_BARS['main_parse_rate_min'])
    bar_syn_acc = Fraction(VALIDITY_BARS['synthetic_accuracy_min'])
    bar_rep_twice = Fraction(VALIDITY_BARS['repeat_answered_twice_min'])
    bar_rep_bin = Fraction(VALIDITY_BARS['repeat_binary_agreement_min'])
    bar_rep_w2 = Fraction(VALIDITY_BARS['repeat_score_within_2_min'])

    main_parse_rate = Fraction(main_parsed, main_total) if main_total > 0 else None
    syn_acc = Fraction(syn_correct, syn_total) if syn_total > 0 else None
    rep_twice_rate = Fraction(rep_parsed_both, rep_total) if rep_total > 0 else None
    rep_bin_rate = Fraction(rep_agree_bin, rep_parsed_both) if rep_parsed_both > 0 else None
    rep_w2_rate = Fraction(rep_within_2, rep_parsed_both) if rep_parsed_both > 0 else None

    failed: list[str] = []
    if main_parse_rate is None or main_parse_rate < bar_main_parsed:
        failed.append('main_parse_rate_below_0.98')
    if syn_acc is None or syn_acc < bar_syn_acc:
        failed.append('synthetic_accuracy_below_0.85')
    if rep_twice_rate is None or rep_twice_rate < bar_rep_twice:
        failed.append('repeat_answered_twice_below_0.90')
    if rep_bin_rate is None or rep_bin_rate < bar_rep_bin:
        failed.append('repeat_binary_agreement_below_0.85')
    if rep_w2_rate is None or rep_w2_rate < bar_rep_w2:
        failed.append('repeat_score_within_2_below_0.85')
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
        'repeat_agree_binary': rep_agree_bin,
        'repeat_binary_agreement': float(rep_bin_rate) if rep_bin_rate is not None else None,
        'repeat_within_2': rep_within_2,
        'repeat_score_within_2_rate': float(rep_w2_rate) if rep_w2_rate is not None else None,
        'unmapped_ids': unmapped_ids,
        'zero_unmapped_ids': unmapped_ids == 0,
    }


def evaluate_verdicts(
    *,
    qwen_valid: bool,
    gemma_valid: bool,
    arms: dict[str, dict],
) -> dict[str, str]:
    """Apply exhaustive pre-registered D-183 verdicts in strict order (unrounded, fail-closed on NaN/None)."""
    if qwen_valid and gemma_valid:
        validity_verdict = 'both_verifiers_valid'
        valid_arm_names = PRIMARY_ARMS
    elif qwen_valid or gemma_valid:
        validity_verdict = 'one_verifier_valid'
        prefix = 'qwen' if qwen_valid else 'gemma'
        valid_arm_names = (f'{prefix}_top4_argmax_fixed_ge6', f'{prefix}_top4_argmax_tau_oof')
    else:
        return {
            'verifier_validity_verdict': 'neither_verifier_valid',
            'two_layer_graded_operational_verdict': 'not_measured',
        }

    def _ge(val: object, bar: float) -> bool:
        return _is_finite_num(val) and float(val) >= bar

    def _le(val: object, bar: float) -> bool:
        return _is_finite_num(val) and float(val) <= bar

    def _gt(val: object, bar: float) -> bool:
        return _is_finite_num(val) and float(val) > bar

    clears_g05 = False
    improves_mv147 = False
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
            improves_mv147 = True

    if clears_g05:
        op_verdict = 'graded_two_layer_clears_g05_bar'
    elif improves_mv147:
        op_verdict = 'graded_two_layer_improves_over_mv147'
    else:
        op_verdict = 'graded_two_layer_insufficient_for_g05'

    return {
        'verifier_validity_verdict': validity_verdict,
        'two_layer_graded_operational_verdict': op_verdict,
    }


def _group_sections_from_main_items(main_items: list[dict]) -> list[dict]:
    """Group rank 1..k candidate items into section-level records in deterministic order."""
    by_sec: dict[str, list[dict]] = {}
    for item in main_items:
        by_sec.setdefault(str(item['section_item_id']), []).append(item)
    sections: list[dict] = []
    for sec_id in sorted(by_sec):
        cands = sorted(by_sec[sec_id], key=lambda c: int(c['fast_rank']))
        expected_ranks = list(range(1, len(cands) + 1))
        if [int(c['fast_rank']) for c in cands] != expected_ranks:
            raise _refuse(f'section {sec_id} has non-contiguous fast_rank values')
        c1 = cands[0]
        sections.append({
            'section_item_id': sec_id,
            'doc_id': c1['doc_id'],
            'is_perturbed': bool(c1['is_perturbed']),
            'planted_display_sid': c1['planted_display_sid'],
            'true_home_pid': c1['true_home_pid'],
            'slot_bucket': c1['slot_bucket'],
            'candidates': cands,
        })
    return sections


def _section_argmax_candidates(
    sections: list[dict],
    recs: dict[str, dict],
    *,
    max_rank: int = TOP_K,
) -> dict[str, dict | None]:
    """Pick the single highest-scoring parsed candidate per section (tie-breaking by ascending fast_rank)."""
    out: dict[str, dict | None] = {}
    for sec in sections:
        scored: list[tuple[float, int, str, str | None]] = []
        for cand in sec['candidates']:
            if int(cand['fast_rank']) > max_rank:
                continue
            parsed = (recs.get(cand['item_id']) or {}).get('parsed')
            if parsed is not None:
                scored.append((
                    float(parsed['misplacement_score']),
                    int(cand['fast_rank']),
                    str(cand['candidate_display_sid']),
                    parsed['target_paragraph'],
                ))
        if not scored:
            out[sec['section_item_id']] = None
        else:
            scored.sort(key=lambda t: (-t[0], t[1]))
            sc, rank, sid, pid = scored[0]
            out[sec['section_item_id']] = {
                'score': sc,
                'fast_rank': rank,
                'candidate_display_sid': sid,
                'target_paragraph': pid,
            }
    return out


def _section_mean_argmax_candidates(
    sections: list[dict],
    q_recs: dict[str, dict],
    g_recs: dict[str, dict],
    *,
    max_rank: int = TOP_K,
) -> dict[str, dict | None]:
    """Average qwen and gemma 0..10 scores per candidate and pick section argmax (tie-break ascending fast_rank)."""
    out: dict[str, dict | None] = {}
    for sec in sections:
        scored: list[tuple[float, int, str, str | None]] = []
        for cand in sec['candidates']:
            if int(cand['fast_rank']) > max_rank:
                continue
            qp = (q_recs.get(cand['item_id']) or {}).get('parsed')
            gp = (g_recs.get(cand['item_id']) or {}).get('parsed')
            if qp is not None and gp is not None:
                qs = float(qp['misplacement_score'])
                gs = float(gp['misplacement_score'])
                mean_sc = 0.5 * (qs + gs)
                q_pid = qp['target_paragraph']
                g_pid = gp['target_paragraph']
                if q_pid == g_pid:
                    pid = q_pid
                elif qs > gs and q_pid is not None:
                    pid = q_pid
                elif gs > qs and g_pid is not None:
                    pid = g_pid
                else:
                    pid = q_pid or g_pid
                scored.append((
                    mean_sc,
                    int(cand['fast_rank']),
                    str(cand['candidate_display_sid']),
                    pid,
                ))
        if not scored:
            out[sec['section_item_id']] = None
        else:
            scored.sort(key=lambda t: (-t[0], t[1]))
            sc, rank, sid, pid = scored[0]
            out[sec['section_item_id']] = {
                'score': sc,
                'fast_rank': rank,
                'candidate_display_sid': sid,
                'target_paragraph': pid,
            }
    return out


def _decisions_from_argmax_threshold(
    sections: list[dict],
    argmax_map: dict[str, dict | None],
    tau: float,
) -> dict[str, tuple[bool, str | None, str | None]]:
    out: dict[str, tuple[bool, str | None, str | None]] = {}
    for sec in sections:
        sid = sec['section_item_id']
        best = argmax_map.get(sid)
        if best is not None and float(best['score']) >= float(tau):
            out[sid] = (True, str(best['candidate_display_sid']), best['target_paragraph'])
        else:
            out[sid] = (False, None, None)
    return out


def _assign_doc_folds(all_docs: list[str], *, n_folds: int = N_OOF_FOLDS, seed: int = FOLD_SEED) -> dict[str, int]:
    """Deterministically assign sorted documents to balanced folds 0..n_folds-1."""
    sorted_docs = sorted(all_docs)
    if len(sorted_docs) < n_folds:
        raise _refuse(f'cannot create {n_folds} doc folds from {len(sorted_docs)} documents')
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(sorted_docs))
    return {sorted_docs[int(doc_pos)]: int(rank % n_folds) for rank, doc_pos in enumerate(perm)}


def _select_tau_on_train(
    train_sections: list[dict],
    argmax_map: dict[str, dict | None],
    n_train_docs: int,
) -> float:
    """Select tau in TAU_GRID maximizing R_exact subject to P_op >= 0.70 and FF_clean/doc <= 1.0.

    Fallback: maximize P_op subject to FF_clean/doc <= 1.0 (then R_exact, then higher tau).
    """
    n_pert = sum(1 for s in train_sections if s['is_perturbed'])
    feasible: list[tuple[float, float, float, float]] = []
    fallback: list[tuple[float, float, float, float]] = []

    for tau in TAU_GRID:
        tp = 0
        fp_clean = 0
        fp_wrong = 0
        for sec in train_sections:
            best = argmax_map.get(sec['section_item_id'])
            flagged = best is not None and float(best['score']) >= tau
            if not flagged:
                continue
            if sec['is_perturbed']:
                if best['candidate_display_sid'] == sec['planted_display_sid']:
                    tp += 1
                else:
                    fp_wrong += 1
            else:
                fp_clean += 1
        flagged_tot = tp + fp_clean + fp_wrong
        r_ex = (tp / n_pert) if n_pert > 0 else 0.0
        p_op = (tp / flagged_tot) if flagged_tot > 0 else 0.0
        ff_doc = (fp_clean / n_train_docs) if n_train_docs > 0 else float('inf')

        if p_op >= G05_MIN_PRECISION and ff_doc <= G05_MAX_FF_CLEAN_PER_DOC:
            feasible.append((r_ex, p_op, -ff_doc, tau))
        if ff_doc <= G05_MAX_FF_CLEAN_PER_DOC:
            fallback.append((p_op, r_ex, -ff_doc, tau))

    if feasible:
        feasible.sort(reverse=True)
        return float(feasible[0][3])
    if fallback:
        fallback.sort(reverse=True)
        return float(fallback[0][3])
    return float(TAU_GRID[-1])


def _calibrate_oof_decisions(
    sections: list[dict],
    argmax_map: dict[str, dict | None],
    all_docs: list[str],
    fold_map: dict[str, int],
) -> tuple[dict[str, tuple[bool, str | None, str | None]], dict[str, float]]:
    """Nested 5-fold doc-level OOF threshold calibration: fit tau on 4 folds, apply strictly to held-out fold."""
    decisions: dict[str, tuple[bool, str | None, str | None]] = {}
    tau_by_fold: dict[str, float] = {}
    folds = sorted(set(fold_map.values()))
    for f in folds:
        train_docs = {d for d, df in fold_map.items() if df != f}
        train_secs = [s for s in sections if s['doc_id'] in train_docs]
        val_secs = [s for s in sections if fold_map[s['doc_id']] == f]
        tau_f = _select_tau_on_train(train_secs, argmax_map, len(train_docs))
        tau_by_fold[str(f)] = tau_f
        val_dec = _decisions_from_argmax_threshold(val_secs, argmax_map, tau_f)
        decisions.update(val_dec)
    return decisions, tau_by_fold


def _cluster_boot_auc(
    scores: np.ndarray,
    y: np.ndarray,
    doc_idx: np.ndarray,
    weights: np.ndarray,
    n_docs: int,
) -> tuple[dict, dict]:
    """Compute threshold-free PR-AUC and ROC-AUC with whole-document cluster bootstrap CIs."""
    pr_fig = g05.compute_pr_auc(scores, y)
    roc_fig = g05.compute_roc_auc(scores, y)
    pr_boots: list[float] = []
    roc_boots: list[float] = []
    for row_i in range(weights.shape[0]):
        item_w = weights[row_i, doc_idx]
        pr_b = g05.compute_pr_auc(scores, y, item_w)
        if pr_b is not None:
            pr_boots.append(pr_b)
        roc_b = g05.compute_roc_auc(scores, y, item_w)
        if roc_b is not None:
            roc_boots.append(roc_b)
    return (
        g05._summarize_boot_vals(pr_fig, pr_boots, n_docs),
        g05._summarize_boot_vals(roc_fig, roc_boots, n_docs),
    )


def _evaluate_section_arm(
    sections: list[dict],
    decisions: dict[str, tuple[bool, str | None, str | None]],
    *,
    argmax_map: dict[str, dict | None] | None,
    all_docs: list[str],
    bootstrap_draws: int,
    bootstrap_seed: int,
    mv147_tp_doc: np.ndarray | None = None,
    tau_by_fold: dict[str, float] | None = None,
    fixed_tau: float | None = None,
) -> dict:
    """Compute exact operational metrics, slot_bucket breakdown, PR/ROC-AUC, and paired delta vs MV-147."""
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

    sec_scores: list[float] = []
    sec_y: list[int] = []
    sec_doc_idx: list[int] = []

    for sec in sections:
        sid = sec['section_item_id']
        d_i = doc_to_idx[sec['doc_id']]
        flagged, cand_sid, sug_pid = decisions.get(sid, (False, None, None))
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

        if argmax_map is not None:
            best = argmax_map.get(sid)
            if best is not None:
                sec_scores.append(float(best['score']))
                is_pos = 1 if (sec['is_perturbed'] and best['candidate_display_sid'] == sec['planted_display_sid']) else 0
                sec_y.append(is_pos)
                sec_doc_idx.append(d_i)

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
            'n_clean': sum(1 for sec in sections if not sec['is_perturbed']),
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
    if fixed_tau is not None:
        out['tau'] = float(fixed_tau)
    if tau_by_fold is not None:
        out['tau_oof_by_fold'] = tau_by_fold

    if argmax_map is not None and sec_scores:
        pr_auc, roc_auc = _cluster_boot_auc(
            np.asarray(sec_scores, dtype=np.float64),
            np.asarray(sec_y, dtype=np.int8),
            np.asarray(sec_doc_idx, dtype=np.int64),
            weights,
            n_docs,
        )
        out['pr_auc'] = pr_auc
        out['roc_auc'] = roc_auc

    if mv147_tp_doc is not None:
        diff_doc = tp_doc - mv147_tp_doc
        out['delta_r_exact_vs_mv147_qwen_top2'] = mv146._cluster_bootstrap_ratio_vec(
            diff_doc, n_pert_doc, weights,
        )

    return out


def _evaluate_multiflag_arm(
    sections: list[dict],
    recs: dict[str, dict],
    *,
    tau: float,
    all_docs: list[str],
    bootstrap_draws: int,
    bootstrap_seed: int,
) -> dict:
    """Descriptive: multi-flagging without section-argmax (flag every candidate with score >= tau)."""
    n_docs = len(all_docs)
    doc_to_idx = {d: i for i, d in enumerate(all_docs)}
    tp_doc = np.zeros(n_docs, dtype=np.float64)
    fp_wrong_doc = np.zeros(n_docs, dtype=np.float64)
    fp_clean_doc = np.zeros(n_docs, dtype=np.float64)
    n_pert_doc = np.zeros(n_docs, dtype=np.float64)
    ones_doc = np.ones(n_docs, dtype=np.float64)

    for sec in sections:
        d_i = doc_to_idx[sec['doc_id']]
        if sec['is_perturbed']:
            n_pert_doc[d_i] += 1.0
        for cand in sec['candidates']:
            p = (recs.get(cand['item_id']) or {}).get('parsed')
            if p is None or float(p['misplacement_score']) < tau:
                continue
            if sec['is_perturbed']:
                if cand['candidate_display_sid'] == sec['planted_display_sid']:
                    tp_doc[d_i] += 1.0
                else:
                    fp_wrong_doc[d_i] += 1.0
            else:
                fp_clean_doc[d_i] += 1.0

    rng = np.random.default_rng(bootstrap_seed)
    picks = rng.integers(0, n_docs, size=(bootstrap_draws, n_docs))
    weights = np.zeros((bootstrap_draws, n_docs), dtype=np.float64)
    for row_i in range(bootstrap_draws):
        np.add.at(weights[row_i], picks[row_i], 1.0)

    fp_total_doc = fp_clean_doc + fp_wrong_doc
    flagged_total_doc = tp_doc + fp_total_doc
    return {
        'tau': float(tau),
        'counts': {
            'n_docs': n_docs,
            'n_perturbed': int(n_pert_doc.sum()),
            'tp': int(tp_doc.sum()),
            'fp_clean': int(fp_clean_doc.sum()),
            'fp_wrong_sent_in_perturbed': int(fp_wrong_doc.sum()),
            'total_flagged': int(flagged_total_doc.sum()),
        },
        'r_exact': mv146._cluster_bootstrap_ratio_vec(tp_doc, n_pert_doc, weights),
        'p_op': mv146._cluster_bootstrap_ratio_vec(tp_doc, flagged_total_doc, weights),
        'ff_clean_per_doc': mv146._cluster_bootstrap_ratio_vec(fp_clean_doc, ones_doc, weights),
        'ff_total_per_doc': mv146._cluster_bootstrap_ratio_vec(fp_total_doc, ones_doc, weights),
    }


def _reconstruct_mv147_qwen_top2_per_doc(at: At, all_docs: list[str]) -> tuple[np.ndarray, dict]:
    """Reconstruct per-doc TP vector for audited MV-147 qwen_top2 and verify exact match to MV-147 results.json."""
    m147_frz = mtm._load_json(at.mv147_freeze, 'mv147/freeze.json')
    m147_res = mtm._load_json(at.mv147_results, 'mv147/results.json')
    m147_q_recs = mv147._load_reads_jsonl(at.mv147_qwen_reads, MODELS['qwen'])

    m147_secs = mv147._group_sections_from_main_items(m147_frz['main_items'])
    m147_dec = mv147._reader_section_decisions(m147_secs, m147_q_recs, top_k=2)

    doc_to_idx = {d: i for i, d in enumerate(all_docs)}
    tp_doc = np.zeros(len(all_docs), dtype=np.float64)
    n_pert_total = 0
    for sec in m147_secs:
        if not sec['is_perturbed']:
            continue
        n_pert_total += 1
        d_id = sec['doc_id']
        if d_id not in doc_to_idx:
            raise _refuse(f'MV-147 doc {d_id!r} not in MV-149 Public OOD-01 docs')
        flagged, cand_sid, _ = m147_dec.get(sec['section_item_id'], (False, None, None))
        if flagged and cand_sid == sec['planted_display_sid']:
            tp_doc[doc_to_idx[d_id]] += 1.0

    rec_tp = int(tp_doc.sum())
    want_arm = ((m147_res.get('arms') or {}).get('qwen_top2') or {})
    want_tp = (want_arm.get('counts') or {}).get('tp')
    want_r = (want_arm.get('r_exact') or {}).get('figure')
    if want_tp is not None and rec_tp != int(want_tp):
        raise _refuse(f'reconstructed MV-147 qwen_top2 TP={rec_tp} != pinned results.json TP={want_tp}')
    rec_r = (rec_tp / n_pert_total) if n_pert_total > 0 else 0.0
    if want_r is not None and abs(rec_r - float(want_r)) > 1e-12:
        raise _refuse(f'reconstructed MV-147 qwen_top2 R_exact={rec_r} != pinned results.json {want_r}')

    return tp_doc, {
        'qwen_top2_tp': rec_tp,
        'qwen_top2_n_perturbed': n_pert_total,
        'qwen_top2_r_exact': rec_r,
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
        if p is not None and p.get('target_paragraph') is not None:
            sp = spec_by_id[iid]
            if p['target_paragraph'] not in set(sp['valid_pids']) or p['target_paragraph'] == sp['candidate_current_pid']:
                unmapped_ids += 1

    syn_correct = 0
    for c in syn_cases:
        p = (recs.get(c['item_id']) or {}).get('parsed')
        if p is not None:
            sc = int(p['misplacement_score'])
            if not c['is_perturbed']:
                if sc <= 5 and p['target_paragraph'] is None:
                    syn_correct += 1
            else:
                if sc >= FIXED_CUTOFF and p['target_paragraph'] == c['true_home_pid']:
                    syn_correct += 1

    main_parsed = sum(1 for item in main_items if (recs.get(item['item_id']) or {}).get('parsed') is not None)

    rep_parsed_both = 0
    rep_agree_bin = 0
    rep_within_2 = 0
    for rep in rep_items:
        p1 = (recs.get(rep['ref_item_id']) or {}).get('parsed')
        p2 = (recs.get(rep['item_id']) or {}).get('parsed')
        if p1 is not None and p2 is not None:
            rep_parsed_both += 1
            s1 = int(p1['misplacement_score'])
            s2 = int(p2['misplacement_score'])
            if (s1 >= FIXED_CUTOFF) == (s2 >= FIXED_CUTOFF):
                rep_agree_bin += 1
            if abs(s1 - s2) <= 2:
                rep_within_2 += 1

    return compute_verifier_validity(
        syn_total=len(syn_cases),
        syn_correct=syn_correct,
        main_total=len(main_items),
        main_parsed=main_parsed,
        rep_total=len(rep_items),
        rep_parsed_both=rep_parsed_both,
        rep_agree_bin=rep_agree_bin,
        rep_within_2=rep_within_2,
        unmapped_ids=unmapped_ids,
    )


def _compute_descriptive_diagnostics(
    sections: list[dict],
    main_items: list[dict],
    q_recs: dict[str, dict],
    g_recs: dict[str, dict],
) -> dict:
    """Compute descriptive-only proposer ceilings, score histograms (0..10), and candidate-level AUCs (Step 2 ONLY)."""
    pert_secs = [s for s in sections if s['is_perturbed']]
    n_pert = len(pert_secs)
    ceilings: dict[str, dict] = {}
    for k in (1, 2, 3, 4):
        hits = sum(
            1 for s in pert_secs
            if any(
                c['candidate_display_sid'] == s['planted_display_sid']
                for c in s['candidates']
                if int(c['fast_rank']) <= k
            )
        )
        ceilings[f'top{k}'] = {
            'hits': hits,
            'n_perturbed_sections': n_pert,
            'recall_ceiling': (hits / n_pert) if n_pert > 0 else None,
        }

    def _reader_diag(recs: dict[str, dict]) -> dict:
        hist_true = {str(i): 0 for i in range(11)}
        hist_pert_neg = {str(i): 0 for i in range(11)}
        hist_clean_neg = {str(i): 0 for i in range(11)}
        cand_scores: list[float] = []
        cand_y: list[int] = []
        for it in main_items:
            p = (recs.get(it['item_id']) or {}).get('parsed')
            if p is None:
                continue
            sc = int(p['misplacement_score'])
            is_true = bool(it['is_perturbed'] and it['candidate_display_sid'] == it['planted_display_sid'])
            if is_true:
                hist_true[str(sc)] += 1
            elif it['is_perturbed']:
                hist_pert_neg[str(sc)] += 1
            else:
                hist_clean_neg[str(sc)] += 1
            cand_scores.append(float(sc))
            cand_y.append(1 if is_true else 0)
        sc_arr = np.asarray(cand_scores, dtype=np.float64)
        y_arr = np.asarray(cand_y, dtype=np.int8)
        return {
            'score_histogram_true_intruders': hist_true,
            'score_histogram_perturbed_negatives': hist_pert_neg,
            'score_histogram_clean_negatives': hist_clean_neg,
            'candidate_pr_auc': g05.compute_pr_auc(sc_arr, y_arr) if len(sc_arr) else None,
            'candidate_roc_auc': g05.compute_roc_auc(sc_arr, y_arr) if len(sc_arr) else None,
        }

    return {
        'fast_proposer_ceiling': ceilings,
        'score_histograms': {
            'qwen': _reader_diag(q_recs),
            'gemma': _reader_diag(g_recs),
        },
    }


def score(at: At = PRODUCTION, *, bootstrap_draws: int = BOOTSTRAP_DRAWS) -> dict:
    """Step 2 (pure CPU): score qwen_reads.jsonl and gemma_reads.jsonl, write results.json."""
    vf = verify_freeze(at, allow_step2=True)
    frz = mtm._load_json(Path(at.out) / 'freeze.json', 'mv149/freeze.json')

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
    fold_map = _assign_doc_folds(all_docs, n_folds=N_OOF_FOLDS, seed=FOLD_SEED)

    mv147_tp_doc, mv147_baseline = _reconstruct_mv147_qwen_top2_per_doc(at, all_docs)

    q_argmax = _section_argmax_candidates(sections, q_recs, max_rank=TOP_K)
    g_argmax = _section_argmax_candidates(sections, g_recs, max_rank=TOP_K)
    m_argmax = _section_mean_argmax_candidates(sections, q_recs, g_recs, max_rank=TOP_K)

    q_oof_dec, q_tau_folds = _calibrate_oof_decisions(sections, q_argmax, all_docs, fold_map)
    g_oof_dec, g_tau_folds = _calibrate_oof_decisions(sections, g_argmax, all_docs, fold_map)
    m_oof_dec, m_tau_folds = _calibrate_oof_decisions(sections, m_argmax, all_docs, fold_map)

    arms = {
        'qwen_top4_argmax_fixed_ge6': _evaluate_section_arm(
            sections,
            _decisions_from_argmax_threshold(sections, q_argmax, FIXED_CUTOFF),
            argmax_map=q_argmax,
            all_docs=all_docs,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=BOOT_SEED_QWEN_FIXED,
            mv147_tp_doc=mv147_tp_doc,
            fixed_tau=FIXED_CUTOFF,
        ),
        'gemma_top4_argmax_fixed_ge6': _evaluate_section_arm(
            sections,
            _decisions_from_argmax_threshold(sections, g_argmax, FIXED_CUTOFF),
            argmax_map=g_argmax,
            all_docs=all_docs,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=BOOT_SEED_GEMMA_FIXED,
            mv147_tp_doc=mv147_tp_doc,
            fixed_tau=FIXED_CUTOFF,
        ),
        'mean_top4_argmax_fixed_ge6': _evaluate_section_arm(
            sections,
            _decisions_from_argmax_threshold(sections, m_argmax, FIXED_CUTOFF),
            argmax_map=m_argmax,
            all_docs=all_docs,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=BOOT_SEED_MEAN_FIXED,
            mv147_tp_doc=mv147_tp_doc,
            fixed_tau=FIXED_CUTOFF,
        ),
        'qwen_top4_argmax_tau_oof': _evaluate_section_arm(
            sections,
            q_oof_dec,
            argmax_map=q_argmax,
            all_docs=all_docs,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=BOOT_SEED_QWEN_OOF,
            mv147_tp_doc=mv147_tp_doc,
            tau_by_fold=q_tau_folds,
        ),
        'gemma_top4_argmax_tau_oof': _evaluate_section_arm(
            sections,
            g_oof_dec,
            argmax_map=g_argmax,
            all_docs=all_docs,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=BOOT_SEED_GEMMA_OOF,
            mv147_tp_doc=mv147_tp_doc,
            tau_by_fold=g_tau_folds,
        ),
        'mean_top4_argmax_tau_oof': _evaluate_section_arm(
            sections,
            m_oof_dec,
            argmax_map=m_argmax,
            all_docs=all_docs,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=BOOT_SEED_MEAN_OOF,
            mv147_tp_doc=mv147_tp_doc,
            tau_by_fold=m_tau_folds,
        ),
    }

    # Descriptive beside (deciding nothing): fixed cutoffs 5/7/8, top2/top3 subsets, multi-flagging
    descriptive_arms: dict[str, dict] = {}
    for cut in (5, 7, 8):
        for label, amap in (('qwen', q_argmax), ('gemma', g_argmax), ('mean', m_argmax)):
            descriptive_arms[f'{label}_top4_argmax_fixed_ge{cut}'] = _evaluate_section_arm(
                sections,
                _decisions_from_argmax_threshold(sections, amap, cut),
                argmax_map=amap,
                all_docs=all_docs,
                bootstrap_draws=bootstrap_draws,
                bootstrap_seed=BOOT_SEED_DESC,
                mv147_tp_doc=mv147_tp_doc,
                fixed_tau=cut,
            )
    for k_sub in (2, 3):
        q_sub = _section_argmax_candidates(sections, q_recs, max_rank=k_sub)
        g_sub = _section_argmax_candidates(sections, g_recs, max_rank=k_sub)
        m_sub = _section_mean_argmax_candidates(sections, q_recs, g_recs, max_rank=k_sub)
        for label, amap in (('qwen', q_sub), ('gemma', g_sub), ('mean', m_sub)):
            descriptive_arms[f'{label}_top{k_sub}_argmax_fixed_ge6'] = _evaluate_section_arm(
                sections,
                _decisions_from_argmax_threshold(sections, amap, FIXED_CUTOFF),
                argmax_map=amap,
                all_docs=all_docs,
                bootstrap_draws=bootstrap_draws,
                bootstrap_seed=BOOT_SEED_DESC,
                mv147_tp_doc=mv147_tp_doc,
                fixed_tau=FIXED_CUTOFF,
            )
    descriptive_arms['qwen_top4_multiflag_ge6'] = _evaluate_multiflag_arm(
        sections, q_recs, tau=FIXED_CUTOFF, all_docs=all_docs,
        bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED_DESC,
    )
    descriptive_arms['gemma_top4_multiflag_ge6'] = _evaluate_multiflag_arm(
        sections, g_recs, tau=FIXED_CUTOFF, all_docs=all_docs,
        bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED_DESC,
    )

    descriptive_diagnostics = _compute_descriptive_diagnostics(sections, main_items, q_recs, g_recs)

    verdict_inputs = {
        name: {
            'p_op': arm['p_op']['figure'],
            'r_exact': arm['r_exact']['figure'],
            'ff_clean_per_doc': arm['ff_clean_per_doc']['figure'],
            'delta_r_exact_ci_lo': (arm.get('delta_r_exact_vs_mv147_qwen_top2') or {}).get('ci_lo'),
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
        'mv147_baseline': mv147_baseline,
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
            'MV-149 (D-183): Stage-1 two-layer (MV-148 top-4 fast-propose + graded 0-10 '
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
