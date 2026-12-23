"""MV-152 (D-186): Stage-1 comparative two-paragraph D-161-initialized ModernBERT-large
cross-encoder + MV-148 top-4 fast fusion (terminal synthetic single-sentence placement run)
on Discovery 5-fold CV (24 docs) and external Public OOD-01 (40 docs).

Reuses pinned section, fold, isolation, bootstrap, embedding, and baseline reconstruction
structures from ``experiments/d185_mv151_xenc_placement.py`` (``MV-151``),
``experiments/d183_mv149_graded_two_layer_verify.py`` (``MV-149``),
``experiments/d182_mv148_local_coherence_proposer.py`` (``MV-148``),
``experiments/d179_mv145_operational_placement_flagging.py`` (``MV-145``),
``experiments/d112_mv84_init_misplacement_detector.py`` (``MV-99``), and
``experiments/d119_mv122_production_checkpoint.py`` (``MV-122``) without modifying any prior
module.

Strictly self-supervised / LLM-built and provisional (D-034, D-023, D-039, D-050, D-069, D-081,
D-102, D-161, D-176, D-179, D-180, D-181, D-182, D-183, D-184, D-185, D-186): ``$0.00`` USD,
offline local ``ModernBERT-large`` (``45bb4654a4d5aaff24dd11d4781fa46d39bf8c13``) initialized
fold-for-fold from ``mv135-r313/fold-{k}/fold-{k}/shared-s84002.safetensors`` (seed 84002 ONLY)
on ``gpu.3090:1`` via ``gq``, zero LLM calls, locked private ``test_half`` (29 docs) and
``MV-33`` (7 docs) completely untouched. No person judged a sentence, NOT a ``G-05`` pass,
unwired by design, and changes no flag, gate, or default.

Strict Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` NEVER load ``ModernBERT-large``
or ``mv135-r313`` weights, NEVER import ``torch`` or ``transformers``, NEVER run any GPU fit or
inference, NEVER call any LLM, NEVER open or inspect any ``test_half`` or ``MV-33`` sentence text,
and NEVER compute, print, or report any real-data score, threshold, or overlap with planted labels.
Step 1 writes strictly 1 private file: ``/work/embed-write/output/moves/mv152-r313/freeze.json``.

Caller: its own command line, unwired in product code by design::

    python -m experiments.d186_mv152_comp_xenc_placement freeze
    python -m experiments.d186_mv152_comp_xenc_placement verify-freeze [--allow-step2]
    python -m experiments.d186_mv152_comp_xenc_placement train-fold --fold {0..4}
    python -m experiments.d186_mv152_comp_xenc_placement score
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
from typing import Any, Callable, NamedTuple

import numpy as np

from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_g07_modernbert_xenc_rescue as mv112
from experiments import d112_missing_move_discovery as mm
from experiments import d112_mv84_init_misplacement_detector as mv99
from experiments import d112_structure_discovery as sd
from experiments import d119_mv122_production_checkpoint as mv122
from experiments import d173_mv131_paragraph_presence as d173
from experiments import d177_mv143_hybrid_placement as mv143
from experiments import d179_mv145_operational_placement_flagging as mv145
from experiments import d180_mv146_slow_placement_flagging as mv146
from experiments import d181_mv147_two_layer_placement_verify as mv147
from experiments import d182_mv148_local_coherence_proposer as mv148
from experiments import d183_mv149_graded_two_layer_verify as mv149
from experiments import d185_mv151_xenc_placement as mv151
from experiments import move_tagger_multi as mtm

ROW = 'MV-152'
GATE = 'd186_mv152_comp_xenc_placement'
DECISION = 'D-186'
VERSION = 'd186-mv152-comp-xenc-placement-v1'
REPO = Path(__file__).resolve().parents[1]

MODEL_DIR = mv99.MODEL_DIR  # /work/embed-write-train/ModernBERT-large/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13
TRAIN_PYTHON = mv99.TRAIN_PYTHON  # /work/embed-write-train/venv/bin/python
MODERNBERT_LARGE_FILES = tuple(mv99.MODERNBERT_LARGE_FILES)
D161_INIT_SEED = 84002  # CRITICAL: seed 84002 ONLY (verified converged across all 5 folds)

PUBLIC_SOURCES = mv146.PUBLIC_SOURCES
N_FOLDS = 5
TOP_K = 4
SLOT_BUCKETS = ('start', 'middle', 'end')

# Fine-tuning & dynamic multi-epoch hyperparameters (D-186 frozen)
MAX_LENGTH = 768
EPOCHS = 4
BATCH_SIZE = 16  # 4 views * 4 examples/view = 16 examples/batch (keeps each view intact for margin loss)
VIEWS_PER_BATCH = 4
ENCODER_LR = 2e-5
HEAD_LR = 1e-4
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
GRAD_CLIP = 1.0
MARGIN_VALUE = 1.0
MARGIN_WEIGHT = 0.5
PERTURBED_VIEWS_PER_SEC_PER_EPOCH = 4
CLEAN_VIEWS_PER_SEC_PER_EPOCH = 1
HARD_NEGS_PER_PERTURBED_VIEW = 3
HARD_NEGS_PER_CLEAN_VIEW = 4
INFER_BATCH_SIZE = 32

# 3-feature fusion combiner (D-186 frozen)
C_GRID = (0.1, 1.0, 10.0)
HYBRID_FEATURE_NAMES = ('comp_logit', 'comp_gap', 'mv148_fast_logit')

# Deterministic seeds (D-186 frozen)
TRAIN_SEED_BASE = 152000  # fold k -> 152000 + k (152000..152004)
FOLD_SEEDS = tuple(TRAIN_SEED_BASE + k for k in range(N_FOLDS))
PAIR_GEN_SEED_BASE = 152010
DISCOVERY_EVAL_SEED = mv148.DISCOVERY_INTRUDER_SEED  # 148101: exact MV-148 Discovery perturbed sections
BOOT_SEED_STANDALONE = 152100
BOOT_SEED_HYBRID = 152101
BOOT_SEED_DESC = 152102
BOOTSTRAP_DRAWS = 2000

# Operational bars (D-186 frozen, unrounded)
G05_MIN_PRECISION = 0.70
G05_MIN_RECALL = 0.50
G05_MAX_FF_CLEAN_PER_DOC = 1.0
FAST_REPLACE_MAX_MS_PER_DOC = 5000.0
FAST_REPLACE_MIN_RECALL_A = 0.30
FAST_REPLACE_MIN_DELTA_CI_LO_A = -0.03
FAST_REPLACE_MIN_RECALL_B = 0.35
FAST_REPLACE_MIN_DELTA_CI_LO_B = 0.0

PRIMARY_ARMS = (
    'comp_xenc_top4_argmax_tau_oof',
    'comp_xenc_mv148_hybrid_top4_argmax_tau_oof',
)

STEP1_FILES = frozenset({'freeze.json'})
STEP2_ALLOWED_TOP = frozenset({
    'freeze.json',
    'results.json',
    *(f'fold-{k}' for k in range(N_FOLDS)),
    *(f'fold-{k}.part' for k in range(N_FOLDS)),
})
STEP2_ALLOWED_FOLD_FILES = frozenset({
    'model.safetensors',
    'train_meta.json',
    'oof_preds.json',
    'ood_preds.json',
})
STEP2_ALLOWED_FOLD_ATOMIC_PARTS = frozenset(
    f'{fname}.part' for fname in STEP2_ALLOWED_FOLD_FILES
)

DEFAULT_EXPECTED_SHA256: dict[str, str] = {
    'modernbert_large/config.json': mv99.DEFAULT_EXPECTED_SHA256['modernbert_large']['config.json'],
    'modernbert_large/model.safetensors': mv99.DEFAULT_EXPECTED_SHA256['modernbert_large']['model.safetensors'],
    'modernbert_large/special_tokens_map.json': mv99.DEFAULT_EXPECTED_SHA256['modernbert_large']['special_tokens_map.json'],
    'modernbert_large/tokenizer.json': mv99.DEFAULT_EXPECTED_SHA256['modernbert_large']['tokenizer.json'],
    'modernbert_large/tokenizer_config.json': mv99.DEFAULT_EXPECTED_SHA256['modernbert_large']['tokenizer_config.json'],
    'mv135/fold-0/shared-s84002.safetensors': '0a8435a44fd3583307f3c94cc9d8c29bed2284a329305f5ec1f2d8c2045f8302',
    'mv135/fold-1/shared-s84002.safetensors': 'cf95497787ede503f8ad91a539058ad6391b90538708751666281a49bf9c3c08',
    'mv135/fold-2/shared-s84002.safetensors': 'd072f7b29dd14d80e95bf9fbca71b87c5d4097d8ecc9523b543e9e53e7b8ab12',
    'mv135/fold-3/shared-s84002.safetensors': '070a8b79d9205befcf36358aed563b45055d3a5cc0bd85b6c136b2782b5572ec',
    'mv135/fold-4/shared-s84002.safetensors': 'cc9ab2c4b26c2b8ae0024d966a75739f72586f66dd5932e1019e1901e2a9d3d4',
    'mv84/sections_compat.jsonl': '276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1',
    'mv134/table-discovery.jsonl': '1c7eb69cb35ba4326d9809c795f2402a856661ad3163880ecc25afb64b1f3c9e',
    'mv92/vectors.npz': '9a4e1dab2a16a8c8c3fce0468b4f9813cbff7555633621a66a508901007f7939',
    'ood01/sections.jsonl': '9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc',
    'mv134/table-public.jsonl': '665f29fd790b0f57d6f99db3c4a081fbbd0542ee23e7a547e8e09c9344bde2c7',
    'mv141/predictions.npz': mv149.DEFAULT_EXPECTED_SHA256['mv141/predictions.npz'],
    'mv141/score_meta.json': mv149.DEFAULT_EXPECTED_SHA256['mv141/score_meta.json'],
    'ood_rd04/ood_bge_vectors.npz': 'a6e18bdb3230a59ec91e480b9297f93cc164aeaa8da4e7f38a110658e36a14c4',
    'mv146/freeze.json': '366755801a5b0702b75b0e365b5ba727d9390ca96d3971cab46401e66a1392d8',
    'mv148/freeze.json': 'a7274b49af69ba96fda0feff643bc6cb6a16cef8707649c29645943f4c468657',
    'mv148/results.json': 'be223d386e48438649b388c750c9d9b449f3bab0c5bcb44a3d65f93d0293e5b8',
    'mv149/freeze.json': '57e10de12a31fe5410a9a243ea4f98e0e1cc375782b4a33fad78ccea829df6b7',
    'mv149/results.json': '6b8f63c76b7ff2ef511cbc58111d3f546830d4200c4fa7f75a3c071a779bffdc',
    'mv149/qwen_reads.jsonl': '2f955510fea0b3bb5d29c3d451f1801dd39610656173c3a8df336cea2c054b0b',
    'mv40/freeze.json': 'dcb842787fd07815689e31095e7984c8f64a74a64ef4621620661181f7bc2588',
    'mv33/freeze.json': 'a6baae5f0973c22e0b95c72c83221c1b58390742d4a271b08ed08107cea32e7b',
}

DISCLAIMER = (
    'Self-supervised / LLM-built and provisional (D-034, D-023, D-039, D-050, D-069, D-081, D-102, '
    'D-161, D-176, D-179, D-180, D-181, D-182, D-183, D-184, D-185, D-186): $0.00 USD, offline local '
    'ModernBERT-large (45bb4654a4d5aaff24dd11d4781fa46d39bf8c13) initialized fold-for-fold from '
    'mv135-r313/fold-{k}/fold-{k}/shared-s84002.safetensors, trained strictly on self-supervised '
    'comparative two-paragraph relocations from the 24 Discovery docs (5 verbatim doc-held-out folds) '
    'and evaluated zero-shot on the exact 724 perturbed + 724 clean pinned Public OOD-01 top-4 '
    'candidates (40 docs), zero LLM calls, locked private test_half (29 docs) and MV-33 (7 docs) '
    'completely untouched. No person judged a sentence, NOT a G-05 pass, unwired by design, and '
    'changes no flag, gate, or default. Binding terminal pivot rule (D-186): upon MV-152 audit under '
    'any verdict, close synthetic placement iteration and proceed to MV-153 + G-05 Gate-Readiness Brief.'
)

VERDICT_RULES = {
    'comp_xenc_operational_verdict': {
        'comp_xenc_clears_g05_bar': (
            'any primary arm (comp_xenc_top4_argmax_tau_oof or comp_xenc_mv148_hybrid_top4_argmax_tau_oof) '
            'on Public OOD-01 at Discovery-frozen tau_oof clears P_op >= 0.70 AND R_exact >= 0.50 '
            'AND FF_clean_per_doc <= 1.0'
        ),
        'comp_xenc_fast_replaces_or_beats_mv149': (
            'not comp_xenc_clears_g05_bar AND any primary arm achieves P_op >= 0.70 AND '
            'FF_clean_per_doc <= 1.0 AND ensemble_5fold_sum_ms_per_doc < 5000.0 AND '
            '((R_exact >= 0.30 AND paired delta_R_exact vs MV-149 CI lo >= -0.03) OR '
            '(R_exact >= 0.35 AND paired delta_R_exact vs MV-149 CI lo > 0.0))'
        ),
        'comp_xenc_insufficient_close_synthetic_placement': 'otherwise',
    },
}


class At(NamedTuple):
    """All pinned input and output paths for MV-152. Only ``out`` is ever written."""
    out: Path
    model_dir: Path
    mv135_dir: Path
    mv84_sections: Path
    table_discovery: Path
    mv92_vectors: Path
    ood_sections: Path
    table_public: Path
    mv141_predictions: Path
    mv141_score_meta: Path
    ood_bge_vectors: Path
    mv146_freeze: Path
    mv148_freeze: Path
    mv148_results: Path
    mv149_freeze: Path
    mv149_results: Path
    mv149_qwen_reads: Path
    mv40_freeze: Path
    mv33_freeze: Path
    expected_sha256: dict[str, str] | None = DEFAULT_EXPECTED_SHA256


PRODUCTION = At(
    out=mv122.MOVES / 'mv152-r313',
    model_dir=MODEL_DIR,
    mv135_dir=mv122.MOVES / 'mv135-r313',
    mv84_sections=mv122.MOVES / 'mv84-r313' / 'sections_compat.jsonl',
    table_discovery=mv122.MOVES / 'mv134-r313' / 'table-discovery.jsonl',
    mv92_vectors=mv122.MOVES / 'mv92-r313' / 'vectors.npz',
    ood_sections=Path('/work/embed-write/output/public-ood-eval/sections.jsonl'),
    table_public=mv122.MOVES / 'mv134-r313' / 'table-public.jsonl',
    mv141_predictions=mv122.MOVES / 'mv141-r313' / 'predictions.npz',
    mv141_score_meta=mv122.MOVES / 'mv141-r313' / 'score_meta.json',
    ood_bge_vectors=Path('/work/embed-write/output/public-ood-rd04/ood_bge_vectors.npz'),
    mv146_freeze=mv122.MOVES / 'mv146-r313' / 'freeze.json',
    mv148_freeze=mv122.MOVES / 'mv148-r313' / 'freeze.json',
    mv148_results=mv122.MOVES / 'mv148-r313' / 'results.json',
    mv149_freeze=mv122.MOVES / 'mv149-r313' / 'freeze.json',
    mv149_results=mv122.MOVES / 'mv149-r313' / 'results.json',
    mv149_qwen_reads=mv122.MOVES / 'mv149-r313' / 'qwen_reads.jsonl',
    mv40_freeze=mv122.MOVES / 'mv40-r313' / 'freeze.json',
    mv33_freeze=mv122.MOVES / 'mv33-r313' / 'freeze.json',
)


def _refuse(msg: str) -> SystemExit:
    return SystemExit(f'refused: {msg}')


def _is_finite_num(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _norm_ws(text: str) -> str:
    return ' '.join(str(text).split())


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    arr = np.asarray(x, dtype=np.float64)
    clipped = np.clip(arr, -60.0, 60.0)
    res = 1.0 / (1.0 + np.exp(-clipped))
    if np.ndim(x) == 0:
        return float(res)
    return res


# --- Comparative input formatting, q* selection, and D-161 backbone key mapping ---------------------------------

def select_best_alt_paragraph(
    u_s: np.ndarray,
    para_embeddings_by_pid: dict[int, list[np.ndarray]],
    own_pid: int,
) -> int:
    """Select best alternative paragraph ``q* = argmax_{q != own} cos(u_s, mu_q)``.

    Uses LOO document-centered BGE-M3 embeddings (``q != own`` excludes ``s`` automatically).
    Deterministic tie-break by lowest paragraph index; single-paragraph sections refused.
    """
    cand_pids = sorted(
        q for q, embs in para_embeddings_by_pid.items()
        if int(q) != int(own_pid) and len(embs) > 0
    )
    if not cand_pids:
        raise _refuse(f'no non-empty alternative paragraph for own_pid={own_pid}')

    u_vec = np.asarray(u_s, dtype=np.float64)
    best_q: int | None = None
    best_sim = -float('inf')
    for q in cand_pids:
        mu_q = np.mean(np.asarray(para_embeddings_by_pid[q], dtype=np.float64), axis=0)
        sim = float(mv143._cosine_sim(u_vec, mu_q))
        if best_q is None or sim > best_sim:
            best_q = int(q)
            best_sim = sim
    if best_q is None:
        raise _refuse('failed to select alternative paragraph')
    return best_q


def format_comparative_input(
    candidate_sentence: str,
    own_paragraph: list[str],
    candidate_pos: int,
    alt_paragraph: list[str],
) -> str:
    """Deterministically format comparative two-paragraph input for MV-152:
    ``[TARGET] <s> [/TARGET] [OWN] <P_own with s replaced by [SLOT]> [/OWN] [ALT] <P_{q*}> [/ALT]``.
    """
    if not isinstance(own_paragraph, list) or not own_paragraph:
        raise _refuse('own_paragraph must be a non-empty list of sentences')
    if not isinstance(alt_paragraph, list) or not alt_paragraph:
        raise _refuse('alt_paragraph must be a non-empty list of sentences')
    if not (0 <= int(candidate_pos) < len(own_paragraph)):
        raise _refuse(f'candidate_pos {candidate_pos} out of range for own_paragraph len {len(own_paragraph)}')
    cand = _norm_ws(candidate_sentence)
    own_parts = [
        '[SLOT]' if idx == int(candidate_pos) else _norm_ws(sent)
        for idx, sent in enumerate(own_paragraph)
    ]
    alt_parts = [_norm_ws(sent) for sent in alt_paragraph]
    return (
        f'[TARGET] {cand} [/TARGET] '
        f'[OWN] {" ".join(own_parts)} [/OWN] '
        f'[ALT] {" ".join(alt_parts)} [/ALT]'
    )


def extract_d161_backbone_state_dict(
    raw_state: dict[str, Any],
    expected_backbone_keys: set[str] | list[str] | tuple[str, ...],
) -> tuple[dict[str, Any], list[str]]:
    """Extract ``encoder.*`` backbone weights from a D-161 ``shared-s84002.safetensors`` state dict,
    stripping the ``encoder.`` prefix and ignoring ONLY ``heads.*`` keys (fail-closed on any
    missing, unexpected, or unknown key so zero weights are silently dropped).
    """
    expected = set(expected_backbone_keys)
    enc_state: dict[str, Any] = {}
    ignored_head_keys: list[str] = []
    for name, tensor in raw_state.items():
        if name.startswith('encoder.'):
            enc_state[name[len('encoder.'):]] = tensor
        elif name.startswith('heads.'):
            ignored_head_keys.append(name)
        else:
            raise _refuse(f'unexpected non-encoder/non-head key in D-161 checkpoint: {name}')

    missing = sorted(expected - set(enc_state))
    if missing:
        raise _refuse(
            f'D-161 checkpoint missing {len(missing)} backbone keys (first 5: {missing[:5]})'
        )
    unexpected = sorted(set(enc_state) - expected)
    if unexpected:
        raise _refuse(
            f'D-161 checkpoint has {len(unexpected)} unexpected backbone keys (first 5: {unexpected[:5]})'
        )
    return enc_state, sorted(ignored_head_keys)


# --- Dynamic multi-epoch hard-negative pair generation & BCE + margin loss --------------------------------------

def _bge_margins_for_view(para_embs: list[list[np.ndarray]]) -> list[tuple[int, int, float, int]]:
    """Compute ``(p_idx, s_pos, bge_margin, q_star)`` for every sentence in a multi-paragraph view."""
    para_map = {p_i: embs for p_i, embs in enumerate(para_embs) if embs}
    if len(para_map) < 2:
        raise _refuse('view must have at least 2 non-empty paragraphs')
    sums = {p_i: np.sum(np.asarray(embs, dtype=np.float64), axis=0) for p_i, embs in para_map.items()}
    lens = {p_i: len(embs) for p_i, embs in para_map.items()}

    out: list[tuple[int, int, float, int]] = []
    for p_i in sorted(para_map):
        plen = lens[p_i]
        for s_pos, u_s in enumerate(para_map[p_i]):
            u_vec = np.asarray(u_s, dtype=np.float64)
            if plen >= 2:
                own_sim = float(mv143._cosine_sim(u_vec, (sums[p_i] - u_vec) / float(plen - 1)))
            else:
                own_sim = 0.0
            q_star = select_best_alt_paragraph(u_vec, para_map, own_pid=p_i)
            alt_sim = float(mv143._cosine_sim(u_vec, sums[q_star] / float(lens[q_star])))
            out.append((p_i, s_pos, alt_sim - own_sim, q_star))
    return out


def generate_epoch_training_views(
    sections: list[dict],
    *,
    val_fold: int,
    epoch: int,
    seed: int = PAIR_GEN_SEED_BASE,
    perturbed_views_per_section: int = PERTURBED_VIEWS_PER_SEC_PER_EPOCH,
    clean_views_per_section: int = CLEAN_VIEWS_PER_SEC_PER_EPOCH,
) -> list[dict]:
    """Deterministically generate dynamic multi-epoch comparative training views strictly from ``fold != val_fold``.

    Per multi-paragraph training section per epoch:
      - ``perturbed_views_per_section`` (4) perturbed views: planted intruder ``(s*, P_dest, P_{q*})``
        as ``label=1`` + top-3 same-section hard negatives by LOO doc-centered BGE-M3 margin as ``label=0``.
      - ``clean_views_per_section`` (1) clean unperturbed view: top-4 same-section hard negatives as ``label=0``.
    Zero validation docs and zero Public OOD-01 text ever enter training.
    """
    if not (0 <= int(val_fold) < N_FOLDS):
        raise _refuse(f'val_fold must be in 0..{N_FOLDS - 1}, got {val_fold}')

    train_secs = sorted(
        (s for s in sections if int(s['fold']) != int(val_fold) and len(s['paragraphs']) >= 2),
        key=lambda s: (str(s['doc']), str(s['section'])),
    )
    if not train_secs:
        raise _refuse(f'no multi-paragraph training sections for val_fold={val_fold}')

    rng = np.random.default_rng(int(seed) + 100 * int(val_fold) + int(epoch))
    views: list[dict] = []
    view_counter = 0

    for sec in train_secs:
        doc = str(sec['doc'])
        sec_id = str(sec['section'])
        fold = int(sec['fold'])
        paras: list[list[str]] = [list(p) for p in sec['paragraphs']]
        embs: list[list[np.ndarray]] = [
            [np.asarray(v, dtype=np.float64) for v in pe] for pe in sec['embeddings']
        ]
        n_paras = len(paras)
        if n_paras < 2 or any(len(p) == 0 for p in paras):
            continue

        # 4 perturbed views per section per epoch
        for _v in range(int(perturbed_views_per_section)):
            # Pick a source paragraph with >= 2 sentences if available so p_src stays non-empty; else any
            eligible_src = [pi for pi in range(n_paras) if len(paras[pi]) >= 2]
            if not eligible_src:
                eligible_src = list(range(n_paras))
            p_src = eligible_src[int(rng.integers(0, len(eligible_src)))]
            src_pos = int(rng.integers(0, len(paras[p_src])))
            dest_cands = [pi for pi in range(n_paras) if pi != p_src]
            p_dest = dest_cands[int(rng.integers(0, len(dest_cands)))]
            insert_slot = int(rng.integers(0, len(paras[p_dest]) + 1))

            pert_paras = [list(p) for p in paras]
            pert_embs = [list(pe) for pe in embs]
            moved_s = pert_paras[p_src].pop(src_pos)
            moved_e = pert_embs[p_src].pop(src_pos)
            pert_paras[p_dest].insert(insert_slot, moved_s)
            pert_embs[p_dest].insert(insert_slot, moved_e)

            # Skip degenerate view if popping emptied p_src leaving < 2 non-empty paragraphs
            if sum(1 for p in pert_paras if len(p) > 0) < 2:
                continue

            margins = _bge_margins_for_view(pert_embs)
            pos_entry = None
            neg_entries: list[tuple[int, int, float, int]] = []
            for entry in margins:
                if entry[0] == p_dest and entry[1] == insert_slot:
                    pos_entry = entry
                else:
                    neg_entries.append(entry)
            if pos_entry is None or not neg_entries:
                continue

            neg_entries.sort(key=lambda e: (-e[2], e[0], e[1]))
            chosen_negs = neg_entries[:HARD_NEGS_PER_PERTURBED_VIEW]
            # Pad deterministically only if a tiny synthetic section has < 3 negatives
            while len(chosen_negs) < HARD_NEGS_PER_PERTURBED_VIEW:
                chosen_negs.append(neg_entries[len(chosen_negs) % len(neg_entries)])

            examples = [{
                'label': 1,
                'text': format_comparative_input(
                    pert_paras[pos_entry[0]][pos_entry[1]],
                    pert_paras[pos_entry[0]],
                    pos_entry[1],
                    pert_paras[pos_entry[3]],
                ),
            }]
            for np_i, ns_pos, _m, nq_star in chosen_negs:
                examples.append({
                    'label': 0,
                    'text': format_comparative_input(
                        pert_paras[np_i][ns_pos],
                        pert_paras[np_i],
                        ns_pos,
                        pert_paras[nq_star],
                    ),
                })

            views.append({
                'view_id': view_counter,
                'doc': doc,
                'section': sec_id,
                'fold': fold,
                'is_perturbed': True,
                'examples': examples,
            })
            view_counter += 1

        # 1 clean unperturbed view per section per epoch
        clean_margins = _bge_margins_for_view(embs)
        clean_margins.sort(key=lambda e: (-e[2], e[0], e[1]))
        for _cv in range(int(clean_views_per_section)):
            chosen_clean = clean_margins[:HARD_NEGS_PER_CLEAN_VIEW]
            while len(chosen_clean) < HARD_NEGS_PER_CLEAN_VIEW:
                chosen_clean.append(clean_margins[len(chosen_clean) % len(clean_margins)])
            examples = [
                {
                    'label': 0,
                    'text': format_comparative_input(
                        paras[cp_i][cs_pos],
                        paras[cp_i],
                        cs_pos,
                        paras[cq_star],
                    ),
                }
                for cp_i, cs_pos, _m, cq_star in chosen_clean
            ]
            views.append({
                'view_id': view_counter,
                'doc': doc,
                'section': sec_id,
                'fold': fold,
                'is_perturbed': False,
                'examples': examples,
            })
            view_counter += 1

    return views


def compute_bce_and_margin_loss_numpy(
    logits: np.ndarray,
    labels: np.ndarray,
    group_ids: np.ndarray,
    *,
    margin: float = MARGIN_VALUE,
    margin_weight: float = MARGIN_WEIGHT,
) -> tuple[float, float, float]:
    """Reference numpy implementation of ``BCEWithLogitsLoss + margin_weight * mean(max(0, margin - (logit_pos - logit_neg)))``.

    Matches the PyTorch training loss bit-for-bit up to floating-point tolerance.
    """
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    g = np.asarray(group_ids, dtype=np.int64)
    if z.shape != y.shape or z.shape != g.shape or z.ndim != 1 or z.size == 0:
        raise _refuse('logits, labels, and group_ids must be non-empty 1-D arrays of equal length')

    # Numerically stable BCE with logits: max(z, 0) - z*y + log(1 + exp(-|z|))
    bce_vec = np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))
    bce_loss = float(np.mean(bce_vec))

    pair_terms: list[float] = []
    for gid in np.unique(g):
        mask = g == gid
        pos_z = z[mask & (y >= 0.5)]
        neg_z = z[mask & (y < 0.5)]
        if pos_z.size == 0 or neg_z.size == 0:
            continue
        for pz in pos_z:
            for nz in neg_z:
                pair_terms.append(float(max(0.0, float(margin) - (float(pz) - float(nz)))))
    margin_loss = float(np.mean(pair_terms)) if pair_terms else 0.0
    total = bce_loss + float(margin_weight) * margin_loss
    return float(total), float(bce_loss), float(margin_loss)


# --- Pinned paths, code closure, isolation, and Step 1 blind freeze ---------------------------------------------

def _pinned_paths(at: At) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for fname in MODERNBERT_LARGE_FILES:
        out[f'modernbert_large/{fname}'] = Path(at.model_dir) / fname
    for k in range(N_FOLDS):
        out[f'mv135/fold-{k}/shared-s{D161_INIT_SEED}.safetensors'] = (
            Path(at.mv135_dir) / f'fold-{k}' / f'fold-{k}' / f'shared-s{D161_INIT_SEED}.safetensors'
        )
    out.update({
        'mv84/sections_compat.jsonl': Path(at.mv84_sections),
        'mv134/table-discovery.jsonl': Path(at.table_discovery),
        'mv92/vectors.npz': Path(at.mv92_vectors),
        'ood01/sections.jsonl': Path(at.ood_sections),
        'mv134/table-public.jsonl': Path(at.table_public),
        'mv141/predictions.npz': Path(at.mv141_predictions),
        'mv141/score_meta.json': Path(at.mv141_score_meta),
        'ood_rd04/ood_bge_vectors.npz': Path(at.ood_bge_vectors),
        'mv146/freeze.json': Path(at.mv146_freeze),
        'mv148/freeze.json': Path(at.mv148_freeze),
        'mv148/results.json': Path(at.mv148_results),
        'mv149/freeze.json': Path(at.mv149_freeze),
        'mv149/results.json': Path(at.mv149_results),
        'mv149/qwen_reads.jsonl': Path(at.mv149_qwen_reads),
        'mv40/freeze.json': Path(at.mv40_freeze),
        'mv33/freeze.json': Path(at.mv33_freeze),
    })
    return out


def _code_hashes() -> dict[str, str]:
    modules = (
        Path(__file__),
        Path(mv151.__file__),
        Path(mv149.__file__),
        Path(mv148.__file__),
        Path(mv147.__file__),
        Path(mv146.__file__),
        Path(mv145.__file__),
        Path(mv143.__file__),
        Path(d173.__file__),
        Path(g05.__file__),
        Path(mm.__file__),
        Path(mv112.__file__),
        Path(mv99.__file__),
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


def _read_table_sentence_keys_structural(path: Path, label: str) -> set[tuple[str, str, int]]:
    """Read ONLY ``(doc, section, sentence)`` keys from a table JSONL (zero text/label/vector reads)."""
    keys: set[tuple[str, str, int]] = set()
    with Path(path).open('r', encoding='utf-8') as fh:
        for lineno, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            obj = json.loads(raw)
            if 'doc' not in obj or 'section' not in obj or 'sentence' not in obj:
                raise _refuse(f'{label}:{lineno} missing doc/section/sentence')
            keys.add((str(obj['doc']), str(obj['section']), int(obj['sentence'])))
    return keys


def _filter_discovery_section_para_lens(
    doc: str,
    sec: str,
    raw_para_lens: list[int],
    table_keys: set[tuple[str, str, int]],
) -> list[int] | None:
    """Return filtered non-empty paragraph lengths for a multi-paragraph Discovery section, or ``None``.

    Shared structural eligibility rule between Step 1 ``_verify_inputs_blind`` and Step 2
    ``_load_discovery_sections_with_bge``: tracks the raw 0-based sentence cursor across
    ``raw_para_lens``, keeps only sentences present in ``table_keys``, drops any paragraph that
    becomes empty after filtering, and keeps only sections with at least 2 non-empty paragraphs.
    """
    if len(raw_para_lens) < 2 or any(plen == 0 for plen in raw_para_lens):
        return None
    filtered_lens: list[int] = []
    cursor = 0
    for plen in raw_para_lens:
        kept = 0
        for _ in range(plen):
            if (doc, sec, cursor) in table_keys:
                kept += 1
            cursor += 1
        if kept > 0:
            filtered_lens.append(kept)
    if len(filtered_lens) < 2:
        return None
    return filtered_lens


def _verify_inputs_blind(at: At) -> dict:
    """Strict Step 1 blind verification: raw-byte SHA-256 digests, isolation, and structural counts ONLY.

    NEVER loads ModernBERT-large or mv135 weights, NEVER runs GPU fits, NEVER reads test_half/MV-33
    text, and NEVER inspects real-data scores, labels, or planted-label overlaps.
    """
    paths = _pinned_paths(at)
    upstream_sha256: dict[str, str] = {}
    for key, p in sorted(paths.items()):
        if not p.is_file():
            raise _refuse(f'pinned input {key} is missing: {p}')
        digest = mtm._sha256_file(p)
        upstream_sha256[key] = digest
        if at.expected_sha256 is not None and key in at.expected_sha256:
            want = at.expected_sha256[key]
            if digest != want:
                raise _refuse(f'pinned input {key} sha256 {digest} != expected {want}')

    # Structural Discovery metadata (paragraph lengths + doc->fold + sentence keys ONLY; ZERO text, ZERO labels)
    disc_sec_lens, disc_sec_order = sd._read_structural_sections(at.mv84_sections, 'mv84/sections_compat.jsonl')
    disc_fold_of_doc = mv151._read_discovery_folds_structural(at.table_discovery)
    disc_table_keys = _read_table_sentence_keys_structural(at.table_discovery, 'mv134/table-discovery.jsonl')
    disc_sec_docs = {d for d, _ in disc_sec_lens}
    disc_table_docs = set(disc_fold_of_doc.keys())
    if disc_sec_docs != disc_table_docs:
        raise _refuse(
            f'Discovery doc mismatch between sections_compat ({len(disc_sec_docs)}) and table-discovery ({len(disc_table_docs)})'
        )
    if set(disc_fold_of_doc.values()) != set(range(N_FOLDS)):
        raise _refuse(f'Discovery folds incomplete: {sorted(set(disc_fold_of_doc.values()))}')
    for d, s, si in disc_table_keys:
        para_lens = disc_sec_lens.get((d, s))
        if para_lens is None or not (0 <= si < sum(para_lens)):
            raise _refuse(f'table-discovery sentence index out of bounds: {(d, s, si)}')

    # Structural Public OOD-01 metadata (paragraph lengths + doc IDs + sentence keys ONLY)
    pub_sec_lens, _ = sd._read_structural_sections(at.ood_sections, 'ood01/sections.jsonl')
    pub_sec_docs = {d for d, _ in pub_sec_lens}
    pub_table_docs = mv151._read_public_table_docs_structural(at.table_public)
    pub_table_keys = _read_table_sentence_keys_structural(at.table_public, 'mv134/table-public.jsonl')
    if pub_sec_docs != pub_table_docs:
        raise _refuse(
            f'Public OOD-01 doc mismatch between sections.jsonl ({len(pub_sec_docs)}) and table-public ({len(pub_table_docs)})'
        )
    for d, s, si in pub_table_keys:
        para_lens = pub_sec_lens.get((d, s))
        if para_lens is None or not (0 <= si < sum(para_lens)):
            raise _refuse(f'table-public sentence index out of bounds: {(d, s, si)}')

    # Strict isolation against locked test_half (29), discovery (24/33), and MV-33 (7)
    mv40_frz = mtm._load_json(at.mv40_freeze, 'mv40/freeze.json')
    mv33_frz = mtm._load_json(at.mv33_freeze, 'mv33/freeze.json')
    test_order = (mv40_frz.get('test') or {}).get('order') or []
    test_half_docs = {str(s['section'][0]) for s in test_order}
    disc33_order = (mv40_frz.get('discovery') or {}).get('order') or []
    disc33_docs = {str(s['section'][0]) for s in disc33_order}
    mv33_docs = {str(s['key'][0]) for s in (mv33_frz.get('sections') or [])}
    if not test_half_docs or not mv33_docs:
        raise _refuse('mv40/freeze.json test.order or mv33/freeze.json sections list is empty')

    overlaps = {
        'discovery_vs_public_overlap': len(disc_table_docs & pub_sec_docs),
        'discovery_vs_test_half_overlap': len(disc_table_docs & test_half_docs),
        'discovery_vs_mv33_overlap': len(disc_table_docs & mv33_docs),
        'public_vs_test_half_overlap': len(pub_sec_docs & test_half_docs),
        'public_vs_discovery33_overlap': len(pub_sec_docs & disc33_docs),
        'public_vs_mv33_overlap': len(pub_sec_docs & mv33_docs),
    }
    for name, cnt in overlaps.items():
        if cnt != 0:
            raise _refuse(f'isolation violation: {name} = {cnt}')

    isolation = {
        'discovery_docs': len(disc_table_docs),
        'discovery_superset_docs_mv40': len(disc33_docs),
        'public_ood_docs': len(pub_sec_docs),
        'test_half_docs': len(test_half_docs),
        'mv33_docs': len(mv33_docs),
        **overlaps,
    }

    # Verify structural identity of pinned MV-146 / MV-148 / MV-149 files (ZERO score/label/ceiling reads)
    mv146_frz = mtm._load_json(at.mv146_freeze, 'mv146/freeze.json')
    if mv146_frz.get('row') != 'MV-146':
        raise _refuse('mv146/freeze.json row mismatch')
    mv146_pert = [it for it in (mv146_frz.get('main_items') or []) if it.get('kind') == 'perturbed']
    mv146_clean = [it for it in (mv146_frz.get('main_items') or []) if it.get('kind') == 'clean']
    if not mv146_pert or len(mv146_pert) != len(mv146_clean):
        raise _refuse('mv146/freeze.json perturbed/clean section count mismatch')
    slot_counts: Counter[str] = Counter()
    mv146_docs: set[str] = set()
    for it in mv146_pert:
        b = str(it['slot_bucket'])
        if b not in SLOT_BUCKETS:
            raise _refuse(f'mv146/freeze.json invalid slot_bucket {b!r}')
        slot_counts[b] += 1
        mv146_docs.add(str(it['doc']))
    if mv146_docs - pub_sec_docs:
        raise _refuse('mv146/freeze.json references doc(s) outside Public OOD-01')

    mv148_frz = mtm._load_json(at.mv148_freeze, 'mv148/freeze.json')
    if mv148_frz.get('row') != 'MV-148' or mv148_frz.get('gate') != mv148.GATE:
        raise _refuse('mv148/freeze.json row/gate mismatch')
    mv148_res = mtm._load_json(at.mv148_results, 'mv148/results.json')
    if mv148_res.get('row') != 'MV-148' or mv148_res.get('gate') != mv148.GATE:
        raise _refuse('mv148/results.json row/gate mismatch')

    mv149_frz = mtm._load_json(at.mv149_freeze, 'mv149/freeze.json')
    if mv149_frz.get('row') != 'MV-149' or mv149_frz.get('gate') != mv149.GATE:
        raise _refuse('mv149/freeze.json row/gate mismatch')
    mv149_res = mtm._load_json(at.mv149_results, 'mv149/results.json')
    if mv149_res.get('row') != 'MV-149' or mv149_res.get('gate') != mv149.GATE:
        raise _refuse('mv149/results.json row/gate mismatch')

    m149_main = mv149_frz.get('main_items') or []
    m149_pert_secs: set[str] = set()
    m149_clean_secs: set[str] = set()
    m149_pert_cands = 0
    m149_clean_cands = 0
    for it in m149_main:
        if it.get('source') not in PUBLIC_SOURCES:
            raise _refuse(f'non-public source in mv149/freeze.json: {it.get("source")!r}')
        if it.get('is_perturbed'):
            m149_pert_secs.add(str(it['section_item_id']))
            m149_pert_cands += 1
        else:
            m149_clean_secs.add(str(it['section_item_id']))
            m149_clean_cands += 1
    if len(m149_pert_secs) != len(mv146_pert) or len(m149_clean_secs) != len(mv146_clean):
        raise _refuse(
            f'mv149/freeze.json section counts ({len(m149_pert_secs)}/{len(m149_clean_secs)}) '
            f'!= mv146/freeze.json ({len(mv146_pert)}/{len(mv146_clean)})'
        )

    # Structural verification: every pinned mv149/freeze.json top-4 candidate resolves to a valid
    # (doc, section, orig_si) in table-public.jsonl with at least one alternative BGE-vector paragraph
    grouped_149_blind: dict[tuple[str, str, bool], list[dict]] = {}
    for it in m149_main:
        gk = (str(it['doc_id']), str(it['section']), bool(it['is_perturbed']))
        grouped_149_blind.setdefault(gk, []).append(it)
    m149_aligned = 0
    for it in mv146_pert:
        doc = str(it['doc'])
        sec_id = str(it['section'])
        para_lens = pub_sec_lens.get((doc, sec_id))
        if para_lens is None:
            raise _refuse(f'mv146/freeze.json section missing from ood01/sections.jsonl: {(doc, sec_id)}')
        dummy_paras = [[''] * plen for plen in para_lens]
        reloc_args = (
            int(it['orig_p_src']),
            int(it['src_local_idx']),
            int(it['orig_p_dest']),
            int(it['insert_slot']),
        )
        for is_p, reloc in ((False, None), (True, reloc_args)):
            disp_paras, orig_to_disp = mv147._display_index_map(dummy_paras, relocation=reloc)
            disp_to_orig = {int(v['display_sent_idx']): int(k) for k, v in orig_to_disp.items()}
            sid_loc: dict[str, tuple[int, int, int]] = {}
            para_vec_counts: dict[int, int] = {}
            d_idx = 0
            for p_idx, p_list in enumerate(disp_paras):
                cnt = 0
                for s_pos in range(len(p_list)):
                    orig_si = disp_to_orig[d_idx]
                    sid_loc[f'S{d_idx + 1}'] = (p_idx, s_pos, orig_si)
                    if (doc, sec_id, orig_si) in pub_table_keys:
                        cnt += 1
                    d_idx += 1
                if cnt > 0:
                    para_vec_counts[p_idx] = cnt
            cands_149 = grouped_149_blind.get((doc, sec_id, is_p)) or []
            if not cands_149:
                raise _refuse(f'mv149/freeze.json missing candidates for {(doc, sec_id, is_p)}')
            for c_it in cands_149:
                disp_sid = str(c_it['candidate_display_sid'])
                if disp_sid not in sid_loc:
                    raise _refuse(
                        f'mv149/freeze.json candidate {disp_sid} out of range for {(doc, sec_id, is_p)}'
                    )
                p_idx, _s_pos, orig_si = sid_loc[disp_sid]
                if (doc, sec_id, orig_si) not in pub_table_keys:
                    raise _refuse(
                        f'mv149/freeze.json candidate {(doc, sec_id, orig_si)} ({disp_sid}) '
                        f'missing from table-public.jsonl'
                    )
                if not any(q != p_idx for q in para_vec_counts):
                    raise _refuse(
                        f'mv149/freeze.json candidate {(doc, sec_id, orig_si)} ({disp_sid}) '
                        f'has no alternative paragraph with BGE vectors'
                    )
                m149_aligned += 1

    # Exact deterministic Discovery fold & dynamic multi-epoch view counts using the exact same
    # filtered eligibility rule as _load_discovery_sections_with_bge (paragraph lengths + table keys ONLY)
    disc_multi_secs: list[tuple[tuple[str, str], list[int]]] = []
    for key in disc_sec_order:
        filtered_lens = _filter_discovery_section_para_lens(
            key[0], key[1], disc_sec_lens[key], disc_table_keys,
        )
        if filtered_lens is not None:
            disc_multi_secs.append((key, filtered_lens))
    fold_summary: dict[str, dict[str, int]] = {}
    for f in range(N_FOLDS):
        val_docs = {d for d, df in disc_fold_of_doc.items() if df == f}
        tr_docs = {d for d, df in disc_fold_of_doc.items() if df != f}
        tr_secs = [lens for (d, _), lens in disc_multi_secs if d in tr_docs]
        va_secs = [lens for (d, _), lens in disc_multi_secs if d in val_docs]
        pert_views_ep = len(tr_secs) * PERTURBED_VIEWS_PER_SEC_PER_EPOCH
        clean_views_ep = len(tr_secs) * CLEAN_VIEWS_PER_SEC_PER_EPOCH
        ex_per_ep = pert_views_ep * (1 + HARD_NEGS_PER_PERTURBED_VIEW) + clean_views_ep * HARD_NEGS_PER_CLEAN_VIEW
        fold_summary[str(f)] = {
            'train_docs': len(tr_docs),
            'val_docs': len(val_docs),
            'train_multi_para_sections': len(tr_secs),
            'val_multi_para_sections': len(va_secs),
            'train_perturbed_views_per_epoch': pert_views_ep,
            'train_clean_views_per_epoch': clean_views_ep,
            'train_examples_per_epoch': ex_per_ep,
            'train_examples_total_4epochs': ex_per_ep * EPOCHS,
        }

    counts = {
        'discovery_docs': len(disc_table_docs),
        'discovery_folds': N_FOLDS,
        'discovery_total_sections': len(disc_sec_lens),
        'discovery_multi_para_sections': len(disc_multi_secs),
        'discovery_folds_detail': fold_summary,
        'public_ood_docs': len(pub_sec_docs),
        'public_ood_docs_with_eval_sections': len(mv146_docs),
        'public_ood_perturbed_sections': len(mv146_pert),
        'public_ood_clean_sections': len(mv146_clean),
        'public_ood_mv148_top4_perturbed_candidates': m149_pert_cands,
        'public_ood_mv148_top4_clean_candidates': m149_clean_cands,
        'public_ood_mv149_top4_candidates_aligned': m149_aligned,
        'discovery_table_oob': 0,
        'public_table_oob': 0,
        'public_ood_slot_buckets': {b: int(slot_counts.get(b, 0)) for b in SLOT_BUCKETS},
    }

    return {
        'upstream_sha256': upstream_sha256,
        'isolation': isolation,
        'counts': counts,
    }


def _step2_commands(out: Path) -> dict[str, str]:
    return {
        'verify_freeze': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-152 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
            'PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO '
            'LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze --out {out}'
        ),
        'train_folds_0_1_2': (
            '/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:4 -e 45m -n "embed-write MV-152 Step 2 folds 0-2" -- '
            'bash -c \'set -euo pipefail; '
            'export PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 '
            'PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO '
            'LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none; '
            f'for f in 0 1 2; do {TRAIN_PYTHON} -m experiments.{GATE} train-fold --out {out} --fold "$f"; done\''
        ),
        'train_folds_3_4': (
            '/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:4 -e 35m -n "embed-write MV-152 Step 2 folds 3-4" -- '
            'bash -c \'set -euo pipefail; '
            'export PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 '
            'PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO '
            'LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none; '
            f'for f in 3 4; do {TRAIN_PYTHON} -m experiments.{GATE} train-fold --out {out} --fold "$f"; done\''
        ),
        'score': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-152 Step 2 score" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
            'PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO '
            'LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} score --out {out}'
        ),
        'verify_freeze_step2': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-152 verify-freeze step2" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
            'PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO '
            'LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze --allow-step2 --out {out}'
        ),
    }


def _seeds_dict() -> dict[str, Any]:
    return {
        'train_fold_seeds': list(FOLD_SEEDS),
        'pair_gen_seed_base': PAIR_GEN_SEED_BASE,
        'discovery_eval_seed': DISCOVERY_EVAL_SEED,
        'd161_init_seed': D161_INIT_SEED,
        'boot_standalone': BOOT_SEED_STANDALONE,
        'boot_hybrid': BOOT_SEED_HYBRID,
        'boot_desc': BOOT_SEED_DESC,
    }


def _freeze_body(at: At) -> dict:
    verified = _verify_inputs_blind(at)
    return {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'version': VERSION,
        'provisional': True,
        'not_g05_pass': True,
        'disclaimer': DISCLAIMER,
        'step2_run': False,
        'gpu_fits_run': 0,
        'model_weights_loaded': False,
        'llm_calls_made': 0,
        'cloud_spend_usd': 0.0,
        'model_dir': str(at.model_dir),
        'model_files': list(MODERNBERT_LARGE_FILES),
        'd161_init_dir': str(at.mv135_dir),
        'd161_init_seed': D161_INIT_SEED,
        'input_format': '[TARGET] <s> [/TARGET] [OWN] <P_own with s replaced by [SLOT]> [/OWN] [ALT] <P_{q*}> [/ALT]',
        'hyperparameters': {
            'num_labels': 1,
            'loss': 'BCEWithLogitsLoss + 0.5 * pairwise_within_section_margin(margin=1.0)',
            'max_length': MAX_LENGTH,
            'precision': 'bf16',
            'attn_implementation': 'sdpa',
            'optimizer': 'AdamW',
            'encoder_lr': ENCODER_LR,
            'head_lr': HEAD_LR,
            'weight_decay': WEIGHT_DECAY,
            'warmup_ratio': WARMUP_RATIO,
            'epochs': EPOCHS,
            'batch_size': BATCH_SIZE,
            'views_per_batch': VIEWS_PER_BATCH,
            'grad_clip': GRAD_CLIP,
            'margin_value': MARGIN_VALUE,
            'margin_weight': MARGIN_WEIGHT,
            'perturbed_views_per_section_per_epoch': PERTURBED_VIEWS_PER_SEC_PER_EPOCH,
            'clean_views_per_section_per_epoch': CLEAN_VIEWS_PER_SEC_PER_EPOCH,
            'hard_negs_per_perturbed_view': HARD_NEGS_PER_PERTURBED_VIEW,
            'hard_negs_per_clean_view': HARD_NEGS_PER_CLEAN_VIEW,
            'hybrid_c_grid': list(C_GRID),
            'hybrid_features': list(HYBRID_FEATURE_NAMES),
        },
        'n_folds': N_FOLDS,
        'top_k': TOP_K,
        'bootstrap_draws': BOOTSTRAP_DRAWS,
        'seeds': _seeds_dict(),
        'primary_arms': list(PRIMARY_ARMS),
        'operational_bars': {
            'g05_min_precision': G05_MIN_PRECISION,
            'g05_min_recall': G05_MIN_RECALL,
            'g05_max_ff_clean_per_doc': G05_MAX_FF_CLEAN_PER_DOC,
            'fast_replace_max_ms_per_doc': FAST_REPLACE_MAX_MS_PER_DOC,
            'fast_replace_min_recall_a': FAST_REPLACE_MIN_RECALL_A,
            'fast_replace_min_delta_ci_lo_a': FAST_REPLACE_MIN_DELTA_CI_LO_A,
            'fast_replace_min_recall_b': FAST_REPLACE_MIN_RECALL_B,
            'fast_replace_min_delta_ci_lo_b': FAST_REPLACE_MIN_DELTA_CI_LO_B,
        },
        'isolation': verified['isolation'],
        'counts': verified['counts'],
        'upstream_sha256': verified['upstream_sha256'],
        'code_sha256': _code_hashes(),
        'verdict_rules': VERDICT_RULES,
        'step2_commands': _step2_commands(Path(at.out)),
    }


def freeze(at: At = PRODUCTION) -> dict:
    """Execute MV-152 Step 1 blind freeze (pure CPU, ZERO weights loaded, ZERO GPU fits, 1 file only)."""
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
        'code_sha256': body['code_sha256'],
        'upstream_sha256': body['upstream_sha256'],
        'isolation': body['isolation'],
        'counts': body['counts'],
        'step2_run': False,
        'gpu_fits_run': 0,
        'model_weights_loaded': False,
        'llm_calls_made': 0,
        'cloud_spend_usd': 0.0,
    }


def verify_freeze(at: At = PRODUCTION, *, allow_step2: bool = False) -> dict:
    """Fail-closed verification of MV-152 Step 1 freeze (pure CPU, ZERO weights loaded, ZERO GPU fits)."""
    out = Path(at.out)
    frz_path = out / 'freeze.json'
    if not frz_path.is_file():
        raise _refuse('freeze.json is missing')
    entries = sorted(p.name for p in out.iterdir())
    allowed = STEP2_ALLOWED_TOP if allow_step2 else STEP1_FILES
    unexpected = sorted(set(entries) - allowed)
    if unexpected:
        raise _refuse(f'unexpected entry(ies) in {out}: {unexpected}')

    if allow_step2:
        allowed_fold_files = STEP2_ALLOWED_FOLD_FILES | STEP2_ALLOWED_FOLD_ATOMIC_PARTS
        for k in range(N_FOLDS):
            for dirname in (f'fold-{k}', f'fold-{k}.part'):
                fdir = out / dirname
                if fdir.exists():
                    try:
                        f_entries = sorted(p.name for p in fdir.iterdir())
                    except FileNotFoundError:
                        continue
                    except NotADirectoryError:
                        raise _refuse(f'{dirname} must be a directory') from None
                    bad = sorted(set(f_entries) - allowed_fold_files)
                    if bad:
                        raise _refuse(f'unexpected file(s) in {fdir}: {bad}')

    stored = mtm._load_json(frz_path, 'mv152/freeze.json')
    if stored.get('row') != ROW or stored.get('gate') != GATE:
        raise _refuse('freeze.json row/gate mismatch')
    if (
        stored.get('step2_run') is not False
        or stored.get('gpu_fits_run') != 0
        or stored.get('model_weights_loaded') is not False
        or stored.get('llm_calls_made') != 0
    ):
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
        'files': entries,
        'freeze_sha256': mtm._sha256_file(frz_path),
        'isolation': stored['isolation'],
        'counts': stored['counts'],
        'step2_run': False,
        'gpu_fits_run': 0,
        'model_weights_loaded': False,
        'llm_calls_made': 0,
    }


# --- Step 2 data builders (NEVER called in Step 1) --------------------------------------------------------------

def _load_discovery_sections_with_bge(at: At) -> list[dict]:
    """Load Discovery multi-paragraph sections with text, doc folds, and doc-centered BGE-M3 embeddings (Step 2 only)."""
    fold_of_doc = mv151._read_discovery_folds_structural(at.table_discovery)
    with np.load(at.mv92_vectors, allow_pickle=False) as npz92:
        raw_bge = np.asarray(npz92['bge_m3_indep'], dtype=np.float64)

    # Map (doc, section, sentence) -> row index in table-discovery.jsonl
    key_to_idx: dict[tuple[str, str, int], int] = {}
    doc_rows: dict[str, list[int]] = {}
    with Path(at.table_discovery).open('r', encoding='utf-8') as fh:
        row_i = 0
        for raw in fh:
            if not raw.strip():
                continue
            obj = json.loads(raw)
            d = str(obj['doc'])
            s = str(obj['section'])
            si = int(obj['sentence'])
            key_to_idx[(d, s, si)] = row_i
            doc_rows.setdefault(d, []).append(row_i)
            row_i += 1
    if row_i != raw_bge.shape[0]:
        raise _refuse(f'mv92/vectors.npz row count {raw_bge.shape[0]} != table-discovery {row_i}')

    doc_means = {d: np.mean(raw_bge[idxs], axis=0) for d, idxs in doc_rows.items()}
    centered = np.empty_like(raw_bge)
    for d, idxs in doc_rows.items():
        centered[idxs] = raw_bge[idxs] - doc_means[d]

    out: list[dict] = []
    with Path(at.mv84_sections).open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            obj = json.loads(raw)
            doc = str(obj['doc'])
            sec = str(obj['section'])
            raw_paras = [list(p['frame']) for p in obj['paragraphs']]
            if len(raw_paras) < 2 or any(len(p) == 0 for p in raw_paras):
                continue
            filtered_paras: list[list[str]] = []
            embs: list[list[np.ndarray]] = []
            cursor = 0
            for p_list in raw_paras:
                p_sents: list[str] = []
                p_embs: list[np.ndarray] = []
                for sent in p_list:
                    idx = key_to_idx.get((doc, sec, cursor))
                    if idx is not None:
                        p_sents.append(sent)
                        p_embs.append(centered[idx])
                    cursor += 1
                if p_sents:
                    filtered_paras.append(p_sents)
                    embs.append(p_embs)
            if len(filtered_paras) < 2:
                continue
            out.append({
                'doc': doc,
                'section': sec,
                'fold': int(fold_of_doc[doc]),
                'paragraphs': filtered_paras,
                'embeddings': embs,
            })
    out.sort(key=lambda s: (s['doc'], s['section']))
    return out


def _build_discovery_oof_top4_eval_sections(at: At) -> list[dict]:
    """Build Discovery paired perturbed + clean evaluation sections with OOF MV-148 top-4 shortlists
    and comparative ``[TARGET]/[OWN]/[ALT]`` formatted candidate texts (Step 2 only).
    """
    disc_recs, _ = mv145._load_all_records(mv145._to_mv144_at(mv145.PRODUCTION))
    disc_elig, _ = mv145._build_aligned_eligible(disc_recs)
    disc_pert = mv148.build_discovery_perturbed_sections(disc_elig, seed=DISCOVERY_EVAL_SEED)

    # Full Discovery section texts keyed by (doc, section)
    full_paras_by_key: dict[tuple[str, str], list[list[str]]] = {}
    with Path(at.mv84_sections).open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            obj = json.loads(raw)
            full_paras_by_key[(str(obj['doc']), str(obj['section']))] = [
                list(p['frame']) for p in obj['paragraphs']
            ]

    # Fit MV-148 10-feature fast_local_coherence_logistic strictly OOF across the 5 Discovery folds
    split_feat = mv148._extract_split_features(disc_pert)
    X_all = split_feat['X']
    y_all = split_feat['y']
    folds_all = split_feat['folds']
    docs_all = split_feat['docs']

    oof_fits: dict[int, dict] = {}
    for k in range(N_FOLDS):
        tr_mask = folds_all != k
        n_tr_docs = len({d for d, m in zip(docs_all, tr_mask, strict=True) if m})
        oof_fits[k] = mv145._fit_fast_logistic_on_train(
            X_all[tr_mask], y_all[tr_mask], folds_all[tr_mask], n_tr_docs,
        )

    eval_secs: list[dict] = []
    for psec in disc_pert:
        sec_idx = int(psec['sec_idx'])
        sec_key = psec['sec_key']
        doc, sec_id = str(sec_key[0]), str(sec_key[1])
        pert_paras_elig = psec['pert_paras']
        fold = int(next(r['fold'] for recs in pert_paras_elig.values() for r in recs))
        fit_k = oof_fits[fold]
        full_paras = full_paras_by_key[(doc, sec_id)]

        # Resolve flat sentence index (rec['sentence']) -> (p_idx, local_pos) and tagged paragraphs
        sent_to_para_pos: list[tuple[int, int]] = []
        full_paras_tagged: list[list[tuple[int, str]]] = []
        flat_cursor = 0
        for p_i, p_sents in enumerate(full_paras):
            tagged_p: list[tuple[int, str]] = []
            for local_j, s_str in enumerate(p_sents):
                sent_to_para_pos.append((p_i, local_j))
                tagged_p.append((flat_cursor, s_str))
                flat_cursor += 1
            full_paras_tagged.append(tagged_p)

        # 1. Clean section
        clean_paras_elig = disc_elig[sec_idx][1]
        clean_ordered: dict[int, list[dict]] = {}
        d_idx = 0
        for p_id in sorted(clean_paras_elig):
            new_l: list[dict] = []
            for r in clean_paras_elig[p_id]:
                new_l.append({
                    **r,
                    'display_sent_idx': d_idx,
                    'display_sid': f'S{d_idx + 1}',
                    'display_pid': f'P{p_id + 1}',
                    'is_intruder': 0,
                })
                d_idx += 1
            clean_ordered[p_id] = new_l
        clean_top4 = mv149.select_top4_fast_candidates(clean_ordered, fit_k, top_k=TOP_K)
        clean_emb_map = {
            p_id: [np.asarray(r['vectors']['bge_centered'], dtype=np.float64) for r in recs]
            for p_id, recs in clean_ordered.items()
            if recs
        }
        clean_rec_by_sid = {
            r['display_sid']: (p_id, r)
            for p_id, recs in clean_ordered.items()
            for r in recs
        }
        clean_cands: list[dict] = []
        for c in clean_top4:
            sid = str(c['display_sid'])
            p_id, rec = clean_rec_by_sid[sid]
            u_s = np.asarray(rec['vectors']['bge_centered'], dtype=np.float64)
            q_star = select_best_alt_paragraph(u_s, clean_emb_map, own_pid=p_id)
            sent_idx = int(rec['sentence'])
            if not (0 <= sent_idx < len(sent_to_para_pos)):
                raise _refuse(f'clean sentence index {sent_idx} out of bounds for Discovery section {sec_key}')
            orig_p, s_pos = sent_to_para_pos[sent_idx]
            if orig_p != p_id:
                raise _refuse(f'clean paragraph mismatch in Discovery section {sec_key}: {orig_p} != {p_id}')
            if not (0 <= q_star < len(full_paras)) or not full_paras[q_star]:
                raise _refuse(f'clean alt paragraph {q_star} empty/out of range in Discovery section {sec_key}')
            own_p = full_paras[orig_p]
            s_text = own_p[s_pos]
            clean_cands.append({
                'display_sid': sid,
                'fast_rank': int(c['fast_rank']),
                'mv148_fast_logit': float(c['fast_score']),
                'text': format_comparative_input(s_text, own_p, s_pos, full_paras[q_star]),
            })
        eval_secs.append({
            'section_item_id': f'disc-c-{sec_idx:03d}',
            'doc_id': doc,
            'section': sec_id,
            'fold': fold,
            'is_perturbed': False,
            'planted_display_sid': None,
            'slot_bucket': None,
            'top4_sids': [c['display_sid'] for c in clean_cands],
            'candidates': clean_cands,
        })

        # 2. Perturbed section (reconstruct perturbed full_paras matching psec relocation)
        p_src = int(psec['p_src'])
        p_dest = int(psec['p_dest'])
        insert_slot = int(psec['insert_slot'])
        pert_ordered: dict[int, list[dict]] = {}
        planted_sid: str | None = None
        for p_id in sorted(pert_paras_elig):
            new_l = []
            for r in pert_paras_elig[p_id]:
                disp_sid = f'S{int(r["display_sent_idx"]) + 1}'
                if int(r['is_intruder']) == 1:
                    planted_sid = disp_sid
                new_l.append({
                    **r,
                    'display_sid': disp_sid,
                    'display_pid': f'P{p_id + 1}',
                })
            pert_ordered[p_id] = new_l
        if planted_sid is None:
            raise _refuse(f'missing planted intruder in Discovery section {sec_key}')

        pert_rec_by_sid = {
            r['display_sid']: (p_id, r)
            for p_id, recs in pert_ordered.items()
            for r in recs
        }
        intr_sent_idx = int(pert_rec_by_sid[planted_sid][1]['sentence'])
        if not (0 <= intr_sent_idx < len(sent_to_para_pos)):
            raise _refuse(f'intruder sentence index {intr_sent_idx} out of bounds in Discovery section {sec_key}')
        intr_orig_p, intr_orig_local = sent_to_para_pos[intr_sent_idx]
        if intr_orig_p != p_src:
            raise _refuse(f'intruder paragraph mismatch in Discovery section {sec_key}: {intr_orig_p} != {p_src}')
        pert_tagged = [list(p) for p in full_paras_tagged]
        intr_pair = pert_tagged[intr_orig_p].pop(intr_orig_local)
        pert_tagged[p_dest].insert(min(insert_slot, len(pert_tagged[p_dest])), intr_pair)
        pert_full = [[t for _, t in p] for p in pert_tagged]
        pert_sent_to_pos: dict[int, tuple[int, int]] = {}
        for p_i, p_pairs in enumerate(pert_tagged):
            for local_j, (s_flat, _) in enumerate(p_pairs):
                pert_sent_to_pos[s_flat] = (p_i, local_j)

        pert_top4 = mv149.select_top4_fast_candidates(pert_ordered, fit_k, top_k=TOP_K)
        pert_emb_map = {
            p_id: [np.asarray(r['vectors']['bge_centered'], dtype=np.float64) for r in recs]
            for p_id, recs in pert_ordered.items()
            if recs
        }
        pert_cands: list[dict] = []
        for c in pert_top4:
            sid = str(c['display_sid'])
            p_id, rec = pert_rec_by_sid[sid]
            u_s = np.asarray(rec['vectors']['bge_centered'], dtype=np.float64)
            q_star = select_best_alt_paragraph(u_s, pert_emb_map, own_pid=p_id)
            sent_idx = int(rec['sentence'])
            if sent_idx not in pert_sent_to_pos:
                raise _refuse(f'perturbed sentence index {sent_idx} missing in Discovery section {sec_key}')
            pert_p, s_pos = pert_sent_to_pos[sent_idx]
            if pert_p != p_id:
                raise _refuse(f'perturbed paragraph mismatch in Discovery section {sec_key}: {pert_p} != {p_id}')
            if not (0 <= q_star < len(pert_full)) or not pert_full[q_star]:
                raise _refuse(f'perturbed alt paragraph {q_star} empty/out of range in Discovery section {sec_key}')
            own_p = pert_full[pert_p]
            s_text = own_p[s_pos]
            pert_cands.append({
                'display_sid': sid,
                'fast_rank': int(c['fast_rank']),
                'mv148_fast_logit': float(c['fast_score']),
                'text': format_comparative_input(s_text, own_p, s_pos, pert_full[q_star]),
            })
        eval_secs.append({
            'section_item_id': f'disc-p-{sec_idx:03d}',
            'doc_id': doc,
            'section': sec_id,
            'fold': fold,
            'is_perturbed': True,
            'planted_display_sid': planted_sid,
            'slot_bucket': str(psec['slot_bucket']),
            'top4_sids': [c['display_sid'] for c in pert_cands],
            'candidates': pert_cands,
        })

    return eval_secs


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
    )


def _build_public_top4_eval_sections(at: At) -> list[dict]:
    """Build the exact 181 perturbed + 181 clean Public OOD-01 evaluation sections with exact pinned
    724 perturbed + 724 clean MV-148 top-4 candidates from ``mv149/freeze.json``, exact recomputed
    MV-148 10-feature fast scores (100% parity-verified against ``mv149/freeze.json``), and
    comparative ``[TARGET]/[OWN]/[ALT]`` formatted inputs (Step 2 only).
    """
    pub_secs = mv146._load_public_sections(at.ood_sections)
    mv146_frz = mtm._load_json(at.mv146_freeze, 'mv146/freeze.json')
    mv149_frz = mtm._load_json(at.mv149_freeze, 'mv149/freeze.json')

    # Recompute exact MV-148 10-feature fast scores via frozen transfer fit & MV-149 helpers
    frozen_fit = mv149._load_mv148_frozen_transfer_fit(at.mv148_results)
    loading_at = _to_mv147_at_for_loading(at)
    pub_records = mv147._load_public_feature_records(loading_at)
    eligible_sections, _ = mv145._build_aligned_eligible(pub_records)
    elig_by_sec_key = {
        (str(k[0]), str(k[1])): paras_elig for k, paras_elig in eligible_sections
    }

    # Load Public OOD-01 doc-centered BGE-M3 embeddings strictly aligned by doc::sec::p{p_idx}::s{in_p_idx}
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

    table_keys: list[tuple[str, str, int]] = []
    bge_indices: list[int] = []
    doc_rows: dict[str, list[int]] = {}
    with Path(at.table_public).open('r', encoding='utf-8') as fh:
        row_i = 0
        for raw in fh:
            if not raw.strip():
                continue
            obj = json.loads(raw)
            d = str(obj['doc'])
            s = str(obj['section'])
            si = int(obj['sentence'])
            if (d, s, si) not in pub_sent_to_p_in:
                raise _refuse(f'table-public sentence index out of bounds: {(d, s, si)}')
            p_idx, in_p_idx = pub_sent_to_p_in[(d, s, si)]
            sid_str = f'{d}::{s}::p{p_idx}::s{in_p_idx}'
            if sid_str not in sid_to_idx:
                raise _refuse(f'missing public OOD BGE vector for {sid_str}')
            table_keys.append((d, s, si))
            bge_indices.append(sid_to_idx[sid_str])
            doc_rows.setdefault(d, []).append(row_i)
            row_i += 1

    raw_bge = ood_vecs[np.asarray(bge_indices, dtype=np.int64)]
    key_to_idx = {k: i for i, k in enumerate(table_keys)}
    doc_means = {d: np.mean(raw_bge[idxs], axis=0) for d, idxs in doc_rows.items()}
    centered = np.empty_like(raw_bge)
    for d, idxs in doc_rows.items():
        centered[idxs] = raw_bge[idxs] - doc_means[d]

    grouped_149: dict[tuple[str, str, bool], list[dict]] = {}
    for it in mv149_frz['main_items']:
        k = (str(it['doc_id']), str(it['section']), bool(it['is_perturbed']))
        grouped_149.setdefault(k, []).append(it)

    pert_items = [it for it in mv146_frz['main_items'] if it.get('kind') == 'perturbed']
    pert_items.sort(key=lambda it: (str(it['doc']), str(it['section'])))

    eval_secs: list[dict] = []
    matched_items = 0
    for it in pert_items:
        doc = str(it['doc'])
        sec_id = str(it['section'])
        sec_key = (doc, sec_id)
        if sec_key not in elig_by_sec_key:
            raise _refuse(f'Public OOD-01 section {sec_key} missing from Part B eligible sections')
        paras_elig = elig_by_sec_key[sec_key]
        full_paras = pub_secs[sec_key]['paragraphs']
        p_src = int(it['orig_p_src'])
        src_local_idx = int(it['src_local_idx'])
        p_dest = int(it['orig_p_dest'])
        insert_slot = int(it['insert_slot'])
        orig_sent_idx = int(it['orig_sent_idx'])
        slot_bucket = str(it['slot_bucket'])

        for is_p, reloc in ((False, None), (True, (p_src, src_local_idx, p_dest, insert_slot))):
            disp_paras, orig_to_disp = mv147._display_index_map(full_paras, relocation=reloc)
            disp_to_orig = {int(v['display_sent_idx']): int(k) for k, v in orig_to_disp.items()}

            # Recompute MV-148 top-4 fast candidates matching mv149._build_manifest verbatim
            if not is_p:
                elig_by_pid: dict[int, list[dict]] = {}
                for p_id, recs in paras_elig.items():
                    elig_by_pid[p_id] = sorted(
                        ({**r, **orig_to_disp[int(r['sentence'])], 'is_intruder': 0} for r in recs),
                        key=lambda r: int(r['display_sent_idx']),
                    )
            else:
                if orig_to_disp[orig_sent_idx]['display_sid'] != it['planted_display_sid']:
                    raise _refuse(f'planted_display_sid mismatch on {sec_key}')
                elig_by_pid = {p_id: [] for p_id in sorted(paras_elig)}
                moved_elig_rec: dict | None = None
                for p_id, recs in paras_elig.items():
                    for r in recs:
                        enriched = {**r, **orig_to_disp[int(r['sentence'])], 'is_intruder': 0}
                        if p_id == p_src and int(r['sentence']) == orig_sent_idx:
                            moved_elig_rec = enriched
                        else:
                            elig_by_pid[p_id].append(enriched)
                if moved_elig_rec is None:
                    raise _refuse(f'relocated sentence {orig_sent_idx} not found in paras_elig[{p_src}] for {sec_key}')
                elig_by_pid[p_dest].append(moved_elig_rec)
                for p_id in elig_by_pid:
                    elig_by_pid[p_id].sort(key=lambda r: int(r['display_sent_idx']))

            top4_fast = mv149.select_top4_fast_candidates(elig_by_pid, frozen_fit, top_k=TOP_K)

            # Map display_sid -> (p_idx, s_pos, orig_sent_idx) and paragraph BGE embeddings
            sid_loc: dict[str, tuple[int, int, int]] = {}
            para_embs: dict[int, list[np.ndarray]] = {}
            d_idx = 0
            for p_idx, p_list in enumerate(disp_paras):
                p_vecs: list[np.ndarray] = []
                for s_pos in range(len(p_list)):
                    orig_si = disp_to_orig[d_idx]
                    sid_loc[f'S{d_idx + 1}'] = (p_idx, s_pos, orig_si)
                    if (doc, sec_id, orig_si) in key_to_idx:
                        p_vecs.append(centered[key_to_idx[(doc, sec_id, orig_si)]])
                    d_idx += 1
                if p_vecs:
                    para_embs[p_idx] = p_vecs

            items_149 = sorted(
                grouped_149.get((doc, sec_id, is_p)) or [],
                key=lambda x: int(x['fast_rank']),
            )
            got_seq = [(str(c['display_sid']), int(c['fast_rank'])) for c in top4_fast]
            want_seq = [(str(c_it['candidate_display_sid']), int(c_it['fast_rank'])) for c_it in items_149]
            if not items_149 or got_seq != want_seq:
                raise _refuse(
                    f'mv149 top-4 parity mismatch for {(doc, sec_id, is_p)}: '
                    f'recomputed={got_seq} != mv149_freeze={want_seq}'
                )

            sec_item_id = str(items_149[0]['section_item_id'])
            cands: list[dict] = []
            for c_it, fast_cand in zip(items_149, top4_fast, strict=True):
                disp_sid = str(c_it['candidate_display_sid'])
                if disp_sid not in sid_loc:
                    raise _refuse(f'mv149 candidate {disp_sid} out of range for {(doc, sec_id, is_p)}')
                p_idx, s_pos, orig_si = sid_loc[disp_sid]
                if (doc, sec_id, orig_si) not in key_to_idx:
                    raise _refuse(
                        f'missing table-public BGE vector for mv149 candidate {(doc, sec_id, orig_si)} ({disp_sid})'
                    )
                fast_score = fast_cand['fast_score']
                if not _is_finite_num(fast_score):
                    raise _refuse(
                        f'non-finite MV-148 fast_score for {(doc, sec_id, is_p)} {disp_sid}: {fast_score!r}'
                    )
                u_s = centered[key_to_idx[(doc, sec_id, orig_si)]]
                q_star = select_best_alt_paragraph(u_s, para_embs, own_pid=p_idx)
                if not (0 <= q_star < len(disp_paras)) or not disp_paras[q_star]:
                    raise _refuse(f'public alt paragraph {q_star} empty/out of range for {(doc, sec_id, is_p)}')
                s_text = disp_paras[p_idx][s_pos]
                cands.append({
                    'display_sid': disp_sid,
                    'fast_rank': int(c_it['fast_rank']),
                    'mv148_fast_logit': float(fast_score),
                    'text': format_comparative_input(s_text, disp_paras[p_idx], s_pos, disp_paras[q_star]),
                })
                matched_items += 1

            eval_secs.append({
                'section_item_id': sec_item_id,
                'doc_id': doc,
                'section': sec_id,
                'is_perturbed': is_p,
                'planted_display_sid': str(it['planted_display_sid']) if is_p else None,
                'slot_bucket': slot_bucket if is_p else None,
                'top4_sids': [c['display_sid'] for c in cands],
                'candidates': cands,
            })

    if matched_items != len(mv149_frz['main_items']):
        raise _refuse(
            f'mv149 top-4 parity count mismatch: matched {matched_items} != {len(mv149_frz["main_items"])}'
        )

    return eval_secs


# --- Step 2 GPU training & inference (NEVER called in Step 1) ---------------------------------------------------

def _score_top4_sections_with_fn(
    eval_secs: list[dict],
    score_texts_fn: Callable[[list[str]], np.ndarray],
) -> tuple[dict[str, dict[str, float]], float]:
    """Score top-4 comparative candidates across eval sections; returns (logits_by_section, elapsed_seconds)."""
    flat_texts: list[str] = []
    flat_meta: list[tuple[str, str]] = []
    for sec in eval_secs:
        sid = str(sec['section_item_id'])
        for c in sec['candidates']:
            flat_texts.append(str(c['text']))
            flat_meta.append((sid, str(c['display_sid'])))

    t0 = time.perf_counter()
    logits = np.asarray(score_texts_fn(flat_texts), dtype=np.float64)
    elapsed = time.perf_counter() - t0
    if logits.shape != (len(flat_texts),) or not np.all(np.isfinite(logits)):
        raise _refuse('comparative cross-encoder returned invalid or non-finite logits')

    out: dict[str, dict[str, float]] = {}
    for (sec_id, disp_sid), val in zip(flat_meta, logits.tolist(), strict=True):
        out.setdefault(sec_id, {})[disp_sid] = float(val)
    return out, float(elapsed)


def _train_comp_modernbert_fold(
    model_dir: Path,
    d161_ckpt_path: Path,
    disc_sections: list[dict],
    *,
    fold: int,
    seed: int,
    save_path: Path,
    epochs: int = EPOCHS,
    views_per_batch: int = VIEWS_PER_BATCH,
) -> tuple[Callable[[list[str]], np.ndarray], dict]:
    """Fine-tune D-161-initialized ModernBERT-large comparative cross-encoder (Step 2 GPU only)."""
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_HUB_KERNELS='NO')
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    use_cuda = torch.cuda.is_available()
    device = torch.device('cuda' if use_cuda else 'cpu')
    if use_cuda:
        torch.cuda.manual_seed_all(seed)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir),
        num_labels=1,
        local_files_only=True,
        attn_implementation='sdpa',
    )

    # Initialize backbone strictly from fold-matched D-161 shared-s84002.safetensors; fresh 1-output head
    raw_state = load_file(str(d161_ckpt_path), device='cpu')
    backbone = model.base_model
    enc_state, ignored_heads = extract_d161_backbone_state_dict(raw_state, set(backbone.state_dict().keys()))
    load_res = backbone.load_state_dict(enc_state, strict=True)
    if load_res.missing_keys or load_res.unexpected_keys:
        raise _refuse(
            f'D-161 backbone load_state_dict incomplete: '
            f'missing={load_res.missing_keys}, unexpected={load_res.unexpected_keys}'
        )
    del raw_state, enc_state
    model = model.to(device)

    backbone_ids = {id(p) for p in backbone.parameters()}
    enc_params = [p for p in model.parameters() if id(p) in backbone_ids and p.requires_grad]
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids and p.requires_grad]
    if not enc_params or not head_params:
        raise _refuse('failed to partition encoder and fresh classification head parameters')

    opt = torch.optim.AdamW(
        [
            {'params': enc_params, 'lr': ENCODER_LR, 'base_lr': ENCODER_LR},
            {'params': head_params, 'lr': HEAD_LR, 'base_lr': HEAD_LR},
        ],
        weight_decay=WEIGHT_DECAY,
    )
    bce_fn = torch.nn.BCEWithLogitsLoss()

    # Pre-generate all epoch views deterministically so total_updates is exact
    epoch_views_list = [
        generate_epoch_training_views(disc_sections, val_fold=fold, epoch=ep, seed=PAIR_GEN_SEED_BASE)
        for ep in range(epochs)
    ]
    total_updates = sum(max(1, math.ceil(len(vs) / views_per_batch)) for vs in epoch_views_list)
    warmup_updates = math.ceil(total_updates * WARMUP_RATIO)

    t0 = time.perf_counter()
    step_done = 0
    epoch_losses: list[dict[str, float]] = []
    ep_rng = random.Random(seed)

    for ep_idx, ep_views in enumerate(epoch_views_list):
        model.train()
        order = list(range(len(ep_views)))
        ep_rng.shuffle(order)
        tot_vals: list[float] = []
        bce_vals: list[float] = []
        mgn_vals: list[float] = []

        for start in range(0, len(order), views_per_batch):
            b_views = [ep_views[j] for j in order[start:start + views_per_batch]]
            b_texts: list[str] = []
            b_labels: list[float] = []
            b_gids: list[int] = []
            for local_g, v in enumerate(b_views):
                for ex in v['examples']:
                    b_texts.append(ex['text'])
                    b_labels.append(float(ex['label']))
                    b_gids.append(local_g)

            b_y = torch.tensor(b_labels, dtype=torch.float32, device=device)
            enc = tokenizer(
                b_texts,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors='pt',
            )
            opt.zero_grad(set_to_none=True)
            ctx = torch.autocast('cuda', dtype=torch.bfloat16) if use_cuda else torch.autocast('cpu', enabled=False)
            with ctx:
                logits = model(
                    input_ids=enc['input_ids'].to(device),
                    attention_mask=enc['attention_mask'].to(device),
                ).logits.squeeze(-1)

            logits_f = logits.float()
            loss_bce = bce_fn(logits_f, b_y)

            # Pairwise within-section margin ranking loss over each perturbed view's (pos, 3 hard negs)
            pair_losses = []
            cursor = 0
            for v in b_views:
                n_ex = len(v['examples'])
                if v['is_perturbed'] and n_ex >= 2:
                    v_logits = logits_f[cursor:cursor + n_ex]
                    pos_logit = v_logits[0]
                    neg_logits = v_logits[1:]
                    pair_losses.append(F.relu(MARGIN_VALUE - (pos_logit - neg_logits)))
                cursor += n_ex
            if pair_losses:
                loss_margin = torch.cat(pair_losses).mean()
            else:
                loss_margin = torch.zeros((), dtype=torch.float32, device=device)

            loss = loss_bce + MARGIN_WEIGHT * loss_margin
            if not torch.isfinite(loss):
                raise RuntimeError(f'non-finite loss at fold={fold} ep={ep_idx} step={step_done}: {loss.item()}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scale = mv112._cosine_warmup_lr_scale(step_done, total_updates, warmup_updates)
            for pg in opt.param_groups:
                pg['lr'] = float(pg['base_lr']) * scale
            opt.step()

            tot_vals.append(float(loss.item()))
            bce_vals.append(float(loss_bce.item()))
            mgn_vals.append(float(loss_margin.item()))
            step_done += 1
            del enc, b_y, logits, logits_f, loss, loss_bce, loss_margin

        epoch_losses.append({
            'epoch': ep_idx,
            'total_loss': float(np.mean(tot_vals)) if tot_vals else 0.0,
            'bce_loss': float(np.mean(bce_vals)) if bce_vals else 0.0,
            'margin_loss': float(np.mean(mgn_vals)) if mgn_vals else 0.0,
        })

    train_seconds = time.perf_counter() - t0
    save_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    state_cpu = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state_cpu, str(save_path))
    del state_cpu, opt, bce_fn
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    model.eval()

    def _predict_logits(texts: list[str]) -> np.ndarray:
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), INFER_BATCH_SIZE):
                batch = texts[start:start + INFER_BATCH_SIZE]
                enc = tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=MAX_LENGTH,
                    return_tensors='pt',
                )
                ctx = torch.autocast('cuda', dtype=torch.bfloat16) if use_cuda else torch.autocast('cpu', enabled=False)
                with ctx:
                    logits = model(
                        input_ids=enc['input_ids'].to(device),
                        attention_mask=enc['attention_mask'].to(device),
                    ).logits.squeeze(-1)
                chunks.append(logits.float().detach().cpu().numpy().astype(np.float64))
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float64)

    meta = {
        'fold': int(fold),
        'seed': int(seed),
        'd161_init_ckpt': str(d161_ckpt_path),
        'd161_ignored_head_keys': ignored_heads,
        'device': str(device),
        'precision': 'bf16' if use_cuda else 'fp32',
        'epochs': int(epochs),
        'batch_size': int(BATCH_SIZE),
        'views_per_batch': int(views_per_batch),
        'n_views_per_epoch': [len(vs) for vs in epoch_views_list],
        'epoch_losses': epoch_losses,
        'train_seconds': round(train_seconds, 3),
        'checkpoint_sha256': mtm._sha256_file(save_path),
    }
    return _predict_logits, meta


def train_fold(
    at: At = PRODUCTION,
    *,
    fold: int,
    trainer_fn: Callable[..., tuple[Callable[[list[str]], np.ndarray], dict]] | None = None,
) -> dict:
    """Step 2: train fold ``k`` D-161-initialized comparative cross-encoder; write OOF + OOD top-4 logits atomically."""
    if not (0 <= int(fold) < N_FOLDS):
        raise _refuse(f'fold must be in 0..{N_FOLDS - 1}, got {fold}')
    vf = verify_freeze(at, allow_step2=True)

    disc_sections = _load_discovery_sections_with_bge(at)
    val_docs = {str(s['doc']) for s in disc_sections if int(s['fold']) == int(fold)}
    train_docs = {str(s['doc']) for s in disc_sections if int(s['fold']) != int(fold)}
    if train_docs & val_docs:
        raise _refuse(f'fold {fold} doc leakage between train and val')

    disc_eval_all = _build_discovery_oof_top4_eval_sections(at)
    disc_eval_val = [s for s in disc_eval_all if int(s['fold']) == int(fold)]
    pub_eval_secs = _build_public_top4_eval_sections(at)
    pub_docs = {str(s['doc_id']) for s in pub_eval_secs}
    if train_docs & pub_docs:
        raise _refuse(f'fold {fold} doc leakage into Public OOD-01')

    d161_ckpt_path = (
        Path(at.mv135_dir) / f'fold-{fold}' / f'fold-{fold}' / f'shared-s{D161_INIT_SEED}.safetensors'
    )
    stage_dir = Path(at.out) / f'fold-{fold}.part'
    final_dir = Path(at.out) / f'fold-{fold}'
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    ckpt_path = stage_dir / 'model.safetensors'

    seed = TRAIN_SEED_BASE + int(fold)
    if trainer_fn is not None:
        score_fn, train_meta = trainer_fn(
            at.model_dir, d161_ckpt_path, disc_sections, fold=fold, seed=seed, save_path=ckpt_path,
        )
    else:
        score_fn, train_meta = _train_comp_modernbert_fold(
            at.model_dir, d161_ckpt_path, disc_sections, fold=fold, seed=seed, save_path=ckpt_path,
        )

    oof_logits, oof_secs = _score_top4_sections_with_fn(disc_eval_val, score_fn)
    ood_logits, ood_secs = _score_top4_sections_with_fn(pub_eval_secs, score_fn)
    n_ood_docs = len(pub_docs)
    ood_ms_per_doc = (1000.0 * ood_secs / n_ood_docs) if n_ood_docs > 0 else 0.0

    train_meta_full = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': vf['freeze_sha256'],
        'fold': int(fold),
        'seed': int(seed),
        'train_docs_count': len(train_docs),
        'val_docs_count': len(val_docs),
        **train_meta,
    }
    oof_payload = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': vf['freeze_sha256'],
        'fold': int(fold),
        'n_sections': len(disc_eval_val),
        'infer_seconds': round(oof_secs, 4),
        'logits': oof_logits,
    }
    ood_payload = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': vf['freeze_sha256'],
        'fold': int(fold),
        'n_sections': len(pub_eval_secs),
        'n_docs': n_ood_docs,
        'infer_seconds': round(ood_secs, 4),
        'ms_per_doc': round(ood_ms_per_doc, 3),
        'logits': ood_logits,
    }
    mtm._atomic_json(stage_dir / 'train_meta.json', train_meta_full)
    mtm._atomic_json(stage_dir / 'oof_preds.json', oof_payload)
    mtm._atomic_json(stage_dir / 'ood_preds.json', ood_payload)

    if final_dir.exists():
        shutil.rmtree(final_dir)
    stage_dir.rename(final_dir)

    return {
        'ok': True,
        'fold': int(fold),
        'train_seconds': train_meta_full.get('train_seconds'),
        'oof_infer_seconds': round(oof_secs, 4),
        'ood_infer_seconds': round(ood_secs, 4),
        'ood_ms_per_doc': round(ood_ms_per_doc, 3),
    }


# --- Within-section gap, 3-feature OOF fusion, calibration, scoring, and verdicts -------------------------------

def compute_within_section_gaps(sec_logits: dict[str, float]) -> dict[str, float]:
    """Compute within-section gap ``comp_logit - second_best_comp_logit_in_sec`` for each candidate."""
    items = [(str(k), float(v)) for k, v in sec_logits.items()]
    if not items:
        return {}
    if len(items) == 1:
        return {items[0][0]: 0.0}
    gaps: dict[str, float] = {}
    for sid, val in items:
        other_best = max(v for k, v in items if k != sid)
        gaps[sid] = float(val - other_best)
    return gaps


def _standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.mean(X, axis=0)
    sd_arr = np.std(X, axis=0, ddof=0)
    sd_safe = np.where(sd_arr <= 1e-12, 1.0, sd_arr)
    return mu, sd_safe


def _fit_3feature_logistic(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    *,
    c_grid: tuple[float, ...] = C_GRID,
) -> dict:
    """Select C in ``{0.1, 1.0, 10.0}`` via inner Discovery fold CV maximizing PR-AUC, then fit L2 logistic."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int8)
    f_arr = np.asarray(folds, dtype=np.int64)
    uniq_folds = sorted(int(f) for f in np.unique(f_arr))

    best_c = float(c_grid[0])
    best_pr = -1.0
    c_pr_map: dict[str, float | None] = {}
    for cf in c_grid:
        lam = 1.0 / float(cf)
        if len(uniq_folds) >= 2:
            in_scores = np.zeros(len(y_arr), dtype=np.float64)
            for f_in in uniq_folds:
                tr = f_arr != f_in
                va = f_arr == f_in
                if not np.any(va) or not np.any(y_arr[tr] == 1) or not np.any(y_arr[tr] == 0):
                    continue
                mu_in, sd_in = _standardize_fit(X_arr[tr])
                m_in = mm.fit_logistic_l2((X_arr[tr] - mu_in) / sd_in, y_arr[tr], lam=lam)
                in_scores[va] = mm.predict_logistic_l2(m_in, (X_arr[va] - mu_in) / sd_in)
            pr_c = g05.compute_pr_auc(in_scores, y_arr)
        else:
            mu_in, sd_in = _standardize_fit(X_arr)
            m_in = mm.fit_logistic_l2((X_arr - mu_in) / sd_in, y_arr, lam=lam)
            pr_c = g05.compute_pr_auc(mm.predict_logistic_l2(m_in, (X_arr - mu_in) / sd_in), y_arr)

        c_pr_map[str(cf)] = None if pr_c is None else float(pr_c)
        if pr_c is not None and float(pr_c) > best_pr + 1e-12:
            best_pr = float(pr_c)
            best_c = float(cf)

    mu, sd_arr = _standardize_fit(X_arr)
    model = mm.fit_logistic_l2((X_arr - mu) / sd_arr, y_arr, lam=1.0 / best_c)
    return {
        'c': best_c,
        'c_inner_pr_auc': c_pr_map,
        'features': list(HYBRID_FEATURE_NAMES),
        'mean': mu.tolist(),
        'std': sd_arr.tolist(),
        'b': float(model['b']),
        'w': np.asarray(model['w'], dtype=np.float64).tolist(),
    }


def _predict_3feature_prob(fit_info: dict, X: np.ndarray) -> np.ndarray:
    logits = mv145._predict_fast_logistic(fit_info, X)
    return np.asarray(_sigmoid(logits), dtype=np.float64)


def fit_oof_and_full_3feature_combiner(
    disc_eval_secs: list[dict],
    oof_comp_logits: dict[str, dict[str, float]],
    oof_fast_logits: dict[str, dict[str, float]],
) -> tuple[dict[str, dict[str, float]], dict]:
    """Fit 3-feature L2 logistic combiner over ``[comp_logit, comp_gap, mv148_fast_logit]``:
      - strictly out-of-fold across Discovery 5 folds for Discovery OOF calibration, AND
      - on all 24 Discovery docs for frozen zero-shot transfer to Public OOD-01.
    """
    rows_X: list[list[float]] = []
    rows_y: list[int] = []
    rows_fold: list[int] = []
    rows_meta: list[tuple[str, str]] = []

    for sec in disc_eval_secs:
        sec_id = str(sec['section_item_id'])
        fold = int(sec['fold'])
        planted = sec.get('planted_display_sid')
        c_map = oof_comp_logits[sec_id]
        f_map = oof_fast_logits[sec_id]
        gaps = compute_within_section_gaps(c_map)
        for sid in sec['top4_sids']:
            rows_X.append([float(c_map[sid]), float(gaps[sid]), float(f_map[sid])])
            rows_y.append(1 if (sec['is_perturbed'] and sid == planted) else 0)
            rows_fold.append(fold)
            rows_meta.append((sec_id, str(sid)))

    X_all = np.asarray(rows_X, dtype=np.float64)
    y_all = np.asarray(rows_y, dtype=np.int8)
    f_all = np.asarray(rows_fold, dtype=np.int64)

    oof_probs_flat = np.zeros(len(rows_y), dtype=np.float64)
    for k in range(N_FOLDS):
        tr = f_all != k
        va = f_all == k
        if not np.any(va):
            continue
        fit_k = _fit_3feature_logistic(X_all[tr], y_all[tr], f_all[tr])
        oof_probs_flat[va] = _predict_3feature_prob(fit_k, X_all[va])

    full_fit = _fit_3feature_logistic(X_all, y_all, f_all)
    oof_hybrid: dict[str, dict[str, float]] = {}
    for (sec_id, sid), prob in zip(rows_meta, oof_probs_flat.tolist(), strict=True):
        oof_hybrid.setdefault(sec_id, {})[sid] = float(prob)
    return oof_hybrid, full_fit


def _standalone_scores_by_section(comp_logits_by_sec: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """Compute standalone comparative score ``comp_logit + comp_gap`` over each section's top-4 shortlist."""
    out: dict[str, dict[str, float]] = {}
    for sec_id, cmap in comp_logits_by_sec.items():
        gaps = compute_within_section_gaps(cmap)
        out[sec_id] = {sid: float(cmap[sid]) + float(gaps[sid]) for sid in cmap}
    return out


def _section_argmax_top4(sec: dict, sec_scores: dict[str, float]) -> tuple[str | None, float]:
    top4 = sec.get('top4_sids')
    if not top4:
        raise _refuse(f'missing top4_sids for section {sec.get("section_item_id")!r}')
    best_sid: str | None = None
    best_sc = -float('inf')
    for sid in top4:
        if sid not in sec_scores:
            continue
        v = float(sec_scores[sid])
        if not math.isfinite(v):
            continue
        if best_sid is None or v > best_sc:
            best_sid = str(sid)
            best_sc = v
    return best_sid, best_sc


def calibrate_tau_oof(
    sections: list[dict],
    scores_by_section: dict[str, dict[str, float]],
    *,
    n_docs: int,
) -> dict:
    """Calibrate operational threshold ``tau_oof`` strictly on Discovery 5-fold OOF.

    Maximizes Discovery OOF ``R_exact`` subject to ``P_op >= 0.70`` and ``FF_clean/doc <= 1.0``.
    Fallback (recorded explicitly with ``used_fallback=True``): highest-``P_op`` threshold with
    ``FF_clean/doc <= 1.0`` (tie-break: higher ``R_exact``, lower ``FF_clean/doc``, higher ``tau``).
    """
    argmax_rows: list[tuple[bool, str | None, str | None, float]] = []
    cand_taus: set[float] = set()
    max_seen = -float('inf')
    n_pert = 0
    for sec in sections:
        sid = str(sec['section_item_id'])
        best_sid, best_sc = _section_argmax_top4(sec, scores_by_section.get(sid) or {})
        is_p = bool(sec['is_perturbed'])
        if is_p:
            n_pert += 1
        if best_sid is not None and math.isfinite(best_sc):
            cand_taus.add(best_sc)
            if best_sc > max_seen:
                max_seen = best_sc
        argmax_rows.append((is_p, sec.get('planted_display_sid'), best_sid, best_sc))

    # Always include a strict above-max threshold so "flag nothing" (FF=0) is in the fallback set
    cand_taus.add((max_seen + 1.0) if math.isfinite(max_seen) else 1.0)

    feasible: list[tuple[float, float, float, float, int, int, int]] = []
    fallback: list[tuple[float, float, float, float, int, int, int]] = []

    for tau in sorted(cand_taus):
        tp = 0
        fp_clean = 0
        fp_wrong = 0
        for is_p, planted, best_sid, best_sc in argmax_rows:
            if best_sid is None or best_sc < tau:
                continue
            if is_p:
                if best_sid == planted:
                    tp += 1
                else:
                    fp_wrong += 1
            else:
                fp_clean += 1
        flagged = tp + fp_clean + fp_wrong
        r_ex = (tp / n_pert) if n_pert > 0 else 0.0
        p_op = (tp / flagged) if flagged > 0 else 0.0
        ff_doc = (fp_clean / n_docs) if n_docs > 0 else float('inf')

        if p_op >= G05_MIN_PRECISION and ff_doc <= G05_MAX_FF_CLEAN_PER_DOC:
            feasible.append((r_ex, p_op, -ff_doc, tau, tp, fp_clean, fp_wrong))
        if ff_doc <= G05_MAX_FF_CLEAN_PER_DOC:
            fallback.append((p_op, r_ex, -ff_doc, tau, tp, fp_clean, fp_wrong))

    if feasible:
        feasible.sort(reverse=True)
        r_ex, p_op, neg_ff, tau, tp, fp_clean, fp_wrong = feasible[0]
        used_fallback = False
    else:
        fallback.sort(reverse=True)
        p_op, r_ex, neg_ff, tau, tp, fp_clean, fp_wrong = fallback[0]
        used_fallback = True

    return {
        'tau_oof': float(tau),
        'used_fallback': used_fallback,
        'oof_r_exact': float(r_ex),
        'oof_p_op': float(p_op),
        'oof_ff_clean_per_doc': float(-neg_ff),
        'oof_tp': int(tp),
        'oof_fp_clean': int(fp_clean),
        'oof_fp_wrong': int(fp_wrong),
        'oof_n_perturbed': int(n_pert),
    }


def evaluate_ood_arm(
    sections: list[dict],
    scores_by_section: dict[str, dict[str, float]],
    *,
    tau_oof: float,
    all_docs: list[str],
    bootstrap_draws: int,
    bootstrap_seed: int,
    mv149_tp_doc: np.ndarray | None = None,
    mv148_scores: dict[str, dict[str, float]] | None = None,
) -> dict:
    """Evaluate one operational arm on Public OOD-01 top-4 candidates with whole-doc cluster bootstrap."""
    n_docs = len(all_docs)
    doc_to_idx = {d: i for i, d in enumerate(all_docs)}

    tp_doc = np.zeros(n_docs, dtype=np.float64)
    fp_wrong_doc = np.zeros(n_docs, dtype=np.float64)
    fp_clean_doc = np.zeros(n_docs, dtype=np.float64)
    n_pert_doc = np.zeros(n_docs, dtype=np.float64)
    ones_doc = np.ones(n_docs, dtype=np.float64)

    buckets: dict[str, dict[str, int]] = {
        b: {'n': 0, 'tp': 0, 'fp_wrong': 0} for b in SLOT_BUCKETS
    }

    cand_arm: list[float] = []
    cand_mv148: list[float] = []
    cand_y: list[int] = []
    cand_doc_idx: list[int] = []

    for sec in sections:
        sid = str(sec['section_item_id'])
        d_i = doc_to_idx[str(sec['doc_id'])]
        sp = scores_by_section.get(sid) or {}
        best_sid, best_sc = _section_argmax_top4(sec, sp)
        flagged = (best_sid is not None) and (best_sc >= float(tau_oof))

        if sec['is_perturbed']:
            n_pert_doc[d_i] += 1.0
            b = str(sec['slot_bucket'])
            buckets[b]['n'] += 1
            if flagged:
                if best_sid == sec['planted_display_sid']:
                    tp_doc[d_i] += 1.0
                    buckets[b]['tp'] += 1
                else:
                    fp_wrong_doc[d_i] += 1.0
                    buckets[b]['fp_wrong'] += 1
        else:
            if flagged:
                fp_clean_doc[d_i] += 1.0

        if mv148_scores is not None and sid in mv148_scores:
            m_sp = mv148_scores[sid]
            planted = str(sec['planted_display_sid']) if sec['is_perturbed'] else None
            for s_id in sec['top4_sids']:
                if s_id in sp and s_id in m_sp:
                    cand_arm.append(float(sp[s_id]))
                    cand_mv148.append(float(m_sp[s_id]))
                    cand_y.append(1 if (planted is not None and s_id == planted) else 0)
                    cand_doc_idx.append(d_i)

    rng = np.random.default_rng(bootstrap_seed)
    picks = rng.integers(0, n_docs, size=(bootstrap_draws, n_docs))
    weights = np.zeros((bootstrap_draws, n_docs), dtype=np.float64)
    for r_i in range(bootstrap_draws):
        np.add.at(weights[r_i], picks[r_i], 1.0)

    fp_total_doc = fp_clean_doc + fp_wrong_doc
    flagged_total_doc = tp_doc + fp_total_doc

    slot_summary = {
        b: {
            'n': v['n'],
            'tp': v['tp'],
            'fp_wrong_sent': v['fp_wrong'],
            'r_exact': (v['tp'] / v['n']) if v['n'] > 0 else None,
        }
        for b, v in buckets.items()
    }

    out: dict[str, Any] = {
        'tau_oof': float(tau_oof),
        'counts': {
            'n_docs': n_docs,
            'n_perturbed': int(n_pert_doc.sum()),
            'n_clean': sum(1 for s in sections if not s['is_perturbed']),
            'tp': int(tp_doc.sum()),
            'fp_clean': int(fp_clean_doc.sum()),
            'fp_wrong_sent_in_perturbed': int(fp_wrong_doc.sum()),
            'total_flagged': int(flagged_total_doc.sum()),
        },
        'r_exact': mv146._cluster_bootstrap_ratio_vec(tp_doc, n_pert_doc, weights),
        'p_op': mv146._cluster_bootstrap_ratio_vec(tp_doc, flagged_total_doc, weights),
        'ff_clean_per_doc': mv146._cluster_bootstrap_ratio_vec(fp_clean_doc, ones_doc, weights),
        'ff_total_per_doc': mv146._cluster_bootstrap_ratio_vec(fp_total_doc, ones_doc, weights),
        'slot_bucket_breakdown': slot_summary,
    }

    if mv149_tp_doc is not None:
        diff_doc = tp_doc - mv149_tp_doc
        out['delta_r_exact_vs_mv149_qwen_top4_argmax_fixed_ge6'] = mv146._cluster_bootstrap_ratio_vec(
            diff_doc, n_pert_doc, weights,
        )

    if cand_arm:
        arr_a = np.asarray(cand_arm, dtype=np.float64)
        arr_m = np.asarray(cand_mv148, dtype=np.float64)
        arr_y = np.asarray(cand_y, dtype=np.int8)
        arr_d = np.asarray(cand_doc_idx, dtype=np.int64)
        pr_a = g05.compute_pr_auc(arr_a, arr_y)
        pr_m = g05.compute_pr_auc(arr_m, arr_y)
        fig_d = (float(pr_a) - float(pr_m)) if (pr_a is not None and pr_m is not None) else None
        boots_d: list[float] = []
        for r_i in range(weights.shape[0]):
            item_w = weights[r_i, arr_d]
            ba = g05.compute_pr_auc(arr_a, arr_y, item_w)
            bm = g05.compute_pr_auc(arr_m, arr_y, item_w)
            if ba is not None and bm is not None:
                boots_d.append(float(ba) - float(bm))
        out['delta_pr_auc_vs_mv148_local_coherence_full'] = g05._summarize_boot_vals(fig_d, boots_d, n_docs)

    return out


def _compute_top4_diagnostics(
    sections: list[dict],
    scores_by_section: dict[str, dict[str, float]],
    all_docs: list[str],
    *,
    bootstrap_draws: int,
    bootstrap_seed: int,
) -> dict:
    """Compute top-4 candidate PR-AUC and ROC-AUC on perturbed sections (descriptive only)."""
    doc_to_idx = {d: i for i, d in enumerate(all_docs)}
    scores_list: list[float] = []
    y_list: list[int] = []
    doc_idx_list: list[int] = []
    for sec in sections:
        if not sec['is_perturbed']:
            continue
        sid = str(sec['section_item_id'])
        d_i = doc_to_idx[str(sec['doc_id'])]
        planted = str(sec['planted_display_sid'])
        sp = scores_by_section.get(sid) or {}
        for s_id in sec['top4_sids']:
            if s_id not in sp:
                continue
            scores_list.append(float(sp[s_id]))
            y_list.append(1 if s_id == planted else 0)
            doc_idx_list.append(d_i)

    scores = np.asarray(scores_list, dtype=np.float64)
    y = np.asarray(y_list, dtype=np.int8)
    doc_idx = np.asarray(doc_idx_list, dtype=np.int64)
    n_docs = len(all_docs)

    rng = np.random.default_rng(bootstrap_seed)
    picks = rng.integers(0, n_docs, size=(bootstrap_draws, n_docs))
    weights = np.zeros((bootstrap_draws, n_docs), dtype=np.float64)
    for r_i in range(bootstrap_draws):
        np.add.at(weights[r_i], picks[r_i], 1.0)

    pr_ci, roc_ci = mv149._cluster_boot_auc(scores, y, doc_idx, weights, n_docs)
    return {
        'pr_auc': pr_ci,
        'roc_auc': roc_ci,
        'n_candidates': len(scores),
        'n_positives': int(np.sum(y == 1)),
    }


def evaluate_verdicts(arm_summaries: dict[str, dict]) -> dict[str, str]:
    """Apply exhaustive pre-registered D-186 verdict in strict order (unrounded, fail-closed on NaN/None)."""
    def _ge(val: object, bar: float) -> bool:
        return _is_finite_num(val) and float(val) >= bar

    def _le(val: object, bar: float) -> bool:
        return _is_finite_num(val) and float(val) <= bar

    def _gt(val: object, bar: float) -> bool:
        return _is_finite_num(val) and float(val) > bar

    def _lt(val: object, bar: float) -> bool:
        return _is_finite_num(val) and float(val) < bar

    clears_g05 = False
    fast_replaces = False
    for name in PRIMARY_ARMS:
        m = arm_summaries.get(name) or {}
        if (
            _ge(m.get('p_op'), G05_MIN_PRECISION)
            and _ge(m.get('r_exact'), G05_MIN_RECALL)
            and _le(m.get('ff_clean_per_doc'), G05_MAX_FF_CLEAN_PER_DOC)
        ):
            clears_g05 = True
        branch_a = (
            _ge(m.get('r_exact'), FAST_REPLACE_MIN_RECALL_A)
            and _ge(m.get('delta_r_exact_ci_lo'), FAST_REPLACE_MIN_DELTA_CI_LO_A)
        )
        branch_b = (
            _ge(m.get('r_exact'), FAST_REPLACE_MIN_RECALL_B)
            and _gt(m.get('delta_r_exact_ci_lo'), FAST_REPLACE_MIN_DELTA_CI_LO_B)
        )
        if (
            _ge(m.get('p_op'), G05_MIN_PRECISION)
            and _le(m.get('ff_clean_per_doc'), G05_MAX_FF_CLEAN_PER_DOC)
            and _lt(m.get('ensemble_5fold_sum_ms_per_doc'), FAST_REPLACE_MAX_MS_PER_DOC)
            and (branch_a or branch_b)
        ):
            fast_replaces = True

    if clears_g05:
        verdict = 'comp_xenc_clears_g05_bar'
    elif fast_replaces:
        verdict = 'comp_xenc_fast_replaces_or_beats_mv149'
    else:
        verdict = 'comp_xenc_insufficient_close_synthetic_placement'
    return {'comp_xenc_operational_verdict': verdict}


def score(
    at: At = PRODUCTION,
    *,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Step 2 pure CPU scoring: fit 3-feature OOF combiner, calibrate tau_oof on Discovery OOF,
    and evaluate 5-fold mean ensemble zero-shot on Public OOD-01 pinned top-4 candidates.
    """
    vf = verify_freeze(at, allow_step2=True)
    out = Path(at.out)
    res_path = out / 'results.json'

    oof_comp_logits: dict[str, dict[str, float]] = {}
    ood_comp_by_fold: dict[int, dict[str, dict[str, float]]] = {}
    fold_latencies_ms: dict[str, float] = {}
    for k in range(N_FOLDS):
        oof_p = out / f'fold-{k}' / 'oof_preds.json'
        ood_p = out / f'fold-{k}' / 'ood_preds.json'
        if not oof_p.is_file() or not ood_p.is_file():
            raise _refuse(f'missing fold-{k} predictions ({oof_p.name} or {ood_p.name})')
        oof_obj = mtm._load_json(oof_p, f'fold-{k}/oof_preds.json')
        ood_obj = mtm._load_json(ood_p, f'fold-{k}/ood_preds.json')
        if oof_obj.get('freeze_sha256') != vf['freeze_sha256'] or ood_obj.get('freeze_sha256') != vf['freeze_sha256']:
            raise _refuse(f'fold-{k} freeze_sha256 mismatch')
        oof_comp_logits.update(oof_obj['logits'])
        ood_comp_by_fold[k] = ood_obj['logits']
        fold_latencies_ms[str(k)] = float(ood_obj.get('ms_per_doc') or 0.0)

    disc_eval_secs = _build_discovery_oof_top4_eval_sections(at)
    disc_docs = sorted({str(s['doc_id']) for s in disc_eval_secs})
    oof_fast_logits = {
        str(s['section_item_id']): {str(c['display_sid']): float(c['mv148_fast_logit']) for c in s['candidates']}
        for s in disc_eval_secs
    }

    pub_eval_secs = _build_public_top4_eval_sections(at)
    pub_docs = sorted({str(s['doc_id']) for s in pub_eval_secs})
    ood_fast_logits = {
        str(s['section_item_id']): {str(c['display_sid']): float(c['mv148_fast_logit']) for c in s['candidates']}
        for s in pub_eval_secs
    }

    # 5-fold mean comparative logit ensemble on Public OOD-01
    ens_ood_logits: dict[str, dict[str, float]] = {}
    for sec in pub_eval_secs:
        sid = str(sec['section_item_id'])
        ens_ood_logits[sid] = {}
        for disp_sid in sec['top4_sids']:
            vals = [float(ood_comp_by_fold[k][sid][disp_sid]) for k in range(N_FOLDS)]
            ens_ood_logits[sid][disp_sid] = float(np.mean(vals))

    # Primary Arm 1: standalone comparative cross-encoder logit + within-section gap
    oof_standalone = _standalone_scores_by_section(oof_comp_logits)
    ood_standalone = _standalone_scores_by_section(ens_ood_logits)
    cal_standalone = calibrate_tau_oof(disc_eval_secs, oof_standalone, n_docs=len(disc_docs))

    # Primary Arm 2: 3-feature Discovery-OOF logistic combiner over [comp_logit, comp_gap, mv148_fast_logit]
    oof_hybrid, full_hybrid_fit = fit_oof_and_full_3feature_combiner(
        disc_eval_secs, oof_comp_logits, oof_fast_logits,
    )
    cal_hybrid = calibrate_tau_oof(disc_eval_secs, oof_hybrid, n_docs=len(disc_docs))

    ood_hybrid: dict[str, dict[str, float]] = {}
    for sec in pub_eval_secs:
        sec_id = str(sec['section_item_id'])
        cmap = ens_ood_logits[sec_id]
        fmap = ood_fast_logits[sec_id]
        gaps = compute_within_section_gaps(cmap)
        sids = list(sec['top4_sids'])
        X_sec = np.asarray(
            [[float(cmap[s]), float(gaps[s]), float(fmap[s])] for s in sids],
            dtype=np.float64,
        )
        probs = _predict_3feature_prob(full_hybrid_fit, X_sec)
        ood_hybrid[sec_id] = {s: float(p) for s, p in zip(sids, probs.tolist(), strict=True)}

    # Paired MV-149 baseline reconstruction (parity-verified)
    mv151_at_compat = mv151.PRODUCTION._replace(
        mv149_freeze=at.mv149_freeze,
        mv149_results=at.mv149_results,
        mv149_qwen_reads=at.mv149_qwen_reads,
    )
    mv149_tp_doc, mv149_baseline = mv151._reconstruct_mv149_qwen_baseline_per_doc(mv151_at_compat, pub_docs)

    arm_standalone = evaluate_ood_arm(
        pub_eval_secs,
        ood_standalone,
        tau_oof=cal_standalone['tau_oof'],
        all_docs=pub_docs,
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=BOOT_SEED_STANDALONE,
        mv149_tp_doc=mv149_tp_doc,
        mv148_scores=ood_fast_logits,
    )
    arm_hybrid = evaluate_ood_arm(
        pub_eval_secs,
        ood_hybrid,
        tau_oof=cal_hybrid['tau_oof'],
        all_docs=pub_docs,
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=BOOT_SEED_HYBRID,
        mv149_tp_doc=mv149_tp_doc,
        mv148_scores=ood_fast_logits,
    )

    mean_fold_ms = float(np.mean(list(fold_latencies_ms.values()))) if fold_latencies_ms else 0.0
    ens_ms_per_doc = float(sum(fold_latencies_ms.values()))

    verdicts = evaluate_verdicts({
        'comp_xenc_top4_argmax_tau_oof': {
            'p_op': arm_standalone['p_op']['figure'],
            'r_exact': arm_standalone['r_exact']['figure'],
            'ff_clean_per_doc': arm_standalone['ff_clean_per_doc']['figure'],
            'delta_r_exact_ci_lo': arm_standalone['delta_r_exact_vs_mv149_qwen_top4_argmax_fixed_ge6']['ci_lo'],
            'ensemble_5fold_sum_ms_per_doc': ens_ms_per_doc,
        },
        'comp_xenc_mv148_hybrid_top4_argmax_tau_oof': {
            'p_op': arm_hybrid['p_op']['figure'],
            'r_exact': arm_hybrid['r_exact']['figure'],
            'ff_clean_per_doc': arm_hybrid['ff_clean_per_doc']['figure'],
            'delta_r_exact_ci_lo': arm_hybrid['delta_r_exact_vs_mv149_qwen_top4_argmax_fixed_ge6']['ci_lo'],
            'ensemble_5fold_sum_ms_per_doc': ens_ms_per_doc,
        },
    })

    # Descriptive diagnostics
    disc_desc_standalone = _compute_top4_diagnostics(
        disc_eval_secs, oof_standalone, disc_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED_DESC,
    )
    disc_desc_hybrid = _compute_top4_diagnostics(
        disc_eval_secs, oof_hybrid, disc_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED_DESC,
    )
    ood_desc_standalone = _compute_top4_diagnostics(
        pub_eval_secs, ood_standalone, pub_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED_DESC,
    )
    ood_desc_hybrid = _compute_top4_diagnostics(
        pub_eval_secs, ood_hybrid, pub_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED_DESC,
    )

    per_fold_ood: dict[str, dict[str, float | None]] = {}
    for k in range(N_FOLDS):
        fk_standalone = _standalone_scores_by_section(ood_comp_by_fold[k])
        fk_res = evaluate_ood_arm(
            pub_eval_secs,
            fk_standalone,
            tau_oof=cal_standalone['tau_oof'],
            all_docs=pub_docs,
            bootstrap_draws=100,
            bootstrap_seed=BOOT_SEED_DESC + k,
        )
        per_fold_ood[str(k)] = {
            'r_exact': fk_res['r_exact']['figure'],
            'p_op': fk_res['p_op']['figure'],
            'ff_clean_per_doc': fk_res['ff_clean_per_doc']['figure'],
            'ms_per_doc': fold_latencies_ms[str(k)],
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
        'bootstrap_draws': int(bootstrap_draws),
        'seeds': _seeds_dict(),
        'isolation': vf['isolation'],
        'counts': vf['counts'],
        'cloud_spend_usd': 0.0,
        'discovery_oof_calibration': {
            'comp_xenc_top4_argmax_tau_oof': cal_standalone,
            'comp_xenc_mv148_hybrid_top4_argmax_tau_oof': cal_hybrid,
        },
        'hybrid_3feature_full_discovery_fit': full_hybrid_fit,
        'mv149_baseline': mv149_baseline,
        'arms': {
            'comp_xenc_top4_argmax_tau_oof': arm_standalone,
            'comp_xenc_mv148_hybrid_top4_argmax_tau_oof': arm_hybrid,
        },
        'descriptive': {
            'discovery_oof_top4_standalone': disc_desc_standalone,
            'discovery_oof_top4_hybrid': disc_desc_hybrid,
            'public_ood_top4_standalone': ood_desc_standalone,
            'public_ood_top4_hybrid': ood_desc_hybrid,
            'per_fold_public_ood_standalone': per_fold_ood,
            'latency_ms_per_doc': {
                'per_fold': fold_latencies_ms,
                'single_fold_mean_ms_per_doc': round(mean_fold_ms, 3),
                'ensemble_5fold_sum_ms_per_doc': round(ens_ms_per_doc, 3),
                'mv149_qwen_ms_per_doc': mv149_baseline['mv149_qwen_ms_per_doc'],
            },
        },
        'verdicts': verdicts,
    }
    results_obj = json.loads(json.dumps(results_obj, allow_nan=False))
    mtm._atomic_json(res_path, results_obj)
    results_obj['results_sha256'] = mtm._sha256_file(res_path)
    return results_obj


# --- CLI --------------------------------------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            'MV-152 (D-186): Stage-1 comparative two-paragraph D-161-initialized ModernBERT-large '
            'cross-encoder + MV-148 top-4 fast fusion on Discovery 5-fold CV and Public OOD-01.'
        ),
    )
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('freeze', 'verify-freeze', 'train-fold', 'score'):
        sp = sub.add_parser(name)
        sp.add_argument('--out', type=Path, default=PRODUCTION.out)
        if name == 'verify-freeze':
            sp.add_argument('--allow-step2', action='store_true')
        if name == 'train-fold':
            sp.add_argument('--fold', type=int, required=True, choices=list(range(N_FOLDS)))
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
    elif args.cmd == 'train-fold':
        res = train_fold(at, fold=args.fold)
    else:
        res = score(at, bootstrap_draws=args.bootstrap_draws)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
