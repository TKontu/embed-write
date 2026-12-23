"""MV-151 (D-185): Stage-1 self-supervised fine-tuned ModernBERT-large cross-encoder for
cross-paragraph misplacement flagging and clean-section false-flag check on Discovery 5-fold CV
(24 docs) and external Public OOD-01 (40 docs).

Reuses pinned section, fold, isolation, bootstrap, and baseline reconstruction structures from
``experiments/d182_mv148_local_coherence_proposer.py`` (``MV-148``),
``experiments/d183_mv149_graded_two_layer_verify.py`` (``MV-149``),
``experiments/d119_mv122_production_checkpoint.py`` (``MV-122``),
``experiments/d112_g07_modernbert_xenc_rescue.py`` (``MV-112``), and
``experiments/d112_mv84_init_misplacement_detector.py`` (``MV-99``) without modifying any prior
module.

Strictly self-supervised / LLM-built and provisional (D-034, D-023, D-039, D-050, D-069, D-081,
D-102, D-161, D-176, D-179, D-180, D-181, D-182, D-183, D-184, D-185): ``$0.00`` USD, offline
local ``ModernBERT-large`` (``45bb4654a4d5aaff24dd11d4781fa46d39bf8c13``) on ``gpu.3090:1`` via
``gq``, zero LLM calls, locked private ``test_half`` (29 docs) and ``MV-33`` (7 docs) completely
untouched. No person judged a sentence, NOT a ``G-05`` pass, unwired by design, and changes no
flag, gate, or default.

Strict Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` NEVER load ``ModernBERT-large``
weights, NEVER import ``torch`` or ``transformers``, NEVER run any GPU fit or inference, NEVER
call any LLM, NEVER open or inspect any ``test_half`` or ``MV-33`` sentence text, and NEVER
compute, print, or report any real-data score, threshold, or overlap with planted labels. Step 1
writes strictly 1 private file: ``/work/embed-write/output/moves/mv151-r313/freeze.json``.

Caller: its own command line, unwired in product code by design::

    python -m experiments.d185_mv151_xenc_placement freeze
    python -m experiments.d185_mv151_xenc_placement verify-freeze [--allow-step2]
    python -m experiments.d185_mv151_xenc_placement train-fold --fold {0..4}
    python -m experiments.d185_mv151_xenc_placement eval-ood --fold {0..4}
    python -m experiments.d185_mv151_xenc_placement score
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
import time
from typing import Any, Callable, NamedTuple

import numpy as np

from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_g07_modernbert_xenc_rescue as mv112
from experiments import d112_mv84_init_misplacement_detector as mv99
from experiments import d112_structure_discovery as sd
from experiments import d119_mv122_production_checkpoint as mv122
from experiments import d173_mv131_paragraph_presence as d173
from experiments import d179_mv145_operational_placement_flagging as mv145
from experiments import d180_mv146_slow_placement_flagging as mv146
from experiments import d181_mv147_two_layer_placement_verify as mv147
from experiments import d182_mv148_local_coherence_proposer as mv148
from experiments import d183_mv149_graded_two_layer_verify as mv149
from experiments import move_tagger_multi as mtm

ROW = 'MV-151'
GATE = 'd185_mv151_xenc_placement'
DECISION = 'D-185'
VERSION = 'd185-mv151-xenc-placement-v1'
REPO = Path(__file__).resolve().parents[1]

MODEL_DIR = mv99.MODEL_DIR  # /work/embed-write-train/ModernBERT-large/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13
TRAIN_PYTHON = mv99.TRAIN_PYTHON  # /work/embed-write-train/venv/bin/python
MODERNBERT_LARGE_FILES = tuple(mv99.MODERNBERT_LARGE_FILES)

PUBLIC_SOURCES = mv146.PUBLIC_SOURCES
N_FOLDS = 5
TOP_K = 4
SLOT_BUCKETS = ('start', 'middle', 'end')

# Fine-tuning hyperparameters (D-185 frozen)
MAX_LENGTH = 512
EPOCHS = 5
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
GRAD_CLIP = 1.0
POS_WEIGHT_MAX = 20.0
INFER_BATCH_SIZE = 32

# Deterministic seeds
TRAIN_SEED_BASE = 151000  # fold k -> 151000 + k (151000..151004)
FOLD_SEEDS = tuple(TRAIN_SEED_BASE + k for k in range(N_FOLDS))
PAIR_GEN_SEED_BASE = 151010  # fold k -> 151010 + k
DISCOVERY_EVAL_SEED = 151020
BOOT_SEED_ALL = 151100
BOOT_SEED_TOP4 = 151101
BOOT_SEED_DESC = 151102
BOOTSTRAP_DRAWS = 2000

# Operational bars (D-185 frozen, unrounded)
G05_MIN_PRECISION = 0.70
G05_MIN_RECALL = 0.50
G05_MAX_FF_CLEAN_PER_DOC = 1.0
IMPROVES_MIN_RECALL = 0.35

PRIMARY_ARMS = (
    'xenc_all_argmax_tau_oof',
    'xenc_top4_argmax_tau_oof',
)

STEP1_FILES = frozenset({'freeze.json'})
STEP2_ALLOWED_TOP = frozenset({
    'freeze.json',
    'results.json',
    *(f'fold-{k}' for k in range(N_FOLDS)),
})
STEP2_ALLOWED_FOLD_FILES = frozenset({
    'model.safetensors',
    'train_meta.json',
    'oof_preds.json',
    'ood_preds.json',
})
STEP2_ALLOWED_FOLD_ATOMIC_PARTS = frozenset(
    f'{fname}.part' for fname in STEP2_ALLOWED_FOLD_FILES if fname.endswith('.json')
)

DEFAULT_EXPECTED_SHA256: dict[str, str] = {
    'modernbert_large/config.json': mv99.DEFAULT_EXPECTED_SHA256['modernbert_large']['config.json'],
    'modernbert_large/model.safetensors': mv99.DEFAULT_EXPECTED_SHA256['modernbert_large']['model.safetensors'],
    'modernbert_large/special_tokens_map.json': mv99.DEFAULT_EXPECTED_SHA256['modernbert_large']['special_tokens_map.json'],
    'modernbert_large/tokenizer.json': mv99.DEFAULT_EXPECTED_SHA256['modernbert_large']['tokenizer.json'],
    'modernbert_large/tokenizer_config.json': mv99.DEFAULT_EXPECTED_SHA256['modernbert_large']['tokenizer_config.json'],
    'mv84/sections_compat.jsonl': '276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1',
    'mv134/table-discovery.jsonl': '1c7eb69cb35ba4326d9809c795f2402a856661ad3163880ecc25afb64b1f3c9e',
    'ood01/sections.jsonl': '9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc',
    'mv134/table-public.jsonl': '665f29fd790b0f57d6f99db3c4a081fbbd0542ee23e7a547e8e09c9344bde2c7',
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
    'D-161, D-176, D-179, D-180, D-181, D-182, D-183, D-184, D-185): $0.00 USD, offline local '
    'ModernBERT-large (45bb4654a4d5aaff24dd11d4781fa46d39bf8c13) trained strictly on self-supervised '
    'cross-paragraph relocations from the 24 Discovery docs (5 verbatim doc-held-out folds) and '
    'evaluated zero-shot on the exact 40 Public OOD-01 docs (181 perturbed + 181 clean sections), '
    'zero LLM calls, locked private test_half (29 docs) and MV-33 (7 docs) completely untouched. '
    'No person judged a sentence, NOT a G-05 pass, unwired by design, and changes no flag, gate, or default.'
)

VERDICT_RULES = {
    'xenc_operational_verdict': {
        'xenc_clears_g05_bar': (
            'any primary arm (xenc_all_argmax_tau_oof or xenc_top4_argmax_tau_oof) on Public OOD-01 '
            'at Discovery-frozen tau_oof clears P_op >= 0.70 AND R_exact >= 0.50 AND FF_clean_per_doc <= 1.0'
        ),
        'xenc_improves_over_mv149': (
            'not xenc_clears_g05_bar AND any primary arm achieves P_op >= 0.70 AND '
            'FF_clean_per_doc <= 1.0 AND R_exact >= 0.35 AND paired delta_R_exact over MV-149 '
            'qwen_top4_argmax_fixed_ge6 (50/181 = 0.2762) has 95% CI lo > 0.0'
        ),
        'xenc_insufficient_for_g05': 'otherwise',
    },
}


class At(NamedTuple):
    """All pinned input and output paths for MV-151. Only ``out`` is ever written."""
    out: Path
    model_dir: Path
    mv84_sections: Path
    table_discovery: Path
    ood_sections: Path
    table_public: Path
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
    out=mv122.MOVES / 'mv151-r313',
    model_dir=MODEL_DIR,
    mv84_sections=mv122.MOVES / 'mv84-r313' / 'sections_compat.jsonl',
    table_discovery=mv122.MOVES / 'mv134-r313' / 'table-discovery.jsonl',
    ood_sections=Path('/work/embed-write/output/public-ood-eval/sections.jsonl'),
    table_public=mv122.MOVES / 'mv134-r313' / 'table-public.jsonl',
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


# --- Input formatting & deterministic self-supervised pair generation -------------------------------------------

def format_candidate_input(candidate_sentence: str, host_paragraph: list[str], candidate_pos: int) -> str:
    """Deterministically format candidate sentence ``s`` inside host paragraph ``P`` with ``s`` replaced by ``[SLOT]``."""
    if not isinstance(host_paragraph, list) or not host_paragraph:
        raise _refuse('host_paragraph must be a non-empty list of sentences')
    if not (0 <= int(candidate_pos) < len(host_paragraph)):
        raise _refuse(f'candidate_pos {candidate_pos} out of range for paragraph len {len(host_paragraph)}')
    cand = _norm_ws(candidate_sentence)
    parts: list[str] = []
    for idx, sent in enumerate(host_paragraph):
        parts.append('[SLOT]' if idx == int(candidate_pos) else _norm_ws(sent))
    para_str = ' '.join(parts)
    return f'[TARGET] {cand} [/TARGET] [PARAGRAPH] {para_str} [/PARAGRAPH]'


def generate_fold_training_pairs(
    sections: list[dict],
    *,
    val_fold: int,
    seed: int,
) -> list[dict]:
    """Deterministically build self-supervised cross-paragraph relocation training pairs strictly from ``fold != val_fold``.

    For each multi-paragraph section (``len(paragraphs) >= 2``) belonging to a training doc:
      - Negative (``label=0``): each native sentence in its true paragraph (replaced by ``[SLOT]``).
      - Positive (``label=1``): each sentence relocated to a deterministically chosen different paragraph
        ``p_dest != p_src`` at a deterministic ``insert_slot in 0..len(p_dest)`` (replaced by ``[SLOT]``).
    Zero same-paragraph positives; zero validation or Public OOD-01 documents ever enter training.
    """
    if not (0 <= int(val_fold) < N_FOLDS):
        raise _refuse(f'val_fold must be in 0..{N_FOLDS - 1}, got {val_fold}')

    train_secs = sorted(
        (s for s in sections if int(s['fold']) != int(val_fold) and len(s['paragraphs']) >= 2),
        key=lambda s: (str(s['doc']), str(s['section'])),
    )
    if not train_secs:
        raise _refuse(f'no multi-paragraph training sections for val_fold={val_fold}')

    rng = np.random.default_rng(int(seed))
    pairs: list[dict] = []
    for sec in train_secs:
        doc = str(sec['doc'])
        sec_id = str(sec['section'])
        fold = int(sec['fold'])
        paras: list[list[str]] = [list(p) for p in sec['paragraphs']]
        n_paras = len(paras)
        if n_paras < 2 or any(len(p) == 0 for p in paras):
            continue

        for p_src, src_para in enumerate(paras):
            other_paras = [p_i for p_i in range(n_paras) if p_i != p_src]
            for s_idx, sent_text in enumerate(src_para):
                # 1. Negative: native sentence in its true paragraph
                neg_text = format_candidate_input(sent_text, src_para, s_idx)
                pairs.append({
                    'doc': doc,
                    'section': sec_id,
                    'fold': fold,
                    'src_para_idx': p_src,
                    'host_para_idx': p_src,
                    'label': 0,
                    'text': neg_text,
                })

                # 2. Positive: sentence relocated into a different paragraph of the same section
                p_dest = other_paras[int(rng.integers(0, len(other_paras)))]
                dest_para = list(paras[p_dest])
                insert_slot = int(rng.integers(0, len(dest_para) + 1))
                host_with_intruder = dest_para[:insert_slot] + [sent_text] + dest_para[insert_slot:]
                pos_text = format_candidate_input(sent_text, host_with_intruder, insert_slot)
                pairs.append({
                    'doc': doc,
                    'section': sec_id,
                    'fold': fold,
                    'src_para_idx': p_src,
                    'host_para_idx': p_dest,
                    'label': 1,
                    'text': pos_text,
                })

    return pairs


# --- Pinned paths, code closure, isolation, and Step 1 blind freeze ---------------------------------------------

def _pinned_paths(at: At) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for fname in MODERNBERT_LARGE_FILES:
        out[f'modernbert_large/{fname}'] = Path(at.model_dir) / fname
    out.update({
        'mv84/sections_compat.jsonl': Path(at.mv84_sections),
        'mv134/table-discovery.jsonl': Path(at.table_discovery),
        'ood01/sections.jsonl': Path(at.ood_sections),
        'mv134/table-public.jsonl': Path(at.table_public),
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
        Path(mv149.__file__),
        Path(mv148.__file__),
        Path(mv147.__file__),
        Path(mv146.__file__),
        Path(mv145.__file__),
        Path(d173.__file__),
        Path(g05.__file__),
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


def _read_discovery_folds_structural(path: Path) -> dict[str, int]:
    """Read ONLY ``doc`` and ``fold`` from table-discovery.jsonl (NEVER reads role/marks/text)."""
    p = Path(path)
    if not p.is_file():
        raise _refuse(f'table-discovery.jsonl missing: {p}')
    fold_of_doc: dict[str, int] = {}
    with p.open('r', encoding='utf-8') as fh:
        for line_no, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            obj = json.loads(raw)
            doc = str(obj['doc'])
            fold = int(obj['fold'])
            if not (0 <= fold < N_FOLDS):
                raise _refuse(f'invalid fold {fold} at table-discovery.jsonl line {line_no}')
            if doc in fold_of_doc and fold_of_doc[doc] != fold:
                raise _refuse(f'inconsistent fold for discovery doc {doc!r}')
            fold_of_doc[doc] = fold
    if not fold_of_doc:
        raise _refuse('table-discovery.jsonl has no documents')
    return fold_of_doc


def _read_public_table_docs_structural(path: Path) -> set[str]:
    """Read ONLY ``doc`` and ``source`` from table-public.jsonl (NEVER reads role/marks/text)."""
    p = Path(path)
    if not p.is_file():
        raise _refuse(f'table-public.jsonl missing: {p}')
    docs: set[str] = set()
    with p.open('r', encoding='utf-8') as fh:
        for line_no, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            obj = json.loads(raw)
            if obj.get('source') not in PUBLIC_SOURCES:
                raise _refuse(f'non-public source in table-public.jsonl line {line_no}: {obj.get("source")!r}')
            docs.add(str(obj['doc']))
    if not docs:
        raise _refuse('table-public.jsonl has no documents')
    return docs


def _verify_inputs_blind(at: At) -> dict:
    """Strict Step 1 blind verification: raw-byte SHA-256 digests, isolation, and structural counts ONLY.

    NEVER loads ModernBERT-large weights, NEVER runs GPU fits, NEVER reads test_half/MV-33 text,
    and NEVER inspects real-data scores, labels, or planted-label overlaps.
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

    # Structural Discovery metadata (paragraph lengths + doc->fold ONLY; ZERO text, ZERO labels)
    disc_sec_lens, disc_sec_order = sd._read_structural_sections(at.mv84_sections, 'mv84/sections_compat.jsonl')
    disc_fold_of_doc = _read_discovery_folds_structural(at.table_discovery)
    disc_sec_docs = {d for d, _ in disc_sec_lens}
    disc_table_docs = set(disc_fold_of_doc.keys())
    if disc_sec_docs != disc_table_docs:
        raise _refuse(
            f'Discovery doc mismatch between sections_compat ({len(disc_sec_docs)}) and table-discovery ({len(disc_table_docs)})'
        )
    if set(disc_fold_of_doc.values()) != set(range(N_FOLDS)):
        raise _refuse(f'Discovery folds incomplete: {sorted(set(disc_fold_of_doc.values()))}')

    # Structural Public OOD-01 metadata (paragraph lengths + doc IDs ONLY)
    pub_sec_lens, _ = sd._read_structural_sections(at.ood_sections, 'ood01/sections.jsonl')
    pub_sec_docs = {d for d, _ in pub_sec_lens}
    pub_table_docs = _read_public_table_docs_structural(at.table_public)
    if pub_sec_docs != pub_table_docs:
        raise _refuse(
            f'Public OOD-01 doc mismatch between sections.jsonl ({len(pub_sec_docs)}) and table-public ({len(pub_table_docs)})'
        )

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

    # Exact deterministic Discovery fold & self-supervised training pair counts (from paragraph lengths ONLY)
    disc_multi_secs = [
        (key, disc_sec_lens[key])
        for key in disc_sec_order
        if len(disc_sec_lens[key]) >= 2 and all(plen > 0 for plen in disc_sec_lens[key])
    ]
    fold_summary: dict[str, dict[str, int]] = {}
    for f in range(N_FOLDS):
        val_docs = {d for d, df in disc_fold_of_doc.items() if df == f}
        tr_docs = {d for d, df in disc_fold_of_doc.items() if df != f}
        tr_secs = [lens for (d, _), lens in disc_multi_secs if d in tr_docs]
        va_secs = [lens for (d, _), lens in disc_multi_secs if d in val_docs]
        tr_sents = sum(sum(lens) for lens in tr_secs)
        va_sents = sum(sum(lens) for lens in va_secs)
        fold_summary[str(f)] = {
            'train_docs': len(tr_docs),
            'val_docs': len(val_docs),
            'train_multi_para_sections': len(tr_secs),
            'val_multi_para_sections': len(va_secs),
            'train_neg_pairs': tr_sents,
            'train_pos_pairs': tr_sents,
            'train_total_pairs': 2 * tr_sents,
            'val_eval_perturbed_sections': len(va_secs),
            'val_eval_clean_sections': len(va_secs),
            'val_eval_sentences_per_arm': va_sents,
        }

    # Public OOD-01 sentence count across the pinned 181 perturbed + 181 clean sections
    pub_eval_sents_per_arm = sum(
        sum(pub_sec_lens[(str(it['doc']), str(it['section']))])
        for it in mv146_pert
    )

    counts = {
        'discovery_docs': len(disc_table_docs),
        'discovery_folds': N_FOLDS,
        'discovery_total_sections': len(disc_sec_lens),
        'discovery_multi_para_sections': len(disc_multi_secs),
        'discovery_eval_perturbed_sections': len(disc_multi_secs),
        'discovery_eval_clean_sections': len(disc_multi_secs),
        'discovery_eval_sentences_per_arm': sum(sum(lens) for _, lens in disc_multi_secs),
        'discovery_folds_detail': fold_summary,
        'public_ood_docs': len(pub_sec_docs),
        'public_ood_docs_with_eval_sections': len(mv146_docs),
        'public_ood_perturbed_sections': len(mv146_pert),
        'public_ood_clean_sections': len(mv146_clean),
        'public_ood_eval_sentences_per_arm': pub_eval_sents_per_arm,
        'public_ood_mv148_top4_perturbed_candidates': m149_pert_cands,
        'public_ood_mv148_top4_clean_candidates': m149_clean_cands,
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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-151 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
            'PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze --out {out}'
        ),
        'train_folds_0_1_2': (
            '/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 45m -n "embed-write MV-151 Step 2 folds 0-2" -- '
            'bash -c \'set -euo pipefail; '
            'export PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 '
            'PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO '
            'LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none; '
            f'for f in 0 1 2; do {TRAIN_PYTHON} -m experiments.{GATE} train-fold --out {out} --fold "$f"; done\''
        ),
        'train_folds_3_4': (
            '/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 35m -n "embed-write MV-151 Step 2 folds 3-4" -- '
            'bash -c \'set -euo pipefail; '
            'export PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 '
            'PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO '
            'LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none; '
            f'for f in 3 4; do {TRAIN_PYTHON} -m experiments.{GATE} train-fold --out {out} --fold "$f"; done\''
        ),
        'score': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-151 Step 2 score" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
            'PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} score --out {out}'
        ),
        'verify_freeze_step2': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-151 verify-freeze step2" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
            'PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze --allow-step2 --out {out}'
        ),
    }


def _seeds_dict() -> dict[str, Any]:
    return {
        'train_fold_seeds': list(FOLD_SEEDS),
        'pair_gen_fold_seeds': [PAIR_GEN_SEED_BASE + k for k in range(N_FOLDS)],
        'discovery_eval_seed': DISCOVERY_EVAL_SEED,
        'boot_all': BOOT_SEED_ALL,
        'boot_top4': BOOT_SEED_TOP4,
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
        'input_format': '[TARGET] <s> [/TARGET] [PARAGRAPH] <P with s replaced by [SLOT]> [/PARAGRAPH]',
        'hyperparameters': {
            'num_labels': 1,
            'loss': 'BCEWithLogitsLoss',
            'max_length': MAX_LENGTH,
            'precision': 'bf16',
            'attn_implementation': 'sdpa',
            'optimizer': 'AdamW',
            'learning_rate': LEARNING_RATE,
            'weight_decay': WEIGHT_DECAY,
            'warmup_ratio': WARMUP_RATIO,
            'epochs': EPOCHS,
            'batch_size': BATCH_SIZE,
            'grad_clip': GRAD_CLIP,
            'pos_weight_max': POS_WEIGHT_MAX,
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
            'improves_min_recall': IMPROVES_MIN_RECALL,
        },
        'isolation': verified['isolation'],
        'counts': verified['counts'],
        'upstream_sha256': verified['upstream_sha256'],
        'code_sha256': _code_hashes(),
        'verdict_rules': VERDICT_RULES,
        'step2_commands': _step2_commands(Path(at.out)),
    }


def freeze(at: At = PRODUCTION) -> dict:
    """Execute MV-151 Step 1 blind freeze (pure CPU, ZERO weights loaded, ZERO GPU fits, 1 file only)."""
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
    """Fail-closed verification of MV-151 Step 1 freeze (pure CPU, ZERO weights loaded, ZERO GPU fits)."""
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
            fdir = out / f'fold-{k}'
            if fdir.exists():
                if not fdir.is_dir():
                    raise _refuse(f'fold-{k} must be a directory')
                f_entries = sorted(p.name for p in fdir.iterdir())
                bad = sorted(set(f_entries) - allowed_fold_files)
                if bad:
                    raise _refuse(f'unexpected file(s) in {fdir}: {bad}')

    stored = mtm._load_json(frz_path, 'mv151/freeze.json')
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

def _load_discovery_sections_with_text(sections_path: Path, table_path: Path) -> list[dict]:
    """Load Discovery multi-paragraph sections with text and doc folds (Step 2 only)."""
    fold_of_doc = _read_discovery_folds_structural(table_path)
    out: list[dict] = []
    with Path(sections_path).open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            obj = json.loads(raw)
            doc = str(obj['doc'])
            sec = str(obj['section'])
            paras = [list(p['frame']) for p in obj['paragraphs']]
            if len(paras) < 2 or any(len(p) == 0 for p in paras):
                continue
            out.append({
                'doc': doc,
                'section': sec,
                'fold': int(fold_of_doc[doc]),
                'paragraphs': paras,
            })
    out.sort(key=lambda s: (s['doc'], s['section']))
    return out


def _build_discovery_eval_sections(disc_sections: list[dict], *, seed: int = DISCOVERY_EVAL_SEED) -> list[dict]:
    """Deterministically build clean + perturbed Discovery evaluation sections with formatted inputs."""
    rng = np.random.default_rng(int(seed))
    eval_secs: list[dict] = []
    for sec_idx, sec in enumerate(disc_sections):
        doc = str(sec['doc'])
        sec_id = str(sec['section'])
        fold = int(sec['fold'])
        paras = [list(p) for p in sec['paragraphs']]
        n_paras = len(paras)

        # Clean version
        clean_sents: list[dict] = []
        d_idx = 0
        for p_idx, p_list in enumerate(paras):
            for s_pos, s_text in enumerate(p_list):
                d_idx += 1
                clean_sents.append({
                    'display_sid': f'S{d_idx}',
                    'display_pid': f'P{p_idx + 1}',
                    'text': format_candidate_input(s_text, p_list, s_pos),
                })
        eval_secs.append({
            'section_item_id': f'disc-c-{sec_idx:03d}',
            'doc_id': doc,
            'section': sec_id,
            'fold': fold,
            'is_perturbed': False,
            'planted_display_sid': None,
            'slot_bucket': None,
            'sentences': clean_sents,
        })

        # Perturbed version: remove (p_src, src_local_idx), insert into p_dest at insert_slot
        p_src = int(rng.integers(0, n_paras))
        src_local_idx = int(rng.integers(0, len(paras[p_src])))
        dest_cands = [p_i for p_i in range(n_paras) if p_i != p_src]
        p_dest = dest_cands[int(rng.integers(0, len(dest_cands)))]
        dest_len_before = len(paras[p_dest])
        insert_slot = int(rng.integers(0, dest_len_before + 1))
        slot_bucket = mv148._slot_bucket_for(insert_slot, dest_len_before)

        pert_paras = [list(p) for p in paras]
        moved = pert_paras[p_src].pop(src_local_idx)
        pert_paras[p_dest].insert(insert_slot, moved)

        pert_sents: list[dict] = []
        planted_sid: str | None = None
        d_idx = 0
        for p_idx, p_list in enumerate(pert_paras):
            for s_pos, s_text in enumerate(p_list):
                d_idx += 1
                sid = f'S{d_idx}'
                if p_idx == p_dest and s_pos == insert_slot:
                    planted_sid = sid
                pert_sents.append({
                    'display_sid': sid,
                    'display_pid': f'P{p_idx + 1}',
                    'text': format_candidate_input(s_text, p_list, s_pos),
                })
        if planted_sid is None:
            raise _refuse(f'failed to locate planted sentence in Discovery section {(doc, sec_id)}')
        eval_secs.append({
            'section_item_id': f'disc-p-{sec_idx:03d}',
            'doc_id': doc,
            'section': sec_id,
            'fold': fold,
            'is_perturbed': True,
            'planted_display_sid': planted_sid,
            'slot_bucket': slot_bucket,
            'sentences': pert_sents,
        })

    return eval_secs


def _build_public_eval_sections(at: At) -> list[dict]:
    """Build the exact 181 perturbed + 181 clean Public OOD-01 evaluation sections with MV-148 top-4 IDs."""
    pub_secs = mv146._load_public_sections(at.ood_sections)
    mv146_frz = mtm._load_json(at.mv146_freeze, 'mv146/freeze.json')
    mv149_frz = mtm._load_json(at.mv149_freeze, 'mv149/freeze.json')

    # Map (doc, section, is_perturbed) -> (section_item_id, ordered top4 display_sids)
    top4_by_key: dict[tuple[str, str, bool], tuple[str, list[str]]] = {}
    grouped_149: dict[tuple[str, str, bool], list[dict]] = {}
    for it in mv149_frz['main_items']:
        k = (str(it['doc_id']), str(it['section']), bool(it['is_perturbed']))
        grouped_149.setdefault(k, []).append(it)
    for k, items in grouped_149.items():
        items_sorted = sorted(items, key=lambda x: int(x['fast_rank']))
        top4_by_key[k] = (
            str(items_sorted[0]['section_item_id']),
            [str(x['candidate_display_sid']) for x in items_sorted],
        )

    pert_items = [it for it in mv146_frz['main_items'] if it.get('kind') == 'perturbed']
    pert_items.sort(key=lambda it: (str(it['doc']), str(it['section'])))

    eval_secs: list[dict] = []
    for it in pert_items:
        doc = str(it['doc'])
        sec_id = str(it['section'])
        full_paras = pub_secs[(doc, sec_id)]['paragraphs']
        p_src = int(it['orig_p_src'])
        src_local_idx = int(it['src_local_idx'])
        p_dest = int(it['orig_p_dest'])
        insert_slot = int(it['insert_slot'])
        slot_bucket = str(it['slot_bucket'])

        # Clean version
        clean_paras, _ = mv147._display_index_map(full_paras, relocation=None)
        clean_sec_item_id, clean_top4 = top4_by_key[(doc, sec_id, False)]
        clean_sents: list[dict] = []
        d_idx = 0
        for p_idx, p_list in enumerate(clean_paras):
            for s_pos, s_text in enumerate(p_list):
                d_idx += 1
                clean_sents.append({
                    'display_sid': f'S{d_idx}',
                    'display_pid': f'P{p_idx + 1}',
                    'text': format_candidate_input(s_text, p_list, s_pos),
                })
        eval_secs.append({
            'section_item_id': clean_sec_item_id,
            'doc_id': doc,
            'section': sec_id,
            'is_perturbed': False,
            'planted_display_sid': None,
            'slot_bucket': None,
            'top4_sids': clean_top4,
            'sentences': clean_sents,
        })

        # Perturbed version
        pert_paras, _ = mv147._display_index_map(
            full_paras, relocation=(p_src, src_local_idx, p_dest, insert_slot),
        )
        pert_sec_item_id, pert_top4 = top4_by_key[(doc, sec_id, True)]
        pert_sents: list[dict] = []
        d_idx = 0
        for p_idx, p_list in enumerate(pert_paras):
            for s_pos, s_text in enumerate(p_list):
                d_idx += 1
                pert_sents.append({
                    'display_sid': f'S{d_idx}',
                    'display_pid': f'P{p_idx + 1}',
                    'text': format_candidate_input(s_text, p_list, s_pos),
                })
        eval_secs.append({
            'section_item_id': pert_sec_item_id,
            'doc_id': doc,
            'section': sec_id,
            'is_perturbed': True,
            'planted_display_sid': str(it['planted_display_sid']),
            'slot_bucket': slot_bucket,
            'top4_sids': pert_top4,
            'sentences': pert_sents,
        })

    return eval_secs


# --- Step 2 GPU training & inference (NEVER called in Step 1) ---------------------------------------------------

def _score_eval_sections_with_fn(
    eval_secs: list[dict],
    score_texts_fn: Callable[[list[str]], np.ndarray],
) -> tuple[dict[str, dict[str, float]], float]:
    """Score every sentence across all eval sections; returns (probs_by_section, elapsed_seconds)."""
    flat_texts: list[str] = []
    flat_meta: list[tuple[str, str]] = []
    for sec in eval_secs:
        sid = str(sec['section_item_id'])
        for s in sec['sentences']:
            flat_texts.append(str(s['text']))
            flat_meta.append((sid, str(s['display_sid'])))

    t0 = time.perf_counter()
    probs = np.asarray(score_texts_fn(flat_texts), dtype=np.float64)
    elapsed = time.perf_counter() - t0
    if probs.shape != (len(flat_texts),) or not np.all(np.isfinite(probs)):
        raise _refuse('cross-encoder scorer returned invalid or non-finite probabilities')

    out: dict[str, dict[str, float]] = {}
    for (sec_id, disp_sid), p in zip(flat_meta, probs.tolist(), strict=True):
        out.setdefault(sec_id, {})[disp_sid] = float(p)
    return out, float(elapsed)


def _train_modernbert_fold(
    model_dir: Path,
    train_pairs: list[dict],
    *,
    fold: int,
    seed: int,
    save_path: Path,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
) -> tuple[Callable[[list[str]], np.ndarray], dict]:
    """Fine-tune local offline ModernBERT-large binary cross-encoder (Step 2 GPU only)."""
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_HUB_KERNELS='NO')
    import torch
    from safetensors.torch import save_file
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
    ).to(device)

    n_pos = sum(1 for ex in train_pairs if int(ex['label']) == 1)
    n_neg = len(train_pairs) - n_pos
    pos_weight_val = float(min(float(n_neg) / float(max(n_pos, 1)), float(POS_WEIGHT_MAX)))
    loss_fn = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=device),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    steps_per_epoch = max(1, math.ceil(len(train_pairs) / batch_size))
    total_updates = max(1, steps_per_epoch * epochs)
    warmup_updates = math.ceil(total_updates * WARMUP_RATIO)

    t0 = time.perf_counter()
    step_done = 0
    epoch_losses: list[float] = []
    ep_rng = random.Random(seed)
    for _ep in range(epochs):
        model.train()
        order = list(range(len(train_pairs)))
        ep_rng.shuffle(order)
        ep_vals: list[float] = []
        for start in range(0, len(order), batch_size):
            b_idx = order[start:start + batch_size]
            b_texts = [train_pairs[j]['text'] for j in b_idx]
            b_y = torch.tensor([float(train_pairs[j]['label']) for j in b_idx], dtype=torch.float32, device=device)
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
            loss = loss_fn(logits.float(), b_y)
            if not torch.isfinite(loss):
                raise RuntimeError(f'non-finite loss at fold={fold} step={step_done}: {loss.item()}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scale = mv112._cosine_warmup_lr_scale(step_done, total_updates, warmup_updates)
            for pg in opt.param_groups:
                pg['lr'] = float(LEARNING_RATE) * scale
            opt.step()
            ep_vals.append(float(loss.item()))
            step_done += 1
            del enc, b_y, logits, loss
        epoch_losses.append(float(np.mean(ep_vals)) if ep_vals else 0.0)

    train_seconds = time.perf_counter() - t0
    save_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    state_cpu = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state_cpu, str(save_path))
    del state_cpu, opt, loss_fn
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    model.eval()

    def _predict_probs(texts: list[str]) -> np.ndarray:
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
                probs = torch.sigmoid(logits.float()).detach().cpu().numpy().astype(np.float64)
                chunks.append(probs)
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float64)

    meta = {
        'fold': int(fold),
        'seed': int(seed),
        'device': str(device),
        'precision': 'bf16' if use_cuda else 'fp32',
        'epochs': int(epochs),
        'batch_size': int(batch_size),
        'n_train_pairs': len(train_pairs),
        'n_train_pos': n_pos,
        'n_train_neg': n_neg,
        'pos_weight': pos_weight_val,
        'epoch_losses': epoch_losses,
        'train_seconds': round(train_seconds, 3),
        'checkpoint_sha256': mtm._sha256_file(save_path),
    }
    return _predict_probs, meta


def _load_modernbert_scorer(model_dir: Path, ckpt_path: Path) -> Callable[[list[str]], np.ndarray]:
    """Load saved fold checkpoint for standalone OOD inference (Step 2 GPU only)."""
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_HUB_KERNELS='NO')
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    use_cuda = torch.cuda.is_available()
    device = torch.device('cuda' if use_cuda else 'cpu')
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir),
        num_labels=1,
        local_files_only=True,
        attn_implementation='sdpa',
    )
    state = load_file(str(ckpt_path))
    model.load_state_dict(state, strict=True)
    model = model.to(device)
    model.eval()

    def _predict_probs(texts: list[str]) -> np.ndarray:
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
                probs = torch.sigmoid(logits.float()).detach().cpu().numpy().astype(np.float64)
                chunks.append(probs)
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float64)

    return _predict_probs


def train_fold(
    at: At = PRODUCTION,
    *,
    fold: int,
    trainer_fn: Callable[..., tuple[Callable[[list[str]], np.ndarray], dict]] | None = None,
) -> dict:
    """Step 2: train fold ``k`` cross-encoder strictly on fold's training docs; write OOF + OOD predictions."""
    if not (0 <= int(fold) < N_FOLDS):
        raise _refuse(f'fold must be in 0..{N_FOLDS - 1}, got {fold}')
    vf = verify_freeze(at, allow_step2=True)

    disc_sections = _load_discovery_sections_with_text(at.mv84_sections, at.table_discovery)
    train_pairs = generate_fold_training_pairs(
        disc_sections, val_fold=fold, seed=PAIR_GEN_SEED_BASE + fold,
    )
    val_docs = {str(s['doc']) for s in disc_sections if int(s['fold']) == int(fold)}
    train_docs = {str(p['doc']) for p in train_pairs}
    if train_docs & val_docs:
        raise _refuse(f'fold {fold} doc leakage between train and val')

    pub_eval_secs = _build_public_eval_sections(at)
    pub_docs = {str(s['doc_id']) for s in pub_eval_secs}
    if train_docs & pub_docs:
        raise _refuse(f'fold {fold} doc leakage into Public OOD-01')

    fold_dir = Path(at.out) / f'fold-{fold}'
    fold_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    ckpt_path = fold_dir / 'model.safetensors'

    seed = TRAIN_SEED_BASE + int(fold)
    if trainer_fn is not None:
        score_fn, train_meta = trainer_fn(
            at.model_dir, train_pairs, fold=fold, seed=seed, save_path=ckpt_path,
        )
    else:
        score_fn, train_meta = _train_modernbert_fold(
            at.model_dir, train_pairs, fold=fold, seed=seed, save_path=ckpt_path,
        )

    disc_eval_all = _build_discovery_eval_sections(disc_sections, seed=DISCOVERY_EVAL_SEED)
    disc_eval_val = [s for s in disc_eval_all if int(s['fold']) == int(fold)]
    oof_probs, oof_secs = _score_eval_sections_with_fn(disc_eval_val, score_fn)
    ood_probs, ood_secs = _score_eval_sections_with_fn(pub_eval_secs, score_fn)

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
        'probs': oof_probs,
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
        'probs': ood_probs,
    }
    mtm._atomic_json(fold_dir / 'train_meta.json', train_meta_full)
    mtm._atomic_json(fold_dir / 'oof_preds.json', oof_payload)
    mtm._atomic_json(fold_dir / 'ood_preds.json', ood_payload)
    return {
        'ok': True,
        'fold': int(fold),
        'train_seconds': train_meta_full.get('train_seconds'),
        'oof_infer_seconds': round(oof_secs, 4),
        'ood_infer_seconds': round(ood_secs, 4),
        'ood_ms_per_doc': round(ood_ms_per_doc, 3),
    }


def eval_ood(
    at: At = PRODUCTION,
    *,
    fold: int,
    scorer_fn: Callable[[list[str]], np.ndarray] | None = None,
) -> dict:
    """Step 2: standalone Public OOD-01 inference from saved fold ``k`` checkpoint."""
    if not (0 <= int(fold) < N_FOLDS):
        raise _refuse(f'fold must be in 0..{N_FOLDS - 1}, got {fold}')
    vf = verify_freeze(at, allow_step2=True)
    fold_dir = Path(at.out) / f'fold-{fold}'
    ckpt_path = fold_dir / 'model.safetensors'
    if scorer_fn is None and not ckpt_path.is_file():
        raise _refuse(f'fold-{fold} checkpoint missing: {ckpt_path}')

    pub_eval_secs = _build_public_eval_sections(at)
    pub_docs = {str(s['doc_id']) for s in pub_eval_secs}
    fn = scorer_fn if scorer_fn is not None else _load_modernbert_scorer(at.model_dir, ckpt_path)
    ood_probs, ood_secs = _score_eval_sections_with_fn(pub_eval_secs, fn)
    ood_ms_per_doc = (1000.0 * ood_secs / len(pub_docs)) if pub_docs else 0.0

    ood_payload = {
        'row': ROW,
        'gate': GATE,
        'freeze_sha256': vf['freeze_sha256'],
        'fold': int(fold),
        'n_sections': len(pub_eval_secs),
        'n_docs': len(pub_docs),
        'infer_seconds': round(ood_secs, 4),
        'ms_per_doc': round(ood_ms_per_doc, 3),
        'probs': ood_probs,
    }
    mtm._atomic_json(fold_dir / 'ood_preds.json', ood_payload)
    return {
        'ok': True,
        'fold': int(fold),
        'n_sections': len(pub_eval_secs),
        'ood_infer_seconds': round(ood_secs, 4),
        'ood_ms_per_doc': round(ood_ms_per_doc, 3),
    }


# --- Calibration, scoring, paired bootstrap deltas, and verdicts ------------------------------------------------

def _section_argmax_from_probs(
    sec: dict,
    sec_probs: dict[str, float],
    *,
    restrict_to_top4: bool,
) -> tuple[str | None, float]:
    """Return (best_display_sid, best_prob) with deterministic tie-breaking by ascending sentence number."""
    if restrict_to_top4:
        top4 = sec.get('top4_sids')
        if not top4:
            raise _refuse(
                f"restrict_to_top4=True requires non-empty top4_sids for section {sec.get('section_item_id')!r}"
            )
        allowed = list(top4)
    elif sec.get('sentence_ids'):
        allowed = list(sec['sentence_ids'])
    else:
        allowed = [str(s['display_sid']) for s in sec.get('sentences') or []]

    best_sid: str | None = None
    best_prob = -1.0
    for idx, sid in enumerate(allowed):
        if sid not in sec_probs:
            continue
        p = float(sec_probs[sid])
        if not math.isfinite(p):
            continue
        if best_sid is None or p > best_prob:
            best_sid = sid
            best_prob = p
    return best_sid, best_prob


def calibrate_tau_oof(
    sections: list[dict],
    probs_by_section: dict[str, dict[str, float]],
    *,
    n_docs: int,
    restrict_to_top4: bool,
) -> dict:
    """Calibrate single operational threshold ``tau_oof`` strictly on Discovery 5-fold OOF.

    Maximizes Discovery OOF ``R_exact`` subject to ``P_op >= 0.70`` and ``FF_clean/doc <= 1.0``.
    Fallback (recorded explicitly with ``used_fallback=True``): highest-``P_op`` threshold with
    ``FF_clean/doc <= 1.0`` (tie-break: higher ``R_exact``, lower ``FF_clean/doc``, higher ``tau``).
    """
    argmax_rows: list[tuple[bool, str | None, str | None, float]] = []
    cand_taus: set[float] = {1.0 + 1e-9}
    n_pert = 0
    for sec in sections:
        sid = str(sec['section_item_id'])
        best_sid, best_p = _section_argmax_from_probs(
            sec, probs_by_section.get(sid) or {}, restrict_to_top4=restrict_to_top4,
        )
        is_p = bool(sec['is_perturbed'])
        if is_p:
            n_pert += 1
        if best_sid is not None:
            cand_taus.add(best_p)
        argmax_rows.append((is_p, sec.get('planted_display_sid'), best_sid, best_p))

    feasible: list[tuple[float, float, float, float, int, int, int]] = []
    fallback: list[tuple[float, float, float, float, int, int, int]] = []

    for tau in sorted(cand_taus):
        tp = 0
        fp_clean = 0
        fp_wrong = 0
        for is_p, planted, best_sid, best_p in argmax_rows:
            if best_sid is None or best_p < tau:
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


def _compute_sentence_level_diagnostics(
    sections: list[dict],
    probs_by_section: dict[str, dict[str, float]],
    all_docs: list[str],
    *,
    bootstrap_draws: int,
    bootstrap_seed: int,
) -> dict:
    """Compute sentence-level PR-AUC, ROC-AUC, P@R50, and FF/doc@R50 on perturbed sections."""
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
        sp = probs_by_section.get(sid) or {}
        sids = sec.get('sentence_ids') or [str(s['display_sid']) for s in sec.get('sentences') or []]
        for s_id in sids:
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

    # P@R50 and FF/doc@R50 at exact empirical R>=0.50 cutoff
    pos_scores = np.sort(scores[y == 1])[::-1]
    if len(pos_scores) > 0:
        k50 = max(1, math.ceil(0.50 * len(pos_scores)))
        tau_r50 = float(pos_scores[min(k50 - 1, len(pos_scores) - 1)])
        flagged = scores >= tau_r50
        tp = int(np.sum(flagged & (y == 1)))
        fp = int(np.sum(flagged & (y == 0)))
        p_at_r50 = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        ff_at_r50 = (fp / n_docs) if n_docs > 0 else 0.0
    else:
        p_at_r50 = 0.0
        ff_at_r50 = 0.0

    return {
        'pr_auc': pr_ci,
        'roc_auc': roc_ci,
        'precision_at_r50': float(p_at_r50),
        'ff_per_doc_at_r50': float(ff_at_r50),
        'n_sentences': len(scores),
        'n_positives': int(np.sum(y == 1)),
    }


def evaluate_ood_arm(
    sections: list[dict],
    probs_by_section: dict[str, dict[str, float]],
    *,
    tau_oof: float,
    all_docs: list[str],
    restrict_to_top4: bool,
    bootstrap_draws: int,
    bootstrap_seed: int,
    mv149_tp_doc: np.ndarray | None = None,
    mv148_scores: dict[str, dict[str, float]] | None = None,
) -> dict:
    """Evaluate one operational arm on Public OOD-01 with whole-document cluster bootstrap and paired deltas."""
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

    # For paired delta PR-AUC vs MV-148 on perturbed sentences
    sent_xenc: list[float] = []
    sent_mv148: list[float] = []
    sent_y: list[int] = []
    sent_doc_idx: list[int] = []

    for sec in sections:
        sid = str(sec['section_item_id'])
        d_i = doc_to_idx[str(sec['doc_id'])]
        sp = probs_by_section.get(sid) or {}
        best_sid, best_p = _section_argmax_from_probs(sec, sp, restrict_to_top4=restrict_to_top4)
        flagged = (best_sid is not None) and (best_p >= float(tau_oof))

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

            if mv148_scores is not None and sid in mv148_scores:
                m_sp = mv148_scores[sid]
                planted = str(sec['planted_display_sid'])
                for s_id, m_val in m_sp.items():
                    if s_id in sp:
                        sent_xenc.append(float(sp[s_id]))
                        sent_mv148.append(float(m_val))
                        sent_y.append(1 if s_id == planted else 0)
                        sent_doc_idx.append(d_i)
        else:
            if flagged:
                fp_clean_doc[d_i] += 1.0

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
        'restrict_to_top4': bool(restrict_to_top4),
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

    if sent_xenc:
        arr_x = np.asarray(sent_xenc, dtype=np.float64)
        arr_m = np.asarray(sent_mv148, dtype=np.float64)
        arr_y = np.asarray(sent_y, dtype=np.int8)
        arr_d = np.asarray(sent_doc_idx, dtype=np.int64)
        pr_x = g05.compute_pr_auc(arr_x, arr_y)
        pr_m = g05.compute_pr_auc(arr_m, arr_y)
        fig_d = (float(pr_x) - float(pr_m)) if (pr_x is not None and pr_m is not None) else None
        boots_d: list[float] = []
        for r_i in range(weights.shape[0]):
            item_w = weights[r_i, arr_d]
            bx = g05.compute_pr_auc(arr_x, arr_y, item_w)
            bm = g05.compute_pr_auc(arr_m, arr_y, item_w)
            if bx is not None and bm is not None:
                boots_d.append(float(bx) - float(bm))
        out['delta_pr_auc_vs_mv148_local_coherence_full'] = g05._summarize_boot_vals(fig_d, boots_d, n_docs)

    return out


def evaluate_verdicts(arm_summaries: dict[str, dict]) -> dict[str, str]:
    """Apply exhaustive pre-registered D-185 verdict in strict order (unrounded, fail-closed on NaN/None)."""
    def _ge(val: object, bar: float) -> bool:
        return _is_finite_num(val) and float(val) >= bar

    def _le(val: object, bar: float) -> bool:
        return _is_finite_num(val) and float(val) <= bar

    def _gt(val: object, bar: float) -> bool:
        return _is_finite_num(val) and float(val) > bar

    clears_g05 = False
    improves_mv149 = False
    for name in PRIMARY_ARMS:
        m = arm_summaries.get(name) or {}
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
        verdict = 'xenc_clears_g05_bar'
    elif improves_mv149:
        verdict = 'xenc_improves_over_mv149'
    else:
        verdict = 'xenc_insufficient_for_g05'
    return {'xenc_operational_verdict': verdict}


def _reconstruct_mv149_qwen_baseline_per_doc(at: At, all_docs: list[str]) -> tuple[np.ndarray, dict]:
    """Reconstruct per-doc TP vector for audited MV-149 qwen_top4_argmax_fixed_ge6 and verify exact parity."""
    m149_frz = mtm._load_json(at.mv149_freeze, 'mv149/freeze.json')
    m149_res = mtm._load_json(at.mv149_results, 'mv149/results.json')
    m149_q_recs = mv149._load_reads_jsonl(at.mv149_qwen_reads, d173.MODELS['qwen'])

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
        d_id = str(sec['doc_id'])
        if d_id not in doc_to_idx:
            raise _refuse(f'MV-149 doc {d_id!r} not in Public OOD-01 docs')
        flagged, cand_sid, _ = m149_dec.get(sec['section_item_id'], (False, None, None))
        if flagged and cand_sid == sec['planted_display_sid']:
            tp_doc[doc_to_idx[d_id]] += 1.0

    rec_tp = int(tp_doc.sum())
    want_arm = ((m149_res.get('arms') or {}).get('qwen_top4_argmax_fixed_ge6') or {})
    want_tp = (want_arm.get('counts') or {}).get('tp')
    want_r = (want_arm.get('r_exact') or {}).get('figure')
    if want_tp is not None and rec_tp != int(want_tp):
        raise _refuse(f'MV-149 TP parity mismatch: {rec_tp} != {want_tp}')
    rec_r = (rec_tp / n_pert_total) if n_pert_total > 0 else 0.0
    if want_r is not None and abs(rec_r - float(want_r)) > 1e-12:
        raise _refuse(f'MV-149 R_exact parity mismatch: {rec_r} != {want_r}')

    mv149_q_secs = sum(float(r.get('seconds') or 0.0) for r in m149_q_recs.values())
    return tp_doc, {
        'qwen_top4_argmax_fixed_ge6_tp': rec_tp,
        'qwen_top4_argmax_fixed_ge6_n_perturbed': n_pert_total,
        'qwen_top4_argmax_fixed_ge6_r_exact': rec_r,
        'mv149_qwen_total_seconds': round(mv149_q_secs, 3),
        'mv149_qwen_ms_per_doc': round((1000.0 * mv149_q_secs / len(all_docs)) if all_docs else 0.0, 3),
    }


def _reconstruct_mv148_public_scores(at: At, pub_eval_secs: list[dict]) -> dict[str, dict[str, float]] | None:
    """Reconstruct MV-148 fast_local_coherence_logistic scores on Public OOD-01 perturbed sections (Step 2 only)."""
    m148_res = mtm._load_json(at.mv148_results, 'mv148/results.json')
    frozen_fit = (
        ((m148_res.get('splits') or {}).get('public_ood') or {}).get('frozen_transfer_fits') or {}
    ).get('fast_local_coherence_logistic')
    if not isinstance(frozen_fit, dict) or 'w' not in frozen_fit:
        return None
    loading_at = mv149._to_mv147_at_for_loading(mv149.PRODUCTION)
    pub_records = mv147._load_public_feature_records(loading_at)
    eligible_sections, _ = mv145._build_aligned_eligible(pub_records)
    pub_pert = mv148.build_public_perturbed_sections_from_mv146(
        eligible_sections, at.mv146_freeze, at.ood_sections,
    )
    sec_id_by_key = {
        (str(s['doc_id']), str(s['section'])): str(s['section_item_id'])
        for s in pub_eval_secs
        if s['is_perturbed']
    }
    out: dict[str, dict[str, float]] = {}
    for psec in pub_pert:
        skey = (str(psec['sec_key'][0]), str(psec['sec_key'][1]))
        sec_item_id = sec_id_by_key[skey]
        sf = mv148.extract_section_features(psec['pert_paras'])
        sc = mv145._predict_fast_logistic(frozen_fit, sf['X'])
        out[sec_item_id] = {
            f'S{int(d_idx) + 1}': float(val)
            for d_idx, val in zip(sf['sent_indices'], sc.tolist(), strict=True)
        }
    return out


def score(
    at: At = PRODUCTION,
    *,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    mv148_scores_override: dict[str, dict[str, float]] | None = None,
) -> dict:
    """Step 2 pure CPU scoring: calibrate tau_oof on Discovery OOF, evaluate 5-fold ensemble on Public OOD-01."""
    vf = verify_freeze(at, allow_step2=True)
    out = Path(at.out)
    res_path = out / 'results.json'

    oof_by_section: dict[str, dict[str, float]] = {}
    ood_by_fold: dict[int, dict[str, dict[str, float]]] = {}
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
        oof_by_section.update(oof_obj['probs'])
        ood_by_fold[k] = ood_obj['probs']
        fold_latencies_ms[str(k)] = float(ood_obj.get('ms_per_doc') or 0.0)

    disc_sections = _load_discovery_sections_with_text(at.mv84_sections, at.table_discovery)
    disc_eval_secs = _build_discovery_eval_sections(disc_sections, seed=DISCOVERY_EVAL_SEED)
    disc_docs = sorted({str(s['doc_id']) for s in disc_eval_secs})

    pub_eval_secs = _build_public_eval_sections(at)
    pub_docs = sorted({str(s['doc_id']) for s in pub_eval_secs})

    # 5-fold mean probability ensemble on Public OOD-01
    ens_ood_probs: dict[str, dict[str, float]] = {}
    for sec in pub_eval_secs:
        sid = str(sec['section_item_id'])
        ens_ood_probs[sid] = {}
        for s in sec['sentences']:
            disp_sid = str(s['display_sid'])
            vals = [float(ood_by_fold[k][sid][disp_sid]) for k in range(N_FOLDS)]
            ens_ood_probs[sid][disp_sid] = float(np.mean(vals))

    # Calibrate tau_oof strictly on Discovery 5-fold OOF (zero Public OOD-01 peeking).
    # Discovery eval sections are text-only and do not carry MV-148 top-4 lists, so
    # xenc_top4_argmax_tau_oof explicitly shares cal_all['tau_oof'] (strictly conservative
    # on clean sections and zero Public OOD-01 peeking).
    cal_all = calibrate_tau_oof(disc_eval_secs, oof_by_section, n_docs=len(disc_docs), restrict_to_top4=False)
    cal_all['tau_oof_source'] = 'xenc_all_discovery_oof'
    cal_top4 = {
        **cal_all,
        'tau_oof_source': 'shared_from_xenc_all_discovery_oof',
    }

    mv149_tp_doc, mv149_baseline = _reconstruct_mv149_qwen_baseline_per_doc(at, pub_docs)
    mv148_scores = (
        mv148_scores_override
        if mv148_scores_override is not None
        else _reconstruct_mv148_public_scores(at, pub_eval_secs)
    )

    arm_all = evaluate_ood_arm(
        pub_eval_secs,
        ens_ood_probs,
        tau_oof=cal_all['tau_oof'],
        all_docs=pub_docs,
        restrict_to_top4=False,
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=BOOT_SEED_ALL,
        mv149_tp_doc=mv149_tp_doc,
        mv148_scores=mv148_scores,
    )
    arm_all['tau_oof_source'] = cal_all['tau_oof_source']
    arm_top4 = evaluate_ood_arm(
        pub_eval_secs,
        ens_ood_probs,
        tau_oof=cal_top4['tau_oof'],
        all_docs=pub_docs,
        restrict_to_top4=True,
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=BOOT_SEED_TOP4,
        mv149_tp_doc=mv149_tp_doc,
        mv148_scores=mv148_scores,
    )
    arm_top4['tau_oof_source'] = cal_top4['tau_oof_source']

    verdicts = evaluate_verdicts({
        'xenc_all_argmax_tau_oof': {
            'p_op': arm_all['p_op']['figure'],
            'r_exact': arm_all['r_exact']['figure'],
            'ff_clean_per_doc': arm_all['ff_clean_per_doc']['figure'],
            'delta_r_exact_ci_lo': arm_all['delta_r_exact_vs_mv149_qwen_top4_argmax_fixed_ge6']['ci_lo'],
        },
        'xenc_top4_argmax_tau_oof': {
            'p_op': arm_top4['p_op']['figure'],
            'r_exact': arm_top4['r_exact']['figure'],
            'ff_clean_per_doc': arm_top4['ff_clean_per_doc']['figure'],
            'delta_r_exact_ci_lo': arm_top4['delta_r_exact_vs_mv149_qwen_top4_argmax_fixed_ge6']['ci_lo'],
        },
    })

    # Descriptive diagnostics
    disc_desc = _compute_sentence_level_diagnostics(
        disc_eval_secs, oof_by_section, disc_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED_DESC,
    )
    ood_desc = _compute_sentence_level_diagnostics(
        pub_eval_secs, ens_ood_probs, pub_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=BOOT_SEED_DESC,
    )

    per_fold_ood: dict[str, dict[str, float | None]] = {}
    for k in range(N_FOLDS):
        fk_res = evaluate_ood_arm(
            pub_eval_secs,
            ood_by_fold[k],
            tau_oof=cal_all['tau_oof'],
            all_docs=pub_docs,
            restrict_to_top4=False,
            bootstrap_draws=100,
            bootstrap_seed=BOOT_SEED_DESC + k,
        )
        per_fold_ood[str(k)] = {
            'r_exact': fk_res['r_exact']['figure'],
            'p_op': fk_res['p_op']['figure'],
            'ff_clean_per_doc': fk_res['ff_clean_per_doc']['figure'],
            'ms_per_doc': fold_latencies_ms[str(k)],
        }

    mean_fold_ms = float(np.mean(list(fold_latencies_ms.values()))) if fold_latencies_ms else 0.0
    ens_ms_per_doc = float(sum(fold_latencies_ms.values()))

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
            'xenc_all_argmax_tau_oof': cal_all,
            'xenc_top4_argmax_tau_oof': cal_top4,
        },
        'mv149_baseline': mv149_baseline,
        'arms': {
            'xenc_all_argmax_tau_oof': arm_all,
            'xenc_top4_argmax_tau_oof': arm_top4,
        },
        'descriptive': {
            'discovery_oof_sentence_metrics': disc_desc,
            'public_ood_sentence_metrics': ood_desc,
            'per_fold_public_ood_all_argmax': per_fold_ood,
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
            'MV-151 (D-185): Stage-1 self-supervised fine-tuned ModernBERT-large cross-encoder '
            'for cross-paragraph misplacement flagging on Discovery 5-fold CV and Public OOD-01.'
        ),
    )
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('freeze', 'verify-freeze', 'train-fold', 'eval-ood', 'score'):
        sp = sub.add_parser(name)
        sp.add_argument('--out', type=Path, default=PRODUCTION.out)
        if name == 'verify-freeze':
            sp.add_argument('--allow-step2', action='store_true')
        if name in ('train-fold', 'eval-ood'):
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
    elif args.cmd == 'eval-ood':
        res = eval_ood(at, fold=args.fold)
    else:
        res = score(at, bootstrap_draws=args.bootstrap_draws)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
