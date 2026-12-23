"""MV-153 (D-187): Stage-1 D-161 Missing-Move Operational Check on Discovery 5-fold CV (24 docs)
and external Public OOD-01 (40 docs).

Reuses pinned section, fold, isolation, logistic-regression, tie-group PR/ROC-AUC, and
whole-document cluster-bootstrap primitives from ``experiments/d112_missing_move_discovery.py``,
``experiments/d112_5x_g05_operational_discovery.py``, ``experiments/d112_placement_discovery.py``,
``experiments/d112_structure_discovery.py``, ``experiments/d176_mv142_d161_structure_placement.py``,
``experiments/d177_mv143_hybrid_placement.py``, and ``experiments/d119_mv122_production_checkpoint.py``
without modifying any prior module.

Note on frozen D-161 mark schema: the 8 trained binary mark heads in pinned ``MV-135`` OOF and
``MV-141`` production serve bundle are ``mv141.MARKS`` (``hedged``, ``cites_source``, ``quantified``,
``evaluative``, ``comparative_or_contrastive``, ``causal_or_explanatory``,
``signposting_or_metadiscourse``, ``states_own_conclusion``).

Strictly LLM-built and provisional (D-187, D-186, D-034, D-023, D-039, D-050, D-069, D-081,
D-161, D-171, D-176): no person judged a sentence, NOT a ``G-05`` pass, changes no flag/gate/default,
pure CPU only, ``$0.00`` USD, zero GPU fits, zero LLM/network calls, and locked private ``test_half``
(29 docs) and ``MV-33`` (7 docs) are completely untouched.

Strict Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash pinned upstream
files as raw bytes and verify structural metadata, NPZ array headers (shape/dtype only), string
key alignment counts, table bounds (``discovery_table_oob = 0``, ``public_table_oob = 0``), and
6-pair document-ID isolation. They NEVER read or aggregate real role/mark labels, model
probability values, or embedding float values, and NEVER call ``numpy.load``. Step 1 writes
strictly 1 private file: ``/work/embed-write/output/moves/mv153-r313/freeze.json``.

Caller: its own command line, unwired in product code by design::

    python -m experiments.d187_mv153_d161_missing_move freeze
    python -m experiments.d187_mv153_d161_missing_move verify-freeze [--allow-step2]
    python -m experiments.d187_mv153_d161_missing_move run

Memory: O(N) over 6,037 discovery + 3,360 public sentences (<150 MB RAM); Woodbury/Cholesky
Newton-IRLS on N <= 327 sections per fold.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np

from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_missing_move_discovery as mm
from experiments import d112_placement_discovery as pd
from experiments import d112_structure_discovery as sd
from experiments import d119_mv122_production_checkpoint as mv122
from experiments import d171_mv141_prod_ood_check as mv141
from experiments import d176_mv142_d161_structure_placement as mv142
from experiments import d177_mv143_hybrid_placement as mv143
from experiments import move_tagger_multi as mtm

ROW = 'MV-153'
GATE = 'd187_mv153_d161_missing_move'
DECISION = 'D-187'
VERSION = 'd187-mv153-d161-missing-move-v1'
REPO = Path(__file__).resolve().parents[1]

ROLE_CLASSES = tuple(mv122.ROLE_CLASSES)
SUBSTANTIVE_ROLES = ROLE_CLASSES[:8]
OTHER_ROLE_IDX = 8
MARKS = tuple(mv141.MARKS)
NUM_ROLES = len(ROLE_CLASSES)
NUM_SUBSTANTIVE = len(SUBSTANTIVE_ROLES)
NUM_MARKS = len(MARKS)
N_FOLDS = 5
DEFAULT_BGE_DIM = mv143.DEFAULT_BGE_DIM

BOOTSTRAP_DRAWS = 2000
TIE_ATOL = 1e-12
NORM_ATOL = 1e-12
STD_ATOL = 1e-12
LOGISTIC_GTOL = 1e-12
LOGISTIC_MAX_ITER = 100
LAMBDA_LEN = 1.0
LAMBDA_MOVE = 1.0
LAMBDA_TOPIC = 10.0
HYBRID_W_GRID = tuple(round(0.05 * i, 2) for i in range(21))

G05_MIN_PRECISION = 0.70
G05_MIN_RECALL = 0.50
G05_PARTIAL_MIN_RECALL = 0.25
G05_MAX_FF_PER_DOC = 1.0
BEYOND_TOPIC_MIN_DELTA = 0.02

# Deterministic seeds (153100-153400)
DISCOVERY_OP_BOOT_SEED = 153100
DISCOVERY_TASK_A_BOOT_SEED = 153150
DISCOVERY_TASK_B_BOOT_SEED = 153200
PUBLIC_OP_BOOT_SEED = 153300
PUBLIC_TASK_A_BOOT_SEED = 153350
PUBLIC_TASK_B_BOOT_SEED = 153400

MODEL_ARMS = (
    'length_base_rate',
    'bge_topic',
    'd161_move_cooc',
    'd161_move_plus_marks',
    'hybrid_oof',
)
BASE_LOGISTIC_ARMS = (
    'length_base_rate',
    'bge_topic',
    'd161_move_cooc',
    'd161_move_plus_marks',
)
D161_VERDICT_ARMS = (
    'd161_move_cooc',
    'd161_move_plus_marks',
    'hybrid_oof',
)
PAIRED_DIFF_SPECS = (
    ('d161_move_plus_marks_minus_bge_topic', 'd161_move_plus_marks', 'bge_topic'),
    ('hybrid_oof_minus_bge_topic', 'hybrid_oof', 'bge_topic'),
    ('d161_move_cooc_minus_length_base_rate', 'd161_move_cooc', 'length_base_rate'),
    ('d161_move_plus_marks_minus_length_base_rate', 'd161_move_plus_marks', 'length_base_rate'),
    ('hybrid_oof_minus_length_base_rate', 'hybrid_oof', 'length_base_rate'),
    ('d161_move_plus_marks_minus_d161_move_cooc', 'd161_move_plus_marks', 'd161_move_cooc'),
)

STEP1_FILES = frozenset({'freeze.json'})
STEP2_ALLOWED_FILES = frozenset({'freeze.json', 'results.json'})

DEFAULT_EXPECTED_SHA256: dict[str, str] = {
    **mv143.DEFAULT_EXPECTED_SHA256,
    'mv142/freeze.json': 'a7b6c48e6013e0352b958f44520d25e62327ebfd633a1b68c164af4ad00549ec',
    'mv135/freeze.json': '732147ff3847d3e52c49443611fc06f65ef64f031ac11af7651fed9b71b9e43f',
    'mv141/freeze.json': '384730648863c4470fd6d1c31e6246bb9e2eec44a21a096bc884c417f8e61d94',
}

DISCLAIMER = (
    'LLM-built and provisional (D-187, D-186, D-034, D-023, D-039, D-050, D-069, D-081, D-161, '
    'D-171, D-176): both Discovery and Public OOD-01 reference roles are two local language models '
    'agreeing (MV-134), student 9-head role+mark predictions come from MV-135 5-fold OOF and MV-141 '
    'production serve bundle, and BGE-M3 embeddings come from MV-92 and public-ood-rd04. No person '
    'judged a sentence, NOT a G-05 pass, unwired by design, changes no flag/gate/default, pure CPU '
    '($0.00 USD, 0 GPU fits, 0 LLM calls), and locked private test_half (29 docs) and MV-33 (7 docs) '
    'are completely untouched.'
)

VERDICT_RULES = {
    'missing_move_g05_operational_verdict': {
        'target': (
            'Public OOD-01 zero-shot all_student_eligible soft at Discovery-OOF-frozen tau_oof '
            'across D-161 arms (d161_move_cooc, d161_move_plus_marks, hybrid_oof)'
        ),
        'clears_g05_missing_move_bar': (
            'any of (d161_move_cooc, d161_move_plus_marks, hybrid_oof) has '
            'P_op >= 0.70 AND R_op >= 0.50 AND FF_clean/doc <= 1.0'
        ),
        'partial_operational_signal_below_g05': (
            'not clears_g05_missing_move_bar AND any of (d161_move_cooc, d161_move_plus_marks, hybrid_oof) '
            'has P_op >= 0.70 AND FF_clean/doc <= 1.0 AND R_op >= 0.25'
        ),
        'missing_move_insufficient_for_g05': 'otherwise',
    },
    'missing_move_beyond_topic_verdict': {
        'target': (
            'Public OOD-01 zero-shot all_student_eligible soft Task B size-bias-free '
            'paired delta presence_macro_auc'
        ),
        'd161_moves_add_beyond_topic': (
            '(hybrid_oof - bge_topic has ci_lo > 0.0 AND figure >= 0.02) OR '
            '(d161_move_plus_marks - bge_topic has ci_lo > 0.0 AND figure >= 0.02)'
        ),
        'd161_moves_marginal_or_redundant_vs_topic': 'otherwise',
    },
}

# Re-export pure-NumPy L2-logistic primitives from MV-87 cleanly
fit_logistic_l2 = mm.fit_logistic_l2
predict_logistic_l2 = mm.predict_logistic_l2
_sigmoid = mm._sigmoid


class At(NamedTuple):
    """All pinned input and output paths for MV-153. Only ``out`` is ever written."""
    out: Path
    mv142_freeze: Path
    mv134_dir: Path
    mv135_dir: Path
    mv141_dir: Path
    mv84_dir: Path
    mv92_dir: Path
    ood_dir: Path
    ood_rd04_dir: Path
    mv40_freeze: Path
    mv33_freeze: Path
    expected_sha256: dict[str, str] | None = DEFAULT_EXPECTED_SHA256
    bge_dim: int = DEFAULT_BGE_DIM


PRODUCTION = At(
    out=mv122.MOVES / 'mv153-r313',
    mv142_freeze=mv122.MOVES / 'mv142-r313' / 'freeze.json',
    mv134_dir=mv143.PRODUCTION.mv134_dir,
    mv135_dir=mv143.PRODUCTION.mv135_dir,
    mv141_dir=mv143.PRODUCTION.mv141_dir,
    mv84_dir=mv143.PRODUCTION.mv84_dir,
    mv92_dir=mv143.PRODUCTION.mv92_dir,
    ood_dir=mv143.PRODUCTION.ood_dir,
    ood_rd04_dir=mv143.PRODUCTION.ood_rd04_dir,
    mv40_freeze=mv143.PRODUCTION.mv40_freeze,
    mv33_freeze=mv143.PRODUCTION.mv33_freeze,
)


def _refuse(msg: str) -> SystemExit:
    return SystemExit(f'refused: {msg}')


def _is_finite_num(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _code_hashes() -> dict[str, str]:
    modules = (
        Path(__file__),
        Path(g05.__file__),
        Path(mm.__file__),
        Path(pd.__file__),
        Path(sd.__file__),
        Path(mv122.__file__),
        Path(mv141.__file__),
        Path(mv142.__file__),
        Path(mv143.__file__),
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


def _seeds_dict() -> dict[str, int]:
    return {
        'discovery_op_boot': DISCOVERY_OP_BOOT_SEED,
        'discovery_task_a_boot': DISCOVERY_TASK_A_BOOT_SEED,
        'discovery_task_b_boot': DISCOVERY_TASK_B_BOOT_SEED,
        'public_op_boot': PUBLIC_OP_BOOT_SEED,
        'public_task_a_boot': PUBLIC_TASK_A_BOOT_SEED,
        'public_task_b_boot': PUBLIC_TASK_B_BOOT_SEED,
    }


def _to_mv143_at(at: At) -> mv143.At:
    return mv143.At(
        out=at.out,
        mv134_dir=at.mv134_dir,
        mv135_dir=at.mv135_dir,
        mv141_dir=at.mv141_dir,
        mv84_dir=at.mv84_dir,
        mv92_dir=at.mv92_dir,
        ood_dir=at.ood_dir,
        ood_rd04_dir=at.ood_rd04_dir,
        mv40_freeze=at.mv40_freeze,
        mv33_freeze=at.mv33_freeze,
        expected_sha256=None,
        bge_dim=at.bge_dim,
    )


def _pinned_paths(at: At) -> dict[str, Path]:
    return {
        **mv143._pinned_paths(_to_mv143_at(at)),
        'mv142/freeze.json': Path(at.mv142_freeze),
        'mv135/freeze.json': Path(at.mv135_dir) / 'freeze.json',
        'mv141/freeze.json': Path(at.mv141_dir) / 'freeze.json',
    }


# --- Step 1: verify_inputs, freeze, verify_freeze (ZERO label/pred/vector value reads, ZERO np.load) ----------

def verify_inputs(at: At = PRODUCTION) -> dict:
    """Verify all 20 pinned SHA-256 digests, NPZ headers, structural bounds, 100% alignment, and 6-pair isolation."""
    paths = _pinned_paths(at)
    exp = at.expected_sha256 or {}
    upstream_sha256: dict[str, str] = {}
    for key in sorted(paths):
        fpath = paths[key]
        if not fpath.is_file():
            raise _refuse(f'pinned input {key} is missing: {fpath}')
        digest = mtm._sha256_file(fpath)
        if key in exp and digest != exp[key]:
            raise _refuse(f'pinned input {key} sha256 mismatch (got {digest}, expected {exp[key]})')
        upstream_sha256[key] = digest

    # Verify plan.json structural schema & role classes
    plan_doc = mtm._load_json(paths['mv84/plan.json'], 'mv84/plan.json')
    plan_roles = tuple(sd._extract_role_classes(plan_doc, 'mv84'))
    if plan_roles != ROLE_CLASSES:
        raise _refuse(f'mv84/plan.json role classes {plan_roles} != expected {ROLE_CLASSES}')
    if plan_doc.get('folds') != N_FOLDS:
        raise _refuse(f'mv84/plan.json folds must be {N_FOLDS}')

    # Verify structural sections & tables (NEVER reads role/mark values)
    disc_sec_lens, disc_sec_order = sd._read_structural_sections(
        paths['mv84/sections_compat.jsonl'], 'mv84/sections_compat.jsonl',
    )
    pub_sec_lens, _ = sd._read_structural_sections(paths['ood01/sections.jsonl'], 'ood01/sections.jsonl')
    disc_meta = mv142._read_structural_table_meta(
        paths['mv134/table-discovery.jsonl'], 'mv134/table-discovery.jsonl', disc_sec_lens, require_fold=True,
    )
    pub_meta = mv142._read_structural_table_meta(
        paths['mv134/table-public.jsonl'], 'mv134/table-public.jsonl', pub_sec_lens, require_fold=False,
    )
    plan_total_sents = sum(sum(disc_sec_lens[k]) for k in disc_sec_order if k in disc_meta['active_sections'])

    # Verify MV-135 score.json & MV-141 score_meta.json hash/size links (ZERO np.load)
    sc135 = mtm._load_json(paths['mv135/score/score.json'], 'mv135/score/score.json')
    if sc135.get('predictions_sha256') != upstream_sha256['mv135/score/predictions.npz']:
        raise _refuse('mv135/score/score.json predictions_sha256 mismatch')
    sc135_lbl_sha = ((sc135.get('labels') or {}).get('sha256') or {})
    if sc135_lbl_sha.get('table-discovery.jsonl') != upstream_sha256['mv134/table-discovery.jsonl']:
        raise _refuse('mv135/score/score.json table-discovery.jsonl sha256 mismatch')
    if sc135_lbl_sha.get('table-public.jsonl') != upstream_sha256['mv134/table-public.jsonl']:
        raise _refuse('mv135/score/score.json table-public.jsonl sha256 mismatch')
    if sc135.get('private_sentences') != plan_total_sents:
        raise _refuse('mv135/score/score.json private_sentences mismatch')
    if sc135.get('public_sentences') != pub_meta['counts']['sentences']:
        raise _refuse('mv135/score/score.json public_sentences mismatch')
    if sc135.get('public_keys_sha256') != pub_meta['keys_sha256']:
        raise _refuse('mv135/score/score.json public_keys_sha256 mismatch')

    sm141 = mtm._load_json(paths['mv141/score_meta.json'], 'mv141/score_meta.json')
    if sm141.get('predictions_sha256') != upstream_sha256['mv141/predictions.npz']:
        raise _refuse('mv141/score_meta.json predictions_sha256 mismatch')
    if sm141.get('public_keys_sha256') != pub_meta['keys_sha256']:
        raise _refuse('mv141/score_meta.json public_keys_sha256 mismatch')
    if sm141.get('n_sentences') != pub_meta['counts']['sentences']:
        raise _refuse('mv141/score_meta.json n_sentences mismatch')
    if sm141.get('n_documents') != pub_meta['counts']['docs']:
        raise _refuse('mv141/score_meta.json n_documents mismatch')

    # Verify MV-135 & MV-141 NPZ headers (shape/dtype ONLY, ZERO float reads)
    hdr135 = mv143._read_npz_headers(paths['mv135/score/predictions.npz'], 'mv135/score/predictions.npz')
    if 'private__role' not in hdr135:
        raise _refuse('mv135/score/predictions.npz missing private__role')
    r135_shape = hdr135['private__role']['shape']
    if len(r135_shape) != 3 or r135_shape[1] != plan_total_sents or r135_shape[2] != NUM_ROLES:
        raise _refuse(f'mv135 private__role header shape {r135_shape} != (*, {plan_total_sents}, {NUM_ROLES})')
    n_seeds_135 = r135_shape[0]
    for m in MARKS:
        mk = f'private__{m}'
        if mk not in hdr135:
            raise _refuse(f'mv135/score/predictions.npz missing {mk}')
        if hdr135[mk]['shape'] != [n_seeds_135, plan_total_sents, 2]:
            raise _refuse(f'mv135 {mk} shape {hdr135[mk]["shape"]} != [{n_seeds_135}, {plan_total_sents}, 2]')

    hdr141 = mv143._read_npz_headers(paths['mv141/predictions.npz'], 'mv141/predictions.npz')
    n_pub = pub_meta['counts']['sentences']
    if 'role' not in hdr141 or hdr141['role']['shape'] != [n_pub, NUM_ROLES]:
        raise _refuse(f'mv141/predictions.npz role header mismatch: {hdr141.get("role")}')
    for m in MARKS:
        if m not in hdr141 or hdr141[m]['shape'] != [n_pub, 2]:
            raise _refuse(f'mv141/predictions.npz {m} header mismatch: {hdr141.get(m)}')

    # Verify Discovery BGE-M3 alignment (mv92/freeze.json -> mv84/table_compat.jsonl == mv134/table-discovery.jsonl)
    frz92 = mtm._load_json(paths['mv92/freeze.json'], 'mv92/freeze.json')
    mv92_t_sha = ((frz92.get('upstream_sha256') or {}).get('mv84') or {}).get('table_compat.jsonl')
    if mv92_t_sha != upstream_sha256['mv84/table_compat.jsonl']:
        raise _refuse('mv92/freeze.json mv84/table_compat.jsonl sha256 mismatch')
    keys84 = mv143._read_ordered_table_keys(paths['mv84/table_compat.jsonl'], 'mv84/table_compat.jsonl')
    keys134_disc = mv143._read_ordered_table_keys(paths['mv134/table-discovery.jsonl'], 'mv134/table-discovery.jsonl')
    if keys84 != keys134_disc:
        raise _refuse('mv84/table_compat.jsonl and mv134/table-discovery.jsonl row keys differ')
    hdr92 = mv143._read_npz_headers(paths['mv92/vectors.npz'], 'mv92/vectors.npz')
    if 'bge_m3_indep' not in hdr92:
        raise _refuse('mv92/vectors.npz missing bge_m3_indep')
    n_disc = disc_meta['counts']['sentences']
    if hdr92['bge_m3_indep']['shape'] != [n_disc, at.bge_dim]:
        raise _refuse(
            f'mv92/vectors.npz bge_m3_indep shape {hdr92["bge_m3_indep"]["shape"]} != [{n_disc}, {at.bge_dim}]'
        )

    # Verify Public OOD-01 BGE-M3 alignment via string sent_ids ONLY (NEVER reads float vectors)
    hdr_ood_bge = mv143._read_npz_headers(paths['ood_rd04/ood_bge_vectors.npz'], 'ood_rd04/ood_bge_vectors.npz')
    if 'vectors' not in hdr_ood_bge or 'sent_ids' not in hdr_ood_bge:
        raise _refuse('ood_rd04/ood_bge_vectors.npz missing vectors or sent_ids')
    ood_vec_shape = hdr_ood_bge['vectors']['shape']
    ood_sid_shape = hdr_ood_bge['sent_ids']['shape']
    if len(ood_vec_shape) != 2 or ood_vec_shape[1] != at.bge_dim or ood_sid_shape != [ood_vec_shape[0]]:
        raise _refuse(f'ood_bge_vectors.npz header shape mismatch: vectors={ood_vec_shape}, sent_ids={ood_sid_shape}')

    ood_sids = mv143._read_npz_string_array(paths['ood_rd04/ood_bge_vectors.npz'], 'sent_ids', 'ood_bge_vectors.npz')
    if len(set(ood_sids)) != len(ood_sids):
        raise _refuse('ood_bge_vectors.npz contains duplicate sent_ids')
    ood_sid_set = set(ood_sids)

    pub_sent_to_p_in: dict[tuple[str, str, int], tuple[int, int]] = {}
    for (doc, sec), para_lens in pub_sec_lens.items():
        cur = 0
        for p_idx, plen in enumerate(para_lens):
            for in_p_idx in range(plen):
                pub_sent_to_p_in[(doc, sec, cur)] = (p_idx, in_p_idx)
                cur += 1
    keys134_pub = mv143._read_ordered_table_keys(paths['mv134/table-public.jsonl'], 'mv134/table-public.jsonl')
    pub_matched = 0
    for doc, sec, s_idx in keys134_pub:
        p_idx, in_p_idx = pub_sent_to_p_in[(doc, sec, s_idx)]
        sid = f'{doc}::{sec}::p{p_idx}::s{in_p_idx}'
        if sid in ood_sid_set:
            pub_matched += 1
    if pub_matched != n_pub:
        raise _refuse(f'public OOD BGE alignment mismatch: {pub_matched} / {n_pub}')

    # Strict 6-pair isolation checks (Discovery 24 / 33 superset, Public OOD-01 40, test_half 29, MV-33 7)
    mv40_doc = mtm._load_json(paths['mv40/freeze.json'], 'mv40/freeze.json')
    test_order = (mv40_doc.get('test') or {}).get('order') or []
    test_half_docs = {str(s['section'][0]) for s in test_order}
    disc33_order = (mv40_doc.get('discovery') or {}).get('order') or []
    disc33_docs = {str(s['section'][0]) for s in disc33_order}
    if not test_half_docs or not disc33_docs:
        raise _refuse('mv40/freeze.json missing test.order or discovery.order')

    mv33_doc = mtm._load_json(paths['mv33/freeze.json'], 'mv33/freeze.json')
    mv33_docs = {str(s['key'][0]) for s in (mv33_doc.get('sections') or [])}
    if not mv33_docs:
        raise _refuse('mv33/freeze.json missing sections')

    disc_docs = disc_meta['docs']
    pub_docs = pub_meta['docs']
    overlaps = {
        'discovery_vs_public_overlap': len(disc_docs & pub_docs),
        'discovery_vs_test_half_overlap': len(disc_docs & test_half_docs),
        'discovery_vs_mv33_overlap': len(disc_docs & mv33_docs),
        'public_vs_test_half_overlap': len(pub_docs & test_half_docs),
        'public_vs_discovery33_overlap': len(pub_docs & disc33_docs),
        'public_vs_mv33_overlap': len(pub_docs & mv33_docs),
    }
    for name, cnt in overlaps.items():
        if cnt != 0:
            raise _refuse(f'isolation violation: {name} = {cnt}')

    isolation = {
        'discovery_docs': len(disc_docs),
        'discovery_superset_docs_mv40': len(disc33_docs),
        'public_ood_docs': len(pub_docs),
        'test_half_docs_checked': len(test_half_docs),
        'mv33_docs_checked': len(mv33_docs),
        **overlaps,
    }
    structural_counts = {
        'discovery': {
            **disc_meta['counts'],
            'plan_context_sentences': plan_total_sents,
            'discovery_table_oob': 0,
        },
        'public_ood': {
            **pub_meta['counts'],
            'public_table_oob': 0,
        },
    }
    alignment = {
        'discovery_bge_rows': n_disc,
        'discovery_bge_matched': n_disc,
        'discovery_bge_dim': at.bge_dim,
        'discovery_bge_dtype': hdr92['bge_m3_indep']['dtype'],
        'public_bge_pool_rows': int(ood_vec_shape[0]),
        'public_bge_matched': pub_matched,
        'public_bge_dim': at.bge_dim,
        'public_bge_dtype': hdr_ood_bge['vectors']['dtype'],
        'mv135_role_header': hdr135['private__role'],
        'mv135_mark_heads_verified': len(MARKS),
        'mv141_role_header': hdr141['role'],
        'mv141_mark_heads_verified': len(MARKS),
    }
    return {
        'upstream_sha256': upstream_sha256,
        'role_classes': list(ROLE_CLASSES),
        'substantive_roles': list(SUBSTANTIVE_ROLES),
        'marks': list(MARKS),
        'isolation': isolation,
        'structural_counts': structural_counts,
        'alignment': alignment,
    }


def _step2_commands(out: Path) -> dict[str, str]:
    base_env = (
        'env PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO '
        'OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
        'PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none'
    )
    return {
        'verify_freeze': (
            f'/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-153 verify-freeze" -- '
            f'{base_env} /work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze --out {out}'
        ),
        'run': (
            f'/work/gpuqueue/bin/gq run -c cpu:2 -e 15m -n "embed-write MV-153 Step 2 run" -- '
            f'{base_env} /work/embed-write/.venv/bin/python -m experiments.{GATE} run --out {out}'
        ),
        'verify_freeze_step2': (
            f'/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-153 verify-freeze step2" -- '
            f'{base_env} /work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze --allow-step2 --out {out}'
        ),
    }


def _freeze_body(at: At) -> dict:
    verified = verify_inputs(at)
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
        'llm_calls_made': 0,
        'real_scores_read': False,
        'predictions_values_loaded': False,
        'vector_values_loaded': False,
        'labels_inspected': False,
        'cloud_spend_usd': 0.0,
        'bootstrap_draws': BOOTSTRAP_DRAWS,
        'model_arms': list(MODEL_ARMS),
        'hybrid_w_grid': list(HYBRID_W_GRID),
        'solver_spec': {
            'algorithm': 'damped_newton_irls_primal_and_schur_woodbury_dual',
            'gtol': LOGISTIC_GTOL,
            'max_iter': LOGISTIC_MAX_ITER,
            'intercept_penalized': False,
            'lambda_len': LAMBDA_LEN,
            'lambda_move': LAMBDA_MOVE,
            'lambda_topic': LAMBDA_TOPIC,
        },
        'g05_bars': {
            'min_precision': G05_MIN_PRECISION,
            'min_recall': G05_MIN_RECALL,
            'partial_min_recall': G05_PARTIAL_MIN_RECALL,
            'max_ff_clean_per_doc': G05_MAX_FF_PER_DOC,
            'beyond_topic_min_delta': BEYOND_TOPIC_MIN_DELTA,
        },
        'seeds': _seeds_dict(),
        'role_classes': verified['role_classes'],
        'substantive_roles': verified['substantive_roles'],
        'marks': verified['marks'],
        'isolation': verified['isolation'],
        'structural_counts': verified['structural_counts'],
        'alignment': verified['alignment'],
        'upstream_sha256': verified['upstream_sha256'],
        'code_sha256': _code_hashes(),
        'verdict_rules': VERDICT_RULES,
        'step2_commands': _step2_commands(Path(at.out)),
    }


def freeze(at: At = PRODUCTION) -> dict:
    """Execute MV-153 Step 1 blind freeze (pure CPU, ZERO label/pred/vector reads, 1 file only)."""
    out = Path(at.out)
    resolved_out = out.resolve()
    if resolved_out.is_relative_to(REPO) and not resolved_out.is_relative_to(REPO / 'output'):
        raise _refuse('output folder must lie outside tracked repository files (use output/...)')
    frz_path = out / 'freeze.json'
    if frz_path.exists():
        raise _refuse('freeze.json already exists')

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
        'decision': DECISION,
        'out': str(out),
        'files': files,
        'freeze_sha256': mtm._sha256_file(frz_path),
        'code_sha256': body['code_sha256'],
        'isolation': body['isolation'],
        'structural_counts': body['structural_counts'],
        'alignment': body['alignment'],
        'step2_run': False,
        'gpu_fits_run': 0,
        'llm_calls_made': 0,
        'real_scores_read': False,
        'predictions_values_loaded': False,
        'vector_values_loaded': False,
        'labels_inspected': False,
        'cloud_spend_usd': 0.0,
    }


def verify_freeze(at: At = PRODUCTION, *, allow_step2: bool = False) -> dict:
    """Fail-closed verification of MV-153 Step 1 freeze (ZERO label/pred/vector reads, ZERO np.load)."""
    out = Path(at.out)
    frz_path = out / 'freeze.json'
    if not frz_path.is_file():
        raise _refuse('freeze.json is missing')
    files = sorted(p.name for p in out.iterdir())
    allowed = STEP2_ALLOWED_FILES if allow_step2 else STEP1_FILES
    unexpected = sorted(set(files) - allowed)
    if unexpected:
        raise _refuse(f'unexpected file(s) in {out}: {unexpected}')

    stored = mtm._load_json(frz_path, 'mv153/freeze.json')
    if stored.get('row') != ROW or stored.get('gate') != GATE or stored.get('decision') != DECISION:
        raise _refuse('freeze.json row/gate/decision mismatch')
    if (
        stored.get('step2_run') is not False
        or stored.get('gpu_fits_run') != 0
        or stored.get('llm_calls_made') != 0
        or stored.get('real_scores_read') is not False
        or stored.get('predictions_values_loaded') is not False
        or stored.get('vector_values_loaded') is not False
        or stored.get('labels_inspected') is not False
    ):
        raise _refuse('freeze.json blindness flags must all indicate blind Step 1')

    current = _freeze_body(at)
    if stored != current:
        diffs = [k for k in sorted(set(stored) | set(current)) if stored.get(k) != current.get(k)]
        raise _refuse(f'freeze.json drift detected in section(s): {diffs}')

    return {
        'ok': True,
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'out': str(out),
        'files': files,
        'freeze_sha256': mtm._sha256_file(frz_path),
        'isolation': stored['isolation'],
        'structural_counts': stored['structural_counts'],
        'alignment': stored['alignment'],
        'step2_run': False,
        'gpu_fits_run': 0,
        'llm_calls_made': 0,
        'real_scores_read': False,
        'predictions_values_loaded': False,
        'vector_values_loaded': False,
        'labels_inspected': False,
    }


# --- Step 2 mathematical primitives (tested on synthetic data in Step 1; NEVER run on real data in Step 1) ---

def _unit_vec(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if not math.isfinite(n) or n <= NORM_ATOL:
        return np.zeros_like(arr, dtype=np.float64)
    return arr / n


def build_section_records(records: list[dict]) -> list[dict]:
    """Group sentence records into deterministic section dicts retaining all sentences (incl. 'other').

    Each record requires: doc, section, sentence, fold, disc_role (0..8), role_vec (9,),
    mark_vec (8,), bge_centered (D,).
    """
    by_sec: dict[tuple[str, str], list[dict]] = {}
    for rec in records:
        if rec['disc_role'] is None:
            continue
        by_sec.setdefault((rec['doc'], rec['section']), []).append(rec)

    sections: list[dict] = []
    for doc, sec in sorted(by_sec):
        items = sorted(by_sec[(doc, sec)], key=lambda r: int(r['sentence']))
        disc_roles = np.asarray([int(r['disc_role']) for r in items], dtype=np.int64)
        present_roles = tuple(sorted({int(r) for r in disc_roles if 0 <= int(r) < NUM_SUBSTANTIVE}))
        if not present_roles:
            continue
        absent_roles = tuple(r for r in range(NUM_SUBSTANTIVE) if r not in present_roles)
        sections.append({
            'doc': doc,
            'section': sec,
            'fold': int(items[0]['fold']),
            'disc_roles': disc_roles,
            'role_mat': np.stack([np.asarray(r['role_vec'], dtype=np.float64) for r in items], axis=0),
            'mark_mat': np.stack([np.asarray(r['mark_vec'], dtype=np.float64) for r in items], axis=0),
            'bge_mat': np.stack([np.asarray(r['bge_centered'], dtype=np.float64) for r in items], axis=0),
            'present_roles': present_roles,
            'absent_roles': absent_roles,
            'n_sents': len(items),
            'n_present_roles': len(present_roles),
        })
    return sections


def _subset_without_role(sec: dict, target_role: int) -> dict:
    """Return a reduced section dict with all sentences of substantive role ``target_role`` deleted."""
    keep = sec['disc_roles'] != target_role
    n_keep = int(np.sum(keep))
    if n_keep <= 0:
        raise _refuse(f'deleting role {target_role} left empty section')
    return {
        'doc': sec['doc'],
        'section': sec['section'],
        'fold': sec['fold'],
        'disc_roles': sec['disc_roles'][keep],
        'role_mat': sec['role_mat'][keep],
        'mark_mat': sec['mark_mat'][keep],
        'bge_mat': sec['bge_mat'][keep],
        'n_sents': n_keep,
    }


def extract_features(sec_sub: dict, target_role: int, arm: str) -> np.ndarray:
    """Extract raw feature vector for section subset S and target substantive role r in 0..7."""
    n_s = int(sec_sub['n_sents'])
    if n_s <= 0:
        raise _refuse('cannot extract features from empty section subset')
    len_feat = np.array([math.log1p(float(n_s)), float(n_s)], dtype=np.float64)

    if arm == 'length_base_rate':
        return len_feat

    if arm == 'bge_topic':
        u_mean = _unit_vec(np.mean(sec_sub['bge_mat'], axis=0))
        return np.concatenate([len_feat, u_mean])

    if arm in ('d161_move_cooc', 'd161_move_plus_marks'):
        other_idx = [j for j in range(NUM_ROLES) if j != target_role]
        p_oth = np.clip(sec_sub['role_mat'][:, other_idx], 0.0, 1.0)  # (n_s, 8)
        counts = np.sum(p_oth, axis=0)
        rates = counts / float(n_s)
        cooc = np.concatenate([len_feat, counts, rates])  # 2 + 8 + 8 = 18
        if arm == 'd161_move_cooc':
            return cooc
        mark_rates = np.mean(np.clip(sec_sub['mark_mat'], 0.0, 1.0), axis=0)  # 8
        return np.concatenate([cooc, mark_rates])  # 26

    raise _refuse(f'unknown feature arm: {arm!r}')


def _fit_role_model(train_secs: list[dict], target_role: int, arm: str, vec_dim: int) -> dict:
    """Fit one L2-logistic model for role r on train_secs (leave-role-out)."""
    X_list: list[np.ndarray] = []
    y_list: list[float] = []
    for sec in train_secs:
        if target_role in sec['present_roles']:
            if sec['n_present_roles'] < 2:
                continue
            sub = _subset_without_role(sec, target_role)
            X_list.append(extract_features(sub, target_role, arm))
            y_list.append(1.0)
        else:
            X_list.append(extract_features(sec, target_role, arm))
            y_list.append(0.0)

    if arm == 'length_base_rate':
        dim = 2
    elif arm == 'bge_topic':
        dim = 2 + vec_dim
    elif arm == 'd161_move_cooc':
        dim = 2 + 2 * (NUM_ROLES - 1)
    else:
        dim = 2 + 2 * (NUM_ROLES - 1) + NUM_MARKS

    if not X_list:
        X = np.zeros((0, dim), dtype=np.float64)
        y = np.zeros(0, dtype=np.float64)
    else:
        X = np.stack(X_list, axis=0)
        y = np.asarray(y_list, dtype=np.float64)

    if arm == 'bge_topic':
        X_s, mean, std = mm._standardize_fit(X, cols=slice(0, 2))
        lam = np.full(dim, LAMBDA_TOPIC, dtype=np.float64)
        lam[:2] = LAMBDA_LEN
        std_cols: slice | None = slice(0, 2)
    else:
        X_s, mean, std = mm._standardize_fit(X, cols=None)
        lam = np.full(dim, LAMBDA_LEN if arm == 'length_base_rate' else LAMBDA_MOVE, dtype=np.float64)
        std_cols = None

    model = fit_logistic_l2(X_s, y, lam=lam, gtol=LOGISTIC_GTOL, max_iter=LOGISTIC_MAX_ITER, solver='auto')
    if not model['converged']:
        raise _refuse(f'logistic solver did not converge for arm={arm} role={target_role} (grad={model["grad_norm"]})')
    return {'model': model, 'mean': mean, 'std': std, 'std_cols': std_cols, 'arm': arm}


def _predict_role_logit(fitted: dict, sec_sub: dict, target_role: int) -> float:
    x = extract_features(sec_sub, target_role, fitted['arm'])
    if fitted['std_cols'] is None:
        xs = (x - fitted['mean']) / fitted['std']
    else:
        xs = x.copy()
        xs[fitted['std_cols']] = (xs[fitted['std_cols']] - fitted['mean']) / fitted['std']
    return float(predict_logistic_l2(fitted['model'], xs))


def _fit_all_roles(train_secs: list[dict], arms: tuple[str, ...], vec_dim: int) -> dict[str, dict[int, dict]]:
    return {
        arm: {r: _fit_role_model(train_secs, r, arm, vec_dim) for r in range(NUM_SUBSTANTIVE)}
        for arm in arms
    }


def _std_params(arr: np.ndarray) -> tuple[float, float]:
    if len(arr) == 0:
        return 0.0, 1.0
    mu = float(np.mean(arr))
    sd_val = float(np.std(arr, ddof=0))
    return mu, (sd_val if (math.isfinite(sd_val) and sd_val > STD_ATOL) else 1.0)


def _select_hybrid_w(
    bge_logits: np.ndarray,
    mm_logits: np.ndarray,
    y: np.ndarray,
    *,
    w_grid: tuple[float, ...] = HYBRID_W_GRID,
) -> dict:
    mu_b, sd_b = _std_params(bge_logits)
    mu_m, sd_m = _std_params(mm_logits)
    zb = (bge_logits - mu_b) / sd_b
    zm = (mm_logits - mu_m) / sd_m

    best_w = float(w_grid[0])
    best_pr = -1.0
    for w in w_grid:
        wf = float(w)
        comb = (1.0 - wf) * zb + wf * zm
        pv = g05.compute_pr_auc(comb, y)
        pnum = -1.0 if pv is None else float(pv)
        if pnum > best_pr + TIE_ATOL:
            best_pr = pnum
            best_w = wf
    return {
        'w_star': best_w,
        'inner_oof_pr_auc': None if best_pr < 0.0 else best_pr,
        'mu_bge': mu_b,
        'sigma_bge': sd_b,
        'mu_moves_marks': mu_m,
        'sigma_moves_marks': sd_m,
    }


def _apply_hybrid_blend(bge_logit: float, mm_logit: float, params: dict) -> float:
    zb = (bge_logit - params['mu_bge']) / params['sigma_bge']
    zm = (mm_logit - params['mu_moves_marks']) / params['sigma_moves_marks']
    w = params['w_star']
    return float((1.0 - w) * zb + w * zm)


def _collect_operational_logits(
    secs: list[dict],
    models_by_arm: dict[str, dict[int, dict]],
    arms: tuple[str, ...],
) -> tuple[dict[str, np.ndarray], np.ndarray, list[str], np.ndarray]:
    """Collect operational perturbation (y=1) and negative-control (y=0) logits on 2 <= |M(sec)| <= 7."""
    logits: dict[str, list[float]] = {a: [] for a in arms}
    y_list: list[int] = []
    docs: list[str] = []
    folds: list[int] = []
    for sec in secs:
        if not (2 <= sec['n_present_roles'] <= NUM_SUBSTANTIVE - 1):
            continue
        for r in range(NUM_SUBSTANTIVE):
            if r in sec['present_roles']:
                sub = _subset_without_role(sec, r)
                y_val = 1
            else:
                sub = sec
                y_val = 0
            for a in arms:
                logits[a].append(_predict_role_logit(models_by_arm[a][r], sub, r))
            y_list.append(y_val)
            docs.append(sec['doc'])
            folds.append(sec['fold'])
    return (
        {a: np.asarray(logits[a], dtype=np.float64) for a in arms},
        np.asarray(y_list, dtype=np.int8),
        docs,
        np.asarray(folds, dtype=np.int64),
    )


def calibrate_tau_oof(
    scores: np.ndarray,
    y: np.ndarray,
    *,
    n_docs: int,
    min_precision: float = G05_MIN_PRECISION,
    max_ff_per_doc: float = G05_MAX_FF_PER_DOC,
) -> dict:
    """Calibrate tau_oof strictly on Discovery OOF: max R_op s.t. P_op >= 0.70 and FF_clean/doc <= 1.0."""
    s = np.asarray(scores, dtype=np.float64)
    yv = np.asarray(y, dtype=np.int8)
    n_pos = int(np.sum(yv == 1))
    if len(s) == 0 or n_docs <= 0 or n_pos == 0:
        return {
            'tau_oof': 1.0,
            'selection_mode': 'fallback_zero_flags',
            'oof_precision': None,
            'oof_recall': 0.0 if n_pos > 0 else None,
            'oof_ff_per_doc': 0.0,
            'oof_tp': 0,
            'oof_fp': 0,
        }

    cands = np.unique(s)
    cands = np.append(cands, float(cands[-1]) + 1.0)

    best_primary: tuple[float, float, float, int, int] | None = None
    best_fallback: tuple[float, float, float, int, int] | None = None

    for tau in cands:
        flagged = s >= tau
        tp = int(np.sum(flagged & (yv == 1)))
        fp = int(np.sum(flagged & (yv == 0)))
        ff_doc = float(fp) / float(n_docs)
        if ff_doc > max_ff_per_doc + TIE_ATOL:
            continue
        if tp + fp == 0:
            continue
        prec = float(tp) / float(tp + fp)
        rec = float(tp) / float(n_pos)
        tau_f = float(tau)

        if prec >= min_precision - TIE_ATOL:
            key_p = (rec, prec, tau_f)
            if best_primary is None or key_p > best_primary[:3]:
                best_primary = (rec, prec, tau_f, tp, fp)

        key_fb = (prec, rec, tau_f)
        if best_fallback is None or key_fb > best_fallback[:3]:
            best_fallback = (prec, rec, tau_f, tp, fp)

    if best_primary is not None:
        rec, prec, tau_f, tp, fp = best_primary
        return {
            'tau_oof': tau_f,
            'selection_mode': 'primary_clears_p70_ff1',
            'oof_precision': prec,
            'oof_recall': rec,
            'oof_ff_per_doc': float(fp) / float(n_docs),
            'oof_tp': tp,
            'oof_fp': fp,
        }
    if best_fallback is not None:
        prec, rec, tau_f, tp, fp = best_fallback
        return {
            'tau_oof': tau_f,
            'selection_mode': 'fallback_max_p_under_ff1',
            'oof_precision': prec,
            'oof_recall': rec,
            'oof_ff_per_doc': float(fp) / float(n_docs),
            'oof_tp': tp,
            'oof_fp': fp,
        }
    return {
        'tau_oof': float(cands[-1]),
        'selection_mode': 'fallback_zero_flags',
        'oof_precision': None,
        'oof_recall': 0.0,
        'oof_ff_per_doc': 0.0,
        'oof_tp': 0,
        'oof_fp': 0,
    }


def _evaluate_fixed_tau_operational(
    scores: np.ndarray,
    y: np.ndarray,
    docs: list[str],
    *,
    all_docs: list[str],
    tau_oof: float,
    tau_selection_mode: str,
    tau_r50: float,
    tau_1ff: float,
    bootstrap_draws: int,
    bootstrap_seed: int,
) -> dict:
    """Evaluate operational metrics at fixed Discovery-frozen tau_oof, tau_r50, tau_1ff with doc-cluster CIs."""
    s = np.asarray(scores, dtype=np.float64)
    yv = np.asarray(y, dtype=np.int8)
    sorted_docs = sorted(all_docs)
    n_docs = len(sorted_docs)
    doc_to_idx = {d: i for i, d in enumerate(sorted_docs)}
    row_doc_idx = np.asarray([doc_to_idx[d] for d in docs], dtype=np.int64)

    flag_op = (s >= tau_oof).astype(np.int8)
    flag_r50 = (s >= tau_r50).astype(np.int8)
    flag_1ff = (s >= tau_1ff).astype(np.int8)

    p_doc = np.bincount(row_doc_idx, weights=(yv == 1).astype(np.float64), minlength=n_docs)
    n_doc = np.bincount(row_doc_idx, weights=(yv == 0).astype(np.float64), minlength=n_docs)
    tp_op = np.bincount(row_doc_idx, weights=((yv == 1) & (flag_op == 1)).astype(np.float64), minlength=n_docs)
    fp_op = np.bincount(row_doc_idx, weights=((yv == 0) & (flag_op == 1)).astype(np.float64), minlength=n_docs)
    tp_r50 = np.bincount(row_doc_idx, weights=((yv == 1) & (flag_r50 == 1)).astype(np.float64), minlength=n_docs)
    fp_r50 = np.bincount(row_doc_idx, weights=((yv == 0) & (flag_r50 == 1)).astype(np.float64), minlength=n_docs)
    tp_1ff = np.bincount(row_doc_idx, weights=((yv == 1) & (flag_1ff == 1)).astype(np.float64), minlength=n_docs)
    fp_1ff = np.bincount(row_doc_idx, weights=((yv == 0) & (flag_1ff == 1)).astype(np.float64), minlength=n_docs)

    def _ratio(num: np.ndarray, den: np.ndarray) -> float | None:
        d = float(den.sum())
        return float(num.sum() / d) if d > 0.0 else None

    ones_doc = np.ones(n_docs, dtype=np.float64)
    order, group_id, n_groups = g05._prepare_tie_groups(s)
    y_sorted = yv[order].astype(np.float64)
    doc_idx_sorted = row_doc_idx[order]
    pr_fig, roc_fig = g05._weighted_pr_roc_auc_from_groups(
        y_sorted, group_id, n_groups, np.ones(len(s), dtype=np.float64),
    )

    figs = {
        'precision': _ratio(tp_op, tp_op + fp_op),
        'recall': _ratio(tp_op, p_doc),
        'ff_clean_per_doc': _ratio(fp_op, ones_doc),
        'precision_at_recall_50': _ratio(tp_r50, tp_r50 + fp_r50),
        'recall_at_r50': _ratio(tp_r50, p_doc),
        'ff_clean_per_doc_at_r50': _ratio(fp_r50, ones_doc),
        'max_recall_at_1ff_per_doc': _ratio(tp_1ff, p_doc),
        'precision_at_1ff': _ratio(tp_1ff, tp_1ff + fp_1ff),
        'realized_ff_clean_per_doc_at_1ff': _ratio(fp_1ff, ones_doc),
        'pr_auc': pr_fig,
        'roc_auc': roc_fig,
    }

    rng = np.random.default_rng(bootstrap_seed)
    boot_vals: dict[str, list[float]] = {k: [] for k in figs}
    if n_docs > 0 and bootstrap_draws > 0:
        idx_mat = rng.integers(0, n_docs, size=(bootstrap_draws, n_docs))
        for draw_idx in idx_mat:
            w_doc = np.bincount(draw_idx, minlength=n_docs).astype(np.float64)
            p_tot = float(w_doc @ p_doc)
            tpo, fpo = float(w_doc @ tp_op), float(w_doc @ fp_op)
            tp50, fp50 = float(w_doc @ tp_r50), float(w_doc @ fp_r50)
            tp1, fp1 = float(w_doc @ tp_1ff), float(w_doc @ fp_1ff)
            if tpo + fpo > 0.0:
                boot_vals['precision'].append(tpo / (tpo + fpo))
            if p_tot > 0.0:
                boot_vals['recall'].append(tpo / p_tot)
                boot_vals['recall_at_r50'].append(tp50 / p_tot)
                boot_vals['max_recall_at_1ff_per_doc'].append(tp1 / p_tot)
            boot_vals['ff_clean_per_doc'].append(fpo / float(n_docs))
            if tp50 + fp50 > 0.0:
                boot_vals['precision_at_recall_50'].append(tp50 / (tp50 + fp50))
            boot_vals['ff_clean_per_doc_at_r50'].append(fp50 / float(n_docs))
            if tp1 + fp1 > 0.0:
                boot_vals['precision_at_1ff'].append(tp1 / (tp1 + fp1))
            boot_vals['realized_ff_clean_per_doc_at_1ff'].append(fp1 / float(n_docs))

            pr_b, roc_b = g05._weighted_pr_roc_auc_from_groups(y_sorted, group_id, n_groups, w_doc[doc_idx_sorted])
            if pr_b is not None:
                boot_vals['pr_auc'].append(pr_b)
            if roc_b is not None:
                boot_vals['roc_auc'].append(roc_b)

    out = {k: g05._summarize_boot_vals(figs[k], boot_vals[k], n_docs) for k in figs}
    out['tau_oof'] = float(tau_oof)
    out['tau_selection_mode'] = tau_selection_mode
    out['tau_r50'] = float(tau_r50)
    out['tau_1ff'] = float(tau_1ff)
    out['counts'] = {
        'n_positives': int(p_doc.sum()),
        'n_negatives': int(n_doc.sum()),
        'n_docs': n_docs,
        'tp_at_tau_oof': int(tp_op.sum()),
        'fp_at_tau_oof': int(fp_op.sum()),
        'tp_at_r50': int(tp_r50.sum()),
        'fp_at_r50': int(fp_r50.sum()),
        'tp_at_1ff': int(tp_1ff.sum()),
        'fp_at_1ff': int(fp_1ff.sum()),
    }
    return out


def _evaluate_task_a_and_b(
    secs: list[dict],
    all_docs: list[str],
    models_by_fold: dict[int, dict[str, dict[int, dict]]],
    hybrid_by_fold: dict[int, dict],
    *,
    task_a_seed: int,
    task_b_seed: int,
    bootstrap_draws: int,
) -> tuple[dict, dict]:
    """Evaluate Task A (missing_pair_acc, missing_top1_acc) and size-bias-free Task B (presence_macro_auc)."""
    sorted_docs = sorted(all_docs)
    doc_to_idx = {d: i for i, d in enumerate(sorted_docs)}
    n_docs = len(sorted_docs)

    def _score_all_arms(fold_models: dict[str, dict[int, dict]], hyb_p: dict, sub: dict, r: int) -> dict[str, float]:
        sc = {a: _predict_role_logit(fold_models[a][r], sub, r) for a in BASE_LOGISTIC_ARMS}
        sc['hybrid_oof'] = _apply_hybrid_blend(sc['bge_topic'], sc['d161_move_plus_marks'], hyb_p)
        return sc

    # --- Task A ---
    pair_num = {a: {d: 0.0 for d in sorted_docs} for a in MODEL_ARMS}
    pair_den = {a: {d: 0.0 for d in sorted_docs} for a in MODEL_ARMS}
    top1_num = {a: {d: 0.0 for d in sorted_docs} for a in MODEL_ARMS}
    top1_den = {a: {d: 0.0 for d in sorted_docs} for a in MODEL_ARMS}
    chance_num = {d: 0.0 for d in sorted_docs}
    chance_den = {d: 0.0 for d in sorted_docs}
    n_a_secs = 0
    n_a_del = 0
    n_a_pairs = 0

    for sec in secs:
        if not (2 <= sec['n_present_roles'] <= NUM_SUBSTANTIVE - 1):
            continue
        n_a_secs += 1
        doc = sec['doc']
        fm = models_by_fold[sec['fold']]
        hp = hybrid_by_fold[sec['fold']]
        for r in sec['present_roles']:
            n_a_del += 1
            sub = _subset_without_role(sec, r)
            sc_r = _score_all_arms(fm, hp, sub, r)
            sc_abs = [_score_all_arms(fm, hp, sub, a) for a in sec['absent_roles']]
            n_a_pairs += len(sc_abs)
            chance_num[doc] += 1.0 / float(1 + len(sc_abs))
            chance_den[doc] += 1.0
            for arm in MODEL_ARMS:
                rv = sc_r[arm]
                avs = [sa[arm] for sa in sc_abs]
                for av in avs:
                    diff = rv - av
                    if diff > TIE_ATOL:
                        pair_num[arm][doc] += 1.0
                    elif abs(diff) <= TIE_ATOL:
                        pair_num[arm][doc] += 0.5
                    pair_den[arm][doc] += 1.0
                max_a = max(avs)
                if rv >= max_a - TIE_ATOL:
                    n_ties = sum(1 for av in avs if abs(rv - av) <= TIE_ATOL)
                    top1_num[arm][doc] += 1.0 / (1.0 + n_ties)
                top1_den[arm][doc] += 1.0

    chance_boot = pd._cluster_bootstrap_ratio(
        sorted_docs, chance_num, chance_den, draws=bootstrap_draws, seed=task_a_seed,
    )
    task_a: dict = {
        'n_eligible_sections': n_a_secs,
        'n_deletions': n_a_del,
        'n_pairs': n_a_pairs,
        'chance_top1': chance_boot['figure'],
    }
    for arm in MODEL_ARMS:
        task_a[arm] = {
            'missing_pair_acc': pd._cluster_bootstrap_ratio(
                sorted_docs, pair_num[arm], pair_den[arm], draws=bootstrap_draws, seed=task_a_seed,
            ),
            'missing_top1_acc': pd._cluster_bootstrap_ratio(
                sorted_docs, top1_num[arm], top1_den[arm], draws=bootstrap_draws, seed=task_a_seed,
            ),
            'chance_top1': chance_boot['figure'],
        }
    task_a['paired_diffs'] = {
        dname: pd._cluster_bootstrap_ratio_diff(
            sorted_docs, pair_num[a], pair_den[a], pair_num[b], pair_den[b],
            draws=bootstrap_draws, seed=task_a_seed,
        )
        for dname, a, b in PAIRED_DIFF_SPECS
    }

    # --- Task B (size-bias-free leave-role-out presence AUC) ---
    tb_scores: dict[str, list[list[float]]] = {a: [[] for _ in range(NUM_SUBSTANTIVE)] for a in MODEL_ARMS}
    tb_labels: list[list[int]] = [[] for _ in range(NUM_SUBSTANTIVE)]
    tb_doc_idx: list[list[int]] = [[] for _ in range(NUM_SUBSTANTIVE)]

    for sec in secs:
        fm = models_by_fold[sec['fold']]
        hp = hybrid_by_fold[sec['fold']]
        d_idx = doc_to_idx[sec['doc']]
        for r in range(NUM_SUBSTANTIVE):
            if r in sec['present_roles']:
                if sec['n_present_roles'] < 2:
                    continue
                sub = _subset_without_role(sec, r)
                y_val = 1
            else:
                sub = sec
                y_val = 0
            sc = _score_all_arms(fm, hp, sub, r)
            tb_labels[r].append(y_val)
            tb_doc_idx[r].append(d_idx)
            for arm in MODEL_ARMS:
                tb_scores[arm][r].append(sc[arm])

    u_win: dict[str, list[np.ndarray]] = {a: [] for a in MODEL_ARMS}
    u_tot: dict[str, list[np.ndarray]] = {a: [] for a in MODEL_ARMS}
    n_pos_role: list[int] = []
    n_neg_role: list[int] = []
    for r in range(NUM_SUBSTANTIVE):
        lab_arr = np.asarray(tb_labels[r], dtype=np.int64)
        doc_arr = np.asarray(tb_doc_idx[r], dtype=np.int64)
        n_pos_role.append(int(np.sum(lab_arr == 1)))
        n_neg_role.append(int(np.sum(lab_arr == 0)))
        for arm in MODEL_ARMS:
            sc_arr = np.asarray(tb_scores[arm][r], dtype=np.float64)
            uw, ut = mm._build_doc_auc_matrices(sc_arr, lab_arr, doc_arr, n_docs, tie_atol=TIE_ATOL)
            u_win[arm].append(uw)
            u_tot[arm].append(ut)

    # Whole-document cluster bootstrap over all 8 roles & paired diffs
    ones = np.ones(n_docs, dtype=np.float64)
    rng = np.random.default_rng(task_b_seed)
    idx_mat = rng.integers(0, n_docs, size=(bootstrap_draws, n_docs)) if n_docs > 0 else np.zeros((0, 0), dtype=np.int64)
    w_mat = np.zeros((bootstrap_draws, n_docs), dtype=np.float64)
    for bi, row in enumerate(idx_mat):
        w_mat[bi] = np.bincount(row, minlength=n_docs).astype(np.float64)

    macro_pt: dict[str, float | None] = {}
    macro_draws: dict[str, np.ndarray] = {}
    task_b: dict = {'n_sections': len(secs)}

    for arm in MODEL_ARMS:
        per_role_out: dict[str, dict] = {}
        role_pts: list[float] = []
        role_mat = np.full((NUM_SUBSTANTIVE, bootstrap_draws), np.nan, dtype=np.float64)
        for r in range(NUM_SUBSTANTIVE):
            uw, ut = u_win[arm][r], u_tot[arm][r]
            tot_pt = float(ones @ ut @ ones)
            fig_r = float((ones @ uw @ ones) / tot_pt) if tot_pt > 0.0 else None
            if fig_r is not None:
                role_pts.append(fig_r)
            if n_docs > 0 and tot_pt > 0.0:
                num_b = np.sum((w_mat @ uw) * w_mat, axis=1)
                den_b = np.sum((w_mat @ ut) * w_mat, axis=1)
                val_r = den_b > 0.0
                if np.any(val_r):
                    vs = num_b[val_r] / den_b[val_r]
                    role_mat[r, val_r] = vs
                    lo_r, hi_r = np.quantile(vs, [0.025, 0.975], method='linear')
                    ci_lo_r, ci_hi_r, vd_r = float(lo_r), float(hi_r), int(np.sum(val_r))
                else:
                    ci_lo_r, ci_hi_r, vd_r = None, None, 0
            else:
                ci_lo_r, ci_hi_r, vd_r = None, None, 0
            per_role_out[SUBSTANTIVE_ROLES[r]] = {
                'figure': fig_r,
                'ci_lo': ci_lo_r,
                'ci_hi': ci_hi_r,
                'n_pos': n_pos_role[r],
                'n_neg': n_neg_role[r],
                'n_docs': n_docs,
                'valid_draws': vd_r,
            }
        m_fig = float(np.mean(role_pts)) if role_pts else None
        macro_pt[arm] = m_fig
        vc = np.sum(~np.isnan(role_mat), axis=0)
        vm = vc > 0
        m_arr = np.full(bootstrap_draws, np.nan, dtype=np.float64)
        if np.any(vm):
            m_arr[vm] = np.nansum(role_mat[:, vm], axis=0) / vc[vm]
            lo_m, hi_m = np.quantile(m_arr[vm], [0.025, 0.975], method='linear')
            m_lo, m_hi, m_vd = float(lo_m), float(hi_m), int(np.sum(vm))
        else:
            m_lo, m_hi, m_vd = None, None, 0
        macro_draws[arm] = m_arr
        task_b[arm] = {
            'presence_macro_auc': {
                'figure': m_fig,
                'ci_lo': m_lo,
                'ci_hi': m_hi,
                'n_roles': len(role_pts),
                'n_docs': n_docs,
                'valid_draws': m_vd,
            },
            'per_role_auc': per_role_out,
        }

    paired_b: dict[str, dict] = {}
    for dname, a, b in PAIRED_DIFF_SPECS:
        pa, pb = macro_pt[a], macro_pt[b]
        fig_d = (float(pa) - float(pb)) if (pa is not None and pb is not None) else None
        da, db = macro_draws[a], macro_draws[b]
        both = (~np.isnan(da)) & (~np.isnan(db))
        if np.any(both):
            diffs = da[both] - db[both]
            lo_d, hi_d = np.quantile(diffs, [0.025, 0.975], method='linear')
            ci_lo_d, ci_hi_d, vd_d = float(lo_d), float(hi_d), int(np.sum(both))
        else:
            ci_lo_d, ci_hi_d, vd_d = None, None, 0
        paired_b[dname] = {
            'figure': fig_d,
            'ci_lo': ci_lo_d,
            'ci_hi': ci_hi_d,
            'n_docs': n_docs,
            'valid_draws': vd_d,
        }
    task_b['paired_diffs'] = paired_b
    return task_a, task_b


def evaluate_surface(
    disc_secs: list[dict],
    disc_all_docs: list[str],
    pub_secs: list[dict],
    pub_all_docs: list[str],
    *,
    vec_dim: int,
    bootstrap_draws: int,
) -> dict:
    """Fit 5-fold Discovery CV + full-Discovery frozen transfer to Public OOD-01 on one surface."""
    # 1. Discovery 5-fold outer CV with strictly nested inner-4-fold LOFO for hybrid_oof
    fold_models: dict[int, dict[str, dict[int, dict]]] = {}
    fold_hybrid: dict[int, dict] = {}

    disc_logits_all: dict[str, list[float]] = {a: [] for a in MODEL_ARMS}
    disc_y_all: list[int] = []
    disc_docs_all: list[str] = []
    disc_folds_all: list[int] = []

    for k in range(N_FOLDS):
        tr_secs = [s for s in disc_secs if s['fold'] != k]
        va_secs = [s for s in disc_secs if s['fold'] == k]

        # Inner 4-fold LOFO for hybrid_oof (strictly inside outer training folds != k)
        in_bge_list: list[float] = []
        in_mm_list: list[float] = []
        in_y_list: list[int] = []
        for f_in in range(N_FOLDS):
            if f_in == k:
                continue
            in_tr = [s for s in tr_secs if s['fold'] != f_in]
            in_va = [s for s in tr_secs if s['fold'] == f_in]
            if not in_tr or not in_va:
                continue
            in_models = _fit_all_roles(in_tr, ('bge_topic', 'd161_move_plus_marks'), vec_dim)
            in_lg, in_y, _, _ = _collect_operational_logits(in_va, in_models, ('bge_topic', 'd161_move_plus_marks'))
            if len(in_y) > 0:
                in_bge_list.extend(in_lg['bge_topic'].tolist())
                in_mm_list.extend(in_lg['d161_move_plus_marks'].tolist())
                in_y_list.extend(in_y.tolist())

        hyb_k = _select_hybrid_w(
            np.asarray(in_bge_list, dtype=np.float64),
            np.asarray(in_mm_list, dtype=np.float64),
            np.asarray(in_y_list, dtype=np.int8),
        )
        fold_hybrid[k] = hyb_k

        outer_models = _fit_all_roles(tr_secs, BASE_LOGISTIC_ARMS, vec_dim)
        fold_models[k] = outer_models

        va_lg, va_y, va_docs, va_folds = _collect_operational_logits(va_secs, outer_models, BASE_LOGISTIC_ARMS)
        if len(va_y) > 0:
            for a in BASE_LOGISTIC_ARMS:
                disc_logits_all[a].extend(va_lg[a].tolist())
            hyb_va = [
                _apply_hybrid_blend(float(b_l), float(m_l), hyb_k)
                for b_l, m_l in zip(va_lg['bge_topic'], va_lg['d161_move_plus_marks'], strict=True)
            ]
            disc_logits_all['hybrid_oof'].extend(hyb_va)
            disc_y_all.extend(va_y.tolist())
            disc_docs_all.extend(va_docs)
            disc_folds_all.extend(va_folds.tolist())

    disc_y_arr = np.asarray(disc_y_all, dtype=np.int8)
    disc_f_arr = np.asarray(disc_folds_all, dtype=np.int64)
    disc_scores = {
        a: (_sigmoid(np.asarray(disc_logits_all[a], dtype=np.float64)) if a != 'hybrid_oof'
            else np.asarray(disc_logits_all[a], dtype=np.float64))
        for a in MODEL_ARMS
    }

    # 2. Calibrate tau_oof, tau_r50, tau_1ff strictly on Discovery 5-fold OOF (ZERO Public OOD-01 peeking!)
    disc_cal: dict[str, dict] = {}
    disc_op_arms: dict[str, dict] = {}
    disc_n_docs = len(disc_all_docs)
    for a in MODEL_ARMS:
        cal = calibrate_tau_oof(disc_scores[a], disc_y_arr, n_docs=disc_n_docs)
        tau_r50 = g05.select_tau_for_recall(disc_scores[a], disc_y_arr, target_recall=G05_MIN_RECALL)
        tau_1ff = g05.select_tau_for_ff_budget(disc_scores[a], disc_y_arr, disc_n_docs, max_ff_per_doc=G05_MAX_FF_PER_DOC)
        disc_cal[a] = {**cal, 'tau_r50': float(tau_r50), 'tau_1ff': float(tau_1ff)}
        disc_op_arms[a] = _evaluate_fixed_tau_operational(
            disc_scores[a], disc_y_arr, disc_docs_all,
            all_docs=disc_all_docs,
            tau_oof=cal['tau_oof'],
            tau_selection_mode=cal['selection_mode'],
            tau_r50=tau_r50,
            tau_1ff=tau_1ff,
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=DISCOVERY_OP_BOOT_SEED,
        )

    disc_op_diffs = {
        dname: g05.paired_pr_auc_diff_bootstrap(
            disc_scores[a], disc_scores[b], disc_y_arr, disc_docs_all,
            all_docs=disc_all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=DISCOVERY_OP_BOOT_SEED,
        )
        for dname, a, b in PAIRED_DIFF_SPECS
    }

    disc_task_a, disc_task_b = _evaluate_task_a_and_b(
        disc_secs, disc_all_docs, fold_models, fold_hybrid,
        task_a_seed=DISCOVERY_TASK_A_BOOT_SEED,
        task_b_seed=DISCOVERY_TASK_B_BOOT_SEED,
        bootstrap_draws=bootstrap_draws,
    )

    # 3. Full-Discovery fit + Discovery-OOF frozen hybrid_oof & tau_oof zero-shot transfer to Public OOD-01
    full_models = _fit_all_roles(disc_secs, BASE_LOGISTIC_ARMS, vec_dim)
    full_hybrid = _select_hybrid_w(
        np.asarray(disc_logits_all['bge_topic'], dtype=np.float64),
        np.asarray(disc_logits_all['d161_move_plus_marks'], dtype=np.float64),
        disc_y_arr,
    )
    pub_secs_f0 = [{**s, 'fold': 0} for s in pub_secs]
    pub_lg, pub_y_arr, pub_docs_all, _ = _collect_operational_logits(pub_secs_f0, full_models, BASE_LOGISTIC_ARMS)
    pub_scores: dict[str, np.ndarray] = {
        a: _sigmoid(pub_lg[a]) for a in BASE_LOGISTIC_ARMS
    }
    pub_scores['hybrid_oof'] = np.asarray(
        [
            _apply_hybrid_blend(float(b_l), float(m_l), full_hybrid)
            for b_l, m_l in zip(pub_lg['bge_topic'], pub_lg['d161_move_plus_marks'], strict=True)
        ],
        dtype=np.float64,
    )

    pub_op_arms: dict[str, dict] = {}
    for a in MODEL_ARMS:
        pub_op_arms[a] = _evaluate_fixed_tau_operational(
            pub_scores[a], pub_y_arr, pub_docs_all,
            all_docs=pub_all_docs,
            tau_oof=disc_cal[a]['tau_oof'],
            tau_selection_mode=disc_cal[a]['selection_mode'],
            tau_r50=disc_cal[a]['tau_r50'],
            tau_1ff=disc_cal[a]['tau_1ff'],
            bootstrap_draws=bootstrap_draws,
            bootstrap_seed=PUBLIC_OP_BOOT_SEED,
        )

    pub_op_diffs = {
        dname: g05.paired_pr_auc_diff_bootstrap(
            pub_scores[a], pub_scores[b], pub_y_arr, pub_docs_all,
            all_docs=pub_all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=PUBLIC_OP_BOOT_SEED,
        )
        for dname, a, b in PAIRED_DIFF_SPECS
    }

    pub_task_a, pub_task_b = _evaluate_task_a_and_b(
        pub_secs_f0, pub_all_docs, {0: full_models}, {0: full_hybrid},
        task_a_seed=PUBLIC_TASK_A_BOOT_SEED,
        task_b_seed=PUBLIC_TASK_B_BOOT_SEED,
        bootstrap_draws=bootstrap_draws,
    )

    return {
        'discovery_cv': {
            'counts': {
                'docs': len(disc_all_docs),
                'sections_ge1_substantive': len(disc_secs),
                'eligible_sections_2_to_7': sum(1 for s in disc_secs if 2 <= s['n_present_roles'] <= NUM_SUBSTANTIVE - 1),
                'operational_positives': int(np.sum(disc_y_arr == 1)),
                'operational_negatives': int(np.sum(disc_y_arr == 0)),
            },
            'hybrid_oof_folds': {str(k): fold_hybrid[k] for k in range(N_FOLDS)},
            'calibration': disc_cal,
            'operational': {'arms': disc_op_arms, 'paired_diffs': disc_op_diffs},
            'task_a': disc_task_a,
            'task_b': disc_task_b,
        },
        'public_ood': {
            'counts': {
                'docs': len(pub_all_docs),
                'sections_ge1_substantive': len(pub_secs),
                'eligible_sections_2_to_7': sum(1 for s in pub_secs if 2 <= s['n_present_roles'] <= NUM_SUBSTANTIVE - 1),
                'operational_positives': int(np.sum(pub_y_arr == 1)),
                'operational_negatives': int(np.sum(pub_y_arr == 0)),
            },
            'frozen_transfer_hybrid_params': full_hybrid,
            'operational': {'arms': pub_op_arms, 'paired_diffs': pub_op_diffs},
            'task_a': pub_task_a,
            'task_b': pub_task_b,
        },
    }


def evaluate_verdicts(
    *,
    op_arms_pub: dict[str, dict[str, float | None]],
    delta_hybrid_vs_topic: dict[str, float | None],
    delta_moves_marks_vs_topic: dict[str, float | None],
) -> dict[str, str]:
    """Apply exhaustive frozen D-187 verdicts in strict order (unrounded; fails closed on None/NaN)."""
    def _ge(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) >= bar

    def _le(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) <= bar

    def _gt(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) > bar

    # Axis 1: missing_move_g05_operational_verdict
    clears = False
    partial = False
    for arm in D161_VERDICT_ARMS:
        m = op_arms_pub.get(arm) or {}
        p_op = m.get('precision')
        r_op = m.get('recall')
        ff = m.get('ff_clean_per_doc')
        if _ge(p_op, G05_MIN_PRECISION) and _ge(r_op, G05_MIN_RECALL) and _le(ff, G05_MAX_FF_PER_DOC):
            clears = True
        if _ge(p_op, G05_MIN_PRECISION) and _ge(r_op, G05_PARTIAL_MIN_RECALL) and _le(ff, G05_MAX_FF_PER_DOC):
            partial = True

    if clears:
        op_verdict = 'clears_g05_missing_move_bar'
    elif partial:
        op_verdict = 'partial_operational_signal_below_g05'
    else:
        op_verdict = 'missing_move_insufficient_for_g05'

    # Axis 2: missing_move_beyond_topic_verdict
    adds = False
    for d in (delta_hybrid_vs_topic, delta_moves_marks_vs_topic):
        if _gt(d.get('ci_lo'), 0.0) and _ge(d.get('figure'), BEYOND_TOPIC_MIN_DELTA):
            adds = True
    beyond_verdict = (
        'd161_moves_add_beyond_topic' if adds else 'd161_moves_marginal_or_redundant_vs_topic'
    )

    return {
        'missing_move_g05_operational_verdict': op_verdict,
        'missing_move_beyond_topic_verdict': beyond_verdict,
    }


# --- Step 2 loaders and runner (NEVER called in Step 1) ------------------------------------------------------

def _load_teacher_mark_vecs(table_path: Path) -> list[np.ndarray]:
    """Read teacher agreed binary marks (1.0 if A == B == True, else 0.0) in row order."""
    out: list[np.ndarray] = []
    with Path(table_path).open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            obj = json.loads(raw)
            m_dict = obj.get('marks') or {}
            vec = np.zeros(NUM_MARKS, dtype=np.float64)
            for i, m_name in enumerate(MARKS):
                cell = m_dict.get(m_name) or {}
                if cell.get('A') is True and cell.get('B') is True:
                    vec[i] = 1.0
            out.append(vec)
    return out


def _load_mv153_records(at: At) -> tuple[list[dict], list[dict], int]:
    """Load Discovery & Public OOD-01 sentence records with teacher/student roles, marks, and doc-centered BGE."""
    paths = _pinned_paths(at)
    disc_base = mv142._load_split_records(
        paths['mv84/sections_compat.jsonl'], paths['mv134/table-discovery.jsonl'],
        has_folds=True, label='discovery',
    )
    pub_base = mv142._load_split_records(
        paths['ood01/sections.jsonl'], paths['mv134/table-public.jsonl'],
        has_folds=False, label='public_ood',
    )
    disc_t_marks = _load_teacher_mark_vecs(paths['mv134/table-discovery.jsonl'])
    pub_t_marks = _load_teacher_mark_vecs(paths['mv134/table-public.jsonl'])

    # Map discovery sentences into MV-135 OOF predictions.npz active-section index
    disc_sec_lens, disc_sec_order = sd._read_structural_sections(
        paths['mv84/sections_compat.jsonl'], 'mv84/sections_compat.jsonl',
    )
    active_disc_secs = {(r['doc'], r['section']) for r in disc_base}
    place: dict[tuple[str, str, int], int] = {}
    cursor = 0
    for sec_key in disc_sec_order:
        if sec_key not in active_disc_secs:
            continue
        n_s = sum(disc_sec_lens[sec_key])
        for i in range(n_s):
            place[(sec_key[0], sec_key[1], i)] = cursor + i
        cursor += n_s
    disc_indices = np.array([place[(r['doc'], r['section'], r['sentence'])] for r in disc_base], dtype=np.int64)

    with np.load(paths['mv135/score/predictions.npz'], allow_pickle=False) as npz135:
        disc_r_probs = np.asarray(npz135['private__role'], dtype=np.float64)[:, disc_indices, :].mean(axis=0)
        disc_m_probs = np.stack(
            [np.asarray(npz135[f'private__{m}'], dtype=np.float64)[:, disc_indices, 1].mean(axis=0) for m in MARKS],
            axis=1,
        )

    with np.load(paths['mv92/vectors.npz'], allow_pickle=False) as npz92:
        disc_bge = np.asarray(npz92['bge_m3_indep'], dtype=np.float64)

    with np.load(paths['mv141/predictions.npz'], allow_pickle=False) as npz141:
        pub_r_probs = np.asarray(npz141['role'], dtype=np.float64)
        pub_m_probs = np.stack([np.asarray(npz141[m], dtype=np.float64)[:, 1] for m in MARKS], axis=1)

    pub_sec_lens, _ = sd._read_structural_sections(paths['ood01/sections.jsonl'], 'ood01/sections.jsonl')
    pub_sent_to_p_in: dict[tuple[str, str, int], tuple[int, int]] = {}
    for (doc, sec), para_lens in pub_sec_lens.items():
        cur = 0
        for p_idx, plen in enumerate(para_lens):
            for in_p_idx in range(plen):
                pub_sent_to_p_in[(doc, sec, cur)] = (p_idx, in_p_idx)
                cur += 1
    with np.load(paths['ood_rd04/ood_bge_vectors.npz'], allow_pickle=False) as npz_ood:
        sids = [str(x) for x in npz_ood['sent_ids'].tolist()]
        sid_to_idx = {sid: idx for idx, sid in enumerate(sids)}
        ood_vecs = np.asarray(npz_ood['vectors'], dtype=np.float64)
    pub_bge_idx = [
        sid_to_idx[f"{r['doc']}::{r['section']}::p{pub_sent_to_p_in[(r['doc'], r['section'], r['sentence'])][0]}::s{pub_sent_to_p_in[(r['doc'], r['section'], r['sentence'])][1]}"]
        for r in pub_base
    ]
    pub_bge = ood_vecs[np.asarray(pub_bge_idx, dtype=np.int64)]

    def _assemble(base: list[dict], t_marks: list[np.ndarray], r_probs: np.ndarray, m_probs: np.ndarray, bge: np.ndarray) -> list[dict]:
        doc_sums: dict[str, np.ndarray] = {}
        doc_cnts: dict[str, int] = {}
        for rec, bv in zip(base, bge, strict=True):
            d = rec['doc']
            doc_sums[d] = bv.copy() if d not in doc_sums else (doc_sums[d] + bv)
            doc_cnts[d] = doc_cnts.get(d, 0) + 1
        doc_means = {d: doc_sums[d] / float(doc_cnts[d]) for d in doc_sums}

        out: list[dict] = []
        for rec, tm, rp, mp, bv in zip(base, t_marks, r_probs, m_probs, bge, strict=True):
            s_idx = int(np.argmax(rp))
            s_onehot = np.zeros(NUM_ROLES, dtype=np.float64)
            s_onehot[s_idx] = 1.0
            out.append({
                'doc': rec['doc'],
                'section': rec['section'],
                'sentence': rec['sentence'],
                'fold': rec['fold'],
                'teacher_role_idx': rec['hard_role_idx'],
                'teacher_role_vec': rec['role_vec'],
                'teacher_mark_vec': tm,
                'student_role_idx': s_idx,
                'student_role_soft': rp,
                'student_role_hard': s_onehot,
                'student_mark_vec': mp,
                'bge_centered': bv - doc_means[rec['doc']],
            })
        return out

    disc_full = _assemble(disc_base, disc_t_marks, disc_r_probs, disc_m_probs, disc_bge)
    pub_full = _assemble(pub_base, pub_t_marks, pub_r_probs, pub_m_probs, pub_bge)
    return disc_full, pub_full, int(disc_bge.shape[1])


def _project_surface_records(records: list[dict], *, surface: str, mode: str) -> list[dict]:
    out: list[dict] = []
    for r in records:
        if surface == 'all_student_eligible':
            disc_role = r['student_role_idx']
            role_vec = r['student_role_soft'] if mode == 'soft' else r['student_role_hard']
            mark_vec = r['student_mark_vec']
        elif surface == 'teacher_eligible':
            if r['teacher_role_idx'] is None:
                continue
            disc_role = r['teacher_role_idx']
            if mode == 'teacher':
                role_vec = r['teacher_role_vec']
                mark_vec = r['teacher_mark_vec']
            elif mode == 'student_soft':
                role_vec = r['student_role_soft']
                mark_vec = r['student_mark_vec']
            elif mode == 'student_hard':
                role_vec = r['student_role_hard']
                mark_vec = r['student_mark_vec']
            else:
                raise _refuse(f'unknown teacher_eligible mode {mode!r}')
        else:
            raise _refuse(f'unknown surface {surface!r}')

        out.append({
            'doc': r['doc'],
            'section': r['section'],
            'sentence': r['sentence'],
            'fold': r['fold'],
            'disc_role': disc_role,
            'role_vec': role_vec,
            'mark_vec': mark_vec,
            'bge_centered': r['bge_centered'],
        })
    return out


def run(at: At = PRODUCTION, *, bootstrap_draws: int = BOOTSTRAP_DRAWS) -> dict:
    """Execute MV-153 Step 2 (pure CPU; ONLY after Step 1 D-034 audit & merge)."""
    out = Path(at.out)
    res_path = out / 'results.json'
    if res_path.exists():
        raise _refuse('results.json already exists')

    vf = verify_freeze(at, allow_step2=True)
    disc_full, pub_full, vec_dim = _load_mv153_records(at)
    disc_docs = sorted({r['doc'] for r in disc_full})
    pub_docs = sorted({r['doc'] for r in pub_full})

    surfaces: dict[str, dict] = {
        'all_student_eligible': {},
        'teacher_eligible': {},
    }
    for mode in ('soft', 'hard'):
        d_secs = build_section_records(_project_surface_records(disc_full, surface='all_student_eligible', mode=mode))
        p_secs = build_section_records(_project_surface_records(pub_full, surface='all_student_eligible', mode=mode))
        surfaces['all_student_eligible'][mode] = evaluate_surface(
            d_secs, disc_docs, p_secs, pub_docs, vec_dim=vec_dim, bootstrap_draws=bootstrap_draws,
        )

    for mode in ('teacher', 'student_soft', 'student_hard'):
        d_secs = build_section_records(_project_surface_records(disc_full, surface='teacher_eligible', mode=mode))
        p_secs = build_section_records(_project_surface_records(pub_full, surface='teacher_eligible', mode=mode))
        surfaces['teacher_eligible'][mode] = evaluate_surface(
            d_secs, disc_docs, p_secs, pub_docs, vec_dim=vec_dim, bootstrap_draws=bootstrap_draws,
        )

    # Evaluate exhaustive frozen D-187 verdicts on Public OOD-01 zero-shot all_student_eligible soft at tau_oof
    prim_pub = surfaces['all_student_eligible']['soft']['public_ood']
    op_arms_pub = {
        arm: {
            'precision': prim_pub['operational']['arms'][arm]['precision']['figure'],
            'recall': prim_pub['operational']['arms'][arm]['recall']['figure'],
            'ff_clean_per_doc': prim_pub['operational']['arms'][arm]['ff_clean_per_doc']['figure'],
        }
        for arm in D161_VERDICT_ARMS
    }
    verdicts = evaluate_verdicts(
        op_arms_pub=op_arms_pub,
        delta_hybrid_vs_topic=prim_pub['task_b']['paired_diffs']['hybrid_oof_minus_bge_topic'],
        delta_moves_marks_vs_topic=prim_pub['task_b']['paired_diffs']['d161_move_plus_marks_minus_bge_topic'],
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
        'bootstrap_draws': bootstrap_draws,
        'seeds': _seeds_dict(),
        'role_classes': list(ROLE_CLASSES),
        'substantive_roles': list(SUBSTANTIVE_ROLES),
        'marks': list(MARKS),
        'isolation': vf['isolation'],
        'structural_counts': vf['structural_counts'],
        'cloud_spend_usd': 0.0,
        'gpu_fits_run': 0,
        'llm_calls_made': 0,
        'surfaces': surfaces,
        'verdicts': verdicts,
    }
    results_obj = json.loads(json.dumps(results_obj, allow_nan=False))
    mtm._atomic_json(res_path, results_obj)
    results_obj['results_sha256'] = mtm._sha256_file(res_path)
    return results_obj


# --- CLI -----------------------------------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='MV-153 (D-187): Stage-1 D-161 Missing-Move Operational Check on Discovery CV & Public OOD-01.',
    )
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('freeze', 'verify-freeze', 'run'):
        sp = sub.add_parser(name)
        sp.add_argument('--out', type=Path, default=PRODUCTION.out)
        if name == 'verify-freeze':
            sp.add_argument('--allow-step2', action='store_true')
        if name == 'run':
            sp.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    at = PRODUCTION._replace(out=args.out)
    if args.cmd == 'freeze':
        res = freeze(at)
    elif args.cmd == 'verify-freeze':
        res = verify_freeze(at, allow_step2=args.allow_step2)
    else:
        res = run(at, bootstrap_draws=args.bootstrap_draws)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
