"""MV-143 (D-177): Stage-1 hybrid BGE-M3 + frozen D-161 9-head role-and-mark paragraph placement
on Discovery CV (24 docs) and external Public OOD-01 (40 docs).

Reuses the exact eligible multi-paragraph section & cluster-bootstrap primitives from
``experiments/d112_placement_discovery.py`` (``MV-85``) and ``experiments/d176_mv142_d161_structure_placement.py``
(``MV-142``) without modifying any prior module.

Strictly LLM-built and provisional (D-034, D-023, D-039, D-050, D-102, D-161, D-171, D-176, D-177):
no person judged a sentence, NOT a ``G-05`` pass, changes no flag/gate/default, pure CPU only,
``$0.00`` USD, zero GPU/LLM/network calls, and locked ``test_half`` is completely untouched.

Strict Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash pinned upstream
files as raw bytes and verify structural metadata, NPZ array headers (shape/dtype only), string
key alignment counts, and document-ID overlap isolation. They NEVER read or aggregate real role
or mark labels, model probability values, or embedding float values, and NEVER call ``numpy.load``.
Step 1 writes strictly 1 private file: ``/work/embed-write/output/moves/mv143-r313/freeze.json``.

Caller: its own command line, unwired in product code by design::

    python -m experiments.d177_mv143_hybrid_placement freeze
    python -m experiments.d177_mv143_hybrid_placement verify-freeze [--allow-step2]
    python -m experiments.d177_mv143_hybrid_placement run

Memory: O(N) over 6,037 discovery + 3,360 public sentences (<150 MB RAM).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import NamedTuple
import zipfile

import numpy as np
from numpy.lib import format as npy_fmt

from experiments import d112_placement_discovery as pd
from experiments import d112_structure_discovery as sd
from experiments import d119_mv122_production_checkpoint as mv122
from experiments import d171_mv141_prod_ood_check as mv141
from experiments import d176_mv142_d161_structure_placement as mv142
from experiments import move_tagger_multi as mtm

ROW = 'MV-143'
GATE = 'd177_mv143_hybrid_placement'
DECISION = 'D-177'
VERSION = 'd177-mv143-hybrid-placement-v1'
REPO = Path(__file__).resolve().parents[1]

ROLE_CLASSES = tuple(mv122.ROLE_CLASSES)
MARKS = tuple(mv141.MARKS)
NUM_ROLES = len(ROLE_CLASSES)
NUM_MARKS = len(MARKS)
N_FOLDS = 5
LAPLACE_ALPHA = 1.0
BOOTSTRAP_DRAWS = 2000
TIE_ATOL = 1e-12
MIN_PARA_SENTS = 2
MIN_ELIGIBLE_PARAS = 2
DEFAULT_BGE_DIM = 1024
W_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)

# Deterministic seeds
DISCOVERY_BOOT_SEED = 143100
DISCOVERY_INTRUDER_SEED = 143101
DISCOVERY_INTRUDER_BOOT_SEED = 143102
PUBLIC_BOOT_SEED = 143200
PUBLIC_INTRUDER_SEED = 143201
PUBLIC_INTRUDER_BOOT_SEED = 143202

STEP1_FILES = frozenset({'freeze.json'})
STEP2_ALLOWED_FILES = frozenset({'freeze.json', 'results.json'})

DEFAULT_EXPECTED_SHA256: dict[str, str] = {
    **mv142.DEFAULT_EXPECTED_SHA256,
    'mv84/table_compat.jsonl': 'cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566',
    'mv92/freeze.json': '538b1127376c73252c0cc55e35f81dc2fc342ead901c6a03c1ef3baccb72dbb5',
    'mv92/vectors.npz': '9a4e1dab2a16a8c8c3fce0468b4f9813cbff7555633621a66a508901007f7939',
    'ood_rd04/ood_bge_vectors.npz': 'a6e18bdb3230a59ec91e480b9297f93cc164aeaa8da4e7f38a110658e36a14c4',
}

DISCLAIMER = (
    'LLM-built and provisional (D-034, D-023, D-039, D-050, D-102, D-161, D-171, D-176, D-177): '
    'both discovery and public OOD-01 reference roles are two local language models agreeing (MV-134), '
    'student 9-head role+mark predictions come from MV-135 OOF and MV-141 production serve bundle, '
    'and BGE-M3 embeddings come from MV-92 and public-ood-rd04. No person judged a sentence, NOT a '
    'G-05 pass, unwired by design, changes no flag/gate/default, pure CPU ($0.00 USD), and locked '
    'private test_half is completely untouched.'
)

VERDICT_RULES = {
    'marks_over_roles_verdict': {
        'marks_improve_placement': (
            '((discovery_cv paired delta home_pair_acc ci_lo > 0.0 AND public_ood paired delta home_pair_acc ci_lo > 0.0) '
            'OR (discovery_cv paired delta intruder_auc ci_lo > 0.0 AND public_ood paired delta intruder_auc ci_lo > 0.0)) '
            'AND no primary metric harmed (all 4 ci_hi >= 0.0) on either split'
        ),
        'marks_harm_placement': (
            'any primary metric (home_pair_acc or intruder_auc) paired delta ci_hi < 0.0 on either split'
        ),
        'no_clear_mark_gain': 'otherwise',
    },
    'hybrid_over_bge_verdict': {
        'd161_improves_over_bge': (
            'discovery_cv AND public_ood paired delta (hybrid_bge_plus_d161 - bge_only) '
            'home_pair_acc ci_lo > 0.0 AND intruder_auc ci_lo > 0.0 on BOTH splits'
        ),
        'partial_hybrid_gain': (
            'not d161_improves_over_bge AND '
            '(lower 95% CI > 0.0 on at least one primary metric on both splits or on discovery_cv) '
            'AND no primary metric harmed (all 4 ci_hi >= 0.0) on either split'
        ),
        'hybrid_harms_bge': (
            'any primary metric (home_pair_acc or intruder_auc) paired delta ci_hi < 0.0 on either split'
        ),
        'no_gain_over_bge': 'otherwise',
    },
    'bge_baseline_verdict': {
        'bge_strong_and_transfers': (
            'bge_only home_pair_acc ci_lo > 0.70 AND intruder_auc ci_lo > 0.70 on BOTH discovery_cv AND public_ood'
        ),
        'bge_holds_and_transfers': (
            'not bge_strong_and_transfers AND '
            'bge_only home_pair_acc ci_lo > 0.55 AND intruder_auc ci_lo > 0.55 on BOTH discovery_cv AND public_ood'
        ),
        'bge_not_shown': 'otherwise',
    },
}


class At(NamedTuple):
    """All pinned input and output paths for MV-143. Only ``out`` is ever written."""
    out: Path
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
    out=mv122.MOVES / 'mv143-r313',
    mv134_dir=mv122.MOVES / 'mv134-r313',
    mv135_dir=mv122.MOVES / 'mv135-r313',
    mv141_dir=mv122.MOVES / 'mv141-r313',
    mv84_dir=mv122.MOVES / 'mv84-r313',
    mv92_dir=mv122.MOVES / 'mv92-r313',
    ood_dir=Path('/work/embed-write/output/public-ood-eval'),
    ood_rd04_dir=Path('/work/embed-write/output/public-ood-rd04'),
    mv40_freeze=mv122.MOVES / 'mv40-r313' / 'freeze.json',
    mv33_freeze=mv122.MOVES / 'mv33-r313' / 'freeze.json',
)


def _refuse(msg: str) -> SystemExit:
    return SystemExit(f'refused: {msg}')


def _is_finite_num(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _code_hashes() -> dict[str, str]:
    modules = (
        Path(__file__),
        Path(mv142.__file__),
        Path(mv141.__file__),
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


def _seeds_dict() -> dict[str, int]:
    return {
        'discovery_boot': DISCOVERY_BOOT_SEED,
        'discovery_intruder': DISCOVERY_INTRUDER_SEED,
        'discovery_intruder_boot': DISCOVERY_INTRUDER_BOOT_SEED,
        'public_boot': PUBLIC_BOOT_SEED,
        'public_intruder': PUBLIC_INTRUDER_SEED,
        'public_intruder_boot': PUBLIC_INTRUDER_BOOT_SEED,
    }


def _pinned_paths(at: At) -> dict[str, Path]:
    return {
        'mv134/table-discovery.jsonl': Path(at.mv134_dir) / 'table-discovery.jsonl',
        'mv134/table-public.jsonl': Path(at.mv134_dir) / 'table-public.jsonl',
        'mv135/results.json': Path(at.mv135_dir) / 'results.json',
        'mv135/score/score.json': Path(at.mv135_dir) / 'score' / 'score.json',
        'mv135/score/predictions.npz': Path(at.mv135_dir) / 'score' / 'predictions.npz',
        'mv141/predictions.npz': Path(at.mv141_dir) / 'predictions.npz',
        'mv141/results.json': Path(at.mv141_dir) / 'results.json',
        'mv141/score_meta.json': Path(at.mv141_dir) / 'score_meta.json',
        'mv84/sections_compat.jsonl': Path(at.mv84_dir) / 'sections_compat.jsonl',
        'mv84/table_compat.jsonl': Path(at.mv84_dir) / 'table_compat.jsonl',
        'mv84/plan.json': Path(at.mv84_dir) / 'plan.json',
        'mv92/freeze.json': Path(at.mv92_dir) / 'freeze.json',
        'mv92/vectors.npz': Path(at.mv92_dir) / 'vectors.npz',
        'ood01/sections.jsonl': Path(at.ood_dir) / 'sections.jsonl',
        'ood_rd04/ood_bge_vectors.npz': Path(at.ood_rd04_dir) / 'ood_bge_vectors.npz',
        'mv40/freeze.json': Path(at.mv40_freeze),
        'mv33/freeze.json': Path(at.mv33_freeze),
    }


def _read_npz_headers(path: Path, label: str) -> dict[str, dict[str, object]]:
    """Read ONLY .npy array headers (shape, dtype) from an NPZ archive; NEVER reads array values."""
    p = Path(path)
    if not p.is_file():
        raise _refuse(f'{label} is missing')
    headers: dict[str, dict[str, object]] = {}
    with zipfile.ZipFile(p, 'r') as zf:
        for name in sorted(zf.namelist()):
            if not name.endswith('.npy'):
                continue
            with zf.open(name) as fh:
                major, minor = npy_fmt.read_magic(fh)
                if (major, minor) == (1, 0):
                    shape, _fortran, dtype = npy_fmt.read_array_header_1_0(fh)
                elif (major, minor) == (2, 0):
                    shape, _fortran, dtype = npy_fmt.read_array_header_2_0(fh)
                else:
                    raise _refuse(f'{label}:{name} unsupported npy version {(major, minor)}')
                headers[name[:-4]] = {'shape': list(shape), 'dtype': str(dtype)}
    return headers


def _read_npz_string_array(path: Path, member: str, label: str) -> list[str]:
    """Read ONLY a 1-D Unicode string array (e.g. sent_ids) from an NPZ; refuses numeric arrays."""
    p = Path(path)
    if not p.is_file():
        raise _refuse(f'{label} is missing')
    with zipfile.ZipFile(p, 'r') as zf:
        target = f'{member}.npy'
        if target not in zf.namelist():
            raise _refuse(f'{label} missing {member}')
        with zf.open(target) as fh:
            major, minor = npy_fmt.read_magic(fh)
            if (major, minor) == (1, 0):
                shape, _fortran, dtype = npy_fmt.read_array_header_1_0(fh)
            elif (major, minor) == (2, 0):
                shape, _fortran, dtype = npy_fmt.read_array_header_2_0(fh)
            else:
                raise _refuse(f'{label}:{target} unsupported npy version {(major, minor)}')
            if dtype.kind not in ('U', 'S') or len(shape) != 1:
                raise _refuse(f'{label}:{member} must be a 1-D string array, got {dtype} {shape}')
        with zf.open(target) as fh:
            arr = npy_fmt.read_array(fh, allow_pickle=False)
    return [str(x) for x in arr.tolist()]


def _read_ordered_table_keys(path: Path, label: str) -> list[tuple[str, str, int]]:
    """Read ONLY (doc, section, sentence) keys in row order; NEVER reads role or mark labels."""
    p = Path(path)
    if not p.is_file():
        raise _refuse(f'{label} is missing')
    keys: list[tuple[str, str, int]] = []
    with p.open('r', encoding='utf-8') as fh:
        for i, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            obj = json.loads(raw, object_pairs_hook=mtm._once(f'{label} line {i}'))
            doc = mtm._req(obj, 'doc', mtm._is_str, f'{label} line {i}')
            sec = mtm._req(obj, 'section', mtm._is_str, f'{label} line {i}')
            sent = mtm._req(obj, 'sentence', lambda x: mtm._is_int(x) and x >= 0, f'{label} line {i}')
            keys.append((doc, sec, sent))
    if not keys:
        raise _refuse(f'{label} is empty')
    return keys


# --- Step 1: verify_inputs, freeze, verify_freeze (ZERO label/prob/vector value reads, ZERO np.load) -----------

def verify_inputs(at: At = PRODUCTION) -> dict:
    """Verify all pinned SHA-256 digests, NPZ headers, 100% key alignment, and isolation ONLY."""
    paths = _pinned_paths(at)
    exp = at.expected_sha256 or {}
    upstream_sha256: dict[str, str] = {}
    for key, fpath in paths.items():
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

    # Verify structural sections & tables (NEVER reads role/marks)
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

    # Verify MV-135 score.json & MV-141 score_meta.json hash/size links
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
    hdr135 = _read_npz_headers(paths['mv135/score/predictions.npz'], 'mv135/score/predictions.npz')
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

    hdr141 = _read_npz_headers(paths['mv141/predictions.npz'], 'mv141/predictions.npz')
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
    keys84 = _read_ordered_table_keys(paths['mv84/table_compat.jsonl'], 'mv84/table_compat.jsonl')
    keys134_disc = _read_ordered_table_keys(paths['mv134/table-discovery.jsonl'], 'mv134/table-discovery.jsonl')
    if keys84 != keys134_disc:
        raise _refuse('mv84/table_compat.jsonl and mv134/table-discovery.jsonl row keys differ')
    hdr92 = _read_npz_headers(paths['mv92/vectors.npz'], 'mv92/vectors.npz')
    if 'bge_m3_indep' not in hdr92:
        raise _refuse('mv92/vectors.npz missing bge_m3_indep')
    n_disc = disc_meta['counts']['sentences']
    if hdr92['bge_m3_indep']['shape'] != [n_disc, at.bge_dim]:
        raise _refuse(
            f'mv92/vectors.npz bge_m3_indep shape {hdr92["bge_m3_indep"]["shape"]} != [{n_disc}, {at.bge_dim}]'
        )

    # Verify Public OOD-01 BGE-M3 alignment via string sent_ids ONLY (NEVER reads float vectors)
    hdr_ood_bge = _read_npz_headers(paths['ood_rd04/ood_bge_vectors.npz'], 'ood_rd04/ood_bge_vectors.npz')
    if 'vectors' not in hdr_ood_bge or 'sent_ids' not in hdr_ood_bge:
        raise _refuse('ood_rd04/ood_bge_vectors.npz missing vectors or sent_ids')
    ood_vec_shape = hdr_ood_bge['vectors']['shape']
    ood_sid_shape = hdr_ood_bge['sent_ids']['shape']
    if len(ood_vec_shape) != 2 or ood_vec_shape[1] != at.bge_dim or ood_sid_shape != [ood_vec_shape[0]]:
        raise _refuse(f'ood_bge_vectors.npz header shape mismatch: vectors={ood_vec_shape}, sent_ids={ood_sid_shape}')

    ood_sids = _read_npz_string_array(paths['ood_rd04/ood_bge_vectors.npz'], 'sent_ids', 'ood_bge_vectors.npz')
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
    keys134_pub = _read_ordered_table_keys(paths['mv134/table-public.jsonl'], 'mv134/table-public.jsonl')
    pub_matched = 0
    for doc, sec, s_idx in keys134_pub:
        p_idx, in_p_idx = pub_sent_to_p_in[(doc, sec, s_idx)]
        sid = f'{doc}::{sec}::p{p_idx}::s{in_p_idx}'
        if sid in ood_sid_set:
            pub_matched += 1
    if pub_matched != n_pub:
        raise _refuse(f'public OOD-01 BGE alignment incomplete: {pub_matched}/{n_pub} matched')

    # Strict isolation: 0 overlap with test_half (29), mv33 (7), and discovery vs public
    mv40_doc = mtm._load_json(paths['mv40/freeze.json'], 'mv40/freeze.json')
    test_order = (mv40_doc.get('test') or {}).get('order') or []
    test_half_docs = {s['section'][0] for s in test_order}
    if not test_half_docs:
        raise _refuse('mv40/freeze.json missing test.order')

    mv33_doc = mtm._load_json(paths['mv33/freeze.json'], 'mv33/freeze.json')
    mv33_docs = {s['key'][0] for s in (mv33_doc.get('sections') or [])}
    if not mv33_docs:
        raise _refuse('mv33/freeze.json missing sections')

    disc_docs = disc_meta['docs']
    pub_docs = pub_meta['docs']
    all_eval_docs = disc_docs | pub_docs

    disc_pub_ov = len(disc_docs & pub_docs)
    th_ov = len(all_eval_docs & test_half_docs)
    mv33_ov = len(all_eval_docs & mv33_docs)

    if disc_pub_ov != 0:
        raise _refuse(f'discovery and public OOD-01 share {disc_pub_ov} document(s)')
    if th_ov != 0:
        raise _refuse(f'evaluated documents overlap locked test_half by {th_ov} document(s)')
    if mv33_ov != 0:
        raise _refuse(f'evaluated documents overlap MV-33 by {mv33_ov} document(s)')

    isolation = {
        'discovery_docs': len(disc_docs),
        'public_docs': len(pub_docs),
        'test_half_docs_checked': len(test_half_docs),
        'mv33_docs_checked': len(mv33_docs),
        'discovery_public_overlap': disc_pub_ov,
        'test_half_overlap': th_ov,
        'mv33_overlap': mv33_ov,
    }
    structural_counts = {
        'discovery': {
            **disc_meta['counts'],
            'plan_context_sentences': plan_total_sents,
        },
        'public_ood': pub_meta['counts'],
    }
    alignment = {
        'discovery': {
            'table_sentences': n_disc,
            'bge_rows': hdr92['bge_m3_indep']['shape'][0],
            'bge_dim': hdr92['bge_m3_indep']['shape'][1],
            'bge_dtype': hdr92['bge_m3_indep']['dtype'],
            'matched_sentences': n_disc,
            'match_rate': 1.0,
            'mv135_role_header': hdr135['private__role'],
            'mv135_mark_heads_verified': len(MARKS),
        },
        'public_ood': {
            'table_sentences': n_pub,
            'bge_pool_rows': ood_vec_shape[0],
            'bge_dim': ood_vec_shape[1],
            'bge_dtype': hdr_ood_bge['vectors']['dtype'],
            'matched_sentences': pub_matched,
            'match_rate': 1.0,
            'mv141_role_header': hdr141['role'],
            'mv141_mark_heads_verified': len(MARKS),
        },
    }
    return {
        'upstream_sha256': upstream_sha256,
        'role_classes': list(ROLE_CLASSES),
        'marks': list(MARKS),
        'isolation': isolation,
        'structural_counts': structural_counts,
        'alignment': alignment,
    }


def _step2_commands(out: Path) -> dict[str, str]:
    return {
        'verify_freeze': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-143 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
            'PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze --out {out}'
        ),
        'run': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 15m -n "embed-write MV-143 Step 2 run" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
            'PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} run --out {out}'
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
        'predictions_values_loaded': False,
        'vector_values_loaded': False,
        'labels_inspected': False,
        'cloud_spend_usd': 0.0,
        'bootstrap_draws': BOOTSTRAP_DRAWS,
        'w_grid': list(W_GRID),
        'seeds': _seeds_dict(),
        'role_classes': verified['role_classes'],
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
    """Execute MV-143 Step 1 blind freeze (pure CPU, ZERO label/prob/vector reads, 1 file only)."""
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
        'out': str(out),
        'files': files,
        'freeze_sha256': mtm._sha256_file(frz_path),
        'code_sha256': body['code_sha256'],
        'isolation': body['isolation'],
        'structural_counts': body['structural_counts'],
        'alignment': body['alignment'],
        'step2_run': False,
        'predictions_values_loaded': False,
        'vector_values_loaded': False,
        'labels_inspected': False,
        'cloud_spend_usd': 0.0,
    }


def verify_freeze(at: At = PRODUCTION, *, allow_step2: bool = False) -> dict:
    """Fail-closed verification of MV-143 Step 1 freeze (ZERO label/prob/vector reads)."""
    out = Path(at.out)
    frz_path = out / 'freeze.json'
    if not frz_path.is_file():
        raise _refuse('freeze.json is missing')
    files = sorted(p.name for p in out.iterdir())
    allowed = STEP2_ALLOWED_FILES if allow_step2 else STEP1_FILES
    unexpected = sorted(set(files) - allowed)
    if unexpected:
        raise _refuse(f'unexpected file(s) in {out}: {unexpected}')

    stored = mtm._load_json(frz_path, 'mv143/freeze.json')
    if stored.get('row') != ROW or stored.get('gate') != GATE:
        raise _refuse('freeze.json row/gate mismatch')
    if stored.get('step2_run') is not False:
        raise _refuse('freeze.json must record step2_run=false')
    if (
        stored.get('predictions_values_loaded') is not False
        or stored.get('vector_values_loaded') is not False
        or stored.get('labels_inspected') is not False
    ):
        raise _refuse('freeze.json blindness flags must all be false')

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
        'isolation': stored['isolation'],
        'structural_counts': stored['structural_counts'],
        'alignment': stored['alignment'],
        'step2_run': False,
        'predictions_values_loaded': False,
        'vector_values_loaded': False,
        'labels_inspected': False,
    }


# --- Exhaustive frozen D-177 verdicts ---------------------------------------------------------------------------

def evaluate_verdicts(
    *,
    marks_disc_hp: tuple[float | None, float | None],
    marks_disc_ia: tuple[float | None, float | None],
    marks_pub_hp: tuple[float | None, float | None],
    marks_pub_ia: tuple[float | None, float | None],
    hybrid_disc_hp: tuple[float | None, float | None],
    hybrid_disc_ia: tuple[float | None, float | None],
    hybrid_pub_hp: tuple[float | None, float | None],
    hybrid_pub_ia: tuple[float | None, float | None],
    bge_disc_hp_lo: float | None,
    bge_disc_ia_lo: float | None,
    bge_pub_hp_lo: float | None,
    bge_pub_ia_lo: float | None,
) -> dict[str, str]:
    """Apply exhaustive pre-registered D-177 verdicts in strict order (fails closed on NaN/None)."""
    def _gt(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) > bar

    def _lt(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) < bar

    def _ge(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) >= bar

    # 1. marks_over_roles_verdict
    m_his = (marks_disc_hp[1], marks_disc_ia[1], marks_pub_hp[1], marks_pub_ia[1])
    m_harmed = any(_lt(hi, 0.0) for hi in m_his)
    m_all_nonharm = all(_ge(hi, 0.0) for hi in m_his)
    m_both_hp = _gt(marks_disc_hp[0], 0.0) and _gt(marks_pub_hp[0], 0.0)
    m_both_ia = _gt(marks_disc_ia[0], 0.0) and _gt(marks_pub_ia[0], 0.0)
    if (m_both_hp or m_both_ia) and m_all_nonharm:
        marks_verdict = 'marks_improve_placement'
    elif m_harmed:
        marks_verdict = 'marks_harm_placement'
    else:
        marks_verdict = 'no_clear_mark_gain'

    # 2. hybrid_over_bge_verdict
    h_his = (hybrid_disc_hp[1], hybrid_disc_ia[1], hybrid_pub_hp[1], hybrid_pub_ia[1])
    h_harmed = any(_lt(hi, 0.0) for hi in h_his)
    h_all_nonharm = all(_ge(hi, 0.0) for hi in h_his)
    h_all_pos = (
        _gt(hybrid_disc_hp[0], 0.0)
        and _gt(hybrid_disc_ia[0], 0.0)
        and _gt(hybrid_pub_hp[0], 0.0)
        and _gt(hybrid_pub_ia[0], 0.0)
    )
    h_disc_or_both = (
        _gt(hybrid_disc_hp[0], 0.0)
        or _gt(hybrid_disc_ia[0], 0.0)
    )
    if h_all_pos:
        hybrid_verdict = 'd161_improves_over_bge'
    elif h_disc_or_both and h_all_nonharm:
        hybrid_verdict = 'partial_hybrid_gain'
    elif h_harmed:
        hybrid_verdict = 'hybrid_harms_bge'
    else:
        hybrid_verdict = 'no_gain_over_bge'

    # 3. bge_baseline_verdict
    bge_los = (bge_disc_hp_lo, bge_disc_ia_lo, bge_pub_hp_lo, bge_pub_ia_lo)
    if all(_gt(lo, 0.70) for lo in bge_los):
        bge_verdict = 'bge_strong_and_transfers'
    elif all(_gt(lo, 0.55) for lo in bge_los):
        bge_verdict = 'bge_holds_and_transfers'
    else:
        bge_verdict = 'bge_not_shown'

    return {
        'marks_over_roles_verdict': marks_verdict,
        'hybrid_over_bge_verdict': hybrid_verdict,
        'bge_baseline_verdict': bge_verdict,
    }


# --- Step 2 mathematical primitives (tested on synthetic data in Step 1; NEVER run on real data in Step 1) ------

def _unit_norm(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if n <= 1e-12:
        return np.zeros_like(arr, dtype=np.float64)
    return arr / n


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _build_aligned_eligible(
    records: list[dict],
) -> tuple[list[tuple[tuple[str, str], dict[int, list[dict]]]], set[tuple[str, str, int]]]:
    """Build exact MV-142 Part B teacher-agreed eligible multi-paragraph sections."""
    teacher_agreed = [r for r in records if r['role'] is not None]
    return pd._build_eligible_sections(teacher_agreed, allowed_keys=None)


def _sample_intruders(
    eligible_sections: list[tuple[tuple[str, str], dict[int, list[dict]]]],
    *,
    seed: int,
) -> dict[tuple[str, str], tuple[int, int, int]]:
    """Sample one deterministic planted cross-paragraph intruder (p_src, intr_idx, p_dest) per section."""
    rng = np.random.default_rng(seed)
    out: dict[tuple[str, str], tuple[int, int, int]] = {}
    for sec_key, paras in eligible_sections:
        para_ids = sorted(paras)
        p_src = para_ids[int(rng.integers(0, len(para_ids)))]
        src_recs = paras[p_src]
        intr_idx = int(rng.integers(0, len(src_recs)))
        dest_cands = [p_id for p_id in para_ids if p_id != p_src]
        p_dest = dest_cands[int(rng.integers(0, len(dest_cands)))]
        out[sec_key] = (p_src, intr_idx, p_dest)
    return out


def _section_cosine_home_scores(
    paras: dict[int, list[dict]],
    arm_key: str,
) -> list[tuple[float, list[float], int]]:
    """Return list of (home_score, other_scores, n_paras) for every sentence in a section."""
    para_ids = sorted(paras)
    n_paras = len(para_ids)
    para_sums = {
        p_id: np.sum([r['vectors'][arm_key] for r in paras[p_id]], axis=0)
        for p_id in para_ids
    }
    para_lens = {p_id: float(len(paras[p_id])) for p_id in para_ids}
    out: list[tuple[float, list[float], int]] = []
    for p_home in para_ids:
        other_ids = [p_id for p_id in para_ids if p_id != p_home]
        for rec in paras[p_home]:
            u_s = rec['vectors'][arm_key]
            home_centroid = (para_sums[p_home] - u_s) / (para_lens[p_home] - 1.0)
            h_sc = _cosine_sim(u_s, home_centroid)
            o_scs = [_cosine_sim(u_s, para_sums[p_o] / para_lens[p_o]) for p_o in other_ids]
            out.append((h_sc, o_scs, n_paras))
    return out


def _section_cosine_intruder_scores(
    paras: dict[int, list[dict]],
    intruder_spec: tuple[int, int, int],
    arm_key: str,
) -> tuple[float, list[float], int]:
    """Return (intruder_score, native_scores, perturbed_len) for a section's planted intruder."""
    p_src, intr_idx, p_dest = intruder_spec
    intruder = paras[p_src][intr_idx]
    perturbed = [*paras[p_dest], intruder]
    s_tot = np.sum([u['vectors'][arm_key] for u in perturbed], axis=0)
    n_tot = float(len(perturbed))
    scores = [
        _cosine_sim(u['vectors'][arm_key], (s_tot - u['vectors'][arm_key]) / (n_tot - 1.0))
        for u in perturbed
    ]
    return scores[-1], scores[:-1], len(perturbed)


def _accumulate_home_stats(
    doc: str,
    scored_sents: list[tuple[float, list[float], int]],
    stats: dict[str, dict[str, float]],
) -> None:
    for h_sc, o_scs, n_paras in scored_sents:
        stats['chance_home_num'][doc] += 1.0 / n_paras
        stats['chance_home_den'][doc] += 1.0
        for os_val in o_scs:
            diff = h_sc - os_val
            if diff > TIE_ATOL:
                stats['pair_num'][doc] += 1.0
            elif abs(diff) <= TIE_ATOL:
                stats['pair_num'][doc] += 0.5
            stats['pair_den'][doc] += 1.0
        max_other = max(o_scs)
        if h_sc >= max_other - TIE_ATOL:
            n_ties = sum(1 for os_val in o_scs if abs(h_sc - os_val) <= TIE_ATOL)
            stats['top1_num'][doc] += 1.0 / (1.0 + n_ties)
        stats['top1_den'][doc] += 1.0


def _accumulate_intruder_stats(
    doc: str,
    intr_score: float,
    native_scores: list[float],
    perturbed_len: int,
    stats: dict[str, dict[str, float]],
) -> None:
    stats['chance_intr_num'][doc] += 1.0 / perturbed_len
    stats['chance_intr_den'][doc] += 1.0
    wins = 0.0
    for ns in native_scores:
        diff = ns - intr_score
        if diff > TIE_ATOL:
            wins += 1.0
        elif abs(diff) <= TIE_ATOL:
            wins += 0.5
    stats['auc_num'][doc] += wins / len(native_scores)
    stats['auc_den'][doc] += 1.0
    min_native = min(native_scores)
    if intr_score <= min_native + TIE_ATOL:
        n_ties = sum(1 for ns in native_scores if abs(ns - intr_score) <= TIE_ATOL)
        stats['intr_top1_num'][doc] += 1.0 / (1.0 + n_ties)
    stats['intr_top1_den'][doc] += 1.0


def _empty_doc_stats(all_docs: list[str]) -> dict[str, dict[str, float]]:
    keys = (
        'pair_num', 'pair_den', 'top1_num', 'top1_den', 'chance_home_num', 'chance_home_den',
        'auc_num', 'auc_den', 'intr_top1_num', 'intr_top1_den', 'chance_intr_num', 'chance_intr_den',
    )
    return {k: {d: 0.0 for d in all_docs} for k in keys}


def _summarize_doc_stats(
    all_docs: list[str],
    stats: dict[str, dict[str, float]],
    *,
    bootstrap_draws: int,
    boot_seed: int,
    intruder_boot_seed: int,
) -> dict:
    return {
        'home_pair_acc': pd._cluster_bootstrap_ratio(
            all_docs, stats['pair_num'], stats['pair_den'], draws=bootstrap_draws, seed=boot_seed,
        ),
        'home_top1_acc': pd._cluster_bootstrap_ratio(
            all_docs, stats['top1_num'], stats['top1_den'], draws=bootstrap_draws, seed=boot_seed,
        ),
        'chance_home_top1': pd._cluster_bootstrap_ratio(
            all_docs, stats['chance_home_num'], stats['chance_home_den'], draws=bootstrap_draws, seed=boot_seed,
        )['figure'],
        'intruder_auc': pd._cluster_bootstrap_ratio(
            all_docs, stats['auc_num'], stats['auc_den'], draws=bootstrap_draws, seed=intruder_boot_seed,
        ),
        'intruder_top1': pd._cluster_bootstrap_ratio(
            all_docs, stats['intr_top1_num'], stats['intr_top1_den'], draws=bootstrap_draws, seed=intruder_boot_seed,
        ),
        'chance_intruder_top1': pd._cluster_bootstrap_ratio(
            all_docs, stats['chance_intr_num'], stats['chance_intr_den'], draws=bootstrap_draws, seed=intruder_boot_seed,
        )['figure'],
    }


def _evaluate_cosine_arm(
    eligible_sections: list[tuple[tuple[str, str], dict[int, list[dict]]]],
    intruders: dict[tuple[str, str], tuple[int, int, int]],
    all_docs: list[str],
    arm_key: str,
    *,
    bootstrap_draws: int,
    boot_seed: int,
    intruder_boot_seed: int,
) -> tuple[dict, dict[str, dict[str, float]]]:
    stats = _empty_doc_stats(all_docs)
    for sec_key, paras in eligible_sections:
        doc = sec_key[0]
        scored = _section_cosine_home_scores(paras, arm_key)
        _accumulate_home_stats(doc, scored, stats)
        intr_sc, nat_scs, p_len = _section_cosine_intruder_scores(paras, intruders[sec_key], arm_key)
        _accumulate_intruder_stats(doc, intr_sc, nat_scs, p_len, stats)
    summary = _summarize_doc_stats(
        all_docs, stats, bootstrap_draws=bootstrap_draws, boot_seed=boot_seed, intruder_boot_seed=intruder_boot_seed,
    )
    return summary, stats


def _evaluate_mv142_loo_ll_diagnostic(
    eligible_sections: list[tuple[tuple[str, str], dict[int, list[dict]]]],
    intruders: dict[tuple[str, str], tuple[int, int, int]],
    all_docs: list[str],
    *,
    bootstrap_draws: int,
    boot_seed: int,
    intruder_boot_seed: int,
) -> dict:
    """Descriptive diagnostic reproducing MV-142 Part B Dirichlet-smoothed LOO log-likelihood."""
    stats = _empty_doc_stats(all_docs)
    for sec_key, paras in eligible_sections:
        doc = sec_key[0]
        para_ids = sorted(paras)
        n_paras = len(para_ids)
        para_sums = {p_id: np.sum([r['role_vec'] for r in paras[p_id]], axis=0) for p_id in para_ids}
        para_lens = {p_id: float(len(paras[p_id])) for p_id in para_ids}
        scored: list[tuple[float, list[float], int]] = []
        for p_home in para_ids:
            other_ids = [p_id for p_id in para_ids if p_id != p_home]
            for rec in paras[p_home]:
                q_s = rec['role_vec']
                h_sc = pd.score_role(q_s, para_sums[p_home] - q_s, para_lens[p_home] - 1.0, alpha=LAPLACE_ALPHA)
                o_scs = [pd.score_role(q_s, para_sums[p_o], para_lens[p_o], alpha=LAPLACE_ALPHA) for p_o in other_ids]
                scored.append((h_sc, o_scs, n_paras))
        _accumulate_home_stats(doc, scored, stats)

        p_src, intr_idx, p_dest = intruders[sec_key]
        perturbed = [*paras[p_dest], paras[p_src][intr_idx]]
        s_tot = np.sum([u['role_vec'] for u in perturbed], axis=0)
        n_tot = float(len(perturbed))
        scores = [pd.score_role(u['role_vec'], s_tot - u['role_vec'], n_tot - 1.0, alpha=LAPLACE_ALPHA) for u in perturbed]
        _accumulate_intruder_stats(doc, scores[-1], scores[:-1], len(perturbed), stats)

    return _summarize_doc_stats(
        all_docs, stats, bootstrap_draws=bootstrap_draws, boot_seed=boot_seed, intruder_boot_seed=intruder_boot_seed,
    )


def _fit_hybrid_params(
    train_sections: list[tuple[tuple[str, str], dict[int, list[dict]]]],
    intruders: dict[tuple[str, str], tuple[int, int, int]],
    *,
    primary_key: str,
    secondary_key: str,
    w_grid: tuple[float, ...] = W_GRID,
) -> dict:
    """Fit standardization (mean, std) and scalar weight w STRICTLY on train_sections."""
    prim_home_by_sec: list[list[tuple[float, list[float], int]]] = []
    sec_home_by_sec: list[list[tuple[float, list[float], int]]] = []
    prim_intr_by_sec: list[tuple[float, list[float], int]] = []
    sec_intr_by_sec: list[tuple[float, list[float], int]] = []

    prim_vals: list[float] = []
    sec_vals: list[float] = []
    for sec_key, paras in train_sections:
        ph = _section_cosine_home_scores(paras, primary_key)
        sh = _section_cosine_home_scores(paras, secondary_key)
        prim_home_by_sec.append(ph)
        sec_home_by_sec.append(sh)
        for h_sc, o_scs, _ in ph:
            prim_vals.append(h_sc)
            prim_vals.extend(o_scs)
        for h_sc, o_scs, _ in sh:
            sec_vals.append(h_sc)
            sec_vals.extend(o_scs)
        prim_intr_by_sec.append(_section_cosine_intruder_scores(paras, intruders[sec_key], primary_key))
        sec_intr_by_sec.append(_section_cosine_intruder_scores(paras, intruders[sec_key], secondary_key))

    p_arr = np.asarray(prim_vals, dtype=np.float64)
    s_arr = np.asarray(sec_vals, dtype=np.float64)
    p_mean = float(np.mean(p_arr)) if p_arr.size else 0.0
    p_std = float(np.std(p_arr)) if p_arr.size else 1.0
    if p_std <= 1e-12:
        p_std = 1.0
    s_mean = float(np.mean(s_arr)) if s_arr.size else 0.0
    s_std = float(np.std(s_arr)) if s_arr.size else 1.0
    if s_std <= 1e-12:
        s_std = 1.0

    best_w = float(w_grid[0])
    best_obj = -math.inf
    grid_scores: dict[str, dict[str, float]] = {}

    for w in sorted(float(x) for x in w_grid):
        pair_num = 0.0
        pair_den = 0.0
        for ph_sec, sh_sec in zip(prim_home_by_sec, sec_home_by_sec, strict=True):
            for (ph_h, ph_o, _), (sh_h, sh_o, _) in zip(ph_sec, sh_sec, strict=True):
                zh = (1.0 - w) * ((ph_h - p_mean) / p_std) + w * ((sh_h - s_mean) / s_std)
                for po, so in zip(ph_o, sh_o, strict=True):
                    zo = (1.0 - w) * ((po - p_mean) / p_std) + w * ((so - s_mean) / s_std)
                    diff = zh - zo
                    if diff > TIE_ATOL:
                        pair_num += 1.0
                    elif abs(diff) <= TIE_ATOL:
                        pair_num += 0.5
                    pair_den += 1.0
        hp_acc = (pair_num / pair_den) if pair_den > 0.0 else 0.0

        auc_num = 0.0
        auc_den = 0.0
        for (pi_i, pi_n, _), (si_i, si_n, _) in zip(prim_intr_by_sec, sec_intr_by_sec, strict=True):
            zi = (1.0 - w) * ((pi_i - p_mean) / p_std) + w * ((si_i - s_mean) / s_std)
            wins = 0.0
            for pn, sn in zip(pi_n, si_n, strict=True):
                zn = (1.0 - w) * ((pn - p_mean) / p_std) + w * ((sn - s_mean) / s_std)
                diff = zn - zi
                if diff > TIE_ATOL:
                    wins += 1.0
                elif abs(diff) <= TIE_ATOL:
                    wins += 0.5
            auc_num += wins / len(pi_n)
            auc_den += 1.0
        intr_auc = (auc_num / auc_den) if auc_den > 0.0 else 0.0

        obj = 0.5 * (hp_acc + intr_auc)
        grid_scores[f'{w:.1f}'] = {
            'train_home_pair_acc': hp_acc,
            'train_intruder_auc': intr_auc,
            'train_mean_obj': obj,
        }
        # Strict tie-breaking toward smaller w (iterating ascending)
        if obj > best_obj + TIE_ATOL:
            best_obj = obj
            best_w = w

    return {
        'w': best_w,
        'primary_mean': p_mean,
        'primary_std': p_std,
        'secondary_mean': s_mean,
        'secondary_std': s_std,
        'best_train_obj': best_obj,
        'grid_scores': grid_scores,
    }


def _score_sections_with_hybrid_params(
    eval_sections: list[tuple[tuple[str, str], dict[int, list[dict]]]],
    intruders: dict[tuple[str, str], tuple[int, int, int]],
    params: dict,
    *,
    primary_key: str,
    secondary_key: str,
    stats: dict[str, dict[str, float]],
    override_w: float | None = None,
) -> None:
    w = float(params['w']) if override_w is None else float(override_w)
    p_mean = float(params['primary_mean'])
    p_std = float(params['primary_std'])
    s_mean = float(params['secondary_mean'])
    s_std = float(params['secondary_std'])

    for sec_key, paras in eval_sections:
        doc = sec_key[0]
        ph_sec = _section_cosine_home_scores(paras, primary_key)
        sh_sec = _section_cosine_home_scores(paras, secondary_key)
        blended_home: list[tuple[float, list[float], int]] = []
        for (ph_h, ph_o, n_p), (sh_h, sh_o, _) in zip(ph_sec, sh_sec, strict=True):
            zh = (1.0 - w) * ((ph_h - p_mean) / p_std) + w * ((sh_h - s_mean) / s_std)
            zos = [
                (1.0 - w) * ((po - p_mean) / p_std) + w * ((so - s_mean) / s_std)
                for po, so in zip(ph_o, sh_o, strict=True)
            ]
            blended_home.append((zh, zos, n_p))
        _accumulate_home_stats(doc, blended_home, stats)

        pi_i, pi_n, p_len = _section_cosine_intruder_scores(paras, intruders[sec_key], primary_key)
        si_i, si_n, _ = _section_cosine_intruder_scores(paras, intruders[sec_key], secondary_key)
        zi = (1.0 - w) * ((pi_i - p_mean) / p_std) + w * ((si_i - s_mean) / s_std)
        zns = [
            (1.0 - w) * ((pn - p_mean) / p_std) + w * ((sn - s_mean) / s_std)
            for pn, sn in zip(pi_n, si_n, strict=True)
        ]
        _accumulate_intruder_stats(doc, zi, zns, p_len, stats)


def _paired_deltas(
    all_docs: list[str],
    stats_a: dict[str, dict[str, float]],
    stats_b: dict[str, dict[str, float]],
    *,
    bootstrap_draws: int,
    boot_seed: int,
    intruder_boot_seed: int,
) -> dict:
    """Paired whole-document cluster bootstrap delta (arm A minus arm B) across all 4 metrics."""
    return {
        'home_pair_acc': pd._cluster_bootstrap_ratio_diff(
            all_docs, stats_a['pair_num'], stats_a['pair_den'],
            stats_b['pair_num'], stats_b['pair_den'],
            draws=bootstrap_draws, seed=boot_seed,
        ),
        'home_top1_acc': pd._cluster_bootstrap_ratio_diff(
            all_docs, stats_a['top1_num'], stats_a['top1_den'],
            stats_b['top1_num'], stats_b['top1_den'],
            draws=bootstrap_draws, seed=boot_seed,
        ),
        'intruder_auc': pd._cluster_bootstrap_ratio_diff(
            all_docs, stats_a['auc_num'], stats_a['auc_den'],
            stats_b['auc_num'], stats_b['auc_den'],
            draws=bootstrap_draws, seed=intruder_boot_seed,
        ),
        'intruder_top1': pd._cluster_bootstrap_ratio_diff(
            all_docs, stats_a['intr_top1_num'], stats_a['intr_top1_den'],
            stats_b['intr_top1_num'], stats_b['intr_top1_den'],
            draws=bootstrap_draws, seed=intruder_boot_seed,
        ),
    }


# --- Step 2 loaders and runner (NEVER called in Step 1) ----------------------------------------------------------

def _attach_feature_vectors(
    records: list[dict],
    role_probs: np.ndarray,
    mark_probs: np.ndarray,
    bge_vecs: np.ndarray,
) -> list[dict]:
    """Attach unit-normalized feature vectors for all base arms to each sentence record."""
    n = len(records)
    if role_probs.shape != (n, NUM_ROLES):
        raise _refuse(f'role_probs shape {role_probs.shape} != ({n}, {NUM_ROLES})')
    if mark_probs.shape != (n, NUM_MARKS):
        raise _refuse(f'mark_probs shape {mark_probs.shape} != ({n}, {NUM_MARKS})')
    if bge_vecs.ndim != 2 or bge_vecs.shape[0] != n:
        raise _refuse(f'bge_vecs shape {bge_vecs.shape} != ({n}, D)')
    if not (np.all(np.isfinite(role_probs)) and np.all(np.isfinite(mark_probs)) and np.all(np.isfinite(bge_vecs))):
        raise _refuse('non-finite values in student probabilities or BGE vectors')

    # Compute per-document mean BGE vector for document-centered contrast
    doc_sums: dict[str, np.ndarray] = {}
    doc_cnts: dict[str, int] = {}
    for rec, bv in zip(records, bge_vecs, strict=True):
        d = rec['doc']
        bv64 = np.asarray(bv, dtype=np.float64)
        if d not in doc_sums:
            doc_sums[d] = bv64.copy()
            doc_cnts[d] = 1
        else:
            doc_sums[d] += bv64
            doc_cnts[d] += 1
    doc_means = {d: doc_sums[d] / float(doc_cnts[d]) for d in doc_sums}

    out: list[dict] = []
    for rec, rp, mp, bv in zip(records, role_probs, mark_probs, bge_vecs, strict=True):
        rp64 = np.asarray(rp, dtype=np.float64)
        mp64 = np.asarray(mp, dtype=np.float64)
        bv64 = np.asarray(bv, dtype=np.float64)
        bc64 = bv64 - doc_means[rec['doc']]
        out.append({
            **rec,
            'role_vec': rp64,
            'vectors': {
                'roles_only': _unit_norm(rp64),
                'roles_plus_marks': _unit_norm(np.concatenate([rp64, mp64])),
                'marks_only': _unit_norm(mp64),
                'bge_only': _unit_norm(bv64),
                'bge_centered': _unit_norm(bc64),
            },
        })
    return out


def _load_all_records(at: At) -> tuple[list[dict], list[dict]]:
    """Load Discovery CV and Public OOD-01 records with 9-head probabilities and BGE-M3 vectors."""
    paths = _pinned_paths(at)
    disc_records = mv142._load_split_records(
        paths['mv84/sections_compat.jsonl'], paths['mv134/table-discovery.jsonl'],
        has_folds=True, label='discovery',
    )
    pub_records = mv142._load_split_records(
        paths['ood01/sections.jsonl'], paths['mv134/table-public.jsonl'],
        has_folds=False, label='public_ood',
    )

    # Map discovery sentences into MV-135 OOF predictions.npz active-section index
    disc_sec_lens, disc_sec_order = sd._read_structural_sections(
        paths['mv84/sections_compat.jsonl'], 'mv84/sections_compat.jsonl',
    )
    active_disc_secs = {(r['doc'], r['section']) for r in disc_records}
    place: dict[tuple[str, str, int], int] = {}
    cursor = 0
    for sec_key in disc_sec_order:
        if sec_key not in active_disc_secs:
            continue
        n_s = sum(disc_sec_lens[sec_key])
        for i in range(n_s):
            place[(sec_key[0], sec_key[1], i)] = cursor + i
        cursor += n_s
    disc_indices = np.array([place[(r['doc'], r['section'], r['sentence'])] for r in disc_records], dtype=np.int64)

    with np.load(paths['mv135/score/predictions.npz'], allow_pickle=False) as npz135:
        disc_role_probs = np.asarray(npz135['private__role'], dtype=np.float64)[:, disc_indices, :].mean(axis=0)
        disc_mark_cols = [
            np.asarray(npz135[f'private__{m}'], dtype=np.float64)[:, disc_indices, 1].mean(axis=0)
            for m in MARKS
        ]
        disc_mark_probs = np.stack(disc_mark_cols, axis=1)

    with np.load(paths['mv92/vectors.npz'], allow_pickle=False) as npz92:
        disc_bge = np.asarray(npz92['bge_m3_indep'], dtype=np.float64)

    with np.load(paths['mv141/predictions.npz'], allow_pickle=False) as npz141:
        pub_role_probs = np.asarray(npz141['role'], dtype=np.float64)
        pub_mark_cols = [np.asarray(npz141[m], dtype=np.float64)[:, 1] for m in MARKS]
        pub_mark_probs = np.stack(pub_mark_cols, axis=1)

    # Align public BGE-M3 vectors strictly by doc::sec::p{p_idx}::s{in_p_idx}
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
    pub_bge_indices = []
    for r in pub_records:
        p_idx, in_p_idx = pub_sent_to_p_in[(r['doc'], r['section'], r['sentence'])]
        sid = f"{r['doc']}::{r['section']}::p{p_idx}::s{in_p_idx}"
        if sid not in sid_to_idx:
            raise _refuse(f'missing public OOD BGE vector for {sid}')
        pub_bge_indices.append(sid_to_idx[sid])
    pub_bge = ood_vecs[np.asarray(pub_bge_indices, dtype=np.int64)]

    disc_full = _attach_feature_vectors(disc_records, disc_role_probs, disc_mark_probs, disc_bge)
    pub_full = _attach_feature_vectors(pub_records, pub_role_probs, pub_mark_probs, pub_bge)
    return disc_full, pub_full


def run(at: At = PRODUCTION, *, bootstrap_draws: int = BOOTSTRAP_DRAWS) -> dict:
    """Execute MV-143 Step 2 (pure CPU; ONLY after Step 1 D-034 audit & merge)."""
    out = Path(at.out)
    res_path = out / 'results.json'
    if res_path.exists():
        raise _refuse('results.json already exists')

    vf = verify_freeze(at, allow_step2=True)
    disc_recs, pub_recs = _load_all_records(at)

    disc_elig, disc_elig_keys = _build_aligned_eligible(disc_recs)
    pub_elig, pub_elig_keys = _build_aligned_eligible(pub_recs)
    disc_docs = sorted({r['doc'] for r in disc_recs})
    pub_docs = sorted({r['doc'] for r in pub_recs})
    doc_fold = {r['doc']: r['fold'] for r in disc_recs}

    disc_intruders = _sample_intruders(disc_elig, seed=DISCOVERY_INTRUDER_SEED)
    pub_intruders = _sample_intruders(pub_elig, seed=PUBLIC_INTRUDER_SEED)

    # --- Base cosine arms on Discovery CV & Public OOD-01 --------------------------------------------------------
    base_arms = ('roles_only', 'roles_plus_marks', 'marks_only', 'bge_only', 'bge_centered')
    disc_arm_res: dict[str, dict] = {}
    disc_arm_stats: dict[str, dict[str, dict[str, float]]] = {}
    pub_arm_res: dict[str, dict] = {}
    pub_arm_stats: dict[str, dict[str, dict[str, float]]] = {}

    for arm in base_arms:
        disc_arm_res[arm], disc_arm_stats[arm] = _evaluate_cosine_arm(
            disc_elig, disc_intruders, disc_docs, arm,
            bootstrap_draws=bootstrap_draws,
            boot_seed=DISCOVERY_BOOT_SEED,
            intruder_boot_seed=DISCOVERY_INTRUDER_BOOT_SEED,
        )
        pub_arm_res[arm], pub_arm_stats[arm] = _evaluate_cosine_arm(
            pub_elig, pub_intruders, pub_docs, arm,
            bootstrap_draws=bootstrap_draws,
            boot_seed=PUBLIC_BOOT_SEED,
            intruder_boot_seed=PUBLIC_INTRUDER_BOOT_SEED,
        )

    # Descriptive MV-142 LOO log-likelihood reproduction
    disc_arm_res['roles_only_mv142_loo_ll'] = _evaluate_mv142_loo_ll_diagnostic(
        disc_elig, disc_intruders, disc_docs,
        bootstrap_draws=bootstrap_draws,
        boot_seed=DISCOVERY_BOOT_SEED,
        intruder_boot_seed=DISCOVERY_INTRUDER_BOOT_SEED,
    )
    pub_arm_res['roles_only_mv142_loo_ll'] = _evaluate_mv142_loo_ll_diagnostic(
        pub_elig, pub_intruders, pub_docs,
        bootstrap_draws=bootstrap_draws,
        boot_seed=PUBLIC_BOOT_SEED,
        intruder_boot_seed=PUBLIC_INTRUDER_BOOT_SEED,
    )

    # --- Arm D (hybrid_bge_plus_d161) + descriptive hybrids (hybrid_w05, hybrid_bge_plus_roles) ------------------
    disc_hyb_stats = _empty_doc_stats(disc_docs)
    disc_w05_stats = _empty_doc_stats(disc_docs)
    disc_hyb_roles_stats = _empty_doc_stats(disc_docs)
    fold_params_d161: dict[str, dict] = {}
    fold_params_roles: dict[str, dict] = {}

    for k in range(N_FOLDS):
        train_secs = [s for s in disc_elig if doc_fold[s[0][0]] != k]
        test_secs = [s for s in disc_elig if doc_fold[s[0][0]] == k]

        p_d161 = _fit_hybrid_params(
            train_secs, disc_intruders, primary_key='bge_only', secondary_key='roles_plus_marks',
        )
        fold_params_d161[str(k)] = p_d161
        _score_sections_with_hybrid_params(
            test_secs, disc_intruders, p_d161,
            primary_key='bge_only', secondary_key='roles_plus_marks', stats=disc_hyb_stats,
        )
        _score_sections_with_hybrid_params(
            test_secs, disc_intruders, p_d161,
            primary_key='bge_only', secondary_key='roles_plus_marks', stats=disc_w05_stats, override_w=0.5,
        )

        p_roles = _fit_hybrid_params(
            train_secs, disc_intruders, primary_key='bge_only', secondary_key='roles_only',
        )
        fold_params_roles[str(k)] = p_roles
        _score_sections_with_hybrid_params(
            test_secs, disc_intruders, p_roles,
            primary_key='bge_only', secondary_key='roles_only', stats=disc_hyb_roles_stats,
        )

    disc_arm_stats['hybrid_bge_plus_d161'] = disc_hyb_stats
    disc_arm_res['hybrid_bge_plus_d161'] = _summarize_doc_stats(
        disc_docs, disc_hyb_stats,
        bootstrap_draws=bootstrap_draws, boot_seed=DISCOVERY_BOOT_SEED, intruder_boot_seed=DISCOVERY_INTRUDER_BOOT_SEED,
    )
    disc_arm_res['hybrid_w05'] = _summarize_doc_stats(
        disc_docs, disc_w05_stats,
        bootstrap_draws=bootstrap_draws, boot_seed=DISCOVERY_BOOT_SEED, intruder_boot_seed=DISCOVERY_INTRUDER_BOOT_SEED,
    )
    disc_arm_res['hybrid_bge_plus_roles'] = _summarize_doc_stats(
        disc_docs, disc_hyb_roles_stats,
        bootstrap_draws=bootstrap_draws, boot_seed=DISCOVERY_BOOT_SEED, intruder_boot_seed=DISCOVERY_INTRUDER_BOOT_SEED,
    )

    # Frozen transfer to Public OOD-01 (fitted on ALL 24 Discovery docs, zero tuning on Public OOD-01)
    full_disc_params_d161 = _fit_hybrid_params(
        disc_elig, disc_intruders, primary_key='bge_only', secondary_key='roles_plus_marks',
    )
    full_disc_params_roles = _fit_hybrid_params(
        disc_elig, disc_intruders, primary_key='bge_only', secondary_key='roles_only',
    )
    pub_hyb_stats = _empty_doc_stats(pub_docs)
    pub_w05_stats = _empty_doc_stats(pub_docs)
    pub_hyb_roles_stats = _empty_doc_stats(pub_docs)
    _score_sections_with_hybrid_params(
        pub_elig, pub_intruders, full_disc_params_d161,
        primary_key='bge_only', secondary_key='roles_plus_marks', stats=pub_hyb_stats,
    )
    _score_sections_with_hybrid_params(
        pub_elig, pub_intruders, full_disc_params_d161,
        primary_key='bge_only', secondary_key='roles_plus_marks', stats=pub_w05_stats, override_w=0.5,
    )
    _score_sections_with_hybrid_params(
        pub_elig, pub_intruders, full_disc_params_roles,
        primary_key='bge_only', secondary_key='roles_only', stats=pub_hyb_roles_stats,
    )

    pub_arm_stats['hybrid_bge_plus_d161'] = pub_hyb_stats
    pub_arm_res['hybrid_bge_plus_d161'] = _summarize_doc_stats(
        pub_docs, pub_hyb_stats,
        bootstrap_draws=bootstrap_draws, boot_seed=PUBLIC_BOOT_SEED, intruder_boot_seed=PUBLIC_INTRUDER_BOOT_SEED,
    )
    pub_arm_res['hybrid_w05'] = _summarize_doc_stats(
        pub_docs, pub_w05_stats,
        bootstrap_draws=bootstrap_draws, boot_seed=PUBLIC_BOOT_SEED, intruder_boot_seed=PUBLIC_INTRUDER_BOOT_SEED,
    )
    pub_arm_res['hybrid_bge_plus_roles'] = _summarize_doc_stats(
        pub_docs, pub_hyb_roles_stats,
        bootstrap_draws=bootstrap_draws, boot_seed=PUBLIC_BOOT_SEED, intruder_boot_seed=PUBLIC_INTRUDER_BOOT_SEED,
    )

    # --- Paired whole-document cluster bootstrap deltas ----------------------------------------------------------
    delta_pairs = (
        ('roles_plus_marks_minus_roles_only', 'roles_plus_marks', 'roles_only'),
        ('hybrid_bge_plus_d161_minus_bge_only', 'hybrid_bge_plus_d161', 'bge_only'),
        ('hybrid_bge_plus_d161_minus_roles_only', 'hybrid_bge_plus_d161', 'roles_only'),
        ('bge_only_minus_roles_only', 'bge_only', 'roles_only'),
    )
    disc_deltas = {
        name: _paired_deltas(
            disc_docs, disc_arm_stats[a], disc_arm_stats[b],
            bootstrap_draws=bootstrap_draws,
            boot_seed=DISCOVERY_BOOT_SEED,
            intruder_boot_seed=DISCOVERY_INTRUDER_BOOT_SEED,
        )
        for name, a, b in delta_pairs
    }
    pub_deltas = {
        name: _paired_deltas(
            pub_docs, pub_arm_stats[a], pub_arm_stats[b],
            bootstrap_draws=bootstrap_draws,
            boot_seed=PUBLIC_BOOT_SEED,
            intruder_boot_seed=PUBLIC_INTRUDER_BOOT_SEED,
        )
        for name, a, b in delta_pairs
    }

    # --- Exhaustive frozen D-177 verdicts ------------------------------------------------------------------------
    verdicts = evaluate_verdicts(
        marks_disc_hp=(
            disc_deltas['roles_plus_marks_minus_roles_only']['home_pair_acc']['ci_lo'],
            disc_deltas['roles_plus_marks_minus_roles_only']['home_pair_acc']['ci_hi'],
        ),
        marks_disc_ia=(
            disc_deltas['roles_plus_marks_minus_roles_only']['intruder_auc']['ci_lo'],
            disc_deltas['roles_plus_marks_minus_roles_only']['intruder_auc']['ci_hi'],
        ),
        marks_pub_hp=(
            pub_deltas['roles_plus_marks_minus_roles_only']['home_pair_acc']['ci_lo'],
            pub_deltas['roles_plus_marks_minus_roles_only']['home_pair_acc']['ci_hi'],
        ),
        marks_pub_ia=(
            pub_deltas['roles_plus_marks_minus_roles_only']['intruder_auc']['ci_lo'],
            pub_deltas['roles_plus_marks_minus_roles_only']['intruder_auc']['ci_hi'],
        ),
        hybrid_disc_hp=(
            disc_deltas['hybrid_bge_plus_d161_minus_bge_only']['home_pair_acc']['ci_lo'],
            disc_deltas['hybrid_bge_plus_d161_minus_bge_only']['home_pair_acc']['ci_hi'],
        ),
        hybrid_disc_ia=(
            disc_deltas['hybrid_bge_plus_d161_minus_bge_only']['intruder_auc']['ci_lo'],
            disc_deltas['hybrid_bge_plus_d161_minus_bge_only']['intruder_auc']['ci_hi'],
        ),
        hybrid_pub_hp=(
            pub_deltas['hybrid_bge_plus_d161_minus_bge_only']['home_pair_acc']['ci_lo'],
            pub_deltas['hybrid_bge_plus_d161_minus_bge_only']['home_pair_acc']['ci_hi'],
        ),
        hybrid_pub_ia=(
            pub_deltas['hybrid_bge_plus_d161_minus_bge_only']['intruder_auc']['ci_lo'],
            pub_deltas['hybrid_bge_plus_d161_minus_bge_only']['intruder_auc']['ci_hi'],
        ),
        bge_disc_hp_lo=disc_arm_res['bge_only']['home_pair_acc']['ci_lo'],
        bge_disc_ia_lo=disc_arm_res['bge_only']['intruder_auc']['ci_lo'],
        bge_pub_hp_lo=pub_arm_res['bge_only']['home_pair_acc']['ci_lo'],
        bge_pub_ia_lo=pub_arm_res['bge_only']['intruder_auc']['ci_lo'],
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
        'w_grid': list(W_GRID),
        'seeds': _seeds_dict(),
        'role_classes': list(ROLE_CLASSES),
        'marks': list(MARKS),
        'isolation': vf['isolation'],
        'structural_counts': vf['structural_counts'],
        'alignment': vf['alignment'],
        'cloud_spend_usd': 0.0,
        'splits': {
            'discovery_cv': {
                'counts': {
                    'docs': len(disc_docs),
                    'eligible_sections': len(disc_elig),
                    'eligible_paragraphs': sum(len(p) for _, p in disc_elig),
                    'eligible_sentences': len(disc_elig_keys),
                },
                'hybrid_oof_params': {
                    'hybrid_bge_plus_d161': fold_params_d161,
                    'hybrid_bge_plus_roles': fold_params_roles,
                },
                'arms': disc_arm_res,
                'paired_deltas': disc_deltas,
            },
            'public_ood': {
                'counts': {
                    'docs': len(pub_docs),
                    'eligible_sections': len(pub_elig),
                    'eligible_paragraphs': sum(len(p) for _, p in pub_elig),
                    'eligible_sentences': len(pub_elig_keys),
                },
                'hybrid_frozen_transfer_params': {
                    'hybrid_bge_plus_d161': full_disc_params_d161,
                    'hybrid_bge_plus_roles': full_disc_params_roles,
                },
                'arms': pub_arm_res,
                'paired_deltas': pub_deltas,
            },
        },
        'verdicts': verdicts,
    }
    results_obj = json.loads(json.dumps(results_obj, allow_nan=False))
    mtm._atomic_json(res_path, results_obj)
    results_obj['results_sha256'] = mtm._sha256_file(res_path)
    return results_obj


# --- CLI ----------------------------------------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='MV-143 (D-177): Stage-1 hybrid BGE-M3 + frozen D-161 9-head paragraph placement.',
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
