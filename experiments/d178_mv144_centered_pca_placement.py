"""MV-144 (D-178): Stage-1 document-centered BGE-M3, MV-137 128-dim PCA preservation, and
centered hybrid placement on Discovery CV (24 docs) and external Public OOD-01 (40 docs).

Reuses the exact alignment, eligible multi-paragraph section, cosine paragraph-fit, hybrid
standardization/selection, and whole-document cluster-bootstrap primitives from
``experiments/d177_mv143_hybrid_placement.py`` (``MV-143``) and
``experiments/d176_mv142_d161_structure_placement.py`` (``MV-142``) without modifying any prior module.

Strictly LLM-built and provisional (D-034, D-023, D-039, D-050, D-102, D-161, D-171, D-176, D-177, D-178):
no person judged a sentence, NOT a ``G-05`` pass, changes no flag/gate/default, pure CPU only,
``$0.00`` USD, zero GPU/LLM/network calls, and locked ``test_half`` is completely untouched.

Strict Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash pinned upstream
files as raw bytes and verify structural metadata, NPZ array headers (shape/dtype only), string
key alignment counts, and document-ID overlap isolation. They NEVER read or aggregate real role
or mark labels, model probability values, or embedding float values, and NEVER call ``numpy.load``.
Step 1 writes strictly 1 private file: ``/work/embed-write/output/moves/mv144-r313/freeze.json``.

Caller: its own command line, unwired in product code by design::

    python -m experiments.d178_mv144_centered_pca_placement freeze
    python -m experiments.d178_mv144_centered_pca_placement verify-freeze [--allow-step2]
    python -m experiments.d178_mv144_centered_pca_placement run

Memory: O(N) over 6,037 discovery + 3,360 public sentences (<200 MB RAM).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np

from experiments import d112_placement_discovery as pd
from experiments import d112_structure_discovery as sd
from experiments import d119_mv122_production_checkpoint as mv122
from experiments import d171_mv141_prod_ood_check as mv141
from experiments import d176_mv142_d161_structure_placement as mv142
from experiments import d177_mv143_hybrid_placement as mv143
from experiments import move_tagger_multi as mtm

ROW = 'MV-144'
GATE = 'd178_mv144_centered_pca_placement'
DECISION = 'D-178'
VERSION = 'd178-mv144-centered-pca-placement-v1'
REPO = Path(__file__).resolve().parents[1]

ROLE_CLASSES = tuple(mv143.ROLE_CLASSES)
MARKS = tuple(mv143.MARKS)
NUM_ROLES = len(ROLE_CLASSES)
NUM_MARKS = len(MARKS)
N_FOLDS = mv143.N_FOLDS
BOOTSTRAP_DRAWS = mv143.BOOTSTRAP_DRAWS
TIE_ATOL = mv143.TIE_ATOL
DEFAULT_BGE_DIM = mv143.DEFAULT_BGE_DIM
W_GRID = mv143.W_GRID

PCA_DIMS = (64, 128, 256)
PCA_PRIMARY_DIM = 128
PCA_ARM_NAMES = ('bge_centered_pca64', 'bge_centered_pca128', 'bge_centered_pca256')
PCA_NONINFERIORITY_MARGIN = -0.015

# Deterministic seeds
DISCOVERY_BOOT_SEED = 144100
DISCOVERY_INTRUDER_SEED = 144101
DISCOVERY_INTRUDER_BOOT_SEED = 144102
PUBLIC_BOOT_SEED = 144200
PUBLIC_INTRUDER_SEED = 144201
PUBLIC_INTRUDER_BOOT_SEED = 144202

STEP1_FILES = frozenset({'freeze.json'})
STEP2_ALLOWED_FILES = frozenset({'freeze.json', 'results.json'})

DEFAULT_EXPECTED_SHA256: dict[str, str] = dict(mv143.DEFAULT_EXPECTED_SHA256)

DISCLAIMER = (
    'LLM-built and provisional (D-034, D-023, D-039, D-050, D-102, D-161, D-171, D-176, D-177, D-178): '
    'both discovery and public OOD-01 reference roles are two local language models agreeing (MV-134), '
    'student 9-head role+mark predictions come from MV-135 OOF and MV-141 production serve bundle, '
    'and BGE-M3 embeddings come from MV-92 and public-ood-rd04. No person judged a sentence, NOT a '
    'G-05 pass, unwired by design, changes no flag/gate/default, pure CPU ($0.00 USD), and locked '
    'private test_half is completely untouched.'
)

VERDICT_RULES = {
    'centered_over_raw_verdict': {
        'centering_improves_placement': (
            'discovery_cv AND public_ood paired delta (bge_centered - bge_only) '
            'home_pair_acc ci_lo > 0.0 AND neither split intruder_auc ci_hi < 0.0 '
            '(all 4 primary ci_hi >= 0.0)'
        ),
        'centering_harms_placement': (
            'any primary metric (home_pair_acc or intruder_auc) paired delta ci_hi < 0.0 on either split'
        ),
        'no_clear_centering_gain': 'otherwise',
    },
    'pca128_preservation_verdict': {
        'pca128_preserves_centered': (
            'discovery_cv AND public_ood paired delta (bge_centered_pca128 - bge_centered) '
            'home_pair_acc ci_lo >= -0.015 AND intruder_auc ci_lo >= -0.015 on BOTH splits'
        ),
        'pca128_loses_placement': (
            'any primary metric (home_pair_acc or intruder_auc) paired delta ci_hi < -0.015 on either split'
        ),
        'pca128_inconclusive': 'otherwise',
    },
    'hybrid_over_centered_verdict': {
        'd161_improves_over_centered': (
            'discovery_cv AND public_ood paired delta (hybrid_centered_plus_d161 - bge_centered) '
            'home_pair_acc ci_lo > 0.0 AND intruder_auc ci_lo > 0.0 on BOTH splits'
        ),
        'partial_hybrid_gain': (
            'not d161_improves_over_centered AND '
            '(lower 95% CI > 0.0 on at least one primary metric on both splits or on discovery_cv) '
            'AND no primary metric harmed (all 4 ci_hi >= 0.0) on either split'
        ),
        'hybrid_harms_centered': (
            'any primary metric (home_pair_acc or intruder_auc) paired delta ci_hi < 0.0 on either split'
        ),
        'no_gain_over_centered': 'otherwise',
    },
}


class At(NamedTuple):
    """All pinned input and output paths for MV-144. Only ``out`` is ever written."""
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
    pca_dims: tuple[int, int, int] = PCA_DIMS
    pca_primary_dim: int = PCA_PRIMARY_DIM


PRODUCTION = At(
    out=mv122.MOVES / 'mv144-r313',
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

# Re-export reused helpers cleanly for tests and readability
_build_aligned_eligible = mv143._build_aligned_eligible
_sample_intruders = mv143._sample_intruders
_fit_hybrid_params = mv143._fit_hybrid_params
_score_sections_with_hybrid_params = mv143._score_sections_with_hybrid_params
_paired_deltas = mv143._paired_deltas
_evaluate_cosine_arm = mv143._evaluate_cosine_arm
_empty_doc_stats = mv143._empty_doc_stats
_summarize_doc_stats = mv143._summarize_doc_stats
_unit_norm = mv143._unit_norm


def _refuse(msg: str) -> SystemExit:
    return SystemExit(f'refused: {msg}')


def _is_finite_num(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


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
        expected_sha256=at.expected_sha256,
        bge_dim=at.bge_dim,
    )


def _pinned_paths(at: At) -> dict[str, Path]:
    return mv143._pinned_paths(_to_mv143_at(at))


def _code_hashes() -> dict[str, str]:
    modules = (
        Path(__file__),
        Path(mv143.__file__),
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


# --- Step 1: verify_inputs, freeze, verify_freeze (ZERO label/prob/vector value reads, ZERO np.load) -----------

def verify_inputs(at: At = PRODUCTION) -> dict:
    """Verify all pinned SHA-256 digests, NPZ headers, 100% key alignment, PCA dims, and isolation ONLY."""
    if len(at.pca_dims) != len(PCA_ARM_NAMES):
        raise _refuse(f'pca_dims must have length {len(PCA_ARM_NAMES)}, got {at.pca_dims}')
    if at.pca_primary_dim not in at.pca_dims or at.pca_dims[1] != at.pca_primary_dim:
        raise _refuse(f'pca_primary_dim={at.pca_primary_dim} must match middle slot of pca_dims={at.pca_dims}')
    if any(k < 1 or k > at.bge_dim for k in at.pca_dims):
        raise _refuse(f'pca_dims={at.pca_dims} out of range [1, {at.bge_dim}]')
    return mv143.verify_inputs(_to_mv143_at(at))


def _step2_commands(out: Path) -> dict[str, str]:
    return {
        'verify_freeze': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-144 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
            'PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze --out {out}'
        ),
        'run': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 15m -n "embed-write MV-144 Step 2 run" -- '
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
        'pca_dims': list(at.pca_dims),
        'pca_primary_dim': at.pca_primary_dim,
        'pca_noninferiority_margin': PCA_NONINFERIORITY_MARGIN,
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
    """Execute MV-144 Step 1 blind freeze (pure CPU, ZERO label/prob/vector reads, 1 file only)."""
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
    """Fail-closed verification of MV-144 Step 1 freeze (ZERO label/prob/vector reads)."""
    out = Path(at.out)
    frz_path = out / 'freeze.json'
    if not frz_path.is_file():
        raise _refuse('freeze.json is missing')
    files = sorted(p.name for p in out.iterdir())
    allowed = STEP2_ALLOWED_FILES if allow_step2 else STEP1_FILES
    unexpected = sorted(set(files) - allowed)
    if unexpected:
        raise _refuse(f'unexpected file(s) in {out}: {unexpected}')

    stored = mtm._load_json(frz_path, 'mv144/freeze.json')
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


# --- Exhaustive frozen D-178 verdicts ---------------------------------------------------------------------------

def evaluate_verdicts(
    *,
    cent_disc_hp: tuple[float | None, float | None],
    cent_disc_ia: tuple[float | None, float | None],
    cent_pub_hp: tuple[float | None, float | None],
    cent_pub_ia: tuple[float | None, float | None],
    pca_disc_hp: tuple[float | None, float | None],
    pca_disc_ia: tuple[float | None, float | None],
    pca_pub_hp: tuple[float | None, float | None],
    pca_pub_ia: tuple[float | None, float | None],
    hybrid_disc_hp: tuple[float | None, float | None],
    hybrid_disc_ia: tuple[float | None, float | None],
    hybrid_pub_hp: tuple[float | None, float | None],
    hybrid_pub_ia: tuple[float | None, float | None],
) -> dict[str, str]:
    """Apply exhaustive pre-registered D-178 verdicts in strict order (fails closed on NaN/None)."""
    def _gt(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) > bar

    def _lt(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) < bar

    def _ge(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) >= bar

    # 1. centered_over_raw_verdict (bge_centered - bge_only)
    c_his = (cent_disc_hp[1], cent_disc_ia[1], cent_pub_hp[1], cent_pub_ia[1])
    c_harmed = any(_lt(hi, 0.0) for hi in c_his)
    c_all_nonharm = all(_ge(hi, 0.0) for hi in c_his)
    c_both_hp = _gt(cent_disc_hp[0], 0.0) and _gt(cent_pub_hp[0], 0.0)
    if c_both_hp and c_all_nonharm:
        centered_verdict = 'centering_improves_placement'
    elif c_harmed:
        centered_verdict = 'centering_harms_placement'
    else:
        centered_verdict = 'no_clear_centering_gain'

    # 2. pca128_preservation_verdict (bge_centered_pca128 - bge_centered, margin = -0.015)
    m = PCA_NONINFERIORITY_MARGIN
    p_los = (pca_disc_hp[0], pca_disc_ia[0], pca_pub_hp[0], pca_pub_ia[0])
    p_his = (pca_disc_hp[1], pca_disc_ia[1], pca_pub_hp[1], pca_pub_ia[1])
    p_preserves = all(_ge(lo, m) for lo in p_los) and all(_ge(hi, m) for hi in p_his)
    p_loses = any(_lt(hi, m) for hi in p_his)
    if p_preserves:
        pca_verdict = 'pca128_preserves_centered'
    elif p_loses:
        pca_verdict = 'pca128_loses_placement'
    else:
        pca_verdict = 'pca128_inconclusive'

    # 3. hybrid_over_centered_verdict (hybrid_centered_plus_d161 - bge_centered)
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
    if h_all_pos and h_all_nonharm:
        hybrid_verdict = 'd161_improves_over_centered'
    elif h_disc_or_both and h_all_nonharm:
        hybrid_verdict = 'partial_hybrid_gain'
    elif h_harmed:
        hybrid_verdict = 'hybrid_harms_centered'
    else:
        hybrid_verdict = 'no_gain_over_centered'

    return {
        'centered_over_raw_verdict': centered_verdict,
        'pca128_preservation_verdict': pca_verdict,
        'hybrid_over_centered_verdict': hybrid_verdict,
    }


# --- Step 2 PCA & loader primitives (tested on synthetic data in Step 1; NEVER run on real data in Step 1) -----

def _fit_pca_basis(train_records: list[dict], *, max_k: int) -> dict:
    """Fit deterministic SVD PCA basis strictly on training records' document-centered BGE-M3 vectors."""
    if not train_records:
        raise _refuse('cannot fit PCA on empty training set')
    X = np.stack([np.asarray(r['bge_centered_raw'], dtype=np.float64) for r in train_records], axis=0)
    n_samples, dim = X.shape
    if max_k > min(n_samples, dim):
        raise _refuse(f'PCA max_k={max_k} exceeds min(n_samples={n_samples}, dim={dim})')
    if not np.all(np.isfinite(X)):
        raise _refuse('non-finite values in training document-centered BGE vectors')

    mean = X.mean(axis=0)
    Xc = X - mean
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    components = Vt[:max_k].copy()
    # Deterministic sign convention: largest-magnitude coordinate in each right singular vector is positive
    for i in range(max_k):
        j = int(np.argmax(np.abs(components[i])))
        if components[i, j] < 0.0:
            components[i] = -components[i]

    var = s * s
    total_var = float(np.sum(var))
    if total_var > 0.0:
        cum_var = np.cumsum(var[:max_k]) / total_var
    else:
        cum_var = np.zeros(max_k, dtype=np.float64)

    return {
        'mean': mean,
        'components': components,
        'explained_variance_ratio': {int(k): float(cum_var[k - 1]) for k in range(1, max_k + 1)},
    }


def _project_sections_with_pca(
    sections: list[tuple[tuple[str, str], dict[int, list[dict]]]],
    pca: dict,
    *,
    pca_dims: tuple[int, int, int],
) -> list[tuple[tuple[str, str], dict[int, list[dict]]]]:
    """Return shallow copies of sections with unit-normalized PCA-projected vectors attached."""
    mean = pca['mean']
    comps = pca['components']
    out: list[tuple[tuple[str, str], dict[int, list[dict]]]] = []
    for sec_key, paras in sections:
        new_paras: dict[int, list[dict]] = {}
        for p_id, recs in paras.items():
            new_recs: list[dict] = []
            for r in recs:
                xc = r['bge_centered_raw'] - mean
                full_proj = xc @ comps.T
                new_vecs = dict(r['vectors'])
                for arm_name, k in zip(PCA_ARM_NAMES, pca_dims, strict=True):
                    new_vecs[arm_name] = _unit_norm(full_proj[:k])
                new_recs.append({**r, 'vectors': new_vecs})
            new_paras[p_id] = new_recs
        out.append((sec_key, new_paras))
    return out


def _attach_centered_raw(records: list[dict], bge_vecs: np.ndarray) -> list[dict]:
    """Attach unnormalized document-mean-centered BGE-M3 vectors alongside MV-143 feature vectors."""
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
    return [
        {**rec, 'bge_centered_raw': np.asarray(bv, dtype=np.float64) - doc_means[rec['doc']]}
        for rec, bv in zip(records, bge_vecs, strict=True)
    ]


def _load_all_records(at: At) -> tuple[list[dict], list[dict]]:
    """Load Discovery CV and Public OOD-01 records with 9-head probabilities, raw & centered BGE-M3 vectors."""
    at143 = _to_mv143_at(at)
    disc_full, pub_full = mv143._load_all_records(at143)
    paths = _pinned_paths(at)

    with np.load(paths['mv92/vectors.npz'], allow_pickle=False) as npz92:
        disc_bge = np.asarray(npz92['bge_m3_indep'], dtype=np.float64)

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
    pub_bge_indices = [
        sid_to_idx[f"{r['doc']}::{r['section']}::p{pub_sent_to_p_in[(r['doc'], r['section'], r['sentence'])][0]}::s{pub_sent_to_p_in[(r['doc'], r['section'], r['sentence'])][1]}"]
        for r in pub_full
    ]
    pub_bge = ood_vecs[np.asarray(pub_bge_indices, dtype=np.int64)]

    return _attach_centered_raw(disc_full, disc_bge), _attach_centered_raw(pub_full, pub_bge)


def _accumulate_cosine_arm(
    sections: list[tuple[tuple[str, str], dict[int, list[dict]]]],
    intruders: dict[tuple[str, str], tuple[int, int, int]],
    arm_key: str,
    stats: dict[str, dict[str, float]],
) -> None:
    for sec_key, paras in sections:
        doc = sec_key[0]
        scored = mv143._section_cosine_home_scores(paras, arm_key)
        mv143._accumulate_home_stats(doc, scored, stats)
        intr_sc, nat_scs, p_len = mv143._section_cosine_intruder_scores(paras, intruders[sec_key], arm_key)
        mv143._accumulate_intruder_stats(doc, intr_sc, nat_scs, p_len, stats)


def run(at: At = PRODUCTION, *, bootstrap_draws: int = BOOTSTRAP_DRAWS) -> dict:
    """Execute MV-144 Step 2 (pure CPU; ONLY after Step 1 D-034 audit & merge)."""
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

    # --- Base cosine arms (Arm A bge_only, Arm B bge_centered, plus descriptive role/mark references) ------------
    base_arms = ('bge_only', 'bge_centered', 'roles_only', 'roles_plus_marks')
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

    # --- Discovery CV OOF: Arm C (PCA 64/128/256), Arm D (hybrid_centered_plus_d161), descriptive hybrids --------
    max_k = max(at.pca_dims)
    disc_pca_stats = {name: _empty_doc_stats(disc_docs) for name in PCA_ARM_NAMES}
    disc_hyb_cent_d161_stats = _empty_doc_stats(disc_docs)
    disc_hyb_pca128_d161_stats = _empty_doc_stats(disc_docs)
    disc_hyb_cent_roles_stats = _empty_doc_stats(disc_docs)

    fold_pca_evr: dict[str, dict[str, float]] = {}
    fold_params_cent_d161: dict[str, dict] = {}
    fold_params_pca128_d161: dict[str, dict] = {}
    fold_params_cent_roles: dict[str, dict] = {}

    for k_fold in range(N_FOLDS):
        train_all = [r for r in disc_recs if r['fold'] != k_fold]
        pca_k = _fit_pca_basis(train_all, max_k=max_k)
        fold_pca_evr[str(k_fold)] = {
            arm_name: pca_k['explained_variance_ratio'][k_dim]
            for arm_name, k_dim in zip(PCA_ARM_NAMES, at.pca_dims, strict=True)
        }

        train_secs = [s for s in disc_elig if doc_fold[s[0][0]] != k_fold]
        test_secs = [s for s in disc_elig if doc_fold[s[0][0]] == k_fold]
        train_secs_pca = _project_sections_with_pca(train_secs, pca_k, pca_dims=at.pca_dims)
        test_secs_pca = _project_sections_with_pca(test_secs, pca_k, pca_dims=at.pca_dims)

        for arm_name in PCA_ARM_NAMES:
            _accumulate_cosine_arm(test_secs_pca, disc_intruders, arm_name, disc_pca_stats[arm_name])

        # Arm D: hybrid_centered_plus_d161
        p_cd161 = _fit_hybrid_params(
            train_secs, disc_intruders, primary_key='bge_centered', secondary_key='roles_plus_marks',
        )
        fold_params_cent_d161[str(k_fold)] = p_cd161
        _score_sections_with_hybrid_params(
            test_secs, disc_intruders, p_cd161,
            primary_key='bge_centered', secondary_key='roles_plus_marks', stats=disc_hyb_cent_d161_stats,
        )

        # Descriptive: hybrid_pca128_plus_d161 (PCA & hybrid both fitted strictly on fold-k training docs)
        p_pd161 = _fit_hybrid_params(
            train_secs_pca, disc_intruders, primary_key='bge_centered_pca128', secondary_key='roles_plus_marks',
        )
        fold_params_pca128_d161[str(k_fold)] = p_pd161
        _score_sections_with_hybrid_params(
            test_secs_pca, disc_intruders, p_pd161,
            primary_key='bge_centered_pca128', secondary_key='roles_plus_marks', stats=disc_hyb_pca128_d161_stats,
        )

        # Descriptive: hybrid_centered_plus_roles
        p_croles = _fit_hybrid_params(
            train_secs, disc_intruders, primary_key='bge_centered', secondary_key='roles_only',
        )
        fold_params_cent_roles[str(k_fold)] = p_croles
        _score_sections_with_hybrid_params(
            test_secs, disc_intruders, p_croles,
            primary_key='bge_centered', secondary_key='roles_only', stats=disc_hyb_cent_roles_stats,
        )

    for arm_name in PCA_ARM_NAMES:
        disc_arm_stats[arm_name] = disc_pca_stats[arm_name]
        disc_arm_res[arm_name] = _summarize_doc_stats(
            disc_docs, disc_pca_stats[arm_name],
            bootstrap_draws=bootstrap_draws,
            boot_seed=DISCOVERY_BOOT_SEED,
            intruder_boot_seed=DISCOVERY_INTRUDER_BOOT_SEED,
        )

    for arm_name, st in (
        ('hybrid_centered_plus_d161', disc_hyb_cent_d161_stats),
        ('hybrid_pca128_plus_d161', disc_hyb_pca128_d161_stats),
        ('hybrid_centered_plus_roles', disc_hyb_cent_roles_stats),
    ):
        disc_arm_stats[arm_name] = st
        disc_arm_res[arm_name] = _summarize_doc_stats(
            disc_docs, st,
            bootstrap_draws=bootstrap_draws,
            boot_seed=DISCOVERY_BOOT_SEED,
            intruder_boot_seed=DISCOVERY_INTRUDER_BOOT_SEED,
        )

    # --- Public OOD-01 frozen transfer (PCA + hybrid fitted on ALL 24 Discovery docs, ZERO OOD tuning) -----------
    pca_full = _fit_pca_basis(disc_recs, max_k=max_k)
    full_pca_evr = {
        arm_name: pca_full['explained_variance_ratio'][k_dim]
        for arm_name, k_dim in zip(PCA_ARM_NAMES, at.pca_dims, strict=True)
    }
    disc_elig_full_pca = _project_sections_with_pca(disc_elig, pca_full, pca_dims=at.pca_dims)
    pub_elig_full_pca = _project_sections_with_pca(pub_elig, pca_full, pca_dims=at.pca_dims)

    for arm_name in PCA_ARM_NAMES:
        pub_arm_res[arm_name], pub_arm_stats[arm_name] = _evaluate_cosine_arm(
            pub_elig_full_pca, pub_intruders, pub_docs, arm_name,
            bootstrap_draws=bootstrap_draws,
            boot_seed=PUBLIC_BOOT_SEED,
            intruder_boot_seed=PUBLIC_INTRUDER_BOOT_SEED,
        )

    full_params_cent_d161 = _fit_hybrid_params(
        disc_elig, disc_intruders, primary_key='bge_centered', secondary_key='roles_plus_marks',
    )
    full_params_pca128_d161 = _fit_hybrid_params(
        disc_elig_full_pca, disc_intruders, primary_key='bge_centered_pca128', secondary_key='roles_plus_marks',
    )
    full_params_cent_roles = _fit_hybrid_params(
        disc_elig, disc_intruders, primary_key='bge_centered', secondary_key='roles_only',
    )

    pub_hyb_cent_d161_stats = _empty_doc_stats(pub_docs)
    pub_hyb_pca128_d161_stats = _empty_doc_stats(pub_docs)
    pub_hyb_cent_roles_stats = _empty_doc_stats(pub_docs)

    _score_sections_with_hybrid_params(
        pub_elig, pub_intruders, full_params_cent_d161,
        primary_key='bge_centered', secondary_key='roles_plus_marks', stats=pub_hyb_cent_d161_stats,
    )
    _score_sections_with_hybrid_params(
        pub_elig_full_pca, pub_intruders, full_params_pca128_d161,
        primary_key='bge_centered_pca128', secondary_key='roles_plus_marks', stats=pub_hyb_pca128_d161_stats,
    )
    _score_sections_with_hybrid_params(
        pub_elig, pub_intruders, full_params_cent_roles,
        primary_key='bge_centered', secondary_key='roles_only', stats=pub_hyb_cent_roles_stats,
    )

    for arm_name, st in (
        ('hybrid_centered_plus_d161', pub_hyb_cent_d161_stats),
        ('hybrid_pca128_plus_d161', pub_hyb_pca128_d161_stats),
        ('hybrid_centered_plus_roles', pub_hyb_cent_roles_stats),
    ):
        pub_arm_stats[arm_name] = st
        pub_arm_res[arm_name] = _summarize_doc_stats(
            pub_docs, st,
            bootstrap_draws=bootstrap_draws,
            boot_seed=PUBLIC_BOOT_SEED,
            intruder_boot_seed=PUBLIC_INTRUDER_BOOT_SEED,
        )

    # --- Paired whole-document cluster bootstrap deltas ----------------------------------------------------------
    delta_pairs = (
        ('bge_centered_minus_bge_only', 'bge_centered', 'bge_only'),
        ('bge_centered_pca128_minus_bge_centered', 'bge_centered_pca128', 'bge_centered'),
        ('bge_centered_pca128_minus_bge_only', 'bge_centered_pca128', 'bge_only'),
        ('hybrid_centered_plus_d161_minus_bge_centered', 'hybrid_centered_plus_d161', 'bge_centered'),
        ('hybrid_pca128_plus_d161_minus_bge_centered_pca128', 'hybrid_pca128_plus_d161', 'bge_centered_pca128'),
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

    # --- Exhaustive frozen D-178 verdicts ------------------------------------------------------------------------
    verdicts = evaluate_verdicts(
        cent_disc_hp=(
            disc_deltas['bge_centered_minus_bge_only']['home_pair_acc']['ci_lo'],
            disc_deltas['bge_centered_minus_bge_only']['home_pair_acc']['ci_hi'],
        ),
        cent_disc_ia=(
            disc_deltas['bge_centered_minus_bge_only']['intruder_auc']['ci_lo'],
            disc_deltas['bge_centered_minus_bge_only']['intruder_auc']['ci_hi'],
        ),
        cent_pub_hp=(
            pub_deltas['bge_centered_minus_bge_only']['home_pair_acc']['ci_lo'],
            pub_deltas['bge_centered_minus_bge_only']['home_pair_acc']['ci_hi'],
        ),
        cent_pub_ia=(
            pub_deltas['bge_centered_minus_bge_only']['intruder_auc']['ci_lo'],
            pub_deltas['bge_centered_minus_bge_only']['intruder_auc']['ci_hi'],
        ),
        pca_disc_hp=(
            disc_deltas['bge_centered_pca128_minus_bge_centered']['home_pair_acc']['ci_lo'],
            disc_deltas['bge_centered_pca128_minus_bge_centered']['home_pair_acc']['ci_hi'],
        ),
        pca_disc_ia=(
            disc_deltas['bge_centered_pca128_minus_bge_centered']['intruder_auc']['ci_lo'],
            disc_deltas['bge_centered_pca128_minus_bge_centered']['intruder_auc']['ci_hi'],
        ),
        pca_pub_hp=(
            pub_deltas['bge_centered_pca128_minus_bge_centered']['home_pair_acc']['ci_lo'],
            pub_deltas['bge_centered_pca128_minus_bge_centered']['home_pair_acc']['ci_hi'],
        ),
        pca_pub_ia=(
            pub_deltas['bge_centered_pca128_minus_bge_centered']['intruder_auc']['ci_lo'],
            pub_deltas['bge_centered_pca128_minus_bge_centered']['intruder_auc']['ci_hi'],
        ),
        hybrid_disc_hp=(
            disc_deltas['hybrid_centered_plus_d161_minus_bge_centered']['home_pair_acc']['ci_lo'],
            disc_deltas['hybrid_centered_plus_d161_minus_bge_centered']['home_pair_acc']['ci_hi'],
        ),
        hybrid_disc_ia=(
            disc_deltas['hybrid_centered_plus_d161_minus_bge_centered']['intruder_auc']['ci_lo'],
            disc_deltas['hybrid_centered_plus_d161_minus_bge_centered']['intruder_auc']['ci_hi'],
        ),
        hybrid_pub_hp=(
            pub_deltas['hybrid_centered_plus_d161_minus_bge_centered']['home_pair_acc']['ci_lo'],
            pub_deltas['hybrid_centered_plus_d161_minus_bge_centered']['home_pair_acc']['ci_hi'],
        ),
        hybrid_pub_ia=(
            pub_deltas['hybrid_centered_plus_d161_minus_bge_centered']['intruder_auc']['ci_lo'],
            pub_deltas['hybrid_centered_plus_d161_minus_bge_centered']['intruder_auc']['ci_hi'],
        ),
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
        'pca_dims': list(at.pca_dims),
        'pca_primary_dim': at.pca_primary_dim,
        'pca_noninferiority_margin': PCA_NONINFERIORITY_MARGIN,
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
                'pca_oof_explained_variance_ratio': fold_pca_evr,
                'hybrid_oof_params': {
                    'hybrid_centered_plus_d161': fold_params_cent_d161,
                    'hybrid_pca128_plus_d161': fold_params_pca128_d161,
                    'hybrid_centered_plus_roles': fold_params_cent_roles,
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
                'pca_frozen_transfer_explained_variance_ratio': full_pca_evr,
                'hybrid_frozen_transfer_params': {
                    'hybrid_centered_plus_d161': full_params_cent_d161,
                    'hybrid_pca128_plus_d161': full_params_pca128_d161,
                    'hybrid_centered_plus_roles': full_params_cent_roles,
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
        description='MV-144 (D-178): Stage-1 document-centered BGE-M3, PCA-128 preservation, and centered hybrid placement.',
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
