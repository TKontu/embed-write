"""MV-145 (D-179): Stage-1 operational G-05 cross-paragraph misplacement flagging and two-layer
funnel recall on Discovery CV (24 docs) and external Public OOD-01 (40 docs).

Reuses the exact alignment, eligible multi-paragraph section, intruder draw, PCA, L2 logistic
regression, tie-group PR/ROC-AUC, and threshold-calibration primitives from
``experiments/d178_mv144_centered_pca_placement.py`` (``MV-144``),
``experiments/d177_mv143_hybrid_placement.py`` (``MV-143``),
``experiments/d176_mv142_d161_structure_placement.py`` (``MV-142``),
``experiments/d112_5x_g05_operational_discovery.py``, and
``experiments/d112_missing_move_discovery.py`` without modifying any prior module.

Strictly LLM-built and provisional (D-034, D-023, D-039, D-050, D-102, D-161, D-171, D-176, D-177, D-178, D-179):
no person judged a sentence, NOT a ``G-05`` pass, changes no flag/gate/default, pure CPU only,
``$0.00`` USD, zero GPU/LLM/network calls, and locked ``test_half`` is completely untouched.

Strict Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash pinned upstream
files as raw bytes and verify structural metadata, NPZ array headers (shape/dtype only), string
key alignment counts, and document-ID overlap isolation. They NEVER read or aggregate real role
or mark labels, model probability values, or embedding float values, and NEVER call ``numpy.load``.
Step 1 writes strictly 1 private file: ``/work/embed-write/output/moves/mv145-r313/freeze.json``.

Caller: its own command line, unwired in product code by design::

    python -m experiments.d179_mv145_operational_placement_flagging freeze
    python -m experiments.d179_mv145_operational_placement_flagging verify-freeze [--allow-step2]
    python -m experiments.d179_mv145_operational_placement_flagging run

Memory: O(N) over 6,037 discovery + 3,360 public sentences (<200 MB RAM).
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
from experiments import d178_mv144_centered_pca_placement as mv144
from experiments import move_tagger_multi as mtm

ROW = 'MV-145'
GATE = 'd179_mv145_operational_placement_flagging'
DECISION = 'D-179'
VERSION = 'd179-mv145-operational-placement-flagging-v1'
REPO = Path(__file__).resolve().parents[1]

ROLE_CLASSES = tuple(mv144.ROLE_CLASSES)
MARKS = tuple(mv144.MARKS)
NUM_ROLES = len(ROLE_CLASSES)
NUM_MARKS = len(MARKS)
N_FOLDS = mv144.N_FOLDS
BOOTSTRAP_DRAWS = mv144.BOOTSTRAP_DRAWS
TIE_ATOL = mv144.TIE_ATOL
DEFAULT_BGE_DIM = mv144.DEFAULT_BGE_DIM
PCA_DIMS = mv144.PCA_DIMS
C_GRID = (0.1, 1.0, 10.0)

G05_MIN_PRECISION = 0.70
G05_MIN_RECALL = 0.50
G05_MAX_FF_PER_DOC = 1.0
FUNNEL_MIN_RECALL_20PCT = 0.70
FUNNEL_PRIMARY_FRAC = 0.20
FUNNEL_DESC_FRAC = 0.15

FAST_FEATURE_NAMES = (
    'bge_centered_margin',
    'bge_centered_own_sim',
    'bge_centered_margin_sec_z',
    'd161_margin',
    'd161_own_sim',
)

# Deterministic seeds (145100-145102 Discovery CV; 145200-145202 Public OOD-01)
DISCOVERY_BOOT_SEED = 145100
DISCOVERY_INTRUDER_SEED = 145101
DISCOVERY_DELTA_BOOT_SEED = 145102
PUBLIC_BOOT_SEED = 145200
PUBLIC_INTRUDER_SEED = 145201
PUBLIC_DELTA_BOOT_SEED = 145202

STEP1_FILES = frozenset({'freeze.json'})
STEP2_ALLOWED_FILES = frozenset({'freeze.json', 'results.json'})

DEFAULT_EXPECTED_SHA256: dict[str, str] = dict(mv144.DEFAULT_EXPECTED_SHA256)

DISCLAIMER = (
    'LLM-built and provisional (D-034, D-023, D-039, D-050, D-102, D-161, D-171, D-176, D-177, D-178, D-179): '
    'both discovery and public OOD-01 reference roles are two local language models agreeing (MV-134), '
    'student 9-head role+mark predictions come from MV-135 OOF and MV-141 production serve bundle, '
    'and BGE-M3 embeddings come from MV-92 and public-ood-rd04. No person judged a sentence, NOT a '
    'G-05 pass, unwired by design, changes no flag/gate/default, pure CPU ($0.00 USD), and locked '
    'private test_half is completely untouched.'
)

VERDICT_RULES = {
    'centered_margin_verdict': {
        'centering_improves_flagging': (
            'discovery_cv AND public_ood paired delta (bge_centered_margin - bge_only_margin) '
            'pr_auc ci_lo > 0.0 AND neither split funnel_recall_at_20pct ci_hi < 0.0 '
            '(all 4 primary ci_hi >= 0.0)'
        ),
        'centering_harms_flagging': (
            'any primary metric (pr_auc or funnel_recall_at_20pct) paired delta ci_hi < 0.0 on either split'
        ),
        'no_clear_centering_flagging_gain': 'otherwise',
    },
    'fast_oof_over_centered_verdict': {
        'fast_oof_improves_flagging': (
            'discovery_cv AND public_ood paired delta (fast_oof_logistic - bge_centered_margin) '
            'pr_auc ci_lo > 0.0 AND neither split funnel_recall_at_20pct ci_hi < 0.0 '
            '(all 4 primary ci_hi >= 0.0)'
        ),
        'partial_fast_oof_gain': (
            'not fast_oof_improves_flagging AND '
            '(discovery_cv OR public_ood paired delta pr_auc ci_lo > 0.0) '
            'AND no primary metric harmed (all 4 ci_hi >= 0.0) on either split'
        ),
        'fast_oof_harms_flagging': (
            'any primary metric (pr_auc or funnel_recall_at_20pct) paired delta ci_hi < 0.0 on either split'
        ),
        'no_gain_over_centered_margin': 'otherwise',
    },
    'fast_operational_bar_verdict': {
        'fast_clears_g05_bar': (
            'fast_oof_logistic clears OOF-calibrated precision_at_r50 >= 0.70 AND recall_at_r50 >= 0.50 '
            'AND ff_per_doc_at_r50 <= 1.0 on BOTH discovery_cv AND public_ood'
        ),
        'fast_funnel_ready_needs_slow_verifier': (
            'not fast_clears_g05_bar AND '
            'fast_oof_logistic funnel_recall_at_20pct ci_lo >= 0.70 on BOTH discovery_cv AND public_ood'
        ),
        'fast_insufficient_for_funnel': 'otherwise',
    },
}


class At(NamedTuple):
    """All pinned input and output paths for MV-145. Only ``out`` is ever written."""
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


PRODUCTION = At(
    out=mv122.MOVES / 'mv145-r313',
    mv134_dir=mv144.PRODUCTION.mv134_dir,
    mv135_dir=mv144.PRODUCTION.mv135_dir,
    mv141_dir=mv144.PRODUCTION.mv141_dir,
    mv84_dir=mv144.PRODUCTION.mv84_dir,
    mv92_dir=mv144.PRODUCTION.mv92_dir,
    ood_dir=mv144.PRODUCTION.ood_dir,
    ood_rd04_dir=mv144.PRODUCTION.ood_rd04_dir,
    mv40_freeze=mv144.PRODUCTION.mv40_freeze,
    mv33_freeze=mv144.PRODUCTION.mv33_freeze,
)

# Re-export reused helpers cleanly for tests and readability
_build_aligned_eligible = mv144._build_aligned_eligible
_sample_intruders = mv144._sample_intruders
_fit_pca_basis = mv144._fit_pca_basis
_project_sections_with_pca = mv144._project_sections_with_pca
_load_all_records = mv144._load_all_records
_cosine_sim = mv143._cosine_sim


def _refuse(msg: str) -> SystemExit:
    return SystemExit(f'refused: {msg}')


def _is_finite_num(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _to_mv144_at(at: At) -> mv144.At:
    return mv144.At(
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
        pca_dims=at.pca_dims,
        pca_primary_dim=at.pca_dims[1],
    )


def _pinned_paths(at: At) -> dict[str, Path]:
    return mv144._pinned_paths(_to_mv144_at(at))


def _code_hashes() -> dict[str, str]:
    modules = (
        Path(__file__),
        Path(mv144.__file__),
        Path(mv143.__file__),
        Path(mv142.__file__),
        Path(mv141.__file__),
        Path(g05.__file__),
        Path(mm.__file__),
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
        'discovery_delta_boot': DISCOVERY_DELTA_BOOT_SEED,
        'public_boot': PUBLIC_BOOT_SEED,
        'public_intruder': PUBLIC_INTRUDER_SEED,
        'public_delta_boot': PUBLIC_DELTA_BOOT_SEED,
    }


# --- Step 1: verify_inputs, freeze, verify_freeze (ZERO label/prob/vector value reads, ZERO np.load) -----------

def verify_inputs(at: At = PRODUCTION) -> dict:
    """Verify all pinned SHA-256 digests, NPZ headers, 100% key alignment, PCA dims, and isolation ONLY."""
    return mv144.verify_inputs(_to_mv144_at(at))


def _step2_commands(out: Path) -> dict[str, str]:
    return {
        'verify_freeze': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-145 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
            'PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze --out {out}'
        ),
        'run': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 15m -n "embed-write MV-145 Step 2 run" -- '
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
        'c_grid': list(C_GRID),
        'fast_features': list(FAST_FEATURE_NAMES),
        'pca_dims': list(at.pca_dims),
        'g05_bars': {
            'min_precision': G05_MIN_PRECISION,
            'min_recall': G05_MIN_RECALL,
            'max_ff_per_doc': G05_MAX_FF_PER_DOC,
            'funnel_min_recall_20pct': FUNNEL_MIN_RECALL_20PCT,
            'funnel_primary_frac': FUNNEL_PRIMARY_FRAC,
            'funnel_desc_frac': FUNNEL_DESC_FRAC,
        },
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
    """Execute MV-145 Step 1 blind freeze (pure CPU, ZERO label/prob/vector reads, 1 file only)."""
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
    """Fail-closed verification of MV-145 Step 1 freeze (ZERO label/prob/vector reads)."""
    out = Path(at.out)
    frz_path = out / 'freeze.json'
    if not frz_path.is_file():
        raise _refuse('freeze.json is missing')
    files = sorted(p.name for p in out.iterdir())
    allowed = STEP2_ALLOWED_FILES if allow_step2 else STEP1_FILES
    unexpected = sorted(set(files) - allowed)
    if unexpected:
        raise _refuse(f'unexpected file(s) in {out}: {unexpected}')

    stored = mtm._load_json(frz_path, 'mv145/freeze.json')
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


# --- Exhaustive frozen D-179 verdicts ---------------------------------------------------------------------------

def evaluate_verdicts(
    *,
    cent_disc_pr: tuple[float | None, float | None],
    cent_disc_f20: tuple[float | None, float | None],
    cent_pub_pr: tuple[float | None, float | None],
    cent_pub_f20: tuple[float | None, float | None],
    oof_disc_pr: tuple[float | None, float | None],
    oof_disc_f20: tuple[float | None, float | None],
    oof_pub_pr: tuple[float | None, float | None],
    oof_pub_f20: tuple[float | None, float | None],
    oof_disc_p_r50: float | None,
    oof_disc_r_r50: float | None,
    oof_disc_ff_r50: float | None,
    oof_pub_p_r50: float | None,
    oof_pub_r_r50: float | None,
    oof_pub_ff_r50: float | None,
    oof_disc_f20_lo: float | None,
    oof_pub_f20_lo: float | None,
) -> dict[str, str]:
    """Apply exhaustive pre-registered D-179 verdicts in strict order (fails closed on NaN/None)."""
    def _gt(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) > bar

    def _lt(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) < bar

    def _ge(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) >= bar

    def _le(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) <= bar

    # 1. centered_margin_verdict (bge_centered_margin - bge_only_margin)
    c_his = (cent_disc_pr[1], cent_disc_f20[1], cent_pub_pr[1], cent_pub_f20[1])
    c_harmed = any(_lt(hi, 0.0) for hi in c_his)
    c_all_nonharm = all(_ge(hi, 0.0) for hi in c_his)
    c_both_pr = _gt(cent_disc_pr[0], 0.0) and _gt(cent_pub_pr[0], 0.0)
    if c_both_pr and c_all_nonharm:
        centered_verdict = 'centering_improves_flagging'
    elif c_harmed:
        centered_verdict = 'centering_harms_flagging'
    else:
        centered_verdict = 'no_clear_centering_flagging_gain'

    # 2. fast_oof_over_centered_verdict (fast_oof_logistic - bge_centered_margin)
    o_his = (oof_disc_pr[1], oof_disc_f20[1], oof_pub_pr[1], oof_pub_f20[1])
    o_harmed = any(_lt(hi, 0.0) for hi in o_his)
    o_all_nonharm = all(_ge(hi, 0.0) for hi in o_his)
    o_both_pr = _gt(oof_disc_pr[0], 0.0) and _gt(oof_pub_pr[0], 0.0)
    o_any_pr = _gt(oof_disc_pr[0], 0.0) or _gt(oof_pub_pr[0], 0.0)
    if o_both_pr and o_all_nonharm:
        oof_verdict = 'fast_oof_improves_flagging'
    elif o_any_pr and o_all_nonharm:
        oof_verdict = 'partial_fast_oof_gain'
    elif o_harmed:
        oof_verdict = 'fast_oof_harms_flagging'
    else:
        oof_verdict = 'no_gain_over_centered_margin'

    # 3. fast_operational_bar_verdict (fast_oof_logistic G-05 bar vs 20% funnel readiness)
    disc_clears = (
        _ge(oof_disc_p_r50, G05_MIN_PRECISION)
        and _ge(oof_disc_r_r50, G05_MIN_RECALL)
        and _le(oof_disc_ff_r50, G05_MAX_FF_PER_DOC)
    )
    pub_clears = (
        _ge(oof_pub_p_r50, G05_MIN_PRECISION)
        and _ge(oof_pub_r_r50, G05_MIN_RECALL)
        and _le(oof_pub_ff_r50, G05_MAX_FF_PER_DOC)
    )
    funnel_ready = _ge(oof_disc_f20_lo, FUNNEL_MIN_RECALL_20PCT) and _ge(oof_pub_f20_lo, FUNNEL_MIN_RECALL_20PCT)
    if disc_clears and pub_clears:
        bar_verdict = 'fast_clears_g05_bar'
    elif funnel_ready:
        bar_verdict = 'fast_funnel_ready_needs_slow_verifier'
    else:
        bar_verdict = 'fast_insufficient_for_funnel'

    return {
        'centered_margin_verdict': centered_verdict,
        'fast_oof_over_centered_verdict': oof_verdict,
        'fast_operational_bar_verdict': bar_verdict,
    }


# --- Step 2 mathematical primitives (tested on synthetic data in Step 1; NEVER run on real data in Step 1) -----

def _extract_operational_arm_scores(
    sections: list[tuple[tuple[str, str], dict[int, list[dict]]]],
    intruders: dict[tuple[str, str], tuple[int, int, int]],
    arm_key: str,
) -> dict:
    """Build the exact D-179 operational denominator for one embedding/vector arm.

    In each eligible multi-paragraph section:
    - The 1 deterministically planted sentence s* (p_src, intr_idx -> p_dest) is scored in its
      foreign target paragraph p_dest (y = 1), with LOO centroids that NEVER include s* in either
      p_dest (mean(paras[p_dest])) or p_src (mean(paras[p_src] \\ {s*})).
    - All remaining eligible sentences s != s* are scored in their true unperturbed home paragraphs
      (y = 0) with exact LOO home centroid mean(paras[p_home] \\ {s}) vs other paragraphs mean(paras[q]).
    """
    own_sims: list[float] = []
    margins: list[float] = []
    margins_sec_z: list[float] = []
    ys: list[int] = []
    docs: list[str] = []
    folds: list[int] = []

    for sec_key, paras in sections:
        doc = sec_key[0]
        p_src, intr_idx, p_dest = intruders[sec_key]
        para_ids = sorted(paras)
        para_sums = {
            p_id: np.sum([r['vectors'][arm_key] for r in paras[p_id]], axis=0)
            for p_id in para_ids
        }
        para_lens = {p_id: float(len(paras[p_id])) for p_id in para_ids}

        sec_margins: list[float] = []
        for p_id in para_ids:
            for s_pos, rec in enumerate(paras[p_id]):
                u_s = rec['vectors'][arm_key]
                if p_id == p_src and s_pos == intr_idx:
                    # Planted positive: scored in foreign paragraph p_dest; excluded from both p_dest and p_src
                    own_centroid = para_sums[p_dest] / para_lens[p_dest]
                    own_sim = _cosine_sim(u_s, own_centroid)
                    other_sims = []
                    for q in para_ids:
                        if q == p_dest:
                            continue
                        if q == p_src:
                            q_centroid = (para_sums[p_src] - u_s) / (para_lens[p_src] - 1.0)
                        else:
                            q_centroid = para_sums[q] / para_lens[q]
                        other_sims.append(_cosine_sim(u_s, q_centroid))
                    best_other = max(other_sims)
                    y_val = 1
                else:
                    # Unperturbed negative: scored in true home paragraph p_id with LOO centroid
                    own_centroid = (para_sums[p_id] - u_s) / (para_lens[p_id] - 1.0)
                    own_sim = _cosine_sim(u_s, own_centroid)
                    best_other = max(
                        _cosine_sim(u_s, para_sums[q] / para_lens[q])
                        for q in para_ids
                        if q != p_id
                    )
                    y_val = 0

                margin = best_other - own_sim
                own_sims.append(own_sim)
                margins.append(margin)
                sec_margins.append(margin)
                ys.append(y_val)
                docs.append(doc)
                folds.append(-1 if rec.get('fold') is None else int(rec['fold']))

        m_arr = np.asarray(sec_margins, dtype=np.float64)
        m_mean = float(np.mean(m_arr))
        m_std = float(np.std(m_arr, ddof=0))
        if m_std <= 1e-12:
            margins_sec_z.extend([0.0] * len(sec_margins))
        else:
            margins_sec_z.extend(((m_arr - m_mean) / m_std).tolist())

    return {
        'own_sim': np.asarray(own_sims, dtype=np.float64),
        'margin': np.asarray(margins, dtype=np.float64),
        'margin_sec_z': np.asarray(margins_sec_z, dtype=np.float64),
        'y': np.asarray(ys, dtype=np.int8),
        'docs': docs,
        'folds': np.asarray(folds, dtype=np.int64),
    }


def _weighted_funnel_recall_from_groups(
    y_sorted: np.ndarray,
    group_id: np.ndarray,
    n_groups: int,
    w_sorted: np.ndarray,
    frac: float,
) -> float | None:
    """Exact deterministic tie-group funnel recall at top `frac` of total weight."""
    if n_groups == 0 or len(y_sorted) == 0:
        return None
    pos_w = w_sorted * y_sorted
    p_grp = np.bincount(group_id, weights=pos_w, minlength=n_groups)
    w_grp = np.bincount(group_id, weights=w_sorted, minlength=n_groups)
    tot_p = float(p_grp.sum())
    tot_w = float(w_grp.sum())
    if tot_p <= 0.0 or tot_w <= 0.0:
        return None
    budget = float(frac) * tot_w
    if budget <= 0.0:
        return 0.0
    if budget >= tot_w:
        return 1.0

    cum_w = np.cumsum(w_grp)
    # Index of first group where cum_w >= budget
    idx = int(np.searchsorted(cum_w, budget, side='left'))
    if idx >= n_groups:
        return 1.0
    prev_w = float(cum_w[idx - 1]) if idx > 0 else 0.0
    full_pos = float(np.sum(p_grp[:idx])) if idx > 0 else 0.0
    g_w = float(w_grp[idx])
    if g_w <= 0.0:
        return full_pos / tot_p
    rem = min(max(budget - prev_w, 0.0), g_w)
    part_pos = (rem / g_w) * float(p_grp[idx])
    return float((full_pos + part_pos) / tot_p)


def compute_funnel_recall(
    scores: np.ndarray,
    y: np.ndarray,
    frac: float,
    weights: np.ndarray | None = None,
) -> float | None:
    """Deterministic tie-handled funnel recall in the top `frac` of scored sentences."""
    s = np.asarray(scores, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    w = np.ones(len(s), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    order, group_id, n_groups = g05._prepare_tie_groups(s, tie_atol=TIE_ATOL)
    return _weighted_funnel_recall_from_groups(yv[order], group_id, n_groups, w[order], frac)


def _build_fast_feature_matrix(
    sections: list[tuple[tuple[str, str], dict[int, list[dict]]]],
    intruders: dict[tuple[str, str], tuple[int, int, int]],
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Assemble the 5 purely fast features for Arm D (fast_oof_logistic)."""
    bge_c = _extract_operational_arm_scores(sections, intruders, 'bge_centered')
    d161 = _extract_operational_arm_scores(sections, intruders, 'roles_plus_marks')
    if not np.array_equal(bge_c['y'], d161['y']) or bge_c['docs'] != d161['docs']:
        raise _refuse('operational denominator alignment mismatch between bge_centered and roles_plus_marks')
    X = np.column_stack([
        bge_c['margin'],
        bge_c['own_sim'],
        bge_c['margin_sec_z'],
        d161['margin'],
        d161['own_sim'],
    ])
    return X, bge_c['y'], bge_c['docs'], bge_c['folds']


def _standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(X, dtype=np.float64)
    mean = np.mean(arr, axis=0)
    std = np.std(arr, axis=0, ddof=0)
    std = np.where(std <= 1e-12, 1.0, std)
    return mean, std


def _fit_fast_logistic_on_train(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    folds_tr: np.ndarray,
    n_tr_docs: int,
    *,
    c_grid: tuple[float, ...] = C_GRID,
) -> dict:
    """Strictly training-fold-only L2 logistic fit, C selection, scaling, and threshold calibration.

    Selects C in ``c_grid`` maximizing inner-LOFO training-fold PR-AUC (tie-breaking toward smaller C),
    then fits final L2 logistic regression on all training rows with standardized features and
    calibrates ``tau_r50`` and ``tau_1ff`` on training scores. Zero test-fold information enters.
    """
    X_arr = np.asarray(X_tr, dtype=np.float64)
    y_arr = np.asarray(y_tr, dtype=np.int8)
    f_arr = np.asarray(folds_tr, dtype=np.int64)
    tr_folds = sorted({int(f) for f in f_arr.tolist()})

    best_c = float(c_grid[0])
    best_pr = -1.0
    c_pr_map: dict[str, float | None] = {}

    for c_val in c_grid:
        cf = float(c_val)
        lam = 1.0 / cf
        if len(tr_folds) >= 2:
            in_scores = np.zeros(len(y_arr), dtype=np.float64)
            for f_in in tr_folds:
                in_tr = f_arr != f_in
                in_va = f_arr == f_in
                if not np.any(in_va):
                    continue
                mu_in, sd_in = _standardize_fit(X_arr[in_tr])
                m_in = mm.fit_logistic_l2((X_arr[in_tr] - mu_in) / sd_in, y_arr[in_tr], lam=lam)
                in_scores[in_va] = mm.predict_logistic_l2(m_in, (X_arr[in_va] - mu_in) / sd_in)
            pr_c = g05.compute_pr_auc(in_scores, y_arr)
        else:
            mu_in, sd_in = _standardize_fit(X_arr)
            m_in = mm.fit_logistic_l2((X_arr - mu_in) / sd_in, y_arr, lam=lam)
            pr_c = g05.compute_pr_auc(mm.predict_logistic_l2(m_in, (X_arr - mu_in) / sd_in), y_arr)

        c_pr_map[str(cf)] = pr_c
        if pr_c is not None and pr_c > best_pr + TIE_ATOL:
            best_pr = pr_c
            best_c = cf

    mean, std = _standardize_fit(X_arr)
    X_z = (X_arr - mean) / std
    model = mm.fit_logistic_l2(X_z, y_arr, lam=1.0 / best_c)
    tr_logits = np.asarray(mm.predict_logistic_l2(model, X_z), dtype=np.float64)
    tau_r50 = g05.select_tau_for_recall(tr_logits, y_arr, target_recall=G05_MIN_RECALL)
    tau_1ff = g05.select_tau_for_ff_budget(tr_logits, y_arr, n_tr_docs, max_ff_per_doc=G05_MAX_FF_PER_DOC)

    return {
        'selected_C': float(best_c),
        'inner_oof_pr_auc_by_C': c_pr_map,
        'inner_oof_pr_auc': None if best_pr < 0.0 else float(best_pr),
        'mean': mean.tolist(),
        'std': std.tolist(),
        'b': float(model['b']),
        'w': [float(x) for x in model['w'].tolist()],
        'converged': bool(model['converged']),
        'iters': int(model['iters']),
        'tau_r50': float(tau_r50),
        'tau_1ff': float(tau_1ff),
    }


def _predict_fast_logistic(fit_info: dict, X: np.ndarray) -> np.ndarray:
    X_arr = np.asarray(X, dtype=np.float64)
    mean = np.asarray(fit_info['mean'], dtype=np.float64)
    std = np.asarray(fit_info['std'], dtype=np.float64)
    model = {'b': float(fit_info['b']), 'w': np.asarray(fit_info['w'], dtype=np.float64)}
    return np.asarray(mm.predict_logistic_l2(model, (X_arr - mean) / std), dtype=np.float64)


def _compute_oracle_descriptive(scores: np.ndarray, y: np.ndarray, n_docs: int) -> dict:
    """Split-level oracle upper bounds (descriptive ONLY, deciding nothing)."""
    s = np.asarray(scores, dtype=np.float64)
    yv = np.asarray(y, dtype=np.int8)
    n_pos = int(np.sum(yv == 1))

    tau_r50 = g05.select_tau_for_recall(s, yv, target_recall=G05_MIN_RECALL)
    f50 = s >= tau_r50
    tp50 = int(np.sum((yv == 1) & f50))
    fp50 = int(np.sum((yv == 0) & f50))

    tau_1ff = g05.select_tau_for_ff_budget(s, yv, n_docs, max_ff_per_doc=G05_MAX_FF_PER_DOC)
    f1 = s >= tau_1ff
    tp1 = int(np.sum((yv == 1) & f1))
    fp1 = int(np.sum((yv == 0) & f1))

    return {
        'tau_r50_oracle': float(tau_r50),
        'precision_at_r50_oracle': float(tp50 / (tp50 + fp50)) if (tp50 + fp50) > 0 else None,
        'recall_at_r50_oracle': float(tp50 / n_pos) if n_pos > 0 else None,
        'ff_per_doc_at_r50_oracle': float(fp50 / n_docs) if n_docs > 0 else None,
        'tau_1ff_oracle': float(tau_1ff),
        'precision_at_1ff_oracle': float(tp1 / (tp1 + fp1)) if (tp1 + fp1) > 0 else None,
        'recall_at_1ff_oracle': float(tp1 / n_pos) if n_pos > 0 else None,
        'ff_per_doc_at_1ff_oracle': float(fp1 / n_docs) if n_docs > 0 else None,
    }


def _evaluate_operational_arm_with_flags(
    scores: np.ndarray,
    y: np.ndarray,
    docs: list[str],
    flag_r50: np.ndarray,
    flag_1ff: np.ndarray,
    *,
    all_docs: list[str],
    bootstrap_draws: int,
    bootstrap_seed: int,
    calibrated_thresholds: dict,
) -> dict:
    """Summarize operational metrics + 2,000-draw whole-document cluster bootstrap CIs for one arm."""
    s = np.asarray(scores, dtype=np.float64)
    yv = np.asarray(y, dtype=np.int8)
    fr50 = np.asarray(flag_r50, dtype=np.int8)
    f1ff = np.asarray(flag_1ff, dtype=np.int8)

    sorted_docs = sorted(all_docs)
    n_docs = len(sorted_docs)
    doc_to_idx = {d: i for i, d in enumerate(sorted_docs)}
    row_doc_idx = np.asarray([doc_to_idx[d] for d in docs], dtype=np.int64)

    p_doc = np.bincount(row_doc_idx, weights=(yv == 1).astype(np.float64), minlength=n_docs)
    n_doc = np.bincount(row_doc_idx, weights=(yv == 0).astype(np.float64), minlength=n_docs)
    tp_r50_doc = np.bincount(row_doc_idx, weights=((yv == 1) & (fr50 == 1)).astype(np.float64), minlength=n_docs)
    fp_r50_doc = np.bincount(row_doc_idx, weights=((yv == 0) & (fr50 == 1)).astype(np.float64), minlength=n_docs)
    tp_1ff_doc = np.bincount(row_doc_idx, weights=((yv == 1) & (f1ff == 1)).astype(np.float64), minlength=n_docs)
    fp_1ff_doc = np.bincount(row_doc_idx, weights=((yv == 0) & (f1ff == 1)).astype(np.float64), minlength=n_docs)

    def _ratio_point(num_vec: np.ndarray, den_vec: np.ndarray) -> float | None:
        den = float(den_vec.sum())
        return float(num_vec.sum() / den) if den > 0.0 else None

    ones_doc = np.ones(n_docs, dtype=np.float64)
    order, group_id, n_groups = g05._prepare_tie_groups(s, tie_atol=TIE_ATOL)
    y_sorted = yv[order].astype(np.float64)
    doc_idx_sorted = row_doc_idx[order]
    ones_rows = np.ones(len(s), dtype=np.float64)
    pr_fig, roc_fig = g05._weighted_pr_roc_auc_from_groups(y_sorted, group_id, n_groups, ones_rows)
    f20_fig = _weighted_funnel_recall_from_groups(y_sorted, group_id, n_groups, ones_rows, FUNNEL_PRIMARY_FRAC)
    f15_fig = _weighted_funnel_recall_from_groups(y_sorted, group_id, n_groups, ones_rows, FUNNEL_DESC_FRAC)

    figs = {
        'pr_auc': pr_fig,
        'roc_auc': roc_fig,
        'funnel_recall_at_20pct': f20_fig,
        'funnel_recall_at_15pct': f15_fig,
        'precision_at_r50': _ratio_point(tp_r50_doc, tp_r50_doc + fp_r50_doc),
        'recall_at_r50': _ratio_point(tp_r50_doc, p_doc),
        'ff_per_doc_at_r50': _ratio_point(fp_r50_doc, ones_doc),
        'precision_at_1ff': _ratio_point(tp_1ff_doc, tp_1ff_doc + fp_1ff_doc),
        'recall_at_1ff': _ratio_point(tp_1ff_doc, p_doc),
        'ff_per_doc_at_1ff': _ratio_point(fp_1ff_doc, ones_doc),
    }

    rng = np.random.default_rng(bootstrap_seed)
    boot_vals: dict[str, list[float]] = {k: [] for k in figs}
    if n_docs > 0 and bootstrap_draws > 0:
        idx_mat = rng.integers(0, n_docs, size=(bootstrap_draws, n_docs))
        for draw_idx in idx_mat:
            w_doc = np.bincount(draw_idx, minlength=n_docs).astype(np.float64)
            p_tot = float(w_doc @ p_doc)
            tp50 = float(w_doc @ tp_r50_doc)
            fp50 = float(w_doc @ fp_r50_doc)
            tp1 = float(w_doc @ tp_1ff_doc)
            fp1 = float(w_doc @ fp_1ff_doc)

            if tp50 + fp50 > 0.0:
                boot_vals['precision_at_r50'].append(tp50 / (tp50 + fp50))
            if p_tot > 0.0:
                boot_vals['recall_at_r50'].append(tp50 / p_tot)
                boot_vals['recall_at_1ff'].append(tp1 / p_tot)
            boot_vals['ff_per_doc_at_r50'].append(fp50 / float(n_docs))
            if tp1 + fp1 > 0.0:
                boot_vals['precision_at_1ff'].append(tp1 / (tp1 + fp1))
            boot_vals['ff_per_doc_at_1ff'].append(fp1 / float(n_docs))

            w_sorted = w_doc[doc_idx_sorted]
            pr_b, roc_b = g05._weighted_pr_roc_auc_from_groups(y_sorted, group_id, n_groups, w_sorted)
            if pr_b is not None:
                boot_vals['pr_auc'].append(pr_b)
            if roc_b is not None:
                boot_vals['roc_auc'].append(roc_b)
            f20_b = _weighted_funnel_recall_from_groups(y_sorted, group_id, n_groups, w_sorted, FUNNEL_PRIMARY_FRAC)
            if f20_b is not None:
                boot_vals['funnel_recall_at_20pct'].append(f20_b)
            f15_b = _weighted_funnel_recall_from_groups(y_sorted, group_id, n_groups, w_sorted, FUNNEL_DESC_FRAC)
            if f15_b is not None:
                boot_vals['funnel_recall_at_15pct'].append(f15_b)

    out = {k: g05._summarize_boot_vals(figs[k], boot_vals[k], n_docs) for k in figs}
    out['oracle_descriptive'] = _compute_oracle_descriptive(s, yv, n_docs)
    out['counts'] = {
        'n_positives': int(p_doc.sum()),
        'n_negatives': int(n_doc.sum()),
        'n_docs': n_docs,
        'tp_at_r50': int(tp_r50_doc.sum()),
        'fp_at_r50': int(fp_r50_doc.sum()),
        'tp_at_1ff': int(tp_1ff_doc.sum()),
        'fp_at_1ff': int(fp_1ff_doc.sum()),
    }
    out['calibrated_thresholds'] = calibrated_thresholds
    return out


def paired_operational_deltas_bootstrap(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    y: np.ndarray,
    docs: list[str],
    *,
    all_docs: list[str],
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = DISCOVERY_DELTA_BOOT_SEED,
) -> dict:
    """Paired whole-document cluster bootstrap deltas (arm A - arm B) on identical doc draws."""
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    sorted_docs = sorted(all_docs)
    n_docs = len(sorted_docs)
    doc_to_idx = {d: i for i, d in enumerate(sorted_docs)}
    row_doc_idx = np.asarray([doc_to_idx[d] for d in docs], dtype=np.int64)

    ord_a, grp_a, ng_a = g05._prepare_tie_groups(sa, tie_atol=TIE_ATOL)
    ord_b, grp_b, ng_b = g05._prepare_tie_groups(sb, tie_atol=TIE_ATOL)
    ya_s, da_s = yv[ord_a], row_doc_idx[ord_a]
    yb_s, db_s = yv[ord_b], row_doc_idx[ord_b]
    ones = np.ones(len(sa), dtype=np.float64)

    pra, roca = g05._weighted_pr_roc_auc_from_groups(ya_s, grp_a, ng_a, ones)
    prb, rocb = g05._weighted_pr_roc_auc_from_groups(yb_s, grp_b, ng_b, ones)
    f20a = _weighted_funnel_recall_from_groups(ya_s, grp_a, ng_a, ones, FUNNEL_PRIMARY_FRAC)
    f20b = _weighted_funnel_recall_from_groups(yb_s, grp_b, ng_b, ones, FUNNEL_PRIMARY_FRAC)
    f15a = _weighted_funnel_recall_from_groups(ya_s, grp_a, ng_a, ones, FUNNEL_DESC_FRAC)
    f15b = _weighted_funnel_recall_from_groups(yb_s, grp_b, ng_b, ones, FUNNEL_DESC_FRAC)

    figs = {
        'pr_auc': (pra - prb) if (pra is not None and prb is not None) else None,
        'roc_auc': (roca - rocb) if (roca is not None and rocb is not None) else None,
        'funnel_recall_at_20pct': (f20a - f20b) if (f20a is not None and f20b is not None) else None,
        'funnel_recall_at_15pct': (f15a - f15b) if (f15a is not None and f15b is not None) else None,
    }

    rng = np.random.default_rng(bootstrap_seed)
    vals: dict[str, list[float]] = {k: [] for k in figs}
    if n_docs > 0 and bootstrap_draws > 0:
        idx_mat = rng.integers(0, n_docs, size=(bootstrap_draws, n_docs))
        for draw_idx in idx_mat:
            w_doc = np.bincount(draw_idx, minlength=n_docs).astype(np.float64)
            wa, wb = w_doc[da_s], w_doc[db_s]
            pa, ra = g05._weighted_pr_roc_auc_from_groups(ya_s, grp_a, ng_a, wa)
            pb, rb = g05._weighted_pr_roc_auc_from_groups(yb_s, grp_b, ng_b, wb)
            if pa is not None and pb is not None:
                vals['pr_auc'].append(pa - pb)
            if ra is not None and rb is not None:
                vals['roc_auc'].append(ra - rb)
            fa20 = _weighted_funnel_recall_from_groups(ya_s, grp_a, ng_a, wa, FUNNEL_PRIMARY_FRAC)
            fb20 = _weighted_funnel_recall_from_groups(yb_s, grp_b, ng_b, wb, FUNNEL_PRIMARY_FRAC)
            if fa20 is not None and fb20 is not None:
                vals['funnel_recall_at_20pct'].append(fa20 - fb20)
            fa15 = _weighted_funnel_recall_from_groups(ya_s, grp_a, ng_a, wa, FUNNEL_DESC_FRAC)
            fb15 = _weighted_funnel_recall_from_groups(yb_s, grp_b, ng_b, wb, FUNNEL_DESC_FRAC)
            if fa15 is not None and fb15 is not None:
                vals['funnel_recall_at_15pct'].append(fa15 - fb15)

    return {k: g05._summarize_boot_vals(figs[k], vals[k], n_docs) for k in figs}


def _oof_calibrate_static_arm(
    scores: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    all_docs: list[str],
    doc_fold: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Strictly training-fold-only threshold calibration for a zero-parameter arm on Discovery CV."""
    flag_r50 = np.zeros(len(scores), dtype=np.int8)
    flag_1ff = np.zeros(len(scores), dtype=np.int8)
    tau_r50_by_fold: dict[str, float] = {}
    tau_1ff_by_fold: dict[str, float] = {}
    for k in range(N_FOLDS):
        tr = folds != k
        va = folds == k
        n_tr_docs = sum(1 for d in all_docs if doc_fold[d] != k)
        t50 = g05.select_tau_for_recall(scores[tr], y[tr], target_recall=G05_MIN_RECALL)
        t1 = g05.select_tau_for_ff_budget(scores[tr], y[tr], n_tr_docs, max_ff_per_doc=G05_MAX_FF_PER_DOC)
        tau_r50_by_fold[str(k)] = float(t50)
        tau_1ff_by_fold[str(k)] = float(t1)
        if np.any(va):
            flag_r50[va] = (scores[va] >= t50).astype(np.int8)
            flag_1ff[va] = (scores[va] >= t1).astype(np.int8)
    return flag_r50, flag_1ff, {'tau_r50_by_fold': tau_r50_by_fold, 'tau_1ff_by_fold': tau_1ff_by_fold}


def _transfer_calibrate_static_arm(
    disc_scores: np.ndarray,
    disc_y: np.ndarray,
    n_disc_docs: int,
    pub_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Frozen threshold transfer from all Discovery docs to Public OOD-01 (zero OOD tuning)."""
    t50 = g05.select_tau_for_recall(disc_scores, disc_y, target_recall=G05_MIN_RECALL)
    t1 = g05.select_tau_for_ff_budget(disc_scores, disc_y, n_disc_docs, max_ff_per_doc=G05_MAX_FF_PER_DOC)
    flag_r50 = (pub_scores >= t50).astype(np.int8)
    flag_1ff = (pub_scores >= t1).astype(np.int8)
    return flag_r50, flag_1ff, {'tau_r50_frozen': float(t50), 'tau_1ff_frozen': float(t1)}


def run(at: At = PRODUCTION, *, bootstrap_draws: int = BOOTSTRAP_DRAWS) -> dict:
    """Execute MV-145 Step 2 (pure CPU; ONLY after Step 1 D-034 audit & merge)."""
    out = Path(at.out)
    res_path = out / 'results.json'
    if res_path.exists():
        raise _refuse('results.json already exists')

    vf = verify_freeze(at, allow_step2=True)
    disc_recs, pub_recs = _load_all_records(_to_mv144_at(at))

    disc_elig, disc_elig_keys = _build_aligned_eligible(disc_recs)
    pub_elig, pub_elig_keys = _build_aligned_eligible(pub_recs)
    disc_docs = sorted({r['doc'] for r in disc_recs})
    pub_docs = sorted({r['doc'] for r in pub_recs})
    doc_fold = {r['doc']: r['fold'] for r in disc_recs}

    disc_intruders = _sample_intruders(disc_elig, seed=DISCOVERY_INTRUDER_SEED)
    pub_intruders = _sample_intruders(pub_elig, seed=PUBLIC_INTRUDER_SEED)

    # --- Extract static arms on Discovery CV and Public OOD-01 --------------------------------------------------
    disc_bge_raw = _extract_operational_arm_scores(disc_elig, disc_intruders, 'bge_only')
    disc_bge_cent = _extract_operational_arm_scores(disc_elig, disc_intruders, 'bge_centered')
    disc_d161 = _extract_operational_arm_scores(disc_elig, disc_intruders, 'roles_plus_marks')

    pub_bge_raw = _extract_operational_arm_scores(pub_elig, pub_intruders, 'bge_only')
    pub_bge_cent = _extract_operational_arm_scores(pub_elig, pub_intruders, 'bge_centered')
    pub_d161 = _extract_operational_arm_scores(pub_elig, pub_intruders, 'roles_plus_marks')

    disc_y = disc_bge_cent['y']
    disc_row_docs = disc_bge_cent['docs']
    disc_folds = disc_bge_cent['folds']
    pub_y = pub_bge_cent['y']
    pub_row_docs = pub_bge_cent['docs']

    disc_scores_map: dict[str, np.ndarray] = {
        'bge_only_margin': disc_bge_raw['margin'],
        'bge_centered_margin': disc_bge_cent['margin'],
        'd161_margin': disc_d161['margin'],
        'bge_centered_margin_sec_z': disc_bge_cent['margin_sec_z'],
    }
    pub_scores_map: dict[str, np.ndarray] = {
        'bge_only_margin': pub_bge_raw['margin'],
        'bge_centered_margin': pub_bge_cent['margin'],
        'd161_margin': pub_d161['margin'],
        'bge_centered_margin_sec_z': pub_bge_cent['margin_sec_z'],
    }

    disc_arm_res: dict[str, dict] = {}
    pub_arm_res: dict[str, dict] = {}

    for arm in ('bge_only_margin', 'bge_centered_margin', 'd161_margin', 'bge_centered_margin_sec_z'):
        d_f50, d_f1, d_th = _oof_calibrate_static_arm(
            disc_scores_map[arm], disc_y, disc_folds, disc_docs, doc_fold,
        )
        disc_arm_res[arm] = _evaluate_operational_arm_with_flags(
            disc_scores_map[arm], disc_y, disc_row_docs, d_f50, d_f1,
            all_docs=disc_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=DISCOVERY_BOOT_SEED,
            calibrated_thresholds=d_th,
        )
        p_f50, p_f1, p_th = _transfer_calibrate_static_arm(
            disc_scores_map[arm], disc_y, len(disc_docs), pub_scores_map[arm],
        )
        pub_arm_res[arm] = _evaluate_operational_arm_with_flags(
            pub_scores_map[arm], pub_y, pub_row_docs, p_f50, p_f1,
            all_docs=pub_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=PUBLIC_BOOT_SEED,
            calibrated_thresholds=p_th,
        )

    # --- Arm D: fast_oof_logistic (5 fast features, strictly training-fold-only fit/scaling/C/thresholds) -------
    X_disc, y_disc_x, docs_disc_x, folds_disc_x = _build_fast_feature_matrix(disc_elig, disc_intruders)
    X_pub, y_pub_x, docs_pub_x, _ = _build_fast_feature_matrix(pub_elig, pub_intruders)
    if not np.array_equal(y_disc_x, disc_y) or docs_disc_x != disc_row_docs:
        raise _refuse('Discovery fast feature alignment mismatch')
    if not np.array_equal(y_pub_x, pub_y) or docs_pub_x != pub_row_docs:
        raise _refuse('Public fast feature alignment mismatch')

    disc_oof_scores = np.zeros(len(disc_y), dtype=np.float64)
    disc_oof_f50 = np.zeros(len(disc_y), dtype=np.int8)
    disc_oof_f1 = np.zeros(len(disc_y), dtype=np.int8)
    disc_oof_fits: dict[str, dict] = {}
    disc_oof_th: dict[str, dict[str, float]] = {'tau_r50_by_fold': {}, 'tau_1ff_by_fold': {}}

    for k in range(N_FOLDS):
        tr = folds_disc_x != k
        va = folds_disc_x == k
        n_tr_docs = sum(1 for d in disc_docs if doc_fold[d] != k)
        fit_k = _fit_fast_logistic_on_train(X_disc[tr], y_disc_x[tr], folds_disc_x[tr], n_tr_docs)
        disc_oof_fits[str(k)] = fit_k
        disc_oof_th['tau_r50_by_fold'][str(k)] = fit_k['tau_r50']
        disc_oof_th['tau_1ff_by_fold'][str(k)] = fit_k['tau_1ff']
        if np.any(va):
            va_sc = _predict_fast_logistic(fit_k, X_disc[va])
            disc_oof_scores[va] = va_sc
            disc_oof_f50[va] = (va_sc >= fit_k['tau_r50']).astype(np.int8)
            disc_oof_f1[va] = (va_sc >= fit_k['tau_1ff']).astype(np.int8)

    disc_scores_map['fast_oof_logistic'] = disc_oof_scores
    disc_arm_res['fast_oof_logistic'] = _evaluate_operational_arm_with_flags(
        disc_oof_scores, disc_y, disc_row_docs, disc_oof_f50, disc_oof_f1,
        all_docs=disc_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=DISCOVERY_BOOT_SEED,
        calibrated_thresholds=disc_oof_th,
    )

    fit_full = _fit_fast_logistic_on_train(X_disc, y_disc_x, folds_disc_x, len(disc_docs))
    pub_oof_scores = _predict_fast_logistic(fit_full, X_pub)
    pub_oof_f50 = (pub_oof_scores >= fit_full['tau_r50']).astype(np.int8)
    pub_oof_f1 = (pub_oof_scores >= fit_full['tau_1ff']).astype(np.int8)
    pub_scores_map['fast_oof_logistic'] = pub_oof_scores
    pub_arm_res['fast_oof_logistic'] = _evaluate_operational_arm_with_flags(
        pub_oof_scores, pub_y, pub_row_docs, pub_oof_f50, pub_oof_f1,
        all_docs=pub_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=PUBLIC_BOOT_SEED,
        calibrated_thresholds={'tau_r50_frozen': fit_full['tau_r50'], 'tau_1ff_frozen': fit_full['tau_1ff']},
    )

    # --- Descriptive PCA-256 and PCA-128 margin contrasts (training-fold-only PCA + thresholds) -----------------
    max_k = max(at.pca_dims)
    pca_contrast_map = (
        ('bge_centered_pca256_margin', 'bge_centered_pca256'),
        ('bge_centered_pca128_margin', 'bge_centered_pca128'),
    )
    disc_pca_scores = {out_name: np.zeros(len(disc_y), dtype=np.float64) for out_name, _ in pca_contrast_map}
    disc_pca_f50 = {out_name: np.zeros(len(disc_y), dtype=np.int8) for out_name, _ in pca_contrast_map}
    disc_pca_f1 = {out_name: np.zeros(len(disc_y), dtype=np.int8) for out_name, _ in pca_contrast_map}
    disc_pca_th = {
        out_name: {'tau_r50_by_fold': {}, 'tau_1ff_by_fold': {}} for out_name, _ in pca_contrast_map
    }

    for k in range(N_FOLDS):
        train_all = [r for r in disc_recs if r['fold'] != k]
        pca_k = _fit_pca_basis(train_all, max_k=max_k)
        n_tr_docs = sum(1 for d in disc_docs if doc_fold[d] != k)

        train_secs = [s for s in disc_elig if doc_fold[s[0][0]] != k]
        test_secs = [s for s in disc_elig if doc_fold[s[0][0]] == k]
        train_secs_pca = _project_sections_with_pca(train_secs, pca_k, pca_dims=at.pca_dims)
        test_secs_pca = _project_sections_with_pca(test_secs, pca_k, pca_dims=at.pca_dims)
        va_mask = disc_folds == k

        for out_name, vec_key in pca_contrast_map:
            tr_den = _extract_operational_arm_scores(train_secs_pca, disc_intruders, vec_key)
            va_den = _extract_operational_arm_scores(test_secs_pca, disc_intruders, vec_key)
            t50 = g05.select_tau_for_recall(tr_den['margin'], tr_den['y'], target_recall=G05_MIN_RECALL)
            t1 = g05.select_tau_for_ff_budget(tr_den['margin'], tr_den['y'], n_tr_docs, max_ff_per_doc=G05_MAX_FF_PER_DOC)
            disc_pca_th[out_name]['tau_r50_by_fold'][str(k)] = float(t50)
            disc_pca_th[out_name]['tau_1ff_by_fold'][str(k)] = float(t1)
            disc_pca_scores[out_name][va_mask] = va_den['margin']
            disc_pca_f50[out_name][va_mask] = (va_den['margin'] >= t50).astype(np.int8)
            disc_pca_f1[out_name][va_mask] = (va_den['margin'] >= t1).astype(np.int8)

    pca_full = _fit_pca_basis(disc_recs, max_k=max_k)
    disc_elig_full_pca = _project_sections_with_pca(disc_elig, pca_full, pca_dims=at.pca_dims)
    pub_elig_full_pca = _project_sections_with_pca(pub_elig, pca_full, pca_dims=at.pca_dims)

    for out_name, vec_key in pca_contrast_map:
        disc_scores_map[out_name] = disc_pca_scores[out_name]
        disc_arm_res[out_name] = _evaluate_operational_arm_with_flags(
            disc_pca_scores[out_name], disc_y, disc_row_docs, disc_pca_f50[out_name], disc_pca_f1[out_name],
            all_docs=disc_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=DISCOVERY_BOOT_SEED,
            calibrated_thresholds=disc_pca_th[out_name],
        )
        d_full_den = _extract_operational_arm_scores(disc_elig_full_pca, disc_intruders, vec_key)
        p_full_den = _extract_operational_arm_scores(pub_elig_full_pca, pub_intruders, vec_key)
        p_f50, p_f1, p_th = _transfer_calibrate_static_arm(
            d_full_den['margin'], d_full_den['y'], len(disc_docs), p_full_den['margin'],
        )
        pub_scores_map[out_name] = p_full_den['margin']
        pub_arm_res[out_name] = _evaluate_operational_arm_with_flags(
            p_full_den['margin'], pub_y, pub_row_docs, p_f50, p_f1,
            all_docs=pub_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=PUBLIC_BOOT_SEED,
            calibrated_thresholds=p_th,
        )

    # --- Paired whole-document cluster bootstrap deltas ----------------------------------------------------------
    delta_pairs = (
        ('bge_centered_margin_minus_bge_only_margin', 'bge_centered_margin', 'bge_only_margin'),
        ('fast_oof_logistic_minus_bge_centered_margin', 'fast_oof_logistic', 'bge_centered_margin'),
        ('fast_oof_logistic_minus_bge_only_margin', 'fast_oof_logistic', 'bge_only_margin'),
        ('fast_oof_logistic_minus_d161_margin', 'fast_oof_logistic', 'd161_margin'),
    )
    disc_deltas = {
        name: paired_operational_deltas_bootstrap(
            disc_scores_map[a], disc_scores_map[b], disc_y, disc_row_docs,
            all_docs=disc_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=DISCOVERY_DELTA_BOOT_SEED,
        )
        for name, a, b in delta_pairs
    }
    pub_deltas = {
        name: paired_operational_deltas_bootstrap(
            pub_scores_map[a], pub_scores_map[b], pub_y, pub_row_docs,
            all_docs=pub_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=PUBLIC_DELTA_BOOT_SEED,
        )
        for name, a, b in delta_pairs
    }

    # --- Exhaustive frozen D-179 verdicts ------------------------------------------------------------------------
    verdicts = evaluate_verdicts(
        cent_disc_pr=(
            disc_deltas['bge_centered_margin_minus_bge_only_margin']['pr_auc']['ci_lo'],
            disc_deltas['bge_centered_margin_minus_bge_only_margin']['pr_auc']['ci_hi'],
        ),
        cent_disc_f20=(
            disc_deltas['bge_centered_margin_minus_bge_only_margin']['funnel_recall_at_20pct']['ci_lo'],
            disc_deltas['bge_centered_margin_minus_bge_only_margin']['funnel_recall_at_20pct']['ci_hi'],
        ),
        cent_pub_pr=(
            pub_deltas['bge_centered_margin_minus_bge_only_margin']['pr_auc']['ci_lo'],
            pub_deltas['bge_centered_margin_minus_bge_only_margin']['pr_auc']['ci_hi'],
        ),
        cent_pub_f20=(
            pub_deltas['bge_centered_margin_minus_bge_only_margin']['funnel_recall_at_20pct']['ci_lo'],
            pub_deltas['bge_centered_margin_minus_bge_only_margin']['funnel_recall_at_20pct']['ci_hi'],
        ),
        oof_disc_pr=(
            disc_deltas['fast_oof_logistic_minus_bge_centered_margin']['pr_auc']['ci_lo'],
            disc_deltas['fast_oof_logistic_minus_bge_centered_margin']['pr_auc']['ci_hi'],
        ),
        oof_disc_f20=(
            disc_deltas['fast_oof_logistic_minus_bge_centered_margin']['funnel_recall_at_20pct']['ci_lo'],
            disc_deltas['fast_oof_logistic_minus_bge_centered_margin']['funnel_recall_at_20pct']['ci_hi'],
        ),
        oof_pub_pr=(
            pub_deltas['fast_oof_logistic_minus_bge_centered_margin']['pr_auc']['ci_lo'],
            pub_deltas['fast_oof_logistic_minus_bge_centered_margin']['pr_auc']['ci_hi'],
        ),
        oof_pub_f20=(
            pub_deltas['fast_oof_logistic_minus_bge_centered_margin']['funnel_recall_at_20pct']['ci_lo'],
            pub_deltas['fast_oof_logistic_minus_bge_centered_margin']['funnel_recall_at_20pct']['ci_hi'],
        ),
        oof_disc_p_r50=disc_arm_res['fast_oof_logistic']['precision_at_r50']['figure'],
        oof_disc_r_r50=disc_arm_res['fast_oof_logistic']['recall_at_r50']['figure'],
        oof_disc_ff_r50=disc_arm_res['fast_oof_logistic']['ff_per_doc_at_r50']['figure'],
        oof_pub_p_r50=pub_arm_res['fast_oof_logistic']['precision_at_r50']['figure'],
        oof_pub_r_r50=pub_arm_res['fast_oof_logistic']['recall_at_r50']['figure'],
        oof_pub_ff_r50=pub_arm_res['fast_oof_logistic']['ff_per_doc_at_r50']['figure'],
        oof_disc_f20_lo=disc_arm_res['fast_oof_logistic']['funnel_recall_at_20pct']['ci_lo'],
        oof_pub_f20_lo=pub_arm_res['fast_oof_logistic']['funnel_recall_at_20pct']['ci_lo'],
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
        'c_grid': list(C_GRID),
        'fast_features': list(FAST_FEATURE_NAMES),
        'pca_dims': list(at.pca_dims),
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
                    'n_positives': int(np.sum(disc_y == 1)),
                    'n_negatives': int(np.sum(disc_y == 0)),
                },
                'fast_oof_logistic_fits': disc_oof_fits,
                'arms': disc_arm_res,
                'paired_deltas': disc_deltas,
            },
            'public_ood': {
                'counts': {
                    'docs': len(pub_docs),
                    'eligible_sections': len(pub_elig),
                    'eligible_paragraphs': sum(len(p) for _, p in pub_elig),
                    'eligible_sentences': len(pub_elig_keys),
                    'n_positives': int(np.sum(pub_y == 1)),
                    'n_negatives': int(np.sum(pub_y == 0)),
                },
                'fast_oof_logistic_frozen_transfer_fit': fit_full,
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
        description='MV-145 (D-179): Stage-1 operational G-05 cross-paragraph misplacement flagging and funnel recall.',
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
