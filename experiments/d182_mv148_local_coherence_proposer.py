"""MV-148 (D-182): Stage-1 fast-layer local-neighbor coherence + paragraph-centroid
cross-paragraph misplacement flagging and two-layer proposer ceiling on Discovery CV (24 docs)
and external Public OOD-01 (40 docs).

Reuses the exact alignment, Part B teacher-agreed eligible multi-paragraph section, L2 logistic
regression, tie-group PR/ROC-AUC, funnel recall, and threshold-calibration primitives from
``experiments/d179_mv145_operational_placement_flagging.py`` (``MV-145``),
``experiments/d178_mv144_centered_pca_placement.py`` (``MV-144``),
``experiments/d177_mv143_hybrid_placement.py`` (``MV-143``),
``experiments/d176_mv142_d161_structure_placement.py`` (``MV-142``),
``experiments/d112_5x_g05_operational_discovery.py``, and
``experiments/d112_missing_move_discovery.py`` without modifying any prior module.

Strictly LLM-built and provisional (D-034, D-023, D-039, D-050, D-069, D-081, D-102, D-161,
D-176, D-177, D-178, D-179, D-180, D-181, D-182): no person judged a sentence, NOT a ``G-05``
pass, unwired by design, changes no flag/gate/default, pure CPU only, ``$0.00`` USD, zero
GPU/LLM/network calls, and locked ``test_half`` (29 docs) and ``MV-33`` (7 docs) are completely
untouched.

Strict Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash pinned upstream
files as raw bytes and verify structural metadata, NPZ array headers (shape/dtype only), string
key alignment counts, and document-ID overlap isolation. They NEVER read or aggregate real role
or mark labels, model probability values, embedding float values, or baseline metric values, and
NEVER call ``numpy.load``. Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv148-r313/freeze.json``.

Caller: its own command line, unwired in product code by design::

    python -m experiments.d182_mv148_local_coherence_proposer freeze
    python -m experiments.d182_mv148_local_coherence_proposer verify-freeze [--allow-step2]
    python -m experiments.d182_mv148_local_coherence_proposer run

Memory: O(N) over 6,037 discovery + 3,360 public sentences (<200 MB RAM).
"""
from __future__ import annotations

import argparse
from collections import Counter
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
from experiments import d179_mv145_operational_placement_flagging as mv145
from experiments import move_tagger_multi as mtm

ROW = 'MV-148'
GATE = 'd182_mv148_local_coherence_proposer'
DECISION = 'D-182'
VERSION = 'd182-mv148-local-coherence-proposer-v1'
REPO = Path(__file__).resolve().parents[1]

ROLE_CLASSES = tuple(mv145.ROLE_CLASSES)
MARKS = tuple(mv145.MARKS)
NUM_ROLES = len(ROLE_CLASSES)
NUM_MARKS = len(MARKS)
N_FOLDS = mv145.N_FOLDS
BOOTSTRAP_DRAWS = mv145.BOOTSTRAP_DRAWS
TIE_ATOL = mv145.TIE_ATOL
DEFAULT_BGE_DIM = mv145.DEFAULT_BGE_DIM
C_GRID = mv145.C_GRID

G05_MIN_PRECISION = mv145.G05_MIN_PRECISION
G05_MIN_RECALL = mv145.G05_MIN_RECALL
G05_MAX_FF_PER_DOC = mv145.G05_MAX_FF_PER_DOC
PROPOSER_READY_MIN_CI_LO = 0.70
FUNNEL_PRIMARY_FRAC = mv145.FUNNEL_PRIMARY_FRAC
FUNNEL_DESC_FRAC = mv145.FUNNEL_DESC_FRAC
TOPK_KS = (1, 2, 3, 4)
SLOT_BUCKETS = ('start', 'middle', 'end')

MV145_FEATURE_NAMES = tuple(mv145.FAST_FEATURE_NAMES)
LOCAL_COHERENCE_FEATURE_NAMES = (
    'local_neighbor_sim',
    'local_neighbor_sim_sec_z',
    'local_bridge_drop',
    'local_best_other_neighbor_margin',
    'd161_neighbor_sim',
)
ALL_FEATURE_NAMES = MV145_FEATURE_NAMES + LOCAL_COHERENCE_FEATURE_NAMES

ARM_FEATURES: dict[str, tuple[str, ...]] = {
    'mv145_fast_oof_logistic': MV145_FEATURE_NAMES,
    'fast_local_coherence_logistic': ALL_FEATURE_NAMES,
    'local_coherence_only_logistic': LOCAL_COHERENCE_FEATURE_NAMES,
}

# Deterministic seeds (148100-148102 Discovery CV; 148200-148202 Public OOD-01)
DISCOVERY_BOOT_SEED = 148100
DISCOVERY_INTRUDER_SEED = 148101
DISCOVERY_DELTA_BOOT_SEED = 148102
PUBLIC_BOOT_SEED = 148200
PUBLIC_INTRUDER_SEED = 148201
PUBLIC_DELTA_BOOT_SEED = 148202

STEP1_FILES = frozenset({'freeze.json'})
STEP2_ALLOWED_FILES = frozenset({'freeze.json', 'results.json'})

DEFAULT_EXPECTED_SHA256: dict[str, str] = {
    **mv145.DEFAULT_EXPECTED_SHA256,
    'mv146/freeze.json': '366755801a5b0702b75b0e365b5ba727d9390ca96d3971cab46401e66a1392d8',
    'mv145/results.json': '9b999b8b73a430f0e02ec897a972c2038e940c63d6ea4a93792d634e9f79fe99',
}

DISCLAIMER = (
    'LLM-built and provisional (D-034, D-023, D-039, D-050, D-069, D-081, D-102, D-161, D-176, '
    'D-177, D-178, D-179, D-180, D-181, D-182): both discovery and public OOD-01 reference roles '
    'are two local language models agreeing (MV-134), student 9-head role+mark predictions come '
    'from MV-135 OOF and MV-141 production serve bundle, BGE-M3 embeddings come from MV-92 and '
    'public-ood-rd04, and Public OOD-01 perturbed sections/insertion slots come verbatim from '
    'MV-146 freeze.json. No person judged a sentence, NOT a G-05 pass, unwired by design, changes '
    'no flag/gate/default, pure CPU ($0.00 USD), zero GPU/LLM/network calls, and locked private '
    'test_half (29 docs) and MV-33 (7 docs) are completely untouched.'
)

VERDICT_RULES = {
    'local_coherence_over_mv145_verdict': {
        'local_coherence_improves_proposer': (
            'paired delta (fast_local_coherence_logistic - mv145_fast_oof_logistic) has '
            'pr_auc ci_lo > 0.0 on BOTH discovery_cv AND public_ood, AND public_ood '
            'top2_recall_ceiling ci_lo > 0.0, AND no primary metric ci_hi < 0.0 on either split '
            '(all 5 primary ci_hi >= 0.0: discovery_cv pr_auc & funnel_recall_at_20pct; '
            'public_ood pr_auc, funnel_recall_at_20pct & top2_recall_ceiling)'
        ),
        'partial_local_coherence_gain': (
            'not local_coherence_improves_proposer AND at least one of discovery_cv pr_auc, '
            'public_ood pr_auc, or public_ood top2_recall_ceiling paired delta has ci_lo > 0.0, '
            'AND no primary metric ci_hi < 0.0 on either split (all 5 primary ci_hi >= 0.0)'
        ),
        'local_coherence_harms_proposer': (
            'any primary paired delta (discovery_cv pr_auc or funnel_recall_at_20pct; '
            'public_ood pr_auc, funnel_recall_at_20pct, or top2_recall_ceiling) has ci_hi < 0.0'
        ),
        'no_gain_over_mv145': 'otherwise',
    },
    'proposer_operational_bar_verdict': {
        'fast_clears_g05_bar': (
            'fast_local_coherence_logistic clears OOF-calibrated precision_at_r50 >= 0.70 AND '
            'recall_at_r50 >= 0.50 AND ff_per_doc_at_r50 <= 1.0 on BOTH discovery_cv AND public_ood'
        ),
        'proposer_ready_for_graded_verifier': (
            'not fast_clears_g05_bar AND (public_ood top2_recall_ceiling ci_lo >= 0.70 OR '
            '(discovery_cv funnel_recall_at_20pct ci_lo >= 0.70 AND '
            'public_ood funnel_recall_at_20pct ci_lo >= 0.70))'
        ),
        'proposer_still_insufficient': 'otherwise',
    },
}


class At(NamedTuple):
    """All pinned input and output paths for MV-148. Only ``out`` is ever written."""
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
    mv146_freeze: Path
    mv145_results: Path
    expected_sha256: dict[str, str] | None = DEFAULT_EXPECTED_SHA256
    bge_dim: int = DEFAULT_BGE_DIM


PRODUCTION = At(
    out=mv122.MOVES / 'mv148-r313',
    mv134_dir=mv145.PRODUCTION.mv134_dir,
    mv135_dir=mv145.PRODUCTION.mv135_dir,
    mv141_dir=mv145.PRODUCTION.mv141_dir,
    mv84_dir=mv145.PRODUCTION.mv84_dir,
    mv92_dir=mv145.PRODUCTION.mv92_dir,
    ood_dir=mv145.PRODUCTION.ood_dir,
    ood_rd04_dir=mv145.PRODUCTION.ood_rd04_dir,
    mv40_freeze=mv145.PRODUCTION.mv40_freeze,
    mv33_freeze=mv145.PRODUCTION.mv33_freeze,
    mv146_freeze=mv122.MOVES / 'mv146-r313' / 'freeze.json',
    mv145_results=mv122.MOVES / 'mv145-r313' / 'results.json',
)

# Re-export reused helpers cleanly
_build_aligned_eligible = mv145._build_aligned_eligible
_load_all_records = mv145._load_all_records
_cosine_sim = mv143._cosine_sim


def _refuse(msg: str) -> SystemExit:
    return SystemExit(f'refused: {msg}')


def _is_finite_num(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _to_mv145_at(at: At) -> mv145.At:
    return mv145.At(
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
        expected_sha256=(
            {k: v for k, v in at.expected_sha256.items() if k in mv145.DEFAULT_EXPECTED_SHA256}
            if at.expected_sha256 is not None
            else None
        ),
        bge_dim=at.bge_dim,
        pca_dims=(
            (min(4, at.bge_dim), min(8, at.bge_dim), min(12, at.bge_dim))
            if at.bge_dim < max(mv145.PCA_DIMS)
            else mv145.PCA_DIMS
        ),
    )


def _pinned_paths(at: At) -> dict[str, Path]:
    paths = dict(mv145._pinned_paths(_to_mv145_at(at)))
    paths['mv146/freeze.json'] = Path(at.mv146_freeze)
    paths['mv145/results.json'] = Path(at.mv145_results)
    return paths


def _code_hashes() -> dict[str, str]:
    modules = (
        Path(__file__),
        Path(mv145.__file__),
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


# --- Step 1: verify_inputs, freeze, verify_freeze (ZERO label/prob/vector/metric reads, ZERO np.load) ----------

def verify_inputs(at: At = PRODUCTION) -> dict:
    """Verify all pinned SHA-256 digests, NPZ headers, 100% key alignment, and isolation ONLY."""
    base = mv145.verify_inputs(_to_mv145_at(at))
    upstream_sha256 = dict(base['upstream_sha256'])

    for key, path in (
        ('mv146/freeze.json', Path(at.mv146_freeze)),
        ('mv145/results.json', Path(at.mv145_results)),
    ):
        if not path.is_file():
            raise _refuse(f'pinned input {key} is missing: {path}')
        digest = mtm._sha256_file(path)
        upstream_sha256[key] = digest
        if at.expected_sha256 is not None and key in at.expected_sha256:
            want = at.expected_sha256[key]
            if digest != want:
                raise _refuse(f'pinned input {key} sha256 {digest} != expected {want}')

    # Verify structural metadata of mv146/freeze.json (zero text/label/vector/metric reads)
    mv146_frz = mtm._load_json(Path(at.mv146_freeze), 'mv146/freeze.json')
    if mv146_frz.get('row') != 'MV-146':
        raise _refuse('mv146/freeze.json row mismatch')
    pert_items = [it for it in (mv146_frz.get('main_items') or []) if it.get('kind') == 'perturbed']
    clean_items = [it for it in (mv146_frz.get('main_items') or []) if it.get('kind') == 'clean']
    if not pert_items or len(pert_items) != len(clean_items):
        raise _refuse(
            f'mv146/freeze.json perturbed/clean count mismatch: {len(pert_items)} vs {len(clean_items)}'
        )
    req_pert_keys = (
        'doc', 'section', 'orig_p_src', 'src_local_idx',
        'orig_p_dest', 'insert_slot', 'orig_sent_idx', 'slot_bucket',
    )
    slot_counts: Counter[str] = Counter()
    pert_docs: set[str] = set()
    for it in pert_items:
        for rk in req_pert_keys:
            if rk not in it:
                raise _refuse(f'mv146/freeze.json perturbed item missing key {rk!r}')
        bucket = str(it['slot_bucket'])
        if bucket not in SLOT_BUCKETS:
            raise _refuse(f'mv146/freeze.json invalid slot_bucket {bucket!r}')
        slot_counts[bucket] += 1
        pert_docs.add(str(it['doc']))

    # Confirm mv146 perturbed docs are a subset of Public OOD-01 docs (zero leakage)
    pub_sec_lens, _ = sd._read_structural_sections(Path(at.ood_dir) / 'sections.jsonl', 'ood01/sections.jsonl')
    pub_docs = {d for d, _ in pub_sec_lens}
    extra_docs = pert_docs - pub_docs
    if extra_docs:
        raise _refuse(f'mv146/freeze.json contains {len(extra_docs)} doc(s) outside Public OOD-01')

    # Verify structural identity of mv145/results.json ONLY (NEVER read any metric/score/weight)
    mv145_res = mtm._load_json(Path(at.mv145_results), 'mv145/results.json')
    if mv145_res.get('row') != 'MV-145' or mv145_res.get('gate') != mv145.GATE:
        raise _refuse('mv145/results.json row/gate mismatch')

    structural_counts = {
        'discovery': dict(base['structural_counts']['discovery']),
        'public_ood': {
            **base['structural_counts']['public_ood'],
            'mv146_perturbed_sections': len(pert_items),
            'mv146_perturbed_docs': len(pert_docs),
            'mv146_slot_buckets': {b: int(slot_counts.get(b, 0)) for b in SLOT_BUCKETS},
        },
    }

    return {
        'role_classes': base['role_classes'],
        'marks': base['marks'],
        'isolation': base['isolation'],
        'structural_counts': structural_counts,
        'alignment': base['alignment'],
        'upstream_sha256': upstream_sha256,
    }


def _step2_commands(out: Path) -> dict[str, str]:
    return {
        'verify_freeze': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-148 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
            'PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze --out {out}'
        ),
        'run': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 15m -n "embed-write MV-148 Step 2 run" -- '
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
        'mv145_features': list(MV145_FEATURE_NAMES),
        'local_coherence_features': list(LOCAL_COHERENCE_FEATURE_NAMES),
        'all_features': list(ALL_FEATURE_NAMES),
        'arms': {k: list(v) for k, v in ARM_FEATURES.items()},
        'topk_ks': list(TOPK_KS),
        'operational_bars': {
            'g05_min_precision': G05_MIN_PRECISION,
            'g05_min_recall': G05_MIN_RECALL,
            'g05_max_ff_per_doc': G05_MAX_FF_PER_DOC,
            'proposer_ready_min_ci_lo': PROPOSER_READY_MIN_CI_LO,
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
    """Execute MV-148 Step 1 blind freeze (pure CPU, ZERO label/prob/vector/metric reads, 1 file only)."""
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
    """Fail-closed verification of MV-148 Step 1 freeze (ZERO label/prob/vector/metric reads)."""
    out = Path(at.out)
    frz_path = out / 'freeze.json'
    if not frz_path.is_file():
        raise _refuse('freeze.json is missing')
    files = sorted(p.name for p in out.iterdir())
    allowed = STEP2_ALLOWED_FILES if allow_step2 else STEP1_FILES
    unexpected = sorted(set(files) - allowed)
    if unexpected:
        raise _refuse(f'unexpected file(s) in {out}: {unexpected}')

    stored = mtm._load_json(frz_path, 'mv148/freeze.json')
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


# --- Exhaustive frozen D-182 verdicts ---------------------------------------------------------------------------

def evaluate_verdicts(
    *,
    disc_pr: tuple[float | None, float | None],
    disc_f20: tuple[float | None, float | None],
    pub_pr: tuple[float | None, float | None],
    pub_f20: tuple[float | None, float | None],
    pub_top2: tuple[float | None, float | None],
    cand_disc_p_r50: float | None,
    cand_disc_r_r50: float | None,
    cand_disc_ff_r50: float | None,
    cand_pub_p_r50: float | None,
    cand_pub_r_r50: float | None,
    cand_pub_ff_r50: float | None,
    cand_pub_top2_lo: float | None,
    cand_disc_f20_lo: float | None,
    cand_pub_f20_lo: float | None,
) -> dict[str, str]:
    """Apply exhaustive pre-registered D-182 verdicts in strict order (fails closed on NaN/None)."""
    def _gt(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) > bar

    def _lt(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) < bar

    def _ge(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) >= bar

    def _le(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) <= bar

    # 1. local_coherence_over_mv145_verdict (fast_local_coherence_logistic - mv145_fast_oof_logistic)
    primary_his = (disc_pr[1], disc_f20[1], pub_pr[1], pub_f20[1], pub_top2[1])
    any_harmed = any(_lt(hi, 0.0) for hi in primary_his)
    all_nonharm = all(_ge(hi, 0.0) for hi in primary_his)
    all_three_improve = _gt(disc_pr[0], 0.0) and _gt(pub_pr[0], 0.0) and _gt(pub_top2[0], 0.0)
    any_three_improve = _gt(disc_pr[0], 0.0) or _gt(pub_pr[0], 0.0) or _gt(pub_top2[0], 0.0)

    if all_three_improve and all_nonharm:
        delta_verdict = 'local_coherence_improves_proposer'
    elif any_three_improve and all_nonharm:
        delta_verdict = 'partial_local_coherence_gain'
    elif any_harmed:
        delta_verdict = 'local_coherence_harms_proposer'
    else:
        delta_verdict = 'no_gain_over_mv145'

    # 2. proposer_operational_bar_verdict (fast_local_coherence_logistic)
    disc_clears = (
        _ge(cand_disc_p_r50, G05_MIN_PRECISION)
        and _ge(cand_disc_r_r50, G05_MIN_RECALL)
        and _le(cand_disc_ff_r50, G05_MAX_FF_PER_DOC)
    )
    pub_clears = (
        _ge(cand_pub_p_r50, G05_MIN_PRECISION)
        and _ge(cand_pub_r_r50, G05_MIN_RECALL)
        and _le(cand_pub_ff_r50, G05_MAX_FF_PER_DOC)
    )
    ready_top2 = _ge(cand_pub_top2_lo, PROPOSER_READY_MIN_CI_LO)
    ready_f20 = _ge(cand_disc_f20_lo, PROPOSER_READY_MIN_CI_LO) and _ge(cand_pub_f20_lo, PROPOSER_READY_MIN_CI_LO)

    if disc_clears and pub_clears:
        bar_verdict = 'fast_clears_g05_bar'
    elif ready_top2 or ready_f20:
        bar_verdict = 'proposer_ready_for_graded_verifier'
    else:
        bar_verdict = 'proposer_still_insufficient'

    return {
        'local_coherence_over_mv145_verdict': delta_verdict,
        'proposer_operational_bar_verdict': bar_verdict,
    }


# --- Step 2 mathematical primitives (tested on synthetic data in Step 1; NEVER run on real data in Step 1) -----

def _slot_bucket_for(insert_slot: int, target_len_before: int) -> str:
    if insert_slot <= 0:
        return 'start'
    if insert_slot >= target_len_before:
        return 'end'
    return 'middle'


def build_discovery_perturbed_sections(
    eligible_sections: list[tuple[tuple[str, str], dict[int, list[dict]]]],
    *,
    seed: int = DISCOVERY_INTRUDER_SEED,
) -> list[dict]:
    """Deterministically construct 1 cross-paragraph relocation with exact insertion slot per Discovery section.

    Removes the planted intruder from ``p_src`` and inserts it at ``insert_slot`` in ``p_dest`` so every
    sentence has well-defined immediate same-paragraph neighbors without leaking the intruder into ``p_src``.
    """
    rng = np.random.default_rng(seed)
    out: list[dict] = []
    for sec_idx, (sec_key, paras) in enumerate(eligible_sections):
        para_ids = sorted(paras)
        p_src = para_ids[int(rng.integers(0, len(para_ids)))]
        src_recs = paras[p_src]
        intr_idx = int(rng.integers(0, len(src_recs)))
        dest_cands = [p_id for p_id in para_ids if p_id != p_src]
        p_dest = dest_cands[int(rng.integers(0, len(dest_cands)))]
        dest_len_before = len(paras[p_dest])
        insert_slot = int(rng.integers(0, dest_len_before + 1))
        slot_bucket = _slot_bucket_for(insert_slot, dest_len_before)

        pert_paras: dict[int, list[dict]] = {}
        moved_rec: dict | None = None
        for p_id in para_ids:
            new_list: list[dict] = []
            for s_pos, rec in enumerate(paras[p_id]):
                if p_id == p_src and s_pos == intr_idx:
                    moved_rec = {**rec, 'is_intruder': 1}
                else:
                    new_list.append({**rec, 'is_intruder': 0})
            pert_paras[p_id] = new_list

        if moved_rec is None:
            raise _refuse(f'failed to locate intruder in Discovery section {sec_key}')
        pert_paras[p_dest].insert(insert_slot, moved_rec)

        # Assign perturbed section reading-order sentence indices (0..N-1)
        d_idx = 0
        for p_id in para_ids:
            for rec in pert_paras[p_id]:
                rec['display_sent_idx'] = d_idx
                d_idx += 1

        out.append({
            'sec_idx': sec_idx,
            'sec_key': sec_key,
            'doc': sec_key[0],
            'p_src': p_src,
            'intr_idx': intr_idx,
            'p_dest': p_dest,
            'insert_slot': insert_slot,
            'slot_bucket': slot_bucket,
            'pert_paras': pert_paras,
        })
    return out


def build_public_perturbed_sections_from_mv146(
    eligible_sections: list[tuple[tuple[str, str], dict[int, list[dict]]]],
    mv146_freeze_path: Path,
    ood_sections_path: Path,
) -> list[dict]:
    """Construct Public OOD-01 perturbed sections using the EXACT relocations and insertion slots in MV-146 freeze.json."""
    mv146_frz = mtm._load_json(mv146_freeze_path, 'mv146/freeze.json')
    if mv146_frz.get('row') != 'MV-146':
        raise _refuse('mv146/freeze.json row mismatch')
    pert_by_key: dict[tuple[str, str], dict] = {}
    for it in mv146_frz.get('main_items') or []:
        if it.get('kind') == 'perturbed':
            pert_by_key[(str(it['doc']), str(it['section']))] = it

    elig_keys = {k for k, _ in eligible_sections}
    if set(pert_by_key.keys()) != elig_keys:
        raise _refuse('MV-146 perturbed section keys do not match Public OOD-01 Part B eligible sections')

    pub_sec_lens, _ = sd._read_structural_sections(ood_sections_path, 'ood01/sections.jsonl')

    out: list[dict] = []
    for sec_idx, (sec_key, paras_elig) in enumerate(eligible_sections):
        m = pert_by_key[sec_key]
        p_src = int(m['orig_p_src'])
        src_local_idx = int(m['src_local_idx'])
        p_dest = int(m['orig_p_dest'])
        insert_slot = int(m['insert_slot'])
        orig_sent_idx = int(m['orig_sent_idx'])
        slot_bucket = str(m['slot_bucket'])

        para_lens = pub_sec_lens[sec_key]
        indexed: list[list[int]] = []
        cursor = 0
        for plen in para_lens:
            indexed.append(list(range(cursor, cursor + plen)))
            cursor += plen

        moved_orig_idx = indexed[p_src].pop(src_local_idx)
        if moved_orig_idx != orig_sent_idx:
            raise _refuse(f'MV-146 orig_sent_idx mismatch on {sec_key}: {moved_orig_idx} != {orig_sent_idx}')
        indexed[p_dest].insert(insert_slot, moved_orig_idx)

        orig_to_display: dict[int, int] = {}
        d_idx = 0
        for p_list in indexed:
            for oi in p_list:
                orig_to_display[oi] = d_idx
                d_idx += 1

        para_ids = sorted(paras_elig)
        pert_paras: dict[int, list[dict]] = {p_id: [] for p_id in para_ids}
        moved_rec: dict | None = None
        for p_id in para_ids:
            for rec in paras_elig[p_id]:
                s_orig = int(rec['sentence'])
                enriched = {
                    **rec,
                    'display_sent_idx': orig_to_display[s_orig],
                    'is_intruder': 1 if (p_id == p_src and s_orig == orig_sent_idx) else 0,
                }
                if p_id == p_src and s_orig == orig_sent_idx:
                    moved_rec = enriched
                else:
                    pert_paras[p_id].append(enriched)

        if moved_rec is None:
            raise _refuse(f'relocated sentence {orig_sent_idx} not found in paras_elig[{p_src}] for {sec_key}')
        pert_paras[p_dest].append(moved_rec)

        # Sort each paragraph's eligible sentences into exact perturbed reading order
        for p_id in para_ids:
            pert_paras[p_id].sort(key=lambda r: int(r['display_sent_idx']))

        out.append({
            'sec_idx': sec_idx,
            'sec_key': sec_key,
            'doc': sec_key[0],
            'p_src': p_src,
            'intr_idx': src_local_idx,
            'p_dest': p_dest,
            'insert_slot': insert_slot,
            'slot_bucket': slot_bucket,
            'pert_paras': pert_paras,
        })
    return out


def extract_section_features(pert_paras: dict[int, list[dict]]) -> dict:
    """Compute all 10 features (5 MV-145 centroid + 5 local-neighbor coherence) blindly on one perturbed section.

    Feature order matches ``ALL_FEATURE_NAMES``:
      0. bge_centered_margin
      1. bge_centered_own_sim
      2. bge_centered_margin_sec_z
      3. d161_margin
      4. d161_own_sim
      5. local_neighbor_sim
      6. local_neighbor_sim_sec_z
      7. local_bridge_drop
      8. local_best_other_neighbor_margin
      9. d161_neighbor_sim
    """
    para_ids = sorted(p_id for p_id, recs in pert_paras.items() if recs)
    if len(para_ids) < 2:
        raise _refuse('perturbed section must contain at least 2 non-empty paragraphs')

    bge_by_p = {
        p_id: [np.asarray(r['vectors']['bge_centered'], dtype=np.float64) for r in pert_paras[p_id]]
        for p_id in para_ids
    }
    d161_by_p = {
        p_id: [np.asarray(r['vectors']['roles_plus_marks'], dtype=np.float64) for r in pert_paras[p_id]]
        for p_id in para_ids
    }
    bge_sums = {p_id: np.sum(bge_by_p[p_id], axis=0) for p_id in para_ids}
    d161_sums = {p_id: np.sum(d161_by_p[p_id], axis=0) for p_id in para_ids}
    para_lens = {p_id: len(pert_paras[p_id]) for p_id in para_ids}

    bge_margin_list: list[float] = []
    bge_own_list: list[float] = []
    d161_margin_list: list[float] = []
    d161_own_list: list[float] = []
    local_sim_list: list[float] = []
    bridge_drop_list: list[float] = []
    best_other_nb_margin_list: list[float] = []
    d161_nb_sim_list: list[float] = []

    ys: list[int] = []
    docs: list[str] = []
    folds: list[int] = []
    sent_indices: list[int] = []

    for p_id in para_ids:
        recs = pert_paras[p_id]
        plen = para_lens[p_id]
        bge_list = bge_by_p[p_id]
        d161_list = d161_by_p[p_id]

        for i, rec in enumerate(recs):
            u_i = bge_list[i]
            v_i = d161_list[i]

            # 1-5: MV-145 centroid features (blind in perturbed section)
            if plen >= 2:
                bge_own = _cosine_sim(u_i, (bge_sums[p_id] - u_i) / float(plen - 1))
                d161_own = _cosine_sim(v_i, (d161_sums[p_id] - v_i) / float(plen - 1))
            else:
                bge_own = 0.0
                d161_own = 0.0

            bge_best_other = max(
                _cosine_sim(u_i, bge_sums[q] / float(para_lens[q]))
                for q in para_ids
                if q != p_id
            )
            d161_best_other = max(
                _cosine_sim(v_i, d161_sums[q] / float(para_lens[q]))
                for q in para_ids
                if q != p_id
            )
            bge_margin = bge_best_other - bge_own
            d161_margin = d161_best_other - d161_own

            # 6-10: Local-neighbor coherence features
            has_left = i > 0
            has_right = i < plen - 1

            if has_left and has_right:
                sim_l = _cosine_sim(u_i, bge_list[i - 1])
                sim_r = _cosine_sim(u_i, bge_list[i + 1])
                local_sim = 0.5 * (sim_l + sim_r)
                bridge_drop = _cosine_sim(bge_list[i - 1], bge_list[i + 1]) - local_sim
                d161_nb_sim = 0.5 * (
                    _cosine_sim(v_i, d161_list[i - 1]) + _cosine_sim(v_i, d161_list[i + 1])
                )
            elif has_left:
                local_sim = _cosine_sim(u_i, bge_list[i - 1])
                bridge_drop = 0.0
                d161_nb_sim = _cosine_sim(v_i, d161_list[i - 1])
            elif has_right:
                local_sim = _cosine_sim(u_i, bge_list[i + 1])
                bridge_drop = 0.0
                d161_nb_sim = _cosine_sim(v_i, d161_list[i + 1])
            else:
                local_sim = 0.0
                bridge_drop = 0.0
                d161_nb_sim = 0.0

            best_other_sent = max(
                _cosine_sim(u_i, u_other)
                for q in para_ids
                if q != p_id
                for u_other in bge_by_p[q]
            )
            best_other_nb_margin = best_other_sent - local_sim

            bge_margin_list.append(bge_margin)
            bge_own_list.append(bge_own)
            d161_margin_list.append(d161_margin)
            d161_own_list.append(d161_own)
            local_sim_list.append(local_sim)
            bridge_drop_list.append(bridge_drop)
            best_other_nb_margin_list.append(best_other_nb_margin)
            d161_nb_sim_list.append(d161_nb_sim)

            ys.append(int(rec['is_intruder']))
            docs.append(str(rec['doc']))
            folds.append(-1 if rec.get('fold') is None else int(rec['fold']))
            sent_indices.append(int(rec['display_sent_idx']))

    bm_arr = np.asarray(bge_margin_list, dtype=np.float64)
    bm_std = float(np.std(bm_arr, ddof=0))
    bm_z = np.zeros_like(bm_arr) if bm_std <= 1e-12 else (bm_arr - float(np.mean(bm_arr))) / bm_std

    ls_arr = np.asarray(local_sim_list, dtype=np.float64)
    ls_std = float(np.std(ls_arr, ddof=0))
    ls_z = np.zeros_like(ls_arr) if ls_std <= 1e-12 else (ls_arr - float(np.mean(ls_arr))) / ls_std

    X = np.column_stack([
        bm_arr,
        np.asarray(bge_own_list, dtype=np.float64),
        bm_z,
        np.asarray(d161_margin_list, dtype=np.float64),
        np.asarray(d161_own_list, dtype=np.float64),
        ls_arr,
        ls_z,
        np.asarray(bridge_drop_list, dtype=np.float64),
        np.asarray(best_other_nb_margin_list, dtype=np.float64),
        np.asarray(d161_nb_sim_list, dtype=np.float64),
    ])
    return {
        'X': X,
        'y': np.asarray(ys, dtype=np.int8),
        'docs': docs,
        'folds': np.asarray(folds, dtype=np.int64),
        'sent_indices': sent_indices,
    }


def _extract_split_features(perturbed_sections: list[dict]) -> dict:
    """Assemble the full 10-feature matrix and metadata across all perturbed sections of a split."""
    Xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    docs: list[str] = []
    folds: list[np.ndarray] = []
    sec_ids: list[int] = []
    sent_indices: list[int] = []
    section_slot_buckets: dict[int, str] = {}

    for sec in perturbed_sections:
        s_idx = int(sec['sec_idx'])
        section_slot_buckets[s_idx] = str(sec['slot_bucket'])
        sf = extract_section_features(sec['pert_paras'])
        n_rows = len(sf['y'])
        Xs.append(sf['X'])
        ys.append(sf['y'])
        docs.extend(sf['docs'])
        folds.append(sf['folds'])
        sec_ids.extend([s_idx] * n_rows)
        sent_indices.extend(sf['sent_indices'])

    return {
        'X': np.vstack(Xs),
        'y': np.concatenate(ys),
        'docs': docs,
        'folds': np.concatenate(folds),
        'sec_ids': sec_ids,
        'sent_indices': sent_indices,
        'section_slot_buckets': section_slot_buckets,
    }


def _section_intruder_ranks(
    scores: np.ndarray,
    y: np.ndarray,
    sec_ids: list[int],
    sent_indices: list[int],
    docs: list[str],
) -> tuple[list[int], list[str], dict[int, int]]:
    """Return per-section (sec_id_list, sec_doc_list, sec_id -> 1-indexed intruder rank).

    Tie-breaking is strictly deterministic: ``(-float(score), int(sentence_index))``.
    """
    by_sec: dict[int, list[tuple[float, int, int, str]]] = {}
    for sc, yv, sid, sidx, doc in zip(scores.tolist(), y.tolist(), sec_ids, sent_indices, docs, strict=True):
        by_sec.setdefault(sid, []).append((float(sc), int(sidx), int(yv), doc))

    ordered_sids = sorted(by_sec)
    sec_docs: list[str] = []
    ranks: dict[int, int] = {}
    for sid in ordered_sids:
        rows = by_sec[sid]
        sec_docs.append(rows[0][3])
        ranked = sorted(rows, key=lambda t: (-t[0], t[1]))
        pos_ranks = [rank for rank, t in enumerate(ranked, 1) if t[2] == 1]
        if len(pos_ranks) != 1:
            raise _refuse(f'section {sid} expected exactly 1 planted positive, found {len(pos_ranks)}')
        ranks[sid] = pos_ranks[0]
    return ordered_sids, sec_docs, ranks


def evaluate_proposer_ceilings(
    scores: np.ndarray,
    y: np.ndarray,
    sec_ids: list[int],
    sent_indices: list[int],
    docs: list[str],
    *,
    all_docs: list[str],
    section_slot_buckets: dict[int, str],
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = PUBLIC_BOOT_SEED,
) -> dict:
    """Compute top1-top4 proposer recall ceilings + whole-document cluster bootstrap CIs + slot_bucket top2."""
    ordered_sids, sec_docs, ranks = _section_intruder_ranks(scores, y, sec_ids, sent_indices, docs)
    sorted_docs = sorted(all_docs)
    n_docs = len(sorted_docs)
    doc_to_idx = {d: i for i, d in enumerate(sorted_docs)}
    sec_doc_idx = np.asarray([doc_to_idx[d] for d in sec_docs], dtype=np.int64)
    n_sec_doc = np.bincount(sec_doc_idx, minlength=n_docs).astype(np.float64)

    hit_doc_by_k: dict[int, np.ndarray] = {}
    figs: dict[str, float | None] = {}
    tot_secs = float(len(ordered_sids))
    for k in TOPK_KS:
        hits_k = np.asarray([1.0 if ranks[sid] <= k else 0.0 for sid in ordered_sids], dtype=np.float64)
        hit_doc_by_k[k] = np.bincount(sec_doc_idx, weights=hits_k, minlength=n_docs)
        figs[f'top{k}_recall_ceiling'] = float(hits_k.sum() / tot_secs) if tot_secs > 0.0 else None

    rng = np.random.default_rng(bootstrap_seed)
    boot_vals: dict[str, list[float]] = {f'top{k}_recall_ceiling': [] for k in TOPK_KS}
    if n_docs > 0 and bootstrap_draws > 0:
        idx_mat = rng.integers(0, n_docs, size=(bootstrap_draws, n_docs))
        for draw_idx in idx_mat:
            w_doc = np.bincount(draw_idx, minlength=n_docs).astype(np.float64)
            denom = float(w_doc @ n_sec_doc)
            if denom <= 0.0:
                continue
            for k in TOPK_KS:
                boot_vals[f'top{k}_recall_ceiling'].append(float((w_doc @ hit_doc_by_k[k]) / denom))

    out = {
        f'top{k}_recall_ceiling': g05._summarize_boot_vals(
            figs[f'top{k}_recall_ceiling'], boot_vals[f'top{k}_recall_ceiling'], n_docs,
        )
        for k in TOPK_KS
    }
    out['topk_hits'] = {
        f'top{k}': int(hit_doc_by_k[k].sum()) for k in TOPK_KS
    }
    out['n_sections'] = len(ordered_sids)

    slot_top2: dict[str, dict] = {}
    for bucket in SLOT_BUCKETS:
        b_sids = [sid for sid in ordered_sids if section_slot_buckets.get(sid) == bucket]
        b_hits = sum(1 for sid in b_sids if ranks[sid] <= 2)
        slot_top2[bucket] = {
            'hits': b_hits,
            'n_sections': len(b_sids),
            'top2_recall_ceiling': (float(b_hits) / float(len(b_sids))) if b_sids else None,
        }
    out['slot_bucket_top2'] = slot_top2
    return out


def paired_deltas_bootstrap(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    y: np.ndarray,
    sec_ids: list[int],
    sent_indices: list[int],
    docs: list[str],
    *,
    all_docs: list[str],
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = DISCOVERY_DELTA_BOOT_SEED,
) -> dict:
    """Paired whole-document cluster bootstrap deltas (arm A - arm B) for operational + top1-top4 proposer metrics."""
    op_deltas = mv145.paired_operational_deltas_bootstrap(
        scores_a, scores_b, y, docs,
        all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
    )

    ordered_sids_a, sec_docs_a, ranks_a = _section_intruder_ranks(scores_a, y, sec_ids, sent_indices, docs)
    ordered_sids_b, _, ranks_b = _section_intruder_ranks(scores_b, y, sec_ids, sent_indices, docs)
    if ordered_sids_a != ordered_sids_b:
        raise _refuse('paired delta section alignment mismatch')

    sorted_docs = sorted(all_docs)
    n_docs = len(sorted_docs)
    doc_to_idx = {d: i for i, d in enumerate(sorted_docs)}
    sec_doc_idx = np.asarray([doc_to_idx[d] for d in sec_docs_a], dtype=np.int64)
    n_sec_doc = np.bincount(sec_doc_idx, minlength=n_docs).astype(np.float64)
    tot_secs = float(len(ordered_sids_a))

    hit_a_doc: dict[int, np.ndarray] = {}
    hit_b_doc: dict[int, np.ndarray] = {}
    figs: dict[str, float | None] = {}
    for k in TOPK_KS:
        ha = np.asarray([1.0 if ranks_a[sid] <= k else 0.0 for sid in ordered_sids_a], dtype=np.float64)
        hb = np.asarray([1.0 if ranks_b[sid] <= k else 0.0 for sid in ordered_sids_a], dtype=np.float64)
        hit_a_doc[k] = np.bincount(sec_doc_idx, weights=ha, minlength=n_docs)
        hit_b_doc[k] = np.bincount(sec_doc_idx, weights=hb, minlength=n_docs)
        figs[f'top{k}_recall_ceiling'] = float((ha.sum() - hb.sum()) / tot_secs) if tot_secs > 0.0 else None

    # Use identical document draws (same seed) so operational and proposer paired deltas share exact doc weights
    rng = np.random.default_rng(bootstrap_seed)
    boot_vals: dict[str, list[float]] = {f'top{k}_recall_ceiling': [] for k in TOPK_KS}
    if n_docs > 0 and bootstrap_draws > 0:
        idx_mat = rng.integers(0, n_docs, size=(bootstrap_draws, n_docs))
        for draw_idx in idx_mat:
            w_doc = np.bincount(draw_idx, minlength=n_docs).astype(np.float64)
            denom = float(w_doc @ n_sec_doc)
            if denom <= 0.0:
                continue
            for k in TOPK_KS:
                boot_vals[f'top{k}_recall_ceiling'].append(
                    float(((w_doc @ hit_a_doc[k]) - (w_doc @ hit_b_doc[k])) / denom)
                )

    out = dict(op_deltas)
    for k in TOPK_KS:
        key = f'top{k}_recall_ceiling'
        out[key] = g05._summarize_boot_vals(figs[key], boot_vals[key], n_docs)
    return out


def _feature_indices(feat_names: tuple[str, ...]) -> list[int]:
    return [ALL_FEATURE_NAMES.index(name) for name in feat_names]


def run(at: At = PRODUCTION, *, bootstrap_draws: int = BOOTSTRAP_DRAWS) -> dict:
    """Execute MV-148 Step 2 (pure CPU; ONLY after Step 1 D-034 audit & merge)."""
    out = Path(at.out)
    res_path = out / 'results.json'
    if res_path.exists():
        raise _refuse('results.json already exists')

    vf = verify_freeze(at, allow_step2=True)
    disc_recs, pub_recs = _load_all_records(mv145._to_mv144_at(_to_mv145_at(at)))

    disc_elig, disc_elig_keys = _build_aligned_eligible(disc_recs)
    pub_elig, pub_elig_keys = _build_aligned_eligible(pub_recs)
    disc_docs = sorted({r['doc'] for r in disc_recs})
    pub_docs = sorted({r['doc'] for r in pub_recs})
    doc_fold = {r['doc']: r['fold'] for r in disc_recs}

    # Build perturbed sections with exact deterministic insertion slots
    disc_pert = build_discovery_perturbed_sections(disc_elig, seed=DISCOVERY_INTRUDER_SEED)
    pub_pert = build_public_perturbed_sections_from_mv146(
        pub_elig, Path(at.mv146_freeze), Path(at.ood_dir) / 'sections.jsonl',
    )

    disc_data = _extract_split_features(disc_pert)
    pub_data = _extract_split_features(pub_pert)

    X_disc = disc_data['X']
    y_disc = disc_data['y']
    docs_disc = disc_data['docs']
    folds_disc = disc_data['folds']
    sec_ids_disc = disc_data['sec_ids']
    sent_idx_disc = disc_data['sent_indices']

    X_pub = pub_data['X']
    y_pub = pub_data['y']
    docs_pub = pub_data['docs']
    sec_ids_pub = pub_data['sec_ids']
    sent_idx_pub = pub_data['sent_indices']

    disc_scores_map: dict[str, np.ndarray] = {}
    pub_scores_map: dict[str, np.ndarray] = {}
    disc_arm_res: dict[str, dict] = {}
    pub_arm_res: dict[str, dict] = {}
    disc_fits: dict[str, dict[str, dict]] = {}
    pub_frozen_fits: dict[str, dict] = {}
    standardized_weights: dict[str, dict[str, float]] = {}

    for arm_name, feat_names in ARM_FEATURES.items():
        cols = _feature_indices(feat_names)
        X_d_arm = X_disc[:, cols]
        X_p_arm = X_pub[:, cols]

        oof_scores = np.zeros(len(y_disc), dtype=np.float64)
        oof_f50 = np.zeros(len(y_disc), dtype=np.int8)
        oof_f1 = np.zeros(len(y_disc), dtype=np.int8)
        arm_fold_fits: dict[str, dict] = {}
        arm_th: dict[str, dict[str, float]] = {'tau_r50_by_fold': {}, 'tau_1ff_by_fold': {}}

        for k in range(N_FOLDS):
            tr = folds_disc != k
            va = folds_disc == k
            n_tr_docs = sum(1 for d in disc_docs if doc_fold[d] != k)
            fit_k = mv145._fit_fast_logistic_on_train(X_d_arm[tr], y_disc[tr], folds_disc[tr], n_tr_docs)
            arm_fold_fits[str(k)] = fit_k
            arm_th['tau_r50_by_fold'][str(k)] = fit_k['tau_r50']
            arm_th['tau_1ff_by_fold'][str(k)] = fit_k['tau_1ff']
            if np.any(va):
                va_sc = mv145._predict_fast_logistic(fit_k, X_d_arm[va])
                oof_scores[va] = va_sc
                oof_f50[va] = (va_sc >= fit_k['tau_r50']).astype(np.int8)
                oof_f1[va] = (va_sc >= fit_k['tau_1ff']).astype(np.int8)

        disc_fits[arm_name] = arm_fold_fits
        disc_scores_map[arm_name] = oof_scores
        disc_op = mv145._evaluate_operational_arm_with_flags(
            oof_scores, y_disc, docs_disc, oof_f50, oof_f1,
            all_docs=disc_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=DISCOVERY_BOOT_SEED,
            calibrated_thresholds=arm_th,
        )
        disc_prop = evaluate_proposer_ceilings(
            oof_scores, y_disc, sec_ids_disc, sent_idx_disc, docs_disc,
            all_docs=disc_docs, section_slot_buckets=disc_data['section_slot_buckets'],
            bootstrap_draws=bootstrap_draws, bootstrap_seed=DISCOVERY_BOOT_SEED,
        )
        disc_arm_res[arm_name] = {**disc_op, **disc_prop}

        # Refit on all 24 Discovery docs for frozen transfer to Public OOD-01
        fit_full = mv145._fit_fast_logistic_on_train(X_d_arm, y_disc, folds_disc, len(disc_docs))
        pub_frozen_fits[arm_name] = fit_full
        standardized_weights[arm_name] = {
            fname: float(w_val) for fname, w_val in zip(feat_names, fit_full['w'], strict=True)
        }
        pub_sc = mv145._predict_fast_logistic(fit_full, X_p_arm)
        pub_f50 = (pub_sc >= fit_full['tau_r50']).astype(np.int8)
        pub_f1 = (pub_sc >= fit_full['tau_1ff']).astype(np.int8)
        pub_scores_map[arm_name] = pub_sc
        pub_op = mv145._evaluate_operational_arm_with_flags(
            pub_sc, y_pub, docs_pub, pub_f50, pub_f1,
            all_docs=pub_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=PUBLIC_BOOT_SEED,
            calibrated_thresholds={'tau_r50_frozen': fit_full['tau_r50'], 'tau_1ff_frozen': fit_full['tau_1ff']},
        )
        pub_prop = evaluate_proposer_ceilings(
            pub_sc, y_pub, sec_ids_pub, sent_idx_pub, docs_pub,
            all_docs=pub_docs, section_slot_buckets=pub_data['section_slot_buckets'],
            bootstrap_draws=bootstrap_draws, bootstrap_seed=PUBLIC_BOOT_SEED,
        )
        pub_arm_res[arm_name] = {**pub_op, **pub_prop}

    delta_pairs = (
        ('fast_local_coherence_logistic_minus_mv145_fast_oof_logistic',
         'fast_local_coherence_logistic', 'mv145_fast_oof_logistic'),
        ('local_coherence_only_logistic_minus_mv145_fast_oof_logistic',
         'local_coherence_only_logistic', 'mv145_fast_oof_logistic'),
        ('fast_local_coherence_logistic_minus_local_coherence_only_logistic',
         'fast_local_coherence_logistic', 'local_coherence_only_logistic'),
    )
    disc_deltas = {
        name: paired_deltas_bootstrap(
            disc_scores_map[a], disc_scores_map[b], y_disc, sec_ids_disc, sent_idx_disc, docs_disc,
            all_docs=disc_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=DISCOVERY_DELTA_BOOT_SEED,
        )
        for name, a, b in delta_pairs
    }
    pub_deltas = {
        name: paired_deltas_bootstrap(
            pub_scores_map[a], pub_scores_map[b], y_pub, sec_ids_pub, sent_idx_pub, docs_pub,
            all_docs=pub_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=PUBLIC_DELTA_BOOT_SEED,
        )
        for name, a, b in delta_pairs
    }

    prim_key = 'fast_local_coherence_logistic_minus_mv145_fast_oof_logistic'
    cand = 'fast_local_coherence_logistic'
    verdicts = evaluate_verdicts(
        disc_pr=(disc_deltas[prim_key]['pr_auc']['ci_lo'], disc_deltas[prim_key]['pr_auc']['ci_hi']),
        disc_f20=(
            disc_deltas[prim_key]['funnel_recall_at_20pct']['ci_lo'],
            disc_deltas[prim_key]['funnel_recall_at_20pct']['ci_hi'],
        ),
        pub_pr=(pub_deltas[prim_key]['pr_auc']['ci_lo'], pub_deltas[prim_key]['pr_auc']['ci_hi']),
        pub_f20=(
            pub_deltas[prim_key]['funnel_recall_at_20pct']['ci_lo'],
            pub_deltas[prim_key]['funnel_recall_at_20pct']['ci_hi'],
        ),
        pub_top2=(
            pub_deltas[prim_key]['top2_recall_ceiling']['ci_lo'],
            pub_deltas[prim_key]['top2_recall_ceiling']['ci_hi'],
        ),
        cand_disc_p_r50=disc_arm_res[cand]['precision_at_r50']['figure'],
        cand_disc_r_r50=disc_arm_res[cand]['recall_at_r50']['figure'],
        cand_disc_ff_r50=disc_arm_res[cand]['ff_per_doc_at_r50']['figure'],
        cand_pub_p_r50=pub_arm_res[cand]['precision_at_r50']['figure'],
        cand_pub_r_r50=pub_arm_res[cand]['recall_at_r50']['figure'],
        cand_pub_ff_r50=pub_arm_res[cand]['ff_per_doc_at_r50']['figure'],
        cand_pub_top2_lo=pub_arm_res[cand]['top2_recall_ceiling']['ci_lo'],
        cand_disc_f20_lo=disc_arm_res[cand]['funnel_recall_at_20pct']['ci_lo'],
        cand_pub_f20_lo=pub_arm_res[cand]['funnel_recall_at_20pct']['ci_lo'],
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
        'mv145_features': list(MV145_FEATURE_NAMES),
        'local_coherence_features': list(LOCAL_COHERENCE_FEATURE_NAMES),
        'all_features': list(ALL_FEATURE_NAMES),
        'seeds': _seeds_dict(),
        'role_classes': list(ROLE_CLASSES),
        'marks': list(MARKS),
        'isolation': vf['isolation'],
        'structural_counts': vf['structural_counts'],
        'alignment': vf['alignment'],
        'cloud_spend_usd': 0.0,
        'standardized_full_discovery_weights': standardized_weights,
        'splits': {
            'discovery_cv': {
                'counts': {
                    'docs': len(disc_docs),
                    'eligible_sections': len(disc_elig),
                    'eligible_paragraphs': sum(len(p) for _, p in disc_elig),
                    'eligible_sentences': len(disc_elig_keys),
                    'n_positives': int(np.sum(y_disc == 1)),
                    'n_negatives': int(np.sum(y_disc == 0)),
                },
                'fits': disc_fits,
                'arms': disc_arm_res,
                'paired_deltas': disc_deltas,
            },
            'public_ood': {
                'counts': {
                    'docs': len(pub_docs),
                    'eligible_sections': len(pub_elig),
                    'eligible_paragraphs': sum(len(p) for _, p in pub_elig),
                    'eligible_sentences': len(pub_elig_keys),
                    'n_positives': int(np.sum(y_pub == 1)),
                    'n_negatives': int(np.sum(y_pub == 0)),
                },
                'frozen_transfer_fits': pub_frozen_fits,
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
        description=(
            'MV-148 (D-182): Stage-1 fast-layer local-neighbor coherence + paragraph-centroid '
            'cross-paragraph misplacement flagging and two-layer proposer ceiling.'
        ),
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
