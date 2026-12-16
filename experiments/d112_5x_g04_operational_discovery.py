"""MV-90: D-112 5x MV-84 Full 10-Head G-04.2/G-04.4/LY-03/LY-07 Operational Discovery.

Evaluates D-023-audited ``MV-84`` (``5x`` ``ModernBERT-large``, 6,037 zero-overlap eval sents /
24 non-MV-33 discovery docs / 5 verbatim folds across ALL 10 active heads: ``role`` + 9 binary
``marks``) and paired ``MV-84`` (``5x``) minus audited ``MV-76`` (``3x`` ``ModernBERT-large``)
on the exact aligned 3,633-sent (24-doc) ``mv75_3x_subset``:
  1. Block 1 (``G-04.2`` / ``LY-07`` Visibility Audit on full ``5x`` ``MV-84``): overall ``role``
     error rate (``1 - acc``), per-role fast-vs-slow disagreement (true-class ``1 - recall_r``
     and predicted-class ``1 - precision_r`` for all 8 substantive roles + ``other``/outside),
     and all 9 binary marks at default ``0.50`` and nested-CV OOF ``t_oof`` (35-point grid
     ``0.050..0.900`` step ``0.025`` maximizing binary kappa strictly on ``fold != k``), mapped
     explicitly to ``G-04``/``LY-07`` visibility bands (``<= 0.10`` ``show_provisional``,
     ``(0.10, 0.30]`` ``cautious``, ``> 0.30`` ``hide_provisional``).
  2. Block 2 (``G-04.4`` / ``LY-03`` Full 10-Head OOF Calibration & Selective Triage + Paired
     ``5x`` vs ``3x``): safeguarded 1D convex Newton-bisection scalar OOF temperature scaling
     (``u = log(T) in [-3, 3]``, ``|g| <= 1e-12``, fit strictly on ``fold != k``) for multiclass
     ``role`` AND each binary ``mark`` (``logit(clip(p, 1e-12, 1-1e-12)) / T_k``), raw vs scaled
     10-bin ``ECE``, ``NLL``, ``Brier``, ``error_auroc``, ``error_pr_auc``, tie-aware ``AURC`` /
     ``AURC_oracle`` / ``E-AURC``, risk-coverage curve (``cov in {0.50..1.00}``), OOF
     ``g04_10pct_policy`` (``<= 0.10`` training accepted error), plus paired ``MV-84 (5x) - MV-76 (3x)``
     on aligned ``mv75_3x_subset`` (using each model's own leakage-free ``fold != k`` OOF ``T_k``
     and ``tau_k``).
  3. Block 3 (``K=1`` Single-Seed vs ``K=3`` Ensemble Live-Editor Trade-Off on full ``5x``
     ``MV-84``): per-seed (``s in {0, 1, 2}``) and equal-weight 3-seed mean ``k1_mean`` minus
     ``K=3`` ensemble paired comparisons across ``role`` and all 9 marks.

Strictly LLM-built/provisional (D-110, D-112, D-115, D-034, D-039) — NOT a ``G-04`` pass, NOT
MV-46's final operator-edited scheme, carries zero expert/operator judgment, and decides nothing
for MV-33, MV-43, MV-44, or MV-46. Pure CPU, $0.00 USD cloud spend, 0 GPU fits, 0 LLM requests.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash the 15 pinned
upstream files as raw bytes and verify structural metadata/index/fold/alignment integrity. They
NEVER inspect or summarize any real-data role/mark labels or prediction probabilities, and NEVER
call ``numpy.load``. Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv90-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-04 passes::

    python -m experiments.d112_5x_g04_operational_discovery freeze --out /work/embed-write/output/moves/mv90-r313
    python -m experiments.d112_5x_g04_operational_discovery verify-freeze --out /work/embed-write/output/moves/mv90-r313
    python -m experiments.d112_5x_g04_operational_discovery run --out /work/embed-write/output/moves/mv90-r313

Memory: O(N) on 6,037 + 3,633 probability rows (<10 MB RAM).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from experiments import d112_confidence_triage_discovery as ct
from experiments import d112_mark_threshold_calibration as d112cal
from experiments import d112_pooled_3x_rehearsal as d112p3
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-90'
GATE = 'd112_5x_g04_operational_discovery'
DECISION = 'D-112'
VERSION = 'd112-5x-g04-operational-discovery-v1'

MV84_DIR = Path('/work/embed-write/output/moves/mv84-r313')
MV76_DIR = Path('/work/embed-write/output/moves/mv76-r313')
MV75_DIR = Path('/work/embed-write/output/moves/mv75-r313')
MV33_DIR = Path('/work/embed-write/output/moves/mv33-r313')
OUT = Path('/work/embed-write/output/moves/mv90-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

STEP1_FILES = ('freeze.json',)

NUM_ROLES = 9
NUM_SEEDS = 3
N_FOLDS = 5
ECE_BINS = 10
LOG_CLIP_EPS = 1e-12
TEMP_U_BOUNDS = (-3.0, 3.0)
TEMP_GRAD_TOL = 1e-12
TEMP_MAX_ITER = 100
PROB_SUM_ATOL = 1e-5
G04_TARGET_ERR = 0.10
VISIBILITY_SHOW_BAR = 0.10
VISIBILITY_CAUTIOUS_BAR = 0.30

MARKS: tuple[str, ...] = (
    'hedged',
    'boosted',
    'cites_source',
    'quantified',
    'evaluative',
    'comparative_or_contrastive',
    'scope_or_limitation',
    'causal_or_explanatory',
    'signposting_or_metadiscourse',
)
RARE_MARKS: tuple[str, ...] = ('boosted', 'scope_or_limitation')
PASSING_MARKS: tuple[str, ...] = (
    'hedged',
    'cites_source',
    'quantified',
    'evaluative',
    'comparative_or_contrastive',
    'causal_or_explanatory',
    'signposting_or_metadiscourse',
)
MV75_3X_SLICES: tuple[str, ...] = ('mv64', 'mv67', 'mv73')

COVERAGE_GRID: tuple[float, ...] = (0.50, 0.60, 0.70, 0.80, 0.90, 1.00)
THRESHOLD_GRID: list[float] = list(d112cal.THRESHOLD_GRID)

BOOTSTRAP_DRAWS = 2000
FULL_BOOT_SEED = 90100
PAIRED_3X_BOOT_SEED = 90200
K1_VS_K3_BOOT_SEED = 90300

# 15 pinned upstream input files hashed as raw bytes in Step 1 (zero label/prediction reads).
MV84_SHA256 = {
    'freeze.json': '28d9d59b19f6987b372cce2fe111abd7d99f946e8f7dce05a5bce3eef02ff67c',
    'plan.json': 'b50c85d0c1b207072b69b0e0f165de5b975ec9f5a7c2ad03dad25b0a9195a20a',
    'config.json': '27c0e3a97f0ab38743c525c48288234ffe20c02991283811de14f12e7bc73527',
    'predictions.npz': '8e46967b07c0579a0cb784d96580d5031198f071f71908078f6e5619b3689fd8',
    'predictions.json': '4c32597c8e73f946a4712ad0cdf04e9057c67b3a8a9cd8a8fa6541f7360b8bb0',
    'results.json': 'd6f15ca7243609b2fe78e782c1ecb14591ee3bcf2621d842b5339fbb870fbe45',
    'table_compat.jsonl': 'cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566',
    'slice_map.json': '534d4e87f8ecae44b907ad638a024e0c3be8b9b8fbdddf2aa6a8c437a5bd1ef3',
}
MV76_SHA256 = {
    'freeze.json': 'd39bc83b9d2e273236e5c92a7b20831ce20634f8dc2d9571b5278cee78dce627',
    'plan.json': '7ac7db1a79c4856e681458c1e331647a56370ff0418eea3257d3323bececc137',
    'predictions.npz': '953889f4c55d26aa885d51e3705255dc43614243cffb85fb08ee630d82478414',
    'predictions.json': '1af56881d298503a837d00c1db35e3e8c69a7d441687a4e0657797d66ec45b46',
    'results.json': 'e9c11ef3a8d2e51ca051ba12cb900711e2a6e2dc4e65a650229671feeafaa767',
    'table_compat.jsonl': '3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512',
}
MV75_SHA256 = {
    'table_compat.jsonl': '3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512',
}
DEFAULT_EXPECTED_SHA256 = {
    'mv84': MV84_SHA256,
    'mv76': MV76_SHA256,
    'mv75': MV75_SHA256,
}

DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 5x MV-84 full 10-head G-04.2/G-04.4/LY-03/LY-07 '
    'operational disagreement, calibration, selective-triage, and K=1 vs K=3 live-latency '
    'discovery on D-023-audited MV-84 (5x ModernBERT-large, 6,037 sents / 24 docs, PR #1549) '
    'and paired MV-76 (3x ModernBERT-large, 3,633 sents / 24 docs, PR #1517; D-110, D-112, '
    'D-115, D-034, D-039). NOT a G-04 pass and NOT MV-46 final operator-edited scheme; carries '
    'zero expert/operator judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)
STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-90 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
}
VERDICT_RULES = {
    'scaling_triage_verdict': {
        'target': 'Paired MV-84 (5x) - MV-76 (3x) on aligned mv75_3x_subset role max_prob',
        '5x_improves_triage_over_3x': 'delta_g04_10pct_coverage_ci_lo > 0.0 and delta_aurc_ci_hi < 0.0',
        '5x_hurts_triage_vs_3x': 'delta_g04_10pct_coverage_ci_hi < 0.0 or delta_aurc_ci_lo > 0.0',
        '5x_triage_comparable_or_mixed': 'otherwise',
    },
    'visibility_band_verdict': {
        'target': 'Full 5x MV-84 role + 7 passing marks overall 1 - acc at 0.50',
        'all_passing_heads_within_g04_bounds': 'role_err <= 0.30 and all(m_err <= 0.10 for m in 7 passing marks)',
        'some_passing_heads_need_triage': 'role_err <= 0.30 and all(m_err <= 0.30 for m in 7 passing marks)',
        'head_exceeds_g04_hide_bar': 'otherwise',
    },
    'mark_calibration_verdict': {
        'target': 'Full 5x MV-84 7 passing marks OOF delta_nll = scaled - raw',
        'temp_scaling_improves_passing_marks': (
            '>= 5 of 7 passing marks have delta_nll_ci_hi < 0.0 and 0 have delta_nll_ci_lo > 0.0'
        ),
        'temp_scaling_hurts_passing_marks': 'any of 7 passing marks has delta_nll_ci_lo > 0.0',
        'temp_scaling_neutral_or_mixed_on_marks': 'otherwise',
    },
    'single_seed_viability_verdict': {
        'target': 'Full 5x MV-84 paired k1_mean - k3',
        'single_seed_viable_for_live_budget': (
            'delta_role_kappa_ci_lo >= -0.02 and delta_g04_10pct_coverage_ci_lo >= -0.05 '
            'and all(m_delta_kappa_ci_lo >= -0.02 for m in 7 passing marks)'
        ),
        'ensemble_required_for_quality': (
            'delta_role_kappa_ci_hi < -0.02 or delta_g04_10pct_coverage_ci_hi < -0.05'
        ),
        'single_seed_tradeoff_uncertain': 'otherwise',
    },
}

# Re-export core primitives from audited MV-89 so tests and callers have one clean namespace.
fit_scalar_temperature = ct.fit_scalar_temperature
fit_temperature_oof = ct.fit_temperature_oof
apply_temperature = ct.apply_temperature
apply_fold_temperatures = ct.apply_fold_temperatures
calibration_metrics = ct.calibration_metrics
roc_auc_score = ct.roc_auc_score
average_precision_score = ct.average_precision_score
error_detection_metrics = ct.error_detection_metrics
multiclass_kappa = ct.multiclass_kappa
aurc_and_eaurc = ct.aurc_and_eaurc
_fit_g04_10pct_tau = ct._fit_g04_10pct_tau
_fit_oof_triage_cutoffs = ct._fit_oof_triage_cutoffs
_apply_fold_cutoffs = ct._apply_fold_cutoffs
_make_doc_bootstrap_weights = ct._make_doc_bootstrap_weights
_summarize_boot = ct._summarize_boot
_harmonic_table = ct._harmonic_table
_is_finite_num = ct._is_finite_num


# --- Helpers ------------------------------------------------------------------------------------------------------

def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(ct.__file__).name: mtm._sha256_file(ct.__file__),
        Path(d112cal.__file__).name: mtm._sha256_file(d112cal.__file__),
        Path(d112p3.__file__).name: mtm._sha256_file(d112p3.__file__),
        Path(mtm.__file__).name: mtm._sha256_file(mtm.__file__),
    }


def _extract_marks(plan_doc: dict, label: str) -> list[str]:
    marks = plan_doc.get('marks')
    if not isinstance(marks, list) or list(marks) != list(MARKS):
        raise SystemExit(f'refused: {label}/plan.json marks must equal exact 9-mark D-112 vocabulary')
    return list(marks)


def _read_structural_table_only(path: Path, label: str) -> dict:
    """Read ONLY structural (doc, section, sentence, fold) keys from table_compat.jsonl (ZERO labels)."""
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f'refused: {label} is missing')

    key_to_fold: dict[tuple[str, str, int], int] = {}
    fold_of_doc: dict[str, int] = {}
    sections_seen: set[tuple[str, str]] = set()
    fold_docs: dict[int, set[str]] = {f: set() for f in range(N_FOLDS)}
    fold_sents: dict[int, int] = {f: 0 for f in range(N_FOLDS)}
    n_rows = 0

    with p.open('r', encoding='utf-8') as fh:
        for i, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            obj = json.loads(raw, object_pairs_hook=mtm._once(f'{label} line {i}'))
            doc = mtm._req(obj, 'doc', mtm._is_str, f'{label} line {i}')
            sec = mtm._req(obj, 'section', mtm._is_str, f'{label} line {i}')
            sent = mtm._req(obj, 'sentence', lambda x: mtm._is_int(x) and x >= 0, f'{label} line {i}')
            fold = mtm._req(obj, 'fold', lambda x: mtm._is_int(x) and 0 <= x < N_FOLDS, f'{label} line {i}')
            row_key = (doc, sec, sent)
            if row_key in key_to_fold:
                raise SystemExit(f'refused: {label} line {i} duplicate sentence key')
            key_to_fold[row_key] = fold
            if doc in fold_of_doc and fold_of_doc[doc] != fold:
                raise SystemExit(f'refused: {label} line {i} inconsistent fold for document')
            fold_of_doc[doc] = fold
            sections_seen.add((doc, sec))
            fold_docs[fold].add(doc)
            fold_sents[fold] += 1
            n_rows += 1

    if n_rows == 0:
        raise SystemExit(f'refused: {label} is empty')

    counts = {
        'docs': len(fold_of_doc),
        'sections': len(sections_seen),
        'sentences': n_rows,
        'fold_counts': {
            str(f): {'documents': len(fold_docs[f]), 'sentences': fold_sents[f]}
            for f in range(N_FOLDS)
        },
    }
    return {
        'key_to_fold': key_to_fold,
        'fold_of_doc': fold_of_doc,
        'counts': counts,
    }


# --- Step 1: verify_inputs, freeze & verify_freeze (ZERO label reads, ZERO np.load) ------------------------------

def verify_inputs(
    mv84_dir: Path = MV84_DIR,
    mv76_dir: Path = MV76_DIR,
    mv75_dir: Path = MV75_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Verify all 15 pinned upstream files, exact 3x subset alignment, fold parity, and vocab ONLY."""
    mv84_dir = Path(mv84_dir)
    mv76_dir = Path(mv76_dir)
    mv75_dir = Path(mv75_dir)

    exp = expected_sha256 or {}
    upstream_sha256 = {
        'mv84': ct._verify_file_hashes(mv84_dir, tuple(MV84_SHA256), exp.get('mv84'), 'mv84'),
        'mv76': ct._verify_file_hashes(mv76_dir, tuple(MV76_SHA256), exp.get('mv76'), 'mv76'),
        'mv75': ct._verify_file_hashes(mv75_dir, tuple(MV75_SHA256), exp.get('mv75'), 'mv75'),
    }

    if upstream_sha256['mv76']['table_compat.jsonl'] != upstream_sha256['mv75']['table_compat.jsonl']:
        raise SystemExit('refused: mv76/table_compat.jsonl and mv75/table_compat.jsonl sha256 mismatch')

    p84 = mtm._load_json(mv84_dir / 'plan.json', 'mv84/plan.json')
    p76 = mtm._load_json(mv76_dir / 'plan.json', 'mv76/plan.json')
    pred84 = mtm._load_json(mv84_dir / 'predictions.json', 'mv84/predictions.json')
    pred76 = mtm._load_json(mv76_dir / 'predictions.json', 'mv76/predictions.json')
    sm84 = mtm._load_json(mv84_dir / 'slice_map.json', 'mv84/slice_map.json')

    roles84 = ct._extract_role_classes(p84, 'mv84')
    roles76 = ct._extract_role_classes(p76, 'mv76')
    if roles84 != roles76:
        raise SystemExit('refused: mv84 and mv76 role classes differ')

    marks84 = _extract_marks(p84, 'mv84')
    marks76 = _extract_marks(p76, 'mv76')
    if marks84 != marks76:
        raise SystemExit('refused: mv84 and mv76 marks differ')

    if p84.get('folds') != N_FOLDS or p76.get('folds') != N_FOLDS:
        raise SystemExit(f'refused: mv84/mv76 plan.json must have folds == {N_FOLDS}')
    if (p84.get('files_sha256') or {}).get('table') != upstream_sha256['mv84']['table_compat.jsonl']:
        raise SystemExit('refused: mv84/plan.json table sha256 mismatch')
    if (p76.get('files_sha256') or {}).get('table') != upstream_sha256['mv76']['table_compat.jsonl']:
        raise SystemExit('refused: mv76/plan.json table sha256 mismatch')

    for lbl, pred_meta, p_sha, npz_sha in (
        ('mv84', pred84, upstream_sha256['mv84']['plan.json'], upstream_sha256['mv84']['predictions.npz']),
        ('mv76', pred76, upstream_sha256['mv76']['plan.json'], upstream_sha256['mv76']['predictions.npz']),
    ):
        if pred_meta.get('complete') is not True or pred_meta.get('short') or pred_meta.get('nonfinite'):
            raise SystemExit(f'refused: {lbl}/predictions.json is incomplete or has short/nonfinite entries')
        if pred_meta.get('plan_sha256') != p_sha:
            raise SystemExit(f'refused: {lbl}/predictions.json plan_sha256 mismatch')
        if pred_meta.get('predictions_sha256') != npz_sha:
            raise SystemExit(f'refused: {lbl}/predictions.json predictions_sha256 mismatch')

    tbl84 = _read_structural_table_only(mv84_dir / 'table_compat.jsonl', 'mv84/table_compat.jsonl')
    tbl76 = _read_structural_table_only(mv76_dir / 'table_compat.jsonl', 'mv76/table_compat.jsonl')

    # Verify exact (doc, sec, sent) key join & fold equality between mv84 and mv76
    aligned_docs: set[str] = set()
    for key, f76 in tbl76['key_to_fold'].items():
        if key not in tbl84['key_to_fold']:
            raise SystemExit('refused: mv76 sentence key absent from mv84/table_compat.jsonl')
        if tbl84['key_to_fold'][key] != f76:
            raise SystemExit('refused: fold mismatch between mv84 and mv76 on aligned sentence')
        aligned_docs.add(key[0])

    # Verify slice_map.json mv75_3x slices match mv76 exact key set
    entries = sm84.get('entries')
    if not isinstance(entries, dict) or not entries:
        raise SystemExit('refused: mv84/slice_map.json missing entries')
    sm_3x_keys: set[tuple[str, str, int]] = set()
    sm_all_keys: set[tuple[str, str, int]] = set()
    for k_str, src in entries.items():
        parts = k_str.split('\t')
        if len(parts) != 3:
            raise SystemExit('refused: mv84/slice_map.json malformed key')
        key = (parts[0], parts[1], int(parts[2]))
        sm_all_keys.add(key)
        if src in MV75_3X_SLICES:
            sm_3x_keys.add(key)
    if sm_all_keys != set(tbl84['key_to_fold']):
        raise SystemExit('refused: mv84/slice_map.json key set does not match mv84/table_compat.jsonl')
    if sm_3x_keys != set(tbl76['key_to_fold']):
        raise SystemExit('refused: mv84/slice_map.json mv75_3x keys do not match mv76/table_compat.jsonl')

    mv33_docs_checked = 0
    mv33_docs_overlap = 0
    if mv33_dir is not None and Path(mv33_dir).is_dir():
        mv33_docs = d112p3._collect_mv33_docs(mv33_dir)
        mv33_docs_checked = len(mv33_docs)
        mv33_docs_overlap = len((set(tbl84['fold_of_doc']) | set(tbl76['fold_of_doc'])) & mv33_docs)
        if mv33_docs_overlap != 0:
            raise SystemExit(f'refused: MV-84/MV-76 overlaps {mv33_docs_overlap} MV-33 document(s)')

    structural_counts = {
        'mv84_full_5x': tbl84['counts'],
        'mv76_3x_subset': tbl76['counts'],
        'alignment': {
            'aligned_sentences': len(tbl76['key_to_fold']),
            'aligned_docs': len(aligned_docs),
            'mv33_docs_overlap': mv33_docs_overlap,
            'mv33_docs_checked': mv33_docs_checked,
            'document_fold_leakage': 0,
            'fold_consistency_verified': True,
            'slice_map_3x_parity_verified': True,
        },
    }
    return {
        'upstream_sha256': upstream_sha256,
        'role_classes': roles84,
        'marks': marks84,
        'structural_counts': structural_counts,
    }


def _step2_commands(out: Path, record_path: Path | None) -> dict[str, str]:
    rec_flag = ''
    if record_path is not None:
        rp = Path(record_path)
        try:
            rp_display = rp.resolve().relative_to(mtm.REPO)
        except ValueError:
            rp_display = rp
        rec_flag = f' --record {rp_display}'
    return {
        'verify_freeze': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-90 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_5x_g04_operational_discovery verify-freeze --out {out}{rec_flag}'
        ),
        'run': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-90 Step 2 run" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_5x_g04_operational_discovery run --out {out}{rec_flag}'
        ),
    }


def _seeds_dict() -> dict[str, int]:
    return {
        'full_boot': FULL_BOOT_SEED,
        'paired_3x_boot': PAIRED_3X_BOOT_SEED,
        'k1_vs_k3_boot': K1_VS_K3_BOOT_SEED,
    }


def freeze(
    mv84_dir: Path = MV84_DIR,
    mv76_dir: Path = MV76_DIR,
    mv75_dir: Path = MV75_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Execute MV-90 Step 1 freeze (pure CPU, ZERO label reads, ZERO np.load, strictly 1 private file)."""
    out = Path(out)
    resolved_out = out.resolve()
    if resolved_out.is_relative_to(mtm.REPO) and not resolved_out.is_relative_to(mtm.REPO / 'output'):
        raise SystemExit('refused: output folder must lie outside tracked repository files (use output/...)')
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: freeze.json already exists')

    verified = verify_inputs(
        mv84_dir=mv84_dir,
        mv76_dir=mv76_dir,
        mv75_dir=mv75_dir,
        mv33_dir=mv33_dir,
        expected_sha256=expected_sha256,
    )

    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    code_sha = _code_hashes()
    seeds = _seeds_dict()
    step2_cmds = _step2_commands(out, record_path)

    freeze_obj = {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'version': VERSION,
        'provisional_rehearsal': True,
        'not_g04_pass': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'step2_run': False,
        'predictions_npz_loaded': False,
        'labels_inspected': False,
        'fits_run': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'coverage_grid': list(COVERAGE_GRID),
        'threshold_grid': list(THRESHOLD_GRID),
        'g04_target_err': G04_TARGET_ERR,
        'visibility_bars': {
            'show_provisional_max': VISIBILITY_SHOW_BAR,
            'cautious_max': VISIBILITY_CAUTIOUS_BAR,
        },
        'ece_bins': ECE_BINS,
        'log_clip_eps': LOG_CLIP_EPS,
        'temp_u_bounds': list(TEMP_U_BOUNDS),
        'temp_grad_tol': TEMP_GRAD_TOL,
        'bootstrap_draws': BOOTSTRAP_DRAWS,
        'seeds': seeds,
        'role_classes': verified['role_classes'],
        'marks': verified['marks'],
        'passing_marks': list(PASSING_MARKS),
        'rare_marks': list(RARE_MARKS),
        'structural_counts': verified['structural_counts'],
        'upstream_sha256': verified['upstream_sha256'],
        'code_sha256': code_sha,
        'verdict_rules': VERDICT_RULES,
        'step2_preconditions': STEP2_PRECONDITIONS,
        'step2_commands': step2_cmds,
    }
    frz_path = out / 'freeze.json'
    mtm._atomic_json(frz_path, freeze_obj)
    frz_sha = mtm._sha256_file(frz_path)

    record_sha = None
    if record_path is not None:
        record_path = Path(record_path)
        record_path.parent.mkdir(parents=True, exist_ok=True)
        record_obj = {
            'gate': GATE,
            'row': ROW,
            'decision': DECISION,
            'version': VERSION,
            'provisional_rehearsal': True,
            'not_g04_pass': True,
            'not_mv46_final_scheme': True,
            'status': (
                'Step 1 review-gated D-034 freeze (D-110, D-112, D-115, D-039). Strictly LLM-built '
                'provisional D-112 5x MV-84 full 10-head G-04.2/G-04.4/LY-03/LY-07 operational '
                'disagreement, calibration, selective-triage, and K=1 vs K=3 discovery on audited '
                'MV-84 (6,037 sents / 24 docs) and paired MV-76 (3,633 sents / 24 docs). Strict '
                'Step-1 blindness: zero real-data label/prediction reads, zero np.load calls, '
                'zero fits, zero LLM requests, $0.00 USD. NOT a G-04 pass, NOT MV-46 final scheme, '
                'decides nothing for MV-33, MV-43, MV-44, or MV-46.'
            ),
            'disclaimer': DISCLAIMER,
            'step2_run': False,
            'predictions_npz_loaded': False,
            'labels_inspected': False,
            'fits_run': 0,
            'requests_sent': 0,
            'cloud_spend_usd': 0.0,
            'coverage_grid': list(COVERAGE_GRID),
            'threshold_grid': list(THRESHOLD_GRID),
            'g04_target_err': G04_TARGET_ERR,
            'visibility_bars': {
                'show_provisional_max': VISIBILITY_SHOW_BAR,
                'cautious_max': VISIBILITY_CAUTIOUS_BAR,
            },
            'ece_bins': ECE_BINS,
            'log_clip_eps': LOG_CLIP_EPS,
            'temp_u_bounds': list(TEMP_U_BOUNDS),
            'temp_grad_tol': TEMP_GRAD_TOL,
            'bootstrap_draws': BOOTSTRAP_DRAWS,
            'seeds': seeds,
            'role_classes': verified['role_classes'],
            'marks': verified['marks'],
            'passing_marks': list(PASSING_MARKS),
            'rare_marks': list(RARE_MARKS),
            'structural_counts': verified['structural_counts'],
            'verdict_rules': VERDICT_RULES,
            'step2_preconditions': STEP2_PRECONDITIONS,
            'upstream_sha256': verified['upstream_sha256'],
            'freeze_sha256': frz_sha,
            'code_sha256': code_sha,
            'step2_commands': step2_cmds,
        }
        mtm._atomic_json(record_path, record_obj)
        record_sha = mtm._sha256_file(record_path)

    return {
        'row': ROW,
        'gate': GATE,
        'out': str(out),
        'files': sorted(p.name for p in out.iterdir()),
        'freeze_sha256': frz_sha,
        'record_sha256': record_sha,
        'code_sha256': code_sha,
        'step2_run': False,
        'predictions_npz_loaded': False,
        'labels_inspected': False,
        'cloud_spend_usd': 0.0,
        'role_classes': verified['role_classes'],
        'marks': verified['marks'],
        'structural_counts': verified['structural_counts'],
    }


def verify_freeze(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv76_dir: Path = MV76_DIR,
    mv75_dir: Path = MV75_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-90 Step 1 freeze (ZERO label reads, ZERO np.load)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv90/freeze.json')
    if frz.get('row') != ROW or frz.get('gate') != GATE:
        raise SystemExit('refused: freeze.json row/gate mismatch')
    if frz.get('step2_run') is not False:
        raise SystemExit('refused: Step 1 freeze.json must record step2_run=false')
    if frz.get('predictions_npz_loaded') is not False or frz.get('labels_inspected') is not False:
        raise SystemExit('refused: Step 1 freeze.json must record predictions_npz_loaded=false and labels_inspected=false')
    if frz.get('cloud_spend_usd') != 0.0:
        raise SystemExit('refused: Step 1 freeze.json cloud_spend_usd must be 0.0')

    present = sorted(p.name for p in out.iterdir())
    if not allow_step2_outputs and present != sorted(STEP1_FILES):
        raise SystemExit(f'refused: Step 1 out dir must contain strictly {list(STEP1_FILES)}, found {present}')
    if 'freeze.json' not in present:
        raise SystemExit('refused: missing required Step 1 file freeze.json')

    cur_code = _code_hashes()
    if frz.get('code_sha256') != cur_code:
        raise SystemExit('refused: code has changed since freeze.json')

    pinned_upstream = frz.get('upstream_sha256')
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != {'mv84', 'mv76', 'mv75'}:
        raise SystemExit('refused: freeze.json missing upstream_sha256')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv84_dir=mv84_dir,
        mv76_dir=mv76_dir,
        mv75_dir=mv75_dir,
        mv33_dir=mv33_dir,
        expected_sha256=check_expected,
    )
    if pinned_upstream != verified['upstream_sha256']:
        raise SystemExit('refused: upstream_sha256 in freeze.json does not match disk')
    if frz.get('role_classes') != verified['role_classes']:
        raise SystemExit('refused: role_classes in freeze.json does not match disk')
    if frz.get('marks') != verified['marks']:
        raise SystemExit('refused: marks in freeze.json does not match disk')
    if frz.get('structural_counts') != verified['structural_counts']:
        raise SystemExit('refused: structural_counts in freeze.json does not match disk')

    frz_sha = mtm._sha256_file(frz_path)
    record_sha = None
    if record_path is not None:
        rec = mtm._load_json(Path(record_path), 'preregistration record')
        if rec.get('freeze_sha256') != frz_sha:
            raise SystemExit('refused: preregistration record freeze_sha256 mismatch')
        if rec.get('code_sha256') != cur_code:
            raise SystemExit('refused: preregistration record code_sha256 mismatch')
        if rec.get('upstream_sha256') != pinned_upstream:
            raise SystemExit('refused: preregistration record upstream_sha256 mismatch')
        if rec.get('role_classes') != verified['role_classes']:
            raise SystemExit('refused: preregistration record role_classes mismatch')
        if rec.get('marks') != verified['marks']:
            raise SystemExit('refused: preregistration record marks mismatch')
        if rec.get('structural_counts') != verified['structural_counts']:
            raise SystemExit('refused: preregistration record structural_counts mismatch')
        record_sha = mtm._sha256_file(Path(record_path))

    return {
        'ok': True,
        'row': ROW,
        'gate': GATE,
        'step2_run': False,
        'predictions_npz_loaded': False,
        'labels_inspected': False,
        'freeze_sha256': frz_sha,
        'record_sha256': record_sha,
        'files': present,
        'role_classes': verified['role_classes'],
        'marks': verified['marks'],
        'structural_counts': verified['structural_counts'],
        'freeze': frz,
    }


# --- Step 2 mathematical primitives (pure stdlib + numpy; tested on synthetic data in Step 1) --------------------

def visibility_band(err_rate: float | None) -> str:
    """Map fast-vs-slow disagreement rate to G-04 / LY-07 visibility band."""
    if not _is_finite_num(err_rate):
        return 'undefined'
    val = float(err_rate)
    if val <= VISIBILITY_SHOW_BAR:
        return 'show_provisional'
    if val <= VISIBILITY_CAUTIOUS_BAR:
        return 'cautious'
    return 'hide_provisional'


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid with zero RuntimeWarnings."""
    arr = np.asarray(z, dtype=np.float64)
    out = np.empty_like(arr, dtype=np.float64)
    pos = arr >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    ez = np.exp(arr[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _binary_temp_grad_and_hess(u: float, z_raw: np.ndarray, y_true: np.ndarray) -> tuple[float, float]:
    """First and second derivatives of mean binary NLL(u) with respect to u = log(T)."""
    inv_t = math.exp(-u)
    z = z_raw * inv_t
    q = _sigmoid(z)
    grad = float(np.mean((y_true - q) * z))
    hess = float(np.mean(q * (1.0 - q) * (z * z))) - grad
    return grad, hess


def fit_binary_scalar_temperature(
    p_yes: np.ndarray,
    y_true: np.ndarray,
    *,
    eps: float = LOG_CLIP_EPS,
    u_bounds: tuple[float, float] = TEMP_U_BOUNDS,
    grad_tol: float = TEMP_GRAD_TOL,
    max_iter: int = TEMP_MAX_ITER,
) -> tuple[float, float]:
    """Fit scalar temperature T = exp(u) minimizing binary NLL on logit(clip(p, eps, 1-eps)) / T."""
    p_arr = np.clip(np.asarray(p_yes, dtype=np.float64), eps, 1.0 - eps)
    y_arr = np.asarray(y_true, dtype=np.float64)
    if p_arr.ndim != 1 or len(p_arr) == 0 or len(p_arr) != len(y_arr):
        raise ValueError('p_yes and y_true must be 1D, non-empty, and aligned')

    z_raw = np.log(p_arr / (1.0 - p_arr))
    u_lo, u_hi = float(u_bounds[0]), float(u_bounds[1])
    g_lo, _ = _binary_temp_grad_and_hess(u_lo, z_raw, y_arr)
    if g_lo >= 0.0:
        return math.exp(u_lo), g_lo
    g_hi, _ = _binary_temp_grad_and_hess(u_hi, z_raw, y_arr)
    if g_hi <= 0.0:
        return math.exp(u_hi), g_hi

    lo, hi = u_lo, u_hi
    u = 0.0 if (lo < 0.0 < hi) else 0.5 * (lo + hi)
    g = 0.0
    for _ in range(max_iter):
        g, h = _binary_temp_grad_and_hess(u, z_raw, y_arr)
        if abs(g) <= grad_tol:
            return math.exp(u), g
        if g < 0.0:
            lo = u
        else:
            hi = u
        if hi - lo <= 1e-14:
            u = 0.5 * (lo + hi)
            g, _ = _binary_temp_grad_and_hess(u, z_raw, y_arr)
            return math.exp(u), g
        if h > 1e-15:
            u_new = u - g / h
            if not (lo < u_new < hi):
                u_new = 0.5 * (lo + hi)
        else:
            u_new = 0.5 * (lo + hi)
        u = u_new
    g, _ = _binary_temp_grad_and_hess(u, z_raw, y_arr)
    return math.exp(u), g


def apply_binary_temperature(p_yes: np.ndarray, temperature: float, *, eps: float = LOG_CLIP_EPS) -> np.ndarray:
    """Apply scalar temperature T > 0 via sigmoid(logit(clip(p_yes, eps, 1-eps)) / T)."""
    if not (_is_finite_num(temperature) and float(temperature) > 0.0):
        raise ValueError(f'temperature must be finite and > 0, got {temperature!r}')
    p_clip = np.clip(np.asarray(p_yes, dtype=np.float64), eps, 1.0 - eps)
    z_raw = np.log(p_clip / (1.0 - p_clip))
    return _sigmoid(z_raw / float(temperature))


def fit_binary_temperature_oof(
    p_yes: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    *,
    n_folds: int = N_FOLDS,
    eps: float = LOG_CLIP_EPS,
    u_bounds: tuple[float, float] = TEMP_U_BOUNDS,
    grad_tol: float = TEMP_GRAD_TOL,
) -> dict:
    """Fit binary scalar temperature T_k strictly on fold != k and apply out-of-fold to fold k."""
    p_arr = np.asarray(p_yes, dtype=np.float64)
    y_arr = np.asarray(y_true, dtype=np.int8)
    f_arr = np.asarray(folds, dtype=np.int64)
    if not (len(p_arr) == len(y_arr) == len(f_arr)):
        raise ValueError('p_yes, y_true, and folds must have identical length')

    p_oof = np.empty_like(p_arr, dtype=np.float64)
    fold_temps: list[float] = []
    fold_grads: list[float] = []
    for k in range(n_folds):
        tr = f_arr != k
        te = f_arr == k
        t_k, g_k = fit_binary_scalar_temperature(
            p_arr[tr], y_arr[tr], eps=eps, u_bounds=u_bounds, grad_tol=grad_tol,
        )
        fold_temps.append(float(t_k))
        fold_grads.append(float(abs(g_k)))
        if np.any(te):
            p_oof[te] = apply_binary_temperature(p_arr[te], t_k, eps=eps)
    return {
        'fold_temperatures': fold_temps,
        'fold_grad_norms': fold_grads,
        'p_oof_scaled': p_oof,
    }


def apply_binary_fold_temperatures(
    p_yes: np.ndarray,
    folds: np.ndarray,
    fold_temperatures: list[float],
    *,
    eps: float = LOG_CLIP_EPS,
) -> np.ndarray:
    """Apply pre-fit per-fold binary temperatures T_k strictly to rows with fold == k."""
    p_arr = np.asarray(p_yes, dtype=np.float64)
    f_arr = np.asarray(folds, dtype=np.int64)
    out = np.empty_like(p_arr, dtype=np.float64)
    for k, t_k in enumerate(fold_temperatures):
        mask = f_arr == k
        if np.any(mask):
            out[mask] = apply_binary_temperature(p_arr[mask], float(t_k), eps=eps)
    return out


def binary_calibration_metrics(
    p_yes: np.ndarray,
    y_true: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    n_bins: int = ECE_BINS,
    eps: float = LOG_CLIP_EPS,
) -> dict[str, float]:
    """Compute weighted binary 10-bin ECE, binary NLL (nats), and binary Brier score."""
    p = np.asarray(p_yes, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    n = len(y)
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w_tot = float(np.sum(w))
    if n == 0 or w_tot <= 0.0:
        return {'ece': float('nan'), 'nll': float('nan'), 'brier': float('nan')}

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b < n_bins - 1:
            mask = (p >= lo) & (p < hi)
        else:
            mask = (p >= lo) & (p <= hi)
        w_b = float(np.sum(w[mask]))
        if w_b > 0.0:
            y_b = float(np.sum(w[mask] * y[mask])) / w_b
            p_b = float(np.sum(w[mask] * p[mask])) / w_b
            ece += (w_b / w_tot) * abs(y_b - p_b)

    p_clip = np.clip(p, eps, 1.0 - eps)
    nll = float(np.sum(w * (-(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip))))) / w_tot
    brier = float(np.sum(w * ((p - y) ** 2))) / w_tot
    return {'ece': float(ece), 'nll': float(nll), 'brier': float(brier)}


def per_role_visibility_metrics(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    role_classes: list[str],
    *,
    weights: np.ndarray | None = None,
) -> dict[str, dict]:
    """Compute per-role true-class recall error (1 - recall) and predicted-class precision error (1 - prec)."""
    yp = np.asarray(y_pred, dtype=np.int64)
    yt = np.asarray(y_true, dtype=np.int64)
    w = np.ones(len(yt), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    out: dict[str, dict] = {}
    for c, name in enumerate(role_classes):
        m_true = yt == c
        m_pred = yp == c
        w_true = float(np.sum(w[m_true]))
        w_pred = float(np.sum(w[m_pred]))
        w_tp = float(np.sum(w[m_true & m_pred]))
        recall = (w_tp / w_true) if w_true > 0.0 else float('nan')
        precision = (w_tp / w_pred) if w_pred > 0.0 else float('nan')
        recall_err = (1.0 - recall) if math.isfinite(recall) else float('nan')
        precision_err = (1.0 - precision) if math.isfinite(precision) else float('nan')
        f1 = (2.0 * w_tp / (w_true + w_pred)) if (w_true + w_pred) > 0.0 else float('nan')
        out[name] = {
            'n_true': int(np.sum(m_true)),
            'n_pred': int(np.sum(m_pred)),
            'tp': int(np.sum(m_true & m_pred)),
            'recall': float(recall),
            'recall_err': float(recall_err),
            'recall_err_band': visibility_band(recall_err),
            'precision': float(precision),
            'precision_err': float(precision_err),
            'precision_err_band': visibility_band(precision_err),
            'f1': float(f1),
        }
    return out


def _binary_point_metrics(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    *,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Weighted binary error, accuracy, positive F1, 1-F1, TPR, TNR, balanced error, and kappa."""
    p = np.asarray(y_pred, dtype=np.int8)
    t = np.asarray(y_true, dtype=np.int8)
    w = np.ones(len(t), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w_tot = float(np.sum(w))
    if w_tot <= 0.0:
        return {
            'overall_err': float('nan'),
            'overall_acc': float('nan'),
            'f1': float('nan'),
            'pos_f1_err': float('nan'),
            'tpr': float('nan'),
            'tnr': float('nan'),
            'balanced_err': float('nan'),
            'kappa': float('nan'),
        }
    tp = float(np.sum(w[(p == 1) & (t == 1)]))
    fp = float(np.sum(w[(p == 1) & (t == 0)]))
    fn = float(np.sum(w[(p == 0) & (t == 1)]))
    tn = float(np.sum(w[(p == 0) & (t == 0)]))
    acc = (tp + tn) / w_tot
    err = 1.0 - acc
    f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0.0 else float('nan')
    pos_f1_err = (1.0 - f1) if math.isfinite(f1) else float('nan')
    tpr = (tp / (tp + fn)) if (tp + fn) > 0.0 else float('nan')
    tnr = (tn / (tn + fp)) if (tn + fp) > 0.0 else float('nan')
    bal_err = (1.0 - 0.5 * (tpr + tnr)) if (math.isfinite(tpr) and math.isfinite(tnr)) else float('nan')
    kap = d112cal.binary_kappa(p, t, w)
    return {
        'overall_err': float(err),
        'overall_acc': float(acc),
        'f1': float(f1),
        'pos_f1_err': float(pos_f1_err),
        'tpr': float(tpr),
        'tnr': float(tnr),
        'balanced_err': float(bal_err),
        'kappa': float(kap),
    }


def evaluate_binary_mark_visibility(
    p_yes: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    *,
    n_folds: int = N_FOLDS,
    grid: list[float] | tuple[float, ...] = THRESHOLD_GRID,
) -> dict:
    """Evaluate one binary mark at default 0.50 and nested-CV OOF t_oof with visibility bands."""
    probs = np.asarray(p_yes, dtype=np.float64)
    truth = np.asarray(y_true, dtype=np.int8)
    f_arr = np.asarray(folds, dtype=np.int64)
    pred_050 = (probs >= 0.50).astype(np.int8)
    fold_t, pred_oof = d112cal.nested_cv_calibrate(probs, truth, f_arr, n_folds=n_folds, grid=grid)

    m0 = _binary_point_metrics(pred_050, truth)
    mo = _binary_point_metrics(pred_oof, truth)
    return {
        'n_agreed': int(len(truth)),
        'n_pos_true': int(np.sum(truth == 1)),
        'at_050': {
            **m0,
            'n_pos_pred': int(np.sum(pred_050 == 1)),
            'visibility_band': visibility_band(m0['overall_err']),
        },
        'at_t_oof': {
            **mo,
            'n_pos_pred': int(np.sum(pred_oof == 1)),
            'fold_thresholds': [float(t) for t in fold_t],
            'visibility_band': visibility_band(mo['overall_err']),
        },
    }


def evaluate_verdicts(
    *,
    delta_g04_10pct_coverage_ci_lo: float | None,
    delta_g04_10pct_coverage_ci_hi: float | None,
    delta_aurc_ci_lo: float | None,
    delta_aurc_ci_hi: float | None,
    role_err: float | None,
    passing_mark_errs: dict[str, float | None],
    passing_mark_delta_nll_cis: dict[str, tuple[float | None, float | None]],
    k1_delta_role_kappa_ci_lo: float | None,
    k1_delta_role_kappa_ci_hi: float | None,
    k1_delta_g04_10pct_cov_ci_lo: float | None,
    k1_delta_g04_10pct_cov_ci_hi: float | None,
    k1_passing_mark_delta_kappa_ci_lo: dict[str, float | None],
) -> dict[str, str]:
    """Apply all 4 exhaustive pre-registered MV-90 verdicts."""
    def _gt(v: float | None, bar: float) -> bool:
        return _is_finite_num(v) and float(v) > bar

    def _ge(v: float | None, bar: float) -> bool:
        return _is_finite_num(v) and float(v) >= bar

    def _lt(v: float | None, bar: float) -> bool:
        return _is_finite_num(v) and float(v) < bar

    def _le(v: float | None, bar: float) -> bool:
        return _is_finite_num(v) and float(v) <= bar

    # 1. scaling_triage_verdict
    if _gt(delta_g04_10pct_coverage_ci_lo, 0.0) and _lt(delta_aurc_ci_hi, 0.0):
        scaling_v = '5x_improves_triage_over_3x'
    elif _lt(delta_g04_10pct_coverage_ci_hi, 0.0) or _gt(delta_aurc_ci_lo, 0.0):
        scaling_v = '5x_hurts_triage_vs_3x'
    else:
        scaling_v = '5x_triage_comparable_or_mixed'

    # 2. visibility_band_verdict
    if _le(role_err, 0.30) and all(_le(passing_mark_errs.get(m), 0.10) for m in PASSING_MARKS):
        vis_v = 'all_passing_heads_within_g04_bounds'
    elif _le(role_err, 0.30) and all(_le(passing_mark_errs.get(m), 0.30) for m in PASSING_MARKS):
        vis_v = 'some_passing_heads_need_triage'
    else:
        vis_v = 'head_exceeds_g04_hide_bar'

    # 3. mark_calibration_verdict
    n_improve = sum(1 for m in PASSING_MARKS if _lt(passing_mark_delta_nll_cis.get(m, (None, None))[1], 0.0))
    n_hurt = sum(1 for m in PASSING_MARKS if _gt(passing_mark_delta_nll_cis.get(m, (None, None))[0], 0.0))
    if n_hurt > 0:
        mark_cal_v = 'temp_scaling_hurts_passing_marks'
    elif n_improve >= 5:
        mark_cal_v = 'temp_scaling_improves_passing_marks'
    else:
        mark_cal_v = 'temp_scaling_neutral_or_mixed_on_marks'

    # 4. single_seed_viability_verdict
    if (
        _ge(k1_delta_role_kappa_ci_lo, -0.02)
        and _ge(k1_delta_g04_10pct_cov_ci_lo, -0.05)
        and all(_ge(k1_passing_mark_delta_kappa_ci_lo.get(m), -0.02) for m in PASSING_MARKS)
    ):
        k1_v = 'single_seed_viable_for_live_budget'
    elif _lt(k1_delta_role_kappa_ci_hi, -0.02) or _lt(k1_delta_g04_10pct_cov_ci_hi, -0.05):
        k1_v = 'ensemble_required_for_quality'
    else:
        k1_v = 'single_seed_tradeoff_uncertain'

    return {
        'scaling_triage_verdict': scaling_v,
        'visibility_band_verdict': vis_v,
        'mark_calibration_verdict': mark_cal_v,
        'single_seed_viability_verdict': k1_v,
    }


# --- Step 2 data loaders & runner (NEVER called in Step 1) --------------------------------------------------------

def _load_full_records(
    run_dir: Path,
    *,
    role_classes: list[str],
    marks: list[str],
    label: str,
) -> tuple[list[dict], list[int], dict[str, list[str]]]:
    """Load all eval sentence records (agreed role + 9 marks) and global npz eval indices."""
    run_dir = Path(run_dir)
    plan_doc = mtm._load_json(run_dir / 'plan.json', f'{label}/plan.json')
    expected_sec_sha = (plan_doc.get('files_sha256') or {}).get('sections')
    sec_path = run_dir / 'sections_compat.jsonl'
    if not sec_path.is_file():
        sec_cfg = (plan_doc.get('files') or {}).get('sections')
        if sec_cfg:
            sec_path = Path(sec_cfg)
    if not sec_path.is_file():
        raise SystemExit(f'refused: {label}/sections_compat.jsonl is missing')
    if expected_sec_sha is not None and mtm._sha256_file(sec_path) != expected_sec_sha:
        raise SystemExit(f'refused: {label}/sections_compat.jsonl sha256 mismatch vs plan.json')

    sec_para_lens, sec_order = ct._read_structural_sections(sec_path, f'{label}/sections_compat.jsonl')
    sec_starts: dict[tuple[str, str], int] = {}
    cursor = 0
    for key in sec_order:
        sec_starts[key] = cursor
        cursor += sum(sec_para_lens[key])

    heads_cfg = plan_doc.get('heads') or {}
    head_classes: dict[str, list[str]] = {'role': list(role_classes)}
    for m in marks:
        mc = (heads_cfg.get(m) or {}).get('classes')
        head_classes[m] = list(mc) if isinstance(mc, list) and len(mc) == 2 else ['no', 'yes']

    r2i = {r: i for i, r in enumerate(role_classes)}
    records: list[dict] = []
    eval_indices: list[int] = []
    with (run_dir / 'table_compat.jsonl').open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            obj = json.loads(raw)
            doc = obj['doc']
            sec = obj['section']
            sent = int(obj['sentence'])
            fold = int(obj['fold'])
            is_eval = (obj.get('use', 'main') == 'main' and obj.get('counts', True) is True)

            rc = obj.get('role') or {}
            agreed_r = rc.get('A') if (is_eval and rc.get('A') is not None and rc.get('A') == rc.get('B')) else None
            y_role = r2i[agreed_r] if agreed_r in r2i else None

            marks_obj = obj.get('marks') or {}
            y_marks: dict[str, int | None] = {}
            for m in marks:
                mc = marks_obj.get(m) or {}
                if is_eval and mc.get('A') in ('yes', 'no') and mc.get('A') == mc.get('B'):
                    y_marks[m] = 1 if mc['A'] == 'yes' else 0
                else:
                    y_marks[m] = None

            records.append({
                'key': (doc, sec, sent),
                'doc': doc,
                'section': sec,
                'sentence': sent,
                'fold': fold,
                'y_role': y_role,
                'y_marks': y_marks,
            })
            eval_indices.append(sec_starts[(doc, sec)] + sent)

    return records, eval_indices, head_classes


def _load_all_head_probs(
    npz_path: Path,
    *,
    marks: list[str],
    head_classes: dict[str, list[str]],
    eval_indices: list[int],
    label: str,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Load shared__role (3, N, 9) and shared__<mark> p_yes (3, N) for all 9 marks."""
    expected_rows = len(eval_indices)
    with np.load(npz_path) as npz:
        if 'shared__role' not in npz:
            raise SystemExit(f'refused: {label} missing shared__role')
        role_arr = np.asarray(npz['shared__role'], dtype=np.float64)
        if role_arr.ndim != 3 or role_arr.shape[0] != NUM_SEEDS or role_arr.shape[2] != NUM_ROLES:
            raise SystemExit(f'refused: {label} shared__role unexpected shape {role_arr.shape}')
        if role_arr.shape[1] != expected_rows:
            role_arr = role_arr[:, eval_indices, :]
        role_probs = ct._validate_seed_probs(role_arr, num_seeds=NUM_SEEDS, num_classes=NUM_ROLES)

        mark_p_yes: dict[str, np.ndarray] = {}
        for m in marks:
            k = f'shared__{m}'
            if k not in npz:
                raise SystemExit(f'refused: {label} missing {k}')
            m_arr = np.asarray(npz[k], dtype=np.float64)
            if m_arr.ndim != 3 or m_arr.shape[0] != NUM_SEEDS or m_arr.shape[2] != 2:
                raise SystemExit(f'refused: {label} {k} unexpected shape {m_arr.shape}')
            if m_arr.shape[1] != expected_rows:
                m_arr = m_arr[:, eval_indices, :]
            m_valid = ct._validate_seed_probs(m_arr, num_seeds=NUM_SEEDS, num_classes=2)
            yes_idx = head_classes[m].index('yes')
            mark_p_yes[m] = np.asarray(m_valid[:, :, yes_idx], dtype=np.float64)

    return role_probs, mark_p_yes


def _eval_role_block(
    p_bar: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    fold_temperatures: list[float],
    fold_grad_norms: list[float],
    cutoffs: dict[str, list[float]],
    boot_w: np.ndarray,
    n_docs: int,
    harmonic: np.ndarray,
) -> tuple[dict, dict]:
    """Evaluate role calibration, error detection, and selective triage on one probability matrix."""
    y_hat = np.argmax(p_bar, axis=1)
    scores = np.clip(np.max(p_bar, axis=1), 0.0, 1.0)
    errors = (y_hat != y_true).astype(np.int8)
    draws = len(boot_w)

    p_scaled = apply_fold_temperatures(p_bar, folds, fold_temperatures)
    pt_raw = calibration_metrics(p_bar, y_true)
    pt_scl = calibration_metrics(p_scaled, y_true)
    pt_err = float(np.mean(errors))
    pt_kap = float(multiclass_kappa(y_hat, y_true))
    pt_ed = error_detection_metrics(scores, errors)

    cal_keys = ('ece', 'nll', 'brier')
    b_raw = {k: [] for k in cal_keys}
    b_scl = {k: [] for k in cal_keys}
    b_del = {k: [] for k in cal_keys}
    b_err: list[float] = []
    b_kap: list[float] = []
    b_auc: list[float] = []
    b_pr: list[float] = []

    for d in range(draws):
        w = boot_w[d]
        w_tot = float(np.sum(w))
        mr = calibration_metrics(p_bar, y_true, weights=w)
        ms = calibration_metrics(p_scaled, y_true, weights=w)
        for k in cal_keys:
            b_raw[k].append(mr[k])
            b_scl[k].append(ms[k])
            b_del[k].append(ms[k] - mr[k])
        b_err.append(float(np.sum(w * errors)) / w_tot if w_tot > 0 else float('nan'))
        b_kap.append(multiclass_kappa(y_hat, y_true, weights=w))
        ed = error_detection_metrics(scores, errors, weights=w)
        b_auc.append(ed['error_auroc'])
        b_pr.append(ed['error_pr_auc'])

    triage_res, triage_raw = ct.evaluate_selective_triage(
        scores, y_hat, y_true, folds, cutoffs, boot_w, n_docs,
        coverage_grid=COVERAGE_GRID, harmonic=harmonic,
    )

    out = {
        'n_agreed': int(len(y_true)),
        'overall_err': _summarize_boot(pt_err, b_err, n_docs=n_docs),
        'overall_kappa': _summarize_boot(pt_kap, b_kap, n_docs=n_docs),
        'temperature_scaling': {
            'fold_temperatures': [float(t) for t in fold_temperatures],
            'fold_grad_norms': [float(g) for g in fold_grad_norms],
            'raw': {k: _summarize_boot(pt_raw[k], b_raw[k], n_docs=n_docs) for k in cal_keys},
            'oof_temp_scaled': {k: _summarize_boot(pt_scl[k], b_scl[k], n_docs=n_docs) for k in cal_keys},
            'delta': {k: _summarize_boot(pt_scl[k] - pt_raw[k], b_del[k], n_docs=n_docs) for k in cal_keys},
        },
        'error_detection': {
            'error_auroc': _summarize_boot(pt_ed['error_auroc'], b_auc, n_docs=n_docs),
            'error_pr_auc': _summarize_boot(pt_ed['error_pr_auc'], b_pr, n_docs=n_docs),
        },
        'selective_triage': triage_res,
    }
    cache = {
        'kappa': (pt_kap, b_kap),
        'overall_err': (pt_err, b_err),
        'error_auroc': (pt_ed['error_auroc'], b_auc),
        'ece_scaled': (pt_scl['ece'], b_scl['ece']),
        'nll_scaled': (pt_scl['nll'], b_scl['nll']),
        'aurc': (triage_raw['pt_aurc'], triage_raw['boot_aurc']),
        'g04_10pct_coverage': (
            triage_raw['pt_by_key']['g04_10pct_policy']['realized_coverage'],
            triage_raw['boot_by_key']['g04_10pct_policy']['realized_coverage'],
        ),
        'g04_10pct_err': (
            triage_raw['pt_by_key']['g04_10pct_policy']['err_accepted'],
            triage_raw['boot_by_key']['g04_10pct_policy']['err_accepted'],
        ),
        'kappa@0.70': (
            triage_raw['pt_by_key']['0.70']['kappa_accepted'],
            triage_raw['boot_by_key']['0.70']['kappa_accepted'],
        ),
        'err@0.70': (
            triage_raw['pt_by_key']['0.70']['err_accepted'],
            triage_raw['boot_by_key']['0.70']['err_accepted'],
        ),
    }
    return out, cache


def _eval_binary_mark_block(
    p_yes: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    fold_temperatures: list[float],
    fold_grad_norms: list[float],
    g04_taus: list[float],
    boot_w: np.ndarray,
    n_docs: int,
    harmonic: np.ndarray,
) -> tuple[dict, dict]:
    """Evaluate one binary mark's OOF temperature scaling, error detection, AURC, and g04_10pct_policy."""
    y_hat = (p_yes >= 0.50).astype(np.int8)
    scores = np.maximum(p_yes, 1.0 - p_yes)
    errors = (y_hat != y_true).astype(np.int8)
    draws = len(boot_w)

    p_scaled = apply_binary_fold_temperatures(p_yes, folds, fold_temperatures)
    pt_raw = binary_calibration_metrics(p_yes, y_true)
    pt_scl = binary_calibration_metrics(p_scaled, y_true)
    pt_ed = error_detection_metrics(scores, errors)
    pt_aurc = aurc_and_eaurc(scores, errors, harmonic=harmonic)
    pt_bin = _binary_point_metrics(y_hat, y_true)

    acc_mask = _apply_fold_cutoffs(scores, folds, g04_taus)
    pt_g04 = ct._triage_point_metrics(acc_mask, y_hat, y_true, errors, num_classes=2)

    cal_keys = ('ece', 'nll', 'brier')
    b_raw = {k: [] for k in cal_keys}
    b_scl = {k: [] for k in cal_keys}
    b_del = {k: [] for k in cal_keys}
    b_auc: list[float] = []
    b_pr: list[float] = []
    b_aurc: list[float] = []
    b_oracle: list[float] = []
    b_eaurc: list[float] = []
    b_g04_cov: list[float] = []
    b_g04_err: list[float] = []
    b_g04_kap: list[float] = []
    b_err_050: list[float] = []
    b_kap_050: list[float] = []

    for d in range(draws):
        w = boot_w[d]
        mr = binary_calibration_metrics(p_yes, y_true, weights=w)
        ms = binary_calibration_metrics(p_scaled, y_true, weights=w)
        for k in cal_keys:
            b_raw[k].append(mr[k])
            b_scl[k].append(ms[k])
            b_del[k].append(ms[k] - mr[k])
        ed = error_detection_metrics(scores, errors, weights=w)
        b_auc.append(ed['error_auroc'])
        b_pr.append(ed['error_pr_auc'])
        ar = aurc_and_eaurc(scores, errors, weights=w, harmonic=harmonic)
        b_aurc.append(ar['aurc'])
        b_oracle.append(ar['aurc_oracle'])
        b_eaurc.append(ar['e_aurc'])
        gm = ct._triage_point_metrics(acc_mask, y_hat, y_true, errors, weights=w, num_classes=2)
        b_g04_cov.append(gm['realized_coverage'])
        b_g04_err.append(gm['err_accepted'])
        b_g04_kap.append(gm['kappa_accepted'])
        bm = _binary_point_metrics(y_hat, y_true, weights=w)
        b_err_050.append(bm['overall_err'])
        b_kap_050.append(bm['kappa'])

    out = {
        'n_agreed': int(len(y_true)),
        'temperature_scaling': {
            'fold_temperatures': [float(t) for t in fold_temperatures],
            'fold_grad_norms': [float(g) for g in fold_grad_norms],
            'raw': {k: _summarize_boot(pt_raw[k], b_raw[k], n_docs=n_docs) for k in cal_keys},
            'oof_temp_scaled': {k: _summarize_boot(pt_scl[k], b_scl[k], n_docs=n_docs) for k in cal_keys},
            'delta': {k: _summarize_boot(pt_scl[k] - pt_raw[k], b_del[k], n_docs=n_docs) for k in cal_keys},
        },
        'error_detection': {
            'error_auroc': _summarize_boot(pt_ed['error_auroc'], b_auc, n_docs=n_docs),
            'error_pr_auc': _summarize_boot(pt_ed['error_pr_auc'], b_pr, n_docs=n_docs),
        },
        'selective_triage': {
            'aurc': _summarize_boot(pt_aurc['aurc'], b_aurc, n_docs=n_docs),
            'aurc_oracle': _summarize_boot(pt_aurc['aurc_oracle'], b_oracle, n_docs=n_docs),
            'e_aurc': _summarize_boot(pt_aurc['e_aurc'], b_eaurc, n_docs=n_docs),
            'g04_10pct_policy': {
                'fold_taus': [None if not math.isfinite(t) else float(t) for t in g04_taus],
                'fold_taus_str': ['+inf' if (math.isinf(t) and t > 0) else f'{t:.6f}' for t in g04_taus],
                'n_accepted': int(np.sum(acc_mask)),
                'n_total': int(len(acc_mask)),
                'realized_coverage': _summarize_boot(pt_g04['realized_coverage'], b_g04_cov, n_docs=n_docs),
                'err_accepted': _summarize_boot(pt_g04['err_accepted'], b_g04_err, n_docs=n_docs),
                'kappa_accepted': _summarize_boot(pt_g04['kappa_accepted'], b_g04_kap, n_docs=n_docs),
            },
        },
    }
    cache = {
        'ece_scaled': (pt_scl['ece'], b_scl['ece']),
        'nll_scaled': (pt_scl['nll'], b_scl['nll']),
        'err_050': (pt_bin['overall_err'], b_err_050),
        'kappa_050': (pt_bin['kappa'], b_kap_050),
    }
    return out, cache


def _fit_binary_g04_taus(p_yes: np.ndarray, y_true: np.ndarray, folds: np.ndarray) -> list[float]:
    scores = np.maximum(p_yes, 1.0 - p_yes)
    errors = ((p_yes >= 0.50).astype(np.int8) != y_true).astype(np.int8)
    taus: list[float] = []
    for k in range(N_FOLDS):
        tr = folds != k
        taus.append(_fit_g04_10pct_tau(scores[tr], errors[tr], target_err=G04_TARGET_ERR))
    return taus


def _paired_diff_cache(cache_a: dict, cache_b: dict, keys: tuple[str, ...], *, n_docs: int) -> dict:
    out: dict[str, dict] = {}
    for k in keys:
        pt_a, boot_a = cache_a[k]
        pt_b, boot_b = cache_b[k]
        pt_d = (pt_a - pt_b) if (math.isfinite(pt_a) and math.isfinite(pt_b)) else float('nan')
        boot_d = [
            (a - b) if (math.isfinite(a) and math.isfinite(b)) else float('nan')
            for a, b in zip(boot_a, boot_b)
        ]
        out[k] = _summarize_boot(pt_d, boot_d, n_docs=n_docs)
    return out


def _mean_caches(caches: list[dict], keys: tuple[str, ...]) -> dict:
    """Equal-weight mean across K=3 single-seed caches (per bootstrap draw for exact paired CIs)."""
    out: dict[str, tuple[float, list[float]]] = {}
    for k in keys:
        pts = [c[k][0] for c in caches]
        pt_m = float(np.mean(pts)) if all(math.isfinite(v) for v in pts) else float('nan')
        draws = len(caches[0][k][1])
        boot_m: list[float] = []
        for d in range(draws):
            vals = [c[k][1][d] for c in caches]
            boot_m.append(float(np.mean(vals)) if all(math.isfinite(v) for v in vals) else float('nan'))
        out[k] = (pt_m, boot_m)
    return out


def run(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv76_dir: Path = MV76_DIR,
    mv75_dir: Path = MV75_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Execute MV-90 Step 2 (ONLY after Step 1 passes D-034 review & merges to main)."""
    out = Path(out)
    vf = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv76_dir=mv76_dir,
        mv75_dir=mv75_dir,
        mv33_dir=mv33_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    role_classes = vf['role_classes']
    marks = vf['marks']

    rec84, idx84, hc84 = _load_full_records(mv84_dir, role_classes=role_classes, marks=marks, label='mv84')
    rec76, idx76, hc76 = _load_full_records(mv76_dir, role_classes=role_classes, marks=marks, label='mv76')

    role_p84_seeds, mark_p84_seeds = _load_all_head_probs(
        Path(mv84_dir) / 'predictions.npz', marks=marks, head_classes=hc84, eval_indices=idx84, label='mv84/predictions.npz',
    )
    role_p76_seeds, mark_p76_seeds = _load_all_head_probs(
        Path(mv76_dir) / 'predictions.npz', marks=marks, head_classes=hc76, eval_indices=idx76, label='mv76/predictions.npz',
    )

    role_p84_bar = np.mean(role_p84_seeds, axis=0)
    role_p76_bar = np.mean(role_p76_seeds, axis=0)
    mark_p84_bar = {m: np.mean(mark_p84_seeds[m], axis=0) for m in marks}
    mark_p76_bar = {m: np.mean(mark_p76_seeds[m], axis=0) for m in marks}

    # Precompute full 5x doc bootstrap weights & harmonic table
    docs84_all = [r['doc'] for r in rec84]
    boot_full_all, n_docs_full = _make_doc_bootstrap_weights(docs84_all, draws=bootstrap_draws, seed=FULL_BOOT_SEED)
    boot_k1_all, _ = _make_doc_bootstrap_weights(docs84_all, draws=bootstrap_draws, seed=K1_VS_K3_BOOT_SEED)

    # Exact alignment map from mv76 row i -> mv84 row j
    key_to_i84 = {r['key']: i for i, r in enumerate(rec84)}
    aligned_i84: list[int] = []
    for r76 in rec76:
        i84 = key_to_i84[r76['key']]
        if rec84[i84]['fold'] != r76['fold']:
            raise SystemExit('refused: fold mismatch on aligned mv75_3x_subset row')
        aligned_i84.append(i84)
    aligned_i84_arr = np.asarray(aligned_i84, dtype=np.int64)
    docs76_all = [r['doc'] for r in rec76]
    boot_paired_all, n_docs_paired = _make_doc_bootstrap_weights(
        docs76_all, draws=bootstrap_draws, seed=PAIRED_3X_BOOT_SEED,
    )

    max_w = max(
        int(np.max(np.sum(boot_full_all, axis=1))) if bootstrap_draws > 0 else len(rec84),
        int(np.max(np.sum(boot_k1_all, axis=1))) if bootstrap_draws > 0 else len(rec84),
        int(np.max(np.sum(boot_paired_all, axis=1))) if bootstrap_draws > 0 else len(rec76),
        len(rec84),
    )
    h_tab = _harmonic_table(max_w)

    # --- Block 1: G-04.2 / LY-07 Visibility Audit on Full 5x MV-84 ------------------------------------------------
    role_ag84_mask = np.array([r['y_role'] is not None for r in rec84], dtype=bool)
    role_y84 = np.array([r['y_role'] for r in rec84 if r['y_role'] is not None], dtype=np.int64)
    role_f84 = np.array([r['fold'] for r in rec84 if r['y_role'] is not None], dtype=np.int64)
    role_p84_ag = role_p84_bar[role_ag84_mask]
    role_yhat84_ag = np.argmax(role_p84_ag, axis=1)
    role_err84_ag = (role_yhat84_ag != role_y84).astype(np.int8)
    boot_full_role = boot_full_all[:, role_ag84_mask]

    pt_role_err = float(np.mean(role_err84_ag))
    pt_role_acc = 1.0 - pt_role_err
    pt_role_kap = float(multiclass_kappa(role_yhat84_ag, role_y84))
    pt_per_role = per_role_visibility_metrics(role_yhat84_ag, role_y84, role_classes)

    b_role_err: list[float] = []
    b_role_kap: list[float] = []
    b_per_role_rec_err: dict[str, list[float]] = {rc: [] for rc in role_classes}
    b_per_role_prec_err: dict[str, list[float]] = {rc: [] for rc in role_classes}
    for d in range(bootstrap_draws):
        w = boot_full_role[d]
        wt = float(np.sum(w))
        b_role_err.append(float(np.sum(w * role_err84_ag)) / wt if wt > 0 else float('nan'))
        b_role_kap.append(multiclass_kappa(role_yhat84_ag, role_y84, weights=w))
        pr_d = per_role_visibility_metrics(role_yhat84_ag, role_y84, role_classes, weights=w)
        for rc in role_classes:
            b_per_role_rec_err[rc].append(pr_d[rc]['recall_err'])
            b_per_role_prec_err[rc].append(pr_d[rc]['precision_err'])

    per_role_out: dict[str, dict] = {}
    for rc in role_classes:
        pr = pt_per_role[rc]
        per_role_out[rc] = {
            'n_true': pr['n_true'],
            'n_pred': pr['n_pred'],
            'tp': pr['tp'],
            'recall': pr['recall'] if math.isfinite(pr['recall']) else None,
            'recall_err': _summarize_boot(pr['recall_err'], b_per_role_rec_err[rc], n_docs=n_docs_full),
            'recall_err_band': pr['recall_err_band'],
            'precision': pr['precision'] if math.isfinite(pr['precision']) else None,
            'precision_err': _summarize_boot(pr['precision_err'], b_per_role_prec_err[rc], n_docs=n_docs_full),
            'precision_err_band': pr['precision_err_band'],
            'f1': pr['f1'] if math.isfinite(pr['f1']) else None,
        }

    block1_marks_out: dict[str, dict] = {}
    for m in marks:
        m_mask = np.array([r['y_marks'][m] is not None for r in rec84], dtype=bool)
        m_y = np.array([r['y_marks'][m] for r in rec84 if r['y_marks'][m] is not None], dtype=np.int8)
        m_f = np.array([r['fold'] for r in rec84 if r['y_marks'][m] is not None], dtype=np.int64)
        m_p = mark_p84_bar[m][m_mask]
        vis = evaluate_binary_mark_visibility(m_p, m_y, m_f, n_folds=N_FOLDS, grid=THRESHOLD_GRID)
        boot_m = boot_full_all[:, m_mask]
        pred_050 = (m_p >= 0.50).astype(np.int8)
        _, pred_oof = d112cal.nested_cv_calibrate(m_p, m_y, m_f, n_folds=N_FOLDS, grid=THRESHOLD_GRID)
        for mode, preds in (('at_050', pred_050), ('at_t_oof', pred_oof)):
            b_e, b_k, b_f1, b_be = [], [], [], []
            for d in range(bootstrap_draws):
                bm = _binary_point_metrics(preds, m_y, weights=boot_m[d])
                b_e.append(bm['overall_err'])
                b_k.append(bm['kappa'])
                b_f1.append(bm['pos_f1_err'])
                b_be.append(bm['balanced_err'])
            vis[mode]['overall_err_ci'] = _summarize_boot(vis[mode]['overall_err'], b_e, n_docs=n_docs_full)
            vis[mode]['kappa_ci'] = _summarize_boot(vis[mode]['kappa'], b_k, n_docs=n_docs_full)
            vis[mode]['pos_f1_err_ci'] = _summarize_boot(vis[mode]['pos_f1_err'], b_f1, n_docs=n_docs_full)
            vis[mode]['balanced_err_ci'] = _summarize_boot(vis[mode]['balanced_err'], b_be, n_docs=n_docs_full)
            for k_float in ('overall_err', 'overall_acc', 'f1', 'pos_f1_err', 'tpr', 'tnr', 'balanced_err', 'kappa'):
                if not math.isfinite(vis[mode][k_float]):
                    vis[mode][k_float] = None
        block1_marks_out[m] = vis

    block1_out = {
        'role': {
            'n_agreed': int(len(role_y84)),
            'overall_err': _summarize_boot(pt_role_err, b_role_err, n_docs=n_docs_full),
            'overall_acc': float(pt_role_acc),
            'overall_kappa': _summarize_boot(pt_role_kap, b_role_kap, n_docs=n_docs_full),
            'visibility_band': visibility_band(pt_role_err),
            'per_role': per_role_out,
        },
        'marks': block1_marks_out,
    }

    # --- Block 2: Full 5x 10-Head OOF Calibration & Selective Triage + Paired 5x vs 3x ---------------------------
    role_temp84 = fit_temperature_oof(role_p84_ag, role_y84, role_f84, n_folds=N_FOLDS)
    role_scores84_ag = np.clip(np.max(role_p84_ag, axis=1), 0.0, 1.0)
    role_cutoffs84 = _fit_oof_triage_cutoffs(
        role_scores84_ag, role_err84_ag, role_f84, n_folds=N_FOLDS, coverage_grid=COVERAGE_GRID, target_err=G04_TARGET_ERR,
    )
    b2_role_full, _ = _eval_role_block(
        role_p84_ag, role_y84, role_f84,
        role_temp84['fold_temperatures'], role_temp84['fold_grad_norms'],
        role_cutoffs84, boot_full_role, n_docs_full, h_tab,
    )

    b2_marks_full: dict[str, dict] = {}
    mark_temp84: dict[str, dict] = {}
    mark_taus84: dict[str, list[float]] = {}
    for m in marks:
        m_mask = np.array([r['y_marks'][m] is not None for r in rec84], dtype=bool)
        m_y = np.array([r['y_marks'][m] for r in rec84 if r['y_marks'][m] is not None], dtype=np.int8)
        m_f = np.array([r['fold'] for r in rec84 if r['y_marks'][m] is not None], dtype=np.int64)
        m_p = mark_p84_bar[m][m_mask]
        mt84 = fit_binary_temperature_oof(m_p, m_y, m_f, n_folds=N_FOLDS)
        mtaus84 = _fit_binary_g04_taus(m_p, m_y, m_f)
        mark_temp84[m] = mt84
        mark_taus84[m] = mtaus84
        b2_marks_full[m], _ = _eval_binary_mark_block(
            m_p, m_y, m_f, mt84['fold_temperatures'], mt84['fold_grad_norms'],
            mtaus84, boot_full_all[:, m_mask], n_docs_full, h_tab,
        )

    # Paired MV-84 (5x) - MV-76 (3x) on aligned mv75_3x_subset
    role_ag_pair_mask = np.array(
        [rec76[i]['y_role'] is not None and rec84[aligned_i84[i]]['y_role'] is not None for i in range(len(rec76))],
        dtype=bool,
    )
    for i in np.flatnonzero(role_ag_pair_mask):
        if rec76[i]['y_role'] != rec84[aligned_i84[i]]['y_role']:
            raise SystemExit('refused: agreed role truth mismatch between mv84 and mv76 on aligned subset')
    pair_role_y = np.array([rec76[i]['y_role'] for i in np.flatnonzero(role_ag_pair_mask)], dtype=np.int64)
    pair_role_f = np.array([rec76[i]['fold'] for i in np.flatnonzero(role_ag_pair_mask)], dtype=np.int64)
    pair_role_p84 = role_p84_bar[aligned_i84_arr[role_ag_pair_mask]]
    pair_role_p76 = role_p76_bar[role_ag_pair_mask]
    boot_pair_role = boot_paired_all[:, role_ag_pair_mask]

    role_temp76 = fit_temperature_oof(pair_role_p76, pair_role_y, pair_role_f, n_folds=N_FOLDS)
    role_scores76 = np.clip(np.max(pair_role_p76, axis=1), 0.0, 1.0)
    role_err76 = (np.argmax(pair_role_p76, axis=1) != pair_role_y).astype(np.int8)
    role_cutoffs76 = _fit_oof_triage_cutoffs(
        role_scores76, role_err76, pair_role_f, n_folds=N_FOLDS, coverage_grid=COVERAGE_GRID, target_err=G04_TARGET_ERR,
    )

    pair_role_84_res, pair_role_84_cache = _eval_role_block(
        pair_role_p84, pair_role_y, pair_role_f,
        role_temp84['fold_temperatures'], role_temp84['fold_grad_norms'],
        role_cutoffs84, boot_pair_role, n_docs_paired, h_tab,
    )
    pair_role_76_res, pair_role_76_cache = _eval_role_block(
        pair_role_p76, pair_role_y, pair_role_f,
        role_temp76['fold_temperatures'], role_temp76['fold_grad_norms'],
        role_cutoffs76, boot_pair_role, n_docs_paired, h_tab,
    )
    paired_role_keys = (
        'error_auroc', 'ece_scaled', 'nll_scaled', 'aurc',
        'g04_10pct_coverage', 'g04_10pct_err', 'kappa@0.70', 'err@0.70',
        'kappa', 'overall_err',
    )
    paired_role_delta = _paired_diff_cache(pair_role_84_cache, pair_role_76_cache, paired_role_keys, n_docs=n_docs_paired)

    paired_marks_out: dict[str, dict] = {}
    paired_mark_keys = ('ece_scaled', 'nll_scaled', 'err_050', 'kappa_050')
    for m in marks:
        m_pair_mask = np.array(
            [
                rec76[i]['y_marks'][m] is not None and rec84[aligned_i84[i]]['y_marks'][m] is not None
                for i in range(len(rec76))
            ],
            dtype=bool,
        )
        for i in np.flatnonzero(m_pair_mask):
            if rec76[i]['y_marks'][m] != rec84[aligned_i84[i]]['y_marks'][m]:
                raise SystemExit(f'refused: agreed mark {m} truth mismatch between mv84 and mv76 on aligned subset')
        pm_y = np.array([rec76[i]['y_marks'][m] for i in np.flatnonzero(m_pair_mask)], dtype=np.int8)
        pm_f = np.array([rec76[i]['fold'] for i in np.flatnonzero(m_pair_mask)], dtype=np.int64)
        pm_p84 = mark_p84_bar[m][aligned_i84_arr[m_pair_mask]]
        pm_p76 = mark_p76_bar[m][m_pair_mask]
        boot_pm = boot_paired_all[:, m_pair_mask]

        mt76 = fit_binary_temperature_oof(pm_p76, pm_y, pm_f, n_folds=N_FOLDS)
        mtaus76 = _fit_binary_g04_taus(pm_p76, pm_y, pm_f)
        pm84_res, pm84_cache = _eval_binary_mark_block(
            pm_p84, pm_y, pm_f, mark_temp84[m]['fold_temperatures'], mark_temp84[m]['fold_grad_norms'],
            mark_taus84[m], boot_pm, n_docs_paired, h_tab,
        )
        pm76_res, pm76_cache = _eval_binary_mark_block(
            pm_p76, pm_y, pm_f, mt76['fold_temperatures'], mt76['fold_grad_norms'],
            mtaus76, boot_pm, n_docs_paired, h_tab,
        )
        paired_marks_out[m] = {
            'mv84_5x': pm84_res,
            'mv76_3x': pm76_res,
            'delta': _paired_diff_cache(pm84_cache, pm76_cache, paired_mark_keys, n_docs=n_docs_paired),
        }

    block2_out = {
        'full_5x': {
            'role': b2_role_full,
            'marks': b2_marks_full,
        },
        'paired_5x_minus_3x_mv75_subset': {
            'aligned_sentences': int(len(rec76)),
            'aligned_docs': int(n_docs_paired),
            'role': {
                'mv84_5x': pair_role_84_res,
                'mv76_3x': pair_role_76_res,
                'delta': paired_role_delta,
            },
            'marks': paired_marks_out,
        },
    }

    # --- Block 3: K=1 Single-Seed vs K=3 Ensemble on Full 5x MV-84 ------------------------------------------------
    boot_k1_role = boot_k1_all[:, role_ag84_mask]
    k3_role_res, k3_role_cache = _eval_role_block(
        role_p84_ag, role_y84, role_f84,
        role_temp84['fold_temperatures'], role_temp84['fold_grad_norms'],
        role_cutoffs84, boot_k1_role, n_docs_full, h_tab,
    )

    k1_role_keys = ('kappa', 'error_auroc', 'nll_scaled', 'ece_scaled', 'aurc', 'g04_10pct_coverage', 'kappa@0.70')
    seed_role_res: dict[str, dict] = {}
    seed_role_caches: list[dict] = []
    for s in range(NUM_SEEDS):
        ps_ag = role_p84_seeds[s][role_ag84_mask]
        ts = fit_temperature_oof(ps_ag, role_y84, role_f84, n_folds=N_FOLDS)
        sc_s = np.clip(np.max(ps_ag, axis=1), 0.0, 1.0)
        er_s = (np.argmax(ps_ag, axis=1) != role_y84).astype(np.int8)
        ct_s = _fit_oof_triage_cutoffs(
            sc_s, er_s, role_f84, n_folds=N_FOLDS, coverage_grid=COVERAGE_GRID, target_err=G04_TARGET_ERR,
        )
        sr, sc_cache = _eval_role_block(
            ps_ag, role_y84, role_f84, ts['fold_temperatures'], ts['fold_grad_norms'],
            ct_s, boot_k1_role, n_docs_full, h_tab,
        )
        seed_role_res[f'seed_{s}'] = sr
        seed_role_caches.append(sc_cache)
    k1_mean_role_cache = _mean_caches(seed_role_caches, k1_role_keys)

    k1_mark_keys = ('kappa_050', 'nll_scaled')
    k3_marks_res: dict[str, dict] = {}
    seed_marks_res: dict[str, dict[str, dict]] = {f'seed_{s}': {} for s in range(NUM_SEEDS)}
    paired_seed0_marks: dict[str, dict] = {}
    paired_k1mean_marks: dict[str, dict] = {}

    for m in marks:
        m_mask = np.array([r['y_marks'][m] is not None for r in rec84], dtype=bool)
        m_y = np.array([r['y_marks'][m] for r in rec84 if r['y_marks'][m] is not None], dtype=np.int8)
        m_f = np.array([r['fold'] for r in rec84 if r['y_marks'][m] is not None], dtype=np.int64)
        boot_k1_m = boot_k1_all[:, m_mask]
        k3_m_res, k3_m_cache = _eval_binary_mark_block(
            mark_p84_bar[m][m_mask], m_y, m_f,
            mark_temp84[m]['fold_temperatures'], mark_temp84[m]['fold_grad_norms'],
            mark_taus84[m], boot_k1_m, n_docs_full, h_tab,
        )
        k3_marks_res[m] = k3_m_res
        s_caches: list[dict] = []
        for s in range(NUM_SEEDS):
            ps_m = mark_p84_seeds[m][s][m_mask]
            ts_m = fit_binary_temperature_oof(ps_m, m_y, m_f, n_folds=N_FOLDS)
            taus_s = _fit_binary_g04_taus(ps_m, m_y, m_f)
            sm_res, sm_cache = _eval_binary_mark_block(
                ps_m, m_y, m_f, ts_m['fold_temperatures'], ts_m['fold_grad_norms'],
                taus_s, boot_k1_m, n_docs_full, h_tab,
            )
            seed_marks_res[f'seed_{s}'][m] = sm_res
            s_caches.append(sm_cache)
        k1_mean_m_cache = _mean_caches(s_caches, k1_mark_keys)
        paired_seed0_marks[m] = _paired_diff_cache(s_caches[0], k3_m_cache, k1_mark_keys, n_docs=n_docs_full)
        paired_k1mean_marks[m] = _paired_diff_cache(k1_mean_m_cache, k3_m_cache, k1_mark_keys, n_docs=n_docs_full)

    paired_seed0_role = _paired_diff_cache(seed_role_caches[0], k3_role_cache, k1_role_keys, n_docs=n_docs_full)
    paired_k1mean_role = _paired_diff_cache(k1_mean_role_cache, k3_role_cache, k1_role_keys, n_docs=n_docs_full)

    block3_out = {
        'k3_ensemble': {'role': k3_role_res, 'marks': k3_marks_res},
        'single_seeds': {
            f'seed_{s}': {'role': seed_role_res[f'seed_{s}'], 'marks': seed_marks_res[f'seed_{s}']}
            for s in range(NUM_SEEDS)
        },
        'paired': {
            'seed_0_minus_k3': {'role': paired_seed0_role, 'marks': paired_seed0_marks},
            'k1_mean_minus_k3': {'role': paired_k1mean_role, 'marks': paired_k1mean_marks},
        },
    }

    # --- Exhaustive Pre-Registered Verdicts -----------------------------------------------------------------------
    verdicts = evaluate_verdicts(
        delta_g04_10pct_coverage_ci_lo=paired_role_delta['g04_10pct_coverage']['ci_lo'],
        delta_g04_10pct_coverage_ci_hi=paired_role_delta['g04_10pct_coverage']['ci_hi'],
        delta_aurc_ci_lo=paired_role_delta['aurc']['ci_lo'],
        delta_aurc_ci_hi=paired_role_delta['aurc']['ci_hi'],
        role_err=block1_out['role']['overall_err']['figure'],
        passing_mark_errs={m: block1_out['marks'][m]['at_050']['overall_err'] for m in PASSING_MARKS},
        passing_mark_delta_nll_cis={
            m: (
                b2_marks_full[m]['temperature_scaling']['delta']['nll']['ci_lo'],
                b2_marks_full[m]['temperature_scaling']['delta']['nll']['ci_hi'],
            )
            for m in PASSING_MARKS
        },
        k1_delta_role_kappa_ci_lo=paired_k1mean_role['kappa']['ci_lo'],
        k1_delta_role_kappa_ci_hi=paired_k1mean_role['kappa']['ci_hi'],
        k1_delta_g04_10pct_cov_ci_lo=paired_k1mean_role['g04_10pct_coverage']['ci_lo'],
        k1_delta_g04_10pct_cov_ci_hi=paired_k1mean_role['g04_10pct_coverage']['ci_hi'],
        k1_passing_mark_delta_kappa_ci_lo={
            m: paired_k1mean_marks[m]['kappa_050']['ci_lo'] for m in PASSING_MARKS
        },
    )

    results = {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'version': VERSION,
        'provisional_rehearsal': True,
        'not_g04_pass': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'freeze_sha256': vf['freeze_sha256'],
        'record_sha256': vf['record_sha256'],
        'code_sha256': _code_hashes(),
        'upstream_sha256': vf['freeze']['upstream_sha256'],
        'bootstrap_draws': int(bootstrap_draws),
        'seeds': _seeds_dict(),
        'block1_visibility_audit': block1_out,
        'block2_calibration_and_triage': block2_out,
        'block3_k1_vs_k3': block3_out,
        'verdicts': verdicts,
    }
    res_path = out / 'results.json'
    mtm._atomic_json(res_path, results)
    results['results_sha256'] = mtm._sha256_file(res_path)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='MV-90: D-112 5x MV-84 full 10-head G-04 operational discovery')
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('freeze', 'verify-freeze', 'run'):
        sp = sub.add_parser(name)
        sp.add_argument('--out', type=Path, default=OUT)
        sp.add_argument('--mv84-dir', type=Path, default=MV84_DIR)
        sp.add_argument('--mv76-dir', type=Path, default=MV76_DIR)
        sp.add_argument('--mv75-dir', type=Path, default=MV75_DIR)
        sp.add_argument('--mv33-dir', type=Path, default=MV33_DIR)
        sp.add_argument('--record', type=Path, default=RECORD)
        if name == 'run':
            sp.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.cmd == 'freeze':
        res = freeze(
            mv84_dir=args.mv84_dir,
            mv76_dir=args.mv76_dir,
            mv75_dir=args.mv75_dir,
            mv33_dir=args.mv33_dir,
            out=args.out,
            record_path=args.record,
        )
    elif args.cmd == 'verify-freeze':
        res = verify_freeze(
            out=args.out,
            mv84_dir=args.mv84_dir,
            mv76_dir=args.mv76_dir,
            mv75_dir=args.mv75_dir,
            mv33_dir=args.mv33_dir,
            record_path=args.record,
        )
        res = {k: v for k, v in res.items() if k != 'freeze'}
    else:
        res = run(
            out=args.out,
            mv84_dir=args.mv84_dir,
            mv76_dir=args.mv76_dir,
            mv75_dir=args.mv75_dir,
            mv33_dir=args.mv33_dir,
            record_path=args.record,
            bootstrap_draws=args.bootstrap_draws,
        )
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
