"""MV-79: D-112 3x pooled nested-CV binary-mark threshold calibration on audited MV-75 & MV-76.

Tests whether strict nested out-of-fold per-mark threshold calibration on stored D-023-audited
``predictions.npz`` (MV-75 ``ModernBERT-base`` PR #1514 and MV-76 ``ModernBERT-large`` PR #1517;
24 non-MV-33 discovery documents, 3,633 zero-overlap sentences, verbatim 5 document folds) recovers
rare binary marks ``scope_or_limitation`` and ``boosted`` without regressing any of the 7
already-passing marks (>= 0.60), with zero retraining, zero data leakage, $0.00 USD, pure CPU.

Strictly LLM-built/provisional (D-110, D-112, D-034) — NOT MV-46's final operator-edited scheme,
carries zero expert/operator judgment, and decides nothing for MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 boundary: ``freeze`` and ``verify-freeze`` NEVER call ``np.load`` and NEVER
read, summarize, or compute any probability, threshold, kappa, ROC-AUC, PR-AUC, Brier, or ECE
value from ``predictions.npz`` (hashing ``predictions.npz`` as raw bytes only).

Caller: its own command line, unwired in product code by design until MV-46 / G-01 / G-04 pass::

    python -m experiments.d112_mark_threshold_calibration freeze --out /work/embed-write/output/moves/mv79-r313
    python -m experiments.d112_mark_threshold_calibration verify-freeze --out /work/embed-write/output/moves/mv79-r313
    python -m experiments.d112_mark_threshold_calibration run --out /work/embed-write/output/moves/mv79-r313

Memory: O(3,633) sentences x 9 marks x 35 thresholds in vectorized numpy (<50 MB RAM).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from experiments import d112_v2_multihead_rehearsal as d112m
from experiments import move_tagger_multi as mtm
from experiments import moves_inventory as mi
from experiments import preregistration

ROW = 'MV-79'
GATE = 'd112_mark_threshold_calibration'
MV75_DIR = Path('/work/embed-write/output/moves/mv75-r313')
MV76_DIR = Path('/work/embed-write/output/moves/mv76-r313')
OUT = Path('/work/embed-write/output/moves/mv79-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

UPSTREAM_RUNS = ('mv75', 'mv76')
RUN_LABELS = {
    'mv75': 'ModernBERT-base',
    'mv76': 'ModernBERT-large',
}
UPSTREAM_FILES = (
    'plan.json',
    'predictions.npz',
    'predictions.json',
    'table_compat.jsonl',
    'slice_map.json',
    'results.json',
)

MV75_SHA256 = {
    'plan.json': 'f8c6f57fe775ba88eef11a66144e85d78c39c1ac0f8e09775bcd1e4c58966d4e',
    'predictions.npz': 'f04f4ce56100b52eea72f876616c4663075f654040006c1d3c04a2b658b8d034',
    'predictions.json': '5fd381c77aa179e8ba0f422d1b13e47bcf3b8f9058412521ab5b41dfd25d346f',
    'table_compat.jsonl': '3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512',
    'slice_map.json': 'd08c121d8356074bcd91d396548417d8e52ff30152c21f8c8871e7b7161f5cba',
    'results.json': '9afefbeb4f1dee22d9eea4805d7b2553a56a9877aad5afd3a8966bf0e93a6edc',
}
MV76_SHA256 = {
    'plan.json': '7ac7db1a79c4856e681458c1e331647a56370ff0418eea3257d3323bececc137',
    'predictions.npz': '953889f4c55d26aa885d51e3705255dc43614243cffb85fb08ee630d82478414',
    'predictions.json': '1af56881d298503a837d00c1db35e3e8c69a7d441687a4e0657797d66ec45b46',
    'table_compat.jsonl': '3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512',
    'slice_map.json': 'd08c121d8356074bcd91d396548417d8e52ff30152c21f8c8871e7b7161f5cba',
    'results.json': 'e9c11ef3a8d2e51ca051ba12cb900711e2a6e2dc4e65a650229671feeafaa767',
}

D112_V3_MARKS = (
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
RARE_MARKS = ('scope_or_limitation', 'boosted')
PASSING_MARKS = (
    'hedged',
    'cites_source',
    'quantified',
    'evaluative',
    'comparative_or_contrastive',
    'causal_or_explanatory',
    'signposting_or_metadiscourse',
)
SLICES = ('mv67', 'mv64', 'mv73')

THRESHOLD_GRID = [round(0.05 + 0.025 * i, 4) for i in range(35)]
DEFAULT_THRESHOLD = 0.5
TIE_BREAK_ATOL = 1e-12
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEEDS = {'mv75': 79100, 'mv76': 79200}
SLICE_BOOTSTRAP_OFFSETS = {'mv67': 10, 'mv64': 20, 'mv73': 30}
PASS_BAR = 0.60
NON_REGRESSION_MARGIN = 0.02
ECE_BINS = 10
PARITY_ATOL = 1e-12

EXPECTED_SCHEMA = {
    'documents': 24,
    'folds': 5,
    'eval_sentences': 3633,
    'table_rows': 3633,
    'marks': list(D112_V3_MARKS),
}

DISCLAIMER = (
    'Strictly LLM-built/provisional nested-CV binary-mark threshold calibration on D-023-audited '
    'MV-75 (ModernBERT-base, PR #1514) and MV-76 (ModernBERT-large, PR #1517) stored predictions '
    '(D-110, D-112, D-034). NOT MV-46 final operator-edited scheme; carries zero expert/operator '
    'judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)

STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-79 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
}


# --- Pure binary metrics & strict nested-CV threshold calibration ---------------------------------------------

def binary_kappa(
    pred: np.ndarray,
    truth: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    """Exact Cohen's kappa for binary {0, 1} arrays with optional non-negative sample weights."""
    p = np.asarray(pred, dtype=np.int8)
    t = np.asarray(truth, dtype=np.int8)
    w = np.ones(len(p), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    total = float(w.sum())
    if total <= 0.0:
        return float('nan')
    po = float(w[p == t].sum()) / total
    p1 = float(w[p == 1].sum()) / total
    t1 = float(w[t == 1].sum()) / total
    p0 = 1.0 - p1
    t0 = 1.0 - t1
    pe = p1 * t1 + p0 * t0
    if pe >= 1.0:
        return float('nan')
    return float((po - pe) / (1.0 - pe))


def select_threshold(
    p_yes: np.ndarray,
    y_true: np.ndarray,
    *,
    grid: list[float] | tuple[float, ...] = THRESHOLD_GRID,
    tie_atol: float = TIE_BREAK_ATOL,
) -> float:
    """Select threshold maximizing Cohen's kappa on (p_yes, y_true) ONLY.

    Deterministic tie-breaking: among all thresholds within ``tie_atol`` of the maximum
    finite kappa, select the one with smallest ``abs(t - 0.50)``, then largest ``t``.
    Falls back to ``0.50`` if no threshold in ``grid`` produces a finite kappa.
    """
    probs = np.asarray(p_yes, dtype=np.float64)
    truth = np.asarray(y_true, dtype=np.int8)
    scores: list[tuple[float, float]] = []
    for t in grid:
        t_val = float(t)
        pred = (probs >= t_val).astype(np.int8)
        k = binary_kappa(pred, truth)
        if math.isfinite(k):
            scores.append((t_val, k))
    if not scores:
        return float(DEFAULT_THRESHOLD)
    best_k = max(k for _, k in scores)
    tied = [t_val for t_val, k in scores if best_k - k <= tie_atol]
    chosen = min(tied, key=lambda t_val: (round(abs(t_val - DEFAULT_THRESHOLD), 12), -t_val))
    return float(chosen)


def nested_cv_calibrate(
    p_yes: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    *,
    n_folds: int = 5,
    grid: list[float] | tuple[float, ...] = THRESHOLD_GRID,
    tie_atol: float = TIE_BREAK_ATOL,
) -> tuple[list[float], np.ndarray]:
    """Strict out-of-fold nested-CV threshold calibration.

    For each held-out fold ``k in 0..n_folds-1``, selects ``t_k`` strictly on ``folds != k``
    and applies ``pred_oof[folds == k] = (p_yes[folds == k] >= t_k)``.
    """
    probs = np.asarray(p_yes, dtype=np.float64)
    truth = np.asarray(y_true, dtype=np.int8)
    fold_arr = np.asarray(folds, dtype=np.int64)
    if not (len(probs) == len(truth) == len(fold_arr)):
        raise ValueError('p_yes, y_true, and folds must have identical length')

    fold_thresholds: list[float] = []
    pred_oof = np.zeros(len(probs), dtype=np.int8)
    for k in range(n_folds):
        train_mask = (fold_arr != k)
        test_mask = (fold_arr == k)
        t_k = select_threshold(probs[train_mask], truth[train_mask], grid=grid, tie_atol=tie_atol)
        fold_thresholds.append(float(t_k))
        pred_oof[test_mask] = (probs[test_mask] >= t_k).astype(np.int8)
    return fold_thresholds, pred_oof


def paired_bootstrap_kappa(
    docs: list[str],
    pred_050: np.ndarray,
    pred_oof: np.ndarray,
    y_true: np.ndarray,
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = 79100,
) -> dict:
    """Paired document-cluster bootstrap matching move_tagger_multi._bootstrap_ci."""
    p0 = np.asarray(pred_050, dtype=np.int8)
    po = np.asarray(pred_oof, dtype=np.int8)
    yt = np.asarray(y_true, dtype=np.int8)

    def _metric_fn(weights: np.ndarray) -> dict[str, float]:
        k0 = binary_kappa(p0, yt, weights)
        ko = binary_kappa(po, yt, weights)
        return {
            'kappa_050': k0,
            'kappa_oof': ko,
            'delta': ko - k0,
        }

    return mtm._bootstrap_ci(docs, draws, seed, _metric_fn)


def classification_metrics(pred: np.ndarray, y_true: np.ndarray) -> dict:
    """Binary precision, recall, F1 (zero_division=0.0) and confusion counts."""
    p = np.asarray(pred, dtype=np.int8)
    t = np.asarray(y_true, dtype=np.int8)
    tp = int(np.sum((p == 1) & (t == 1)))
    fp = int(np.sum((p == 1) & (t == 0)))
    fn = int(np.sum((p == 0) & (t == 1)))
    tn = int(np.sum((p == 0) & (t == 0)))
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'tn': tn,
        'predicted_yes': tp + fp,
        'agreed_yes': tp + fn,
        'agreed_total': tp + fp + fn + tn,
    }


def roc_auc_score(p_yes: np.ndarray, y_true: np.ndarray) -> float | None:
    """Exact ROC-AUC via average-rank Mann-Whitney U (handles tied scores; None if single class)."""
    scores = np.asarray(p_yes, dtype=np.float64)
    truth = np.asarray(y_true, dtype=np.int8)
    n_pos = int(np.sum(truth == 1))
    n_neg = int(np.sum(truth == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind='mergesort')
    sorted_scores = scores[order]
    n = len(scores)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)  # 1-based average rank for [i, j)
        ranks[i:j] = avg_rank
        i = j
    pos_rank_sum = float(ranks[truth[order] == 1].sum())
    u_stat = pos_rank_sum - n_pos * (n_pos + 1) / 2.0
    return float(u_stat / (n_pos * n_neg))


def average_precision_score(p_yes: np.ndarray, y_true: np.ndarray) -> float | None:
    """Exact step-function Average Precision (PR-AUC) matching sklearn, handling tied scores."""
    scores = np.asarray(p_yes, dtype=np.float64)
    truth = np.asarray(y_true, dtype=np.int8)
    n_pos = int(np.sum(truth == 1))
    if n_pos == 0:
        return None
    order = np.argsort(-scores, kind='mergesort')
    sorted_scores = scores[order]
    sorted_truth = truth[order]
    # Distinct score group endpoints (last index of each tied score group)
    distinct_mask = np.concatenate([sorted_scores[:-1] != sorted_scores[1:], [True]])
    tp_cum = np.cumsum(sorted_truth == 1)[distinct_mask].astype(np.float64)
    fp_cum = np.cumsum(sorted_truth == 0)[distinct_mask].astype(np.float64)
    prec = tp_cum / (tp_cum + fp_cum)
    rec = tp_cum / float(n_pos)
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - rec_prev) * prec))


def brier_score(p_yes: np.ndarray, y_true: np.ndarray) -> float:
    """Mean squared probability error."""
    scores = np.asarray(p_yes, dtype=np.float64)
    truth = np.asarray(y_true, dtype=np.float64)
    return float(np.mean((scores - truth) ** 2))


def expected_calibration_error(p_yes: np.ndarray, y_true: np.ndarray, *, n_bins: int = ECE_BINS) -> float:
    """Equal-width n-bin Expected Calibration Error on [0.0, 1.0] (last bin inclusive of 1.0)."""
    scores = np.asarray(p_yes, dtype=np.float64)
    truth = np.asarray(y_true, dtype=np.float64)
    n = len(scores)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b < n_bins - 1:
            mask = (scores >= lo) & (scores < hi)
        else:
            mask = (scores >= lo) & (scores <= hi)
        count = int(np.sum(mask))
        if count > 0:
            ece += (count / n) * abs(float(np.mean(truth[mask])) - float(np.mean(scores[mask])))
    return float(ece)


def classify_rare_mark(kappa_oof: float | None, delta_ci_lo: float | None) -> str:
    """Pre-registered verdict for a rare mark (scope_or_limitation, boosted)."""
    ci_pos = (delta_ci_lo is not None and math.isfinite(delta_ci_lo) and delta_ci_lo > 0.0)
    meets_bar = (kappa_oof is not None and math.isfinite(kappa_oof) and kappa_oof >= PASS_BAR)
    if meets_bar and ci_pos:
        return 'threshold calibration recovers mark'
    if ci_pos and not meets_bar:
        return 'partial gain, still below bar'
    return 'threshold calibration does not recover mark'


def classify_passing_marks(mark_results: dict[str, dict]) -> dict:
    """Pre-registered non-regression verdict across the 7 already-passing marks."""
    dropped: list[str] = []
    regressed: list[str] = []
    for m in PASSING_MARKS:
        entry = mark_results[m]
        k_oof = entry['kappa_oof']['figure']
        d_hi = entry['delta']['interval'][1]
        if k_oof is None or not math.isfinite(k_oof) or k_oof < PASS_BAR:
            dropped.append(m)
        if d_hi is None or not math.isfinite(d_hi) or d_hi < -NON_REGRESSION_MARGIN:
            regressed.append(m)
    safe = (not dropped and not regressed)
    return {
        'verdict': 'safe across passing marks' if safe else 'regression detected on passing marks',
        'safe': safe,
        'pass_bar': PASS_BAR,
        'regression_margin': NON_REGRESSION_MARGIN,
        'marks_checked': list(PASSING_MARKS),
        'dropped_below_bar': dropped,
        'exceeded_regression_margin': regressed,
    }


# --- Strict D-034 metadata & SHA-256 verification (ZERO np.load) ----------------------------------------------

def _collect_table_forbidden_tokens(table_path: Path, sections_path: Path | None = None) -> set[str]:
    """Collect document and section IDs (and optional section headings) for leak checking."""
    docs: set[str] = set()
    secs: set[str] = set()
    with Path(table_path).open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            row = json.loads(raw)
            docs.add(row['doc'])
            secs.add(row['section'])
    if sections_path is not None and Path(sections_path).is_file():
        return d112m._collect_forbidden_tokens(Path(sections_path), docs, secs)
    return docs | secs


def _verify_one_upstream_run(
    run_name: str,
    run_dir: Path,
    expected_sha256: dict[str, str],
    expected_schema: dict,
) -> dict:
    """Verify all 6 upstream files' SHA-256 and JSON metadata invariants WITHOUT calling np.load."""
    run_dir = Path(run_dir)
    actual_sha256: dict[str, str] = {}
    for fname in UPSTREAM_FILES:
        fpath = run_dir / fname
        if not fpath.is_file():
            raise SystemExit(f'refused: {run_name} missing required upstream file {fname}')
        digest = mtm._sha256_file(fpath)
        exp = expected_sha256.get(fname)
        if exp is None:
            raise SystemExit(f'refused: expected SHA-256 missing for {run_name}/{fname}')
        if digest != exp:
            raise SystemExit(
                f'refused: {run_name}/{fname} sha256 mismatch (got {digest}, expected {exp})'
            )
        actual_sha256[fname] = digest

    plan_doc = mtm._load_json(run_dir / 'plan.json', f'{run_name}/plan.json')
    pred_doc = mtm._load_json(run_dir / 'predictions.json', f'{run_name}/predictions.json')
    res_doc = mtm._load_json(run_dir / 'results.json', f'{run_name}/results.json')
    slice_doc = mtm._load_json(run_dir / 'slice_map.json', f'{run_name}/slice_map.json')

    # Verify plan.json schema invariants
    if plan_doc.get('folds') != expected_schema['folds']:
        raise SystemExit(f'refused: {run_name}/plan.json folds mismatch')
    counts = plan_doc.get('counts') or {}
    for key in ('documents', 'eval_sentences', 'table_rows'):
        if counts.get(key) != expected_schema[key]:
            raise SystemExit(f'refused: {run_name}/plan.json counts.{key} mismatch')
    if plan_doc.get('marks') != list(expected_schema['marks']):
        raise SystemExit(f'refused: {run_name}/plan.json marks list mismatch')
    if 'shared' not in (plan_doc.get('arms') or []):
        raise SystemExit(f'refused: {run_name}/plan.json missing shared arm')
    if not set(expected_schema['marks']) <= set(plan_doc.get('active_heads') or []):
        raise SystemExit(f'refused: {run_name}/plan.json missing active mark heads')
    if (plan_doc.get('files_sha256') or {}).get('table') != actual_sha256['table_compat.jsonl']:
        raise SystemExit(f'refused: {run_name}/plan.json table sha256 does not match table_compat.jsonl')

    # Verify predictions.json completeness & hash links (NEVER loading predictions.npz)
    if pred_doc.get('complete') is not True:
        raise SystemExit(f'refused: {run_name}/predictions.json complete is not True')
    if pred_doc.get('short') or pred_doc.get('nonfinite'):
        raise SystemExit(f'refused: {run_name}/predictions.json reports short or nonfinite models')
    if pred_doc.get('plan_sha256') != actual_sha256['plan.json']:
        raise SystemExit(f'refused: {run_name}/predictions.json plan_sha256 mismatch')
    if pred_doc.get('predictions_sha256') != actual_sha256['predictions.npz']:
        raise SystemExit(f'refused: {run_name}/predictions.json predictions_sha256 mismatch')
    sel_models = pred_doc.get('selected_models') or {}
    expected_fold_keys = {str(f) for f in range(expected_schema['folds'])}
    for m in expected_schema['marks']:
        key = f'shared__{m}'
        if key not in sel_models or set(sel_models[key].keys()) != expected_fold_keys:
            raise SystemExit(f'refused: {run_name}/predictions.json missing selected_models for {key}')

    # Verify results.json completeness & hash links
    if res_doc.get('complete') is not True:
        raise SystemExit(f'refused: {run_name}/results.json complete is not True')
    if res_doc.get('plan_sha256') != actual_sha256['plan.json']:
        raise SystemExit(f'refused: {run_name}/results.json plan_sha256 mismatch')
    if res_doc.get('predictions_sha256') != actual_sha256['predictions.npz']:
        raise SystemExit(f'refused: {run_name}/results.json predictions_sha256 mismatch')
    heads = res_doc.get('heads') or {}
    for m in expected_schema['marks']:
        if m not in heads or 'shared' not in (heads[m].get('arms') or {}):
            raise SystemExit(f'refused: {run_name}/results.json missing shared head {m}')

    # Verify slice_map.json aggregate counts
    entries = slice_doc.get('entries')
    if not isinstance(entries, dict) or len(entries) != expected_schema['eval_sentences']:
        raise SystemExit(f'refused: {run_name}/slice_map.json entries count mismatch')
    slice_counts = {s: 0 for s in SLICES}
    for s_val in entries.values():
        if s_val not in slice_counts:
            raise SystemExit(f'refused: {run_name}/slice_map.json contains unknown slice {s_val!r}')
        slice_counts[s_val] += 1

    # Verify exact 1-to-1 key alignment with plan.json eval sentences (eval_mask == True), zero np.load
    plan_obj, _ = mtm._planned(run_dir)
    eval_keys = {
        f"{sec['doc']}\t{sec['section']}\t{local_i}"
        for sec in plan_obj.sections
        for local_i in range(sec['sentences'])
        if plan_obj.eval_mask[sec['start'] + local_i]
    }
    if set(entries.keys()) != eval_keys:
        raise SystemExit(
            f'refused: {run_name}/slice_map.json keys do not align 1-to-1 with plan.json eval sentences'
        )

    return {
        'run_name': run_name,
        'label': RUN_LABELS[run_name],
        'sha256': actual_sha256,
        'plan_targets_sha256': plan_doc.get('targets_sha256'),
        'plan_token_ids_sha256': plan_doc.get('token_ids_sha256'),
        'counts': {
            'documents': counts['documents'],
            'sections': counts.get('sections'),
            'units': counts.get('units'),
            'table_rows': counts['table_rows'],
            'eval_sentences': counts['eval_sentences'],
            'agreed_by_head': {m: counts['agreed_by_head'][m] for m in expected_schema['marks']},
        },
        'slice_counts': slice_counts,
        'folds': plan_doc['folds'],
        'marks': list(plan_doc['marks']),
    }


def verify_inputs(
    mv75_dir: Path = MV75_DIR,
    mv76_dir: Path = MV76_DIR,
    *,
    expected_mv75_sha256: dict[str, str] = MV75_SHA256,
    expected_mv76_sha256: dict[str, str] = MV76_SHA256,
    expected_schema: dict = EXPECTED_SCHEMA,
) -> dict:
    """Verify all 12 upstream artifacts and cross-run alignment without calling np.load."""
    mv75 = _verify_one_upstream_run('mv75', Path(mv75_dir), expected_mv75_sha256, expected_schema)
    mv76 = _verify_one_upstream_run('mv76', Path(mv76_dir), expected_mv76_sha256, expected_schema)

    if mv75['sha256']['table_compat.jsonl'] != mv76['sha256']['table_compat.jsonl']:
        raise SystemExit('refused: mv75 and mv76 table_compat.jsonl sha256 mismatch')
    if mv75['sha256']['slice_map.json'] != mv76['sha256']['slice_map.json']:
        raise SystemExit('refused: mv75 and mv76 slice_map.json sha256 mismatch')
    if mv75['plan_targets_sha256'] != mv76['plan_targets_sha256']:
        raise SystemExit('refused: mv75 and mv76 plan targets_sha256 mismatch')
    if mv75['marks'] != mv76['marks'] or mv75['folds'] != mv76['folds']:
        raise SystemExit('refused: mv75 and mv76 marks or folds mismatch')
    if mv75['counts']['agreed_by_head'] != mv76['counts']['agreed_by_head']:
        raise SystemExit('refused: mv75 and mv76 agreed_by_head mismatch')

    forbidden = _collect_table_forbidden_tokens(
        Path(mv75_dir) / 'table_compat.jsonl',
        Path(mv75_dir) / 'sections_compat.jsonl',
    )
    return {
        'mv75': mv75,
        'mv76': mv76,
        'forbidden': forbidden,
    }


def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(mtm.__file__).name: mtm._sha256_file(mtm.__file__),
        Path(mi.__file__).name: mtm._sha256_file(mi.__file__),
    }


def _method_spec() -> dict:
    return {
        'algorithm': 'strict_nested_oof_per_mark_threshold_calibration',
        'runs': {
            'mv75': {'backbone': 'ModernBERT-base', 'bootstrap_seed_base': BOOTSTRAP_SEEDS['mv75']},
            'mv76': {'backbone': 'ModernBERT-large', 'bootstrap_seed_base': BOOTSTRAP_SEEDS['mv76']},
        },
        'marks': list(D112_V3_MARKS),
        'rare_marks': list(RARE_MARKS),
        'passing_marks': list(PASSING_MARKS),
        'slices': list(SLICES),
        'threshold_grid': list(THRESHOLD_GRID),
        'threshold_grid_size': len(THRESHOLD_GRID),
        'default_threshold': DEFAULT_THRESHOLD,
        'prediction_rule': 'pred_oof = (p_yes >= t_{h,k}); pred_050 = move_tagger_multi._predicted_classes(mean_probs, ("no", "yes"))',
        'tie_breaking_rule': (
            f'Among grid thresholds achieving finite Cohen kappa within {TIE_BREAK_ATOL:g} of the '
            'training-fold maximum, choose smallest abs(t - 0.50), then largest t; fallback 0.50 if all NaN.'
        ),
        'tie_break_atol': TIE_BREAK_ATOL,
        'bootstrap': {
            'unit': 'document',
            'draws': BOOTSTRAP_DRAWS,
            'rng': 'numpy.random.default_rng(seed)',
            'percentile_method': 'linear',
            'seeds_by_run': dict(BOOTSTRAP_SEEDS),
            'seed_formula_pooled': 'bootstrap_seed_base + h_idx (h_idx in 0..8)',
            'slice_bootstrap_offsets': dict(SLICE_BOOTSTRAP_OFFSETS),
            'seed_formula_slice': 'bootstrap_seed_base + slice_offset + h_idx',
        },
        'metrics': {
            'paired_bootstrap': ['kappa_050', 'kappa_oof', 'delta'],
            'classification_at_050_and_oof': ['precision', 'recall', 'f1', 'tp', 'fp', 'fn', 'tn'],
            'classification_zero_division': 0.0,
            'threshold_free': ['roc_auc', 'pr_auc', 'brier', 'ece'],
            'ece_bins': ECE_BINS,
            'ece_binning': 'equal-width [0.0, 1.0], last bin inclusive of 1.0',
            'fold_threshold_summary': ['values', 'mean', 'std_ddof0', 'min', 'max'],
            'audited_kappa_050_parity_atol': PARITY_ATOL,
        },
        'decision_rules': {
            'pass_bar': PASS_BAR,
            'non_regression_margin': NON_REGRESSION_MARGIN,
            'rare_mark_verdicts': {
                'recovers': 'kappa_oof >= 0.60 and delta_ci_lo > 0.0 -> "threshold calibration recovers mark"',
                'partial': 'delta_ci_lo > 0.0 and kappa_oof < 0.60 -> "partial gain, still below bar"',
                'none': 'otherwise -> "threshold calibration does not recover mark"',
            },
            'passing_marks_verdict': {
                'safe': 'all 7 passing marks have kappa_oof >= 0.60 and delta_ci_hi >= -0.02 -> "safe across passing marks"',
                'unsafe': 'otherwise -> "regression detected on passing marks"',
            },
        },
    }


def _step2_commands(out: Path, record_path: Path) -> dict:
    py = (
        'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 '
        'PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python'
    )
    return {
        'verify_freeze': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-79 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
            'PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python '
            f'-m experiments.d112_mark_threshold_calibration verify-freeze '
            f'--out {out} --record {record_path}'
        ),
        'run': (
            '/work/gpuqueue/bin/gq run -c cpu:4 -e 10m -n "embed-write MV-79 run" -- '
            f'{py} -m experiments.d112_mark_threshold_calibration run '
            f'--out {out} --record {record_path}'
        ),
    }


def freeze(
    mv75_dir: Path = MV75_DIR,
    mv76_dir: Path = MV76_DIR,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    *,
    expected_mv75_sha256: dict[str, str] = MV75_SHA256,
    expected_mv76_sha256: dict[str, str] = MV76_SHA256,
    expected_schema: dict = EXPECTED_SCHEMA,
) -> dict:
    """Execute MV-79 Step 1 D-034 freeze (ZERO real-data calibration scores/reads, ZERO np.load)."""
    out = Path(out)
    resolved_out = out.resolve()
    if resolved_out.is_relative_to(mtm.REPO) and not resolved_out.is_relative_to(mtm.REPO / 'output'):
        raise SystemExit('refused: output folder must lie outside tracked repository files (use output/...)')
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: freeze.json already exists')

    verified = verify_inputs(
        mv75_dir=mv75_dir,
        mv76_dir=mv76_dir,
        expected_mv75_sha256=expected_mv75_sha256,
        expected_mv76_sha256=expected_mv76_sha256,
        expected_schema=expected_schema,
    )
    forbidden = verified['forbidden']
    code_sha256 = _code_hashes()
    method_spec = _method_spec()
    rec_for_cmd = Path(record_path) if record_path is not None else RECORD
    step2 = _step2_commands(out, rec_for_cmd)

    freeze_doc = {
        'row': ROW,
        'gate': GATE,
        'decision': 'D-112',
        'version': 'd112-3x-nested-cv-mark-threshold-cal-v1',
        'provisional_rehearsal': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'd034_step1_zero_real_data_reads': True,
        'predictions_npz_loaded': False,
        'calibration_scores_computed': 0,
        'fits_run': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'step2_preconditions': dict(STEP2_PRECONDITIONS),
        'method': method_spec,
        'schema': {
            'documents': verified['mv75']['counts']['documents'],
            'folds': verified['mv75']['folds'],
            'eval_sentences': verified['mv75']['counts']['eval_sentences'],
            'table_rows': verified['mv75']['counts']['table_rows'],
            'marks': verified['mv75']['marks'],
            'agreed_by_head': verified['mv75']['counts']['agreed_by_head'],
            'slice_counts': verified['mv75']['slice_counts'],
            'targets_sha256': verified['mv75']['plan_targets_sha256'],
        },
        'upstream_sha256': {
            'mv75': verified['mv75']['sha256'],
            'mv76': verified['mv76']['sha256'],
        },
        'step2_commands': step2,
        'code_sha256': code_sha256,
    }
    d112m._assert_no_private_leak(freeze_doc, forbidden, 'freeze.json')

    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    freeze_path = out / 'freeze.json'
    mtm._atomic_json(freeze_path, freeze_doc)
    freeze_sha256 = mtm._sha256_file(freeze_path)

    record_sha256 = None
    if record_path is not None:
        record_path = Path(record_path)
        record_doc = {
            'gate': GATE,
            'row': ROW,
            'decision': 'D-112',
            'version': 'd112-3x-nested-cv-mark-threshold-cal-v1',
            'provisional_rehearsal': True,
            'not_mv46_final_scheme': True,
            'status': (
                'Step 1 review-gated D-034 freeze (D-110, D-112). Strictly LLM-built provisional '
                'nested-CV binary-mark threshold calibration on D-023-audited MV-75 (ModernBERT-base, '
                'PR #1514) and MV-76 (ModernBERT-large, PR #1517) predictions. Zero real-data calibration '
                'scores/reads (predictions.npz hashed as raw bytes only, never np.load-ed), zero fits, '
                'zero model requests, $0.00 USD. NOT MV-46 final scheme and decides nothing for MV-33, '
                'MV-43, MV-44, or MV-46.'
            ),
            'disclaimer': DISCLAIMER,
            'd034_step1_zero_real_data_reads': True,
            'predictions_npz_loaded': False,
            'calibration_scores_computed': 0,
            'fits_run': 0,
            'requests_sent': 0,
            'cloud_spend_usd': 0.0,
            'step2_preconditions': dict(STEP2_PRECONDITIONS),
            'method': method_spec,
            'schema': freeze_doc['schema'],
            'upstream_sha256': freeze_doc['upstream_sha256'],
            'freeze_sha256': freeze_sha256,
            'step2_commands': step2,
            'code_sha256': code_sha256,
        }
        d112m._assert_no_private_leak(record_doc, forbidden, 'preregistration record')
        record_path.parent.mkdir(parents=True, exist_ok=True)
        mtm._atomic_json(record_path, record_doc)
        record_sha256 = mtm._sha256_file(record_path)

    summary = {
        'row': ROW,
        'gate': GATE,
        'provisional_rehearsal': True,
        'not_mv46_final_scheme': True,
        'd034_step1_zero_real_data_reads': True,
        'predictions_npz_loaded': False,
        'calibration_scores_computed': 0,
        'fits_run': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'freeze_sha256': freeze_sha256,
        'record_sha256': record_sha256,
        'upstream_sha256': freeze_doc['upstream_sha256'],
        'code_sha256': code_sha256,
    }
    d112m._assert_no_private_leak(summary, forbidden, 'stdout summary')
    return summary


def verify_freeze(
    out: Path = OUT,
    record_path: Path | None = RECORD,
    mv75_dir: Path = MV75_DIR,
    mv76_dir: Path = MV76_DIR,
    *,
    expected_schema: dict = EXPECTED_SCHEMA,
) -> dict:
    """Verify freeze.json, preregistration record, upstream 12 SHA-256s, and code hashes (ZERO np.load)."""
    out = Path(out)
    freeze_path = out / 'freeze.json'
    freeze_doc = mtm._load_json(freeze_path, 'freeze.json')
    actual_freeze_sha = mtm._sha256_file(freeze_path)

    upstream = freeze_doc.get('upstream_sha256')
    if not isinstance(upstream, dict) or set(upstream.keys()) != {'mv75', 'mv76'}:
        raise SystemExit('refused: freeze.json missing upstream_sha256 for mv75/mv76')

    # Re-verify all 12 upstream artifacts on disk against pinned freeze hashes
    verify_inputs(
        mv75_dir=mv75_dir,
        mv76_dir=mv76_dir,
        expected_mv75_sha256=upstream['mv75'],
        expected_mv76_sha256=upstream['mv76'],
        expected_schema=expected_schema,
    )

    cur_code = _code_hashes()
    if freeze_doc.get('code_sha256') != cur_code:
        raise SystemExit('refused: freeze.json code_sha256 does not match current code on disk')

    record_sha = None
    if record_path is not None:
        record_path = Path(record_path)
        record_doc = mtm._load_json(record_path, 'preregistration record')
        if record_doc.get('freeze_sha256') != actual_freeze_sha:
            raise SystemExit('refused: preregistration freeze_sha256 does not match freeze.json')
        if record_doc.get('upstream_sha256') != upstream:
            raise SystemExit('refused: preregistration upstream_sha256 does not match freeze.json')
        if record_doc.get('code_sha256') != cur_code:
            raise SystemExit('refused: preregistration code_sha256 does not match current code on disk')
        record_sha = mtm._sha256_file(record_path)

    return {
        'ok': True,
        'row': ROW,
        'gate': GATE,
        'predictions_npz_loaded': False,
        'freeze_sha256': actual_freeze_sha,
        'record_sha256': record_sha,
        'upstream_sha256': upstream,
        'code_sha256': cur_code,
    }


# --- Step 2 execution (ONLY after Step 1 D-034 review & merge) -----------------------------------------------

def _evaluate_one_run(
    run_name: str,
    run_dir: Path,
    *,
    bootstrap_draws: int,
) -> dict:
    """Run strict nested-CV binary-mark threshold calibration on one upstream run (mv75 or mv76)."""
    run_dir = Path(run_dir)
    plan_obj, plan_sha = mtm._planned(run_dir)
    results_doc = mtm._load_json(run_dir / 'results.json', f'{run_name}/results.json')
    slice_entries = mtm._load_json(run_dir / 'slice_map.json', f'{run_name}/slice_map.json')['entries']

    n_sents = len(plan_obj.doc_of_sent)
    slice_of_sent: list[str] = [''] * n_sents
    for sec in plan_obj.sections:
        start = sec['start']
        for local_i in range(sec['sentences']):
            if not plan_obj.eval_mask[start + local_i]:
                continue
            key = f"{sec['doc']}\t{sec['section']}\t{local_i}"
            if key not in slice_entries:
                raise SystemExit(f'refused: {run_name}/slice_map.json missing sentence key')
            slice_of_sent[start + local_i] = slice_entries[key]

    base_seed = BOOTSTRAP_SEEDS[run_name]
    marks_out: dict[str, dict] = {}

    with np.load(run_dir / 'predictions.npz') as npz:
        for h_idx, mark in enumerate(D112_V3_MARKS):
            arr_key = f'shared__{mark}'
            if arr_key not in npz:
                raise SystemExit(f'refused: {run_name}/predictions.npz missing {arr_key}')
            full_arr = npz[arr_key]
            if full_arr.ndim != 3 or full_arr.shape[1] != n_sents or full_arr.shape[2] != 2:
                raise SystemExit(f'refused: {run_name}/predictions.npz unexpected shape for {arr_key}')
            if not np.all(np.isfinite(full_arr)):
                raise SystemExit(f'refused: {run_name}/predictions.npz non-finite values for {arr_key}')

            eval_idx = [
                i for i, (em, t) in enumerate(zip(plan_obj.eval_mask, plan_obj.truth[mark], strict=True))
                if em and t is not None
            ]
            truth_str = [plan_obj.truth[mark][i] for i in eval_idx]
            y_true = np.array([1 if t == 'yes' else 0 for t in truth_str], dtype=np.int8)
            docs_h = [plan_obj.doc_of_sent[i] for i in eval_idx]
            folds_h = np.array([plan_obj.fold_of_doc[d] for d in docs_h], dtype=np.int64)
            slices_h = [slice_of_sent[i] for i in eval_idx]

            mean_probs = full_arr[:, eval_idx, :].mean(axis=0)
            p_yes = mean_probs[:, 1].astype(np.float64)

            pred_050_str = mtm._predicted_classes(mean_probs, ('no', 'yes'))
            pred_050_bin = np.array([1 if p == 'yes' else 0 for p in pred_050_str], dtype=np.int8)

            # Internal sanity check: kappa_050 reproduces audited results.json within PARITY_ATOL
            audited_fig = results_doc['heads'][mark]['arms']['shared']['figure']
            recomp_k050 = binary_kappa(pred_050_bin, y_true)
            if audited_fig is None or not math.isfinite(recomp_k050):
                raise SystemExit(f'refused: {run_name}/{mark} non-finite kappa_050 parity check')
            abs_diff = abs(recomp_k050 - float(audited_fig))
            if abs_diff > PARITY_ATOL:
                raise SystemExit(
                    f'refused: {run_name}/{mark} kappa_050 parity failed '
                    f'(recomputed={recomp_k050:.15f}, audited={audited_fig:.15f}, diff={abs_diff:.3e})'
                )

            # Strict nested-CV threshold calibration
            fold_thresholds, pred_oof_bin = nested_cv_calibrate(
                p_yes, y_true, folds_h, n_folds=plan_obj.folds,
                grid=THRESHOLD_GRID, tie_atol=TIE_BREAK_ATOL,
            )

            boot = paired_bootstrap_kappa(
                docs_h, pred_050_bin, pred_oof_bin, y_true,
                draws=bootstrap_draws, seed=base_seed + h_idx,
            )
            cm_050 = classification_metrics(pred_050_bin, y_true)
            cm_oof = classification_metrics(pred_oof_bin, y_true)

            # Per-slice paired diagnostics using already-computed OOF predictions (no refitting)
            slice_out: dict[str, dict] = {}
            for s_name in SLICES:
                s_idx = [j for j, sv in enumerate(slices_h) if sv == s_name]
                if not s_idx:
                    slice_out[s_name] = {'sentences': 0, 'documents': 0}
                    continue
                s_docs = [docs_h[j] for j in s_idx]
                s_p0 = pred_050_bin[s_idx]
                s_po = pred_oof_bin[s_idx]
                s_y = y_true[s_idx]
                s_p = p_yes[s_idx]
                s_seed = base_seed + SLICE_BOOTSTRAP_OFFSETS[s_name] + h_idx
                s_boot = paired_bootstrap_kappa(
                    s_docs, s_p0, s_po, s_y, draws=bootstrap_draws, seed=s_seed,
                )
                slice_out[s_name] = {
                    'bootstrap_seed': s_seed,
                    'kappa_050': s_boot['kappa_050'],
                    'kappa_oof': s_boot['kappa_oof'],
                    'delta': s_boot['delta'],
                    'classification_050': classification_metrics(s_p0, s_y),
                    'classification_oof': classification_metrics(s_po, s_y),
                    'threshold_free': {
                        'roc_auc': roc_auc_score(s_p, s_y),
                        'pr_auc': average_precision_score(s_p, s_y),
                        'brier': brier_score(s_p, s_y),
                        'ece': expected_calibration_error(s_p, s_y, n_bins=ECE_BINS),
                    },
                }

            ft_arr = np.array(fold_thresholds, dtype=np.float64)
            marks_out[mark] = {
                'bootstrap_seed': base_seed + h_idx,
                'agreed_total': int(len(y_true)),
                'agreed_yes': int(np.sum(y_true == 1)),
                'prevalence': float(np.mean(y_true)),
                'kappa_050_parity': {
                    'audited_results_kappa': float(audited_fig),
                    'recomputed_kappa_050': float(recomp_k050),
                    'abs_diff': float(abs_diff),
                },
                'kappa_050': boot['kappa_050'],
                'kappa_oof': boot['kappa_oof'],
                'delta': boot['delta'],
                'classification_050': cm_050,
                'classification_oof': cm_oof,
                'threshold_free': {
                    'roc_auc': roc_auc_score(p_yes, y_true),
                    'pr_auc': average_precision_score(p_yes, y_true),
                    'brier': brier_score(p_yes, y_true),
                    'ece': expected_calibration_error(p_yes, y_true, n_bins=ECE_BINS),
                },
                'fold_thresholds': {
                    'values': [float(t) for t in fold_thresholds],
                    'mean': float(np.mean(ft_arr)),
                    'std_ddof0': float(np.std(ft_arr, ddof=0)),
                    'min': float(np.min(ft_arr)),
                    'max': float(np.max(ft_arr)),
                },
                'slices': slice_out,
            }

    rare_decisions = {}
    for rare in RARE_MARKS:
        m_res = marks_out[rare]
        k_oof = m_res['kappa_oof']['figure']
        d_lo = m_res['delta']['interval'][0]
        rare_decisions[rare] = {
            'kappa_050': m_res['kappa_050']['figure'],
            'kappa_oof': k_oof,
            'delta': m_res['delta']['figure'],
            'delta_ci': m_res['delta']['interval'],
            'verdict': classify_rare_mark(k_oof, d_lo),
        }
    passing_decision = classify_passing_marks(marks_out)

    return {
        'run_name': run_name,
        'backbone': RUN_LABELS[run_name],
        'plan_sha256': plan_sha,
        'bootstrap_draws': bootstrap_draws,
        'bootstrap_seed_base': base_seed,
        'marks': marks_out,
        'decisions': {
            'rare_marks': rare_decisions,
            'passing_marks': passing_decision,
        },
    }


def run(
    out: Path = OUT,
    record_path: Path | None = RECORD,
    mv75_dir: Path = MV75_DIR,
    mv76_dir: Path = MV76_DIR,
    *,
    expected_schema: dict = EXPECTED_SCHEMA,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Execute Step 2 nested-CV threshold calibration after verifying frozen SHA-256s."""
    out = Path(out)
    verified = verify_freeze(
        out=out,
        record_path=record_path,
        mv75_dir=mv75_dir,
        mv76_dir=mv76_dir,
        expected_schema=expected_schema,
    )
    forbidden = _collect_table_forbidden_tokens(
        Path(mv75_dir) / 'table_compat.jsonl',
        Path(mv75_dir) / 'sections_compat.jsonl',
    )

    runs_out = {
        'mv75': _evaluate_one_run('mv75', Path(mv75_dir), bootstrap_draws=bootstrap_draws),
        'mv76': _evaluate_one_run('mv76', Path(mv76_dir), bootstrap_draws=bootstrap_draws),
    }

    result_doc = {
        'row': ROW,
        'gate': GATE,
        'decision': 'D-112',
        'provisional_rehearsal': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'freeze_sha256': verified['freeze_sha256'],
        'record_sha256': verified['record_sha256'],
        'upstream_sha256': verified['upstream_sha256'],
        'code_sha256': verified['code_sha256'],
        'bootstrap_draws': bootstrap_draws,
        'runs': runs_out,
    }
    d112m._assert_no_private_leak(result_doc, forbidden, 'calibration_results.json')
    out_path = out / 'calibration_results.json'
    mtm._atomic_json(out_path, result_doc)
    return result_doc


# --- CLI ------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-79: D-112 3x pooled nested-CV binary-mark threshold calibration (MV-75 & MV-76).'
    )
    sub = parser.add_subparsers(dest='stage', required=True)

    for name in ('freeze', 'verify-freeze', 'run'):
        p = sub.add_parser(name)
        p.add_argument('--mv75-dir', type=Path, default=MV75_DIR)
        p.add_argument('--mv76-dir', type=Path, default=MV76_DIR)
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--record', type=Path, default=RECORD)
        if name == 'run':
            p.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)

    args = parser.parse_args(argv)
    if args.stage == 'freeze':
        res = freeze(
            mv75_dir=args.mv75_dir,
            mv76_dir=args.mv76_dir,
            out=args.out,
            record_path=args.record,
        )
    elif args.stage == 'verify-freeze':
        res = verify_freeze(
            out=args.out,
            record_path=args.record,
            mv75_dir=args.mv75_dir,
            mv76_dir=args.mv76_dir,
        )
    else:
        res = run(
            out=args.out,
            record_path=args.record,
            mv75_dir=args.mv75_dir,
            mv76_dir=args.mv76_dir,
            bootstrap_draws=args.bootstrap_draws,
        )
    print(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
