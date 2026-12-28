#!/usr/bin/env python3
"""D-214 Lane 1: Zero-shot evaluation of packaged v1 HF model on external human-annotated benchmarks.

Evaluates `/work/embed-write/output/hf-rhetorical-moves-v1/` zero-shot against:
- 4 license-clean redistributable human benchmarks (Primary Suite):
  1. MuLMS-AZ (CC BY-SA 4.0) — full-text materials science roles (+ Conclusion/MEASUREMENT marks)
  2. CSAbstruct (Apache-2.0) — CS abstract roles (test primarily, dev secondary)
  3. Pei & Jurgens 2021 (MIT) — sentence-level certainty (`hedged`) & Number aspect (`quantified`)
  4. MSciNLI human dev/test (CC BY-SA 4.0) — CONTRASTING (`comparative_or_contrastive`) & REASONING (`causal_or_explanatory`)
- 4 local-only published human-expert corpora (Metrics Only, Zero Redistribution):
  5. ART/CoreSC (CC BY-NC 3.0) — 225 full chemistry papers: roles + Conclusion (`states_own_conclusion`)
  6. MultiCite (CC BY-NC 2.0) — full-text `cites_source` (with true negatives) + test `comparative_or_contrastive`
  7. BioScope (research-only) — biomedical abstracts & full papers `hedged` (speculation cues)
  8. Yu 2019 (PubMed conclusions) — `causal_or_explanatory` (with Correlational=0 and Correlational excluded)

Hard rules (D-214, D-201, I9):
- Never auto-push to Hugging Face; never modify `output/hf-rhetorical-moves-v1/`.
- Never commit or redistribute raw benchmark text or per-example labels; output JSON holds aggregate metrics/counts only.
- Module-level imports use Python stdlib + numpy only so offline tests run in `/work/embed-write/.venv/bin/python`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import glob
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time
from typing import Any, Callable, Sequence
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np

# ---------------------------------------------------------------------------
# Frozen D-161 Taxonomy & Calibration Constants
# ---------------------------------------------------------------------------

ROLE_LABELS: tuple[str, ...] = (
    "propose_or_recommend",
    "state_limitation_or_caveat",
    "compare_or_contrast",
    "define_or_classify",
    "describe_method_or_procedure",
    "report_finding_or_observation",
    "explain_mechanism_or_cause",
    "provide_background_or_context",
    "other",
)

MARK_LABELS: tuple[str, ...] = (
    "hedged",
    "cites_source",
    "quantified",
    "evaluative",
    "comparative_or_contrastive",
    "causal_or_explanatory",
    "signposting_or_metadiscourse",
    "states_own_conclusion",
)

NOT_EVALUABLE_MARKS: tuple[str, ...] = (
    "evaluative",
    "signposting_or_metadiscourse",
)

DEFAULT_MARK_THRESHOLDS: dict[str, float] = {
    "hedged": 0.45000000000000007,
    "cites_source": 0.42500000000000004,
    "quantified": 0.4,
    "evaluative": 0.55,
    "comparative_or_contrastive": 0.42500000000000004,
    "causal_or_explanatory": 0.5,
    "signposting_or_metadiscourse": 0.42500000000000004,
    "states_own_conclusion": 0.475,
}

DEFAULT_OPERATING_POINTS: dict[str, float] = {
    "strict_5pct": 0.8870816826820374,
    "balanced_10pct": 0.6902515292167664,
}

# ---------------------------------------------------------------------------
# Frozen Explicit Many-to-One Mapping Tables
# ---------------------------------------------------------------------------

MULMS_TOP_ZONE_COLLAPSE: dict[str, str] = {
    "Background": "Background",
    "Background_PriorWork": "Background",
    "Motivation": "Motivation",
    "Experiment": "Experiment",
    "Exp_Preparation": "Experiment",
    "Exp_Characterization": "Experiment",
    "Results": "Results",
    "Explanation": "Explanation",
    "Explanation_Hypothesis": "Explanation",
    "Explanation_Assumption": "Explanation",
    "Conclusion": "Conclusion",
}

MULMS_PROPERTY_TAGS: frozenset[str] = frozenset({"MEASUREMENT", "QUAL_MEASUREMENT", "None"})

MULMS_ROLE_MAP: dict[str, str] = {
    "Background": "provide_background_or_context",
    "Motivation": "propose_or_recommend",
    "Experiment": "describe_method_or_procedure",
    "Results": "report_finding_or_observation",
    "Explanation": "explain_mechanism_or_cause",
}

CSABSTRUCT_ROLE_MAP: dict[str, str] = {
    "background": "provide_background_or_context",
    "objective": "propose_or_recommend",
    "method": "describe_method_or_procedure",
    "result": "report_finding_or_observation",
    "other": "other",
}

CORESC_ROLE_MAP: dict[str, str] = {
    "Bac": "provide_background_or_context",
    "Mot": "propose_or_recommend",
    "Goa": "propose_or_recommend",
    "Hyp": "propose_or_recommend",
    "Obj": "propose_or_recommend",
    "Met": "describe_method_or_procedure",
    "Exp": "describe_method_or_procedure",
    "Mod": "describe_method_or_procedure",
    "Obs": "report_finding_or_observation",
    "Res": "report_finding_or_observation",
    # "Con" is evaluated as the `states_own_conclusion` mark rather than forced into a role.
}

PEI_JURGENS_HEDGED_PRIMARY_LE: float = 4.0
PEI_JURGENS_HEDGED_STRICT_LT: float = 4.0

FORBIDDEN_RAW_TEXT_KEYS: frozenset[str] = frozenset(
    {
        "text",
        "sentence",
        "sentences",
        "sentence1",
        "sentence2",
        "finding",
        "findings",
        "raw_text",
        "predictions",
        "examples",
        "per_example",
    }
)

_CITE_TAG_RE = re.compile(r"</?cite>", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")


def map_mulms_labels(raw_labels: set[str] | Sequence[str]) -> str | None:
    """Map MuLMS-AZ hierarchical ContentInformation tags on one span to a single D-161 role.

    Ignores cross-cutting property tags (MEASUREMENT, QUAL_MEASUREMENT, None).
    Returns None if the span has 0 or >1 top-level discourse zones, or if its sole zone is
    `Conclusion` (which is evaluated separately on the `states_own_conclusion` mark).
    """
    zones: set[str] = set()
    for lbl in raw_labels:
        if not lbl or lbl in MULMS_PROPERTY_TAGS:
            continue
        top = MULMS_TOP_ZONE_COLLAPSE.get(lbl)
        if top:
            zones.add(top)
    if len(zones) != 1:
        return None
    only_zone = next(iter(zones))
    return MULMS_ROLE_MAP.get(only_zone)


def map_csabstruct_label(raw_label: str) -> str | None:
    """Map CSAbstruct label (case-insensitive) to a D-161 role."""
    if not raw_label:
        return None
    return CSABSTRUCT_ROLE_MAP.get(raw_label.strip().lower())


def map_coresc_label(raw_label: str) -> str | None:
    """Map ART/CoreSC type attribute to a D-161 role (None for Con or unknown)."""
    if not raw_label:
        return None
    return CORESC_ROLE_MAP.get(raw_label.strip())


def map_yu_2019_label(raw_label: str | int, *, exclude_correlational: bool) -> int | None:
    """Map Yu et al. 2019 label (0=NoRel, 1=Direct, 2=Conditional, 3=Correlational) to binary."""
    code = str(raw_label).strip()
    if code in {"1", "2"}:
        return 1
    if code == "0":
        return 0
    if code == "3":
        return None if exclude_correlational else 0
    return None


def not_evaluable_roles(mapped_roles: set[str] | Sequence[str]) -> list[str]:
    """Return D-161 roles not covered by a benchmark's mapping, in canonical order."""
    covered = set(mapped_roles)
    return [r for r in ROLE_LABELS if r not in covered]


def argmax_restricted(probabilities: dict[str, float], allowed_labels: Sequence[str]) -> str:
    """Return the label in `allowed_labels` with maximum probability."""
    return max(allowed_labels, key=lambda lbl: float(probabilities.get(lbl, -1.0)))


# ---------------------------------------------------------------------------
# Pure Python / NumPy Statistical Metrics & Bootstrap CIs
# ---------------------------------------------------------------------------


def _safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den > 0 else 0.0


def _compute_cohen_kappa_from_matrix(cm: np.ndarray) -> float:
    n = float(cm.sum())
    if n <= 0:
        return 0.0
    po = float(np.trace(cm)) / n
    row_sums = cm.sum(axis=1)
    col_sums = cm.sum(axis=0)
    pe = float(np.sum(row_sums * col_sums)) / (n * n)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def compute_multiclass_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
) -> dict[str, Any]:
    """Compute accuracy, macro-F1, Cohen's kappa, and per-class precision/recall/F1.

    `y_pred` may contain labels outside `labels` (e.g., unmapped D-161 roles under strict eval);
    such predictions count as errors in accuracy, recall, and kappa.
    """
    n = len(y_true)
    if n == 0:
        return {
            "n_sentences": 0,
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "cohen_kappa": 0.0,
            "per_class": {},
            "n_unmapped_predictions": 0,
            "unmapped_prediction_rate": 0.0,
        }

    eval_labels = list(labels)
    all_seen = list(eval_labels)
    seen_set = set(all_seen)
    for lbl in y_pred:
        if lbl not in seen_set:
            all_seen.append(lbl)
            seen_set.add(lbl)
    idx_map = {lbl: i for i, lbl in enumerate(all_seen)}
    cm = np.zeros((len(all_seen), len(all_seen)), dtype=np.int64)
    n_unmapped = 0
    eval_set = set(eval_labels)
    for yt, yp in zip(y_true, y_pred):
        cm[idx_map[yt], idx_map[yp]] += 1
        if yp not in eval_set:
            n_unmapped += 1

    acc = float(np.trace(cm)) / float(n)
    kappa = _compute_cohen_kappa_from_matrix(cm)

    per_class: dict[str, dict[str, Any]] = {}
    f1_vals: list[float] = []
    for lbl in eval_labels:
        i = idx_map[lbl]
        tp = int(cm[i, i])
        support = int(cm[i, :].sum())
        pred_cnt = int(cm[:, i].sum())
        prec = _safe_div(tp, pred_cnt)
        rec = _safe_div(tp, support)
        f1 = _safe_div(2.0 * prec * rec, prec + rec)
        per_class[lbl] = {
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
            "support": support,
            "predicted": pred_cnt,
        }
        if support > 0:
            f1_vals.append(f1)

    macro_f1 = float(sum(f1_vals) / len(f1_vals)) if f1_vals else 0.0
    return {
        "n_sentences": n,
        "accuracy": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
        "cohen_kappa": round(kappa, 6),
        "per_class": per_class,
        "n_unmapped_predictions": int(n_unmapped),
        "unmapped_prediction_rate": round(n_unmapped / float(n), 6),
    }


def _compute_auroc(y_true: np.ndarray, y_prob: np.ndarray) -> float | None:
    pos = y_true == 1
    n_pos = int(pos.sum())
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    # Mann-Whitney U via average ranks (handles ties accurately)
    order = np.argsort(y_prob, kind="mergesort")
    sorted_probs = y_prob[order]
    ranks = np.empty(len(y_prob), dtype=np.float64)
    i = 0
    n = len(sorted_probs)
    while i < n:
        j = i + 1
        while j < n and sorted_probs[j] == sorted_probs[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    rank_sum_pos = float(ranks[pos].sum())
    auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _compute_auprc(y_true: np.ndarray, y_prob: np.ndarray) -> float | None:
    n_pos = int((y_true == 1).sum())
    if n_pos == 0 or n_pos == len(y_true):
        return None
    # Step-wise average precision with tie grouping
    order = np.argsort(-y_prob, kind="mergesort")
    yt = y_true[order]
    yp = y_prob[order]
    tp = 0.0
    fp = 0.0
    prev_rec = 0.0
    ap = 0.0
    n = len(yt)
    i = 0
    while i < n:
        j = i + 1
        while j < n and yp[j] == yp[i]:
            j += 1
        tp += float(yt[i:j].sum())
        fp += float((j - i) - yt[i:j].sum())
        rec = tp / float(n_pos)
        prec = tp / (tp + fp)
        ap += (rec - prev_rec) * prec
        prev_rec = rec
        i = j
    return float(ap)


def _compute_spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2:
        return None

    def _rank(arr: np.ndarray) -> np.ndarray:
        order = np.argsort(arr, kind="mergesort")
        s = arr[order]
        r = np.empty(len(arr), dtype=np.float64)
        i = 0
        n = len(s)
        while i < n:
            j = i + 1
            while j < n and s[j] == s[i]:
                j += 1
            r[order[i:j]] = 0.5 * (i + 1 + j)
            i = j
        return r

    rx = _rank(x)
    ry = _rank(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom < 1e-12:
        return None
    return float(np.sum(rx * ry) / denom)


def compute_binary_metrics(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    threshold: float,
) -> dict[str, Any]:
    """Compute binary precision, recall, F1, accuracy, Cohen's kappa, AUROC, and AUPRC."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    n = int(len(yt))
    if n == 0:
        return {
            "n_sentences": 0,
            "n_pos": 0,
            "n_neg": 0,
            "n_pred_pos": 0,
            "threshold": round(float(threshold), 6),
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "accuracy": 0.0,
            "cohen_kappa": 0.0,
            "auroc": None,
            "auprc": None,
        }
    pred = (yp >= float(threshold)).astype(np.int64)
    tp = int(((yt == 1) & (pred == 1)).sum())
    fp = int(((yt == 0) & (pred == 1)).sum())
    fn = int(((yt == 1) & (pred == 0)).sum())
    tn = int(((yt == 0) & (pred == 0)).sum())
    cm = np.array([[tn, fp], [fn, tp]], dtype=np.int64)
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    f1 = _safe_div(2.0 * prec * rec, prec + rec)
    acc = _safe_div(tp + tn, n)
    kappa = _compute_cohen_kappa_from_matrix(cm)
    auroc = _compute_auroc(yt, yp)
    auprc = _compute_auprc(yt, yp)
    return {
        "n_sentences": n,
        "n_pos": int(tp + fn),
        "n_neg": int(tn + fp),
        "n_pred_pos": int(tp + fp),
        "threshold": round(float(threshold), 6),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1": round(f1, 6),
        "accuracy": round(acc, 6),
        "cohen_kappa": round(kappa, 6),
        "auroc": round(auroc, 6) if auroc is not None else None,
        "auprc": round(auprc, 6) if auprc is not None else None,
    }


def compute_selective_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    confidences: Sequence[float],
    tau: float,
    labels: Sequence[str],
) -> dict[str, Any]:
    """Compute selective accuracy, selective error, selective macro-F1, and coverage at threshold `tau`."""
    n_total = len(y_true)
    if n_total == 0:
        return {
            "tau": round(float(tau), 6),
            "n_total": 0,
            "n_accepted": 0,
            "coverage": 0.0,
            "selective_accuracy": None,
            "selective_error": None,
            "selective_macro_f1": None,
        }
    acc_true: list[str] = []
    acc_pred: list[str] = []
    for yt, yp, conf in zip(y_true, y_pred, confidences):
        if float(conf) >= float(tau):
            acc_true.append(yt)
            acc_pred.append(yp)
    n_acc = len(acc_true)
    cov = n_acc / float(n_total)
    if n_acc == 0:
        return {
            "tau": round(float(tau), 6),
            "n_total": n_total,
            "n_accepted": 0,
            "coverage": 0.0,
            "selective_accuracy": None,
            "selective_error": None,
            "selective_macro_f1": None,
        }
    mc = compute_multiclass_metrics(acc_true, acc_pred, labels)
    return {
        "tau": round(float(tau), 6),
        "n_total": n_total,
        "n_accepted": n_acc,
        "coverage": round(cov, 6),
        "selective_accuracy": mc["accuracy"],
        "selective_error": round(1.0 - mc["accuracy"], 6),
        "selective_macro_f1": mc["macro_f1"],
    }


def bootstrap_ci(
    n_items: int,
    stat_fn: Callable[[list[int]], float | None],
    *,
    n_draws: int = 2000,
    seed: int = 202601,
    cluster_ids: Sequence[str] | None = None,
) -> list[float] | None:
    """Deterministic 2,000-draw percentile 95% CI (document-cluster if cluster_ids given)."""
    if n_items <= 0 or n_draws <= 0:
        return None
    rng = np.random.default_rng(seed)
    vals: list[float] = []
    if cluster_ids is not None:
        groups: dict[str, list[int]] = defaultdict(list)
        for idx, cid in enumerate(cluster_ids):
            groups[str(cid)].append(idx)
        cluster_list = [groups[k] for k in sorted(groups.keys())]
        n_clusters = len(cluster_list)
        if n_clusters == 0:
            return None
        for _ in range(n_draws):
            sampled_c = rng.integers(0, n_clusters, size=n_clusters)
            idxs: list[int] = []
            for ci in sampled_c:
                idxs.extend(cluster_list[int(ci)])
            v = stat_fn(idxs)
            if v is not None and not math.isnan(v):
                vals.append(float(v))
    else:
        for _ in range(n_draws):
            idxs = rng.integers(0, n_items, size=n_items).tolist()
            v = stat_fn(idxs)
            if v is not None and not math.isnan(v):
                vals.append(float(v))
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return [round(float(lo), 6), round(float(hi), 6)]


def _bootstrap_multiclass_cis(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
    *,
    n_draws: int,
    seed: int,
    cluster_ids: Sequence[str] | None,
) -> dict[str, list[float] | None]:
    """Vectorized fast bootstrap 95% CIs for multiclass accuracy, macro-F1, and Cohen's kappa."""
    n = len(y_true)
    if n == 0 or n_draws <= 0:
        return {"accuracy_ci95": None, "macro_f1_ci95": None, "cohen_kappa_ci95": None}

    eval_labels = list(labels)
    all_seen = list(eval_labels)
    seen_set = set(all_seen)
    for lbl in y_pred:
        if lbl not in seen_set:
            all_seen.append(lbl)
            seen_set.add(lbl)
    k = len(all_seen)
    eval_k = len(eval_labels)
    idx_map = {lbl: i for i, lbl in enumerate(all_seen)}
    yt_arr = np.array([idx_map[y] for y in y_true], dtype=np.int64)
    yp_arr = np.array([idx_map[y] for y in y_pred], dtype=np.int64)
    pair_codes = yt_arr * k + yp_arr

    rng = np.random.default_rng(seed)
    if cluster_ids is not None:
        groups: dict[str, list[int]] = defaultdict(list)
        for idx, cid in enumerate(cluster_ids):
            groups[str(cid)].append(idx)
        keys = sorted(groups.keys())
        n_c = len(keys)
        cluster_cms = np.zeros((n_c, k * k), dtype=np.int64)
        for ci, key in enumerate(keys):
            codes = pair_codes[groups[key]]
            cluster_cms[ci] = np.bincount(codes, minlength=k * k)
        weights = rng.multinomial(n_c, np.full(n_c, 1.0 / n_c), size=n_draws)
        cms = (weights @ cluster_cms).reshape(n_draws, k, k)
    else:
        cms = np.zeros((n_draws, k, k), dtype=np.int64)
        for d in range(n_draws):
            samp = rng.integers(0, n, size=n)
            cms[d] = np.bincount(pair_codes[samp], minlength=k * k).reshape(k, k)

    totals = cms.sum(axis=(1, 2)).astype(np.float64)
    valid = totals > 0
    diag = np.diagonal(cms, axis1=1, axis2=2).astype(np.float64)
    accs = np.where(valid, diag.sum(axis=1) / np.maximum(totals, 1.0), 0.0)

    row_sums = cms.sum(axis=2).astype(np.float64)
    col_sums = cms.sum(axis=1).astype(np.float64)
    pe = (row_sums * col_sums).sum(axis=1) / np.maximum(totals * totals, 1.0)
    kappas = np.where(np.abs(1.0 - pe) > 1e-12, (accs - pe) / np.maximum(1.0 - pe, 1e-12), 0.0)

    # Macro-F1 over eval_labels (0..eval_k-1) with positive support in each draw
    tp_e = diag[:, :eval_k]
    sup_e = row_sums[:, :eval_k]
    pred_e = col_sums[:, :eval_k]
    denom_e = sup_e + pred_e
    f1_e = np.where(denom_e > 0, 2.0 * tp_e / np.maximum(denom_e, 1.0), 0.0)
    has_sup = sup_e > 0
    sup_cnt = has_sup.sum(axis=1)
    macro_f1s = np.where(sup_cnt > 0, (f1_e * has_sup).sum(axis=1) / np.maximum(sup_cnt, 1.0), 0.0)

    def _pct(arr: np.ndarray) -> list[float]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [round(float(lo), 6), round(float(hi), 6)]

    return {
        "accuracy_ci95": _pct(accs),
        "macro_f1_ci95": _pct(macro_f1s),
        "cohen_kappa_ci95": _pct(kappas),
    }


def _bootstrap_binary_cis(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    threshold: float,
    *,
    n_draws: int,
    seed: int,
    cluster_ids: Sequence[str] | None,
) -> dict[str, list[float] | None]:
    """Fast deterministic bootstrap 95% CIs for binary F1, precision, recall, kappa, AUROC, AUPRC."""
    n = len(y_true)
    if n == 0 or n_draws <= 0:
        return {
            "f1_ci95": None,
            "precision_ci95": None,
            "recall_ci95": None,
            "cohen_kappa_ci95": None,
            "auroc_ci95": None,
            "auprc_ci95": None,
        }

    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    pred = (yp >= float(threshold)).astype(np.int64)
    # 0=tn, 1=fp, 2=fn, 3=tp
    codes = yt * 2 + pred

    rng = np.random.default_rng(seed)
    if cluster_ids is not None:
        groups: dict[str, list[int]] = defaultdict(list)
        for idx, cid in enumerate(cluster_ids):
            groups[str(cid)].append(idx)
        keys = sorted(groups.keys())
        n_c = len(keys)
        cluster_counts = np.zeros((n_c, 4), dtype=np.int64)
        cluster_idx_lists = [np.asarray(groups[k], dtype=np.int64) for k in keys]
        for ci, idxs in enumerate(cluster_idx_lists):
            cluster_counts[ci] = np.bincount(codes[idxs], minlength=4)
        weights = rng.multinomial(n_c, np.full(n_c, 1.0 / n_c), size=n_draws)
        counts = weights @ cluster_counts
    else:
        counts = np.zeros((n_draws, 4), dtype=np.int64)
        for d in range(n_draws):
            samp = rng.integers(0, n, size=n)
            counts[d] = np.bincount(codes[samp], minlength=4)

    tn = counts[:, 0].astype(np.float64)
    fp = counts[:, 1].astype(np.float64)
    fn = counts[:, 2].astype(np.float64)
    tp = counts[:, 3].astype(np.float64)
    tot = tn + fp + fn + tp

    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1.0), 0.0)
    rec = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1.0), 0.0)
    f1 = np.where(prec + rec > 0, 2.0 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    po = np.where(tot > 0, (tp + tn) / np.maximum(tot, 1.0), 0.0)
    pe = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / np.maximum(tot * tot, 1.0)
    kappa = np.where(np.abs(1.0 - pe) > 1e-12, (po - pe) / np.maximum(1.0 - pe, 1e-12), 0.0)

    # For AUROC & AUPRC, use a seeded subsample of draws (full n_draws for n<=15k, else 500 draws)
    # Wait: keep exact n_draws if n <= 20000; if huge (>20k), 400 draws keeps runtime fast while accurate.
    rank_draws = n_draws if n <= 20000 else min(n_draws, 400)
    rng_rank = np.random.default_rng(seed + 17)
    aurocs: list[float] = []
    auprcs: list[float] = []
    if cluster_ids is not None:
        for _ in range(rank_draws):
            sampled_c = rng_rank.integers(0, n_c, size=n_c)
            idxs = np.concatenate([cluster_idx_lists[int(ci)] for ci in sampled_c])
            a = _compute_auroc(yt[idxs], yp[idxs])
            p = _compute_auprc(yt[idxs], yp[idxs])
            if a is not None:
                aurocs.append(a)
            if p is not None:
                auprcs.append(p)
    else:
        for _ in range(rank_draws):
            idxs = rng_rank.integers(0, n, size=n)
            a = _compute_auroc(yt[idxs], yp[idxs])
            p = _compute_auprc(yt[idxs], yp[idxs])
            if a is not None:
                aurocs.append(a)
            if p is not None:
                auprcs.append(p)

    def _pct(arr: np.ndarray | list[float]) -> list[float] | None:
        if len(arr) == 0:
            return None
        lo, hi = np.percentile(np.asarray(arr, dtype=np.float64), [2.5, 97.5])
        return [round(float(lo), 6), round(float(hi), 6)]

    return {
        "f1_ci95": _pct(f1),
        "precision_ci95": _pct(prec),
        "recall_ci95": _pct(rec),
        "cohen_kappa_ci95": _pct(kappa),
        "auroc_ci95": _pct(aurocs),
        "auprc_ci95": _pct(auprcs),
    }


# ---------------------------------------------------------------------------
# Zero-Raw-Text Schema Guard
# ---------------------------------------------------------------------------


def validate_no_raw_text(payload: Any, *, _path: str = "root") -> None:
    """Raise ValueError if payload contains any forbidden raw-text keys or long prose strings."""
    if isinstance(payload, dict):
        for k, v in payload.items():
            k_low = str(k).lower()
            if k_low in FORBIDDEN_RAW_TEXT_KEYS:
                raise ValueError(f"Forbidden raw-text key '{k}' at {_path}")
            validate_no_raw_text(v, _path=f"{_path}.{k}")
    elif isinstance(payload, list):
        for idx, item in enumerate(payload):
            validate_no_raw_text(item, _path=f"{_path}[{idx}]")
    elif isinstance(payload, str):
        if len(payload) > 500:
            raise ValueError(f"Suspiciously long string ({len(payload)} chars) at {_path}")


# ---------------------------------------------------------------------------
# Corpus Download Helper (CLI --download)
# ---------------------------------------------------------------------------


def download_corpora(data_dir: Path) -> dict[str, str]:
    """Download public benchmark corpora into gitignored `data_dir`."""
    data_dir.mkdir(parents=True, exist_ok=True)
    status: dict[str, str] = {}
    git_repos = {
        "mulms_az": "https://github.com/boschresearch/mulms-az-codi2023.git",
        "csabstruct": "https://github.com/allenai/sequential_sentence_classification.git",
        "pei_jurgens": "https://github.com/Jiaxin-Pei/Certainty-in-Science-Communication.git",
        "mscinli": "https://github.com/msadat3/MSciNLI.git",
        "multicite": "https://github.com/allenai/multicite.git",
        "yu_2019": "https://github.com/junwang4/causal-language-use-in-science.git",
    }
    for name, url in git_repos.items():
        dest = data_dir / name
        if dest.exists():
            status[name] = "present"
            continue
        res = subprocess.run(
            ["git", "clone", "--depth", "1", url, str(dest)],
            capture_output=True,
            text=True,
            check=False,
        )
        status[name] = "downloaded" if res.returncode == 0 else f"failed: {res.stderr.strip()[:120]}"

    # MSciNLI human dev/test from HF
    mscinli_dir = data_dir / "mscinli"
    mscinli_dir.mkdir(parents=True, exist_ok=True)
    for split in ("dev.jsonl", "test.jsonl"):
        fp = mscinli_dir / split
        if not fp.exists():
            urllib.request.urlretrieve(
                f"https://huggingface.co/datasets/sadat2307/MSciNLI/resolve/main/{split}",
                fp,
            )

    # ART/CoreSC tarball
    art_dir = data_dir / "art_coresc"
    art_dir.mkdir(parents=True, exist_ok=True)
    if not (art_dir / "ART_Corpus").exists():
        tgz = art_dir / "ART_Corpus.tar.gz"
        if not tgz.exists():
            urllib.request.urlretrieve(
                "https://www.aber.ac.uk/en/media/departmental/computerscience/cb/art/gz/ART_Corpus.tar.gz",
                tgz,
            )
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(art_dir)
    status["art_coresc"] = "present"

    # BioScope direct XMLs
    bio_dir = data_dir / "bioscope"
    bio_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("abstracts_pmid.xml", "full_papers.xml"):
        fp = bio_dir / fname
        if not fp.exists():
            urllib.request.urlretrieve(
                f"https://rgai.inf.u-szeged.hu/sites/rgai.inf.u-szeged.hu/files/{fname}",
                fp,
            )
    status["bioscope"] = "present"
    return status


# ---------------------------------------------------------------------------
# Predictor Wrapper (PyTorch GPU v1 Checkpoint with Batched Helpers)
# ---------------------------------------------------------------------------


class V1TorchPredictor:
    """Read-only wrapper around `/work/embed-write/output/hf-rhetorical-moves-v1/`."""

    def __init__(self, model_dir: Path, device: str = "cuda", batch_size: int = 32) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.model_dir = Path(model_dir)
        self.batch_size = int(batch_size)
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        dtype = torch.bfloat16 if (self.device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        self.dtype = dtype

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self.model = AutoModel.from_pretrained(
            str(self.model_dir),
            trust_remote_code=True,
            local_files_only=True,
        )
        self.model.to(device=self.device, dtype=dtype)
        self.model.eval()

        cal_path = self.model_dir / "calibration.json"
        self.calibration = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else {}
        temps = self.calibration.get("temperatures") or {}
        self.role_temp = float(temps.get("role", 1.0))
        self.mark_temps = {m: float(temps.get(m, 1.0)) for m in MARK_LABELS}
        raw_thr = self.calibration.get("mark_thresholds") or DEFAULT_MARK_THRESHOLDS
        self.mark_thresholds = {m: float(raw_thr.get(m, DEFAULT_MARK_THRESHOLDS[m])) for m in MARK_LABELS}
        ops = self.calibration.get("operating_points") or {}
        self.operating_points = {
            "strict_5pct": float((ops.get("strict_5pct") or {}).get("role_accept_tau", DEFAULT_OPERATING_POINTS["strict_5pct"])),
            "balanced_10pct": float((ops.get("balanced_10pct") or {}).get("role_accept_tau", DEFAULT_OPERATING_POINTS["balanced_10pct"])),
        }

        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def peak_vram_mb(self) -> float | None:
        if self.device != "cuda":
            return None
        return round(float(self._torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)

    def predict(
        self,
        inputs: list[str] | list[list[str]],
        heading: str | None = None,
        operating_point: str = "strict_5pct",
    ) -> list[dict[str, Any]]:
        return self.model.predict(
            inputs,
            tokenizer=self.tokenizer,
            heading=heading,
            operating_point=operating_point,
        )

    def _decode_row(self, r_row: Sequence[float], m_row: Sequence[float]) -> dict[str, Any]:
        # Temperature-scaled softmax for roles
        t_r = max(self.role_temp, 1e-6)
        scaled = [float(v) / t_r for v in r_row]
        mx = max(scaled)
        exps = [math.exp(v - mx) for v in scaled]
        denom = sum(exps) or 1.0
        r_probs = [e / denom for e in exps]
        best_i = max(range(len(r_probs)), key=lambda i: r_probs[i])
        best_conf = float(r_probs[best_i])
        marks_out: dict[str, dict[str, Any]] = {}
        for m_i, m_name in enumerate(MARK_LABELS):
            t_m = max(self.mark_temps[m_name], 1e-6)
            z = float(m_row[m_i]) / t_m
            if z >= 0:
                m_prob = 1.0 / (1.0 + math.exp(-z))
            else:
                ez = math.exp(z)
                m_prob = ez / (1.0 + ez)
            thr = self.mark_thresholds[m_name]
            marks_out[m_name] = {
                "probability": round(m_prob, 6),
                "active": bool(m_prob >= thr),
                "threshold": round(thr, 6),
            }
        return {
            "role": {
                "label": str(ROLE_LABELS[best_i]),
                "confidence": round(best_conf, 6),
                "accepted": bool(best_conf >= self.operating_points["strict_5pct"]),
                "probabilities": {lbl: round(float(p), 6) for lbl, p in zip(ROLE_LABELS, r_probs)},
            },
            "marks": marks_out,
        }

    def predict_independent_sentences(self, sentences: Sequence[str]) -> list[dict[str, Any]]:
        """Batched independent single-sentence inference (zero cross-sentence context leakage)."""
        torch = self._torch
        cls_id = int(self.tokenizer.cls_token_id if self.tokenizer.cls_token_id is not None else 50281)
        sep_id = int(self.tokenizer.sep_token_id if self.tokenizer.sep_token_id is not None else 50282)
        pad_id = int(self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 50283)
        max_len = 512
        results: list[dict[str, Any]] = []

        with torch.inference_mode():
            for start_i in range(0, len(sentences), self.batch_size):
                batch_sents = sentences[start_i : start_i + self.batch_size]
                encoded = [
                    self.tokenizer.encode(s, add_special_tokens=False)[: max_len - 2]
                    for s in batch_sents
                ]
                seqs = [[cls_id] + ids + [sep_id] for ids in encoded]
                max_seq = max(len(s) for s in seqs)
                input_ids = torch.full((len(seqs), max_seq), pad_id, dtype=torch.long, device=self.device)
                attn_mask = torch.zeros((len(seqs), max_seq), dtype=torch.long, device=self.device)
                span_starts = torch.full((len(seqs), 1), 1, dtype=torch.long, device=self.device)
                span_ends = torch.zeros((len(seqs), 1), dtype=torch.long, device=self.device)
                for b, seq in enumerate(seqs):
                    L = len(seq)
                    input_ids[b, :L] = torch.tensor(seq, dtype=torch.long, device=self.device)
                    attn_mask[b, :L] = 1
                    span_ends[b, 0] = max(1, L - 1)
                out = self.model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    span_starts=span_starts,
                    span_ends=span_ends,
                    return_dict=True,
                )
                r_logits = out.role_logits[:, 0, :].float().cpu().tolist()
                m_logits = out.mark_logits[:, 0, :].float().cpu().tolist()
                for r_row, m_row in zip(r_logits, m_logits):
                    results.append(self._decode_row(r_row, m_row))
        return results

    def predict_sentence_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[dict[str, Any]]:
        """Batched 2-sentence pair inference `[CLS] s1 [SEP] s2 [SEP]`, returning prediction on s2."""
        torch = self._torch
        cls_id = int(self.tokenizer.cls_token_id if self.tokenizer.cls_token_id is not None else 50281)
        sep_id = int(self.tokenizer.sep_token_id if self.tokenizer.sep_token_id is not None else 50282)
        pad_id = int(self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 50283)
        max_half = 250
        results: list[dict[str, Any]] = []

        with torch.inference_mode():
            for start_i in range(0, len(pairs), self.batch_size):
                batch_pairs = pairs[start_i : start_i + self.batch_size]
                seqs: list[list[int]] = []
                starts_list: list[list[int]] = []
                ends_list: list[list[int]] = []
                for s1, s2 in batch_pairs:
                    id1 = self.tokenizer.encode(s1, add_special_tokens=False)[:max_half]
                    id2 = self.tokenizer.encode(s2, add_special_tokens=False)[:max_half]
                    s1_start = 1
                    s1_end = 1 + len(id1)
                    s2_start = s1_end + 1
                    s2_end = s2_start + len(id2)
                    seqs.append([cls_id] + id1 + [sep_id] + id2 + [sep_id])
                    starts_list.append([s1_start, s2_start])
                    ends_list.append([s1_end, s2_end])
                max_seq = max(len(s) for s in seqs)
                input_ids = torch.full((len(seqs), max_seq), pad_id, dtype=torch.long, device=self.device)
                attn_mask = torch.zeros((len(seqs), max_seq), dtype=torch.long, device=self.device)
                for b, seq in enumerate(seqs):
                    L = len(seq)
                    input_ids[b, :L] = torch.tensor(seq, dtype=torch.long, device=self.device)
                    attn_mask[b, :L] = 1
                span_starts = torch.tensor(starts_list, dtype=torch.long, device=self.device)
                span_ends = torch.tensor(ends_list, dtype=torch.long, device=self.device)
                out = self.model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    span_starts=span_starts,
                    span_ends=span_ends,
                    return_dict=True,
                )
                r_logits = out.role_logits[:, 1, :].float().cpu().tolist()
                m_logits = out.mark_logits[:, 1, :].float().cpu().tolist()
                for r_row, m_row in zip(r_logits, m_logits):
                    results.append(self._decode_row(r_row, m_row))
        return results


def _predict_independent(predictor: Any, sentences: Sequence[str]) -> list[dict[str, Any]]:
    if hasattr(predictor, "predict_independent_sentences"):
        return predictor.predict_independent_sentences(sentences)
    return [predictor.predict([s])[0] for s in sentences]


def _predict_pairs(predictor: Any, pairs: Sequence[tuple[str, str]]) -> list[dict[str, Any]]:
    if hasattr(predictor, "predict_sentence_pairs"):
        return predictor.predict_sentence_pairs(pairs)
    return [predictor.predict([s1, s2])[1] for s1, s2 in pairs]


def _get_operating_points(predictor: Any) -> dict[str, float]:
    return dict(getattr(predictor, "operating_points", DEFAULT_OPERATING_POINTS))


def _get_mark_threshold(predictor: Any, mark: str) -> float:
    thrs = getattr(predictor, "mark_thresholds", DEFAULT_MARK_THRESHOLDS)
    return float(thrs.get(mark, DEFAULT_MARK_THRESHOLDS[mark]))


def _evaluate_role_predictions(
    y_true: Sequence[str],
    preds: Sequence[dict[str, Any]],
    mapped_labels: Sequence[str],
    *,
    operating_points: dict[str, float],
    n_bootstrap: int,
    seed: int,
    cluster_ids: Sequence[str] | None,
) -> dict[str, Any]:
    raw_pred_labels = [p["role"]["label"] for p in preds]
    raw_confs = [float(p["role"]["confidence"]) for p in preds]
    collapsed_pred_labels = [
        argmax_restricted(p["role"]["probabilities"], mapped_labels) for p in preds
    ]
    # Collapsed confidence = probability mass of winning mapped class divided by total mapped mass
    collapsed_confs: list[float] = []
    for p, c_lbl in zip(preds, collapsed_pred_labels):
        probs = p["role"]["probabilities"]
        sub_mass = sum(float(probs.get(lbl, 0.0)) for lbl in mapped_labels)
        collapsed_confs.append(float(probs.get(c_lbl, 0.0)) / sub_mass if sub_mass > 0 else 0.0)

    strict = compute_multiclass_metrics(y_true, raw_pred_labels, mapped_labels)
    strict.update(
        _bootstrap_multiclass_cis(
            y_true, raw_pred_labels, mapped_labels, n_draws=n_bootstrap, seed=seed, cluster_ids=cluster_ids
        )
    )
    collapsed = compute_multiclass_metrics(y_true, collapsed_pred_labels, mapped_labels)
    collapsed.update(
        _bootstrap_multiclass_cis(
            y_true, collapsed_pred_labels, mapped_labels, n_draws=n_bootstrap, seed=seed + 1, cluster_ids=cluster_ids
        )
    )

    selective_strict = {
        op_name: compute_selective_metrics(y_true, raw_pred_labels, raw_confs, tau, mapped_labels)
        for op_name, tau in operating_points.items()
    }
    selective_collapsed = {
        op_name: compute_selective_metrics(y_true, collapsed_pred_labels, raw_confs, tau, mapped_labels)
        for op_name, tau in operating_points.items()
    }
    return {
        "n_sentences": len(y_true),
        "n_docs": len(set(cluster_ids)) if cluster_ids is not None else None,
        "bootstrap_unit": "document_cluster" if cluster_ids is not None else "sentence",
        "bootstrap_draws": n_bootstrap,
        "mapped_roles": list(mapped_labels),
        "not_evaluable_roles": not_evaluable_roles(mapped_labels),
        "class_counts": dict(Counter(y_true)),
        "strict_uncollapsed": strict,
        "collapsed_mapped_subset": collapsed,
        "selective_strict": selective_strict,
        "selective_collapsed": selective_collapsed,
    }


def _evaluate_binary_mark(
    y_true: Sequence[int],
    preds: Sequence[dict[str, Any]],
    mark_name: str,
    *,
    threshold: float,
    n_bootstrap: int,
    seed: int,
    cluster_ids: Sequence[str] | None,
) -> dict[str, Any]:
    y_prob = [float(p["marks"][mark_name]["probability"]) for p in preds]
    res = compute_binary_metrics(y_true, y_prob, threshold=threshold)
    res.update(
        _bootstrap_binary_cis(
            y_true, y_prob, threshold, n_draws=n_bootstrap, seed=seed, cluster_ids=cluster_ids
        )
    )
    res["n_docs"] = len(set(cluster_ids)) if cluster_ids is not None else None
    res["bootstrap_unit"] = "document_cluster" if cluster_ids is not None else "sentence"
    res["bootstrap_draws"] = n_bootstrap
    return res


# ---------------------------------------------------------------------------
# Per-Corpus Evaluators (1..8)
# ---------------------------------------------------------------------------


def evaluate_mulms_az(
    data_dir: Path,
    predictor: Any,
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    xmi_dir = data_dir / "mulms_az" / "data" / "mulms_corpus" / "xmi"
    xmi_files = sorted(xmi_dir.glob("*.xmi"))
    if not xmi_files:
        return {"status": "unavailable", "reason": f"No XMI files found under {xmi_dir}"}

    role_y_true: list[str] = []
    role_preds: list[dict[str, Any]] = []
    role_doc_ids: list[str] = []

    concl_y_true: list[int] = []
    meas_y_true: list[int] = []
    all_mark_preds: list[dict[str, Any]] = []
    all_doc_ids: list[str] = []

    n_total_spans = 0
    n_multi_zone_excluded = 0
    n_conclusion_only = 0

    for fp in xmi_files:
        doc_id = fp.stem
        tree = ET.parse(fp)
        sofa_text = ""
        by_span: dict[tuple[int, int], set[str]] = defaultdict(set)
        for elem in tree.iter():
            tag = elem.tag.split("}")[-1]
            if tag == "Sofa" and "sofaString" in elem.attrib:
                sofa_text = elem.attrib["sofaString"]
            elif tag == "MatSci_Sentence":
                ci = elem.attrib.get("ContentInformation")
                if ci and ci != "None":
                    b = int(elem.attrib["begin"])
                    e = int(elem.attrib["end"])
                    by_span[(b, e)].add(ci)
        if not sofa_text or not by_span:
            continue
        ordered_spans = sorted(by_span.keys())
        sentences: list[str] = []
        span_tags: list[set[str]] = []
        for b, e in ordered_spans:
            txt = _WS_RE.sub(" ", sofa_text[b:e]).strip()
            if txt:
                sentences.append(txt)
                span_tags.append(by_span[(b, e)])
        if not sentences:
            continue
        preds = predictor.predict(sentences)
        if len(preds) != len(sentences):
            raise RuntimeError(f"MuLMS-AZ prediction count mismatch in {doc_id}: {len(preds)} vs {len(sentences)}")
        for tags, pred in zip(span_tags, preds):
            n_total_spans += 1
            all_mark_preds.append(pred)
            all_doc_ids.append(doc_id)
            concl_y_true.append(1 if "Conclusion" in tags else 0)
            meas_y_true.append(1 if "MEASUREMENT" in tags else 0)

            mapped = map_mulms_labels(tags)
            if mapped is not None:
                role_y_true.append(mapped)
                role_preds.append(pred)
                role_doc_ids.append(doc_id)
            else:
                zones = {MULMS_TOP_ZONE_COLLAPSE[t] for t in tags if t in MULMS_TOP_ZONE_COLLAPSE}
                if zones == {"Conclusion"}:
                    n_conclusion_only += 1
                elif len(zones) > 1:
                    n_multi_zone_excluded += 1

    mapped_labels = sorted(set(MULMS_ROLE_MAP.values()))
    role_res = _evaluate_role_predictions(
        role_y_true,
        role_preds,
        mapped_labels,
        operating_points=_get_operating_points(predictor),
        n_bootstrap=n_bootstrap,
        seed=seed,
        cluster_ids=role_doc_ids,
    )
    concl_res = _evaluate_binary_mark(
        concl_y_true,
        all_mark_preds,
        "states_own_conclusion",
        threshold=_get_mark_threshold(predictor, "states_own_conclusion"),
        n_bootstrap=n_bootstrap,
        seed=seed + 10,
        cluster_ids=all_doc_ids,
    )
    meas_res = _evaluate_binary_mark(
        meas_y_true,
        all_mark_preds,
        "quantified",
        threshold=_get_mark_threshold(predictor, "quantified"),
        n_bootstrap=n_bootstrap,
        seed=seed + 20,
        cluster_ids=all_doc_ids,
    )
    return {
        "status": "evaluated",
        "suite": "primary_redistributable",
        "license": "CC BY-SA 4.0",
        "n_docs": len(xmi_files),
        "n_total_labeled_spans": n_total_spans,
        "n_single_zone_role_evaluable": len(role_y_true),
        "n_multi_zone_excluded_from_role": n_multi_zone_excluded,
        "n_conclusion_only_excluded_from_role": n_conclusion_only,
        "mapping": dict(MULMS_ROLE_MAP),
        "hierarchy_collapse": dict(MULMS_TOP_ZONE_COLLAPSE),
        "roles": role_res,
        "marks": {
            "states_own_conclusion_from_Conclusion": concl_res,
            "quantified_from_MEASUREMENT": meas_res,
        },
    }


def evaluate_csabstruct(
    data_dir: Path,
    predictor: Any,
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    cs_dir = data_dir / "csabstruct" / "data" / "CSAbstruct"
    test_fp = cs_dir / "test.jsonl"
    if not test_fp.exists():
        return {"status": "unavailable", "reason": f"Missing {test_fp}"}

    mapped_labels = sorted(set(CSABSTRUCT_ROLE_MAP.values()))
    out: dict[str, Any] = {
        "status": "evaluated",
        "suite": "primary_redistributable",
        "license": "Apache-2.0",
        "mapping": dict(CSABSTRUCT_ROLE_MAP),
    }
    for split_name in ("test", "dev"):
        fp = cs_dir / f"{split_name}.jsonl"
        if not fp.exists():
            continue
        y_true: list[str] = []
        preds: list[dict[str, Any]] = []
        doc_ids: list[str] = []
        with fp.open(encoding="utf-8") as f:
            for line_idx, line in enumerate(f):
                row = json.loads(line)
                sents = [s.strip() for s in row.get("sentences", []) if s and s.strip()]
                lbls = row.get("labels", [])
                if not sents or len(sents) != len(lbls):
                    continue
                # Upstream CSAbstruct JSONL sets abstract_id=0 on every line; each line is one abstract.
                doc_id = f"{split_name}_{line_idx}"
                doc_preds = predictor.predict(sents)
                for lbl, pred in zip(lbls, doc_preds):
                    mapped = map_csabstruct_label(lbl)
                    if mapped is not None:
                        y_true.append(mapped)
                        preds.append(pred)
                        doc_ids.append(doc_id)
        out[split_name] = _evaluate_role_predictions(
            y_true,
            preds,
            mapped_labels,
            operating_points=_get_operating_points(predictor),
            n_bootstrap=n_bootstrap,
            seed=seed + (0 if split_name == "test" else 100),
            cluster_ids=doc_ids,
        )
    return out


def evaluate_pei_jurgens(
    data_dir: Path,
    predictor: Any,
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    pj_dir = data_dir / "pei_jurgens" / "data" / "annotated_data"
    sent_fp = pj_dir / "sentence-level-certainty.jsonl"
    asp_fp = pj_dir / "aspect-level-certainty.jsonl"
    if not sent_fp.exists() and not asp_fp.exists():
        return {"status": "unavailable", "reason": f"Missing files under {pj_dir}"}

    out: dict[str, Any] = {
        "status": "evaluated",
        "suite": "primary_redistributable",
        "license": "MIT",
        "split_metadata_note": (
            "Released JSONL includes split (train/val/test/ext) but does not include "
            "abstract-vs-news source tags; per-split metrics are reported."
        ),
    }

    if sent_fp.exists():
        srows = [json.loads(line) for line in sent_fp.read_text(encoding="utf-8").splitlines() if line.strip()]
        sents = [_WS_RE.sub(" ", r["finding"]).strip() for r in srows]
        certs = [float(r["sentence-level-certainty"]) for r in srows]
        splits = [str(r.get("split", "unknown")) for r in srows]
        preds = _predict_independent(predictor, sents)
        hedged_thr = _get_mark_threshold(predictor, "hedged")
        y_prob = [float(p["marks"]["hedged"]["probability"]) for p in preds]

        y_primary = [1 if c <= PEI_JURGENS_HEDGED_PRIMARY_LE else 0 for c in certs]
        y_strict = [1 if c < PEI_JURGENS_HEDGED_STRICT_LT else 0 for c in certs]

        primary_res = _evaluate_binary_mark(
            y_primary, preds, "hedged", threshold=hedged_thr, n_bootstrap=n_bootstrap, seed=seed, cluster_ids=None
        )
        strict_res = _evaluate_binary_mark(
            y_strict, preds, "hedged", threshold=hedged_thr, n_bootstrap=n_bootstrap, seed=seed + 5, cluster_ids=None
        )
        spearman_r = _compute_spearman(np.asarray(y_prob, dtype=np.float64), -np.asarray(certs, dtype=np.float64))

        by_split: dict[str, Any] = {}
        for sp in sorted(set(splits)):
            idxs = [i for i, s in enumerate(splits) if s == sp]
            by_split[sp] = compute_binary_metrics(
                [y_primary[i] for i in idxs],
                [y_prob[i] for i in idxs],
                threshold=hedged_thr,
            )

        out["hedged_sentence_certainty"] = {
            "primary_threshold_rule": f"sentence-level-certainty <= {PEI_JURGENS_HEDGED_PRIMARY_LE}",
            "strict_threshold_rule": f"sentence-level-certainty < {PEI_JURGENS_HEDGED_STRICT_LT}",
            "spearman_prob_vs_neg_certainty": round(spearman_r, 6) if spearman_r is not None else None,
            "primary": primary_res,
            "strict_sensitivity": strict_res,
            "by_split_primary": by_split,
        }

    if asp_fp.exists():
        arows = [json.loads(line) for line in asp_fp.read_text(encoding="utf-8").splitlines() if line.strip()]
        asents = [_WS_RE.sub(" ", r["finding"]).strip() for r in arows]
        y_num = [1 if str((r.get("aspect-level-certainty") or {}).get("Number", "NotPresent")) != "NotPresent" else 0 for r in arows]
        apreds = _predict_independent(predictor, asents)
        q_thr = _get_mark_threshold(predictor, "quantified")
        out["quantified_aspect_number"] = {
            "mapping_rule": "aspect-level-certainty.Number != 'NotPresent'",
            "metrics": _evaluate_binary_mark(
                y_num, apreds, "quantified", threshold=q_thr, n_bootstrap=n_bootstrap, seed=seed + 20, cluster_ids=None
            ),
        }

    return out


def evaluate_mscinli(
    data_dir: Path,
    predictor: Any,
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    ms_dir = data_dir / "mscinli"
    test_fp = ms_dir / "test.jsonl"
    dev_fp = ms_dir / "dev.jsonl"
    if not test_fp.exists() and not dev_fp.exists():
        return {"status": "unavailable", "reason": f"Missing human dev/test JSONL under {ms_dir}"}

    out: dict[str, Any] = {
        "status": "evaluated",
        "suite": "primary_redistributable",
        "license": "CC BY-SA 4.0",
        "splits_policy": "human-annotated dev/test ONLY (distantly supervised train excluded)",
        "input_framing": "2-sentence paragraph [sentence1, sentence2]; marks scored on index 1 (sentence2 hypothesis)",
    }
    comp_thr = _get_mark_threshold(predictor, "comparative_or_contrastive")
    caus_thr = _get_mark_threshold(predictor, "causal_or_explanatory")

    for split_name, fp, s_off in (("test", test_fp, 0), ("dev", dev_fp, 50)):
        if not fp.exists():
            continue
        rows = [json.loads(line) for line in fp.read_text(encoding="utf-8").splitlines() if line.strip()]
        pairs = [
            (_WS_RE.sub(" ", r["sentence1"]).strip(), _WS_RE.sub(" ", r["sentence2"]).strip())
            for r in rows
        ]
        preds = _predict_pairs(predictor, pairs)
        labels = [str(r.get("label", "")).strip().lower() for r in rows]
        y_contrast = [1 if lbl == "contrasting" else 0 for lbl in labels]
        y_reason = [1 if lbl == "reasoning" else 0 for lbl in labels]

        out[split_name] = {
            "n_pairs": len(rows),
            "label_counts": dict(Counter(labels)),
            "comparative_or_contrastive_from_CONTRASTING": _evaluate_binary_mark(
                y_contrast,
                preds,
                "comparative_or_contrastive",
                threshold=comp_thr,
                n_bootstrap=n_bootstrap,
                seed=seed + s_off,
                cluster_ids=None,
            ),
            "causal_or_explanatory_from_REASONING": _evaluate_binary_mark(
                y_reason,
                preds,
                "causal_or_explanatory",
                threshold=caus_thr,
                n_bootstrap=n_bootstrap,
                seed=seed + s_off + 10,
                cluster_ids=None,
            ),
        }
    return out


def evaluate_art_coresc(
    data_dir: Path,
    predictor: Any,
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    art_root = data_dir / "art_coresc" / "ART_Corpus"
    xml_files = sorted(glob.glob(str(art_root / "ann*" / "*.xml")))
    if not xml_files:
        return {"status": "unavailable", "reason": f"No ART/CoreSC XML files found under {art_root}"}

    role_y_true: list[str] = []
    role_preds: list[dict[str, Any]] = []
    role_doc_ids: list[str] = []

    concl_y_true: list[int] = []
    concl_preds: list[dict[str, Any]] = []
    concl_doc_ids: list[str] = []

    raw_label_counts: Counter[str] = Counter()
    for fp_str in xml_files:
        fp = Path(fp_str)
        doc_id = f"{fp.parent.name}/{fp.stem}"
        try:
            tree = ET.parse(fp)
        except ET.ParseError:
            continue
        sents: list[str] = []
        types: list[str] = []
        for elem in tree.iter():
            if elem.tag.endswith("annotationART"):
                t = elem.attrib.get("type", "").strip()
                txt = _WS_RE.sub(" ", "".join(elem.itertext())).strip()
                if txt and t:
                    sents.append(txt)
                    types.append(t)
        if not sents:
            continue
        preds = predictor.predict(sents)
        if len(preds) != len(sents):
            continue
        for t, pred in zip(types, preds):
            raw_label_counts[t] += 1
            concl_y_true.append(1 if t == "Con" else 0)
            concl_preds.append(pred)
            concl_doc_ids.append(doc_id)
            mapped = map_coresc_label(t)
            if mapped is not None:
                role_y_true.append(mapped)
                role_preds.append(pred)
                role_doc_ids.append(doc_id)

    mapped_labels = sorted(set(CORESC_ROLE_MAP.values()))
    return {
        "status": "evaluated",
        "suite": "local_only_metrics_only",
        "license": "CC BY-NC 3.0 (local-only, zero redistribution)",
        "n_docs": len(set(concl_doc_ids)),
        "n_total_sentences": len(concl_y_true),
        "raw_coresc_counts": dict(raw_label_counts),
        "mapping": dict(CORESC_ROLE_MAP),
        "roles": _evaluate_role_predictions(
            role_y_true,
            role_preds,
            mapped_labels,
            operating_points=_get_operating_points(predictor),
            n_bootstrap=n_bootstrap,
            seed=seed,
            cluster_ids=role_doc_ids,
        ),
        "marks": {
            "states_own_conclusion_from_Con": _evaluate_binary_mark(
                concl_y_true,
                concl_preds,
                "states_own_conclusion",
                threshold=_get_mark_threshold(predictor, "states_own_conclusion"),
                n_bootstrap=n_bootstrap,
                seed=seed + 10,
                cluster_ids=concl_doc_ids,
            )
        },
    }


def evaluate_multicite(
    data_dir: Path,
    predictor: Any,
    *,
    n_bootstrap: int,
    seed: int,
    max_full_docs: int = 250,
) -> dict[str, Any]:
    mc_dir = data_dir / "multicite" / "data"
    full_fp = mc_dir / "full-v20210918.json"
    test_fp = mc_dir / "classification_1_context" / "test.json"
    if not full_fp.exists() and not test_fp.exists():
        return {"status": "unavailable", "reason": f"Missing MultiCite data under {mc_dir}"}

    out: dict[str, Any] = {
        "status": "evaluated",
        "suite": "local_only_metrics_only",
        "license": "CC BY-NC 2.0 (local-only, zero redistribution)",
    }

    if full_fp.exists():
        mc_full = json.loads(full_fp.read_text(encoding="utf-8"))
        paper_keys = sorted(mc_full.keys())
        total_available = len(paper_keys)
        if max_full_docs > 0:
            paper_keys = paper_keys[:max_full_docs]
        y_cite: list[int] = []
        cite_preds: list[dict[str, Any]] = []
        cite_doc_ids: list[str] = []
        for pk in paper_keys:
            entry = mc_full[pk]
            cite_ids: set[str] = set()
            for obj in (entry.get("y") or {}).values():
                cite_ids.update(obj.get("cite_sentences") or [])
            sents: list[str] = []
            flags: list[int] = []
            for item in entry.get("x") or []:
                txt = _WS_RE.sub(" ", _CITE_TAG_RE.sub("", str(item.get("text", "")))).strip()
                if txt:
                    sents.append(txt)
                    flags.append(1 if item.get("sent_id") in cite_ids else 0)
            if not sents:
                continue
            preds = predictor.predict(sents)
            if len(preds) != len(sents):
                continue
            y_cite.extend(flags)
            cite_preds.extend(preds)
            cite_doc_ids.extend([pk] * len(sents))

        out["cites_source_full_text"] = {
            "n_docs_evaluated": len(set(cite_doc_ids)),
            "n_docs_total_available": total_available,
            "sampling_policy": (
                f"first {max_full_docs} sorted papers (deterministic)"
                if max_full_docs > 0 and max_full_docs < total_available
                else "all papers"
            ),
            "metrics": _evaluate_binary_mark(
                y_cite,
                cite_preds,
                "cites_source",
                threshold=_get_mark_threshold(predictor, "cites_source"),
                n_bootstrap=n_bootstrap,
                seed=seed,
                cluster_ids=cite_doc_ids,
            ),
        }

    if test_fp.exists():
        mc_test = json.loads(test_fp.read_text(encoding="utf-8"))
        sents = []
        y_comp: list[int] = []
        for row in mc_test:
            raw_x = row.get("x") or []
            joined = " ".join(raw_x) if isinstance(raw_x, list) else str(raw_x)
            cleaned = _WS_RE.sub(" ", _CITE_TAG_RE.sub("", joined)).strip()
            if not cleaned:
                continue
            y_val = row.get("y", "")
            tokens = set(y_val.split()) if isinstance(y_val, str) else set(y_val)
            sents.append(cleaned)
            y_comp.append(1 if ("similarities" in tokens or "differences" in tokens) else 0)
        preds = _predict_independent(predictor, sents)
        out["comparative_or_contrastive_test"] = {
            "mapping_rule": "'similarities' in y or 'differences' in y (XML <cite> tags stripped)",
            "metrics": _evaluate_binary_mark(
                y_comp,
                preds,
                "comparative_or_contrastive",
                threshold=_get_mark_threshold(predictor, "comparative_or_contrastive"),
                n_bootstrap=n_bootstrap,
                seed=seed + 20,
                cluster_ids=None,
            ),
        }

    return out


def evaluate_bioscope(
    data_dir: Path,
    predictor: Any,
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    bio_dir = data_dir / "bioscope"
    abs_fp = bio_dir / "abstracts_pmid.xml"
    full_fp = bio_dir / "full_papers.xml"
    if not abs_fp.exists() and not full_fp.exists():
        return {"status": "unavailable", "reason": f"Missing BioScope XMLs under {bio_dir}"}

    hedged_thr = _get_mark_threshold(predictor, "hedged")
    out: dict[str, Any] = {
        "status": "evaluated",
        "suite": "local_only_metrics_only",
        "license": "Research-only (local-only, zero redistribution)",
        "mapping_rule": "hedged = 1 iff sentence contains at least one <cue type='speculation'>",
    }

    all_y: list[int] = []
    all_preds: list[dict[str, Any]] = []
    all_docs: list[str] = []

    for sub_name, fp, s_off in (("abstracts", abs_fp, 0), ("full_papers", full_fp, 30)):
        if not fp.exists():
            continue
        tree = ET.parse(fp)
        sub_y: list[int] = []
        sub_preds: list[dict[str, Any]] = []
        sub_docs: list[str] = []
        for d_idx, doc_elem in enumerate(tree.findall(".//Document")):
            doc_id_elem = doc_elem.find("DocID")
            doc_id = f"{sub_name}:{(doc_id_elem.text.strip() if doc_id_elem is not None and doc_id_elem.text else d_idx)}"
            sents: list[str] = []
            flags: list[int] = []
            for s_elem in doc_elem.findall(".//sentence"):
                txt = _WS_RE.sub(" ", "".join(s_elem.itertext())).strip()
                if not txt:
                    continue
                has_spec = any(c.attrib.get("type") == "speculation" for c in s_elem.findall(".//cue"))
                sents.append(txt)
                flags.append(1 if has_spec else 0)
            if not sents:
                continue
            preds = predictor.predict(sents)
            if len(preds) != len(sents):
                continue
            sub_y.extend(flags)
            sub_preds.extend(preds)
            sub_docs.extend([doc_id] * len(sents))

        out[sub_name] = _evaluate_binary_mark(
            sub_y,
            sub_preds,
            "hedged",
            threshold=hedged_thr,
            n_bootstrap=n_bootstrap,
            seed=seed + s_off,
            cluster_ids=sub_docs,
        )
        all_y.extend(sub_y)
        all_preds.extend(sub_preds)
        all_docs.extend(sub_docs)

    if all_y:
        out["pooled_abstracts_and_full_papers"] = _evaluate_binary_mark(
            all_y,
            all_preds,
            "hedged",
            threshold=hedged_thr,
            n_bootstrap=n_bootstrap,
            seed=seed + 60,
            cluster_ids=all_docs,
        )
    return out


def evaluate_yu_2019(
    data_dir: Path,
    predictor: Any,
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    csv_fp = data_dir / "yu_2019" / "data" / "pubmed_causal_language_use.csv"
    if not csv_fp.exists():
        return {"status": "unavailable", "reason": f"Missing {csv_fp}"}

    with csv_fp.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    sents = [_WS_RE.sub(" ", r["sentence"]).strip() for r in rows]
    raw_labels = [str(r["label"]).strip() for r in rows]
    preds = _predict_independent(predictor, sents)
    caus_thr = _get_mark_threshold(predictor, "causal_or_explanatory")

    y_incl = [int(map_yu_2019_label(lbl, exclude_correlational=False)) for lbl in raw_labels]
    excl_idxs = [i for i, lbl in enumerate(raw_labels) if map_yu_2019_label(lbl, exclude_correlational=True) is not None]
    y_excl = [int(map_yu_2019_label(raw_labels[i], exclude_correlational=True)) for i in excl_idxs]
    preds_excl = [preds[i] for i in excl_idxs]

    return {
        "status": "evaluated",
        "suite": "local_only_metrics_only",
        "license": "Repo GPL-3.0 / PubMed conclusions (local-only, zero redistribution)",
        "raw_label_counts": dict(Counter(raw_labels)),
        "label_legend": {
            "0": "No relationship",
            "1": "Direct causal",
            "2": "Conditional causal",
            "3": "Correlational",
        },
        "correlational_as_negative": _evaluate_binary_mark(
            y_incl,
            preds,
            "causal_or_explanatory",
            threshold=caus_thr,
            n_bootstrap=n_bootstrap,
            seed=seed,
            cluster_ids=None,
        ),
        "correlational_excluded": _evaluate_binary_mark(
            y_excl,
            preds_excl,
            "causal_or_explanatory",
            threshold=caus_thr,
            n_bootstrap=n_bootstrap,
            seed=seed + 10,
            cluster_ids=None,
        ),
    }


# ---------------------------------------------------------------------------
# Top-Level Evaluation Orchestrator
# ---------------------------------------------------------------------------

ALL_CORPORA: tuple[str, ...] = (
    "mulms_az",
    "csabstruct",
    "pei_jurgens",
    "mscinli",
    "art_coresc",
    "multicite",
    "bioscope",
    "yu_2019",
)


def run_evaluation(
    *,
    data_dir: Path,
    predictor: Any,
    corpora: Sequence[str] = ALL_CORPORA,
    n_bootstrap: int = 2000,
    seed: int = 202601,
    max_multicite_docs: int = 250,
    model_path: str = "/work/embed-write/output/hf-rhetorical-moves-v1/",
) -> dict[str, Any]:
    """Run zero-shot evaluation across requested corpora and return schema-validated JSON dict."""
    t0 = time.monotonic()
    results: dict[str, Any] = {}
    for idx, name in enumerate(corpora):
        c_t0 = time.monotonic()
        c_seed = seed + idx * 1000
        if name == "mulms_az":
            res = evaluate_mulms_az(data_dir, predictor, n_bootstrap=n_bootstrap, seed=c_seed)
        elif name == "csabstruct":
            res = evaluate_csabstruct(data_dir, predictor, n_bootstrap=n_bootstrap, seed=c_seed)
        elif name == "pei_jurgens":
            res = evaluate_pei_jurgens(data_dir, predictor, n_bootstrap=n_bootstrap, seed=c_seed)
        elif name == "mscinli":
            res = evaluate_mscinli(data_dir, predictor, n_bootstrap=n_bootstrap, seed=c_seed)
        elif name == "art_coresc":
            res = evaluate_art_coresc(data_dir, predictor, n_bootstrap=n_bootstrap, seed=c_seed)
        elif name == "multicite":
            res = evaluate_multicite(
                data_dir,
                predictor,
                n_bootstrap=n_bootstrap,
                seed=c_seed,
                max_full_docs=max_multicite_docs,
            )
        elif name == "bioscope":
            res = evaluate_bioscope(data_dir, predictor, n_bootstrap=n_bootstrap, seed=c_seed)
        elif name == "yu_2019":
            res = evaluate_yu_2019(data_dir, predictor, n_bootstrap=n_bootstrap, seed=c_seed)
        else:
            raise ValueError(f"Unknown corpus: {name}")
        res["elapsed_seconds"] = round(time.monotonic() - c_t0, 2)
        results[name] = res
        print(
            f"[D214] {name}: status={res.get('status')} ({res['elapsed_seconds']}s)",
            file=sys.stderr,
            flush=True,
        )

    peak_vram = predictor.peak_vram_mb() if hasattr(predictor, "peak_vram_mb") else None
    payload: dict[str, Any] = {
        "schema_version": "d214-v1-human-benchmark-eval-v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": {
            "local_checkpoint_read_only": str(model_path),
            "published_hf_id": "kontitu/rhetorical-moves-modernbert-large",
            "training_basis": "LLM-built dual consensus (gemma-26b + qwen3.8-27b-hq), expert_count=0",
            "evaluation_mode": "zero-shot offline inference (I9)",
            "cost_usd": 0.0,
            "operating_points": _get_operating_points(predictor),
            "mark_thresholds": {m: round(_get_mark_threshold(predictor, m), 6) for m in MARK_LABELS},
        },
        "runtime": {
            "device": getattr(predictor, "device", "mock"),
            "peak_vram_mb": peak_vram,
            "total_elapsed_seconds": round(time.monotonic() - t0, 2),
            "gq_lease_id": os.environ.get("GQ_LEASE_ID"),
        },
        "taxonomy": {
            "role_labels": list(ROLE_LABELS),
            "mark_labels": list(MARK_LABELS),
        },
        "not_evaluable_marks": list(NOT_EVALUABLE_MARKS),
        "not_evaluable_roles_globally": [
            "state_limitation_or_caveat",
            "compare_or_contrast",
            "define_or_classify",
        ],
        "bootstrap_config": {
            "n_draws": int(n_bootstrap),
            "seed": int(seed),
            "ci_level": 0.95,
        },
        "corpora": results,
    }
    validate_no_raw_text(payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/work/embed-write/output/d214-human-benchmarks"),
        help="Gitignored directory holding downloaded external benchmark corpora.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("/work/embed-write/output/hf-rhetorical-moves-v1"),
        help="Read-only local packaged v1 HF checkpoint directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/results/D214-v1-human-benchmark-eval.json"),
        help="Path to write aggregate metrics JSON (zero raw text).",
    )
    parser.add_argument(
        "--corpora",
        nargs="+",
        default=list(ALL_CORPORA),
        choices=list(ALL_CORPORA),
        help="Corpora to evaluate.",
    )
    parser.add_argument("--download", action="store_true", help="Download missing corpora before evaluating.")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=202601)
    parser.add_argument(
        "--max-multicite-docs",
        type=int,
        default=250,
        help="Deterministic cap on MultiCite full-text papers (0 = all 1,193 papers).",
    )
    args = parser.parse_args(argv)

    if args.download:
        dl = download_corpora(args.data_dir)
        print(f"[D214] Download status: {json.dumps(dl)}", file=sys.stderr, flush=True)

    predictor = V1TorchPredictor(args.model_dir, device=args.device, batch_size=args.batch_size)
    payload = run_evaluation(
        data_dir=args.data_dir,
        predictor=predictor,
        corpora=args.corpora,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        max_multicite_docs=args.max_multicite_docs,
        model_path=str(args.model_dir),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[D214] Wrote aggregate results to {args.output}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
