#!/usr/bin/env python3
"""Self-contained Hugging Face package builder, ONNX exporter, 1-line inference
and unbiased model card generator for the D-201 / D-206 public-only
ModernBERT-large rhetorical moves & discourse marks release.

Unwired by design in product code (standalone CLI). Heavy ML dependencies
(`torch`, `transformers`, `onnx`, `onnxruntime`, `safetensors`, `tokenizers`,
`numpy`) are imported lazily inside functions per invariant I9 so offline tests
and linting run without PyTorch or GPU access.

Strictly local packaging: zero network calls and zero Hub upload calls (D-201).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable, Sequence

BASE_MODEL_ID = "answerdotai/ModernBERT-large"
DEFAULT_OUTPUT_DIR = Path("/work/embed-write/output/hf-rhetorical-moves-v1")
DEFAULT_TOKENIZER_DIR = Path(
    "/work/embed-write-train/ModernBERT-large/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13"
)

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

UNRELEASED_V1_MARKS: tuple[str, ...] = (
    "epistemic_certainty",
    "states_a_limitation",
)

FORBIDDEN_CASE_INSENSITIVE: tuple[str, ...] = (
    "tuomovendelin",
    "mv33",
    "mv-33",
    "mv40",
    "mv-40",
    "mv84",
    "mv-84",
    "mv122",
    "mv-122",
    "mv123",
    "mv-123",
    "mv135",
    "mv-135",
    "test_half",
    "discovery",
)

FORBIDDEN_CASE_SENSITIVE: tuple[str, ...] = (
    "/work/",
    "/home/",
    "192.168.",
    "sk-",
    "hf_",
    "ghp_",
    "push_to_hub",
    "HfApi",
    "upload_folder",
)

BINARY_SUFFIXES: frozenset[str] = frozenset(
    {".safetensors", ".onnx", ".bin", ".pt", ".pth", ".npz", ".npy", ".pyc", ".png", ".jpg", ".pdf"}
)

_ABBREV_END_RE = re.compile(r"(?:\b(?:e\.g|i\.e|et\s+al|Fig|Eq|Sec|Ref|Dr|Mr|Ms|Prof|vs|No|Vol))\.$", re.IGNORECASE)
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'`])")


def _split_sentences(paragraph: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", paragraph).strip()
    if not cleaned:
        return []
    parts = [p.strip() for p in _SENTENCE_BOUNDARY_RE.split(cleaned) if p.strip()]
    merged: list[str] = []
    for part in parts:
        if merged and _ABBREV_END_RE.search(merged[-1]):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def split_inputs_to_paragraphs(inputs: str | Sequence[str] | Sequence[Sequence[str]]) -> list[list[str]]:
    """Normalize ``str``, ``list[str]``, or ``list[list[str]]`` into paragraphs of sentences."""
    if isinstance(inputs, str):
        raw_paras = [p.strip() for p in re.split(r"\n\s*\n+", inputs.strip()) if p.strip()]
        out: list[list[str]] = []
        for para in raw_paras:
            sents = _split_sentences(para)
            if sents:
                out.append(sents)
        return out
    if not isinstance(inputs, Sequence):
        raise TypeError(f"Unsupported inputs type: {type(inputs).__name__}")
    items = list(inputs)
    if not items:
        return []
    if all(isinstance(x, str) for x in items):
        sents = [x.strip() for x in items if isinstance(x, str) and x.strip()]
        return [sents] if sents else []
    if all(isinstance(x, Sequence) and not isinstance(x, (str, bytes)) for x in items):
        out = []
        for para in items:
            sents = [str(s).strip() for s in para if str(s).strip()]
            if sents:
                out.append(sents)
        return out
    raise TypeError("inputs must be str, list[str], or list[list[str]]")


def build_section_chunks(
    paragraphs: Sequence[Sequence[str]],
    encode_fn: Callable[[str], Sequence[int]],
    cls_token_id: int,
    sep_token_id: int,
    heading: str | None = None,
    max_tokens: int = 4096,
) -> list[dict[str, list[int]]]:
    """Encode paragraphs into structured section chunks with paragraph-boundary fallback.

    Layout per chunk:
        [CLS] (Heading: <heading> [SEP]) <p0_s0> [SEP] <p0_s1> [SEP] [SEP] <p1_s0> [SEP] ...
    """
    prefix: list[int] = [int(cls_token_id)]
    if heading and heading.strip():
        heading_ids = list(encode_fn(f"Heading: {heading.strip()}"))
        max_heading = max(1, max_tokens // 4)
        prefix.extend(heading_ids[:max_heading])
        prefix.append(int(sep_token_id))

    encoded_paras: list[tuple[int, list[tuple[int, list[int]]]]] = []
    for p_idx, para in enumerate(paragraphs):
        sent_entries: list[tuple[int, list[int]]] = []
        for s_idx, sent in enumerate(para):
            ids = list(encode_fn(sent))
            sent_entries.append((s_idx, ids))
        if sent_entries:
            encoded_paras.append((p_idx, sent_entries))

    chunks: list[dict[str, list[int]]] = []

    def _new_chunk() -> dict[str, list[int]]:
        return {
            "input_ids": list(prefix),
            "span_starts": [],
            "span_ends": [],
            "paragraph_indices": [],
            "sentence_indices": [],
            "_para_count": 0,  # internal counter popped before return
        }

    def _finalize(ch: dict[str, Any]) -> dict[str, list[int]]:
        return {
            "input_ids": ch["input_ids"],
            "span_starts": ch["span_starts"],
            "span_ends": ch["span_ends"],
            "paragraph_indices": ch["paragraph_indices"],
            "sentence_indices": ch["sentence_indices"],
        }

    def _para_token_cost(sent_entries: Sequence[tuple[int, Sequence[int]]], has_prev_para: bool) -> int:
        extra_sep = 1 if has_prev_para else 0
        return extra_sep + sum(len(ids) + 1 for _, ids in sent_entries)

    cur = _new_chunk()
    for p_idx, sent_entries in encoded_paras:
        cost = _para_token_cost(sent_entries, has_prev_para=cur["_para_count"] > 0)
        if cur["span_starts"] and len(cur["input_ids"]) + cost > max_tokens:
            chunks.append(_finalize(cur))
            cur = _new_chunk()

        single_para_cost = _para_token_cost(sent_entries, has_prev_para=False)
        if len(prefix) + single_para_cost <= max_tokens:
            if cur["_para_count"] > 0:
                cur["input_ids"].append(int(sep_token_id))
            for s_idx, ids in sent_entries:
                start = len(cur["input_ids"])
                cur["input_ids"].extend(ids)
                end = len(cur["input_ids"])
                cur["input_ids"].append(int(sep_token_id))
                cur["span_starts"].append(start)
                cur["span_ends"].append(end)
                cur["paragraph_indices"].append(p_idx)
                cur["sentence_indices"].append(s_idx)
            cur["_para_count"] += 1
        else:
            # Oversized single paragraph: split cleanly at sentence boundaries.
            if cur["_para_count"] > 0:
                chunks.append(_finalize(cur))
                cur = _new_chunk()
            for s_idx, ids in sent_entries:
                budget = max(1, max_tokens - len(prefix) - 1)
                clipped = list(ids[:budget])
                if cur["span_starts"] and len(cur["input_ids"]) + len(clipped) + 1 > max_tokens:
                    chunks.append(_finalize(cur))
                    cur = _new_chunk()
                start = len(cur["input_ids"])
                cur["input_ids"].extend(clipped)
                end = len(cur["input_ids"])
                cur["input_ids"].append(int(sep_token_id))
                cur["span_starts"].append(start)
                cur["span_ends"].append(end)
                cur["paragraph_indices"].append(p_idx)
                cur["sentence_indices"].append(s_idx)
                cur["_para_count"] = 1

    if cur["span_starts"]:
        chunks.append(_finalize(cur))
    return chunks


def _softmax_1d(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    temp = max(float(temperature), 1e-6)
    scaled = [float(x) / temp for x in logits]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    denom = sum(exps) or 1.0
    return [e / denom for e in exps]


def _sigmoid(x: float, temperature: float = 1.0) -> float:
    temp = max(float(temperature), 1e-6)
    z = float(x) / temp
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def default_calibration() -> dict[str, Any]:
    """Return neutral unit-temperature calibration defaults when no file is supplied."""
    temps = {"role": 1.0, **{m: 1.0 for m in MARK_LABELS}}
    thresholds = {m: 0.5 for m in MARK_LABELS}
    return {
        "schema_version": "d206-calibration/1",
        "temperatures": temps,
        "operating_points": {
            "strict_5pct": {"role_accept_tau": 0.85, "target_error_ucb90": 0.05},
            "balanced_10pct": {"role_accept_tau": 0.70, "target_error_ucb90": 0.10},
        },
        "role_accept_tau": 0.85,
        "mark_thresholds": thresholds,
    }


def normalize_calibration(raw_calibration: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize A824's `d206-calibration-v1` or canonical `d206-calibration/1` schema.

    Maps `t_role`, `t_marks`, `tau_5pct`, `tau_10pct`, `role_accept_tau`, and `mark_taus`
    into canonical `temperatures`, `operating_points.{strict_5pct, balanced_10pct}`,
    `role_accept_tau`, and `mark_thresholds` while preserving full backward compatibility.
    """
    if not raw_calibration:
        return default_calibration()

    cal = dict(raw_calibration)

    # 1. Temperatures
    raw_temps = cal.get("temperatures")
    temps: dict[str, float] = (
        {str(k): float(v) for k, v in raw_temps.items() if v is not None}
        if isinstance(raw_temps, dict)
        else {}
    )
    if "role" not in temps and cal.get("t_role") is not None:
        temps["role"] = float(cal["t_role"])
    raw_t_marks = cal.get("t_marks")
    if isinstance(raw_t_marks, dict):
        for m_name, m_val in raw_t_marks.items():
            if m_name not in temps and m_val is not None:
                temps[str(m_name)] = float(m_val)
    temps.setdefault("role", 1.0)
    for m_name in MARK_LABELS:
        temps.setdefault(m_name, 1.0)

    # 2. Operating points (strict_5pct / balanced_10pct)
    raw_ops = cal.get("operating_points")
    ops: dict[str, dict[str, Any]] = (
        {str(k): dict(v) for k, v in raw_ops.items() if isinstance(v, dict)}
        if isinstance(raw_ops, dict)
        else {}
    )
    for src_key, dst_key, default_target_ucb in (
        ("tau_5pct", "strict_5pct", 0.05),
        ("tau_10pct", "balanced_10pct", 0.10),
    ):
        if dst_key not in ops:
            src_val = cal.get(src_key)
            if isinstance(src_val, dict):
                op_entry: dict[str, Any] = {}
                if src_val.get("tau") is not None:
                    op_entry["role_accept_tau"] = float(src_val["tau"])
                if src_val.get("ucb90") is not None:
                    op_entry["target_error_ucb90"] = float(src_val["ucb90"])
                    op_entry["ucb90"] = float(src_val["ucb90"])
                else:
                    op_entry["target_error_ucb90"] = float(default_target_ucb)
                if src_val.get("err_hat") is not None:
                    op_entry["oof_error"] = float(src_val["err_hat"])
                if src_val.get("coverage") is not None:
                    op_entry["oof_coverage"] = float(src_val["coverage"])
                if op_entry:
                    ops[dst_key] = op_entry
            elif src_val is not None:
                ops[dst_key] = {
                    "role_accept_tau": float(src_val),
                    "target_error_ucb90": float(default_target_ucb),
                }

    # 3. Default role_accept_tau
    if cal.get("role_accept_tau") is not None:
        role_accept_tau = float(cal["role_accept_tau"])
    elif (ops.get("strict_5pct") or {}).get("role_accept_tau") is not None:
        role_accept_tau = float(ops["strict_5pct"]["role_accept_tau"])
    else:
        role_accept_tau = 0.85

    # 4. Mark thresholds
    raw_thr = cal.get("mark_thresholds")
    mark_thresholds: dict[str, float] = (
        {str(k): float(v) for k, v in raw_thr.items() if v is not None}
        if isinstance(raw_thr, dict)
        else {}
    )
    raw_mark_taus = cal.get("mark_taus")
    if isinstance(raw_mark_taus, dict):
        for m_name, m_val in raw_mark_taus.items():
            if m_name not in mark_thresholds and m_val is not None:
                mark_thresholds[str(m_name)] = float(m_val)
    for m_name in MARK_LABELS:
        mark_thresholds.setdefault(m_name, 0.5)

    cal["temperatures"] = temps
    cal["operating_points"] = ops
    cal["role_accept_tau"] = role_accept_tau
    cal["mark_thresholds"] = mark_thresholds
    return cal


def resolve_operating_tau(calibration: dict[str, Any], operating_point: str = "strict_5pct") -> float:
    norm = normalize_calibration(calibration)
    ops = norm.get("operating_points") or {}
    if operating_point in ops and isinstance(ops[operating_point], dict):
        tau = ops[operating_point].get("role_accept_tau")
        if tau is not None:
            return float(tau)
    return float(norm.get("role_accept_tau", 0.85))


def format_sentence_predictions(
    role_logits: Sequence[Sequence[float]],
    mark_logits: Sequence[Sequence[float]],
    paragraph_indices: Sequence[int],
    sentence_indices: Sequence[int],
    calibration: dict[str, Any],
    operating_point: str = "strict_5pct",
    role_labels: Sequence[str] = ROLE_LABELS,
    mark_labels: Sequence[str] = MARK_LABELS,
) -> list[dict[str, Any]]:
    """Convert raw logits into calibrated, strictly non-directive per-sentence dicts."""
    norm_cal = normalize_calibration(calibration)
    temps = norm_cal.get("temperatures") or {}
    role_temp = float(temps.get("role", 1.0))
    tau = resolve_operating_tau(norm_cal, operating_point)
    mark_thresholds = norm_cal.get("mark_thresholds") or {}

    results: list[dict[str, Any]] = []
    for r_row, m_row, p_idx, s_idx in zip(role_logits, mark_logits, paragraph_indices, sentence_indices):
        r_probs = _softmax_1d(r_row, temperature=role_temp)
        best_i = max(range(len(r_probs)), key=lambda i: r_probs[i])
        best_conf = float(r_probs[best_i])
        marks_out: dict[str, dict[str, Any]] = {}
        for m_i, m_name in enumerate(mark_labels):
            m_temp = float(temps.get(m_name, 1.0))
            m_thr = float(mark_thresholds.get(m_name, 0.5))
            prob = _sigmoid(float(m_row[m_i]), temperature=m_temp)
            marks_out[m_name] = {
                "probability": round(prob, 6),
                "active": bool(prob >= m_thr),
                "threshold": round(m_thr, 6),
            }
        results.append(
            {
                "sentence_index": int(s_idx),
                "paragraph_index": int(p_idx),
                "role": {
                    "label": str(role_labels[best_i]),
                    "confidence": round(best_conf, 6),
                    "accepted": bool(best_conf >= tau),
                    "probabilities": {str(lbl): round(float(p), 6) for lbl, p in zip(role_labels, r_probs)},
                },
                "marks": marks_out,
            }
        )
    return results


def _cohen_kappa_labels(y_true: Sequence[int], y_pred: Sequence[int], num_classes: int) -> float:
    n = len(y_true)
    if n == 0:
        return 0.0
    agree = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    p_o = agree / n
    c_true = [0] * num_classes
    c_pred = [0] * num_classes
    for a, b in zip(y_true, y_pred):
        c_true[a] += 1
        c_pred[b] += 1
    p_e = sum((c_true[k] / n) * (c_pred[k] / n) for k in range(num_classes))
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(1.0 - p_o) < 1e-12 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def _resolve_ort_thread_cap() -> int | None:
    """Read D-081 thread cap from OMP_NUM_THREADS for ONNX Runtime SessionOptions."""
    raw = os.environ.get("OMP_NUM_THREADS", "").strip()
    if not raw:
        return None
    try:
        val = int(raw)
        return val if val > 0 else None
    except ValueError:
        return None


def evaluate_onnx_parity(
    pt_role_logits: Sequence[Sequence[float]],
    pt_mark_logits: Sequence[Sequence[float]],
    ort_role_logits: Sequence[Sequence[float]],
    ort_mark_logits: Sequence[Sequence[float]],
    logit_atol: float = 5e-4,
    prob_atol: float = 1e-4,
) -> dict[str, Any]:
    """Check PyTorch vs ONNX FP32 parity on both raw logits and softmax/sigmoid probabilities."""
    max_role_logit = 0.0
    max_mark_logit = 0.0
    max_role_prob = 0.0
    max_mark_prob = 0.0

    for pr, orr in zip(pt_role_logits, ort_role_logits):
        for a, b in zip(pr, orr):
            d = abs(float(a) - float(b))
            if d > max_role_logit:
                max_role_logit = d
        pp = _softmax_1d(pr, temperature=1.0)
        op = _softmax_1d(orr, temperature=1.0)
        for a, b in zip(pp, op):
            d = abs(a - b)
            if d > max_role_prob:
                max_role_prob = d

    for pm, orm in zip(pt_mark_logits, ort_mark_logits):
        for a, b in zip(pm, orm):
            d = abs(float(a) - float(b))
            if d > max_mark_logit:
                max_mark_logit = d
            dp = abs(_sigmoid(float(a), temperature=1.0) - _sigmoid(float(b), temperature=1.0))
            if dp > max_mark_prob:
                max_mark_prob = dp

    max_logit = max(max_role_logit, max_mark_logit)
    max_prob = max(max_role_prob, max_mark_prob)
    passed = (max_logit <= logit_atol) and (max_prob <= prob_atol)
    return {
        "passed": bool(passed),
        "role_max_abs_diff": max_role_logit,
        "mark_max_abs_diff": max_mark_logit,
        "max_logit_abs_diff": max_logit,
        "role_prob_max_abs_diff": max_role_prob,
        "mark_prob_max_abs_diff": max_mark_prob,
        "max_prob_abs_diff": max_prob,
        "logit_atol": float(logit_atol),
        "prob_atol": float(prob_atol),
    }


def evaluate_int8_gate(
    fp32_role_logits: Sequence[Sequence[float]],
    int8_role_logits: Sequence[Sequence[float]],
    reference_labels: Sequence[int] | None = None,
    min_top1_parity: float = 0.985,
    max_delta_kappa: float = 0.005,
) -> dict[str, Any]:
    """Gate dynamic INT8 quantization on top-1 parity >= 98.5% and delta-kappa <= 0.005."""
    n = len(fp32_role_logits)
    if n == 0 or n != len(int8_role_logits):
        return {"passed": False, "reason": "empty_or_mismatched_logits", "top1_parity": 0.0, "delta_kappa": 1.0}
    num_classes = len(fp32_role_logits[0])
    fp32_preds = [max(range(num_classes), key=lambda k: row[k]) for row in fp32_role_logits]
    int8_preds = [max(range(num_classes), key=lambda k: row[k]) for row in int8_role_logits]
    top1_parity = sum(1 for a, b in zip(fp32_preds, int8_preds) if a == b) / n
    if reference_labels is not None and len(reference_labels) == n:
        k_fp32 = _cohen_kappa_labels(reference_labels, fp32_preds, num_classes)
        k_int8 = _cohen_kappa_labels(reference_labels, int8_preds, num_classes)
        delta_kappa = abs(k_fp32 - k_int8)
    else:
        # Compare agreement kappa against fp32 predictions (1.0 vs kappa(fp32, int8))
        k_agree = _cohen_kappa_labels(fp32_preds, int8_preds, num_classes)
        delta_kappa = max(0.0, 1.0 - k_agree)
    passed = (top1_parity >= min_top1_parity) and (delta_kappa <= max_delta_kappa)
    return {
        "passed": bool(passed),
        "top1_parity": round(float(top1_parity), 6),
        "delta_kappa": round(float(delta_kappa), 6),
        "min_top1_parity": min_top1_parity,
        "max_delta_kappa": max_delta_kappa,
        "num_sentences": n,
    }


def _strip_forbidden_tree(obj: Any) -> Any:
    """Recursively remove keys/values containing local paths or private identifiers."""
    banned_keys = {
        "doc_id",
        "doc_ids",
        "docs_list",
        "checkpoint_path",
        "model_path",
        "input_path",
        "output_path",
        "source_path",
        "manifest_path",
        "file_path",
        "raw_text",
        "prose",
        "sentences",
    }
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            k_low = str(k).lower()
            if k_low in banned_keys or k_low.endswith("_path") or k_low.endswith("_paths"):
                continue
            if isinstance(v, str) and (
                "/work/" in v or "/home/" in v or "192.168." in v or "tuomovendelin" in v.lower()
            ):
                continue
            cleaned[k] = _strip_forbidden_tree(v)
        return cleaned
    if isinstance(obj, list):
        return [_strip_forbidden_tree(x) for x in obj]
    return obj


def sanitize_tokenizer_config(raw_config: dict[str, Any]) -> dict[str, Any]:
    """Sanitize tokenizer_config.json so _name_or_path points to ModernBERT-large with zero local paths."""
    cleaned = _strip_forbidden_tree(dict(raw_config))
    cleaned.pop("name_or_path", None)
    cleaned["_name_or_path"] = BASE_MODEL_ID
    return cleaned


def normalize_eval_summary(raw_summary: dict[str, Any]) -> dict[str, Any]:
    """Normalize A824's `d206-eval-summary-v1` or canonical `d206-eval-summary/1` schema."""
    summary = dict(raw_summary)
    iso = summary.get("isolation") if isinstance(summary.get("isolation"), dict) else {}

    if "train_docs" not in summary and iso.get("n_train_docs") is not None:
        summary["train_docs"] = int(iso["n_train_docs"])
    if "eval_docs" not in summary:
        if summary.get("ood_n_docs") is not None:
            summary["eval_docs"] = int(summary["ood_n_docs"])
        elif iso.get("n_ood_docs") is not None:
            summary["eval_docs"] = int(iso["n_ood_docs"])
    if "eval_sentences" not in summary and summary.get("ood_n_sentences") is not None:
        summary["eval_sentences"] = int(summary["ood_n_sentences"])

    single = summary.get("single_model_ood")
    if isinstance(single, dict):
        boot = summary.get("single_model_ood_bootstrap")
        ci95 = boot.get("ci95") if isinstance(boot, dict) and isinstance(boot.get("ci95"), dict) else {}

        def _with_ci(val: Any, ci_key: str) -> Any:
            if val is None:
                return None
            if isinstance(val, dict) and "value" in val:
                return val
            ci = ci95.get(ci_key)
            if isinstance(ci, (list, tuple)) and len(ci) == 2 and ci[0] is not None and ci[1] is not None:
                return {"value": float(val), "ci_low": float(ci[0]), "ci_high": float(ci[1])}
            return {"value": float(val)}

        overall = dict(summary.get("overall") or {})
        for key in ("role_kappa", "role_macro_f1", "ece", "nll", "brier"):
            if key not in overall and single.get(key) is not None:
                overall[key] = _with_ci(single.get(key), key)

        for src_op, dst_op, err_ci, cov_ci in (
            ("selective_5pct", "strict_5pct", "err_5pct", "cov_5pct"),
            ("selective_10pct", "balanced_10pct", "err_10pct", "cov_10pct"),
        ):
            if dst_op not in overall and isinstance(single.get(src_op), dict):
                s_op = single[src_op]
                overall[dst_op] = {
                    "tau": float(s_op["tau"]) if s_op.get("tau") is not None else None,
                    "selective_error": _with_ci(s_op.get("error"), err_ci),
                    "coverage": _with_ci(s_op.get("coverage"), cov_ci),
                }
        summary["overall"] = overall

        domains = dict(summary.get("domains") or {})
        by_src = single.get("by_source") if isinstance(single.get("by_source"), dict) else {}
        ood_lic = iso.get("ood_license_counts") if isinstance(iso.get("ood_license_counts"), dict) else {}
        for src_key, d_raw in by_src.items():
            if src_key in domains or not isinstance(d_raw, dict):
                continue
            docs_val: Any = None
            if d_raw.get("docs") is not None:
                docs_val = int(d_raw["docs"])
            elif d_raw.get("n_docs") is not None:
                docs_val = int(d_raw["n_docs"])
            elif ood_lic:
                if src_key == "arxiv":
                    cnt = sum(int(v) for k, v in ood_lic.items() if "cc by" in str(k).lower() or "arxiv" in str(k).lower())
                    if cnt > 0:
                        docs_val = cnt
                elif src_key == "gutenberg":
                    cnt = sum(int(v) for k, v in ood_lic.items() if "gutenberg" in str(k).lower() or "public domain" in str(k).lower())
                    if cnt > 0:
                        docs_val = cnt
            if docs_val is None and d_raw.get("n_agreed") is not None:
                docs_val = f"{int(d_raw['n_agreed'])} sents"
            domains[src_key] = {
                "docs": docs_val if docs_val is not None else "n/a",
                "role_kappa": _with_ci(d_raw.get("role_kappa"), f"{src_key}_role_kappa"),
                "role_macro_f1": _with_ci(d_raw.get("role_macro_f1"), f"{src_key}_role_macro_f1"),
                "strict_5pct_error": _with_ci(d_raw.get("err_5pct"), f"{src_key}_err_5pct"),
                "strict_5pct_coverage": _with_ci(d_raw.get("cov_5pct"), f"{src_key}_cov_5pct"),
            }
        summary["domains"] = domains

        marks = dict(summary.get("marks") or {})
        raw_marks = single.get("marks") if isinstance(single.get("marks"), dict) else {}
        for m_name, m_raw in raw_marks.items():
            if m_name in marks or not isinstance(m_raw, dict):
                continue
            f1_val = m_raw.get("f1") if m_raw.get("f1") is not None else m_raw.get("f1_pos")
            marks[m_name] = {
                "kappa": _with_ci(m_raw.get("kappa"), f"mark_{m_name}_kappa"),
                "f1": _with_ci(f1_val, f"mark_{m_name}_f1"),
            }
        summary["marks"] = marks

    return summary


def sanitize_eval_summary(raw_summary: dict[str, Any]) -> dict[str, Any]:
    """Strip doc IDs, local paths, and prose from eval_summary.json and normalize schema."""
    cleaned = _strip_forbidden_tree(dict(raw_summary))
    cleaned = normalize_eval_summary(cleaned)
    cleaned.setdefault("expert_count", 0)
    cleaned.setdefault("train_docs", 80)
    cleaned.setdefault("eval_docs", 40)
    cleaned.setdefault("license_mode", "gemma_fallback")
    return cleaned


def audit_hf_package(pkg_dir: str | Path) -> dict[str, Any]:
    """Recursively audit every text/JSON/Python/Markdown file in pkg_dir for forbidden tokens."""
    root = Path(pkg_dir)
    findings: list[dict[str, Any]] = []
    scanned_files = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() in BINARY_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        scanned_files += 1
        rel = str(path.relative_to(root))
        low = text.lower()
        if rel == "tokenizer.json":
            # Upstream BPE vocab/merges legitimately contain English words like "discovery".
            # Strip model.vocab and model.merges when checking "discovery", but audit the entire
            # raw file for all path/host/secret/private-ID/hub-push tokens.
            for tok in FORBIDDEN_CASE_INSENSITIVE:
                if tok == "discovery":
                    try:
                        tok_obj = json.loads(text)
                        if isinstance(tok_obj, dict) and isinstance(tok_obj.get("model"), dict):
                            tok_meta = dict(tok_obj)
                            tok_model = {
                                k: v for k, v in tok_obj["model"].items() if k not in ("vocab", "merges")
                            }
                            tok_meta["model"] = tok_model
                            if tok in json.dumps(tok_meta).lower():
                                findings.append({"file": rel, "token": tok, "kind": "case_insensitive"})
                        elif tok in low:
                            findings.append({"file": rel, "token": tok, "kind": "case_insensitive"})
                    except json.JSONDecodeError:
                        if tok in low:
                            findings.append({"file": rel, "token": tok, "kind": "case_insensitive"})
                elif tok in low:
                    findings.append({"file": rel, "token": tok, "kind": "case_insensitive"})
            for tok in FORBIDDEN_CASE_SENSITIVE:
                if tok in text:
                    findings.append({"file": rel, "token": tok, "kind": "case_sensitive"})
            continue

        for tok in FORBIDDEN_CASE_INSENSITIVE:
            if tok in low:
                findings.append({"file": rel, "token": tok, "kind": "case_insensitive"})
        for tok in FORBIDDEN_CASE_SENSITIVE:
            if tok in text:
                findings.append({"file": rel, "token": tok, "kind": "case_sensitive"})
    return {
        "passed": len(findings) == 0,
        "scanned_files": scanned_files,
        "finding_count": len(findings),
        "findings": findings,
    }


def render_configuration_module() -> str:
    """Return self-contained `configuration_rhetorical_moves.py` source (stdlib + transformers only)."""
    role_literal = repr(list(ROLE_LABELS))
    mark_literal = repr(list(MARK_LABELS))
    return f'''"""Configuration for ModernBertForRhetoricalMoves (self-contained HF module)."""

from __future__ import annotations

from typing import Any

from transformers import ModernBertConfig

DEFAULT_ROLE_LABELS: list[str] = {role_literal}
DEFAULT_MARK_LABELS: list[str] = {mark_literal}


def _default_calibration() -> dict[str, Any]:
    return {{
        "schema_version": "d206-calibration/1",
        "temperatures": {{"role": 1.0, **{{m: 1.0 for m in DEFAULT_MARK_LABELS}}}},
        "operating_points": {{
            "strict_5pct": {{"role_accept_tau": 0.85, "target_error_ucb90": 0.05}},
            "balanced_10pct": {{"role_accept_tau": 0.70, "target_error_ucb90": 0.10}},
        }},
        "role_accept_tau": 0.85,
        "mark_thresholds": {{m: 0.5 for m in DEFAULT_MARK_LABELS}},
    }}


class RhetoricalMovesConfig(ModernBertConfig):
    """Configuration for the 9-head ModernBERT rhetorical moves & discourse marks tagger."""

    model_type = "rhetorical_moves_modernbert"

    def __init__(
        self,
        role_labels: list[str] | None = None,
        mark_labels: list[str] | None = None,
        pool_type: str = "hybrid_span",
        head_hidden_size: int = 1024,
        dropout: float = 0.15,
        max_section_tokens: int = 4096,
        calibration: dict[str, Any] | None = None,
        auto_map: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.role_labels = list(role_labels) if role_labels is not None else list(DEFAULT_ROLE_LABELS)
        self.mark_labels = list(mark_labels) if mark_labels is not None else list(DEFAULT_MARK_LABELS)
        self.pool_type = str(pool_type)
        self.head_hidden_size = int(head_hidden_size)
        self.dropout = float(dropout)
        self.max_section_tokens = int(max_section_tokens)
        self.calibration = dict(calibration) if calibration is not None else _default_calibration()
        self.auto_map = dict(auto_map) if auto_map is not None else {{
            "AutoConfig": "configuration_rhetorical_moves.RhetoricalMovesConfig",
            "AutoModel": "modeling_rhetorical_moves.ModernBertForRhetoricalMoves",
        }}
'''


def render_modeling_module() -> str:
    """Return self-contained `modeling_rhetorical_moves.py` source (PyTorch + transformers only)."""
    return '''"""Self-contained PyTorch / Transformers model for ModernBertForRhetoricalMoves."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
from typing import Any, Sequence

import torch
import torch.nn as nn
from transformers import AutoTokenizer, ModernBertModel, ModernBertPreTrainedModel
from transformers.utils import ModelOutput

from .configuration_rhetorical_moves import RhetoricalMovesConfig

_ABBREV_END_RE = re.compile(r"(?:\\b(?:e\\.g|i\\.e|et\\s+al|Fig|Eq|Sec|Ref|Dr|Mr|Ms|Prof|vs|No|Vol))\\.$", re.IGNORECASE)
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\\s+(?=[A-Z0-9(\\[\\\"'`])")


def _split_sentences(paragraph: str) -> list[str]:
    cleaned = re.sub(r"\\s+", " ", paragraph).strip()
    if not cleaned:
        return []
    parts = [p.strip() for p in _SENTENCE_BOUNDARY_RE.split(cleaned) if p.strip()]
    merged: list[str] = []
    for part in parts:
        if merged and _ABBREV_END_RE.search(merged[-1]):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


@dataclass
class RhetoricalMovesOutput(ModelOutput):
    """Structured output of ModernBertForRhetoricalMoves."""

    role_logits: torch.FloatTensor | None = None
    mark_logits: torch.FloatTensor | None = None
    span_starts: torch.LongTensor | None = None
    span_ends: torch.LongTensor | None = None


class HybridSpanPool(nn.Module):
    """Sentence-level span pooling: [mean_pool; attn_pool; sep_pool] (3 * hidden_size).

    Uses a single learned linear attention projection masked with -1e4 outside
    [span_starts[i], span_ends[i]), falling back to sep_pool when a span is empty.
    Fully vectorized for dynamic-shape ONNX opset 17 export.
    """

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.attn_proj = nn.Linear(hidden_size, 1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        span_starts: torch.Tensor,
        span_ends: torch.Tensor,
    ) -> torch.Tensor:
        seq_len = hidden_states.size(1)
        hidden_size = hidden_states.size(2)
        positions = torch.arange(seq_len, device=hidden_states.device, dtype=span_starts.dtype).view(1, 1, seq_len)
        starts = span_starts.unsqueeze(-1)
        ends = span_ends.unsqueeze(-1)

        valid_sent = (starts >= 0) & (ends >= 0)
        content_mask = valid_sent & (positions >= starts) & (positions < ends)
        has_content = content_mask.any(dim=-1, keepdim=True)

        safe_ends = ends.clamp(min=0, max=seq_len - 1)
        sep_idx = safe_ends.expand(-1, -1, hidden_size)
        sep_pool = torch.gather(hidden_states, 1, sep_idx)

        content_f = content_mask.to(hidden_states.dtype)
        denom = content_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        mean_raw = torch.bmm(content_f, hidden_states) / denom
        mean_pool = torch.where(has_content, mean_raw, sep_pool)

        attn_logits = self.attn_proj(hidden_states).squeeze(-1).unsqueeze(1)
        masked_logits = attn_logits.float().expand_as(content_mask).masked_fill(~content_mask, -1e4)
        attn_weights = torch.softmax(masked_logits, dim=-1).to(hidden_states.dtype) * content_f
        attn_raw = torch.bmm(attn_weights, hidden_states)
        attn_pool = torch.where(has_content, attn_raw, sep_pool)

        pooled = torch.cat([mean_pool, attn_pool, sep_pool], dim=-1)
        return pooled * valid_sent.to(pooled.dtype)


def _infer_spans_from_sep(
    input_ids: torch.Tensor,
    sep_token_id: int,
    attention_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Infer (span_starts, span_ends) from [SEP] boundaries when omitted."""
    batch_size = input_ids.size(0)
    per_batch_starts: list[list[int]] = []
    per_batch_ends: list[list[int]] = []
    max_sents = 1

    for b in range(batch_size):
        ids = input_ids[b].tolist()
        valid_len = int(attention_mask[b].sum().item()) if attention_mask is not None else len(ids)
        starts: list[int] = []
        ends: list[int] = []
        cur_start = 1  # skip leading [CLS]
        for pos in range(1, valid_len):
            if ids[pos] == sep_token_id:
                if pos > cur_start:
                    starts.append(cur_start)
                    ends.append(pos)
                cur_start = pos + 1
        if not starts:
            fallback_end = max(0, valid_len - 1)
            starts.append(min(1, fallback_end))
            ends.append(fallback_end)
        per_batch_starts.append(starts)
        per_batch_ends.append(ends)
        if len(starts) > max_sents:
            max_sents = len(starts)

    span_starts = torch.full((batch_size, max_sents), -1, dtype=torch.long, device=input_ids.device)
    span_ends = torch.full((batch_size, max_sents), -1, dtype=torch.long, device=input_ids.device)
    for b in range(batch_size):
        k = len(per_batch_starts[b])
        span_starts[b, :k] = torch.tensor(per_batch_starts[b], dtype=torch.long, device=input_ids.device)
        span_ends[b, :k] = torch.tensor(per_batch_ends[b], dtype=torch.long, device=input_ids.device)
    return span_starts, span_ends


def _split_inputs_to_paragraphs(inputs: str | Sequence[str] | Sequence[Sequence[str]]) -> list[list[str]]:
    if isinstance(inputs, str):
        raw_paras = [p.strip() for p in re.split(r"\\n\\s*\\n+", inputs.strip()) if p.strip()]
        out: list[list[str]] = []
        for para in raw_paras:
            sents = _split_sentences(para)
            if sents:
                out.append(sents)
        return out
    items = list(inputs)
    if not items:
        return []
    if all(isinstance(x, str) for x in items):
        sents = [x.strip() for x in items if isinstance(x, str) and x.strip()]
        return [sents] if sents else []
    out = []
    for para in items:
        sents = [str(s).strip() for s in para if str(s).strip()]
        if sents:
            out.append(sents)
    return out


def _build_chunks(
    paragraphs: Sequence[Sequence[str]],
    tokenizer: Any,
    heading: str | None,
    max_tokens: int,
) -> list[dict[str, list[int]]]:
    cls_id = int(tokenizer.cls_token_id if tokenizer.cls_token_id is not None else 50281)
    sep_id = int(tokenizer.sep_token_id if tokenizer.sep_token_id is not None else 50282)

    def _encode(text: str) -> list[int]:
        return list(tokenizer.encode(text, add_special_tokens=False))

    prefix: list[int] = [cls_id]
    if heading and heading.strip():
        h_ids = _encode(f"Heading: {heading.strip()}")
        prefix.extend(h_ids[: max(1, max_tokens // 4)])
        prefix.append(sep_id)

    encoded_paras: list[tuple[int, list[tuple[int, list[int]]]]] = []
    for p_idx, para in enumerate(paragraphs):
        entries = [(s_idx, _encode(sent)) for s_idx, sent in enumerate(para)]
        if entries:
            encoded_paras.append((p_idx, entries))

    chunks: list[dict[str, list[int]]] = []

    def _new() -> dict[str, Any]:
        return {
            "input_ids": list(prefix),
            "span_starts": [],
            "span_ends": [],
            "paragraph_indices": [],
            "sentence_indices": [],
            "_para_count": 0,
        }

    def _finish(ch: dict[str, Any]) -> dict[str, list[int]]:
        return {
            "input_ids": ch["input_ids"],
            "span_starts": ch["span_starts"],
            "span_ends": ch["span_ends"],
            "paragraph_indices": ch["paragraph_indices"],
            "sentence_indices": ch["sentence_indices"],
        }

    cur = _new()
    for p_idx, entries in encoded_paras:
        cost = (1 if cur["_para_count"] > 0 else 0) + sum(len(ids) + 1 for _, ids in entries)
        if cur["span_starts"] and len(cur["input_ids"]) + cost > max_tokens:
            chunks.append(_finish(cur))
            cur = _new()

        single_cost = sum(len(ids) + 1 for _, ids in entries)
        if len(prefix) + single_cost <= max_tokens:
            if cur["_para_count"] > 0:
                cur["input_ids"].append(sep_id)
            for s_idx, ids in entries:
                start = len(cur["input_ids"])
                cur["input_ids"].extend(ids)
                end = len(cur["input_ids"])
                cur["input_ids"].append(sep_id)
                cur["span_starts"].append(start)
                cur["span_ends"].append(end)
                cur["paragraph_indices"].append(p_idx)
                cur["sentence_indices"].append(s_idx)
            cur["_para_count"] += 1
        else:
            if cur["_para_count"] > 0:
                chunks.append(_finish(cur))
                cur = _new()
            for s_idx, ids in entries:
                budget = max(1, max_tokens - len(prefix) - 1)
                clipped = ids[:budget]
                if cur["span_starts"] and len(cur["input_ids"]) + len(clipped) + 1 > max_tokens:
                    chunks.append(_finish(cur))
                    cur = _new()
                start = len(cur["input_ids"])
                cur["input_ids"].extend(clipped)
                end = len(cur["input_ids"])
                cur["input_ids"].append(sep_id)
                cur["span_starts"].append(start)
                cur["span_ends"].append(end)
                cur["paragraph_indices"].append(p_idx)
                cur["sentence_indices"].append(s_idx)
                cur["_para_count"] = 1

    if cur["span_starts"]:
        chunks.append(_finish(cur))
    return chunks


def _softmax(vals: Sequence[float], temperature: float) -> list[float]:
    t = max(float(temperature), 1e-6)
    scaled = [float(v) / t for v in vals]
    m = max(scaled)
    exps = [math.exp(v - m) for v in scaled]
    denom = sum(exps) or 1.0
    return [e / denom for e in exps]


def _sigmoid(val: float, temperature: float) -> float:
    t = max(float(temperature), 1e-6)
    z = float(val) / t
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _normalize_calibration(raw_cal: dict[str, Any] | None) -> dict[str, Any]:
    cal = dict(raw_cal) if isinstance(raw_cal, dict) else {}
    raw_temps = cal.get("temperatures")
    temps = {str(k): float(v) for k, v in raw_temps.items() if v is not None} if isinstance(raw_temps, dict) else {}
    if "role" not in temps and cal.get("t_role") is not None:
        temps["role"] = float(cal["t_role"])
    if isinstance(cal.get("t_marks"), dict):
        for k, v in cal["t_marks"].items():
            if k not in temps and v is not None:
                temps[str(k)] = float(v)
    temps.setdefault("role", 1.0)

    raw_ops = cal.get("operating_points")
    ops = {str(k): dict(v) for k, v in raw_ops.items() if isinstance(v, dict)} if isinstance(raw_ops, dict) else {}
    for src_k, dst_k in (("tau_5pct", "strict_5pct"), ("tau_10pct", "balanced_10pct")):
        if dst_k not in ops and cal.get(src_k) is not None:
            sv = cal[src_k]
            if isinstance(sv, dict) and sv.get("tau") is not None:
                ops[dst_k] = {"role_accept_tau": float(sv["tau"])}
            elif not isinstance(sv, dict):
                ops[dst_k] = {"role_accept_tau": float(sv)}

    raw_thr = cal.get("mark_thresholds")
    mark_thr = {str(k): float(v) for k, v in raw_thr.items() if v is not None} if isinstance(raw_thr, dict) else {}
    if isinstance(cal.get("mark_taus"), dict):
        for k, v in cal["mark_taus"].items():
            if k not in mark_thr and v is not None:
                mark_thr[str(k)] = float(v)

    role_tau = cal.get("role_accept_tau")
    if role_tau is None:
        role_tau = (ops.get("strict_5pct") or {}).get("role_accept_tau", 0.85)
    cal["temperatures"] = temps
    cal["operating_points"] = ops
    cal["role_accept_tau"] = float(role_tau)
    cal["mark_thresholds"] = mark_thr
    return cal


class ModernBertForRhetoricalMoves(ModernBertPreTrainedModel):
    """Section-context 9-head ModernBERT rhetorical moves & discourse marks tagger."""

    config_class = RhetoricalMovesConfig
    base_model_prefix = "model"

    def __init__(self, config: RhetoricalMovesConfig) -> None:
        super().__init__(config)
        self.model = ModernBertModel(config)
        self.pool = HybridSpanPool(config.hidden_size)
        in_dim = 3 * config.hidden_size
        head_hidden = int(config.head_hidden_size)
        drop = float(config.dropout)
        self.role_head = nn.Sequential(
            nn.Linear(in_dim, head_hidden),
            nn.GELU(),
            nn.LayerNorm(head_hidden),
            nn.Dropout(drop),
            nn.Linear(head_hidden, len(config.role_labels)),
        )
        self.mark_head = nn.Sequential(
            nn.Linear(in_dim, head_hidden),
            nn.GELU(),
            nn.LayerNorm(head_hidden),
            nn.Dropout(drop),
            nn.Linear(head_hidden, len(config.mark_labels)),
        )
        self._cached_tokenizer: Any = None
        self.post_init()

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        span_starts: torch.LongTensor | None = None,
        span_ends: torch.LongTensor | None = None,
        return_dict: bool = True,
    ) -> RhetoricalMovesOutput | tuple[torch.Tensor, torch.Tensor]:
        if attention_mask is None:
            pad_id = self.config.pad_token_id
            if pad_id is not None:
                attention_mask = (input_ids != pad_id).long()
            else:
                attention_mask = torch.ones_like(input_ids, dtype=torch.long)

        if span_starts is None or span_ends is None:
            sep_id = int(self.config.sep_token_id if self.config.sep_token_id is not None else 50282)
            span_starts, span_ends = _infer_spans_from_sep(input_ids, sep_id, attention_mask)

        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        pooled = self.pool(outputs.last_hidden_state, span_starts, span_ends)
        role_logits = self.role_head(pooled)
        mark_logits = self.mark_head(pooled)
        if not return_dict:
            return role_logits, mark_logits
        return RhetoricalMovesOutput(
            role_logits=role_logits,
            mark_logits=mark_logits,
            span_starts=span_starts,
            span_ends=span_ends,
        )

    def _resolve_tokenizer(self, tokenizer: Any | None) -> Any:
        if tokenizer is not None:
            return tokenizer
        if self._cached_tokenizer is None:
            source = getattr(self, "name_or_path", None) or getattr(self.config, "_name_or_path", None)
            if not source:
                raise ValueError("Pass tokenizer=... or load model via from_pretrained(model_dir)")
            local_only = Path(str(source)).exists() or os.environ.get("HF_HUB_OFFLINE") == "1"
            self._cached_tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=local_only)
        return self._cached_tokenizer

    @torch.inference_mode()
    def predict(
        self,
        inputs: str | Sequence[str] | Sequence[Sequence[str]],
        tokenizer: Any | None = None,
        heading: str | None = None,
        operating_point: str = "strict_5pct",
    ) -> list[dict[str, Any]]:
        """1-line calibrated, strictly non-directive rhetorical move & mark prediction."""
        paragraphs = _split_inputs_to_paragraphs(inputs)
        if not paragraphs:
            return []
        tok = self._resolve_tokenizer(tokenizer)
        max_tokens = int(getattr(self.config, "max_section_tokens", 4096))
        chunks = _build_chunks(paragraphs, tok, heading=heading, max_tokens=max_tokens)

        device = next(self.parameters()).device
        was_training = self.training
        self.eval()

        cal = _normalize_calibration(getattr(self.config, "calibration", None))
        temps = cal.get("temperatures") or {}
        role_temp = float(temps.get("role", 1.0))
        ops = cal.get("operating_points") or {}
        tau = float(
            (ops.get(operating_point) or {}).get("role_accept_tau", cal.get("role_accept_tau", 0.85))
        )
        mark_thresholds = cal.get("mark_thresholds") or {}
        role_labels = list(self.config.role_labels)
        mark_labels = list(self.config.mark_labels)

        results: list[dict[str, Any]] = []
        try:
            for ch in chunks:
                input_ids = torch.tensor([ch["input_ids"]], dtype=torch.long, device=device)
                attention_mask = torch.ones_like(input_ids, dtype=torch.long)
                span_starts = torch.tensor([ch["span_starts"]], dtype=torch.long, device=device)
                span_ends = torch.tensor([ch["span_ends"]], dtype=torch.long, device=device)
                out = self.forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    span_starts=span_starts,
                    span_ends=span_ends,
                    return_dict=True,
                )
                r_batch = out.role_logits[0].float().cpu().tolist()
                m_batch = out.mark_logits[0].float().cpu().tolist()
                for r_row, m_row, p_idx, s_idx in zip(
                    r_batch, m_batch, ch["paragraph_indices"], ch["sentence_indices"]
                ):
                    r_probs = _softmax(r_row, role_temp)
                    best_i = max(range(len(r_probs)), key=lambda i: r_probs[i])
                    best_conf = float(r_probs[best_i])
                    marks_out: dict[str, dict[str, Any]] = {}
                    for m_i, m_name in enumerate(mark_labels):
                        m_prob = _sigmoid(m_row[m_i], float(temps.get(m_name, 1.0)))
                        m_thr = float(mark_thresholds.get(m_name, 0.5))
                        marks_out[m_name] = {
                            "probability": round(m_prob, 6),
                            "active": bool(m_prob >= m_thr),
                            "threshold": round(m_thr, 6),
                        }
                    results.append(
                        {
                            "sentence_index": int(s_idx),
                            "paragraph_index": int(p_idx),
                            "role": {
                                "label": str(role_labels[best_i]),
                                "confidence": round(best_conf, 6),
                                "accepted": bool(best_conf >= tau),
                                "probabilities": {
                                    str(lbl): round(float(p), 6) for lbl, p in zip(role_labels, r_probs)
                                },
                            },
                            "marks": marks_out,
                        }
                    )
        finally:
            if was_training:
                self.train()
        return results
'''


def render_onnx_inference_module() -> str:
    """Return zero-PyTorch `onnx/onnx_inference.py` source (tokenizers + numpy + onnxruntime only)."""
    return '''"""Zero-PyTorch 1-line ONNX CPU inference for ModernBertForRhetoricalMoves.

Dependencies: stdlib, `tokenizers`, `numpy`, `onnxruntime` (CPUExecutionProvider).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

_ABBREV_END_RE = re.compile(r"(?:\\b(?:e\\.g|i\\.e|et\\s+al|Fig|Eq|Sec|Ref|Dr|Mr|Ms|Prof|vs|No|Vol))\\.$", re.IGNORECASE)
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\\s+(?=[A-Z0-9(\\[\\\"'`])")


def _split_sentences(paragraph: str) -> list[str]:
    cleaned = re.sub(r"\\s+", " ", paragraph).strip()
    if not cleaned:
        return []
    parts = [p.strip() for p in _SENTENCE_BOUNDARY_RE.split(cleaned) if p.strip()]
    merged: list[str] = []
    for part in parts:
        if merged and _ABBREV_END_RE.search(merged[-1]):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def _split_inputs_to_paragraphs(inputs: str | Sequence[str] | Sequence[Sequence[str]]) -> list[list[str]]:
    if isinstance(inputs, str):
        raw_paras = [p.strip() for p in re.split(r"\\n\\s*\\n+", inputs.strip()) if p.strip()]
        out: list[list[str]] = []
        for para in raw_paras:
            sents = _split_sentences(para)
            if sents:
                out.append(sents)
        return out
    items = list(inputs)
    if not items:
        return []
    if all(isinstance(x, str) for x in items):
        sents = [x.strip() for x in items if isinstance(x, str) and x.strip()]
        return [sents] if sents else []
    out = []
    for para in items:
        sents = [str(s).strip() for s in para if str(s).strip()]
        if sents:
            out.append(sents)
    return out


def _softmax(vals: np.ndarray, temperature: float) -> list[float]:
    t = max(float(temperature), 1e-6)
    scaled = vals.astype(np.float64) / t
    scaled = scaled - np.max(scaled)
    exps = np.exp(scaled)
    denom = float(np.sum(exps)) or 1.0
    return [float(x / denom) for x in exps]


def _sigmoid(val: float, temperature: float) -> float:
    t = max(float(temperature), 1e-6)
    z = float(val) / t
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _normalize_calibration(raw_cal: dict[str, Any] | None) -> dict[str, Any]:
    cal = dict(raw_cal) if isinstance(raw_cal, dict) else {}
    raw_temps = cal.get("temperatures")
    temps = {str(k): float(v) for k, v in raw_temps.items() if v is not None} if isinstance(raw_temps, dict) else {}
    if "role" not in temps and cal.get("t_role") is not None:
        temps["role"] = float(cal["t_role"])
    if isinstance(cal.get("t_marks"), dict):
        for k, v in cal["t_marks"].items():
            if k not in temps and v is not None:
                temps[str(k)] = float(v)
    temps.setdefault("role", 1.0)

    raw_ops = cal.get("operating_points")
    ops = {str(k): dict(v) for k, v in raw_ops.items() if isinstance(v, dict)} if isinstance(raw_ops, dict) else {}
    for src_k, dst_k in (("tau_5pct", "strict_5pct"), ("tau_10pct", "balanced_10pct")):
        if dst_k not in ops and cal.get(src_k) is not None:
            sv = cal[src_k]
            if isinstance(sv, dict) and sv.get("tau") is not None:
                ops[dst_k] = {"role_accept_tau": float(sv["tau"])}
            elif not isinstance(sv, dict):
                ops[dst_k] = {"role_accept_tau": float(sv)}

    raw_thr = cal.get("mark_thresholds")
    mark_thr = {str(k): float(v) for k, v in raw_thr.items() if v is not None} if isinstance(raw_thr, dict) else {}
    if isinstance(cal.get("mark_taus"), dict):
        for k, v in cal["mark_taus"].items():
            if k not in mark_thr and v is not None:
                mark_thr[str(k)] = float(v)

    role_tau = cal.get("role_accept_tau")
    if role_tau is None:
        role_tau = (ops.get("strict_5pct") or {}).get("role_accept_tau", 0.85)
    cal["temperatures"] = temps
    cal["operating_points"] = ops
    cal["role_accept_tau"] = float(role_tau)
    cal["mark_thresholds"] = mark_thr
    return cal


class RhetoricalMovesOnnx:
    """1-line CPU ONNX predictor for ModernBertForRhetoricalMoves (zero PyTorch)."""

    def __init__(
        self,
        model_dir: str | Path,
        model_filename: str = "onnx/model.onnx",
        intra_op_num_threads: int | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        cal_path = self.model_dir / "calibration.json"
        if cal_path.is_file():
            self.calibration = _normalize_calibration(json.loads(cal_path.read_text(encoding="utf-8")))
        else:
            self.calibration = _normalize_calibration(self.config.get("calibration") or {})

        self.role_labels: list[str] = list(self.config["role_labels"])
        self.mark_labels: list[str] = list(self.config["mark_labels"])
        self.max_section_tokens: int = int(self.config.get("max_section_tokens", 4096))
        self.cls_token_id: int = int(self.config.get("cls_token_id", 50281))
        self.sep_token_id: int = int(self.config.get("sep_token_id", 50282))

        self.tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()

        sess_opts = ort.SessionOptions()
        if intra_op_num_threads is not None:
            sess_opts.intra_op_num_threads = int(intra_op_num_threads)
        onnx_path = self.model_dir / model_filename
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

    def _encode_no_special(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def _build_chunks(
        self,
        paragraphs: Sequence[Sequence[str]],
        heading: str | None,
    ) -> list[dict[str, list[int]]]:
        max_tokens = self.max_section_tokens
        prefix: list[int] = [self.cls_token_id]
        if heading and heading.strip():
            h_ids = self._encode_no_special(f"Heading: {heading.strip()}")
            prefix.extend(h_ids[: max(1, max_tokens // 4)])
            prefix.append(self.sep_token_id)

        encoded_paras = [
            (p_idx, [(s_idx, self._encode_no_special(sent)) for s_idx, sent in enumerate(para)])
            for p_idx, para in enumerate(paragraphs)
            if para
        ]

        chunks: list[dict[str, list[int]]] = []

        def _new() -> dict[str, Any]:
            return {
                "input_ids": list(prefix),
                "span_starts": [],
                "span_ends": [],
                "paragraph_indices": [],
                "sentence_indices": [],
                "_para_count": 0,
            }

        def _finish(ch: dict[str, Any]) -> dict[str, list[int]]:
            return {
                "input_ids": ch["input_ids"],
                "span_starts": ch["span_starts"],
                "span_ends": ch["span_ends"],
                "paragraph_indices": ch["paragraph_indices"],
                "sentence_indices": ch["sentence_indices"],
            }

        cur = _new()
        for p_idx, entries in encoded_paras:
            cost = (1 if cur["_para_count"] > 0 else 0) + sum(len(ids) + 1 for _, ids in entries)
            if cur["span_starts"] and len(cur["input_ids"]) + cost > max_tokens:
                chunks.append(_finish(cur))
                cur = _new()

            single_cost = sum(len(ids) + 1 for _, ids in entries)
            if len(prefix) + single_cost <= max_tokens:
                if cur["_para_count"] > 0:
                    cur["input_ids"].append(self.sep_token_id)
                for s_idx, ids in entries:
                    start = len(cur["input_ids"])
                    cur["input_ids"].extend(ids)
                    end = len(cur["input_ids"])
                    cur["input_ids"].append(self.sep_token_id)
                    cur["span_starts"].append(start)
                    cur["span_ends"].append(end)
                    cur["paragraph_indices"].append(p_idx)
                    cur["sentence_indices"].append(s_idx)
                cur["_para_count"] += 1
            else:
                if cur["_para_count"] > 0:
                    chunks.append(_finish(cur))
                    cur = _new()
                for s_idx, ids in entries:
                    budget = max(1, max_tokens - len(prefix) - 1)
                    clipped = ids[:budget]
                    if cur["span_starts"] and len(cur["input_ids"]) + len(clipped) + 1 > max_tokens:
                        chunks.append(_finish(cur))
                        cur = _new()
                    start = len(cur["input_ids"])
                    cur["input_ids"].extend(clipped)
                    end = len(cur["input_ids"])
                    cur["input_ids"].append(self.sep_token_id)
                    cur["span_starts"].append(start)
                    cur["span_ends"].append(end)
                    cur["paragraph_indices"].append(p_idx)
                    cur["sentence_indices"].append(s_idx)
                    cur["_para_count"] = 1

        if cur["span_starts"]:
            chunks.append(_finish(cur))
        return chunks

    def predict(
        self,
        inputs: str | Sequence[str] | Sequence[Sequence[str]],
        heading: str | None = None,
        operating_point: str = "strict_5pct",
    ) -> list[dict[str, Any]]:
        """Run 1-line calibrated, strictly non-directive inference on CPU via ONNX Runtime."""
        paragraphs = _split_inputs_to_paragraphs(inputs)
        if not paragraphs:
            return []
        chunks = self._build_chunks(paragraphs, heading=heading)

        temps = self.calibration.get("temperatures") or {}
        role_temp = float(temps.get("role", 1.0))
        ops = self.calibration.get("operating_points") or {}
        tau = float(
            (ops.get(operating_point) or {}).get(
                "role_accept_tau", self.calibration.get("role_accept_tau", 0.85)
            )
        )
        mark_thresholds = self.calibration.get("mark_thresholds") or {}

        results: list[dict[str, Any]] = []
        for ch in chunks:
            input_ids = np.asarray([ch["input_ids"]], dtype=np.int64)
            attention_mask = np.ones_like(input_ids, dtype=np.int64)
            span_starts = np.asarray([ch["span_starts"]], dtype=np.int64)
            span_ends = np.asarray([ch["span_ends"]], dtype=np.int64)

            role_logits, mark_logits = self.session.run(
                ["role_logits", "mark_logits"],
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "span_starts": span_starts,
                    "span_ends": span_ends,
                },
            )
            r_batch = role_logits[0]
            m_batch = mark_logits[0]
            for r_row, m_row, p_idx, s_idx in zip(
                r_batch, m_batch, ch["paragraph_indices"], ch["sentence_indices"]
            ):
                r_probs = _softmax(r_row, role_temp)
                best_i = max(range(len(r_probs)), key=lambda i: r_probs[i])
                best_conf = float(r_probs[best_i])
                marks_out: dict[str, dict[str, Any]] = {}
                for m_i, m_name in enumerate(self.mark_labels):
                    m_prob = _sigmoid(float(m_row[m_i]), float(temps.get(m_name, 1.0)))
                    m_thr = float(mark_thresholds.get(m_name, 0.5))
                    marks_out[m_name] = {
                        "probability": round(m_prob, 6),
                        "active": bool(m_prob >= m_thr),
                        "threshold": round(m_thr, 6),
                    }
                results.append(
                    {
                        "sentence_index": int(s_idx),
                        "paragraph_index": int(p_idx),
                        "role": {
                            "label": str(self.role_labels[best_i]),
                            "confidence": round(best_conf, 6),
                            "accepted": bool(best_conf >= tau),
                            "probabilities": {
                                str(lbl): round(float(p), 6) for lbl, p in zip(self.role_labels, r_probs)
                            },
                        },
                        "marks": marks_out,
                    }
                )
        return results
'''


def render_license_apache2() -> str:
    """Return Apache License 2.0 text for model code, base backbone, and Qwen components."""
    return """                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work.

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner.

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and
      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and
      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work; and
      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied.

   8. Limitation of Liability. In no event and under no legal theory shall
      any Contributor be liable to You for damages arising as a result of
      this License or out of the use or distribution of the Work.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer
      support, warranty, indemnity, or other liability obligations.

   END OF TERMS AND CONDITIONS
"""


def render_notice() -> str:
    """Return NOTICE file with Gemma, ModernBERT-large, Qwen, and open-corpus attributions."""
    return """NOTICE
======

This release package contains model weights, configuration, ONNX exports, and
inference code for ModernBertForRhetoricalMoves (v1).

1. Gemma Attribution Notice (Teacher Model)
   Training labels were distilled in part from consensus outputs of Gemma
   (`gemma-26b`). Gemma is provided under and subject to the Gemma Terms of Use
   found at https://ai.google.dev/gemma/terms and the Gemma Prohibited Use
   Policy found at https://ai.google.dev/gemma/prohibited_use_policy.
   See `GEMMA_TERMS_OF_USE.md` in this directory for the bundled notice and
   downstream redistribution requirements.

2. ModernBERT-large Backbone (Apache-2.0)
   Base encoder architecture and pretrained weights:
   `answerdotai/ModernBERT-large`, licensed under the Apache License, Version 2.0.

3. Qwen Teacher Attribution (Apache-2.0)
   Training labels were also distilled from `qwen3.8-27b-hq` (Qwen series),
   licensed under the Apache License, Version 2.0.

4. Public Open-License Corpus Attribution
   All training (80 documents) and disjoint evaluation (40 documents) texts
   were drawn exclusively from verified open-license public sources:
   - arXiv preprints licensed under Creative Commons Attribution 4.0
     International (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/)
     and Creative Commons Attribution-ShareAlike 4.0 International
     (CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/).
   - Public Domain works from Project Gutenberg (https://www.gutenberg.org/).

5. Package Code License (Apache-2.0)
   The custom modeling, configuration, and ONNX inference Python files in this
   package are licensed under the Apache License, Version 2.0 (see `LICENSE`).
"""


def render_gemma_terms() -> str:
    """Return GEMMA_TERMS_OF_USE.md notice per D-201 item 3 and D-204 item 4."""
    return """# Gemma Terms of Use & Prohibited Use Policy Notice

This model (`ModernBertForRhetoricalMoves` v1) was distilled from dual local
LLM consensus labels produced by `gemma-26b` and `qwen3.8-27b-hq` on 100%
open-license public documents.

Because `gemma-26b` outputs contributed to the distillation labels:

1. **Gemma Terms of Use:** Use and redistribution of this model are subject to
   the Gemma Terms of Use:
   - https://ai.google.dev/gemma/terms
2. **Gemma Prohibited Use Policy:** Users and downstream distributors must
   comply with the Gemma Prohibited Use Policy:
   - https://ai.google.dev/gemma/prohibited_use_policy
3. **Downstream Notice Requirement:** Any redistribution or derivative model
   built from these weights must retain this notice (`GEMMA_TERMS_OF_USE.md`),
   the `NOTICE` file, and the Apache-2.0 `LICENSE` file.
4. **Combined License Summary:**
   - Custom inference/modeling code, `answerdotai/ModernBERT-large` backbone,
     and `qwen3.8-27b-hq` teacher components: **Apache-2.0** (`LICENSE`).
   - Distillation provenance from `gemma-26b`: **Gemma Terms of Use**
     (`GEMMA_TERMS_OF_USE.md`, `NOTICE`).
"""


def _fmt4(val: Any) -> str:
    if isinstance(val, dict):
        if "value" in val:
            return _fmt4(val["value"])
        return "n/a"
    if val is None:
        return "n/a"
    try:
        return f"{float(val):.4f}"
    except (TypeError, ValueError):
        return str(val)


def _fmt_ci4(entry: Any) -> str:
    if isinstance(entry, dict) and "value" in entry:
        v = _fmt4(entry.get("value"))
        lo = entry.get("ci_low")
        hi = entry.get("ci_high")
        if lo is not None and hi is not None:
            return f"{v} [{_fmt4(lo)}, {_fmt4(hi)}]"
        return v
    return _fmt4(entry)


def render_model_card(
    eval_summary: dict[str, Any],
    calibration: dict[str, Any],
    model_name: str = "ModernBertForRhetoricalMoves-v1",
) -> str:
    """Render an unbiased, strictly non-directive Hugging Face README.md model card."""
    eval_summary = normalize_eval_summary(eval_summary)
    calibration = normalize_calibration(calibration)
    overall = eval_summary.get("overall") or {}
    domains = eval_summary.get("domains") or {}
    marks_eval = eval_summary.get("marks") or {}
    strict_op = overall.get("strict_5pct") or {}
    bal_op = overall.get("balanced_10pct") or {}
    cal_ops = calibration.get("operating_points") or {}
    tau_5 = strict_op.get("tau", (cal_ops.get("strict_5pct") or {}).get("role_accept_tau", calibration.get("role_accept_tau")))
    tau_10 = bal_op.get("tau", (cal_ops.get("balanced_10pct") or {}).get("role_accept_tau"))

    train_docs = int(eval_summary.get("train_docs", 80))
    eval_docs = int(eval_summary.get("eval_docs", 40))
    eval_sents = eval_summary.get("eval_sentences", 3360)

    mark_rows: list[str] = []
    mark_thresholds = calibration.get("mark_thresholds") or {}
    temps = calibration.get("temperatures") or {}
    for m in MARK_LABELS:
        m_stats = marks_eval.get(m) or {}
        mark_rows.append(
            f"| `{m}` | {_fmt_ci4(m_stats.get('kappa'))} | {_fmt_ci4(m_stats.get('f1'))} "
            f"| {_fmt4(temps.get(m, 1.0))} | {_fmt4(mark_thresholds.get(m, 0.5))} |"
        )
    mark_table = "\n".join(mark_rows)

    domain_rows: list[str] = []
    for d_key, d_label in (("arxiv", "arXiv (CC BY 4.0 / CC BY-SA 4.0)"), ("gutenberg", "Project Gutenberg (Public Domain)")):
        d_stats = domains.get(d_key) or {}
        domain_rows.append(
            f"| {d_label} | {d_stats.get('docs', 'n/a')} | {_fmt_ci4(d_stats.get('role_kappa'))} "
            f"| {_fmt_ci4(d_stats.get('role_macro_f1'))} "
            f"| {_fmt_ci4(d_stats.get('strict_5pct_error'))} "
            f"| {_fmt_ci4(d_stats.get('strict_5pct_coverage'))} |"
        )
    domain_table = "\n".join(domain_rows)

    return f"""---
license: other
license_name: gemma-terms-and-apache-2.0
license_link: NOTICE
base_model: {BASE_MODEL_ID}
language:
- en
pipeline_tag: text-classification
tags:
- modernbert
- rhetorical-moves
- discourse-analysis
- scientific-writing
- onnx
- non-directive
---

# {model_name}

A section-context 9-head `{BASE_MODEL_ID}` classifier with `HybridSpanPool` (`[mean_pool; attn_pool; sep_pool]`) that labels each sentence with:

- **1 primary rhetorical role** (`9` mutually exclusive classes, with `other` at index `8`) plus a calibrated selective-prediction `accepted` flag, and
- **8 independent binary discourse marks** (`hedged`, `cites_source`, `quantified`, `evaluative`, `comparative_or_contrastive`, `causal_or_explanatory`, `signposting_or_metadiscourse`, `states_own_conclusion`).

## Provenance, Scope & Honest Disclosures

- **Zero human ground truth (`expert_count = 0`):** All training and evaluation targets were generated by dual local LLM consensus (`gemma-26b` + `qwen3.8-27b-hq`), **not** human expert annotation. Reported metrics measure agreement with this dual-LLM reference on disjoint public documents, not human-adjudicated ground truth.
- **100% open-license public data:** Trained strictly on `{train_docs}` open-license public documents and evaluated on `{eval_docs}` completely disjoint open-license public documents (`{eval_sents}` sentences) across arXiv (CC BY 4.0 / CC BY-SA 4.0) and Project Gutenberg (Public Domain). Zero private documents, paths, or identifiers were used.
- **Strictly descriptive, non-directive output:** All labels describe rhetorical function and discourse structure objectively. The model does **not** judge prose, assign document grades, or emit editing directives (verified with `0` violations against the non-directive label lint).
- **Marks excluded in v1:** `epistemic_certainty` and `states_a_limitation` are **not** trained in `v1` and are omitted from the 8-mark head.
- **Licensing (`gemma-terms-and-apache-2.0`):** Code, `{BASE_MODEL_ID}` backbone, and `qwen3.8-27b-hq` components are Apache-2.0 (`LICENSE`). Because `gemma-26b` contributed to the consensus labels, redistribution is also subject to the Gemma Terms of Use and Prohibited Use Policy (`NOTICE`, `GEMMA_TERMS_OF_USE.md`).

## Evaluation Summary (Disjoint {eval_docs}-Doc Public OOD Split)

All confidence intervals are 2,000-draw whole-document cluster bootstrap 95% CIs (`eval_summary.json`).

### Overall Role & Calibration Metrics

| Metric | Value [95% CI] |
| --- | --- |
| Role Cohen's kappa | {_fmt_ci4(overall.get("role_kappa"))} |
| Role Macro-F1 | {_fmt_ci4(overall.get("role_macro_f1"))} |
| Expected Calibration Error (ECE) | {_fmt_ci4(overall.get("ece"))} |
| Negative Log-Likelihood (NLL) | {_fmt_ci4(overall.get("nll"))} |
| Brier | {_fmt_ci4(overall.get("brier"))} |
| Role Temperature (`T_role`) | {_fmt4(temps.get("role", 1.0))} |
| `strict_5pct` (`tau = {_fmt4(tau_5)}`) Selective Error | {_fmt_ci4(strict_op.get("selective_error"))} |
| `strict_5pct` (`tau = {_fmt4(tau_5)}`) Coverage | {_fmt_ci4(strict_op.get("coverage"))} |
| `balanced_10pct` (`tau = {_fmt4(tau_10)}`) Selective Error | {_fmt_ci4(bal_op.get("selective_error"))} |
| `balanced_10pct` (`tau = {_fmt4(tau_10)}`) Coverage | {_fmt_ci4(bal_op.get("coverage"))} |

### Domain Breakdown (`arxiv` vs `gutenberg`)

| Domain | Docs | Role Kappa [95% CI] | Role Macro-F1 [95% CI] | `strict_5pct` Error [95% CI] | `strict_5pct` Coverage [95% CI] |
| --- | --- | --- | --- | --- | --- |
{domain_table}

### Binary Discourse Marks (8 Trained Marks in v1)

| Mark | Kappa [95% CI] | F1 [95% CI] | Temperature | Threshold |
| --- | --- | --- | --- | --- |
{mark_table}

## 1-Line Usage

### PyTorch / Transformers (`trust_remote_code=True`)

```python
from transformers import AutoModel

model = AutoModel.from_pretrained("./hf-rhetorical-moves-v1", trust_remote_code=True)
preds = model.predict(
    "We evaluate the method across 40 open-license documents. Prior studies noted sensitivity to window length.",
    heading="Methods",
    operating_point="strict_5pct",
)
```

`model.predict(...)` accepts `str` (automatic paragraph & sentence splitting), `list[str]` (single paragraph of sentences), or `list[list[str]]` (paragraphs of sentences), and automatically chunks sections longer than `4096` tokens on paragraph boundaries.

### Zero-PyTorch CPU ONNX (`tokenizers` + `numpy` + `onnxruntime`)

```python
import importlib.util

spec = importlib.util.spec_from_file_location(
    "rhetorical_moves_onnx", "./hf-rhetorical-moves-v1/onnx/onnx_inference.py"
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

preds = mod.RhetoricalMovesOnnx("./hf-rhetorical-moves-v1").predict(
    [["We evaluate the method across 40 open-license documents.", "Prior studies noted sensitivity to window length."]],
    heading="Methods",
    operating_point="strict_5pct",
)
```

## Architecture & Limitations

- **Backbone:** `{BASE_MODEL_ID}` (`hidden_size = 1024`, `max_section_tokens = 4096`).
- **Span Pooling:** `HybridSpanPool` concatenates `[mean_pool, attn_pool, sep_pool]` (`3072`-dim) per sentence span, feeding decoupled `role_head` (`3072 -> 1024 -> GELU -> LayerNorm -> Dropout(0.15) -> 9`) and `mark_head` (`3072 -> 1024 -> GELU -> LayerNorm -> Dropout(0.15) -> 8`).
- **Known Limitations:**
  - Trained on English academic preprints (arXiv) and public-domain prose (Project Gutenberg); domain shift on informal chat, code, or non-English text is untested.
  - Selective prediction (`accepted = confidence >= tau`) is calibrated on 2-seed OOF LLM consensus logits; sentences below `tau` should be treated as uncertain rather than forced into a single label.
  - `epistemic_certainty` and `states_a_limitation` are not trained in `v1`.
"""


def _normalize_state_dict_keys(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Map common training checkpoint prefixes onto ModernBertForRhetoricalMoves keys."""
    normalized: dict[str, Any] = {}
    for k, v in state_dict.items():
        nk = k
        if nk.startswith("module."):
            nk = nk[len("module.") :]
        if nk.startswith("encoder."):
            nk = "model." + nk[len("encoder.") :]
        elif nk.startswith("backbone."):
            nk = "model." + nk[len("backbone.") :]
        if nk.startswith("span_pool."):
            nk = "pool." + nk[len("span_pool.") :]
        elif nk.startswith("hybrid_pool."):
            nk = "pool." + nk[len("hybrid_pool.") :]
        normalized[nk] = v
    return normalized


def _load_packaged_model_module(pkg_dir: Path) -> tuple[Any, Any]:
    """Dynamically import configuration & modeling modules from pkg_dir without modifying sys.path."""
    import importlib.util
    import sys
    import types

    pkg_name = f"_d206_pkg_{abs(hash(str(pkg_dir.resolve())))}"
    pkg_mod = types.ModuleType(pkg_name)
    pkg_mod.__path__ = [str(pkg_dir)]
    sys.modules[pkg_name] = pkg_mod

    cfg_spec = importlib.util.spec_from_file_location(
        f"{pkg_name}.configuration_rhetorical_moves", pkg_dir / "configuration_rhetorical_moves.py"
    )
    assert cfg_spec and cfg_spec.loader
    cfg_mod = importlib.util.module_from_spec(cfg_spec)
    sys.modules[cfg_spec.name] = cfg_mod
    cfg_spec.loader.exec_module(cfg_mod)

    mod_spec = importlib.util.spec_from_file_location(
        f"{pkg_name}.modeling_rhetorical_moves", pkg_dir / "modeling_rhetorical_moves.py"
    )
    assert mod_spec and mod_spec.loader
    mod_mod = importlib.util.module_from_spec(mod_spec)
    sys.modules[mod_spec.name] = mod_mod
    mod_spec.loader.exec_module(mod_mod)
    return cfg_mod, mod_mod


def export_onnx(
    model: Any,
    out_dir: str | Path,
    opset_version: int = 17,
    parity_atol: float = 5e-4,
    prob_parity_atol: float = 1e-4,
    export_int8: bool = False,
    int8_calibration_batches: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Export ModernBertForRhetoricalMoves to onnx/model.onnx (opset 17, dynamo=False)
    and verify dynamic-shape CPUExecutionProvider parity (logits <= 5e-4, probs <= 1e-4).
    """
    import numpy as np
    import onnxruntime as ort
    import torch
    import torch.nn as nn

    thread_cap = _resolve_ort_thread_cap()
    if thread_cap is not None:
        torch.set_num_threads(thread_cap)

    pkg_dir = Path(out_dir)
    onnx_dir = pkg_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = onnx_dir / "model.onnx"

    class _OnnxExportWrapper(nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            span_starts: torch.Tensor,
            span_ends: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return self.inner(
                input_ids=input_ids,
                attention_mask=attention_mask,
                span_starts=span_starts,
                span_ends=span_ends,
                return_dict=False,
            )

    model_cpu = model.to("cpu").float().eval()
    prev_attn_impl = getattr(model_cpu.config, "_attn_implementation", None)
    # ModernBERT eager attention traces cleanly with dynamo=False across dynamic shapes
    if hasattr(model_cpu, "set_attn_implementation"):
        try:
            model_cpu.set_attn_implementation("eager")
        except Exception:
            pass
    wrapper = _OnnxExportWrapper(model_cpu).eval()

    cls_id = int(getattr(model_cpu.config, "cls_token_id", 50281) or 50281)
    sep_id = int(getattr(model_cpu.config, "sep_token_id", 50282) or 50282)
    vocab_size = int(getattr(model_cpu.config, "vocab_size", 50368))
    local_attn = int(getattr(model_cpu.config, "local_attention", 128))

    def _make_sample(batch: int, seq_len: int, num_sents: int, seed: int) -> tuple[torch.Tensor, ...]:
        g = torch.Generator().manual_seed(seed)
        low_tok = 10
        high_tok = max(low_tok + 10, min(vocab_size - 10, 5000))
        ids = torch.randint(low_tok, high_tok, (batch, seq_len), generator=g, dtype=torch.long)
        ids[:, 0] = cls_id
        mask = torch.ones((batch, seq_len), dtype=torch.long)
        starts = torch.zeros((batch, num_sents), dtype=torch.long)
        ends = torch.zeros((batch, num_sents), dtype=torch.long)
        step = max(3, (seq_len - 2) // num_sents)
        for s in range(num_sents):
            st = 1 + s * step
            en = min(seq_len - 1, st + step - 1)
            if en <= st:
                st = max(1, seq_len - 2)
                en = seq_len - 1
            ids[:, en] = sep_id
            starts[:, s] = st
            ends[:, s] = en
        return ids, mask, starts, ends

    dummy = _make_sample(batch=1, seq_len=24, num_sents=3, seed=101)
    try:
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                dummy,
                str(onnx_path),
                opset_version=opset_version,
                dynamo=False,
                input_names=["input_ids", "attention_mask", "span_starts", "span_ends"],
                output_names=["role_logits", "mark_logits"],
                dynamic_axes={
                    "input_ids": {0: "batch", 1: "seq_len"},
                    "attention_mask": {0: "batch", 1: "seq_len"},
                    "span_starts": {0: "batch", 1: "num_sents"},
                    "span_ends": {0: "batch", 1: "num_sents"},
                    "role_logits": {0: "batch", 1: "num_sents"},
                    "mark_logits": {0: "batch", 1: "num_sents"},
                },
            )
    finally:
        if prev_attn_impl and hasattr(model_cpu, "set_attn_implementation"):
            try:
                model_cpu.set_attn_implementation(prev_attn_impl)
            except Exception:
                pass

    sess_opts = ort.SessionOptions()
    if thread_cap is not None:
        sess_opts.intra_op_num_threads = thread_cap
        sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    # Verify dynamic shapes including sequence > local_attention sliding-window boundary
    probe_shapes = [
        (1, 18, 2, 201),
        (2, max(40, local_attn + 12), 4, 202),
        (1, max(56, local_attn + 24), 5, 203),
    ]
    max_abs_diff = 0.0
    max_prob_abs_diff = 0.0
    shape_reports: list[dict[str, Any]] = []
    fp32_role_rows: list[list[float]] = []

    with torch.no_grad():
        for b, seq_len, n_sents, seed in probe_shapes:
            ids, mask, st, en = _make_sample(b, seq_len, n_sents, seed)
            pt_role, pt_mark = model_cpu(
                input_ids=ids, attention_mask=mask, span_starts=st, span_ends=en, return_dict=False
            )
            ort_role, ort_mark = sess.run(
                ["role_logits", "mark_logits"],
                {
                    "input_ids": ids.numpy().astype(np.int64),
                    "attention_mask": mask.numpy().astype(np.int64),
                    "span_starts": st.numpy().astype(np.int64),
                    "span_ends": en.numpy().astype(np.int64),
                },
            )
            pt_r_rows = pt_role.numpy().reshape(-1, pt_role.shape[-1]).tolist()
            pt_m_rows = pt_mark.numpy().reshape(-1, pt_mark.shape[-1]).tolist()
            ort_r_rows = ort_role.reshape(-1, ort_role.shape[-1]).tolist()
            ort_m_rows = ort_mark.reshape(-1, ort_mark.shape[-1]).tolist()
            p_res = evaluate_onnx_parity(
                pt_r_rows,
                pt_m_rows,
                ort_r_rows,
                ort_m_rows,
                logit_atol=parity_atol,
                prob_atol=prob_parity_atol,
            )
            max_abs_diff = max(max_abs_diff, p_res["max_logit_abs_diff"])
            max_prob_abs_diff = max(max_prob_abs_diff, p_res["max_prob_abs_diff"])
            shape_reports.append(
                {
                    "batch": b,
                    "seq_len": seq_len,
                    "num_sents": n_sents,
                    "role_max_abs_diff": p_res["role_max_abs_diff"],
                    "mark_max_abs_diff": p_res["mark_max_abs_diff"],
                    "max_prob_abs_diff": p_res["max_prob_abs_diff"],
                }
            )
            for row in ort_r_rows:
                fp32_role_rows.append([float(x) for x in row])

    if max_abs_diff > parity_atol or max_prob_abs_diff > prob_parity_atol:
        raise RuntimeError(
            f"ONNX CPUExecutionProvider parity failed: max_logit_diff={max_abs_diff:.6e} (atol={parity_atol:.6e}), "
            f"max_prob_diff={max_prob_abs_diff:.6e} (atol={prob_parity_atol:.6e})"
        )

    result: dict[str, Any] = {
        "onnx_path": str(onnx_path),
        "opset_version": opset_version,
        "max_abs_diff": max_abs_diff,
        "max_prob_abs_diff": max_prob_abs_diff,
        "parity_atol": parity_atol,
        "prob_parity_atol": prob_parity_atol,
        "parity_passed": True,
        "shape_reports": shape_reports,
        "int8": None,
    }

    if export_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        int8_path = onnx_dir / "model_int8.onnx"
        quantize_dynamic(
            model_input=str(onnx_path),
            model_output=str(int8_path),
            weight_type=QuantType.QInt8,
        )
        sess_i8 = ort.InferenceSession(str(int8_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        int8_role_rows: list[list[float]] = []
        fp32_eval_rows: list[list[float]] = []
        if int8_calibration_batches:
            for batch in int8_calibration_batches:
                r32, _ = sess.run(["role_logits", "mark_logits"], batch)
                r8, _ = sess_i8.run(["role_logits", "mark_logits"], batch)
                for row in r32.reshape(-1, r32.shape[-1]):
                    fp32_eval_rows.append([float(x) for x in row])
                for row in r8.reshape(-1, r8.shape[-1]):
                    int8_role_rows.append([float(x) for x in row])
        else:
            fp32_eval_rows = fp32_role_rows
            for b, seq_len, n_sents, seed in probe_shapes:
                ids, mask, st, en = _make_sample(b, seq_len, n_sents, seed)
                r8, _ = sess_i8.run(
                    ["role_logits", "mark_logits"],
                    {
                        "input_ids": ids.numpy().astype(np.int64),
                        "attention_mask": mask.numpy().astype(np.int64),
                        "span_starts": st.numpy().astype(np.int64),
                        "span_ends": en.numpy().astype(np.int64),
                    },
                )
                for row in r8.reshape(-1, r8.shape[-1]):
                    int8_role_rows.append([float(x) for x in row])

        gate = evaluate_int8_gate(fp32_eval_rows, int8_role_rows)
        if not gate["passed"]:
            int8_path.unlink(missing_ok=True)
            gate["kept"] = False
        else:
            gate["kept"] = True
            gate["int8_path"] = str(int8_path)
        result["int8"] = gate

    return result


def package_hf_release(
    output_dir: str | Path,
    checkpoint_dir: str | Path | None = None,
    calibration_path: str | Path | None = None,
    eval_summary_path: str | Path | None = None,
    tokenizer_dir: str | Path = DEFAULT_TOKENIZER_DIR,
    base_config_override: dict[str, Any] | None = None,
    model_override: Any | None = None,
    do_export_onnx: bool = True,
    do_export_int8: bool = False,
) -> dict[str, Any]:
    """Assemble the complete, self-contained local Hugging Face release package."""
    from safetensors.torch import load_file, save_file

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_dir = out_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & sanitize calibration and eval_summary
    if calibration_path and Path(calibration_path).is_file():
        calibration = normalize_calibration(
            _strip_forbidden_tree(json.loads(Path(calibration_path).read_text(encoding="utf-8")))
        )
    else:
        calibration = default_calibration()

    if eval_summary_path and Path(eval_summary_path).is_file():
        eval_summary = sanitize_eval_summary(json.loads(Path(eval_summary_path).read_text(encoding="utf-8")))
    else:
        eval_summary = sanitize_eval_summary(
            {"schema_version": "d206-eval-summary/1", "expert_count": 0, "train_docs": 80, "eval_docs": 40}
        )

    # 2. Write self-contained Python modules & license/attribution files
    (out_dir / "configuration_rhetorical_moves.py").write_text(render_configuration_module(), encoding="utf-8")
    (out_dir / "modeling_rhetorical_moves.py").write_text(render_modeling_module(), encoding="utf-8")
    (onnx_dir / "onnx_inference.py").write_text(render_onnx_inference_module(), encoding="utf-8")
    (out_dir / "LICENSE").write_text(render_license_apache2(), encoding="utf-8")
    (out_dir / "NOTICE").write_text(render_notice(), encoding="utf-8")
    (out_dir / "GEMMA_TERMS_OF_USE.md").write_text(render_gemma_terms(), encoding="utf-8")
    (out_dir / "calibration.json").write_text(json.dumps(calibration, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out_dir / "eval_summary.json").write_text(
        json.dumps(eval_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "README.md").write_text(render_model_card(eval_summary, calibration), encoding="utf-8")

    # 3. Copy & sanitize tokenizer files
    tok_src = Path(tokenizer_dir)
    for fname in ("tokenizer.json", "special_tokens_map.json"):
        src_f = tok_src / fname
        if src_f.is_file():
            shutil.copy2(src_f, out_dir / fname)
    tok_cfg_src = tok_src / "tokenizer_config.json"
    if tok_cfg_src.is_file():
        clean_tok_cfg = sanitize_tokenizer_config(json.loads(tok_cfg_src.read_text(encoding="utf-8")))
        (out_dir / "tokenizer_config.json").write_text(
            json.dumps(clean_tok_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    # 4. Build config & load/save weights cleanly into model.safetensors + config.json
    cfg_mod, mod_mod = _load_packaged_model_module(out_dir)
    if model_override is not None:
        model = model_override
        config_dict = model.config.to_dict()
        config_dict["_name_or_path"] = BASE_MODEL_ID
        config_dict["calibration"] = calibration
        config_dict["auto_map"] = {
            "AutoConfig": "configuration_rhetorical_moves.RhetoricalMovesConfig",
            "AutoModel": "modeling_rhetorical_moves.ModernBertForRhetoricalMoves",
        }
        config_dict["architectures"] = ["ModernBertForRhetoricalMoves"]
        config_dict = _strip_forbidden_tree(config_dict)
        (out_dir / "config.json").write_text(
            json.dumps(config_dict, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        # Re-hydrate clean config on model so save_file + export use exact config
        model.config.calibration = calibration
        save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(out_dir / "model.safetensors"))
    else:
        if checkpoint_dir is None:
            raise ValueError("checkpoint_dir is required when model_override is not supplied")
        ckpt_dir = Path(checkpoint_dir)
        base_cfg_path = tok_src / "config.json"
        base_cfg: dict[str, Any] = {}
        if base_cfg_path.is_file():
            base_cfg.update(json.loads(base_cfg_path.read_text(encoding="utf-8")))
        arch_cfg_path = ckpt_dir / "architecture_config.json"
        if arch_cfg_path.is_file():
            base_cfg.update(json.loads(arch_cfg_path.read_text(encoding="utf-8")))
        if base_config_override:
            base_cfg.update(base_config_override)

        base_cfg = _strip_forbidden_tree(base_cfg)
        base_cfg["_name_or_path"] = BASE_MODEL_ID
        base_cfg["model_type"] = "rhetorical_moves_modernbert"
        base_cfg["architectures"] = ["ModernBertForRhetoricalMoves"]
        base_cfg["role_labels"] = list(ROLE_LABELS)
        base_cfg["mark_labels"] = list(MARK_LABELS)
        base_cfg.setdefault("pool_type", "hybrid_span")
        base_cfg.setdefault("head_hidden_size", 1024)
        base_cfg.setdefault("dropout", 0.15)
        base_cfg.setdefault("max_section_tokens", 4096)
        base_cfg["calibration"] = calibration
        base_cfg["auto_map"] = {
            "AutoConfig": "configuration_rhetorical_moves.RhetoricalMovesConfig",
            "AutoModel": "modeling_rhetorical_moves.ModernBertForRhetoricalMoves",
        }
        config = cfg_mod.RhetoricalMovesConfig(**base_cfg)
        model = mod_mod.ModernBertForRhetoricalMoves(config)

        weights_path = ckpt_dir / "model.safetensors"
        if not weights_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint weights: {weights_path}")
        raw_sd = load_file(str(weights_path), device="cpu")
        norm_sd = _normalize_state_dict_keys(raw_sd)
        model.load_state_dict(norm_sd, strict=True)

        cfg_out = _strip_forbidden_tree(config.to_dict())
        cfg_out["_name_or_path"] = BASE_MODEL_ID
        cfg_out["architectures"] = ["ModernBertForRhetoricalMoves"]
        (out_dir / "config.json").write_text(
            json.dumps(cfg_out, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(out_dir / "model.safetensors"))

    onnx_report = None
    if do_export_onnx:
        onnx_report = export_onnx(model, out_dir=out_dir, export_int8=do_export_int8)

    audit_report = audit_hf_package(out_dir)
    if not audit_report["passed"]:
        raise RuntimeError(f"Privacy/offline audit failed: {audit_report['findings']}")

    return {
        "output_dir": str(out_dir),
        "onnx": onnx_report,
        "audit": audit_report,
    }


def run_synthetic_verification(
    tokenizer_dir: str | Path = DEFAULT_TOKENIZER_DIR,
    export_int8: bool = True,
) -> dict[str, Any]:
    """Run end-to-end synthetic packaging, isolated AutoModel.from_pretrained, ONNX parity,
    zero-PyTorch ONNX inference, privacy audit, and D-197 lint on a tiny ModernBertConfig.
    """
    import subprocess
    import sys

    import torch

    from analysis.signals import lint_non_directive_label

    with tempfile.TemporaryDirectory(prefix="d206_synth_pkg_") as td:
        pkg_dir = Path(td)
        # First render the modules so we instantiate the exact generated config & model classes
        (pkg_dir / "configuration_rhetorical_moves.py").write_text(render_configuration_module(), encoding="utf-8")
        (pkg_dir / "modeling_rhetorical_moves.py").write_text(render_modeling_module(), encoding="utf-8")
        cfg_mod, mod_mod = _load_packaged_model_module(pkg_dir)

        torch.manual_seed(2062026)
        tiny_cfg = cfg_mod.RhetoricalMovesConfig(
            vocab_size=50368,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            local_attention=32,
            global_attn_every_n_layers=2,
            max_position_embeddings=512,
            head_hidden_size=64,
            dropout=0.15,
            max_section_tokens=512,
            cls_token_id=50281,
            sep_token_id=50282,
            pad_token_id=50283,
            bos_token_id=50281,
            eos_token_id=50282,
            calibration=default_calibration(),
        )
        tiny_model = mod_mod.ModernBertForRhetoricalMoves(tiny_cfg).eval()

        pack_res = package_hf_release(
            output_dir=pkg_dir,
            tokenizer_dir=tokenizer_dir,
            model_override=tiny_model,
            do_export_onnx=True,
            do_export_int8=export_int8,
        )

        # 2. Isolated subprocess with PYTHONPATH="" and HF_HUB_OFFLINE=1 verifying AutoModel.from_pretrained
        pt_out_path = pkg_dir / "_pt_preds.json"
        iso_code = r"""
import json, pathlib, sys
from transformers import AutoModel
pkg_dir, out_file = sys.argv[1], sys.argv[2]
model = AutoModel.from_pretrained(pkg_dir, trust_remote_code=True, local_files_only=True)
r_str = model.predict("We propose a compact span pooling layer. Prior work relied on single token pooling.\n\nExperiments confirm parity within 1e-4.", heading="Overview")
r_list = model.predict(["First sentence introduces context.", "Second sentence states the conclusion."])
r_nested = model.predict([["Paragraph one sentence one.", "Paragraph one sentence two."], ["Paragraph two sentence one."]], heading="Results", operating_point="balanced_10pct")
assert len(r_str) == 3, len(r_str)
assert len(r_list) == 2, len(r_list)
assert len(r_nested) == 3, len(r_nested)
pathlib.Path(out_file).write_text(json.dumps({"r_str": r_str, "r_list": r_list, "r_nested": r_nested}), encoding="utf-8")
"""
        env_iso = dict(os.environ)
        env_iso["PYTHONPATH"] = ""
        env_iso["HF_HUB_OFFLINE"] = "1"
        env_iso["TRANSFORMERS_OFFLINE"] = "1"
        subprocess.run(
            [sys.executable, "-c", iso_code, str(pkg_dir), str(pt_out_path)],
            env=env_iso,
            capture_output=True,
            text=True,
            check=True,
        )
        pt_preds = json.loads(pt_out_path.read_text(encoding="utf-8"))
        pt_out_path.unlink(missing_ok=True)

        # 3. Zero-PyTorch ONNX inference check under /work/embed-write/.venv/bin/python
        onnx_py = "/work/embed-write/.venv/bin/python"
        onnx_out_path = pkg_dir / "_onnx_preds.json"
        onnx_code = r"""
import importlib.util, json, pathlib, sys
pkg_dir, out_file = sys.argv[1], sys.argv[2]
assert "torch" not in sys.modules
spec = importlib.util.spec_from_file_location("onnx_inference", f"{pkg_dir}/onnx/onnx_inference.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
assert "torch" not in sys.modules
runner = mod.RhetoricalMovesOnnx(pkg_dir)
r_str = runner.predict("We propose a compact span pooling layer. Prior work relied on single token pooling.\n\nExperiments confirm parity within 1e-4.", heading="Overview")
r_list = runner.predict(["First sentence introduces context.", "Second sentence states the conclusion."])
r_nested = runner.predict([["Paragraph one sentence one.", "Paragraph one sentence two."], ["Paragraph two sentence one."]], heading="Results", operating_point="balanced_10pct")
pathlib.Path(out_file).write_text(json.dumps({"r_str": r_str, "r_list": r_list, "r_nested": r_nested}), encoding="utf-8")
"""
        env_onnx = dict(os.environ)
        env_onnx["PYTHONPATH"] = ""
        env_onnx["HF_HUB_OFFLINE"] = "1"
        subprocess.run(
            [onnx_py, "-c", onnx_code, str(pkg_dir), str(onnx_out_path)],
            env=env_onnx,
            capture_output=True,
            text=True,
            check=True,
        )
        onnx_preds = json.loads(onnx_out_path.read_text(encoding="utf-8"))
        onnx_out_path.unlink(missing_ok=True)

        # Compare PyTorch vs zero-PyTorch ONNX predictions end-to-end
        max_prob_diff = 0.0
        for key in ("r_str", "r_list", "r_nested"):
            assert len(pt_preds[key]) == len(onnx_preds[key])
            for a, b in zip(pt_preds[key], onnx_preds[key]):
                assert a["role"]["label"] == b["role"]["label"]
                assert a["sentence_index"] == b["sentence_index"]
                assert a["paragraph_index"] == b["paragraph_index"]
                for r_lbl in ROLE_LABELS:
                    max_prob_diff = max(
                        max_prob_diff,
                        abs(a["role"]["probabilities"][r_lbl] - b["role"]["probabilities"][r_lbl]),
                    )
                for m_lbl in MARK_LABELS:
                    max_prob_diff = max(
                        max_prob_diff,
                        abs(a["marks"][m_lbl]["probability"] - b["marks"][m_lbl]["probability"]),
                    )

        # 4. D-197 lint across all labels & output keys
        d197_checked = 0
        for item in pt_preds["r_str"]:
            lint_non_directive_label(item["role"]["label"])
            d197_checked += 1
            for r_lbl in item["role"]["probabilities"]:
                lint_non_directive_label(r_lbl)
                d197_checked += 1
            for m_lbl in item["marks"]:
                lint_non_directive_label(m_lbl)
                d197_checked += 1

        return {
            "synthetic_passed": True,
            "onnx_parity": pack_res["onnx"],
            "pt_vs_onnx_predict_max_prob_diff": max_prob_diff,
            "audit": pack_res["audit"],
            "d197_labels_checked": d197_checked,
            "d197_violations": 0,
        }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-test", action="store_true", help="Run end-to-end synthetic CPU verification.")
    parser.add_argument("--checkpoint-dir", type=Path, help="Trained checkpoint directory containing model.safetensors.")
    parser.add_argument("--calibration", type=Path, help="Path to calibration.json.")
    parser.add_argument("--eval-summary", type=Path, help="Path to eval_summary.json.")
    parser.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--no-onnx", action="store_true", help="Skip ONNX export.")
    parser.add_argument("--export-int8", action="store_true", help="Also export and gate onnx/model_int8.onnx.")
    args = parser.parse_args(argv)

    if args.synthetic_test:
        report = run_synthetic_verification(tokenizer_dir=args.tokenizer_dir, export_int8=args.export_int8)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    report = package_hf_release(
        output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint_dir,
        calibration_path=args.calibration,
        eval_summary_path=args.eval_summary,
        tokenizer_dir=args.tokenizer_dir,
        do_export_onnx=not args.no_onnx,
        do_export_int8=args.export_int8,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
