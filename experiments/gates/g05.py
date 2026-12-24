"""G-05 formal gate runner: sequence-fit detectors and Stage-1 D-190/D-191 evidence.

Supports two execution modes:
1. Synthetic perturbation mode (backward-compatible): takes ``LabelledSection``
   sequences (``config["sections"]`` or ``config["loader"]``), perturbs held-out
   sections with ``analysis.perturb.perturb``, and scores with
   ``experiments.metrics.sequence_fit.score``.
2. Stage-1 D-190 Option C1 + D-191 Options B1 & C1 evidence aggregation mode:
   evaluates frozen audited Public OOD-01 artifacts from ``MV-149`` (placement:
   ``qwen_top4_argmax_fixed_ge6``) and ``MV-153`` (missing-move:
   ``all_student_eligible`` / ``soft`` / ``public_ood`` operational arms and
   Task B beyond-topic ``delta_presence_macro_auc``), plus optional ``G-05.3``
   operator review answers (~20 sequence-fit flags on real drafts).

Confirmed re-scoped advisory flag bar (D-190 Option C1 & D-191 Options B1 + C1):
  - ``precision >= 0.80``
  - ``ff_clean_per_doc <= 0.50``
  - conservative advisory recall accepted (``[0.14, 0.28]`` target range,
    ``>= 0.10`` floor so a degenerate zero-recall arm cannot pass)
  - ``G-05.3`` operator review is required before any ``passed`` verdict;
    without it, ``verdict_hint`` stays ``pending_g05_3_operator_review``.

Stdlib-only (zero torch/numpy imports). Refuses writing into
``experiments/results/`` from CLI (draft mode only writes under ``--out``).
Unwired by design in product code; ``experiments/results/G-05.md`` is
operator-only merge per D-002/D-010.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping

from analysis.detectors import Detectors
from analysis.expected_moves import ExpectedMoves
from analysis.perturb import KINDS, log_record, perturb
from analysis.transitions import LabelledSection, TransitionStats
from experiments.metrics.sequence_fit import score, to_record

gate_id = "g05"

DEFAULT_MIN_PRECISION: float = 0.80
DEFAULT_MAX_FF_PER_DOC: float = 0.50
DEFAULT_MIN_ADVISORY_RECALL: float = 0.10
DEFAULT_ADVISORY_RECALL_RANGE: tuple[float, float] = (0.14, 0.28)

PLACEMENT_ARM = "qwen_top4_argmax_fixed_ge6"
MISSING_MOVE_PRIMARY_ARM = "d161_move_plus_marks"
MISSING_MOVE_ARMS: tuple[str, ...] = (
    "d161_move_plus_marks",
    "d161_move_cooc",
    "hybrid_oof",
)

PROVENANCE_STAGE1_LLM = "LLM-built / self-supervised, provisional, no expert judgment"
PROVENANCE_OPERATOR_REVIEW = "operator_review"

_Z95 = 1.959963984540054
_REPO_RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
_DEFAULT_PREREG_PATH = Path(__file__).resolve().parent.parent / "preregistration" / "g05.json"
_DEFAULT_MV149_PATH = Path("/work/embed-write/output/moves/mv149-r313/results.json")
_DEFAULT_MV153_PATH = Path("/work/embed-write/output/moves/mv153-r313/results.json")
_DEFAULT_OUT_DIR = Path("/work/embed-write/output/g05-draft")

_USEFUL_VERDICTS = frozenset({"useful", "valid", "true_positive", "tp", "yes", "helpful_flag"})
_FALSE_ALARM_VERDICTS = frozenset({"false_alarm", "false_positive", "fp", "invalid", "false_flag"})
_NOT_USEFUL_VERDICTS = frozenset({"not_useful", "no", "arguable_or_minor"})
_UNSURE_VERDICTS = frozenset({"unsure", "uncertain"})


def _r(v: float | None, digits: int = 6) -> float | None:
    return None if v is None else round(float(v), digits)


def _wilson(successes: int, n: int) -> list[float] | None:
    if not n:
        return None
    p = successes / n
    denom = 1 + _Z95 ** 2 / n
    centre = (p + _Z95 ** 2 / (2 * n)) / denom
    half = _Z95 * math.sqrt(p * (1 - p) / n + _Z95 ** 2 / (4 * n * n)) / denom
    return [round(max(0.0, centre - half), 6), round(min(1.0, centre + half), 6)]


def _bootstrap_mean(values: list, rng: random.Random, n_resamples: int) -> list | None:
    k = len(values)
    if not k:
        return None
    means = sorted(sum(values[rng.randrange(k)] for _ in range(k)) / k
                   for _ in range(n_resamples))
    return [round(means[int(0.025 * n_resamples)], 6),
            round(means[max(int(0.975 * n_resamples) - 1, 0)], 6)]


def _sections(config: Mapping[str, Any], key: str, default=None) -> list:
    if key == "sections" and key not in config and "loader" in config:
        value = config["loader"]()
    else:
        value = config.get(key, default)
    if value is None:
        raise ValueError(f"g05 requires config[{key!r}] or a loader hook")
    sections = list(value)
    if not sections:
        raise ValueError(f"g05 requires a non-empty {key} sequence")
    for s in sections:
        if not isinstance(s, LabelledSection):
            raise TypeError(f"{key} must contain LabelledSection, got {type(s).__name__}")
    return sections


def _check_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    f = float(value)
    if math.isnan(f) or math.isinf(f):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return f


def _check_rate(value: Any, name: str) -> float:
    f = _check_finite(value, name)
    if not (0.0 <= f <= 1.0):
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")
    return f


def _check_nonneg_finite(value: Any, name: str) -> float:
    f = _check_finite(value, name)
    if f < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return f


def _check_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _check_zero_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value != 0:
        raise ValueError(f"{name} fail-closed: must be integer 0, got {value!r}")
    return 0


def _check_zero_spend(value: Any, name: str) -> float:
    f = _check_finite(value, name)
    if f != 0.0:
        raise ValueError(f"{name} fail-closed: cloud_spend_usd must be 0.0, got {value!r}")
    return 0.0


def _extract_metric_ci(obj: Any, name: str, *, kind: str = "rate") -> dict[str, Any]:
    if not isinstance(obj, Mapping):
        raise ValueError(f"{name}: expected metric mapping, got {type(obj).__name__}")
    check = {
        "rate": _check_rate,
        "nonneg": _check_nonneg_finite,
        "finite": _check_finite,
    }[kind]
    fig = check(obj.get("figure"), f"{name}.figure")
    lo = check(obj.get("ci_lo"), f"{name}.ci_lo")
    hi = check(obj.get("ci_hi"), f"{name}.ci_hi")
    if lo > hi:
        raise ValueError(f"{name}: ci_lo ({lo}) > ci_hi ({hi})")
    return {
        "figure": _r(fig),
        "ci": [_r(lo), _r(hi)],
    }


def _load_json_input(source: Any, name: str, *, allow_list: bool = False) -> Any:
    if isinstance(source, Mapping):
        return dict(source)
    if allow_list and isinstance(source, list):
        return list(source)
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise ValueError(f"{name}: input file not found at {path}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"{name}: cannot read valid JSON from {path}: {exc}") from exc
        if isinstance(data, dict) or (allow_list and isinstance(data, list)):
            return data
        expected = "JSON object or list" if allow_list else "JSON object"
        raise ValueError(f"{name}: expected {expected} in {path}")
    raise ValueError(f"g05 requires {name!r} as a mapping or JSON path")


def _extract_policy(prereg: Mapping[str, Any] | None) -> dict[str, Any]:
    min_p = DEFAULT_MIN_PRECISION
    max_ff = DEFAULT_MAX_FF_PER_DOC
    min_r = DEFAULT_MIN_ADVISORY_RECALL
    r_range = list(DEFAULT_ADVISORY_RECALL_RANGE)

    if prereg is not None:
        if not isinstance(prereg, Mapping):
            raise ValueError("prereg must be a mapping")
        pol = prereg.get("policy", {})
        if not isinstance(pol, Mapping):
            raise ValueError("prereg.policy must be a mapping")
        if "min_precision" in pol:
            min_p = _check_rate(pol["min_precision"], "prereg.policy.min_precision")
        if "max_false_flags_per_doc" in pol:
            max_ff = _check_nonneg_finite(
                pol["max_false_flags_per_doc"], "prereg.policy.max_false_flags_per_doc"
            )
        if "min_advisory_recall" in pol:
            min_r = _check_rate(pol["min_advisory_recall"], "prereg.policy.min_advisory_recall")
        if "advisory_recall_range" in pol:
            rr = pol["advisory_recall_range"]
            if not isinstance(rr, (list, tuple)) or len(rr) != 2:
                raise ValueError("prereg.policy.advisory_recall_range must be a 2-item list")
            r_lo = _check_rate(rr[0], "prereg.policy.advisory_recall_range[0]")
            r_hi = _check_rate(rr[1], "prereg.policy.advisory_recall_range[1]")
            if r_lo > r_hi:
                raise ValueError("prereg.policy.advisory_recall_range lo > hi")
            r_range = [_r(r_lo), _r(r_hi)]

    return {
        "min_precision": _r(min_p),
        "max_false_flags_per_doc": _r(max_ff),
        "min_advisory_recall": _r(min_r),
        "advisory_recall_range": r_range,
    }


def _check_arm_bar(
    precision: float, ff_per_doc: float, recall: float, policy: Mapping[str, Any]
) -> dict[str, bool]:
    p_ok = precision >= policy["min_precision"]
    ff_ok = ff_per_doc <= policy["max_false_flags_per_doc"]
    r_ok = recall >= policy["min_advisory_recall"]
    return {
        "precision_ok": p_ok,
        "ff_ok": ff_ok,
        "recall_floor_ok": r_ok,
        "clears_d190_c1": p_ok and ff_ok and r_ok,
    }


def _validate_mv149(mv: Mapping[str, Any], policy: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(mv, Mapping):
        raise ValueError("mv149_data must be a mapping")
    _check_zero_spend(mv.get("cloud_spend_usd"), "mv149.cloud_spend_usd")

    iso = mv.get("isolation")
    if not isinstance(iso, Mapping):
        raise ValueError("mv149 fail-closed: missing isolation block")
    if "test_half_overlap" not in iso:
        raise ValueError("mv149 fail-closed: missing isolation.test_half_overlap")
    if "mv33_overlap" not in iso:
        raise ValueError("mv149 fail-closed: missing isolation.mv33_overlap")
    _check_zero_int(iso["test_half_overlap"], "mv149.isolation.test_half_overlap")
    _check_zero_int(iso["mv33_overlap"], "mv149.isolation.mv33_overlap")
    for k, v in iso.items():
        if k.endswith("test_half_overlap") or k.endswith("mv33_overlap"):
            _check_zero_int(v, f"mv149.isolation.{k}")

    arms = mv.get("arms")
    if not isinstance(arms, Mapping) or not isinstance(arms.get(PLACEMENT_ARM), Mapping):
        raise ValueError(f"mv149 fail-closed: missing arms.{PLACEMENT_ARM}")
    arm = arms[PLACEMENT_ARM]

    p_op = _extract_metric_ci(arm.get("p_op"), "mv149.p_op", kind="rate")
    ff = _extract_metric_ci(arm.get("ff_clean_per_doc"), "mv149.ff_clean_per_doc", kind="nonneg")
    r_exact = _extract_metric_ci(arm.get("r_exact"), "mv149.r_exact", kind="rate")
    pr_auc = _extract_metric_ci(arm.get("pr_auc"), "mv149.pr_auc", kind="rate")
    roc_auc = _extract_metric_ci(arm.get("roc_auc"), "mv149.roc_auc", kind="rate")

    raw_counts = arm.get("counts")
    if not isinstance(raw_counts, Mapping):
        raise ValueError(f"mv149 fail-closed: missing arms.{PLACEMENT_ARM}.counts")
    counts = {
        "n_docs": _check_nonneg_int(raw_counts.get("n_docs"), "mv149.counts.n_docs"),
        "n_perturbed": _check_nonneg_int(raw_counts.get("n_perturbed"), "mv149.counts.n_perturbed"),
        "n_clean": _check_nonneg_int(raw_counts.get("n_clean"), "mv149.counts.n_clean"),
        "tp": _check_nonneg_int(raw_counts.get("tp"), "mv149.counts.tp"),
        "fp_clean": _check_nonneg_int(raw_counts.get("fp_clean"), "mv149.counts.fp_clean"),
        "fp_wrong_sent_in_perturbed": _check_nonneg_int(
            raw_counts.get("fp_wrong_sent_in_perturbed"),
            "mv149.counts.fp_wrong_sent_in_perturbed",
        ),
        "total_flagged": _check_nonneg_int(
            raw_counts.get("total_flagged"), "mv149.counts.total_flagged"
        ),
    }

    freeze_sha = mv.get("freeze_sha256")
    if not isinstance(freeze_sha, str) or not freeze_sha.strip():
        raise ValueError("mv149 fail-closed: missing freeze_sha256")

    bar = _check_arm_bar(p_op["figure"], ff["figure"], r_exact["figure"], policy)
    return {
        "row": str(mv.get("row", "MV-149")),
        "arm": PLACEMENT_ARM,
        "split": "public_ood_01",
        "freeze_sha256": freeze_sha,
        "cloud_spend_usd": 0.0,
        "test_half_overlap": 0,
        "mv33_overlap": 0,
        "provenance": PROVENANCE_STAGE1_LLM,
        "counts": counts,
        "p_op": p_op,
        "ff_clean_per_doc": ff,
        "r_exact": r_exact,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "bar_checks": bar,
        "clears_d190_c1": bar["clears_d190_c1"],
    }


def _validate_mv153(mv: Mapping[str, Any], policy: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(mv, Mapping):
        raise ValueError("mv153_data must be a mapping")
    _check_zero_spend(mv.get("cloud_spend_usd"), "mv153.cloud_spend_usd")

    iso = mv.get("isolation")
    if not isinstance(iso, Mapping):
        raise ValueError("mv153 fail-closed: missing isolation block")
    th_keys = [k for k in iso if k.endswith("test_half_overlap")]
    m33_keys = [k for k in iso if k.endswith("mv33_overlap")]
    if not th_keys:
        raise ValueError("mv153 fail-closed: missing test_half_overlap check in isolation")
    if not m33_keys:
        raise ValueError("mv153 fail-closed: missing mv33_overlap check in isolation")
    for k in th_keys:
        _check_zero_int(iso[k], f"mv153.isolation.{k}")
    for k in m33_keys:
        _check_zero_int(iso[k], f"mv153.isolation.{k}")

    freeze_sha = mv.get("freeze_sha256")
    if not isinstance(freeze_sha, str) or not freeze_sha.strip():
        raise ValueError("mv153 fail-closed: missing freeze_sha256")

    try:
        ood = mv["surfaces"]["all_student_eligible"]["soft"]["public_ood"]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            "mv153 fail-closed: missing surfaces.all_student_eligible.soft.public_ood"
        ) from exc
    if not isinstance(ood, Mapping):
        raise ValueError("mv153 fail-closed: public_ood must be a mapping")

    raw_counts = ood.get("counts")
    if not isinstance(raw_counts, Mapping):
        raise ValueError("mv153 fail-closed: missing public_ood.counts")
    counts = {
        "docs": _check_nonneg_int(raw_counts.get("docs"), "mv153.counts.docs"),
        "eligible_sections_2_to_7": _check_nonneg_int(
            raw_counts.get("eligible_sections_2_to_7"), "mv153.counts.eligible_sections_2_to_7"
        ),
        "operational_positives": _check_nonneg_int(
            raw_counts.get("operational_positives"), "mv153.counts.operational_positives"
        ),
        "operational_negatives": _check_nonneg_int(
            raw_counts.get("operational_negatives"), "mv153.counts.operational_negatives"
        ),
    }

    op = ood.get("operational")
    raw_arms = op.get("arms") if isinstance(op, Mapping) else None
    if not isinstance(raw_arms, Mapping):
        raise ValueError("mv153 fail-closed: missing public_ood.operational.arms")

    arms_out: dict[str, dict[str, Any]] = {}
    for arm_name in MISSING_MOVE_ARMS:
        arm = raw_arms.get(arm_name)
        if not isinstance(arm, Mapping):
            raise ValueError(f"mv153 fail-closed: missing operational arm {arm_name!r}")
        prec = _extract_metric_ci(arm.get("precision"), f"mv153.{arm_name}.precision", kind="rate")
        ff = _extract_metric_ci(
            arm.get("ff_clean_per_doc"), f"mv153.{arm_name}.ff_clean_per_doc", kind="nonneg"
        )
        rec = _extract_metric_ci(arm.get("recall"), f"mv153.{arm_name}.recall", kind="rate")
        pr_auc = _extract_metric_ci(arm.get("pr_auc"), f"mv153.{arm_name}.pr_auc", kind="rate")
        roc_auc = _extract_metric_ci(arm.get("roc_auc"), f"mv153.{arm_name}.roc_auc", kind="rate")
        arm_counts = arm.get("counts")
        if not isinstance(arm_counts, Mapping):
            raise ValueError(f"mv153 fail-closed: missing counts for arm {arm_name!r}")
        bar = _check_arm_bar(prec["figure"], ff["figure"], rec["figure"], policy)
        arms_out[arm_name] = {
            "precision": prec,
            "ff_clean_per_doc": ff,
            "recall": rec,
            "pr_auc": pr_auc,
            "roc_auc": roc_auc,
            "counts": {
                "n_docs": _check_nonneg_int(arm_counts.get("n_docs"), f"mv153.{arm_name}.n_docs"),
                "n_positives": _check_nonneg_int(
                    arm_counts.get("n_positives"), f"mv153.{arm_name}.n_positives"
                ),
                "n_negatives": _check_nonneg_int(
                    arm_counts.get("n_negatives"), f"mv153.{arm_name}.n_negatives"
                ),
                "tp_at_tau_oof": _check_nonneg_int(
                    arm_counts.get("tp_at_tau_oof"), f"mv153.{arm_name}.tp_at_tau_oof"
                ),
                "fp_at_tau_oof": _check_nonneg_int(
                    arm_counts.get("fp_at_tau_oof"), f"mv153.{arm_name}.fp_at_tau_oof"
                ),
            },
            "bar_checks": bar,
            "clears_d190_c1": bar["clears_d190_c1"],
        }

    task_b = ood.get("task_b")
    if not isinstance(task_b, Mapping):
        raise ValueError("mv153 fail-closed: missing public_ood.task_b")
    presence_auc: dict[str, dict[str, Any]] = {}
    for model_key in ("bge_topic", "d161_move_cooc", "d161_move_plus_marks", "hybrid_oof"):
        blk = task_b.get(model_key)
        if not isinstance(blk, Mapping) or "presence_macro_auc" not in blk:
            raise ValueError(
                f"mv153 fail-closed: missing task_b.{model_key}.presence_macro_auc"
            )
        presence_auc[model_key] = _extract_metric_ci(
            blk["presence_macro_auc"], f"mv153.task_b.{model_key}.presence_macro_auc", kind="rate"
        )

    paired = task_b.get("paired_diffs")
    if not isinstance(paired, Mapping):
        raise ValueError("mv153 fail-closed: missing task_b.paired_diffs")
    delta_plus_marks = _extract_metric_ci(
        paired.get("d161_move_plus_marks_minus_bge_topic"),
        "mv153.task_b.d161_move_plus_marks_minus_bge_topic",
        kind="finite",
    )
    delta_hybrid = _extract_metric_ci(
        paired.get("hybrid_oof_minus_bge_topic"),
        "mv153.task_b.hybrid_oof_minus_bge_topic",
        kind="finite",
    )

    primary_clears = arms_out[MISSING_MOVE_PRIMARY_ARM]["clears_d190_c1"]
    return {
        "row": str(mv.get("row", "MV-153")),
        "surface": "all_student_eligible",
        "mode": "soft",
        "split": "public_ood",
        "primary_arm": MISSING_MOVE_PRIMARY_ARM,
        "freeze_sha256": freeze_sha,
        "cloud_spend_usd": 0.0,
        "test_half_overlap": 0,
        "mv33_overlap": 0,
        "provenance": PROVENANCE_STAGE1_LLM,
        "counts": counts,
        "arms": arms_out,
        "task_b": {
            "n_sections": _check_nonneg_int(task_b.get("n_sections"), "mv153.task_b.n_sections"),
            "presence_macro_auc": presence_auc,
            "delta_presence_macro_auc": {
                "d161_move_plus_marks_minus_bge_topic": delta_plus_marks,
                "hybrid_oof_minus_bge_topic": delta_hybrid,
            },
        },
        "clears_d190_c1": primary_clears,
        "all_arms_clear_d190_c1": all(a["clears_d190_c1"] for a in arms_out.values()),
    }


def _extract_g05_3_counts(
    data: Mapping[str, Any], reviewer: str, policy: Mapping[str, Any]
) -> dict[str, Any]:
    counts = data.get("counts")
    if not isinstance(counts, Mapping):
        raise ValueError("g05_3_answers 'counts' must be a mapping")

    helpful = _check_nonneg_int(counts.get("helpful_flag"), "g05_3_answers.counts.helpful_flag")
    arguable = _check_nonneg_int(
        counts.get("arguable_or_minor"), "g05_3_answers.counts.arguable_or_minor"
    )
    false_flag = _check_nonneg_int(counts.get("false_flag"), "g05_3_answers.counts.false_flag")
    has_unanswered = "unanswered" in counts
    unanswered = (
        _check_nonneg_int(counts["unanswered"], "g05_3_answers.counts.unanswered")
        if has_unanswered
        else 0
    )

    answered = helpful + arguable + false_flag
    if answered <= 0:
        raise ValueError("g05_3_answers answered count must be > 0")

    if "answered" in data:
        declared_answered = _check_nonneg_int(data["answered"], "g05_3_answers.answered")
        if declared_answered != answered:
            raise ValueError(
                f"g05_3_answers.answered ({declared_answered}) does not match "
                f"helpful_flag + arguable_or_minor + false_flag ({answered})"
            )

    if "flags" in data:
        declared_flags = _check_nonneg_int(data["flags"], "g05_3_answers.flags")
        if has_unanswered:
            if declared_flags != answered + unanswered:
                raise ValueError(
                    f"g05_3_answers.flags ({declared_flags}) does not match "
                    f"answered + unanswered ({answered + unanswered})"
                )
        else:
            if declared_flags < answered:
                raise ValueError(
                    f"g05_3_answers.flags ({declared_flags}) must be >= answered ({answered})"
                )
            unanswered = declared_flags - answered
        flags_total = declared_flags
    else:
        flags_total = answered + unanswered

    expected_complete = (unanswered == 0) and (answered == flags_total)
    if "complete" in data:
        if not isinstance(data["complete"], bool):
            raise ValueError(f"g05_3_answers.complete must be a bool, got {data['complete']!r}")
        if data["complete"] != expected_complete:
            raise ValueError(
                f"g05_3_answers.complete ({data['complete']}) does not match "
                f"answered == flags ({expected_complete})"
            )
        complete = data["complete"]
    else:
        complete = expected_complete

    by_flag_type_out: dict[str, dict[str, int]] | None = None
    if "by_flag_type" in data and data["by_flag_type"] is not None:
        raw_bft = data["by_flag_type"]
        if not isinstance(raw_bft, Mapping):
            raise ValueError("g05_3_answers.by_flag_type must be a mapping")
        by_flag_type_out = {}
        for ftype, sub in raw_bft.items():
            if not isinstance(ftype, str) or not ftype.strip():
                raise ValueError(
                    f"g05_3_answers.by_flag_type key must be a nonempty string, got {ftype!r}"
                )
            if not isinstance(sub, Mapping):
                raise ValueError(f"g05_3_answers.by_flag_type[{ftype!r}] must be a mapping")
            by_flag_type_out[ftype] = {
                str(k): _check_nonneg_int(v, f"g05_3_answers.by_flag_type.{ftype}.{k}")
                for k, v in sub.items()
            }

    strict_precision = helpful / answered
    broad_precision = (helpful + arguable) / answered
    out: dict[str, Any] = {
        "n_total": answered,
        "n_useful": helpful,
        "n_false_alarm": false_flag,
        "n_not_useful": arguable,
        "n_unsure": 0,
        "unanswered": unanswered,
        "flags": flags_total,
        "complete": complete,
        "precision": _r(strict_precision),
        "strict_precision": _r(strict_precision),
        "broad_precision": _r(broad_precision),
        "precision_ci": _wilson(helpful, answered),
        "clears_bar": strict_precision >= policy["min_precision"],
        "reviewer": reviewer,
        "provenance": PROVENANCE_OPERATOR_REVIEW,
    }
    if by_flag_type_out is not None:
        out["by_flag_type"] = by_flag_type_out
    return out


def _extract_g05_3(raw: Any, policy: Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(raw, (str, Path)):
        data = _load_json_input(raw, "g05_3_answers", allow_list=True)
    elif isinstance(raw, list):
        data = list(raw)
    elif isinstance(raw, Mapping):
        data = dict(raw)
    else:
        raise ValueError(
            "g05_3_answers must be a list, mapping with 'answers' or 'counts', or JSON path"
        )

    reviewer = "operator"
    if isinstance(data, Mapping):
        raw_reviewer = data.get("reviewer", data.get("auditor"))
        reviewer = "operator" if raw_reviewer is None else str(raw_reviewer)
        has_answers = "answers" in data
        has_counts = "counts" in data
        if has_answers and has_counts:
            raise ValueError(
                "g05_3_answers mapping must contain either 'answers' or 'counts', not both"
            )
        if has_counts:
            return _extract_g05_3_counts(data, reviewer, policy)
        if not has_answers:
            raise ValueError(
                "g05_3_answers mapping must contain an 'answers' list or a 'counts' mapping"
            )
        answers = data.get("answers")
        if not isinstance(answers, list):
            raise ValueError("g05_3_answers mapping must contain an 'answers' list")
    else:
        answers = data

    if not answers:
        raise ValueError("g05_3_answers must be non-empty")

    n_useful = 0
    n_false_alarm = 0
    n_not_useful = 0
    n_unsure = 0
    for idx, item in enumerate(answers):
        if not isinstance(item, Mapping):
            raise ValueError(f"g05_3_answers[{idx}] must be a mapping")
        flag_id = item.get("flag_id")
        if not isinstance(flag_id, str) or not flag_id.strip():
            raise ValueError(f"g05_3_answers[{idx}] must have nonempty string 'flag_id'")
        verdict = item.get("verdict")
        if not isinstance(verdict, str) or not verdict.strip():
            raise ValueError(f"g05_3_answers[{idx}] must have nonempty string 'verdict'")
        tok = verdict.strip().lower()
        if tok in _USEFUL_VERDICTS:
            n_useful += 1
        elif tok in _FALSE_ALARM_VERDICTS:
            n_false_alarm += 1
        elif tok in _NOT_USEFUL_VERDICTS:
            n_not_useful += 1
        elif tok in _UNSURE_VERDICTS:
            n_unsure += 1
        else:
            raise ValueError(f"g05_3_answers[{idx}] unrecognized verdict {verdict!r}")

    n_total = len(answers)
    precision = n_useful / n_total
    return {
        "n_total": n_total,
        "n_useful": n_useful,
        "n_false_alarm": n_false_alarm,
        "n_not_useful": n_not_useful,
        "n_unsure": n_unsure,
        "precision": _r(precision),
        "precision_ci": _wilson(n_useful, n_total),
        "clears_bar": precision >= policy["min_precision"],
        "reviewer": reviewer,
        "provenance": PROVENANCE_OPERATOR_REVIEW,
    }


def evaluate_stage1_evidence(
    mv149_data: Mapping[str, Any],
    mv153_data: Mapping[str, Any],
    *,
    g05_3_answers: Any = None,
    prereg: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate frozen Stage-1 MV-149 + MV-153 evidence under D-190 Option C1 + D-191 B1/C1."""
    policy = _extract_policy(prereg)
    placement = _validate_mv149(mv149_data, policy)
    missing_move = _validate_mv153(mv153_data, policy)
    stage1_clears = placement["clears_d190_c1"] and missing_move["clears_d190_c1"]

    if g05_3_answers is None:
        g05_3 = None
        g05_3_supplied = False
        g05_3_prov = "not_supplied"
        verdict_hint = "pending_g05_3_operator_review"
    else:
        g05_3 = _extract_g05_3(g05_3_answers, policy)
        g05_3_supplied = True
        g05_3_prov = PROVENANCE_OPERATOR_REVIEW
        if stage1_clears and g05_3["clears_bar"]:
            verdict_hint = "ready_for_operator_verdict"
        else:
            verdict_hint = "failed"

    return {
        "gate": gate_id,
        "decision_refs": ["D-190 Option C1", "D-191 Options B1 + C1"],
        "verdict_hint": verdict_hint,
        "g05_3_supplied": g05_3_supplied,
        "stage1_clears_d190_c1": stage1_clears,
        "policy": policy,
        "provenance": {
            "mv149": PROVENANCE_STAGE1_LLM,
            "mv153": PROVENANCE_STAGE1_LLM,
            "g05_3": g05_3_prov,
        },
        "isolation": {
            "test_half_overlap": 0,
            "mv33_overlap": 0,
            "cloud_spend_usd": 0.0,
        },
        "placement": placement,
        "missing_move": missing_move,
        "g05_3": g05_3,
    }


def _is_stage1_config(config: Mapping[str, Any]) -> bool:
    has_149 = "mv149_results" in config or "mv149_path" in config
    has_153 = "mv153_results" in config or "mv153_path" in config
    has_synth = "sections" in config or "loader" in config
    return has_149 and has_153 and not has_synth


def run(rng: random.Random, config: Mapping[str, Any]) -> dict:
    if _is_stage1_config(config):
        mv149_src = config.get("mv149_results", config.get("mv149_path"))
        mv153_src = config.get("mv153_results", config.get("mv153_path"))
        mv149_data = _load_json_input(mv149_src, "mv149")
        mv153_data = _load_json_input(mv153_src, "mv153")
        prereg_src = config.get("prereg")
        prereg_data = _load_json_input(prereg_src, "prereg") if prereg_src is not None else None
        return evaluate_stage1_evidence(
            mv149_data,
            mv153_data,
            g05_3_answers=config.get("g05_3_answers"),
            prereg=prereg_data,
        )

    held = _sections(config, "sections")
    reference = _sections(config, "reference_sections", held)
    n_resamples = int(config.get("n_resamples", 1000))
    detectors = Detectors(
        TransitionStats.from_sections(reference),
        ExpectedMoves.from_sections(reference),
        order_threshold=config.get("order_threshold", 0.05))
    perturb_seed = rng.randrange(2 ** 32)
    pairs = list(perturb(held, kinds=tuple(config.get("kinds", KINDS)),
                         foreign_moves=tuple(config.get("foreign_moves", ("__foreign__",))),
                         seed=perturb_seed))
    fit = score(pairs, held, detectors)

    per_report: dict = {}
    for s in held:
        per_report[s.document_id] = per_report.get(s.document_id, 0) + len(detectors.detect(s))
    counts = [per_report[d] for d in sorted(per_report)]
    assert sum(counts) == fit.false_flags_unperturbed

    metrics = [
        {"metric": "precision", "value": fit.precision, "n": fit.flags_on_perturbed,
         "interval": _wilson(fit.true_flags, fit.flags_on_perturbed), "method": "wilson95"},
        {"metric": "recall", "value": fit.recall, "n": fit.perturbations,
         "interval": _wilson(fit.detected, fit.perturbations), "method": "wilson95"},
        {"metric": "false_flags_per_unperturbed_report",
         "value": round(sum(counts) / len(counts), 6), "n": len(counts),
         "count": fit.false_flags_unperturbed, "max": fit.max_false_flags_per_report,
         "interval": _bootstrap_mean(counts, rng, n_resamples),
         "method": f"bootstrap95_mean_{n_resamples}"},
    ]
    return {
        "metrics": metrics,
        "score": to_record(fit),
        "perturb_seed": perturb_seed,
        "perturbation_log": [log_record(p) for _, p in pairs],
    }


run.gate_id = gate_id


def _fmt_ci(ci: list[float] | None) -> str:
    if not ci or len(ci) != 2:
        return "n/a"
    return f"95% CI [{ci[0]:.4f}, {ci[1]:.4f}]"


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render a G-05 Stage-1 draft report compatible with scripts/lint_result.py."""
    pl = report["placement"]
    mm = report["missing_move"]
    pm = mm["arms"][mm["primary_arm"]]
    tb = mm["task_b"]
    delta_pm = tb["delta_presence_macro_auc"]["d161_move_plus_marks_minus_bge_topic"]
    delta_hyb = tb["delta_presence_macro_auc"]["hybrid_oof_minus_bge_topic"]
    pol = report["policy"]
    g05_3 = report["g05_3"]
    verdict_hint = report["verdict_hint"]

    if report["g05_3_supplied"] and g05_3 is not None:
        verdict_line = (
            f"draft — {verdict_hint} (G-05.3 operator review supplied: "
            f"precision {g05_3['precision']:.4f}, n={g05_3['n_total']}; "
            "final gate verdict is operator-only merge per D-002/D-010)"
        )
        built_by = "LLM-built / self-supervised (MV-149, MV-153, provisional) + operator_review (G-05.3)"
    else:
        verdict_line = (
            "draft — pending_g05_3_operator_review: Stage-1 D-161 placement (MV-149) and "
            "missing-move (MV-153) arms clear D-190 Option C1 on Public OOD-01, awaiting "
            "G-05.3 operator review of ~20 real-draft flags and G-05.4 operator decision"
            if report["stage1_clears_d190_c1"]
            else "draft — pending_g05_3_operator_review: Stage-1 D-161 evidence does not clear "
            "D-190 Option C1 on all arms; G-05.3 operator review not yet supplied"
        )
        built_by = "LLM-built / self-supervised (provisional, no expert judgment)"

    mm_rows = []
    for arm_name in MISSING_MOVE_ARMS:
        a = mm["arms"][arm_name]
        mm_rows.append(
            f"| `{arm_name}` | `{a['precision']['figure']:.4f}` ({_fmt_ci(a['precision']['ci'])}) "
            f"| `{a['ff_clean_per_doc']['figure']:.4f}` ({_fmt_ci(a['ff_clean_per_doc']['ci'])}) "
            f"| `{a['recall']['figure']:.4f}` ({_fmt_ci(a['recall']['ci'])}) "
            f"| `{a['clears_d190_c1']}` |"
        )

    lines = [
        "# G-05 — Sequence-Fit Advisory Flags (Draft)",
        "",
        f"> **Draft Status:** `{verdict_hint}` · **Provenance:** "
        f"`MV-149`/`MV-153`: {report['provenance']['mv149']}; "
        f"`G-05.3`: {report['provenance']['g05_3']}.",
        "",
        "## Hypothesis",
        (
            "Frozen D-161 move-and-mark sequence-fit detectors (two-layer cross-paragraph "
            "placement verifier and section-level missing-move classifier) produce high-precision, "
            "low-false-flag advisory sequence-fit flags that generalize zero-shot to Public OOD-01 "
            "and carry structural signal beyond topic."
        ),
        "",
        "## Threshold",
        (
            "Confirmed by operator rulings **D-190 Option C1** (2026-12-23) and **D-191 Options B1 + C1** "
            "(2026-12-24): re-scoped high-precision, low-recall advisory flag bar requiring "
            f"precision at least `{pol['min_precision']:.2f}`, "
            f"clean false flags per document at most `{pol['max_false_flags_per_doc']:.2f}`, and "
            f"conservative advisory recall in `[{pol['advisory_recall_range'][0]:.2f}, "
            f"{pol['advisory_recall_range'][1]:.2f}]` with floor at least `{pol['min_advisory_recall']:.2f}`. "
            "G-05.3 operator review of ~20 sequence-fit flags on real drafts (D-079, D-080) is "
            "mandatory before any operator-merged gate verdict."
        ),
        "",
        "## Method",
        (
            "Aggregated from frozen D-023-audited Stage-1 artifacts via `experiments.gates.g05` "
            f"with zero overlap against locked private `test_half` (`0`) and `MV-33` (`0`) and "
            "zero cloud spend (`$0.00` USD): "
            f"`MV-149` placement arm `{pl['arm']}` (`freeze_sha256 = {pl['freeze_sha256']}`, "
            f"{pl['counts']['n_docs']} Public OOD-01 docs, {pl['counts']['n_perturbed']} perturbed + "
            f"{pl['counts']['n_clean']} clean sections) and `MV-153` missing-move surface "
            f"`{mm['surface']}/{mm['mode']}/{mm['split']}` (`freeze_sha256 = {mm['freeze_sha256']}`, "
            f"{mm['counts']['docs']} Public OOD-01 docs, {mm['counts']['eligible_sections_2_to_7']} "
            "eligible sections). No corpus text or document identifiers are included."
        ),
        "",
        "## Numbers",
        (
            f"Placement (`MV-149`, `{pl['arm']}`, n={pl['counts']['n_perturbed']} perturbed sections): "
            f"`P_op = {pl['p_op']['figure']:.4f}` ({_fmt_ci(pl['p_op']['ci'])}), "
            f"`FF_clean/doc = {pl['ff_clean_per_doc']['figure']:.4f}` ({_fmt_ci(pl['ff_clean_per_doc']['ci'])}), "
            f"`R_exact = {pl['r_exact']['figure']:.4f}` ({_fmt_ci(pl['r_exact']['ci'])}), "
            f"`PR-AUC = {pl['pr_auc']['figure']:.4f}`, `ROC-AUC = {pl['roc_auc']['figure']:.4f}`, "
            f"`clears_d190_c1 = {pl['clears_d190_c1']}`."
        ),
        "",
        (
            f"Missing-move (`MV-153`, primary `{mm['primary_arm']}`, n={mm['counts']['operational_positives']} "
            f"positives / {mm['counts']['operational_negatives']} negatives): "
            f"`P_op = {pm['precision']['figure']:.4f}` ({_fmt_ci(pm['precision']['ci'])}), "
            f"`FF_clean/doc = {pm['ff_clean_per_doc']['figure']:.4f}` ({_fmt_ci(pm['ff_clean_per_doc']['ci'])}), "
            f"`R_op = {pm['recall']['figure']:.4f}` ({_fmt_ci(pm['recall']['ci'])}), "
            f"`clears_d190_c1 = {mm['clears_d190_c1']}`; Task B beyond-topic "
            f"`Δ_presence_macro_auc` (`d161_move_plus_marks - bge_topic`) = "
            f"`{delta_pm['figure']:+.4f}` ({_fmt_ci(delta_pm['ci'])}), "
            f"`hybrid_oof - bge_topic` = `{delta_hyb['figure']:+.4f}` ({_fmt_ci(delta_hyb['ci'])})."
        ),
        "",
        (
            f"Basis: population: 40 Public OOD-01 docs (MV-149 n={pl['counts']['n_perturbed']} perturbed "
            f"+ {pl['counts']['n_clean']} clean sections; MV-153 n={mm['counts']['operational_positives']} "
            f"positives / {mm['counts']['operational_negatives']} negatives); "
            "metric: operational precision, clean false flags per doc, exact/operational recall, "
            "and Task B presence macro-AUC delta; "
            "reference: synthetic cross-paragraph relocations (MV-149) and single-role deletions (MV-153) "
            "on D-161 local-LLM/student labels; "
            f"built by: {built_by}"
        ),
        "",
        "| Missing-move arm (`MV-153`) | Precision | FF_clean/doc | Recall | Clears D-190 C1 |",
        "| --- | --- | --- | --- | --- |",
        *mm_rows,
        "",
        "## Verdict",
        verdict_line,
        "",
        "## Fallback taken",
        "none — draft output only; no product flag, gate status, or default changed.",
        "",
        "## G-05.3 Operator Review Status",
    ]

    if g05_3 is not None:
        extra = ""
        if "broad_precision" in g05_3:
            extra += f", broad_precision `{g05_3['broad_precision']:.4f}`"
        if "flags" in g05_3 and "complete" in g05_3:
            extra += f", answered={g05_3['n_total']}/{g05_3['flags']} (complete={g05_3['complete']})"
        lines.append(
            f"- **`G-05.3` (`{g05_3['provenance']}`, reviewer `{g05_3['reviewer']}`):** "
            f"precision `{g05_3['precision']:.4f}` ({g05_3['n_useful']}/{g05_3['n_total']}, "
            f"{_fmt_ci(g05_3['precision_ci'])}), false_alarm={g05_3['n_false_alarm']}, "
            f"not_useful={g05_3['n_not_useful']}, unsure={g05_3['n_unsure']}{extra}, "
            f"`clears_bar = {g05_3['clears_bar']}`."
        )
    else:
        lines.append(
            "- **`G-05.3`:** not supplied (`pending_g05_3_operator_review`). "
            "Operator review of ~20 sequence-fit flags on real drafts (D-079, D-080) is required "
            "before any operator-merged verdict."
        )

    return "\n".join(lines) + "\n"


def _is_forbidden_results_path(out_path: Path) -> bool:
    """Return True if ``out_path`` targets or lies inside ``experiments/results/``."""
    resolved = out_path.resolve()
    repo_results = _REPO_RESULTS_DIR.resolve()
    if resolved == repo_results or repo_results in resolved.parents:
        return True
    parts = [p.lower() for p in resolved.parts]
    for i in range(len(parts) - 1):
        if parts[i] == "experiments" and parts[i + 1] == "results":
            return True
    return False


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m experiments.gates.g05",
        description="Run the G-05 formal Stage-1 gate aggregator in draft mode.",
    )
    parser.add_argument(
        "--mv149",
        default=_DEFAULT_MV149_PATH,
        type=Path,
        help="Path to MV-149 results.json",
    )
    parser.add_argument(
        "--mv153",
        default=_DEFAULT_MV153_PATH,
        type=Path,
        help="Path to MV-153 results.json",
    )
    parser.add_argument(
        "--g05-3-answers",
        default=None,
        type=Path,
        help="Optional path to G-05.3 operator review answers JSON",
    )
    parser.add_argument(
        "--prereg",
        default=_DEFAULT_PREREG_PATH,
        type=Path,
        help="Path to G-05 confirmed preregistration JSON",
    )
    parser.add_argument(
        "--out",
        default=_DEFAULT_OUT_DIR,
        type=Path,
        help="Output directory for draft artifacts (must NOT be inside experiments/results/)",
    )
    args = parser.parse_args(argv)

    if _is_forbidden_results_path(args.out):
        print(
            f"error: refusing to write to {args.out}: CLI draft mode must not write into experiments/results/",
            file=sys.stderr,
        )
        return 2

    try:
        mv149_data = _load_json_input(args.mv149, "mv149")
        mv153_data = _load_json_input(args.mv153, "mv153")
        prereg_data = _load_json_input(args.prereg, "prereg") if args.prereg is not None else None
        report = evaluate_stage1_evidence(
            mv149_data,
            mv153_data,
            g05_3_answers=args.g05_3_answers,
            prereg=prereg_data,
        )
        md = render_markdown(report)
    except (ValueError, TypeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    json_path = args.out / "g05_draft.json"
    md_path = args.out / "g05_draft.md"
    _atomic_write_text(json_path, json.dumps(report, indent=2, sort_keys=True) + "\n")
    _atomic_write_text(md_path, md)
    print(f"wrote {json_path} and {md_path} (verdict_hint={report['verdict_hint']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
