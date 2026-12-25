"""G-04 formal gate runner: fast-layer vs slow-layer disagreement and visibility policy.

Confirmed under operator ruling D-191 Option A (2026-12-24):
  - Visibility policy bands:
      * disagreement <= 0.10: ``show_provisional`` (show provisional immediately)
      * 0.10 < disagreement <= 0.30: ``cautious`` (show only above confidence cutoff)
      * disagreement > 0.30: ``hide_provisional`` (hide until confirmed)
  - Role head evaluated at frozen ``tau = 0.7302`` (``0.7301686230853879``),
    ``T = 1.7188`` (``1.7187544612595582``).
  - 7 kept ``PASSING_MARKS`` evaluated at ``0.50`` and bundle thresholds.
  - ``states_own_conclusion`` evaluated at threshold ``0.50`` (D-191 Option A).
  - ``G-04.3`` recorded as a ``D-100`` touchpoint (consistent with ``D-170``),
    not a large expert ground-truth test set.
  - ``G-04.5`` is satisfied either by an operator redundancy precision audit
    (~50 flags, ``g04_5_answers``) or by an operator touchpoint ruling under
    ``D-194`` (2026-12-25, ``g04_5_touchpoint``, retiring the intentional-vs-
    redundant framing); without either, ``verdict_hint`` stays
    ``pending_g04_5_operator_audit``.

Compatible with ``experiments.runner.run_gate`` (``run(rng, config)``) as well as
direct ``run(config)`` calls and CLI ``python3 -m experiments.gates.g04``.
Stdlib-only. Refuses writing into ``experiments/results/`` from CLI (draft mode
only writes under ``--out`` outside ``experiments/results/``).

Unwired by design in product code; ``experiments/results/G-04.md`` is operator-only
merge per D-002/D-010.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Mapping

gate_id = "g04"

SHOW_PROVISIONAL_MAX: float = 0.10
CAUTIOUS_MAX: float = 0.30
FROZEN_ROLE_TAU: float = 0.7301686230853879
FROZEN_ROLE_TEMPERATURE: float = 1.7187544612595582
STATES_OWN_CONCLUSION_THRESHOLD: float = 0.50

PASSING_MARKS: tuple[str, ...] = (
    "hedged",
    "cites_source",
    "quantified",
    "evaluative",
    "comparative_or_contrastive",
    "causal_or_explanatory",
    "signposting_or_metadiscourse",
)

PROVENANCE_LLM_PROVISIONAL = "LLM-built, provisional, no expert judgment"
PROVENANCE_OPERATOR_AUDIT = "operator_audit"
PROVENANCE_OPERATOR_TOUCHPOINT = "operator_touchpoint"
G04_3_NOTE = (
    "G-04.3 is recorded as a D-100 touchpoint (consistent with D-170), "
    "not a large expert ground-truth test set (D-191 Option A)."
)

_Z95 = 1.959963984540054
_REPO_RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

_TP_STRINGS = frozenset({"true_positive", "tp", "yes", "agree", "repetition", "valid"})
_FP_STRINGS = frozenset({"false_positive", "fp", "no", "disagree", "recap", "not_repetition", "invalid"})


def _r(v: float | None, digits: int = 6) -> float | None:
    return None if v is None else round(float(v), digits)


def _check_rate(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number in [0, 1], got {value!r}")
    f = float(value)
    if math.isnan(f) or math.isinf(f) or not (0.0 <= f <= 1.0):
        raise ValueError(f"{name} must be finite and in [0, 1], got {value!r}")
    return f


def _check_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    f = float(value)
    if math.isnan(f) or math.isinf(f):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return f


def _check_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def visibility_mode(rate: float) -> str:
    """Map a disagreement rate in [0, 1] to its D-191 Option A visibility mode."""
    r = _check_rate(rate, "disagreement_rate")
    if r <= SHOW_PROVISIONAL_MAX:
        return "show_provisional"
    if r <= CAUTIOUS_MAX:
        return "cautious"
    return "hide_provisional"


def _wilson(successes: int, n: int) -> list[float] | None:
    if n <= 0:
        return None
    p = successes / n
    denom = 1.0 + (_Z95 ** 2) / n
    centre = (p + (_Z95 ** 2) / (2.0 * n)) / denom
    half = _Z95 * math.sqrt(p * (1.0 - p) / n + (_Z95 ** 2) / (4.0 * n * n)) / denom
    return [round(max(0.0, centre - half), 6), round(min(1.0, centre + half), 6)]


def _load_json_input(source: Any, name: str, default_filename: str = "results.json") -> dict[str, Any]:
    if isinstance(source, Mapping):
        return dict(source)
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.is_dir():
            path = path / default_filename
        if not path.is_file():
            raise ValueError(f"{name}: input file not found at {path}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"{name}: cannot read valid JSON from {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"{name}: expected JSON object in {path}")
        return data
    raise ValueError(f"g04 requires config[{name!r}] as a dict or path")


def _extract_ci(obj: Any, name: str) -> list[float] | None:
    if obj is None:
        return None
    if not isinstance(obj, Mapping):
        raise ValueError(f"{name}: expected CI mapping, got {type(obj).__name__}")
    lo = _check_finite(obj.get("lo", obj.get("ci_lo")), f"{name}.lo")
    hi = _check_finite(obj.get("hi", obj.get("ci_hi")), f"{name}.hi")
    return [round(lo, 6), round(hi, 6)]


def _validate_mv123(mv: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed validation and extraction of MV-123 Step 2 results."""
    # 1. i9_violations must be strictly integer 0 everywhere present
    vm = mv.get("verdict_metrics")
    if not isinstance(vm, Mapping) or "i9_violations" not in vm:
        raise ValueError("mv123 fail-closed: missing verdict_metrics.i9_violations")
    i9 = vm["i9_violations"]
    if isinstance(i9, bool) or not isinstance(i9, int) or i9 != 0:
        raise ValueError(f"mv123 fail-closed: i9_violations must be integer 0, got {i9!r}")

    if "i9_violations" in mv:
        top_i9 = mv["i9_violations"]
        if isinstance(top_i9, bool) or not isinstance(top_i9, int) or top_i9 != 0:
            raise ValueError(f"mv123 fail-closed: top-level i9_violations must be 0, got {top_i9!r}")

    uvm = mv.get("unread_verdict_metrics")
    if isinstance(uvm, Mapping) and "i9_violations" in uvm:
        ui9 = uvm["i9_violations"]
        if isinstance(ui9, bool) or not isinstance(ui9, int) or ui9 != 0:
            raise ValueError(
                f"mv123 fail-closed: unread_verdict_metrics.i9_violations must be 0, got {ui9!r}"
            )

    # 2. read_sentences_score_higher must be present and strictly bool
    verdicts = mv.get("verdicts")
    if not isinstance(verdicts, Mapping) or "read_sentences_score_higher" not in verdicts:
        raise ValueError("mv123 fail-closed: missing verdicts.read_sentences_score_higher")
    rssh = verdicts["read_sentences_score_higher"]
    if not isinstance(rssh, bool):
        raise ValueError(
            f"mv123 fail-closed: verdicts.read_sentences_score_higher must be bool, got {rssh!r}"
        )

    cautions = mv.get("cautions")
    if isinstance(cautions, Mapping) and "read_sentences_score_higher" in cautions:
        c_rssh = cautions["read_sentences_score_higher"]
        if not isinstance(c_rssh, bool) or c_rssh is not rssh:
            raise ValueError(
                "mv123 fail-closed: cautions.read_sentences_score_higher must be a bool matching verdicts"
            )

    unread_verdicts = mv.get("unread_verdicts")
    if isinstance(unread_verdicts, Mapping) and "read_sentences_score_higher" in unread_verdicts:
        u_rssh = unread_verdicts["read_sentences_score_higher"]
        if not isinstance(u_rssh, bool):
            raise ValueError(
                f"mv123 fail-closed: unread_verdicts.read_sentences_score_higher must be bool, got {u_rssh!r}"
            )

    readings = mv.get("readings")
    if not isinstance(readings, Mapping) or not isinstance(readings.get("primary"), Mapping):
        raise ValueError("mv123 fail-closed: missing readings.primary")
    primary = readings["primary"]

    role = primary.get("role")
    role_cutoff = primary.get("role_cutoff")
    marks = primary.get("marks")
    readers = primary.get("readers", {})
    if not isinstance(role, Mapping) or not isinstance(role_cutoff, Mapping) or not isinstance(marks, Mapping):
        raise ValueError("mv123 fail-closed: readings.primary must contain role, role_cutoff, and marks")

    role_error = _check_rate(role.get("error"), "mv123.primary.role.error")
    role_kappa = _check_finite(role.get("kappa"), "mv123.primary.role.kappa")
    role_n = _check_nonneg_int(role.get("n_agreed"), "mv123.primary.role.n_agreed")

    cutoff_tau = _check_finite(role_cutoff.get("tau", FROZEN_ROLE_TAU), "mv123.primary.role_cutoff.tau")
    cutoff_cov = _check_rate(role_cutoff.get("coverage"), "mv123.primary.role_cutoff.coverage")
    cutoff_err = _check_rate(role_cutoff.get("error_accepted"), "mv123.primary.role_cutoff.error_accepted")
    cov_all = role_cutoff.get("coverage_of_all_sentences")
    cov_all_val = None if cov_all is None else _check_rate(cov_all, "mv123.primary.role_cutoff.coverage_of_all_sentences")

    beside = role.get("beside", {}) if isinstance(role.get("beside"), Mapping) else {}
    temperature = _check_finite(
        beside.get("mv135_role_temperature", FROZEN_ROLE_TEMPERATURE),
        "mv123.primary.role.beside.mv135_role_temperature",
    )

    # Extract 7 kept PASSING_MARKS + states_own_conclusion
    mark_rows: dict[str, dict[str, Any]] = {}
    for mark_name in (*PASSING_MARKS, "states_own_conclusion"):
        if mark_name not in marks or not isinstance(marks[mark_name], Mapping):
            raise ValueError(f"mv123 fail-closed: missing mark {mark_name!r} in readings.primary.marks")
        m = marks[mark_name]
        err_050 = _check_rate(m.get("error_050"), f"mv123.marks.{mark_name}.error_050")
        err_thr = _check_rate(m.get("error_threshold"), f"mv123.marks.{mark_name}.error_threshold")
        kap_050 = _check_finite(m.get("kappa_050"), f"mv123.marks.{mark_name}.kappa_050")
        kap_thr = _check_finite(m.get("kappa_threshold"), f"mv123.marks.{mark_name}.kappa_threshold")
        bundle_thr = _check_rate(m.get("threshold"), f"mv123.marks.{mark_name}.threshold")
        n_agreed = _check_nonneg_int(m.get("n_agreed"), f"mv123.marks.{mark_name}.n_agreed")

        # D-191 Option A: states_own_conclusion evaluated at threshold 0.50;
        # 7 kept PASSING_MARKS evaluated at 0.50 and bundle thresholds (worst-case governs mode).
        if mark_name == "states_own_conclusion":
            eval_rate = err_050
            eval_threshold = STATES_OWN_CONCLUSION_THRESHOLD
            eval_basis = "D-191 Option A threshold 0.50"
        else:
            if err_thr > err_050:
                eval_rate = err_thr
                eval_threshold = _r(bundle_thr)
            else:
                eval_rate = err_050
                eval_threshold = 0.50
            eval_basis = "max(error@0.50, error@bundle_threshold)"

        mark_rows[mark_name] = {
            "n_agreed": n_agreed,
            "evaluated_threshold": eval_threshold,
            "evaluated_basis": eval_basis,
            "bundle_threshold": _r(bundle_thr),
            "kappa_050": _r(kap_050),
            "kappa_050_ci": _extract_ci(m.get("kappa_050_ci"), f"{mark_name}.kappa_050_ci"),
            "error_050": _r(err_050),
            "error_050_ci": _extract_ci(m.get("error_050_ci"), f"{mark_name}.error_050_ci"),
            "kappa_threshold": _r(kap_thr),
            "kappa_threshold_ci": _extract_ci(m.get("kappa_threshold_ci"), f"{mark_name}.kappa_threshold_ci"),
            "bundle_error": _r(err_thr),
            "bundle_error_ci": _extract_ci(m.get("error_threshold_ci"), f"{mark_name}.error_threshold_ci"),
            "disagreement_rate": _r(eval_rate),
            "visibility_mode": visibility_mode(eval_rate),
            "mode_at_050": visibility_mode(err_050),
            "mode_at_bundle": visibility_mode(err_thr),
        }

    # Optional calibration block
    cal_role = None
    cal_block = primary.get("calibration")
    if isinstance(cal_block, Mapping) and isinstance(cal_block.get("role"), Mapping):
        cr = cal_block["role"]
        raw = cr.get("raw", {})
        wt = cr.get("with_temperature", {})
        if isinstance(raw, Mapping) and isinstance(wt, Mapping):
            cal_role = {
                "raw_ece": _r(_check_finite(raw.get("ece"), "calibration.role.raw.ece")),
                "raw_nll": _r(_check_finite(raw.get("nll"), "calibration.role.raw.nll")),
                "temp_ece": _r(_check_finite(wt.get("ece"), "calibration.role.with_temperature.ece")),
                "temp_nll": _r(_check_finite(wt.get("nll"), "calibration.role.with_temperature.nll")),
            }

    # Optional contrast block
    contrast_out = None
    contrast = mv.get("contrast")
    if isinstance(contrast, Mapping) and isinstance(contrast.get("role_kappa"), Mapping):
        rk = contrast["role_kappa"]
        rrk = contrast.get("reader_role_kappa", {})
        contrast_out = {
            "model_role_kappa_diff": _r(_check_finite(rk.get("difference"), "contrast.role_kappa.difference")),
            "model_role_kappa_ci": _extract_ci(rk.get("ci"), "contrast.role_kappa.ci"),
            "reader_role_kappa_diff": (
                _r(_check_finite(rrk.get("difference"), "contrast.reader_role_kappa.difference"))
                if isinstance(rrk, Mapping) and "difference" in rrk else None
            ),
            "reader_role_kappa_ci": (
                _extract_ci(rrk.get("ci"), "contrast.reader_role_kappa.ci")
                if isinstance(rrk, Mapping) and "ci" in rrk else None
            ),
        }

    # Optional unread_by_mv42 block (reported beside primary, never governing)
    unread_out = None
    unread = readings.get("unread_by_mv42")
    if isinstance(unread, Mapping) and isinstance(unread.get("role"), Mapping):
        ur = unread["role"]
        uc = unread.get("role_cutoff", {})
        unread_out = {
            "n_documents": unread.get("n_documents"),
            "n_sentences": unread.get("n_sentences"),
            "n_agreed_roles": ur.get("n_agreed"),
            "role_kappa": _r(_check_finite(ur.get("kappa"), "unread.role.kappa")),
            "role_error": _r(_check_rate(ur.get("error"), "unread.role.error")),
            "cutoff_coverage": _r(_check_rate(uc.get("coverage"), "unread.role_cutoff.coverage")) if isinstance(uc, Mapping) and "coverage" in uc else None,
            "cutoff_error_accepted": _r(_check_rate(uc.get("error_accepted"), "unread.role_cutoff.error_accepted")) if isinstance(uc, Mapping) and "error_accepted" in uc else None,
            "verdicts": dict(unread_verdicts) if isinstance(unread_verdicts, Mapping) else None,
        }

    counts = mv.get("counts", {}) if isinstance(mv.get("counts"), Mapping) else {}
    return {
        "row": mv.get("row", "MV-123"),
        "freeze_sha256": mv.get("freeze_sha256"),
        "bundle_sha256": mv.get("bundle_sha256"),
        "i9_violations": 0,
        "counts": {
            "documents": counts.get("documents", primary.get("n_documents")),
            "sections": counts.get("sections"),
            "planned_sentences": counts.get("planned_sentences", primary.get("n_sentences")),
            "reader_coverage": _r(_check_rate(readers.get("coverage"), "mv123.readers.coverage")) if "coverage" in readers else None,
            "reader_role_kappa": _r(_check_finite(readers.get("role_kappa"), "mv123.readers.role_kappa")) if "role_kappa" in readers else None,
            "reader_role_kappa_ci": _extract_ci(readers.get("role_kappa_ci"), "mv123.readers.role_kappa_ci") if "role_kappa_ci" in readers else None,
            "outside_rate": _r(_check_rate(readers.get("outside_rate"), "mv123.readers.outside_rate")) if "outside_rate" in readers else None,
        },
        "verdicts": {
            "reader_agreement_verdict": verdicts.get("reader_agreement_verdict"),
            "role_verdict": verdicts.get("role_verdict"),
            "marks_verdict": verdicts.get("marks_verdict"),
            "read_sentences_score_higher": rssh,
        },
        "role": {
            "n_agreed": role_n,
            "kappa": _r(role_kappa),
            "kappa_ci": _extract_ci(role.get("kappa_ci"), "mv123.primary.role.kappa_ci"),
            "unfiltered_disagreement": _r(role_error),
            "unfiltered_disagreement_ci": _extract_ci(role.get("error_ci"), "mv123.primary.role.error_ci"),
            "visibility_mode": visibility_mode(role_error),
            "cutoff_tau": _r(cutoff_tau),
            "cutoff_temperature": _r(temperature),
            "cutoff_coverage": _r(cutoff_cov),
            "cutoff_coverage_ci": _extract_ci(role_cutoff.get("coverage_ci"), "mv123.primary.role_cutoff.coverage_ci"),
            "cutoff_coverage_all_sentences": _r(cov_all_val),
            "cutoff_error_accepted": _r(cutoff_err),
            "cutoff_error_accepted_ci": _extract_ci(role_cutoff.get("error_accepted_ci"), "mv123.primary.role_cutoff.error_accepted_ci"),
            "cutoff_visibility_mode": visibility_mode(cutoff_err),
            "calibration": cal_role,
        },
        "marks": mark_rows,
        "contrast": contrast_out,
        "unread_by_mv42": unread_out,
    }


def _extract_ood06(d: Mapping[str, Any]) -> dict[str, Any]:
    verdicts = d.get("verdicts", {})
    arms = d.get("arms", {})
    deb = arms.get("deberta_nli_bidir_min", {}) if isinstance(arms, Mapping) else {}
    all_blk = deb.get("all", {}) if isinstance(deb, Mapping) else {}
    gut_blk = deb.get("gutenberg_prose", {}) if isinstance(deb, Mapping) else {}
    if not isinstance(all_blk, Mapping) or "recall_paraphrase" not in all_blk:
        raise ValueError("ood06 fail-closed: missing arms.deberta_nli_bidir_min.all.recall_paraphrase")

    def _m(blk: Mapping[str, Any], key: str) -> dict[str, Any]:
        item = blk.get(key)
        if not isinstance(item, Mapping):
            raise ValueError(f"ood06 fail-closed: missing {key}")
        return {
            "point": _r(_check_rate(item.get("point"), f"ood06.{key}.point")),
            "ci": _extract_ci(item, f"ood06.{key}"),
            "n_correct": _check_nonneg_int(item.get("n_correct"), f"ood06.{key}.n_correct"),
            "n_pairs": _check_nonneg_int(item.get("n_pairs"), f"ood06.{key}.n_pairs"),
            "status": item.get("status"),
        }

    cutoffs = d.get("cutoffs", {})
    deb_cutoff = cutoffs.get("deberta_nli_bidir_min", {}).get("cutoff") if isinstance(cutoffs, Mapping) else None
    rp = _m(all_blk, "recall_paraphrase")
    rs = _m(all_blk, "recap_specificity")
    ts = _m(all_blk, "topical_overlap_specificity")
    total_pairs = rp["n_pairs"] + rs["n_pairs"] + ts["n_pairs"]
    total_errors = (rp["n_pairs"] - rp["n_correct"]) + (rs["n_pairs"] - rs["n_correct"]) + (ts["n_pairs"] - ts["n_correct"])
    overall_err = total_errors / total_pairs if total_pairs else 0.0

    gut_recap = None
    if isinstance(gut_blk, Mapping) and "recap_specificity" in gut_blk:
        gut_recap = _m(gut_blk, "recap_specificity")

    return {
        "row": d.get("row", "OOD-06"),
        "freeze_sha256": d.get("freeze_sha256"),
        "cutoff": _r(_check_finite(deb_cutoff, "ood06.cutoff")) if deb_cutoff is not None else None,
        "verdict": verdicts.get("ood06_cutoff_transfer_verdict") if isinstance(verdicts, Mapping) else None,
        "recap_in_prose": verdicts.get("recap_in_prose") if isinstance(verdicts, Mapping) else None,
        "recall_paraphrase": rp,
        "recap_specificity": rs,
        "topical_overlap_specificity": ts,
        "gutenberg_recap_specificity": gut_recap,
        "total_pairs": total_pairs,
        "overall_fast_error": _r(overall_err),
    }


def _extract_ood07(d: Mapping[str, Any]) -> dict[str, Any]:
    families = d.get("families")
    if not isinstance(families, Mapping) or "gemma" not in families:
        raise ValueError("ood07 fail-closed: missing families.gemma")

    def _fam(name: str) -> dict[str, Any] | None:
        fam = families.get(name)
        if not isinstance(fam, Mapping):
            return None
        all_blk = fam.get("figures", {}).get("all", {})
        rec = all_blk.get("recall", {})
        diff = all_blk.get("difference", {})
        if not isinstance(rec, Mapping) or "point" not in rec:
            raise ValueError(f"ood07 fail-closed: missing families.{name}.figures.all.recall")
        return {
            "recall": _r(_check_rate(rec.get("point"), f"ood07.{name}.recall")),
            "recall_ci": _extract_ci(rec, f"ood07.{name}.recall"),
            "numerator": _check_nonneg_int(rec.get("numerator"), f"ood07.{name}.numerator"),
            "denominator": _check_nonneg_int(rec.get("denominator"), f"ood07.{name}.denominator"),
            "delta_vs_qwen": _r(_check_finite(diff.get("point"), f"ood07.{name}.diff")) if isinstance(diff, Mapping) and "point" in diff else None,
            "delta_vs_qwen_ci": _extract_ci(diff, f"ood07.{name}.diff") if isinstance(diff, Mapping) and "ci_lo" in diff else None,
        }

    return {
        "row": d.get("row", "OOD-07"),
        "freeze_sha256": d.get("freeze_sha256"),
        "cutoff": _r(_check_finite(d.get("cutoff"), "ood07.cutoff")) if "cutoff" in d else None,
        "reading": d.get("reading"),
        "gemma": _fam("gemma"),
        "granite": _fam("granite"),
    }


def _extract_ood08(d: Mapping[str, Any]) -> dict[str, Any]:
    figs = d.get("figures", {})
    all_blk = figs.get("all", {}) if isinstance(figs, Mapping) else {}
    f_blk = all_blk.get("F", {}) if isinstance(all_blk, Mapping) else {}
    b_blk = all_blk.get("B", {}) if isinstance(all_blk, Mapping) else {}
    diff_blk = all_blk.get("difference", {}) if isinstance(all_blk, Mapping) else {}
    if not isinstance(f_blk, Mapping) or "balanced_accuracy" not in f_blk:
        raise ValueError("ood08 fail-closed: missing figures.all.F.balanced_accuracy")

    f_ba = f_blk["balanced_accuracy"]
    b_ba = b_blk["balanced_accuracy"]
    f_rec = f_blk["recall"]
    f_top = f_blk["topical_specificity"]
    b_rec = b_blk["recall"]
    b_top = b_blk["topical_specificity"]

    n_planted = _check_nonneg_int(f_rec.get("denominator"), "ood08.F.recall.denominator")
    n_topical = _check_nonneg_int(f_top.get("denominator"), "ood08.F.topical_specificity.denominator")
    total_pairs = n_planted + n_topical
    if total_pairs <= 0:
        raise ValueError("ood08 fail-closed: total_pairs must be > 0")

    turned_all = d.get("turned", {}).get("all", {}) if isinstance(d.get("turned"), Mapping) else {}
    tp = turned_all.get("planted_repetition", {}) if isinstance(turned_all, Mapping) else {}
    tt = turned_all.get("topical_overlap", {}) if isinstance(turned_all, Mapping) else {}
    n_turned = (
        _check_nonneg_int(tp.get("right", 0), "ood08.turned.planted.right")
        + _check_nonneg_int(tp.get("wrong", 0), "ood08.turned.planted.wrong")
        + _check_nonneg_int(tt.get("right", 0), "ood08.turned.topical.right")
        + _check_nonneg_int(tt.get("wrong", 0), "ood08.turned.topical.wrong")
    )
    fast_vs_slow_disagreement = n_turned / total_pairs

    return {
        "row": d.get("row", "OOD-08"),
        "freeze_sha256": d.get("freeze_sha256"),
        "reading": d.get("reading"),
        "total_pairs": total_pairs,
        "fast_bal_acc": _r(_check_rate(f_ba.get("point"), "ood08.F.balanced_accuracy")),
        "fast_bal_acc_ci": _extract_ci(f_ba, "ood08.F.balanced_accuracy"),
        "band_bal_acc": _r(_check_rate(b_ba.get("point"), "ood08.B.balanced_accuracy")),
        "band_bal_acc_ci": _extract_ci(b_ba, "ood08.B.balanced_accuracy"),
        "diff_bal_acc": _r(_check_finite(diff_blk.get("balanced_accuracy", {}).get("point"), "ood08.diff.bal_acc")),
        "diff_bal_acc_ci": _extract_ci(diff_blk.get("balanced_accuracy"), "ood08.diff.bal_acc"),
        "fast_recall": _r(_check_rate(f_rec.get("point"), "ood08.F.recall")),
        "fast_topical_specificity": _r(_check_rate(f_top.get("point"), "ood08.F.topical_specificity")),
        "band_recall": _r(_check_rate(b_rec.get("point"), "ood08.B.recall")),
        "band_topical_specificity": _r(_check_rate(b_top.get("point"), "ood08.B.topical_specificity")),
        "n_turned_by_slow_verifier": n_turned,
        "fast_vs_slow_disagreement": _r(fast_vs_slow_disagreement),
        "fast_vs_slow_disagreement_ci": _wilson(n_turned, total_pairs),
    }


def _extract_g04_5(raw: Any) -> dict[str, Any]:
    """Parse optional G-04.5 operator redundancy precision audit answers."""
    if isinstance(raw, (str, Path)):
        data = _load_json_input(raw, "g04_5_answers", default_filename="answers.json")
    elif isinstance(raw, Mapping):
        data = dict(raw)
    else:
        raise ValueError("g04_5_answers must be a dict or JSON file path")

    if "n_audited" in data and "n_true_positive" in data:
        n_audited = _check_nonneg_int(data["n_audited"], "g04_5_answers.n_audited")
        n_tp = _check_nonneg_int(data["n_true_positive"], "g04_5_answers.n_true_positive")
    elif isinstance(data.get("decisions"), list):
        decisions = data["decisions"]
        n_audited = 0
        n_tp = 0
        for idx, item in enumerate(decisions):
            if not isinstance(item, Mapping):
                raise ValueError(f"g04_5_answers.decisions[{idx}] must be an object")
            val = item.get("true_positive", item.get("is_true_positive", item.get("verdict", item.get("decision"))))
            if isinstance(val, bool):
                n_audited += 1
                if val:
                    n_tp += 1
            elif isinstance(val, str):
                tok = val.strip().lower()
                if tok in _TP_STRINGS:
                    n_audited += 1
                    n_tp += 1
                elif tok in _FP_STRINGS:
                    n_audited += 1
                else:
                    raise ValueError(f"g04_5_answers.decisions[{idx}] unrecognized verdict {val!r}")
            else:
                raise ValueError(f"g04_5_answers.decisions[{idx}] missing verdict")
    else:
        raise ValueError("g04_5_answers must contain (n_audited, n_true_positive) or decisions list")

    if n_audited <= 0:
        raise ValueError("g04_5_answers: n_audited must be > 0")
    if n_tp > n_audited:
        raise ValueError(f"g04_5_answers: n_true_positive ({n_tp}) > n_audited ({n_audited})")

    precision = n_tp / n_audited
    false_flag_rate = 1.0 - precision
    return {
        "n_audited": n_audited,
        "n_true_positive": n_tp,
        "n_false_positive": n_audited - n_tp,
        "precision": _r(precision),
        "precision_ci": _wilson(n_tp, n_audited),
        "false_flag_rate": _r(false_flag_rate),
        "false_flag_rate_ci": _wilson(n_audited - n_tp, n_audited),
        "auditor": str(data.get("auditor", "operator")),
        "provenance": PROVENANCE_OPERATOR_AUDIT,
    }


def _extract_g04_5_touchpoint(raw: Any) -> dict[str, Any]:
    """Parse optional G-04.5 operator touchpoint ruling (D-194)."""
    if isinstance(raw, (str, Path)):
        data = _load_json_input(raw, "g04_5_touchpoint", default_filename="touchpoint.json")
    elif isinstance(raw, Mapping):
        data = dict(raw)
    else:
        raise ValueError("g04_5_touchpoint must be a dict or JSON file path")

    mode = data.get("mode", PROVENANCE_OPERATOR_TOUCHPOINT)
    if mode != PROVENANCE_OPERATOR_TOUCHPOINT:
        raise ValueError(
            f"g04_5_touchpoint fail-closed: mode must be {PROVENANCE_OPERATOR_TOUCHPOINT!r}, got {mode!r}"
        )

    satisfied = data.get("satisfied")
    if not isinstance(satisfied, bool) or satisfied is not True:
        raise ValueError(
            f"g04_5_touchpoint fail-closed: satisfied must be boolean True, got {satisfied!r}"
        )

    decision_ref = data.get("decision_ref")
    if not isinstance(decision_ref, str) or not decision_ref.strip():
        raise ValueError(
            f"g04_5_touchpoint fail-closed: decision_ref must be a non-empty string, got {decision_ref!r}"
        )

    observation = data.get("observation")
    if not isinstance(observation, str) or not observation.strip():
        raise ValueError(
            f"g04_5_touchpoint fail-closed: observation must be a non-empty string, got {observation!r}"
        )

    observed_at = data.get("observed_at")
    if observed_at is not None and (not isinstance(observed_at, str) or not observed_at.strip()):
        raise ValueError(f"g04_5_touchpoint fail-closed: invalid observed_at {observed_at!r}")

    page = data.get("page")
    if page is not None and (not isinstance(page, str) or not page.strip()):
        raise ValueError(f"g04_5_touchpoint fail-closed: invalid page {page!r}")

    return {
        "mode": PROVENANCE_OPERATOR_TOUCHPOINT,
        "decision_ref": decision_ref.strip(),
        "observed_at": observed_at.strip() if isinstance(observed_at, str) else None,
        "page": page.strip() if isinstance(page, str) else None,
        "observation": observation.strip(),
        "satisfied": True,
        "auditor": str(data.get("auditor", "operator")),
        "provenance": PROVENANCE_OPERATOR_TOUCHPOINT,
    }


def run(
    rng_or_config: random.Random | Mapping[str, Any],
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the frozen G-04 gate aggregation.

    Accepts either ``run(rng, config)`` (for ``experiments.runner.run_gate``)
    or ``run(config)`` directly. Deterministic; no corpus or network I/O.
    """
    if config is None:
        if not isinstance(rng_or_config, Mapping):
            raise TypeError("g04.run expects (rng, config) or (config,)")
        cfg = rng_or_config
    else:
        if not isinstance(config, Mapping):
            raise TypeError("g04.run config must be a mapping")
        cfg = config

    mv_raw = _load_json_input(cfg.get("mv123"), "mv123")
    ood06_raw = _load_json_input(cfg.get("ood06"), "ood06")
    ood07_raw = _load_json_input(cfg.get("ood07"), "ood07")
    ood08_raw = _load_json_input(cfg.get("ood08"), "ood08")

    mv = _validate_mv123(mv_raw)
    ood06 = _extract_ood06(ood06_raw)
    ood07 = _extract_ood07(ood07_raw)
    ood08 = _extract_ood08(ood08_raw)

    g04_5_raw = cfg.get("g04_5_answers")
    g04_5_tp_raw = cfg.get("g04_5_touchpoint")
    if g04_5_raw is not None and g04_5_tp_raw is not None:
        raise ValueError(
            "g04_5 fail-closed: cannot supply both g04_5_answers and g04_5_touchpoint"
        )

    if g04_5_raw is not None:
        g04_5 = _extract_g04_5(g04_5_raw)
        g04_5_supplied = True
        verdict_hint = "ready_for_operator_verdict"
        redundancy_rate = max(ood08["fast_vs_slow_disagreement"], g04_5["false_flag_rate"])
        redundancy_basis = (
            f"max(OOD-08 fast-vs-slow {ood08['fast_vs_slow_disagreement']:.4f}, "
            f"G-04.5 operator false-flag {g04_5['false_flag_rate']:.4f})"
        )
        g04_5_prov = PROVENANCE_OPERATOR_AUDIT
    elif g04_5_tp_raw is not None:
        g04_5 = _extract_g04_5_touchpoint(g04_5_tp_raw)
        g04_5_supplied = True
        verdict_hint = "ready_for_operator_verdict"
        redundancy_rate = ood08["fast_vs_slow_disagreement"]
        redundancy_basis = (
            f"OOD-08 fast-vs-slow disagreement ({ood08['n_turned_by_slow_verifier']}/"
            f"{ood08['total_pairs']}); G-04.5 satisfied by {g04_5['decision_ref']} operator touchpoint"
        )
        g04_5_prov = PROVENANCE_OPERATOR_TOUCHPOINT
    else:
        g04_5 = None
        g04_5_supplied = False
        verdict_hint = "pending_g04_5_operator_audit"
        redundancy_rate = ood08["fast_vs_slow_disagreement"]
        redundancy_basis = (
            f"OOD-08 fast-vs-slow disagreement ({ood08['n_turned_by_slow_verifier']}/"
            f"{ood08['total_pairs']}); G-04.5 operator audit pending"
        )
        g04_5_prov = "not_supplied"

    visibility: dict[str, dict[str, Any]] = {
        "move": {
            "disagreement_rate": mv["role"]["unfiltered_disagreement"],
            "mode": mv["role"]["visibility_mode"],
            "cutoff_tau": mv["role"]["cutoff_tau"],
            "cutoff_temperature": mv["role"]["cutoff_temperature"],
            "cutoff_error_accepted": mv["role"]["cutoff_error_accepted"],
            "cutoff_coverage": mv["role"]["cutoff_coverage"],
            "basis": (
                f"MV-123 primary role unfiltered error (n={mv['role']['n_agreed']}); "
                f"at frozen tau={mv['role']['cutoff_tau']:.4f}/T={mv['role']['cutoff_temperature']:.4f}, "
                f"error_accepted={mv['role']['cutoff_error_accepted']:.4f} "
                f"(coverage={mv['role']['cutoff_coverage']:.4f})"
            ),
        },
        "redundancy": {
            "disagreement_rate": _r(redundancy_rate),
            "mode": visibility_mode(redundancy_rate),
            "basis": redundancy_basis,
        },
    }
    for mark_name, mrow in mv["marks"].items():
        visibility[mark_name] = {
            "disagreement_rate": mrow["disagreement_rate"],
            "mode": mrow["visibility_mode"],
            "basis": f"MV-123 primary {mark_name} ({mrow['evaluated_basis']}, n={mrow['n_agreed']})",
        }

    return {
        "gate": gate_id,
        "decision_ref": "D-191 Option A",
        "verdict_hint": verdict_hint,
        "g04_5_supplied": g04_5_supplied,
        "g04_3_note": G04_3_NOTE,
        "provenance": {
            "mv123": PROVENANCE_LLM_PROVISIONAL,
            "redundancy_ood": PROVENANCE_LLM_PROVISIONAL,
            "g04_5": g04_5_prov,
        },
        "policy_thresholds": {
            "show_provisional_max": SHOW_PROVISIONAL_MAX,
            "cautious_max": CAUTIOUS_MAX,
            "states_own_conclusion_threshold": STATES_OWN_CONCLUSION_THRESHOLD,
            "role_cutoff_tau": FROZEN_ROLE_TAU,
            "role_cutoff_temperature": FROZEN_ROLE_TEMPERATURE,
        },
        "visibility": visibility,
        "heads": {
            "role": mv["role"],
            "marks": mv["marks"],
        },
        "mv123": mv,
        "redundancy": {
            "ood06": ood06,
            "ood07": ood07,
            "ood08": ood08,
        },
        "g04_5": g04_5,
    }


run.gate_id = gate_id


def _fmt_ci(ci: list[float] | None) -> str:
    if not ci or len(ci) != 2:
        return "n/a"
    return f"95% CI [{ci[0]:.4f}, {ci[1]:.4f}]"


def _fmt_float(val: float | None, fmt: str = ".4f") -> str:
    if val is None:
        return "n/a"
    return format(val, fmt)


def render_markdown(result: Mapping[str, Any]) -> str:
    """Render a G-04 draft markdown report compatible with lint_result.py and analysis.visibility."""
    mv = result["mv123"]
    role = mv["role"]
    marks = mv["marks"]
    verdicts = mv["verdicts"]
    rssh_str = "true" if verdicts["read_sentences_score_higher"] else "false"
    ood06 = result["redundancy"]["ood06"]
    ood07 = result["redundancy"]["ood07"]
    ood08 = result["redundancy"]["ood08"]
    g04_5 = result["g04_5"]
    vis = result["visibility"]
    mv_docs = mv["counts"]["documents"] if mv["counts"].get("documents") is not None else "n/a"

    if result["g04_5_supplied"] and g04_5 is not None:
        if g04_5.get("provenance") == PROVENANCE_OPERATOR_TOUCHPOINT:
            verdict_line = (
                f"pending_operator_verdict — G-04.5 satisfied by operator touchpoint "
                f"({g04_5['decision_ref']}, {g04_5.get('observed_at') or 'date n/a'} on "
                f"{g04_5.get('page') or 'review page'}); awaiting G-04.6 operator verdict"
            )
            built_by = "LLM-built (MV-123, OOD-06..08, provisional) + operator_touchpoint (G-04.5)"
        else:
            verdict_line = (
                f"pending_operator_verdict — G-04.5 operator audit supplied "
                f"(precision {g04_5['precision']:.4f}, n={g04_5['n_audited']}); "
                f"awaiting G-04.6 operator verdict"
            )
            built_by = "LLM-built (MV-123, OOD-06..08, provisional) + operator_audit (G-04.5)"
    else:
        verdict_line = (
            "pending_g04_5_operator_audit — awaiting G-04.5 operator redundancy "
            "precision audit (~50 flags) and G-04.6 operator verdict"
        )
        built_by = "LLM-built (provisional, no expert judgment)"

    vis_rows = []
    for sig_name in ("move", "redundancy", *PASSING_MARKS, "states_own_conclusion"):
        entry = vis[sig_name]
        vis_rows.append(
            f"| {sig_name} | {entry['disagreement_rate']:.4f} | {entry['mode']} | {entry['basis']} |"
        )

    mark_detail_rows = []
    for m_name in (*PASSING_MARKS, "states_own_conclusion"):
        m = marks[m_name]
        mark_detail_rows.append(
            f"| `{m_name}` | {m['n_agreed']} | {m['kappa_050']:.4f} ({_fmt_ci(m['kappa_050_ci'])}) "
            f"| {m['error_050']:.4f} ({_fmt_ci(m['error_050_ci'])}) "
            f"| {m['bundle_threshold']:.3f} | {m['bundle_error']:.4f} ({_fmt_ci(m['bundle_error_ci'])}) "
            f"| `{m['visibility_mode']}` |"
        )

    lines = [
        "# G-04 — Is the fast layer close enough to the slow layer?",
        "",
        f"> **Draft Status:** `{result['verdict_hint']}` · **Provenance:** "
        f"`MV-123`/`OOD-06`–`08`: {result['provenance']['mv123']}; "
        f"`G-04.5`: {result['provenance']['g04_5']}.",
        "",
        "## Hypothesis",
        (
            "Fast-layer provisional classifiers (ModernBERT-large move-and-mark serve bundle and "
            "zero-shot DeBERTa NLI redundancy detector) agree closely enough with slow-layer "
            "references to govern provisional display under the three-band visibility policy."
        ),
        "",
        "## Threshold",
        (
            "Confirmed by operator ruling **D-191 Option A** (2026-12-24): "
            "disagreement at most `0.10` yields `show_provisional` (show immediately); "
            "disagreement above `0.10` and at most `0.30` yields `cautious` (show only above confidence cutoff); "
            "disagreement above `0.30` yields `hide_provisional` (hide until confirmed). "
            f"`role` head evaluated at frozen `tau = {role['cutoff_tau']:.4f}`, "
            f"`T = {role['cutoff_temperature']:.4f}`; "
            "`7` kept `PASSING_MARKS` evaluated at `0.50` and bundle thresholds; "
            "`states_own_conclusion` evaluated at threshold `0.50` (D-191 Option A). "
            f"{result['g04_3_note']} "
            "A `passed` verdict requires `G-04.5` (operator redundancy precision audit ~50 flags "
            "or operator touchpoint ruling under `D-194`) and `G-04.6` operator decision."
        ),
        "",
        "## Method",
        (
            f"Aggregated from frozen audited artifacts via `experiments.gates.g04`: "
            f"`MV-123` Step 2 locked private `test_half` (`{mv['counts']['documents']}` docs, "
            f"`{mv['counts']['sections']}` sections, `{mv['counts']['planned_sentences']}` planned sentences, "
            f"`i9_violations = {mv['i9_violations']}`, `freeze_sha256 = {mv['freeze_sha256']}`, "
            f"`bundle_sha256 = {mv['bundle_sha256']}`), plus public OOD redundancy transfer "
            f"`OOD-06` (`freeze_sha256 = {ood06['freeze_sha256']}`), "
            f"`OOD-07` (`freeze_sha256 = {ood07['freeze_sha256']}`), and "
            f"`OOD-08` (`freeze_sha256 = {ood08['freeze_sha256']}`). "
            "No corpus text or document identifiers are included."
        ),
        "",
        "## Numbers",
        (
            f"Primary `MV-123` role unfiltered disagreement: `{role['unfiltered_disagreement']:.4f}` "
            f"({_fmt_ci(role['unfiltered_disagreement_ci'])}, n={role['n_agreed']}); "
            f"at frozen cutoff `tau = {role['cutoff_tau']:.4f}` (`T = {role['cutoff_temperature']:.4f}`): "
            f"accepted error `{role['cutoff_error_accepted']:.4f}` "
            f"({_fmt_ci(role['cutoff_error_accepted_ci'])}), "
            f"coverage `{role['cutoff_coverage']:.4f}` ({_fmt_ci(role['cutoff_coverage_ci'])}). "
            f"`MV-123` verdicts (`read_sentences_score_higher = {rssh_str}`): "
            f"`reader_agreement_verdict = {verdicts['reader_agreement_verdict']}`, "
            f"`role_verdict = {verdicts['role_verdict']}`, "
            f"`marks_verdict = {verdicts['marks_verdict']}`."
        ),
        "",
        (
            f"Basis: population: {mv_docs} private test_half docs (MV-123, n={role['n_agreed']} agreed roles) "
            f"and 40 public docs (OOD-06..08, n={ood08['total_pairs']} pairs); "
            f"metric: fast-vs-slow disagreement rate, role cutoff error/coverage, and OOD recall/specificity; "
            f"reference: dual local LLM readers (MV-123) and public OOD paraphrase/recap/topical labels (OOD-06..08); "
            f"built by: {built_by}"
        ),
        "",
        "| Signal | Disagreement | Visibility mode | Basis |",
        "| --- | --- | --- | --- |",
        *vis_rows,
        "",
        "## Verdict",
        verdict_line,
        "",
        "## Fallback taken",
        "none — draft output only; no product flag, gate status, or default changed.",
        "",
        "## Detailed Evidence",
        "",
        "### MV-123 Step 2 (`primary` & Exposure Check)",
        f"- **Verdicts (`read_sentences_score_higher = {rssh_str}`):** "
        f"`reader_agreement_verdict = {verdicts['reader_agreement_verdict']}`, "
        f"`role_verdict = {verdicts['role_verdict']}`, "
        f"`marks_verdict = {verdicts['marks_verdict']}`.",
        f"- **Role head:** `kappa = {role['kappa']:.4f}` ({_fmt_ci(role['kappa_ci'])}), "
        f"unfiltered disagreement `{role['unfiltered_disagreement']:.4f}` ({_fmt_ci(role['unfiltered_disagreement_ci'])}), "
        f"cutoff `tau = {role['cutoff_tau']:.4f}` (`T = {role['cutoff_temperature']:.4f}`): "
        f"`coverage = {role['cutoff_coverage']:.4f}`, `error_accepted = {role['cutoff_error_accepted']:.4f}` "
        f"({_fmt_ci(role['cutoff_error_accepted_ci'])}).",
    ]

    if role["calibration"] is not None:
        cal = role["calibration"]
        lines.append(
            f"- **Role calibration (`G-04.4`):** raw ECE `{cal['raw_ece']:.4f}`, NLL `{cal['raw_nll']:.4f}` -> "
            f"temperature-scaled ECE `{cal['temp_ece']:.4f}`, NLL `{cal['temp_nll']:.4f}`."
        )

    if mv["contrast"] is not None:
        c = mv["contrast"]
        lines.append(
            f"- **Exposure check (`read_minus_unread`, `read_sentences_score_higher = {rssh_str}`):** "
            f"model role kappa diff `{_fmt_float(c['model_role_kappa_diff'], '+.4f')}` ({_fmt_ci(c['model_role_kappa_ci'])}); "
            f"reader role kappa diff `{_fmt_float(c['reader_role_kappa_diff'], '+.4f')}` ({_fmt_ci(c['reader_role_kappa_ci'])})."
        )

    if mv["unread_by_mv42"] is not None:
        u = mv["unread_by_mv42"]
        lines.append(
            f"- **`unread_by_mv42` (beside `primary`, never governing; `read_sentences_score_higher = {rssh_str}`):** "
            f"`n = {u['n_sentences']}` sentences (`{u['n_documents']}` docs, `{u['n_agreed_roles']}` agreed roles), "
            f"`role_kappa = {_fmt_float(u['role_kappa'])}`, unfiltered error `{_fmt_float(u['role_error'])}`, "
            f"cutoff `error_accepted = {_fmt_float(u['cutoff_error_accepted'])}`."
        )

    lines.extend([
        "",
        "### Mark Heads (`7` kept `PASSING_MARKS` + `states_own_conclusion` @ `0.50`)",
        "| Mark | n_agreed | Kappa @ 0.50 | Error @ 0.50 | Bundle thr | Error @ bundle | Visibility mode |",
        "| --- | ---: | --- | --- | ---: | --- | --- |",
        *mark_detail_rows,
        "",
        "### Redundancy Transfer (`OOD-06`, `OOD-07`, `OOD-08`)",
        f"- **`OOD-06` (`verdict = {ood06['verdict']}`, cutoff `{ood06['cutoff']}`):** "
        f"paraphrase recall `{ood06['recall_paraphrase']['point']:.4f}` "
        f"({ood06['recall_paraphrase']['n_correct']}/{ood06['recall_paraphrase']['n_pairs']}, "
        f"{_fmt_ci(ood06['recall_paraphrase']['ci'])}), "
        f"recap specificity `{ood06['recap_specificity']['point']:.4f}` "
        f"({ood06['recap_specificity']['n_correct']}/{ood06['recap_specificity']['n_pairs']}, "
        f"{_fmt_ci(ood06['recap_specificity']['ci'])}; prose recap `{ood06['recap_in_prose']}`), "
        f"topical specificity `{ood06['topical_overlap_specificity']['point']:.4f}` "
        f"({ood06['topical_overlap_specificity']['n_correct']}/{ood06['topical_overlap_specificity']['n_pairs']}, "
        f"{_fmt_ci(ood06['topical_overlap_specificity']['ci'])}).",
        f"- **`OOD-07` (`reading = {ood07['reading']}`, cutoff `{ood07['cutoff']}`):** "
        f"Gemma recall `{ood07['gemma']['recall']:.4f}` "
        f"({ood07['gemma']['numerator']}/{ood07['gemma']['denominator']}, "
        f"{_fmt_ci(ood07['gemma']['recall_ci'])}, delta vs Qwen `{_fmt_float(ood07['gemma']['delta_vs_qwen'], '+.4f')}`); "
        + (
            f"Granite recall `{ood07['granite']['recall']:.4f}` "
            f"({ood07['granite']['numerator']}/{ood07['granite']['denominator']}, "
            f"{_fmt_ci(ood07['granite']['recall_ci'])}, delta vs Qwen `{_fmt_float(ood07['granite']['delta_vs_qwen'], '+.4f')}`)."
            if ood07["granite"] is not None
            else "Granite not reported."
        ),
        f"- **`OOD-08` (`reading = {ood08['reading']}`, n={ood08['total_pairs']} pairs):** "
        f"fast score `F` balanced accuracy `{ood08['fast_bal_acc']:.4f}` ({_fmt_ci(ood08['fast_bal_acc_ci'])}) vs "
        f"band verifier `B` `{ood08['band_bal_acc']:.4f}` ({_fmt_ci(ood08['band_bal_acc_ci'])}), "
        f"`B - F = {_fmt_float(ood08['diff_bal_acc'], '+.4f')}` ({_fmt_ci(ood08['diff_bal_acc_ci'])}); "
        f"fast-vs-slow disagreement `{ood08['fast_vs_slow_disagreement']:.4f}` "
        f"({ood08['n_turned_by_slow_verifier']}/{ood08['total_pairs']}).",
        "",
        "### G-04.3 & G-04.5 Status",
        f"- **`G-04.3`:** {result['g04_3_note']}",
    ])

    if g04_5 is not None:
        if g04_5.get("provenance") == PROVENANCE_OPERATOR_TOUCHPOINT:
            lines.append(
                f"- **`G-04.5` (`{g04_5['provenance']}`, `{g04_5['decision_ref']}`, auditor `{g04_5['auditor']}`):** "
                f"satisfied on `{g04_5.get('page') or 'n/a'}` ({g04_5.get('observed_at') or 'n/a'}): "
                f"\"{g04_5['observation']}\"."
            )
        else:
            lines.append(
                f"- **`G-04.5` (`{g04_5['provenance']}`, auditor `{g04_5['auditor']}`):** "
                f"precision `{g04_5['precision']:.4f}` ({g04_5['n_true_positive']}/{g04_5['n_audited']}, "
                f"{_fmt_ci(g04_5['precision_ci'])}), false-flag rate `{g04_5['false_flag_rate']:.4f}` "
                f"({_fmt_ci(g04_5['false_flag_rate_ci'])})."
            )
    else:
        lines.append(
            "- **`G-04.5`:** not supplied (`pending_g04_5_operator_audit`). "
            "Operator redundancy precision audit (~50 flags) is required before any `passed` verdict."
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m experiments.gates.g04",
        description="Run the frozen G-04 formal gate aggregator in draft mode.",
    )
    parser.add_argument("--mv123", required=True, type=Path, help="Path to MV-123 results.json")
    parser.add_argument("--ood06", required=True, type=Path, help="Path to OOD-06 dir or results.json")
    parser.add_argument("--ood07", required=True, type=Path, help="Path to OOD-07 dir or results.json")
    parser.add_argument("--ood08", required=True, type=Path, help="Path to OOD-08 dir or results.json")
    parser.add_argument(
        "--g04-5-answers",
        default=None,
        type=Path,
        help="Optional path to G-04.5 operator redundancy precision audit JSON",
    )
    parser.add_argument(
        "--g04-5-touchpoint",
        default=None,
        type=Path,
        help="Optional path to G-04.5 operator touchpoint JSON (D-194)",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output directory for draft artifacts (must NOT be inside experiments/results/)",
    )
    parser.add_argument("--seed", default=0, type=int, help="Deterministic seed (default: 0)")
    args = parser.parse_args(argv)

    if args.g04_5_answers is not None and args.g04_5_touchpoint is not None:
        print(
            "error: cannot pass both --g04-5-answers and --g04-5-touchpoint",
            file=sys.stderr,
        )
        return 2

    if _is_forbidden_results_path(args.out):
        print(
            f"error: refusing to write to {args.out}: CLI draft mode must not write into experiments/results/",
            file=sys.stderr,
        )
        return 2

    cfg: dict[str, Any] = {
        "mv123": args.mv123,
        "ood06": args.ood06,
        "ood07": args.ood07,
        "ood08": args.ood08,
    }
    if args.g04_5_answers is not None:
        cfg["g04_5_answers"] = args.g04_5_answers
    if args.g04_5_touchpoint is not None:
        cfg["g04_5_touchpoint"] = args.g04_5_touchpoint

    try:
        result = run(random.Random(args.seed), cfg)
        md = render_markdown(result)
    except (ValueError, TypeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    json_path = args.out / "g04_draft.json"
    md_path = args.out / "g04_draft.md"
    json_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(md, encoding="utf-8")
    print(f"wrote {json_path} and {md_path} (verdict_hint={result['verdict_hint']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
