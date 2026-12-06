"""G-01 gate run for the two epistemic detectors (EP-41; D-026, D-029, D-030, D-031, D-032).

One command, given the private output root: checks a confirmed ``g01_epistemic`` preregistration (through
``experiments.runner.run_gate``), reads the frozen run outputs it pins (refusing on a changed sha256), derives T1,
T2, T3 and T4 per detector and the ceiling, and reads
the gate with ``experiments.gates.g01.gate_reading``. It recomputes nothing a frozen run fixed: every figure is
read from a stored result; the only arithmetic is comparing figures with the recorded floors, the lowest rival
form, and EP-38's T4 rule (``experiments.epistemic_support.t4_reading``) over the stored per-seed readings.

T1, T1 under each rival and T2 are read for both detectors from ep32 on the marked group at the marker alone
(D-033); the level of D-030 item 7 and D-032 item 3 governs only the reported coverage and the stated level. The
confirmed record must equal ``draft_record`` apart from its confirmation fields (and the pinned hashes).

``render`` turns the result structure into the text of ``experiments/results/G-01.md`` (TEMPLATE.md sections).
``rehearse`` reads the same inputs under an unconfirmed record and reports found and missing inputs; it is not
the gate run and writes nothing.

Callers: ``main`` (``python -m experiments.gates.g01_epistemic``) is part 2's command (row EP-41); ``run``,
``render``, ``rehearse`` and ``draft_record`` are called by ``main`` only. Unwired by design until part 2.
Scale: reads six stored JSON results (tens of kB); no corpus loop, no vectors. The old annotation-kappa ``run``
in ``experiments/gates/g01.py`` (gate id ``g01``) is unchanged; this gate has its own id and record.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

from experiments.gates.g01 import DETECTORS, T4_READINGS, gate_reading
from experiments.epistemic_rivals import RIVALS
from experiments.preregistration import DEFAULT_ROOT, require_confirmed
from experiments.runner import run_gate, serialize

gate_id = "g01_epistemic"
BUILT_BY = "LLM-built, no expert judgment"
LEVEL_NAMES = {"none": "the marker alone", "median": "score at or above the median of the document's reference "
               "sentences"}

# role -> path under the output root; the record pins each one's sha256.
INPUT_PATHS = {
    "rivals": "epistemic-dims/ep32/run.json",
    "t3_read": "epistemic-dims/t3-read-r313/results.json",
    "support": "epistemic-dims/support-ep17/results.json",
    "stability": "epistemic-dims/stability-v3-r313/run.json",
    "levels": "epistemic-dims/level-table-r313/table.json",
    "documents": "epistemic-dims/ep30/run.json",
}
RUNS = {
    "rivals": "ep32 (EP-32, experiments.epistemic_rivals, sentence list version 3)",
    "t3_read": "t3-read-r313 (EP-39, experiments.epistemic_t3_read; D-032)",
    "support": "support-ep17 (EP-31, experiments.epistemic_support, sentence list version 2; T4 rule of EP-38)",
    "stability": "stability-v3-r313 (EP-37, experiments.epistemic_stability_v3)",
    "levels": "level-table-r313 (EP-06, experiments.epistemic_level_table)",
    "documents": "ep30 (EP-30, private run file)",
}
SUPPORT_LABEL = "citations and notes"
# Every reading experiments.epistemic_t3_read.decide_t3 can write (frozen, D-032); anything else refuses (H4).
T3_READINGS = ("PASS", "FAIL", "NOT DECIDED", "CANNOT BE READ")
# D-032 lift is cross-checked against the frozen reader counts. Its approximate interval
# is transcribed from the decision into a separately hash-pinned, tracked caution input.
D032_CAUTION_PATH = Path(__file__).with_name("g01_d032_caution.json")
D032_CAUTION_SHA256 = "f423103306aaa50a25a9b0dfed06472166373e609067cb8e004e0f6fc1d2a71a"
D032_LIFT = 0.367
D032_ROUNDING = 0.0005
REPO_ROOT = Path(__file__).resolve().parents[2]
PREREG_ROOT = DEFAULT_ROOT  # the tracked experiments/preregistration directory; the run command has no other
CONFIRMATION_FIELDS = ("confirmed_by", "confirmed_at")
D033_POPULATION = ("T1 and T2 test the direction on all marked sentences (marker alone); the group kept at the "
                   "level was not tested separately (D-033).")
ARCH_FALLBACK = ("the fallback of the G-01 row in docs/architecture.md section 6 ('stop and rethink the premise'); "
                 "the follow-up row is the planner's to add")
PART_2_COMMAND = ("OMP_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.gates.g01_epistemic run "
                  "--root /work/embed-write/output --json /work/embed-write/output/epistemic-dims/g01-run/result.json "
                  "--markdown experiments/results/G-01.md")


class GateInputError(ValueError):
    """The record or a frozen input is not in the form this gate reads."""


class InputHashError(GateInputError):
    """A pinned input's sha256 differs from the preregistration."""


class MissingInputs(GateInputError):
    """Inputs or figures the gate needs were never produced by a frozen run."""

    def __init__(self, missing):
        self.missing = list(missing)
        super().__init__("missing inputs: " + "; ".join(
            f"{m['detector']} {m['figure']} at level {m['level']} ({m['would_supply']})" for m in self.missing))


# --- the preregistration record ---------------------------------------------------------------------------------

def draft_record(inputs: Mapping[str, Mapping[str, Any]]) -> dict:
    """The g01_epistemic record, unconfirmed: confirmed_by and confirmed_at are left empty (an [H] step)."""
    pinned = {}
    for role in INPUT_PATHS:
        entry = {"path": inputs[role]["path"], "sha256": inputs[role]["sha256"]}
        if role == "rivals":
            entry["level"] = "none"
        pinned[role] = entry
    return {
        "gate": gate_id,
        "threshold": ("per detector: T1 AUC >= 0.65 with 95 % interval low end >= 0.60 and >= 0.60 under every "
                      "form of every rival; T2 the EP-27 rule (frozen answer distinct, no variant not distinct, at most one undecided "
                      "or too few); "
                      "T3 by the D-032 stand-in read; T4 'helps' on at least one fold seed pair; reading by "
                      "gate_reading (D-030 item 12); T1 and T2 on the marked group at the marker alone for both "
                      "detectors (D-033)"),
        "metric": ("T1: within-document AUC of marked against reference sentences (ep32); T2: EP-27 rule answers; "
                   "T3: stand-in reader rates (D-032); T4 and ceiling: fold-seed readings (EP-31 under EP-38)"),
        "confirmed_by": "",
        "confirmed_at": "",
        "confirmation_basis": (
            "Thresholds confirmed by the operator in D-030 (2026-12-05, 'as recommended'); where D-030 left a "
            "choice (the level for general, T3 by stand-in readers) by D-032, delegated (D-031). Not a new operator "
            "ruling. The record itself still needs the [H] confirmation step of experiments/preregistration."),
        "rules": {
            "detectors": {"value": sorted(DETECTORS), "source": "D-030 item 1"},
            "t1": {"point_min": 0.65, "ci_low_min": 0.60, "rival_min": 0.60,
                   "rival_rule": ("each of the eight rivals of epistemic_rivals.RIVALS: at least one form "
                                  "(matched, removed) defined and every defined form at least rival_min; a rival "
                                  "with no defined form fails"),
                   "rivals": list(RIVALS),
                   "population": {"rule": ("T1, T1 under each rival and T2 are read for both detectors from ep32 "
                                           "on the marked group at the marker alone"),
                                  "source": "D-033"},
                   "source": "D-029; D-030 item 2; epistemic_rivals.t1_table"},
            "t2": {"not_distinct_max": 0, "undecided_max": 1, "frozen_answer": "distinct",
                   "rule": ("frozen answer distinct, no variant not distinct, at most one variant undecided or "
                            "too few"),
                   "source": "D-029; D-030 item 3 (the EP-27 rule, run on version 3 in ep32; epistemic_rivals.t2_read)"},
            "t3": {"pass_reading": "PASS", "source": "D-029; D-030 item 10; D-031 stand-in readers; D-032 items 1-2"},
            "t4": {"rule": "helps when at least one fold seed pair helps; else no gain with 8 of 10, else not decided",
                   "label": SUPPORT_LABEL, "source": "D-029; D-030 item 11; EP-38 (epistemic_support.t4_reading)"},
            "ceiling": {"rule": "the same T4 rule on the ceiling row (full vectors)", "source": "D-030 item 11; EP-38"},
            "reading": {"rule": "experiments.gates.g01.gate_reading", "source": "D-030 item 12; EP-38"},
            "levels": {"general_particular": "none", "attribution_frame": "median",
                       "source": "D-030 item 7 (attribution: median); D-032 item 3 (general: marker alone)",
                       "applies_to": {"rule": ("what the detector counts: the reported coverage and the stated "
                                               "level of each detector, not the T1 and T2 population"),
                                      "source": "D-033"}},
            "reported_only": {"figures": ["stability on sentence list version 3", "coverage", "lowest document",
                                          "lowest area"],
                              "source": "D-030 items 4, 5 and 6: no floors"},
        },
        "inputs": pinned,
        "part_2_command": PART_2_COMMAND,
    }


def _diff(got, want, path=""):
    """The first key path where ``got`` differs from ``want``, or None."""
    if isinstance(want, Mapping):
        if not isinstance(got, Mapping):
            return path or "(record)"
        for key in sorted(set(want) | set(got)):
            if key not in got or key not in want:
                return f"{path}.{key}".lstrip(".")
            found = _diff(got[key], want[key], f"{path}.{key}")
            if found:
                return found.lstrip(".")
        return None
    return None if (got == want and type(got) is type(want)) else (path.lstrip(".") or "(record)")


def _check_record(record: Mapping[str, Any]) -> dict:
    """Refuse unless the record equals ``draft_record`` of its own pinned inputs, apart from the confirmation."""
    if not isinstance(record, Mapping):
        raise GateInputError("the record is not a JSON object")
    inputs = record.get("inputs")
    if not isinstance(inputs, Mapping) or set(inputs) != set(INPUT_PATHS):
        raise GateInputError(f"record inputs must be exactly {sorted(INPUT_PATHS)}")
    for role, entry in inputs.items():
        if not isinstance(entry, Mapping) or not isinstance(entry.get("path"), str) or not isinstance(
                entry.get("sha256"), str) or len(entry["sha256"]) != 64:
            raise GateInputError(f"input {role!r} needs a path and a sha256")
        if entry["path"] != INPUT_PATHS[role]:
            raise GateInputError(f"input {role!r} path {entry['path']!r} is not {INPUT_PATHS[role]!r}")
    want = draft_record(inputs)
    got = {k: v for k, v in record.items() if k not in CONFIRMATION_FIELDS}
    differs = _diff(got, {k: v for k, v in want.items() if k not in CONFIRMATION_FIELDS})
    if differs:
        raise GateInputError(f"the record differs from draft_record at {differs!r}; only confirmed_by and "
                             "confirmed_at may be filled")
    rules = record["rules"]
    levels = {k: v for k, v in rules["levels"].items() if k in DETECTORS}
    return {"rules": rules, "inputs": inputs, "levels": levels,
            "confirmation": {k: record.get(k, "") for k in CONFIRMATION_FIELDS}}


# --- reading the frozen inputs ----------------------------------------------------------------------------------

def _load_inputs(root: Path, inputs: Mapping[str, Mapping[str, Any]]):
    data, found, missing = {}, [], []
    for role, entry in inputs.items():
        path = Path(root) / entry["path"]
        try:
            raw = path.read_bytes()
        except OSError:
            missing.append({"detector": "all", "figure": role, "level": entry.get("level", "n/a"),
                            "would_supply": f"{RUNS[role]} at {entry['path']}"})
            continue
        digest = hashlib.sha256(raw).hexdigest()
        if digest != entry["sha256"]:
            raise InputHashError(f"input {role!r} ({entry['path']}): sha256 {digest} differs from the pinned "
                                 f"{entry['sha256']}")
        try:
            data[role] = json.loads(raw)
        except ValueError as error:
            raise GateInputError(f"input {role!r} is not JSON") from error
        found.append({"role": role, "path": entry["path"], "sha256": digest, "run": RUNS[role]})
    return data, found, missing


def _get(obj, *keys):
    for key in keys:
        if not isinstance(obj, Mapping) or key not in obj:
            return None
        obj = obj[key]
    return obj


def _fig(figure, value, *, population, metric, source, ci=None, n=None, **extra):
    return {"figure": figure, "value": value, "ci": ci, "n": n, "population": population, "metric": metric,
            "source": source, **extra}


def _number(value, what):
    """A finite number, None for an undefined figure; anything else refuses."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise GateInputError(f"{what}: {value!r} is not a finite number")
    return value


def _t1_t2(det, data, rules, missing):
    """T1, T1 under each rival and T2 from ep32, marked group at the marker alone, for either detector (D-033)."""
    t1r, t2r = rules["t1"], rules["t2"]
    rivals = data.get("rivals")
    if rivals is None or data.get("levels") is None:
        return None, None  # a file itself is missing and already listed
    supply = RUNS["rivals"]
    t1, t2 = _get(rivals, "t1", det), _get(rivals, "t2", det)
    if not isinstance(t1, Mapping):
        missing.append({"detector": det, "figure": "t1", "level": "none", "would_supply": supply})
    if not isinstance(t2, Mapping):
        missing.append({"detector": det, "figure": "t2", "level": "none", "would_supply": supply})
    if any(m["detector"] == det for m in missing):
        return None, None
    raw = t1.get("raw")
    if not isinstance(raw, Mapping):
        raise GateInputError(f"{det}: t1.raw is not an object")
    auc = _number(raw.get("auc"), f"{det} T1 AUC")
    ci = raw.get("ci")
    if auc is None or not isinstance(ci, list) or len(ci) != 2:
        raise GateInputError(f"{det}: T1 needs an AUC and a two-ended interval, got {raw.get('auc')!r}, {ci!r}")
    ci = [_number(ci[0], f"{det} T1 interval low end"), _number(ci[1], f"{det} T1 interval high end")]
    if None in ci or ci[0] > ci[1]:
        raise GateInputError(f"{det}: malformed T1 interval {raw.get('ci')!r}")
    table_n = _get(data.get("levels"), "tables", det, "none", "kept_after")
    if table_n is None:
        raise GateInputError(f"{det}: the level table has no 'none' count to check the rivals run against")
    if table_n != raw.get("n"):
        raise GateInputError(f"{det}: the rivals run's marked count {raw.get('n')} is not the level table's count "
                             f"{table_n} at level none")
    by_rival = t1.get("rivals")
    if not isinstance(by_rival, Mapping) or set(by_rival) != set(RIVALS):
        raise GateInputError(f"{det}: T1 needs exactly the rivals {list(RIVALS)}, got "
                             f"{sorted(by_rival) if isinstance(by_rival, Mapping) else by_rival!r}")
    forms, failed, form_figures = [], [], []
    for name in RIVALS:
        defined = []
        for form in ("matched", "removed"):
            entry = _get(by_rival[name], form)
            if not isinstance(entry, Mapping) or "auc" not in entry:
                raise GateInputError(f"{det}: rival {name!r} needs its {form} form as an object with an 'auc' "
                                     f"(null when undefined), got {entry!r}")
            value = _number(entry["auc"], f"{det} rival {name!r} {form}")
            form_figures.append(_fig(f"T1 rival {name} {form}", value if value is not None else "undefined",
                                     n=_need(entry, "rivals", "n"),
                                     population="marked sentences in this rival form, sentence list version 3",
                                     metric="AUC of marked against reference sentences; undefined means not tested",
                                     source=supply))
            if value is not None:
                defined.append((value, name, form, _get(by_rival[name], form, "n")))
        if not defined or min(defined)[0] < t1r["rival_min"]:
            failed.append(name)
        forms.extend(defined)
    t1_pass = auc >= t1r["point_min"] and ci[0] >= t1r["ci_low_min"] and not failed
    if t1.get("pass") is not t1_pass:
        raise GateInputError(f"{det}: the gate's T1 pass ({t1_pass}) and the run's own t1.pass "
                             f"({t1.get('pass')!r}) differ")
    kept = _need(rivals, "rivals", "kept")
    rows_read = _need(rivals, "rivals", "rows_read")
    dropped = rows_read - kept
    population = (f"sentence list version 3, {rows_read} rows read, {dropped} exact duplicate rows removed, "
                  f"{kept} kept sentences; {raw.get('n')} marked sentences at the marker "
                  f"alone (D-033) against {raw.get('n_reference')} reference sentences")
    metric = "AUC of marked against reference sentences, pairs inside the same document; 95 % document interval"
    src = RUNS["rivals"]
    low = min(forms) if forms else (None, None, None, None)
    low_metric = (f"as T1, rival '{low[1]}' {low[2]}; lowest of {len(forms)} defined forms" if forms
                  else "as T1; no rival form defined")
    if failed:
        low_metric += f"; rivals failing (below the floor or no defined form): {', '.join(failed)}"
    t1_out = {"pass": t1_pass, "rivals_failed": failed, "figures": [
        _fig("T1 separation", auc, ci=ci, n=raw.get("n"), population=population, metric=metric,
             source=src, floor=t1r["point_min"], ci_floor=t1r["ci_low_min"]),
        _fig("T1 lowest under any rival form", low[0], n=low[3], population=population, metric=low_metric,
             source=src, floor=t1r["rival_min"])] + form_figures}
    for key, kind in (("frozen", str), ("not_distinct", list), ("undecided_or_too_few", list), ("pass", bool)):
        if not isinstance(t2.get(key), kind):
            raise GateInputError(f"{det}: t2.{key} must be present as {kind.__name__}")
    undecided, not_distinct = list(t2["undecided_or_too_few"]), list(t2["not_distinct"])
    t2_pass = (t2["frozen"] == t2r["frozen_answer"] and len(not_distinct) <= t2r["not_distinct_max"]
               and len(undecided) <= t2r["undecided_max"])
    if t2["pass"] is not t2_pass:
        raise GateInputError(f"{det}: the gate's T2 pass ({t2_pass}) and the run's own t2.pass ({t2['pass']}) differ")
    t2_out = {"pass": t2_pass, "figures": [
        _fig("T2 distinct (EP-27 rule)", t2["frozen"], n=kept,
             population=(f"all {kept} kept sentences, sentence list version 3; {dropped} exact duplicate rows removed; "
                         f"{len(not_distinct)} variants not distinct, {len(undecided)} undecided or too "
                         "few"),
             metric="EP-27 rule: frozen answer and its published variants", source=src,
             not_distinct=not_distinct, undecided=undecided, run_pass=t2["pass"])]}
    return t1_out, t2_out


def _t3(det, data, rules, missing):
    t3 = data.get("t3_read")
    if t3 is None:
        return None
    reading = _get(t3, "t3", det, "reading")
    if not isinstance(reading, str):
        missing.append({"detector": det, "figure": "t3", "level": "marker-free sentences",
                        "would_supply": RUNS["t3_read"]})
        return None
    if reading not in T3_READINGS:
        raise GateInputError(f"{det}: T3 reading {reading!r} is not one the frozen T3 read writes {T3_READINGS}")
    figs = []
    for group in ("top", "control"):
        for reader in ("minimax", "deepseek"):
            r = _get(t3, "groups", f"{det}/{group}", reader)
            if not isinstance(r, Mapping):
                raise GateInputError(f"T3 {det}/{group}: missing reader {reader}")
            figs.append(_fig(f"T3 {group} rate, {reader}", r.get("rate"), n=r.get("usable"),
                             population=(f"{'top fiftieth' if group == 'top' else 'control'} marker-free "
                                         f"sentences, version 3; {_get(t3, 'groups', f'{det}/{group}', 'items')} "
                                         "drawn"),
                             metric="share read as the pole among usable answers (blind; LLM reader, not expert)",
                             source=RUNS["t3_read"]))
    return {"pass": reading == rules["t3"].get("pass_reading", "PASS"), "reading": reading, "figures": figs}


def _seeds(support, *path):
    each = _get(support, "groups", SUPPORT_LABEL, "prediction", "seeds", *path, "each")
    if not isinstance(each, list) or not each:
        return None
    bad = [e for e in each if not isinstance(e, Mapping)]
    if bad:
        raise GateInputError(f"T4 seed readings at {'/'.join(path)}: entries must be objects, got {bad[0]!r}")
    from experiments.epistemic_support import t4_reading  # EP-38's rule; imported here to keep numpy out of import
    return t4_reading(each), {r: sum(e.get("reading") == r for e in each) for r in T4_READINGS}, len(each)


def _t4_population(support):
    s = _get(support, "samples", "groups", SUPPORT_LABEL) or {}
    return (f"sentence list version 2, natural sample of {s.get('natural')} sentences, {s.get('natural_marked')} with "
            f"a citation or note, {s.get('natural_documents')} documents; fold seed pairs")


def _t4(det, data, missing):
    support = data.get("support")
    if support is None:
        return None
    got = _seeds(support, "dimensions", det)
    if got is None:
        missing.append({"detector": det, "figure": "t4", "level": "direction score", "would_supply": RUNS["support"]})
        return None
    reading, counts, n = got
    return {"reading": reading, "figures": [
        _fig("T4 outside check", reading, n=n, population=_t4_population(support),
             metric=f"helps / no gain / not decided of {n} seed pairs: {counts['helps']} / {counts['no gain']} / "
                    f"{counts['not decided']} (label: {SUPPORT_LABEL})", source=RUNS["support"], counts=counts)]}


def _need(obj, role, *keys):
    """A reported-only figure D-030 items 4 to 6 ask for: refuse when its key is absent or null (H5)."""
    value = _get(obj, *keys)
    if value is None:
        raise GateInputError(f"input {role!r} has no {'.'.join(keys)}; D-030 items 4 to 6 report it")
    return value


def _reported(det, level, data):
    out = []
    stab = data.get("stability")
    kept = _need(stab, "stability", "kept")
    for key, who in (("ep21", "headline writers (one model family)"), ("ep21_all_writers", "all four writers")):
        for kind, label in (("between_writers", "between writers"), ("single_generations", "between batches")):
            v = _number(_need(stab, "stability", "stability", key, det, kind, "min"), f"{det} stability {key} {kind}")
            out.append(_fig(f"stability {label}, {who}", v, floor=None,
                            population=f"sentence list version 3, {kept} kept sentences",
                            metric="Spearman correlation of order, lowest over compared direction pairs",
                            source=RUNS["stability"]))
    levels_kept = _need(data.get("levels"), "levels", "kept")
    for figure, at in (("coverage at the detector's level", level), ("coverage at the marker alone", "none")):
        row = _get(data.get("levels"), "tables", det, at)
        if not isinstance(row, Mapping):
            raise GateInputError(f"{det}: the level table has no row for level {at!r}")
        cov = _number(_need(row, "levels", "coverage_after"), f"{det} coverage at {at}")
        out.append(_fig(figure, cov, n=_need(row, "levels", "kept_after"), floor=None,
                        population=(f"{levels_kept} kept sentences, version 3, level {at} "
                                    f"({LEVEL_NAMES[at]})"),
                        metric="share of kept sentences the detector counts (D-030 item 7, D-032 item 3)",
                        source=RUNS["levels"]))
    pole = _get(data.get("documents"), "poles", det, "high_vs_free")
    if not isinstance(pole, Mapping):
        raise GateInputError(f"input 'documents' has no poles.{det}.high_vs_free; D-030 item 6 reports it")
    n_ref = _need(pole, "documents", "n_reference")
    for name, key, count in (("lowest document", "lowest_document", "documents_counted"),
                             ("lowest area", "lowest_area", "areas_counted")):
        value = _number(_need(pole, "documents", key), f"{det} {name}")
        n = _need(pole, "documents", count)
        out.append(_fig(name, value, n=n, floor=None,
                        population=(f"{n} counted (both groups at least 30 sentences); reference: "
                                    f"the dimension's own marker-free sentences ({n_ref}), "
                                    "not the T1 reference"),
                        metric="AUC, marked against marker-free sentences", source=RUNS["documents"]))
    return out


def _d032_lift(t3):
    """The general T3 lift D-032 quotes: pooled yes over usable answers of both readers, top minus control."""
    rate = {}
    for group in ("top", "control"):
        yes = usable = 0
        for reader in ("minimax", "deepseek"):
            r = _get(t3, "groups", f"general_particular/{group}", reader)
            y, u = _get(r, "yes"), _get(r, "usable")
            if isinstance(y, bool) or isinstance(u, bool) or not isinstance(y, int) or not isinstance(u, int) or u <= 0:
                raise GateInputError(f"the D-032 lift needs yes and usable counts for {reader} at general/{group}")
            yes, usable = yes + y, usable + u
        rate[group] = yes / usable
    return rate["top"] - rate["control"]


def _cautions(data):
    out = [f"{BUILT_BY}: the marker words, the contrast pairs, the stand-in reads and every figure were made by "
           "language models and code; no person labelled a sentence."]
    t3 = data.get("t3_read") or {}
    lifts = []
    for reader in ("minimax", "deepseek"):
        top = _get(t3, "groups", "general_particular/top", reader, "rate")
        ctl = _get(t3, "groups", "general_particular/control", reader, "rate")
        if isinstance(top, (int, float)) and isinstance(ctl, (int, float)):
            lifts.append(f"{reader} {top:.3f} against controls {ctl:.3f}, lift {top - ctl:.3f}")
    lift = _d032_lift(t3)
    if abs(lift - D032_LIFT) > D032_ROUNDING:
        raise GateInputError(f"the D-032 caution's lift {D032_LIFT} disagrees with the T3 input's {lift:.4f}")
    try:
        raw = D032_CAUTION_PATH.read_bytes()
    except OSError as error:
        raise GateInputError("missing D-032 frozen caution input") from error
    if hashlib.sha256(raw).hexdigest() != D032_CAUTION_SHA256:
        raise InputHashError("D-032 caution input differs from its pinned sha256")
    caution = json.loads(raw)
    low, high = caution["interval"]
    out.append(f"D-032 caution on the general T3 pass: the pass is a lift of {D032_LIFT} over controls on 30 against 30 "
               f"(95 % interval about {low} to {high}); controls read as general about half the time. It is not "
               "'nine in ten' (" + "; ".join(lifts) + "); two LLM stand-in readers (D-031), one read.")
    out.append(f"D-032 interval source: {caution['source']}; {caution['basis']}; "
               f"frozen input {D032_CAUTION_PATH.name}, sha256 {D032_CAUTION_SHA256}. "
               "Pinned separately by the runner; the confirmed preregistration is unchanged.")
    out.append(D033_POPULATION)
    stab = data.get("stability") or {}
    allw = {d: _get(stab, "stability", "ep21_all_writers", d, "between_writers", "min") for d in sorted(DETECTORS)}
    out.append("EP-37 note on other model families: the headline directions use pairs from one model family; a "
               "detector built from another family's pairs would rank sentences noticeably differently, most for "
               "attribution (lowest between-writer correlation with all four writers: "
               + ", ".join(f"{d} {v}" for d, v in allw.items()) + ").")
    out.append("T4 and the ceiling were read on sentence list version 2 (EP-31) and test the direction score, not "
               "the detector at its level; T1 and T2 are on version 3.")
    out.append("Lowest document and area use each dimension's marker-free sentences as reference, not the T1 "
               "reference; reported only, no floor (D-030 item 6).")
    return out


def evaluate(root, record: Mapping[str, Any]) -> dict:
    """Read the pinned inputs under ``record`` and return the result structure; refuse on anything missing."""
    checked = _check_record(record)
    data, found, missing = _load_inputs(Path(root), checked["inputs"])
    rules, levels = checked["rules"], checked["levels"]
    if data.get("t3_read") is not None:
        t3_level = _get(data["t3_read"], "level", "reading")
        read_level = {"MARKER ALONE": "none", "MEDIAN": "median"}.get(t3_level)
        if read_level is None:
            raise GateInputError(f"the D-032 read has no level reading to check the general level against "
                                 f"({t3_level!r})")
        if levels["general_particular"] != read_level:
            raise GateInputError(f"the record's level for general ({levels['general_particular']}) is not the D-032 "
                                 f"read's ({t3_level})")
    detectors = {}
    for det in sorted(DETECTORS):
        t1, t2 = _t1_t2(det, data, rules, missing)
        detectors[det] = {"level": levels[det], "level_rule": LEVEL_NAMES[levels[det]],
                          "t1_t2_level": "none",
                          "tests": {"t1": t1, "t2": t2, "t3": _t3(det, data, rules, missing),
                                    "t4": _t4(det, data, missing)}}
    ceiling = None
    if data.get("support") is not None:
        got = _seeds(data["support"], "ceiling")
        if got is None:
            missing.append({"detector": "ceiling", "figure": "t4", "level": "full vectors",
                            "would_supply": RUNS["support"]})
        else:
            ceiling = {"reading": got[0], "counts": got[1], "n": got[2], "population": _t4_population(data["support"]),
                       "source": RUNS["support"]}
    if missing:
        raise MissingInputs(missing)
    flags = {det: {"t1": d["tests"]["t1"]["pass"], "t2": d["tests"]["t2"]["pass"], "t3": d["tests"]["t3"]["pass"],
                   "t4": d["tests"]["t4"]["reading"]} for det, d in detectors.items()}
    reading = gate_reading(flags, ceiling=ceiling["reading"])
    for det, f in flags.items():
        detectors[det]["outcome"] = _outcome(f, ceiling["reading"])
    return {"gate": "G-01", "gate_id": gate_id, "built_by": BUILT_BY, "reading": reading, "ceiling": ceiling,
            "odd_state": ceiling["reading"] != "helps" and any(f["t4"] == "helps" for f in flags.values()),
            "t1_t2_population": D033_POPULATION,
            "detectors": detectors, "reported_only": {det: _reported(det, levels[det], data) for det in sorted(DETECTORS)},
            "cautions": _cautions(data), "inputs": found, "confirmation": checked["confirmation"],
            "rules": {k: v for k, v in rules.items()}}


def _outcome(f, ceiling):
    """D-029's outcome per detector, as this gate reads it."""
    if not (f["t1"] and f["t2"]):
        return "fails T1 or T2"
    if f["t4"] == "no gain" and ceiling == "helps":
        return "parked (T4 no gain beside a ceiling that helps)"
    if f["t3"] and f["t4"] == "helps":
        return "met (T1 to T4)"
    return "provisional detector (T3 or T4 not met)"


# --- the gate entry point ---------------------------------------------------------------------------------------

def _gate(rng, config: Mapping[str, Any]) -> dict:
    record = require_confirmed(gate_id, root=config["preregistration_root"])
    started = datetime.datetime.fromisoformat(config["started_at"])
    confirmed = datetime.datetime.fromisoformat(record["confirmed_at"].replace("Z", "+00:00"))
    if not confirmed < started:
        raise GateInputError(f"the record's confirmed_at {record['confirmed_at']} is not before the run's start "
                             f"{config['started_at']}")
    return evaluate(config["output_root"], record)


_gate.gate_id = gate_id


def run(output_root, *, preregistration_root=None) -> dict:
    """The gate run through ``run_gate`` (refuses without a confirmed ``g01_epistemic`` record).

    ``preregistration_root`` is for tests; the command always uses the tracked directory (PREREG_ROOT)."""
    preregistration_root = PREREG_ROOT if preregistration_root is None else preregistration_root
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    config = {"output_root": str(output_root), "preregistration_root": str(preregistration_root),
              "started_at": started}
    return run_gate(_gate, seed=0, config=config, preregistration_root=preregistration_root)


def rehearse(output_root, record: Mapping[str, Any]) -> dict:
    """Read the inputs under an unconfirmed record; report found and missing inputs. Not the gate run."""
    checked = _check_record(record)
    _, found, _ = _load_inputs(Path(output_root), checked["inputs"])
    out = {"label": "rehearsal, not the gate run", "inputs_found": [f["role"] for f in found], "missing": [],
           "reading": None, "result": None}
    try:
        result = evaluate(output_root, record)
    except MissingInputs as error:
        out["missing"] = error.missing
        return out
    out.update(reading=result["reading"], result=result)
    return out


# --- the renderer -----------------------------------------------------------------------------------------------

def _num(v):
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def _line(f):
    ci = f" (95% CI [{_num(f['ci'][0])}, {_num(f['ci'][1])}])" if f.get("ci") else ""
    n = f", n={f['n']}" if f.get("n") is not None else ""
    return (f"- {f['figure']}: {_num(f['value'])}{ci}{n}. Population: {f['population']}; metric: {f['metric']}; "
            f"source: {f['source']}.")


def render(result: Mapping[str, Any], *, revision: str) -> str:
    """The text of experiments/results/G-01.md for a result structure (TEMPLATE.md sections; figures only).

    ``revision``: the git commit of the checkout the run was made from."""
    if not isinstance(revision, str) or not revision.strip():
        raise GateInputError("render needs the code revision")
    r = result["rules"]
    conf = result.get("confirmation") or {}
    lines = ["# G-01 — Are the epistemic dimensions measurable stably and consistently across the corpus?", "",
             "## Hypothesis",
             "The two detectors (general vs particular, high pole; the attribution frame) separate marked from "
             "reference sentences under the fixed surface rivals and are distinct (D-026, D-029, D-030 item 1).", "",
             "## Threshold",
             f"Per detector: T1 at least {r['t1']['point_min']} with the interval's low end at least "
             f"{r['t1']['ci_low_min']}, and at least {r['t1']['rival_min']} under every form of every rival "
             f"({r['t1']['source']}); T2 {r['t2']['source']}; T3 {r['t3']['source']}; T4 {r['t4']['rule']} "
             f"({r['t4']['source']}); the reading by {r['reading']['source']}. Levels: "
             + ", ".join(f"{d} {result['detectors'][d]['level_rule']}" for d in sorted(result["detectors"]))
             + f" ({r['levels']['source']}); the level governs the coverage and the stated level only, T1 and T2 are "
             f"read at the marker alone ({r['levels']['applies_to']['source']}). Thresholds confirmed by the "
             "operator in D-030; the level for general and T3 by D-032 (delegated, D-031). Record "
             f"g01_epistemic confirmed by {conf.get('confirmed_by') or 'nobody (unconfirmed)'} at "
             f"{conf.get('confirmed_at') or 'no time'}, before the run.", "",
             "## Method",
             f"Code revision {revision} (experiments/gates/g01_epistemic.py). Reads stored results of frozen runs "
             "only; nothing is recomputed. Inputs, paths relative to the output root, sha256 pinned in the "
             "preregistration: " + "; ".join(f"{i['path']}, {i['run']} ({i['sha256'][:12]})"
                                             for i in result["inputs"]) + ".",
             result["t1_t2_population"],
             "The 16 forms hold about 14 distinct tests: document-matched repeats raw T1, and the "
             "negation matched and removed forms use the same pairs because the reference has no negation. Forms are not independent replications.", "",
             "## Numbers"]
    for det in sorted(result["detectors"]):
        d = result["detectors"][det]
        lines.append(f"### {det} (level: {d['level_rule']}; outcome: {d['outcome']})")
        for name, t in d["tests"].items():
            state = t.get("reading") if name in ("t3", "t4") else ("pass" if t["pass"] else "not met")
            lines.append(f"- **{name.upper()}: {state}**")
            lines.extend("  " + _line(f) for f in t["figures"])
        lines.append("")
    c = result["ceiling"]
    counts = ", ".join(f"{c['counts'][reading]} {reading}" for reading in ("helps", "no gain", "not decided"))
    lines += [f"Ceiling (full vectors): {c['reading']}, n={c['n']} seed pairs ({counts}); population: "
              f"{c['population']}; source: {c['source']}.", "",
              f"Basis: population: sentence list version 3 (T1 to T3), version 2 (T4), counts per line above; "
              f"metric: as named per line; reference: the reference sentences of ep32 (T1, T2), controls (T3), the "
              f"baseline and cues (T4); built by: LLM ({BUILT_BY})", "",
              "## Reported only (no floors, D-030 items 4 to 6)"]
    for det in sorted(result["reported_only"]):
        lines.append(f"### {det}")
        lines.extend(_line(f) for f in result["reported_only"][det])
        lines.append("")
    lines += ["## Cautions"] + [f"- {x}" for x in result["cautions"]] + [""]
    lines += ["## Verdict", f"**{result['reading']}**, read by `experiments.gates.g01.gate_reading` (D-030 item 12) "
              f"from the figures above; {BUILT_BY}. A reading, not a registry status: the planner and the operator "
              "change the registry."]
    if result["odd_state"]:
        lines.append("Odd state: a detector helps while the ceiling does not (T4).")
    lines += ["", "## Fallback taken",
              "none" if result["reading"] == "passed" else
              (f"Failed: {ARCH_FALLBACK}. Detectors parked or failing are named in their outcome above."
               if result["reading"] == "failed" else
               "Detectors not meeting T3 or T4 stay provisional detectors (D-029); any detector parked or failing "
               "is named in its outcome above."), ""]
    return "\n".join(lines)


# --- command line -----------------------------------------------------------------------------------------------

def _revision() -> str:
    """The git commit of this checkout; refuses a dirty checkout (the run names the code it ran)."""
    def git(*args):
        return subprocess.run(["git", "-C", str(REPO_ROOT), *args], check=True, capture_output=True,
                              text=True).stdout.strip()
    try:
        head, dirty = git("rev-parse", "HEAD"), git("status", "--porcelain")
    except (OSError, subprocess.CalledProcessError) as error:
        raise GateInputError(f"cannot read the code revision: {error}") from error
    if dirty:
        raise GateInputError("the checkout is dirty; the gate run names a committed code revision")
    return head


def _in_checkout(path: Path) -> bool:
    """True when the resolved path lies under any directory holding a ``.git`` entry (file or directory)."""
    resolved = Path(path).resolve()
    return any((parent / ".git").exists() for parent in resolved.parents)


def _record_json_path() -> Path:
    """The private --json path the record's part 2 command gives (under the gitignored output root; the record is
    frozen, so the run binds --json to this path rather than to experiments/results/)."""
    words = PART_2_COMMAND.split()
    return Path(words[words.index("--json") + 1]).resolve()


def _write_both(pairs) -> None:
    """Write each (target, text) to a temporary name beside it; rename only after all are written (H7)."""
    temps, done = [], []
    try:
        for target, text in pairs:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
            temps.append(tmp)
            tmp.write_text(text, encoding="utf-8")
        for (target, _), tmp in zip(pairs, temps):
            if target.exists():
                raise FileExistsError(f"{target} already exists; the gate runs once")
        for (target, _), tmp in zip(pairs, temps):
            os.replace(tmp, target)
            done.append(target)
    except BaseException:
        for path in temps + done:
            path.unlink(missing_ok=True)
        raise


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.gates.g01_epistemic", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="the gate run (part 2; needs the confirmed tracked g01_epistemic record)")
    p_run.add_argument("--root", required=True, type=Path)
    p_run.add_argument("--json", required=True, type=Path,
                       help="private result file, the path the record's command gives; must not exist")
    p_run.add_argument("--markdown", required=True, type=Path, help="experiments/results/G-01.md; must not exist")
    p_reh = sub.add_parser("rehearse", help="rehearsal under the unconfirmed draft record; writes only --json")
    p_reh.add_argument("--root", required=True, type=Path)
    p_reh.add_argument("--record", required=True, type=Path)
    p_reh.add_argument("--json", required=True, type=Path, help="private file outside every git checkout")
    args = parser.parse_args(argv)
    if args.command == "rehearse":
        if _in_checkout(args.json):
            parser.error(f"--json {args.json} is inside a git checkout; a rehearsal writes outside every checkout")
        rep = rehearse(args.root, json.loads(args.record.read_text(encoding="utf-8")))
        args.json.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"rehearsal, not the gate run: found {rep['inputs_found']}; missing {len(rep['missing'])}; "
              f"reading {rep['reading']}")
        return 0
    results = (REPO_ROOT / "experiments" / "results").resolve()
    if args.markdown.resolve() != results / "G-01.md":
        parser.error(f"--markdown must be {results / 'G-01.md'} (experiments/results/ of this checkout)")
    if args.json.resolve() != _record_json_path():
        parser.error(f"--json must be {_record_json_path()}, as the record's part 2 command gives")
    for target in (args.json, args.markdown):
        if target.exists():
            parser.error(f"{target} already exists; the gate runs once")
    try:
        revision = _revision()
    except GateInputError as error:
        parser.error(str(error))
    out = run(args.root)
    text = render(out["result"], revision=revision)
    body = serialize({**out, "code_revision": revision}) + "\n"
    _write_both([(args.json, body), (args.markdown, text)])
    print(f"G-01 reading: {out['result']['reading']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
