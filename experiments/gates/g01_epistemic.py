"""G-01 gate run for the two epistemic detectors (EP-41; D-026, D-029, D-030, D-031, D-032).

One command, given the private output root: checks a confirmed ``g01_epistemic`` preregistration (through
``experiments.runner.run_gate``), reads the frozen run outputs it pins (refusing on a changed sha256), derives T1,
T2, T3 and T4 per detector and the ceiling at the levels the record fixes (D-030 item 7, D-032 item 3), and reads
the gate with ``experiments.gates.g01.gate_reading``. It recomputes nothing a frozen run fixed: every figure is
read from a stored result; the only arithmetic is comparing figures with the recorded floors, the lowest rival
form, and EP-38's T4 rule (``experiments.epistemic_support.t4_reading``) over the stored per-seed readings.

A figure the record asks for at a level no frozen run produced is never computed here: the run refuses with
``MissingInputs``, naming the frozen run that would have to supply it.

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
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping

from experiments.gates.g01 import DETECTORS, T4_READINGS, gate_reading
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
        entry = dict(inputs[role])
        if role == "rivals":
            entry.setdefault("level", "none")
        pinned[role] = entry
    return {
        "gate": gate_id,
        "threshold": ("per detector: T1 AUC >= 0.65 with 95 % interval low end >= 0.60 and >= 0.60 under every "
                      "form of every rival; T2 the EP-27 rule (no variant not distinct, at most one undecided); "
                      "T3 by the D-032 stand-in read; T4 'helps' on at least one fold seed pair; reading by "
                      "gate_reading (D-030 item 12)"),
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
                   "rival_rule": "the lowest AUC over both forms (matched, removed) of every rival",
                   "source": "D-029; D-030 item 2"},
            "t2": {"not_distinct_max": 0, "undecided_max": 1, "frozen_answer": "distinct",
                   "source": "D-029; D-030 item 3 (the EP-27 rule, run on version 3 in ep32)"},
            "t3": {"pass_reading": "PASS", "source": "D-029; D-030 item 10; D-031 stand-in readers; D-032 items 1-2"},
            "t4": {"rule": "helps when at least one fold seed pair helps; else no gain with 8 of 10, else not decided",
                   "label": SUPPORT_LABEL, "source": "D-029; D-030 item 11; EP-38 (epistemic_support.t4_reading)"},
            "ceiling": {"rule": "the same T4 rule on the ceiling row (full vectors)", "source": "D-030 item 11; EP-38"},
            "reading": {"rule": "experiments.gates.g01.gate_reading", "source": "D-030 item 12; EP-38"},
            "levels": {"general_particular": "none", "attribution_frame": "median",
                       "source": "D-030 item 7 (attribution: median); D-032 item 3 (general: marker alone)"},
            "reported_only": {"figures": ["stability on sentence list version 3", "coverage", "lowest document",
                                          "lowest area"],
                              "source": "D-030 items 4, 5 and 6: no floors"},
        },
        "inputs": pinned,
        "part_2_command": PART_2_COMMAND,
    }


def _check_record(record: Mapping[str, Any]) -> dict:
    rules, inputs = record.get("rules"), record.get("inputs")
    if not isinstance(rules, Mapping) or not isinstance(inputs, Mapping):
        raise GateInputError("record needs 'rules' and 'inputs'")
    extra = {r for r in inputs if r.startswith("rivals@")}
    if set(inputs) - extra != set(INPUT_PATHS):
        raise GateInputError(f"record inputs must be exactly {sorted(INPUT_PATHS)}, plus optional rivals@<level>")
    for role in extra:
        if inputs[role].get("level") != role.split("@", 1)[1]:
            raise GateInputError(f"input {role!r} must declare level {role.split('@', 1)[1]!r}")
    for role, entry in inputs.items():
        if not isinstance(entry, Mapping) or not isinstance(entry.get("path"), str) or not isinstance(
                entry.get("sha256"), str) or len(entry["sha256"]) != 64:
            raise GateInputError(f"input {role!r} needs a path and a sha256")
        if Path(entry["path"]).is_absolute() or ".." in Path(entry["path"]).parts:
            raise GateInputError(f"input {role!r} path must stay under the output root")
    levels = {k: v for k, v in dict(rules.get("levels") or {}).items() if k != "source"}
    if set(levels) != set(DETECTORS) or not all(v in LEVEL_NAMES for v in levels.values()):
        raise GateInputError(f"rules.levels must give exactly {sorted(DETECTORS)} a level of {sorted(LEVEL_NAMES)}")
    for test, keys in (("t1", ("point_min", "ci_low_min", "rival_min")), ("t2", ("not_distinct_max", "undecided_max"))):
        t = rules.get(test)
        if not isinstance(t, Mapping) or not all(isinstance(t.get(k), (int, float)) and not isinstance(t.get(k), bool)
                                                 for k in keys):
            raise GateInputError(f"rules.{test} needs numbers {keys}")
    rival_levels = [inputs[r].get("level") for r in inputs if r == "rivals" or r.startswith("rivals@")]
    if not all(v in LEVEL_NAMES for v in rival_levels) or len(set(rival_levels)) != len(rival_levels):
        raise GateInputError("each rivals input needs the level its frozen run was made at, one input per level")
    return {"rules": rules, "inputs": inputs, "levels": levels}


# --- reading the frozen inputs ----------------------------------------------------------------------------------

def _load_inputs(root: Path, inputs: Mapping[str, Mapping[str, Any]]):
    data, found, missing = {}, [], []
    for role, entry in inputs.items():
        path = Path(root) / entry["path"]
        try:
            raw = path.read_bytes()
        except OSError:
            missing.append({"detector": "all", "figure": role, "level": entry.get("level", "n/a"),
                            "would_supply": f"{RUNS[role.split('@')[0]]} at {entry['path']}"})
            continue
        digest = hashlib.sha256(raw).hexdigest()
        if digest != entry["sha256"]:
            raise InputHashError(f"input {role!r} ({entry['path']}): sha256 {digest} differs from the pinned "
                                 f"{entry['sha256']}")
        try:
            data[role] = json.loads(raw)
        except ValueError as error:
            raise GateInputError(f"input {role!r} is not JSON") from error
        run_name = RUNS[role.split("@")[0]] + (f", level {entry['level']}" if "@" in role else "")
        found.append({"role": role, "path": entry["path"], "sha256": digest, "run": run_name})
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


def _t1_t2(det, level, data, checked, rules, missing):
    t1r, t2r = rules["t1"], rules["t2"]
    by_level = {e["level"]: r for r, e in checked["inputs"].items() if r == "rivals" or r.startswith("rivals@")}
    supply = (f"a frozen rivals run ({RUNS['rivals'].split(' (')[0]}-style, experiments.epistemic_rivals) at level "
              f"{level}, pinned as input rivals@{level}")
    role = by_level.get(level)
    if role is not None and role not in data:
        return None, None  # the file itself is missing and already listed
    rivals, run_level = data.get(role), level
    if role is None:
        for fig in ("t1", "t1 under each rival", "t2"):
            missing.append({"detector": det, "figure": fig, "level": level, "would_supply": supply})
        return None, None
    t1, t2 = _get(rivals, "t1", det), _get(rivals, "t2", det)
    raw = _get(t1, "raw")
    ok_raw = isinstance(raw, Mapping) and isinstance(raw.get("auc"), (int, float)) and isinstance(raw.get("ci"), list)
    if not ok_raw or not isinstance(_get(t1, "rivals"), Mapping) or not t1["rivals"]:
        missing.append({"detector": det, "figure": "t1", "level": level, "would_supply": supply})
    if not isinstance(t2, Mapping) or "frozen" not in t2:
        missing.append({"detector": det, "figure": "t2", "level": level, "would_supply": supply})
    if any(m["detector"] == det for m in missing):
        return None, None
    table_n = _get(data.get("levels"), "tables", det, run_level, "kept_after")
    if table_n is not None and table_n != raw.get("n"):
        raise GateInputError(f"{det}: the rivals run's marked count {raw.get('n')} is not the level table's count "
                             f"{table_n} at level {run_level}")
    kept = rivals.get("kept")
    population = (f"sentence list version 3, {kept} kept sentences; {raw.get('n')} marked sentences at level "
                  f"{run_level} ({LEVEL_NAMES[run_level]}) against {raw.get('n_reference')} reference sentences")
    metric = "AUC of marked against reference sentences, pairs inside the same document; 95 % document interval"
    src = RUNS["rivals"] if role == "rivals" else f"{role} ({checked['inputs'][role]['path']})"
    forms = []
    for name, rival in sorted(t1["rivals"].items()):
        for form in ("matched", "removed"):
            auc = _get(rival, form, "auc")
            if isinstance(auc, (int, float)):
                forms.append((auc, name, form, _get(rival, form, "n")))
    if not forms:
        missing.append({"detector": det, "figure": "t1 under each rival", "level": level, "would_supply": supply})
        return None, None
    low = min(forms)
    t1_pass = raw["auc"] >= t1r["point_min"] and raw["ci"][0] >= t1r["ci_low_min"] and low[0] >= t1r["rival_min"]
    t1_out = {"pass": t1_pass, "figures": [
        _fig("T1 separation", raw["auc"], ci=raw["ci"], n=raw.get("n"), population=population, metric=metric,
             source=src, floor=t1r["point_min"], ci_floor=t1r["ci_low_min"]),
        _fig("T1 lowest under any rival form", low[0], n=low[3], population=population,
             metric=f"as T1, rival '{low[1]}' {low[2]}; lowest of {len(forms)} forms", source=src,
             floor=t1r["rival_min"])]}
    undecided = list(t2.get("undecided_or_too_few") or [])
    not_distinct = list(t2.get("not_distinct") or [])
    t2_pass = (t2.get("frozen") == t2r.get("frozen_answer", "distinct") and len(not_distinct) <= t2r["not_distinct_max"]
               and len(undecided) <= t2r["undecided_max"])
    t2_out = {"pass": t2_pass, "figures": [
        _fig("T2 distinct (EP-27 rule)", t2.get("frozen"),
             population=f"as T1; {len(not_distinct)} variants not distinct, {len(undecided)} undecided",
             metric="EP-27 rule: frozen answer and its published variants", source=src,
             not_distinct=not_distinct, undecided=undecided, run_pass=t2.get("pass"))]}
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
    figs = []
    for group in ("top", "control"):
        for reader in ("minimax", "deepseek"):
            r = _get(t3, "groups", f"{det}/{group}", reader)
            if isinstance(r, Mapping):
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


def _reported(det, level, data):
    out = []
    stab = data.get("stability")
    for key, who in (("ep21", "headline writers (one model family)"), ("ep21_all_writers", "all four writers")):
        for kind, label in (("between_writers", "between writers"), ("single_generations", "between batches")):
            v = _get(stab, "stability", key, det, kind, "min")
            if v is not None:
                out.append(_fig(f"stability {label}, {who}", v, floor=None,
                                population=f"sentence list version 3, {_get(stab, 'kept')} kept sentences",
                                metric="Spearman correlation of order, lowest over compared direction pairs",
                                source=RUNS["stability"]))
    row = _get(data.get("levels"), "tables", det, level)
    if isinstance(row, Mapping):
        out.append(_fig("coverage", row.get("coverage_after"), n=row.get("kept_after"), floor=None,
                        population=f"{_get(data.get('levels'), 'kept')} kept sentences, version 3, level {level}",
                        metric="share of kept sentences the detector counts", source=RUNS["levels"]))
    pole = _get(data.get("documents"), "poles", det, "high_vs_free")
    if isinstance(pole, Mapping):
        for name, key, count in (("lowest document", "lowest_document", "documents_counted"),
                                 ("lowest area", "lowest_area", "areas_counted")):
            out.append(_fig(name, pole.get(key), n=pole.get(count), floor=None,
                            population=(f"{pole.get(count)} counted (both groups at least 30 sentences); reference: "
                                        f"the dimension's own marker-free sentences ({pole.get('n_reference')}), "
                                        "not the T1 reference"),
                            metric="AUC, marked against marker-free sentences", source=RUNS["documents"]))
    return out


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
    out.append("D-032 caution on the general T3 pass: controls read as general about half the time, so the "
               "information is the lift over controls, not the top rate (" + "; ".join(lifts) + "); 30 against 30, "
               "two LLM stand-in readers (D-031), one read.")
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
    t3_level = _get(data.get("t3_read"), "level", "reading")
    if t3_level is not None:
        read_level = {"MARKER ALONE": "none", "MEDIAN": "median"}.get(t3_level)
        if levels["general_particular"] != read_level:
            raise GateInputError(f"the record's level for general ({levels['general_particular']}) is not the D-032 "
                                 f"read's ({t3_level})")
    detectors = {}
    for det in sorted(DETECTORS):
        t1, t2 = _t1_t2(det, levels[det], data, checked, rules, missing)
        detectors[det] = {"level": levels[det], "level_rule": LEVEL_NAMES[levels[det]],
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
            "detectors": detectors, "reported_only": {det: _reported(det, levels[det], data) for det in sorted(DETECTORS)},
            "cautions": _cautions(data), "inputs": found,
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
    return evaluate(config["output_root"], record)


_gate.gate_id = gate_id


def run(output_root, *, preregistration_root=DEFAULT_ROOT) -> dict:
    """The gate run through ``run_gate`` (refuses without a confirmed ``g01_epistemic`` record)."""
    config = {"output_root": str(output_root), "preregistration_root": str(preregistration_root)}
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


def render(result: Mapping[str, Any]) -> str:
    """The text of experiments/results/G-01.md for a result structure (TEMPLATE.md sections; figures only)."""
    r = result["rules"]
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
             + f" ({r['levels']['source']}). Confirmed by the operator in D-030; the level for general and T3 by "
             "D-032 (delegated, D-031). Recorded in the g01_epistemic preregistration before the run.", "",
             "## Method",
             "Reads stored results of frozen runs only; nothing is recomputed. Inputs (sha256 pinned in the "
             "preregistration): " + "; ".join(f"{i['run']} ({i['sha256'][:12]})" for i in result["inputs"]) + ".", "",
             "## Numbers"]
    for det in sorted(result["detectors"]):
        d = result["detectors"][det]
        lines.append(f"### {det} (level: {d['level_rule']}; outcome: {d['outcome']})")
        for name, t in d["tests"].items():
            state = t.get("reading") if name == "t4" else ("pass" if t["pass"] else "not met")
            lines.append(f"- **{name.upper()}: {state}**")
            lines.extend("  " + _line(f) for f in t["figures"])
        lines.append("")
    c = result["ceiling"]
    lines += [f"Ceiling (full vectors): {c['reading']}, n={c['n']} seed pairs ({c['counts']}); population: "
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
              "Detectors not meeting T3 or T4 stay provisional detectors (D-029); any detector parked or failing is "
              "named in its outcome above.", ""]
    return "\n".join(lines)


# --- command line -----------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.gates.g01_epistemic", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="the gate run (part 2; needs a confirmed g01_epistemic record)")
    p_run.add_argument("--root", required=True, type=Path)
    p_run.add_argument("--json", required=True, type=Path, help="private result file")
    p_run.add_argument("--markdown", type=Path, help="experiments/results/G-01.md")
    p_run.add_argument("--prereg-root", type=Path, default=DEFAULT_ROOT)
    p_reh = sub.add_parser("rehearse", help="rehearsal under the unconfirmed draft record; writes only --json")
    p_reh.add_argument("--root", required=True, type=Path)
    p_reh.add_argument("--record", required=True, type=Path)
    p_reh.add_argument("--json", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "rehearse":
        rep = rehearse(args.root, json.loads(args.record.read_text(encoding="utf-8")))
        args.json.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"rehearsal, not the gate run: found {rep['inputs_found']}; missing {len(rep['missing'])}; "
              f"reading {rep['reading']}")
        return 0
    out = run(args.root, preregistration_root=args.prereg_root)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(serialize(out) + "\n", encoding="utf-8")
    if args.markdown:
        args.markdown.write_text(render(out["result"]), encoding="utf-8")
    print(f"G-01 reading: {out['result']['reading']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
