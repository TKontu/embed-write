# Gate pre-registration

> **D-034 (2026-12-06, operator):** a preregistration is a review-gated contract, as in iknos: the
> planner promotes the record in a PR that changes nothing else, an independent (Fable) review checks it
> against the decisions, and merge_guard merges it before the run. The merge commit is the proof the
> thresholds came first; the record may not change after merge. Where this README says only the expert confirms, D-034 supersedes it.

Before a gate runs, save its record as `<gate>.json` in this directory. Only the
expert fills `confirmed_by`; confirming a threshold is an [H] act. Agents must
not create confirmations. A confirmed record is fixed (architecture §6):
the tool never overwrites or changes it. If a record is wrong, the expert deletes
it by hand before any run, then confirms again.

Command: the expert writes a record with
`python -m experiments.preregistration confirm GATE --threshold TEXT --metric TEXT --confirmed-by NAME [--root DIR] [--recorded-commit REF]`.
It sets `confirmed_at` to the current UTC time, writes `ROOT/GATE.json` atomically, re-validates it
with `load` and prints `wrote PATH`. It refuses to overwrite an existing record (exit 1) and
rejects a blank name or bad gate id (exit 2). Only the expert runs it.

Record fields:

| Field | Format |
| --- | --- |
| `gate` | Nonempty gate ID matching the filename and requested gate, e.g. `G-01` |
| `threshold` | Nonempty text describing the confirmed threshold |
| `metric` | Nonempty text naming the metric |
| `confirmed_by` | Nonempty expert identity, filled only by the expert |
| `confirmed_at` | ISO 8601 UTC date-time, with `Z` or `+00:00` offset |
| `recorded_commit` | Optional nonempty commit reference text |

`load(gate, root=...)` and `require_confirmed(gate, root=...)` return the validated
record or raise `PreregistrationError` for missing, malformed, mismatched or
unconfirmed records. `root` is the directory containing the JSON files; by default
it is this directory, independent of the working directory. Gate IDs use letters,
digits, underscores and hyphens.

`runner.run_gate(..., preregistration_root=...)` checks the record before invoking
the gate and copies it into the run manifest under `preregistration`. Only the
synthetic `sample` gate is exempt, through the runner's explicit `exempt` tuple.
There is no caller-supplied bypass. Unit tests use synthetic records in temporary
directories; they are not expert confirmations or real gate evidence.

Validation checks the supplied metadata, not the identity of its author. Keep the
confirmed record under version control for review. Production gate modules remain
unwired until the G-01 run (todo-01, X-00); these checks do not mark any gate passed.

## G-01 for the two epistemic detectors (`g01_epistemic`, EP-41)

`g01_epistemic.draft.json` is the prepared record for the epistemic G-01 run
(`experiments/gates/g01_epistemic.py`; the old annotation-kappa gate keeps the id `g01`). It holds every rule
with its source (D-029, D-030 items, D-032, D-033), the sha256 of each frozen input it reads and the exact command of
part 2. The thresholds were confirmed by the operator in D-030 and, where D-030 left a choice, by D-032
(delegated, D-031). The draft is **unconfirmed**: `confirmed_by` and `confirmed_at` are empty and `load` never
reads a `.draft.json`. What is owed: the person entitled to confirm copies it to `g01_epistemic.json`, fills
`confirmed_by` and `confirmed_at` (ISO 8601 UTC) by hand (the `confirm` command cannot write the `rules` and
`inputs` fields) and changes nothing else. The gate refuses a record that differs from
`draft_record` of its pinned inputs in any field other than `confirmed_by` and `confirmed_at` (floors, levels,
detectors, rule texts), and checks each pinned sha256 against its file. There are exactly six inputs, no
`rivals@<level>` input: T1, T1 under each rival and T2 are read for both detectors from ep32 on the marked group
at the marker alone (D-033); the levels (general: marker alone; attribution: median) govern only the reported
coverage and the stated level of each detector. The `run` command always reads the record from this directory
and refuses if its result files already exist, the checkout is dirty, `confirmed_at` is not before the run's
start, `--markdown` is not `experiments/results/G-01.md` of the checkout it runs in, or `--json` is not the path
the record's command gives; it writes both files only together. `rehearse`
writes its report outside every git checkout only.
