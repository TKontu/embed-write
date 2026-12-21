# MV-138 step 1: does the role cut-off fitted on private reports hold on public text, frozen blind

- **Status:** frozen, before MV-135's predictions exist. Nothing was fitted, no label, prediction or figure under `output/` was opened, no card and no language model was used, `$0.00`.
- **Time:** the freeze was whole on 2026-12-20 at 15:20:27 UTC. `output/moves/mv135-r313/score` did not exist then; that folder held `freeze.json` only. The freeze was pushed at 15:22:24 UTC as commit `4a75ce58`, and the folder was the same then.
- **What it is:** everything needed to evaluate once without a further choice. LLM-built and provisional: no person judged a sentence, and it is no gate pass.
- **Row, rulings:** MV-138; D-166, D-034, D-161, D-165. **Lane:** `R313/A644`, Claude Opus 5.5, base `54e2185ddff8b3dcb814bbe41fde880f5d7bfbcb`.
- **Code:** `experiments/d166_role_cutoff_public.py` (caller: its own command line; unwired by design until G-04). **Tests:** `tests/test_d166_role_cutoff_public.py`.

## 1. The question

The production checkpoint shows a role when its confidence reaches a cut-off, chosen on private reports so that at most 10 % of the shown roles are wrong. Does that hold on public text, on which no model trained?

**Figure E:** for each of MV-135's 15 models alone, the share of wrong roles among the public sentences at or above the cut-off; then the mean over the 15. Only sentences on whose role both readers of MV-134 agree count (2,283 of 3,360, as MV-134 published).

## 2. The readings, in this order

| | Reading | Rule, from unrounded values | What it leads to |
| --- | --- | --- | --- |
| a | **no cut-off to test** | the cut-off is null | the cut-off stays as it is, and the limit is written beside it |
| b | **the promise carries over** | the upper end of E is under 0.13 | the cut-off is the candidate for LY-03 and LY-07 on text of any of the kinds read here |
| c | **the promise does not carry over** | the lower end of E is above 0.10 | on a kind of text the model was not trained on, a role is the candidate for being shown only after the slow layer confirms it; named to the operator with G-04 |
| d | **not decided** | otherwise | as (a) |

The interval is 95 %, from 2,000 draws of whole documents, all 15 models on the same draw. No flag, gate or default changes on any reading. An interval from 0.10 to under 0.13 fits both (b) and (c); (b) is read first.

## 3. The two numbers

- They are the temperature and the cut-off the production checkpoint gets: the same function (`_calibrate_head` of MV-122, in the production module's private copy) on the same private out-of-fold predictions. Its `calibrate` is not called and nothing is written into its folder.
- If the production checkpoint's `calibration.json` exists when `evaluate` runs, the numbers must be equal to the last digit, or it refuses. The result says whether there was one to compare with. `equal_to_the_production_checkpoint: false` means that there was no file yet, not that the numbers differ; then the comparison is made by hand once the file exists.
- Nothing is fitted on public text.

## 4. When `evaluate` runs

It refuses, before any prediction is read, unless all of this holds:

1. This freeze and MV-135's verify. This also checks the bytes of the production checkpoint's freeze.
2. No private or public document is among the 29 of `test_half` or those of MV-33, and no public one is among the training documents. Ids only, before any label is read.
3. The records of this freeze and of MV-135's stand on `origin/main`.
4. The label tables are those that `origin/main` names.
5. `docs/discovery/mv135-retrain-results-r313.md` stands on `origin/main` with one line for each of `results.json`, `score/score.json` and `score/predictions.npz`, the files match, and they belong together.

**It takes every reading of MV-135.** If the role reads "worse" or a kept mark "harmed", the figures are still computed, and the result says that no checkpoint follows unless the planner decides otherwise.

## 5. Who chose what

**The planner (row MV-138, D-166):** the 15 models read alone, the source of both numbers, the population, figure E, the four readings with their order and bars, the bootstrap, what each leads to, and the list of figures beside.

**Mine, where the row is open:**

- **The bootstrap seed:** `138001`. Every figure of one population uses the same draws.
- **No value:** if a model shows no sentence with an agreed role, in the population or in one draw, E has no interval and the reading is (d). A figure beside then has no interval either, and the number of usable draws stands with it.
- **An agreed `other`** is a class like the rest, as in the fit of the cut-off.
- **A confidence equal to the cut-off** is shown, as in MV-122's serving code.
- **The comparison with `calibration.json`** covers all temperatures and mark thresholds too.
- **Each role** is given three ways: wrong among those shown as it, wrong among those agreed as it, and the share shown of those agreed as it.
- **Each reader alone:** on all sentences both answered, so that the model against Gemma, against Qwen, and the two against each other stand on the same sentences; once for those shown, once for all.
- **Each mark:** kappa, the share of wrong ones among its yes, and the share of agreed yes it misses.
- **The old model** is read on the role only, against the new labels, whose wording it never saw.
- **E on private text** is the production checkpoint's own nested figure: three seeds pooled, without an interval.
- **One added figure:** the share of wrong roles without any cut-off.

## 6. What the design can detect

From published figures only: MV-90's interval on private text (0.1001, 0.0824 to 0.1270, 2,648 sentences shown, 24 documents), the share one model shows (0.63, MV-122) and the 2,283 public sentences.

- **Expected half-width of the interval of E: about 0.021.**
- Four times in five it reads (b) if E is truly 0.0995 or lower, and (c) if E is truly 0.1305 or higher. Between the two, "not decided" is a likely end.

| If E is truly | 0.08 | 0.09 | 0.10 | 0.11 | 0.12 |
| --- | --- | --- | --- | --- | --- |
| Chance of reading (b) | 1.00 | 0.96 | 0.79 | 0.45 | 0.15 |

It is a rough guide: sentences of one public document may be more or less alike than those of a private one.

**Seen when this was written:** MV-122's nested error of 10.14 % on private text, and OOD-01's 11.58 % wrong among the 70 % most confident public sentences. The second is the mean of the old model's 15 models on the old labels, not one model at this cut-off. The planner fixed the bars; D-166 lists what the planner had seen.

## 7. What it cannot show

- **Not correctness.** E is agreement with two local readers, on the sentences where they agree, which are the easier ones. On all text the error is probably higher.
- **Not the served checkpoint.** The 15 are fold models, each trained on about 80 % of the documents. The product's one model is trained on all of them and is not read here.
- **Not other kinds of text.** The public text is 30 arXiv papers and 10 Gutenberg books. With 10 books, the figures for books alone are wide.
- The interval covers which documents were drawn, not which seeds were trained.

## 8. Step 2

After the D-034 review and merge of this freeze and the D-023 audit and merge of MV-135's results. **Run it from a worktree at the merged head, without a `.venv` of its own** (D-123 item 1). The steps run one after another.

```sh
set -euo pipefail
git fetch -q origin main && /work/gpuqueue/bin/gq run -c cpu:1 -e 3m -n "embed-write MV-138 ready" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d166_role_cutoff_public ready
/work/gpuqueue/bin/gq run -c cpu:1 -e 3m -n "embed-write MV-138 verify-freeze" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d166_role_cutoff_public verify-freeze
/work/gpuqueue/bin/gq run -c cpu:1 -e 4m -n "embed-write MV-138 evaluate" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d166_role_cutoff_public evaluate
```

Then the results record and the D-023 audit.

- **Time:** the figures took 13 seconds and the calibration 1.4 at full size on invented arrays, with 84 MB at the peak. MV-135's `evaluate`, whose checks are run here too, took 57 seconds.
- **It runs once:** it refuses if `results.json` exists. After that, `verify-freeze` needs `--allow-step2`.
- **After a refusal:** write a blocked result; do not patch a frozen file. No model is loaded, so nothing has to be unloaded.

## 9. Evidence

| Check | Result | Lease |
| --- | --- | --- |
| Premises: the pinned base; `verify-freeze` of MV-135 and of its production checkpoint there | ok, `732147ff…` and `fcdca6b2…` | `afcd71fdbd` |
| Premise: `score` keeps the role probabilities of the 15 models apart | true, by its code: public by fold and seed; private by seed, and the fold of a sentence names the model | none |
| Premise: no merged record has the error above this cut-off on public text | true; the nearest is OOD-01's figure in section 6 | none |
| Tests before the code (commit `f263e98e`, tests only) | 1 error at the import, as intended | `a54ab88d95` |
| Freeze, second freeze, `verify-freeze` | same bytes; ok | `787d41342f` |
| Full-size timing on invented arrays | section 8 | `033de2b297` |
| Deliberate faults, one at a time, in scratch copies, sockets blocked, dead gateway and key | 68 tried: 67 caught at once, the last after one more test | `68b2c49955`, `1a154a2373` |
| At the final head: tests, gates, full gate | in the pull request | there |

**The one that got through at first** left out the check that MV-135's own record stands on `origin/main`. A test was added and catches it. The other 67 were not run again: the module and the freeze did not change. The faults cover the refusals, each reading with its order and both bars, and the figures. An earlier start of this run is void, because the unchanged module failed in that set-up (lease `00ce2c016f`).

**What was opened:** `freeze` and `verify-freeze` hash bytes and parse only their own two files. Of MV-135's two folders only the `freeze.json` in each was read, by its own `verify-freeze` and as bytes. `ready` was not run on the real files, because it reads MV-134's labels.

## 10. Pins

- **Private `output/moves/mv138-r313/freeze.json`:** `4af512e08617918323940cd254039f19ba5f32386b63fd1e59b6c9b655a1d963`
- **Record `experiments/preregistration/d166_role_cutoff_public.json`:** `2ac3f7b83776293bba0c5e6ea9c9383f5e65337e1b21227eb4cfe1a7184597f9`
- **Code:** the 82 repository files that importing the module loads; a test compares the list with what Python really loads. Their hashes are in the record.
- **Other files:** the 24 of the production checkpoint's freeze with the same digests (section 9 of `docs/discovery/mv135-production-r313.md`), and three more:

```text
fcdca6b2220c893d442536f599e0f24cbcd15a850965e8a2ff117557f3eaa634  mv135_production/freeze.json
2e13dd78f957970620a7c37313ba8956124f8bd0bbfd6cac0cf60c47268f37d1  mv135_production/d159_mv135_production.json
b78976d6084585558837301b5eddb620ad590ee756802cba53a5bb190eb5f164  mv122/calibration.json
```
