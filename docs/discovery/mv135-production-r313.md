# MV-135 step 3, part 1: the production checkpoint, frozen before any of MV-135's fits

- **Status:** frozen, reviewed and merged (PR #1715). When it was written, nothing was fitted, no label, prediction or figure of MV-134, MV-135 or MV-136 was opened, no card and no language model was used, `$0.00`.
- **What it is:** everything part 2 needs to train, calibrate and bundle one checkpoint without a further choice. LLM-built and provisional: no person judged a sentence, and it is no gate pass.
- **Part 2 cannot start yet.** It refuses until MV-135's results record is on `origin/main` and its reading leads to a checkpoint (section 2).
- **Row, rulings:** MV-135; D-119, D-123, D-152, D-159, D-161, D-162, D-034. **Lane:** `R313/A641`, Claude Opus 5.5, base `d919825c30b74e8617eb61c5242db0f6d52b4266`.
- **Code:** `experiments/d159_mv135_production.py` (caller: its own command line; unwired by design until the gate passes). **Tests:** `tests/test_d159_mv135_production.py`.

## 1. What part 2 does

| Step | What happens | Whose code |
| --- | --- | --- |
| `ready` | Shows each condition of section 2 as true or with its reason. Writes nothing. Exits 1 while one is open. | this row |
| `train` | One fit on all 24 discovery documents. | MV-135's recipe, labels, heads, weights and plan check; MV-122's training loop |
| `calibrate` | One temperature for each head, one role cutoff, one threshold for each mark. | MV-122's function, on MV-135's predictions |
| `export-bundle` | The bundle of MV-122 with a manifest that says more. | this row, MV-122's checks |
| `verify-bundle` | Parity with the trained model, a second load, time, memory, verdicts. | MV-122's function, with one more verdict |

No pinned file was changed. MV-122's module has its heads, seeds and source of predictions as settings at its top, so it runs here as a private copy with this row's settings. The repository does this elsewhere too. MV-122 itself keeps its own, and a test checks that.

## 2. When it may run

`train`, `calibrate`, `export-bundle` and `verify-bundle` each check all of this, in this order:

1. This freeze and MV-135's freeze hold, byte for byte.
2. No discovery document is among the 29 of `test_half` or those of MV-33. Only ids are compared, before any text is read.
3. Both records of the two freezes stand on `origin/main`, and so do the labels, as MV-135 reads them.
4. **`docs/discovery/mv135-retrain-results-r313.md` stands on `origin/main`** with one whole line for each of these files, in the form `sha256sum` writes. It is the form MV-135 asks of MV-134's tables, read by the same function:

```text
<sha256>  results.json
<sha256>  score/score.json
<sha256>  score/predictions.npz
```

5. The three files in MV-135's folder have these digests. `results.json` and `score.json` name the same freeze, the same predictions and the labels that `origin/main` names now.
6. The stored reading follows from the stored figures by MV-135's own rules.
7. **The reading leads to a checkpoint.** Role "worse" or marks "harmed": refused, the planner decides, and MV-122's checkpoint stays. "Uncertain" marks and a "weak" new head do not stop it.
8. If an earlier step of part 2 ran on other labels or another result (`basis.json`), the later step is refused.

The D-023 audit of MV-135's results and the review of this freeze cannot be read by the code. The planner sees to both before part 2 starts.

## 3. The planner's choices

1. **Training:** all 24 documents, MV-135's recipe through its own functions, one seed, at most two replacements by MV-122's rule. Public rows never train. No top-up, and the command line has no option for one.
2. **Heads:** 9 or 10, as MV-136 ended. Any other set is refused. `epistemic_certainty` is the fixed word list and has no head; the manifest says so and names the function. `scope_or_limitation` has none either.
3. **Calibration:** MV-122's method on the out-of-fold private predictions of MV-135's 15 models, never on MV-84's. The three seeds are pooled as single models, because the bundle serves one model. Reported figures are nested: each fold is scored with values fitted on the other four.
4. **When it may run:** section 2.
5. **A weak new head** is in the bundle with `shown: false`. `load_bundle` returns each head with its reading, the flag, its temperature and its threshold. It refuses a manifest in which a flag is missing or does not fit the reading.
6. **Verdicts:** MV-122's, and one for the role cutoff (section 4).

## 4. Verdicts

| Verdict | Good end | Rule |
| --- | --- | --- |
| Isolation | `isolated` | no overlap, 24 documents, 29 checked |
| Training | `trained_ok` | finite, no stalled head, training agreement at least 0.60 on every head |
| Calibration | `calibration_improves` | nested NLL falls for the role and rises for no mark; otherwise `calibration_neutral_or_mixed`, or `calibration_invalid` for a figure that is not finite |
| Role cutoff | `role_cutoff_set` | a number above 0 and at most 1; `role_cutoff_null`; otherwise `role_cutoff_invalid` |
| Serving | `serve_ready` | parity and second load within `1e-6`, p95 at most 100 ms a section, on an RTX 3090 |
| **Bundle** | `production_bundle_ready` | isolated, trained, serving, calibration not invalid **and the cutoff set** |

- **A null cutoff** means that no cutoff keeps the error among accepted sentences at 10 %, so every role would abstain. If all else holds, the bundle ends as `production_bundle_without_role_cutoff`. It is never "ready".
- Anything missing, not finite or of a wrong type gives `production_bundle_not_ready`.

## 5. My own choices

- **The seeds:** `135101`, then `135102` and `135103` as replacements. If all three stall or are not finite, `train` refuses.
- **The name of MV-135's results record** and the three files in it. The planner was told early, in the lane's `needs-from-step2.md`.
- **The reading is computed again** from the stored figures (rule 6 in section 2), so a wrong word in `results.json` cannot start a fit.
- **`basis.json`** keeps the steps on one set of labels and one result.
- **An invalid cutoff** is told apart from a null one. If something else fails too, the bundle reads "not ready" and not "without a role cutoff".
- **`verify-bundle` runs once:** it refuses if `results.json` exists. MV-122's could write over it.
- **The manifest** also holds the limits of section 7, the readings of MV-135 and the digests it rests on.

## 6. Part 2

**Run it from a worktree at this freeze's merged head, without a `.venv` of its own** (D-123 item 1), after the D-034 review of this freeze and the D-023 audit and merge of MV-135's results. The steps run one after another.

```sh
set -euo pipefail
# 1. Conditions and freeze
git fetch -q origin main && /work/gpuqueue/bin/gq run -c cpu:1 -e 3m -n "embed-write MV-135 production ready" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d159_mv135_production ready
/work/gpuqueue/bin/gq run -c cpu:1 -e 3m -n "embed-write MV-135 production verify-freeze" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d159_mv135_production verify-freeze
# 2. Train one checkpoint on all discovery documents
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:2 -e 35m -n "embed-write MV-135 production train" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO /work/embed-write-train/venv/bin/python -m experiments.d159_mv135_production train
# 3. Calibrate on MV-135's out-of-fold predictions
/work/gpuqueue/bin/gq run -c cpu:1 -e 5m -n "embed-write MV-135 production calibrate" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d159_mv135_production calibrate
# 4. Write the bundle, then check it
/work/gpuqueue/bin/gq run -c cpu:1 -e 5m -n "embed-write MV-135 production export-bundle" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d159_mv135_production export-bundle
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:2 -e 10m -n "embed-write MV-135 production verify-bundle" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO /work/embed-write-train/venv/bin/python -m experiments.d159_mv135_production verify-bundle
```

Then the results record and the D-023 audit. The results record lists the versions of Python, torch, transformers, tokenizers, numpy and safetensors, because no freeze pins them.

- **Time of `train`:** MV-122 took 1,341 seconds for the same documents and epochs on one RTX 3090, so `35m` with the checks before and after. A replacement seed adds about 23 minutes: use `gq revise`.
- **Card memory:** 7.8 GB at the peak in MV-122. **Disk:** about 3.2 GB, the checkpoint and its copy in the bundle.
- **After a crash of `train`:** run it again. If `checkpoint/` exists without `train_summary.json`, the run died while writing; remove that one folder first.
- **After a crash of `export-bundle`:** if `bundle/` exists without `bundle_manifest.json`, remove that one folder and run it again. A leftover `basis.json.part`, `calibration.json.part` or `results.json.part` is refused as an unexpected file: remove that one file and run the same command again.
- **After a refusal:** write a blocked result; do not patch a frozen file.
- `verify-freeze` needs `--allow-step2` once part 2 has begun. No llama-swap model is used, so nothing has to be unloaded.

## 7. What it cannot show

From MV-122's results record, and still true here:

- **The calibration is carried over** from fold models, each trained on about 80 % of the documents, to a model trained on all of them. Nothing in this run can test that.
- **One seed stands against means of three.** The kappas of MV-135 are those of means, on public text of 15 models. They overstate what this one checkpoint can be expected to reach.
- **No figure here estimates the quality on new text.** In MV-122 the training agreement was 1.0 on every head: the model had learnt its labels by heart. An evaluation on new text is MV-123, and it needs the operator.
- The cutoff aims at 10 % error among accepted roles, counted only on sentences where both readers agree (4,165 of the 6,037 private ones have an agreed role). On text that also holds the others the error may be higher. MV-122's nested figure was 10.14 %. No verdict tests it.
- `i9_violations` is a constant 0 in MV-122's training loop, not a measurement.

Also: the reference is two local readers agreeing, and no person checked a label. If `states_own_conclusion` reads "usable", that holds for sentences on which the two agree.

## 8. Evidence

| Check | Result | Lease |
| --- | --- | --- |
| Premise: the worktree is at the pinned base; `verify-freeze` of MV-135 there | ok, freeze `732147ff…` | `8c7229306e` |
| Premise: `score` of MV-135 keeps each of its 15 models apart | true, by its code: the private array has one place for each seed, and the fold of a sentence names the model | none |
| Premise: MV-122's calibration takes other predictions with its file unchanged | true: its source of predictions is one function at module level, set in the private copy | none |
| Tests before the code (commit `ecf3b042`) | 1 error at the import, as intended | id not kept |
| The real PyTorch path once, on CPU: a tiny random ModernBERT, invented text, sockets blocked, scratch folder | see below | `62a0bfbd23`, `4c1fa5ef69` |
| 80 deliberate faults, one at a time, sockets blocked, dead gateway and key | all caught at the end | `45ce87971e`, `0d6fe8db15` |
| Freeze, second freeze, `verify-freeze` | same bytes; ok | `6c4dc8f4cb` |
| At the final head: tests, gates, full gate | in the pull request | there |

**The real path.** With the frozen stall rule, `train` fitted all three seeds and then refused, because a random model of this size stays stalled on its marks. MV-122 saw the same. With that one rule off, all steps ran: one fit of 240 updates, calibration, bundle, two loads without the source model. Parity and second load differ by `0.0`, and the head made "weak" came back with `shown: false`. Its verdict is "not ready", as it must be for 10 invented documents on a CPU. The learning rate was raised for this run only. The card, the real weights and `bf16` are first used in part 2.

**The faults.** In the first valid pass 76 of 78 were caught. The two others showed gaps in the tests: `ready` without its check of the own freeze, and a positive weight left on a mark in the loss of a constant guess. Tests were added, with two more faults of the same kind, and all four are caught. The 76 were not run again: since then tests were only added, and the module did not change. An earlier pass (`e6c42e78e0`) is void, because the unchanged module failed in that set-up too.

**What was opened:** `freeze` and `verify-freeze` hash bytes and parse only their own two files. Of MV-135's folder only `freeze.json` was read, as bytes and by its own `verify-freeze`. `ready` was not run on the real files, because it reads MV-134's labels. The sha256 of MV-135's outputs do not exist yet.

## 9. Pins

- **Private `output/moves/mv135p-r313/freeze.json`:** `fcdca6b2220c893d442536f599e0f24cbcd15a850965e8a2ff117557f3eaa634`
- **Record `experiments/preregistration/d159_mv135_production.json`:** `2e13dd78f957970620a7c37313ba8956124f8bd0bbfd6cac0cf60c47268f37d1`
- **Code:** the 81 repository files that importing the module loads: MV-135's 80 and this module. A test compares the list with what Python really loads. Their hashes are in the record.
- **Other files:** the 22 of MV-135's freeze with the same digests (listed in section 9 of `docs/discovery/mv135-retrain-r313.md`), and the two files of that freeze:

```text
732147ff3847d3e52c49443611fc06f65ef64f031ac11af7651fed9b71b9e43f  mv135/freeze.json
a0aed228dfd88959eb97ca84ad2b0412e8cb412120695cd8117daec860760f1c  mv135/d159_mv135_retrain.json
```
