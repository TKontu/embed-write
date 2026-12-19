# MV-126 · Does the public top-up set make the role model better? Step 1 freeze and runbook

> **Standing (D-034, D-110, D-112, D-115, D-119):** LLM-built and provisional. No expert or operator judgment, not a gate pass, and it decides nothing for MV-33, MV-43, MV-44 or MV-46. **Nothing has been trained or scored yet.** The locked private `test_half` is not read.

- **Row and lane:** MV-126 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A584` (2026-12-19), Claude Code CLI, Claude Opus 5.5, pinned base `08df12340d8ef052b645f5d245bd8eed9fa8eda4`.
- **Files:** `experiments/d119_mv126_topup_effect.py` (caller: its command line; unwired by design, MV-126 Step 2 is the only user), `tests/test_d119_mv126_topup_effect.py`, `experiments/preregistration/d119_mv126_topup_effect.json`, this note, and the private `/work/embed-write/output/moves/mv126-r313/freeze.json`, the only file in that folder.

## What is compared

MV-84's recipe is trained again, on the same five document folds and with the same seeds (`84001` to `84003`, replacements `84004` to `84006`). The one change: OOD-05's `263` public sections with `639` role labels join the **training part of every fold**. MV-84's stored predictions are the baseline and are not refitted.

| Reading | Sentences | Prediction | Read by a verdict |
| --- | --- | --- | --- |
| (a) private | agreed roles among MV-84's `6,037` (`4,102` in its record), out of fold | 3-seed mean | yes |
| (b) public, **primary** | OOD-01 evaluation sentences with an agreed role, in sections without a top-up row | 15-model mean | yes |
| (c) all public | all `2,171` agreed OOD-01 evaluation sentences; **context-exposed** | 15-model mean | no |
| (d) marks | the seven passing marks on (a) and (b) | as (a) and (b) | yes, on an axis of its own |

(b) is also shown by STEM and prose, and (a) and (b) for each of the eight roles against the rest. No verdict reads those.

**Correction to the packet and the row (D-125 item 1):** "about `1,372`" counts *all* evaluation sentences outside top-up sections (`3,360` minus `1,988`). A role kappa needs sentences on which both readers agree. At OOD-01's overall share (`2,171` of `3,360`) that leaves about **`886`**. Step 2 counts the real number. It is expected to stay above the floor of `500`.

**The rule for (b):** drop every evaluation sentence whose document and section are a row of `topup_dataset.jsonl`. The run refuses if this drops nothing, or if a top-up section is missing from OOD-01's pool or differs from it in text. The documents themselves are still shared: (b) is free of top-up sections, not of top-up documents.

## How the top-up rows reach every training part

The trainer (`experiments/move_tagger_multi.py`) gives each row one fold number and trains fold N on the other folds. MV-122's reader numbers every top-up row `0`. In one shared plan those rows would be missing from fold 0's training part and stand in its held-out part.

So each fold gets its own plan, in its own folder, where the top-up rows carry the number of the next fold. They are then always trained on in the one fold that plan is used for. Before the first fit, `fit` checks that:

- the private units, their targets and the held-out part are MV-84's, token for token;
- every top-up unit is in the training part and none is evaluated;
- the top-up units carry all role labels and no mark target;
- the config differs from MV-84's in `top_up_in_train` only.

**The two readers' formats.** MV-122's reader returns eight mark columns (with `epistemic_certainty`, without `scope_or_limitation`); MV-84's schema has nine. The set holds no mark label, so the adapter refuses any mark answer and writes nine empty cells under MV-84's names. It also refuses a missing role and the class `other`. No pinned file changes.

**No mark loss.** A section without mark targets gives a mark loss of exactly `0`. The tests show on synthetic rows that the targets are empty. `fit` also runs the trainer's own loss function on such a section and refuses unless loss and gradient are `0`.

## Verdict rules

Margin `0.02`; intervals are 95 %, from `2,000` whole-document bootstrap draws (seed `126100`), both models read on the same draw.

**`topup_effect_verdict`**, in this order:

1. underpowered iff fewer than 500 agreed sentences remain in (b); it is read first.
2. topup_harms iff the upper bound of the 95% interval of the paired role difference is below 0 on (b), or below -0.02 on (a).
3. topup_helps_public_without_private_harm iff the lower bound is above 0 on (b) and above -0.02 on (a).
4. no_clear_difference otherwise.

**`topup_marks_verdict`**, separate:

1. marks_harmed iff the upper bound of any of the 14 differences (7 marks on (a) and on (b)) is below -0.02.
2. marks_safe iff the lower bound of all 14 is above -0.02.
3. marks_uncertain otherwise.

**Fail-closed:** `None`, `NaN`, `inf`, a boolean, text, a missing figure or a reversed interval stops `evaluate`. No verdict and no `results.json` is written. The listed values have no name for a broken run, and calling one `no_clear_difference` would record it as a finding.

**A run must first be valid:**

- every selected model reaches training agreement 0.6 on all 10 heads (MV-84 rule), else fit refuses.
- the stored MV-84 checkpoint scored again by this scorer gives another role label than OOD-01 stored on at most 0.5% of the public evaluation sentences, else score refuses.
- the baseline kappas reproduce the stored MV-84 and OOD-01 results within 1e-09, else evaluate refuses.
- every bootstrap draw gives a finite difference, else evaluate refuses.

The second check is an addition of this lane: (b) compares new predictions with stored ones, so it has to be shown that both scorers read alike. It loads one stored MV-84 model and fits nothing.

## What the design can detect

Estimated from published figures only: the width of two paired role intervals in MV-84's record, scaled to `886` sentences.

| Source of the spread | Expected standard error | Observed gain needed for a verdict | Detectable at 80 % power |
| --- | ---: | ---: | ---: |
| MV-84 against MV-76, 24 documents, `2,408` sentences | `0.0128` | `0.0251` | `0.0358` |
| MV-84 against MV-76 zero-shot, 9 documents, `1,694` sentences | `0.0187` | `0.0366` | `0.0523` |

**So (b) can be expected to detect a role gain of about `0.04` to `0.05` kappa, not a smaller one.** For scale, going from three to five batches of private data gained `0.0225`. A real gain of that size would probably read `no_clear_difference`, which must then not be told as "the top-up does nothing". Both references are private documents and 3-seed means, so this is a rough guide. Marks with few positives may well read `marks_uncertain`.

## What is not controlled

- **More updates.** The epochs stay at `24`, and the `263` added sections bring at least one update each per epoch, against about `280` private units in a training part. The number of updates therefore nearly doubles.
- **Another reader.** The top-up labels are one cloud model agreeing with itself; the private and public reference labels are two local models agreeing.
- **Weight of a label.** The role loss is a mean over the labelled sentences of a section. A top-up section has `2.4` labels on average, so one top-up label weighs more than one private label, and close to half of the role updates come from top-up sections.
- **Shared documents.** Up to `39` of OOD-01's `40` documents are also in the top-up set.
- **Marks.** A top-up section gives mark heads no loss, but the shared encoder moves.
- **Seeds.** The intervals cover which documents were drawn, not which seeds were trained.

**A control for the number of updates, proposed and not run:** a secondary arm `topup_equal_updates` on fold 0 only, with the top-up and with the epochs cut so that the updates match MV-84's fold 0 (`24` times private units, divided by all units, rounded). It costs three more fits and needs its own freeze. It is worth running only if the verdict is `topup_helps_public_without_private_harm` or `topup_harms`.

## Isolation

`fit`, `score` and `evaluate` check the freeze first, then compare document ids with the `29` locked `test_half` documents (MV-40's freeze) and with MV-33's, before any sentence text is opened. The first fit needs `0` overlap for the private documents and for the top-up documents. A top-up label on an OOD-01 evaluation sentence is refused.

## Step 1 blindness

`freeze` and `verify-freeze` hash raw bytes through `realpath`. Fits `0`, GPU runs `0`, model loads `0`, LLM calls `0`, `np.load` calls `0`, upstream files parsed `0`, spend `$0.00`. A test replaces every upstream file with unparseable bytes and makes `np.load`, plan building and each reader fail. The sizes quoted here come from published records and from file sizes.

## Evidence

| Check | Lease | Outcome |
| --- | --- | --- |
| Packet SHA-256 | none | `415e03600f5d3aba8056b7a8d45aa2be91ce99540904b9536b05203c25267322` |
| Premise hashes, `58` files | `a8dbd45e43` | OOD-05's two files as the packet states; all `32` MV-84 files as OOD-01's record pins them; the rest equal their published values |
| Failing tests first (`6b34c4b4`) | `ffc1fa214b` | `1` test run, `1` error: the module did not exist |
| Trainer's loss function, CPU, synthetic tensors | `0f9b5ec895` | loss `0.0`, gradient `0.0` without a mark label; control with one mark label: `0.4572` and `0.3669` |
| `freeze`, then `verify-freeze` | `943da82f40` | `ok = true`, `files = ["freeze.json"]`, `74` code files, `23` upstream files |

Test counts and the full gate at the final head are in the pull request.

## Pins

- **Private `freeze.json`:** `4a6cc43ceaabfa8e3bbf8e208d2191088be4c0eb4a5747d3ee7da8587d0771fd`
- **Record `experiments/preregistration/d119_mv126_topup_effect.json`:** `f3c0c7c53844f13c0914231d4b41c9d2e02c03a4af7ea8d6c6db44ff49c540be`
- **Code:** all `74` repository files that importing the module loads, computed from the import statements. A test compares the list with what Python really loads. The main ones:
  - `experiments/d119_mv126_topup_effect.py`: `0c65ed47a0fad9756d7a95b8811d655d584d24d3e23da6e38550054690ae9fb0`
  - `experiments/d119_mv122_production_checkpoint.py`: `73bbf9193e6c98fc33955fd7655b5f874762106a77327ae9c8e4c74a8d74891a`
  - `experiments/d116_public_ood_eval.py`: `7e2e895a4bd49dd0be629414bd2b2874be389b2e765fb7a942e8db7f91406ae2`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
  - `experiments/move_tagger_serve.py`: `8ae7acc228761eedfb4f0cbd088e8ff3d4994c605544d55cd2515a4e75dde994`
  - `experiments/moves_inventory.py`: `87613248b7e01d0d88870d045ae9f2c9b4668cc944b9beb987f20ebe3db23487`
- **Upstream, raw bytes** (published in the records of MV-84, MV-122, OOD-01 and OOD-05):
  - `mv84/plan.json`: `b50c85d0c1b207072b69b0e0f165de5b975ec9f5a7c2ad03dad25b0a9195a20a`
  - `mv84/config.json`: `27c0e3a97f0ab38743c525c48288234ffe20c02991283811de14f12e7bc73527`
  - `mv84/report_compat.json`: `35f94c20f099e23cfb6bf443446c48984e61f4eee267f36c078a9b04724a8a48`
  - `mv84/sections_compat.jsonl`: `276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1`
  - `mv84/table_compat.jsonl`: `cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566`
  - `mv84/predictions.json`: `4c32597c8e73f946a4712ad0cdf04e9057c67b3a8a9cd8a8fa6541f7360b8bb0`
  - `mv84/predictions.npz`: `8e46967b07c0579a0cb784d96580d5031198f071f71908078f6e5619b3689fd8`
  - `mv84/results.json`: `d6f15ca7243609b2fe78e782c1ecb14591ee3bcf2621d842b5339fbb870fbe45`
  - `mv84/fold-0/shared-s84001.safetensors`: `3d8cd63a4bc0d6dafb48115538110ae53fe4ed2fb3210a4d02db6fbe87c0e0b1`
  - `ood05/results.json`: `df54c69eb939140a176a4de923fbf1fb50a4eaca2ad0c50bb3f1768447305108`
  - `ood05/topup_dataset.jsonl`: `eb3e5ee461fb80023de7ca693298d39d427f4a6baba34477224e76a413e9ac2c`
  - `ood01/sections.jsonl`: `9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc`
  - `ood01/eval_plan.json`: `b409b3f51668bda6ec4c87b78c2e7340b0552ac69f665ad11dd993ccb42b494d`
  - `ood01/table_compat.jsonl`: `8b317300a988faae3ff899abfc65a5682c52afbc800bedbd636728339b40a0f9`
  - `ood01/mv84_predictions.npz`: `f45b51d4e080273565a622da879e2a3749e47047bb699dc964001804c0257927`
  - `ood01/results.json`: `6211f5785c8ed02ef97be050d1bdd73a3eb81d508cdf9dd7fa4bac90f8c39927`
  - `mv40/freeze.json`: `dcb842787fd07815689e31095e7984c8f64a74a64ef4621620661181f7bc2588`
  - `mv33/freeze.json`: `a6baae5f0973c22e0b95c72c83221c1b58390742d4a271b08ed08107cea32e7b`
  - `modernbert_large/config.json`: `55dca68059e98f0debf8eb63ab355c451c65b1f5d90fdca4754113fdaadd2cca`
  - `modernbert_large/model.safetensors`: `44510fec5d3a81a1877f225637b869495f18e55f6f23a09abb9be0acc030295f`
  - `modernbert_large/special_tokens_map.json`: `ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049`
  - `modernbert_large/tokenizer.json`: `9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1`
  - `modernbert_large/tokenizer_config.json`: `3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2`

**Likeliest to change on `main` (D-123 item 1),** by commits in the last 14 days: `service/review_placement.py` (`14`), `experiments/moves_zones.py` (`12`), `experiments/candidate_test.py`, `service/review_moves_gold.py` and `experiments/zone_probe.py` (`6` each). They are pinned only because older modules import them. If one changes before Step 2, run from a worktree at this freeze's audited head.

## Step 2 commands

Only after this freeze passes its D-034 audit and merges. The five folds are queued together, so that two can run on the two 3090s at once.

```sh
set -euo pipefail
# 1. Check the freeze
/work/gpuqueue/bin/gq run -c cpu:2 -e 3m -n "embed-write MV-126 Step 2 verify-freeze" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d119_mv126_topup_effect verify-freeze --out /work/embed-write/output/moves/mv126-r313 --record experiments/preregistration/d119_mv126_topup_effect.json
# 2. Train, one lease for each fold
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:4 -e 160m -n "embed-write MV-126 Step 2 fit fold 0" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO /work/embed-write-train/venv/bin/python -m experiments.d119_mv126_topup_effect fit --fold 0 --out /work/embed-write/output/moves/mv126-r313 --record experiments/preregistration/d119_mv126_topup_effect.json & p0=$!
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:4 -e 160m -n "embed-write MV-126 Step 2 fit fold 1" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO /work/embed-write-train/venv/bin/python -m experiments.d119_mv126_topup_effect fit --fold 1 --out /work/embed-write/output/moves/mv126-r313 --record experiments/preregistration/d119_mv126_topup_effect.json & p1=$!
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:4 -e 160m -n "embed-write MV-126 Step 2 fit fold 2" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO /work/embed-write-train/venv/bin/python -m experiments.d119_mv126_topup_effect fit --fold 2 --out /work/embed-write/output/moves/mv126-r313 --record experiments/preregistration/d119_mv126_topup_effect.json & p2=$!
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:4 -e 160m -n "embed-write MV-126 Step 2 fit fold 3" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO /work/embed-write-train/venv/bin/python -m experiments.d119_mv126_topup_effect fit --fold 3 --out /work/embed-write/output/moves/mv126-r313 --record experiments/preregistration/d119_mv126_topup_effect.json & p3=$!
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:4 -e 160m -n "embed-write MV-126 Step 2 fit fold 4" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO /work/embed-write-train/venv/bin/python -m experiments.d119_mv126_topup_effect fit --fold 4 --out /work/embed-write/output/moves/mv126-r313 --record experiments/preregistration/d119_mv126_topup_effect.json & p4=$!
wait "$p0"; wait "$p1"; wait "$p2"; wait "$p3"; wait "$p4"
# 3. Predict the private held-out parts and the public sentences
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:4 -e 20m -n "embed-write MV-126 Step 2 score" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO /work/embed-write-train/venv/bin/python -m experiments.d119_mv126_topup_effect score --out /work/embed-write/output/moves/mv126-r313 --record experiments/preregistration/d119_mv126_topup_effect.json
# 4. Read the comparison
/work/gpuqueue/bin/gq run -c cpu:4 -e 15m -n "embed-write MV-126 Step 2 evaluate" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d119_mv126_topup_effect evaluate --out /work/embed-write/output/moves/mv126-r313 --record experiments/preregistration/d119_mv126_topup_effect.json
```

Then the results record and the D-023 clean-room audit.

- **After a crash:** run the same `fit` command again. Finished seeds are kept, the interrupted one starts over, and no other fold is touched. A finished fold is refused.
- **After a refusal:** write a blocked result. Do not patch a frozen file.
- **One risk before the first fit:** a top-up paragraph of more than `2,048` tokens would make the trainer refuse. Step 1 may not parse the set, so this is unchecked. It would show in the first minutes of every fold, before any training.
- **`verify-freeze` after Step 2 has begun** needs `--allow-step2`.

**Time.** MV-84's folds took `47` to `62` minutes for three fits each (leases `a04a1e6342` and `8894979c3f`, `16,722` s for `15` fits). The top-up adds about `17` minutes per fit if time follows the number of updates (MV-122: `1,341` s for `353` units), and about `30` if it follows the amount of text (file sizes). That gives **`97` to `153` minutes per fold**, so `160m` is claimed. Together it is `9` to `12` card hours, about half that on two cards. Each replacement fit adds `32` to `51` minutes: revise the lease with `gq revise` when one starts.

**Bounds.** One section of at most `2,048` tokens per update, one model in memory, about `7.8` GB of card memory as in MV-84. The fits write `15` to `30` model files of `1.6` GB. No llama-swap model is used, so there is nothing to unload.
