# MV-135 step 1: the retraining on MV-134's labels, frozen before those labels exist

- **Status:** frozen, reviewed and merged (PR #1707). When it was written, no new label was read, nothing was fitted, no card and no language model was used, `$0.00`.
- **What it is:** everything step 2 needs to fit, score and read without a further choice. LLM-built and provisional: no expert and no operator judged a sentence, and it is no gate pass.
- **Step 2 can start since 2026-12-20.** `fit` refuses until MV-134's results record and a decision on how MV-136 ended are on `origin/main` (section 3). Both are there: the record (PR #1711), and D-165, which drops the mark, so there are `9` heads.
- **Row, rulings:** MV-135 with the rules the planner fixed on 2026-12-20; D-159, D-161, D-162, D-119, D-123, D-034. **Lane:** `R313/A630`, Claude Opus 5.5, base `72b0bf32d4756979daeb8972f98ddbaa375fcaae`.
- **Code:** `experiments/d159_mv135_retrain.py` (caller: its own command line; unwired by design, the production checkpoint's freeze reads its result). **Tests:** `tests/test_d159_mv135_retrain.py`.
- `test_half` was not opened. `fit`, `score` and `evaluate` compare document ids with its 29 documents before any text is read.

## 1. The question

Does MV-84's recipe, fitted again on MV-134's labels, take the new role labels up without harming the seven kept marks, and does it learn the new mark or marks?

- **N** is the new model: 15 fits (MV-84's five document folds, its three seeds).
- **O** is MV-84's stored predictions. It is not refitted.
- Both are read against the **new** labels on which both readers agree.

| Population | Sentences | Prediction |
| --- | --- | --- |
| (a) private | MV-84's `6,037`, in 24 documents, out of fold | mean of 3 seeds |
| (b) public | OOD-01's `3,360`, in 40 documents; they never train | mean of 15 models |

How many sentences have an agreed label was known only after MV-134: `4,165` private and `2,283` public ones have an agreed role (added 2026-12-20, after the freeze).

## 2. The rules

Differences are N minus O in Cohen's kappa. Intervals are 95 %, from 2,000 draws of whole documents (seed `135001`), N and O on the same draw. Figures are unrounded.

| Reading | Value | Rule, in this order |
| --- | --- | --- |
| Role | worse | the upper end is under 0 on (a) or on (b) |
| | better | the lower end is above 0 on (a) and above -0.02 on (b) |
| | no clear difference | otherwise |
| Seven kept marks | harmed | the upper end of any of the 14 differences is under -0.02 |
| | safe | every lower end is above -0.02 |
| | uncertain | otherwise |
| Each new head, on (a) | usable | kappa at least 0.60 and its lower end at least 0.50 |
| | weak | otherwise; (b) stands beside it |

**They lead to** a production checkpoint with its own calibration, in a freeze of its own. If the role is "worse" or a mark is "harmed", the planner decides and MV-122's checkpoint stays. A weak head is in the checkpoint but is not shown. No flag, gate or default changes.

**The run must be valid first,** or the command stops and writes nothing:

1. A stored MV-84 model read by this scorer gives another role label than OOD-01 stored on at most 0.5 % of the public sentences. Each `fit` checks this **before** its first training hour, and `score` again.
2. Every selected model reaches a training agreement of 0.60 on every head (MV-84's floor).
3. The 16 stored kappas of MV-84 and OOD-01 (role and seven marks on each population) are reproduced within `1e-9` against the **stored** labels, before anything is read against the new ones.
4. A missing, non-finite or reversed figure gives no reading. So does a head whose labels show only one class.

**My choices where the row is open:** the bootstrap seed; "worse" is read before "better", because both conditions can hold at once on (b); an agreed "other" counts as a class of the role, as in MV-84; a role that is not measured on either population stops the fit, because the role is read on both.

## 3. What `fit` waits for

`ready` shows all conditions and exits 1 while one is open. They are read from `origin/main` as last fetched.

**MV-134's tables.** `docs/discovery/mv134-relabel-results-r313.md` must hold one whole line for each file, in the form `sha256sum` writes: 64 hex digits, two spaces, the name. Nothing else may stand on the line; a code block is the natural place. For example, with `<sha256>` for the digits:

```text
<sha256>  table-discovery.jsonl
<sha256>  table-public.jsonl
```

If that record has another form, a docs-only change there is enough. Two different digests of one name are refused.

- **Not measured** is read from the tables: MV-134 writes no column for such a label. The role missing in either part: no fit. `states_own_conclusion` missing in the discovery table: its head is left out, and every record of the run says so under `not_measured`. Missing in the public table only: the head is trained and has no figure on (b).
- **Each table is compared with the stored one:** the same sentences in the same order, MV-84's folds and fields, the seven kept marks cell by cell, and the label rule for every new cell.

**How MV-136 ended.** `docs/decisions.md` must hold exactly one of `Mark-Added: states_a_limitation` and `Mark-Dropped: states_a_limitation`, once and alone on its line. Both, neither, twice, or a line with a space too many: refused. Quoting them inside a sentence does no harm. A line inside a fenced block counts as alone on its line. So a decision may carry it there, and an example in a fence would be read as the decision.

- **Dropped:** no head, and no label file is looked for.
- **Added:** `docs/discovery/mv136-limitation-mark-labels-r313.md` must hold the same form of line for `label-discovery.jsonl` and `label-public.jsonl`, in `output/moves/mv136-r313/`. Each row of them has `doc`, `section`, `sentence` and `marks` with the cell `states_a_limitation` (`A`, `B`, `soft`). The rows join by key, in any order, and must be exactly the sentences of the table.
- `not-measured` in the place of the digest is taken for the public file only. If the mark is added but could not be labelled on the private text, `fit` refuses: there is nothing to train on, and the planner decides.
- File names and row form are those of MV-136's merged freeze (PR #1706, section 6 of its record). That freeze names no tracked record for the digests: the record named above is this row's choice, so the packet of MV-136's step 3 must ask for it.

## 4. The recipe

**Unchanged from MV-84:** ModernBERT-large with its pinned files, `bf16`, `sdpa`, 2,048 tokens, no heading or paragraph marks, one shared encoder, learning rate `5e-5`, 24 epochs, warm-up `0.1`, one section an update, weight decay `0.01`, clipping at `1.0`, dropout `0.1`, the document folds, seeds `84001` to `84003`, replacements `84004` to `84006`, no top-up.

| | MV-136 ended "dropped" | "added" |
| --- | --- | --- |
| Heads | role, the seven kept marks, `states_own_conclusion` (9) | the same and `states_a_limitation` (10) |
| Loss weight of the role | 1 | 1 |
| Loss weight of each mark | 1/8 | 1/9 |

- **The seven kept marks:** `hedged`, `cites_source`, `quantified`, `evaluative`, `comparative_or_contrastive`, `causal_or_explanatory`, `signposting_or_metadiscourse`.
- **Positive weight:** none. `boosted` was the only mark with one (10), and it has no head.
- **Targets:** one label where the readers agree, split `0.5`/`0.5` where they differ, none where one is unsure or missing.
- **Stall and replacement:** at epoch 12 a head that still has 95 % of the loss of a constant guess is stalled, and the next replacement seed takes its place for that head. A fold with fewer than three usable seeds for a head is refused.
- **Public rows never train.** Four guards stop them, each tested alone: the trainer gets the discovery table only; a row marked `never`, of a public document, or not counting is refused; the trainer's own reader refuses the public table because it has no fold; and before the first fit the units must equal MV-84's token for token.

**Differences from MV-84 beside the labels.** They limit what the comparison can say:

1. The shared encoder learns another set of tasks: two marks have left, one or two have come.
2. With eight marks each one weighs 1/8 and not 1/9.
3. The positive weight of 10 is gone.
4. The same seed is not the same run: the heads are drawn before the dropout, so the start of the later heads and all dropout masks differ. The order of the sections is the same.

The training packages are those of MV-84: none was installed since its fits on 2026-12-16.

## 5. How it may be read, and its limits

- **"Better" says that the retraining took the new labels up,** not that the labels are right. O never saw the new wording.
- **"Uncertain" is neither harm nor its absence,** and it is the likely end for the marks (section 6).
- A difference cannot be put down to the labels alone (section 4).
- The intervals cover which documents were drawn, not which seeds were trained. In MV-126 one failed model passed the floor and carried a verdict. So the kappa of each seed and of each single model is written beside; it decides nothing.
- Both the labels and the reference are the same two local models agreeing. No person checked one.

**Beside, deciding nothing:** each role against the rest; the role on sentences whose agreed role changed, stayed or is new; arXiv and books apart; each seed and each of the 15 models alone.

## 6. What the design can detect

From published figures only: the intervals of MV-126, a difference from the same MV-84 predictions on the same sentences.

| Role | Half-width of the interval | Difference found with 80 % power |
| --- | ---: | ---: |
| (a) private | 0.0076 | 0.0109 |
| (b) public | 0.0231 | 0.0330 |

| Kept mark, half-width | (a) | (b), scaled |
| --- | ---: | ---: |
| `hedged` | 0.0146 | 0.0392 |
| `cites_source` | 0.0143 | 0.0135 |
| `quantified` | 0.0129 | 0.0277 |
| `evaluative` | 0.0101 | 0.0215 |
| `comparative_or_contrastive` | 0.0404 | 0.0385 |
| `causal_or_explanatory` | 0.0111 | 0.0235 |
| `signposting_or_metadiscourse` | 0.0216 | 0.0294 |

- **"Safe" is nearly out of reach.** It needs all 14 lower ends above -0.02. Even with no change at all, a half-width above 0.02 fails that, and 8 of the 14 are above it.
- **"Better" needs a lower end above -0.02 on (b),** where the half-width is about 0.023. If the public role does not change, even a clear gain on private text may read "no clear difference".
- It is a rough guide: MV-126 had a top-up, one failed seed and the old labels.

## 7. Step 2

**Run it from a worktree at this freeze's merged head, without a `.venv` of its own** (D-123 item 1), after the D-034 review, MV-134's audit and the end of MV-136. The folds are queued together, so that both cards can work.

```sh
set -euo pipefail
# 1. Conditions and freeze
git fetch -q origin main && /work/gpuqueue/bin/gq run -c cpu:1 -e 3m -n "embed-write MV-135 ready" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d159_mv135_retrain ready
/work/gpuqueue/bin/gq run -c cpu:1 -e 3m -n "embed-write MV-135 verify-freeze" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d159_mv135_retrain verify-freeze
# 2. Train, one lease for each fold
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:2 -e 85m -n "embed-write MV-135 fit fold 0" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO /work/embed-write-train/venv/bin/python -m experiments.d159_mv135_retrain fit --fold 0 & p0=$!
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:2 -e 85m -n "embed-write MV-135 fit fold 1" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO /work/embed-write-train/venv/bin/python -m experiments.d159_mv135_retrain fit --fold 1 & p1=$!
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:2 -e 85m -n "embed-write MV-135 fit fold 2" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO /work/embed-write-train/venv/bin/python -m experiments.d159_mv135_retrain fit --fold 2 & p2=$!
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:2 -e 85m -n "embed-write MV-135 fit fold 3" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO /work/embed-write-train/venv/bin/python -m experiments.d159_mv135_retrain fit --fold 3 & p3=$!
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:2 -e 85m -n "embed-write MV-135 fit fold 4" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO /work/embed-write-train/venv/bin/python -m experiments.d159_mv135_retrain fit --fold 4 & p4=$!
wait "$p0"; wait "$p1"; wait "$p2"; wait "$p3"; wait "$p4"
# 3. Predict the private held-out parts and the public sentences
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:2 -e 20m -n "embed-write MV-135 score" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO /work/embed-write-train/venv/bin/python -m experiments.d159_mv135_retrain score
# 4. Read
/work/gpuqueue/bin/gq run -c cpu:1 -e 5m -n "embed-write MV-135 evaluate" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d159_mv135_retrain evaluate
```

Then the results record and the D-023 audit.

- **Time of a fold:** MV-84 took 47 to 62 minutes for three fits. At MV-126's slowest rate for an update it would be 63 to 73. Checks add about 30 seconds. So `85m` is claimed. A replacement fit adds 16 to 25 minutes: use `gq revise`.
- **Together 4.6 to 5.5 card hours,** about half that on two cards. **The row's "about 13 hours, as MV-126 took" is wrong twice:** MV-126 took 9.98, and its top-up doubled the updates, which MV-135 does not have.
- **Card memory:** 7.8 GB at the peak in MV-84 and 7.9 in MV-126. Disk: 15 to 30 models of 1.6 GB.
- **`score`:** MV-126 took 10 minutes for 16 models. **`evaluate`:** 57 seconds and 247 MB at its peak, measured at full size with invented labels.
- **After a crash:** run the same `fit` again. Finished seeds are kept. **After a refusal:** write a blocked result; do not patch a frozen file.
- **If a record on `origin/main` changes between the folds,** `score` refuses: all folds must have the same labels.
- `verify-freeze` needs `--allow-step2` once a fold has begun. No llama-swap model is used, so nothing has to be unloaded.

## 8. Evidence

| Check | Result | Lease |
| --- | --- | --- |
| Premise: `verify-freeze` of MV-134 at the base | ok, record `7eb5d402…` | `14a37cc295` |
| Premises: MV-84's files against MV-126's pins; `6,037` in `24`; `3,360`; 15 models; weights 1:1 | all true | `95fd4cfeda` |
| The label rule against the stored agreed labels of OOD-01 | 0 of 3,360 roles and 0 of 23,520 mark cells differ | `f8631c5128` |
| Tests before the code (commit `d451b04e`) | 1 error at the import, as intended | id not kept |
| Dry run of step 2 at full size: stored tables and tokenizer, **invented** labels, fake engine, sockets blocked, scratch folder, removed after | five folds (two at a time), score and readings; units as MV-84; baseline reproduced | `2f4f85607b` |
| 125 deliberate faults, one at a time, sockets blocked, dead gateway | 124 caught; 1 survives and is harmless | `9e6af6826a`, `3fc8a0bfad`, `21b92b87b1` |
| Freeze, second freeze, `verify-freeze` | byte-identical; ok | `94bf8aa36a` |
| At the final head: tests, gates, full gate | in the pull request | there |

**Survivor.** The fault swaps two refusals at the start of a run: the run's own freeze record, and the list of locked documents. Both come before any label or text is read, and both still refuse, so only the order of two messages changes.

**First pass:** 17 of the 125 faults survived. Sixteen showed gaps in the tests, for example held-out models that answered alike for every fold, or a table in another order than the plan. Tests were added and all 16 are now caught. The 108 faults caught at first were not run again. Since the first pass the tests changed, and in the module only the time claimed for `evaluate` and the name of one field of the freeze record.

**What was opened:** the dry run and the premise checks read MV-84's and OOD-01's stored tables and predictions, whose figures are published. `freeze` itself only hashes bytes. Of MV-134's folder only the files of its freeze were read, by its own `verify-freeze`.

## 9. Pins

- **Private `output/moves/mv135-r313/freeze.json`:** `732147ff3847d3e52c49443611fc06f65ef64f031ac11af7651fed9b71b9e43f`
- **Record `experiments/preregistration/d159_mv135_retrain.json`:** `a0aed228dfd88959eb97ca84ad2b0412e8cb412120695cd8117daec860760f1c`
- **Code:** the 80 repository files that importing the module loads; a test compares the list with what Python really loads. Their hashes are in the record.
- **Other files, raw bytes:**

```text
b50c85d0c1b207072b69b0e0f165de5b975ec9f5a7c2ad03dad25b0a9195a20a  mv84/plan.json
27c0e3a97f0ab38743c525c48288234ffe20c02991283811de14f12e7bc73527  mv84/config.json
35f94c20f099e23cfb6bf443446c48984e61f4eee267f36c078a9b04724a8a48  mv84/report_compat.json
276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1  mv84/sections_compat.jsonl
cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566  mv84/table_compat.jsonl
4c32597c8e73f946a4712ad0cdf04e9057c67b3a8a9cd8a8fa6541f7360b8bb0  mv84/predictions.json
8e46967b07c0579a0cb784d96580d5031198f071f71908078f6e5619b3689fd8  mv84/predictions.npz
d6f15ca7243609b2fe78e782c1ecb14591ee3bcf2621d842b5339fbb870fbe45  mv84/results.json
3d8cd63a4bc0d6dafb48115538110ae53fe4ed2fb3210a4d02db6fbe87c0e0b1  mv84/fold-0/shared-s84001.safetensors
9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc  ood01/sections.jsonl
b409b3f51668bda6ec4c87b78c2e7340b0552ac69f665ad11dd993ccb42b494d  ood01/eval_plan.json
8b317300a988faae3ff899abfc65a5682c52afbc800bedbd636728339b40a0f9  ood01/table_compat.jsonl
f45b51d4e080273565a622da879e2a3749e47047bb699dc964001804c0257927  ood01/mv84_predictions.npz
6211f5785c8ed02ef97be050d1bdd73a3eb81d508cdf9dd7fa4bac90f8c39927  ood01/results.json
dcb842787fd07815689e31095e7984c8f64a74a64ef4621620661181f7bc2588  mv40/freeze.json
a6baae5f0973c22e0b95c72c83221c1b58390742d4a271b08ed08107cea32e7b  mv33/freeze.json
55dca68059e98f0debf8eb63ab355c451c65b1f5d90fdca4754113fdaadd2cca  modernbert_large/config.json
44510fec5d3a81a1877f225637b869495f18e55f6f23a09abb9be0acc030295f  modernbert_large/model.safetensors
ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049  modernbert_large/special_tokens_map.json
9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1  modernbert_large/tokenizer.json
3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2  modernbert_large/tokenizer_config.json
7eb5d402ecfe87c5762384932754fa9ca30c2d261e7016cb9d9675901b5a60b5  mv134_record/d159_relabel.json
```
