# MV-125 · FactCG in its published input format, re-score of MV-115 and MV-121: Step 1 freeze (D-034)

> **Disclaimer (D-023, D-034, D-069, D-081, D-102, D-112, D-118, D-123, D-124):** LLM-built and provisional. This freezes a re-score of two audited negatives (MV-115, `G-07.2` support retrieval; MV-121, `G-05` placement) in which only the FactCG features change. It is not a `G-05` or `G-07` pass, carries no expert judgment, leaves private `test_half` untouched and decides nothing for MV-33, MV-43, MV-44 or MV-46. Step 1 made `0` LLM calls, `0` GPU runs, `0` model weight loads, `0` real-data reads, `0` `np.load` calls and parsed `0` upstream JSON, JSONL or NPZ files; `$0.00` USD.

- **Row and lane:** MV-125 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A572` (2026-12-19), second session, under the planner's ruling D-124 (supervised round 257). The first session stopped on the packet's stop rule (two public templates) and wrote no code.
- **Module:** `experiments/d112_mv125_factcg_published_format_rescore.py` with the commands `freeze`, `verify-freeze`, `score`, `evaluate`. Caller: its command line; unwired by design (D-112). MV-125 Step 2 is its only caller.
- **Tests:** `tests/test_d112_mv125_factcg_published_format_rescore.py`, `29` tests, `0` failed, `0` skipped, on `/work/embed-write/.venv/bin/python` (no `transformers`, no `torch` needed: stubs). Tests first: commit `323e0c7e` holds the test file alone, `29` of `29` end in `ModuleNotFoundError` (lease `14ccfd5f31`).
- **Record:** `experiments/preregistration/d112_mv125_factcg_published_format_rescore.json` (`status = frozen`). No corpus text, no document, section or item identifier.
- **Private freeze folder:** `/work/embed-write/output/moves/mv125-r313/` holds one file, `freeze.json`.
- **Freeze evidence:** `freeze` and `verify-freeze` from commit `605841e2` (the tree the freeze pins, D-123 item 1) under lease `4ca9a2c735` (`cpu:2`, thread cap `2`): both exit `0`, `ok = true`, `files = ["freeze.json"]`.

## Premises checked before any code

| Premise | Reading |
| --- | --- |
| Worktree at the pinned base, clean | `fa67e4e78af3974290b7607c78c420dfb2c8d5ed`, `0` changed tracked files (both sessions) |
| Tests of MV-121 and MV-115 pass at the base | `14` tests OK (lease `fec6e97548`, `cpu:2`, first session) |
| Model snapshot exists | one snapshot, `0430e3509dbd28d2dff7a117c0eae25359ff3e80` |
| Upstream output folders exist | `mv115-r313/` and `mv121-r313/`, `5` files each; listed and hashed as raw bytes, not parsed |
| Public source reachable | one `git clone` and one HTTPS GET in the first session; nothing uploaded. This session verified the pins and did not clone again |

The rows' own code pins also hold at this base: the code hashes MV-115's and MV-121's modules compute for themselves equal those in their tracked records, so their `evaluate()` accepts this tree. (Read from the two tracked preregistration records, not from a private file.)

## The published input format

**Source.** The model card (`https://huggingface.co/yaxili96/FactCG-DeBERTa-v3-Large`, repository commit `0430e3509dbd28d2dff7a117c0eae25359ff3e80`) gives the loading code and a link to the authors' repository and no input format. The format is in `https://github.com/derenlei/FactCG` at commit `41f185413312ed9b3904ec03963fe899693498e0`. A private copy of the `10` files relied on and of `pins.json` lies under `/work/embed-write/output/public-src/factcg/`; the record pins each by URL, commit and SHA-256 (`upstream_sha256.factcg_public_source`, `11` files).

**The ambiguity and the ruling.** The repository builds the instruction prompt in two places, and they differ in one character: the training data loader writes the second option line without a space after the dash, the inference code with one. With the local tokenizer the two prompts differ in one input id (tokenizer files only, no weights, one synthetic pair; lease `52de1cd41f`, `cpu:2`, `transformers 5.27.1` of `/work/embed-write-train/venv`). D-124 rules: **the published format is the call the authors' own scorer makes.**

| Element | Pinned value |
| --- | --- |
| Primary arm | inference template (`factcg/utils.py`, used by `Inferencer.tokenize` in `factcg/inference.py`); second option line `- No`. The summary axis is read from this arm |
| Sensitivity arm | training template (`factcg/dataloader.py`, `AlignmentDataset.encode`); second option line `-No`. Same call otherwise |
| Template | the document; a blank line; a question that asks whether, based on the paragraph above, the claim (in double quotes) can be concluded; a blank line; an `OPTIONS:` list with a yes line and a no line; an answer stub that ends in a space |
| Which text goes where | `text_a` = document or premise, first; `text_b` = claim or hypothesis, inside the double quotes |
| Tokenizer call | **one sequence** (the whole prompt), not a pair; `truncation = "only_first"`; `max_length = 2048`; truncation side right (the tokenizer default); `padding = "longest"`; the pad token is set to the tokenizer's end-of-sequence token before the call, as the inference code does; the model receives every tensor the tokenizer returns |
| Label index | `1` = grounded, `0` = ungrounded (training: cross-entropy on the binary label over `2` logits; inference: softmax, column `1`) |
| Score | `z1 - z0` (`logits[:, 1] - logits[:, 0]`), the log-odds of the grounded class; the gauge-invariant form of MV-121's repaired freeze |
| Template hashes | SHA-256 of the prompt built on the placeholders `{text_a}` and `{text_b}`: inference `e153b26f5893ca0c2b4eaede9529fc653ff0b3d98fe4d87a8ab6eee2b7116489`, training `fc8031fc3feb44d6e760dfc9b82f4673f727cd59ccbff872a51b33e105b8b4c3`; equal to the hashes in the private `pins.json` |

The module builds the prompt in one pure function, `build_prompt(text_a, text_b, template)`. The tests pin its output by hash for both templates on a synthetic pair and check that the two prompts differ in exactly one character. `freeze` and `verify-freeze` refuse if the function no longer gives the pinned template hashes.

**A third call** stays in the run for comparison: the plain-pair call of MV-115 and MV-121 (`tokenizer(premises, hypotheses, padding=True, truncation=True, max_length=512)`, the model gets `input_ids` and `attention_mask`). It is used in the control check and in the replay guard below, and never for a verdict.

**No chunking, no new dependency.** The authors' top-level scorer first splits a document with `nltk` into chunks of at most `550` word tokens and takes the maximum over chunks. `nltk` is installed in neither interpreter, and the premise here is the unit MV-115 and MV-121 already score. `score` therefore checks, fail-closed and before any forward pass on real data, that every premise is one chunk (see the unit checks).

## Units, stated from code (no data read)

| Row | Premise (`text_a`) | Hypothesis (`text_b`) | Directions | Scoring unit | Batch |
| --- | --- | --- | ---: | --- | ---: |
| MV-115 | one candidate sentence of the query's Stage-1 top-40 pool | the query text: the sentences of the claim paragraph that remain after the evidence sentences are taken out, joined by one space (MV-104 code) | 1 | one query; its pool (at most `40` pairs) is one batch | 40 |
| MV-121 | one sentence: the target sentence, or another sentence of its section | the other of the two | 2 | one funnel candidate; the pairs of its one section | 32 |

**Unit checks in `score`** (after the control check, before any forward pass on real data; a failure refuses the run and writes no score):

1. `0` prompts of either template exceed `512` tokens, counted with the tokenizer, special tokens included, without truncation. So nothing is truncated, and the authors' `2048` against the `512` of MV-115 and MV-121 makes no difference.
2. Every premise has at most `550` whitespace-separated tokens (one chunk).

The token counts of the plain-pair call are reported only (the audited call truncated at `512`).

**GPU memory bound.** One batch is on the GPU at a time: at most `40` prompts of at most `512` tokens, plus the logits of the unit in progress. Never more than one section's pairs.

## Control check (fixed now, with 0 model weight loads)

- **Pairs:** `8` synthetic premises and `8` synthetic hypotheses written in the module (no corpus text). Entailed: (premise `i`, hypothesis `i`). Unrelated: (premise `i`, hypothesis `(i + 3) mod 8`). Identical: (premise `i`, premise `i`). `24` pairs.
- **Statistic:** the median score of each class; separation = median(entailed) − median(unrelated); order fraction = the share of the `64` (entailed, unrelated) score pairs in which the entailed score is higher.
- **Rule (`mv125_control_verdict`):** `control_passed_primary_call` when all `24` scores of the primary call are finite numbers, separation `>= 2.0`, median(entailed) `> 0.0`, median(unrelated) `< 0.0` and order fraction `>= 0.9`. Otherwise `control_stopped_run`: `score` writes `control_check.json` and `score_summary.json`, opens no real data and scores nothing; `evaluate` records the outcome and re-reads no axis.
- **Three calls shown:** plain pair, inference template, training template. The margin rule governs the primary call only; the other two are reported with the same statistics.
- **Identical pairs:** reported for each call and not part of the stop rule: `identical_reads_grounded` when median(identical) `> 0.0` and median(identical) − median(unrelated) `>= 2.0`, else `identical_reads_not_grounded`.
- **Order:** the check runs on the GPU before `score` opens any real data.

The margin `2.0` is a difference of log-odds; it was fixed without any score of any control pair. No control pair was tokenized or scored before the freeze.

## What is reused, and how

- **Evaluators:** `evaluate()` of `experiments/d112_g07_zeroshot_nli_support_rescue.py` (MV-115) and of `experiments/d112_g05_nli_relocation_placement_rescue.py` (MV-121) are **called, not re-implemented**. Rows, folds, arms, bars and verdict rules are theirs, unchanged.
- **Mechanism:** for each row and each of `audited_inputs`, `inference_template`, `training_template`, a work folder under `replay/` gets a byte copy of the row's `freeze.json` and of its stored score file. For the two templates only the FactCG arrays of that file and the FactCG latency block are replaced. The row's own `evaluate()` then runs on the work folder with the row's own pinned inputs.
- **Only FactCG changes:** MV-115: `factcg_grounded_logit` and `factcg_grounded_prob`. MV-121: the `6` FactCG features (`curr_factcg_max`, `curr_factcg_mean`, `alt_factcg_max`, `alt_factcg_mean` and the two `alt_minus_curr` margins), computed from the new scores by the row's own `aggregate_relocation_features`.
- **DeBERTa-NLI features are stored in both rows** (`mv115-r313/zeroshot_scores.npz`; `mv121-r313/nli_relocation_scores.npz`, `17` features and `nli_best_alt_para_idx`). They are taken from there. Nothing is re-scored with DeBERTa-NLI and that model is not loaded in Step 2.
- **Parity lock:** the `audited_inputs` replay must reproduce every leaf of the row's audited `results.json`: numbers within `1e-12`, everything else equal. The stored verdicts must equal the audited verdicts this record names. A gap refuses the run.
- **Replay guard:** `score` also runs the plain-pair call on the real pairs with this module's loops and compares the result with the stored FactCG scores of the audited runs: median absolute difference `<= 0.1`, and Pearson `>= 0.99` for MV-115's per-pair score and MV-121's four level features. This guards the pair order of the new loops; a failure refuses the run before any output is written.
- **Integrity checks in `evaluate`:** MV-115's arm `deberta_nli_zeroshot_top40` has `0` changed rows in every comparison; MV-121's baseline arm scores are identical in every replay.

## Verdicts (exhaustive; fail-closed on `None`, `NaN`, `inf`, `bool`)

Audited values this freeze names (rows MV-115 and MV-121 of `docs/todo-09-corpus.md`):

| Row | Axis | Audited value |
| --- | --- | --- |
| MV-115 | `g07_2_nli_rescue_bar_verdict` | `no_gain_over_mv110` |
| MV-115 | `g07_2_fast_nli_vs_slow_llm_verdict` | `slow_llm_beats_fast_nli_significantly` |
| MV-115 | `g07_2_b2_slice_nli_verdict` | `b2_slice_below_g07_2_bar` |
| MV-115 | `nli_latency_viability_verdict` | `under_250ms_per_query` |
| MV-121 | `mv121_placement_g05_rescue_verdict` | `no_gain_over_mv108_and_mv111` |
| MV-121 | `mv121_fast_nli_vs_stage1_verdict` | `fast_nli_neutral_or_worse` |
| MV-121 | `mv121_target_para_hit_verdict` | `nli_target_para_hit_below_80pct` |
| MV-121 | `nli_relocation_latency_viability_verdict` | `under_250ms_per_candidate` |

1. **`mv125_control_verdict`:** as above.
2. **`row_axes_reread`:** the `8` axes, each computed by the row's own `evaluate()` and shown beside its audited value, for the inference template and for the training template. The rules are the two rows' own, quoted in the record under `upstream_verdict_rules`.
3. **`mv125_template_agreement_verdict`:** `templates_agree_on_every_axis` when all `8` axes have the same value under both templates; `templates_differ_on_an_axis` otherwise (the axes are listed); `not_evaluated_control_stopped_run` when the control stopped the run.
4. **`mv125_factcg_negatives_summary_verdict`** (read from the primary arm, on the `6` non-latency axes): `control_stopped_run`; else `factcg_negatives_hold_in_published_format` when all `6` equal their audited values; else `factcg_negatives_change_in_published_format` (the changed axes are listed).
5. **Paired differences**, on the same rows, with 95 % intervals from a whole-document cluster bootstrap of `2,000` draws, for three comparisons (inference − audited, training − audited, inference − training):
   - MV-115: mean per-query difference of `recall_at_5`, `hit_at_5`, `mrr` and `ndcg_at_5` for each of the `5` primary arms on `all_eligible` and `mv94_b2_74_slice`; `seed = 125100 + 1000 * comparison + 100 * slice + 10 * arm + metric`.
   - MV-121: `delta_pr_auc` and `delta_recall_at_1ff` for each of the `4` primary arms on the `5,208`-item denominator; `seed = 125100 + 5000 + 1000 * comparison + arm`.
   - Each difference carries a direction: `ci_above_zero`, `ci_below_zero`, `ci_includes_zero`, or `not_evaluable` when a bound is missing, not finite or a bool.
   - The rows' own seeds are unchanged (MV-115 `115100` and `116100`, MV-121 `121100`).

A re-read axis whose value is not one of the row's own verdict names, a failed parity lock, a failed unit check or a failed replay guard refuses the run instead of giving a verdict.

## Latency

The D-034 audit of MV-121 Step 1 found that a benchmark over the first `50` candidates overstates the median. Here **every unit is timed** (every query of MV-115, every candidate of MV-121), for each of the three calls, after `5` warm-up units, with `torch.cuda.synchronize()`. The timing scope is the forward passes of one unit with the host-to-device copy, after pre-tokenization. Reported for each row and call: `median_ms`, `p95_ms`, `mean_ms`, `pct_under_250ms`, `ms_per_pair_total`, `ms_per_pair_median_of_units`, `median_pairs_per_unit`, `peak_vram_mb`. Each row's own latency axis is re-read with the FactCG block replaced by this run's median over all units; the DeBERTa-NLI figure stays the audited one. The latency axes are shown and do not enter the summary axis.

## Check on MV-116 (report only)

`experiments/d112_g07_zeroshot_nli_ablation_rescue.py` (lines 1031–1038) calls the FactCG tokenizer as `tokenizer(premises, hypotheses, padding=True, truncation=True, max_length=MAX_LENGTH)`: the same plain-pair form as MV-115 (lines 770–777 of its module) and MV-121 (lines 823–830). No `experiments/*.py` held the instruction template before this lane. MV-116's FactCG figures therefore carry the same caveat. No re-score of MV-116 is frozen here.

## Code pins and D-123

- The freeze pins `22` code files, named in the record under `code_files_pinned`: this module and the files the two rows' modules pin for themselves (`17` for MV-115, `12` for MV-121, overlapping). The run imports every one of them.
- `verify-freeze` (also run at the start of `score` and `evaluate`) refuses a changed code file, a changed upstream hash, an unknown file in the folder, a changed record, and any static field of the freeze that no longer follows from the code (format, units, control, reuse, seeds, verdict rules, Step 2 commands).
- `83` upstream files are pinned by SHA-256 of their raw bytes through `os.path.realpath`: MV-115's own `36` inputs, MV-121's own `23`, the `5` output files of each row, `11` public-source files and `3` further files of the model snapshot.
- **D-123 item 1:** if a pinned code file has changed on `main` by the time Step 2 runs, Step 2 runs from a worktree at the audited head of this PR, and the results record names that tree. The two rows' `evaluate()` check their own code pins too, so they refuse elsewhere.
- **D-123 item 2:** each `-c` carries one claim. The claim strings `cpu:2`, `gpu.3090:1` and `cpu:4` were checked against `CLAIM_RE` of `/work/gpuqueue/gpuqueue/core.py`; a test reads the live pattern and checks every claim of every frozen command, and runs `bash -n` on each.

## Step 2 (not this lane; only after the D-034 audit of this PR and its merge)

Interpreters: `score` needs `transformers` and `torch` and runs on `/work/embed-write-train/venv/bin/python`, as MV-121 Step 2 did; `verify-freeze` and `evaluate` run on `/work/embed-write/.venv/bin/python`. `0` LLM calls, `0` fine-tuning, `$0.00` USD. `score` runs once: it refuses when `score_summary.json` exists.

Estimates. `verify-freeze`: under one minute (Step 1 took `13` s for `freeze` and `verify-freeze` together); lease estimate `4m`. `score`: about `15` to `25` minutes (MV-121's score took about `8` minutes for `57,348` pairs through two models; here three calls over those pairs and over MV-115's pools, with prompts a few dozen tokens longer (an estimate, not measured), every unit timed); lease estimate `35m`. `evaluate`: about `5` to `10` minutes (six replays of the rows' evaluators, which took about `1` minute for MV-115 and `15` s for MV-121, and the paired bootstraps); lease estimate `15m`.

```sh
# 1. Freeze check (CPU; raw-byte hashes only)
/work/gpuqueue/bin/gq run -c cpu:2 -e 4m -n "embed-write MV-125 verify-freeze (thread cap 2)" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv125_factcg_published_format_rescore verify-freeze \
  --out /work/embed-write/output/moves/mv125-r313 \
  --record experiments/preregistration/d112_mv125_factcg_published_format_rescore.json

# 2. Control check, then FactCG in three calls over both rows' pairs (one RTX 3090, bfloat16 autocast, local files only)
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:4 -e 35m -n "embed-write MV-125 Step 2 score (thread cap 4)" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  RAYON_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO \
  /work/embed-write-train/venv/bin/python -m experiments.d112_mv125_factcg_published_format_rescore score \
  --out /work/embed-write/output/moves/mv125-r313 \
  --record experiments/preregistration/d112_mv125_factcg_published_format_rescore.json

# 3. Both rows' own evaluators on the replaced FactCG features, parity lock, paired differences, verdicts (CPU)
/work/gpuqueue/bin/gq run -c cpu:4 -e 15m -n "embed-write MV-125 evaluate (thread cap 4)" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv125_factcg_published_format_rescore evaluate \
  --out /work/embed-write/output/moves/mv125-r313 \
  --record experiments/preregistration/d112_mv125_factcg_published_format_rescore.json
```

Then: the results record `docs/discovery/d112-mv125-factcg-published-format-rescore-results-r313.md`, then a D-023 clean-room audit.

Step 2 writes into the private folder: `control_check.json`, `factcg_rescore.npz`, `latency_benchmark.json`, `score_summary.json`, `results.json` and the folder `replay/`.

## Pinned hashes (sha256)

- `/work/embed-write/output/moves/mv125-r313/freeze.json`: `b4cf9748ab5a201569f65a6361926d8fa60d229cc24d60189aa672799b9bd4cd`
- `experiments/preregistration/d112_mv125_factcg_published_format_rescore.json`: `e5ffd6d1bdf811eac13b5ef0cf735a800ea1113ce27b193c3dd1744683dafab2`
- `experiments/d112_mv125_factcg_published_format_rescore.py`: `d00e0d523b5431f9c990f25d299309e093363fe4dc9960037e87aa2f686229d6`
- Audited outputs the re-score starts from: `mv115-r313/results.json` `f92455ed06ff6489947b09bdabe7efdaaa692d0be36b83c973e856b08197a1dd`, `mv115-r313/zeroshot_scores.npz` `82ec18131d142e42de16bbba7e2ce574566bd46ed64628b7711ee3cf3e038c91`, `mv121-r313/results.json` `187f721728b31632883e786a850360fabf681ae9b32122ce468c06141ed90818`, `mv121-r313/nli_relocation_scores.npz` `df2ca07bc360f2c400568a10350af93fad0b5c42269fdf97b0638ce80096519c`
- Private `pins.json` of the public source: `351bf289a221d86043cc587b73db73aa366585a189e4c4676f7ad0cb8dd93e2f`
- All `83` upstream digests are in the record under `upstream_sha256`.

## Compute leases up to the freeze (D-069, D-081)

All `cpu:2`, thread cap `2`, released. The checks at the final head (tests, `verify-freeze`, signal gates, full gate) are in the PR and in the lane's result file with their lease ids.

| Step | Lease | Outcome |
| --- | --- | --- |
| Base tests of MV-121 and MV-115 (first session) | `fec6e97548` | `14` tests OK |
| Tokenizer try on `.venv` (first session) | `cb9194bccf` | `ModuleNotFoundError: transformers`; nothing loaded |
| Tokenizer-only comparison of the two templates (first session) | `52de1cd41f` | one input id differs; no weights |
| Development runs of the new tests | `ae46d518d6`, `7200f3e895`, `ffaf230a63`, `25165d861c` | last run: `29` tests OK |
| Tests with the test file alone (red) | `14ccfd5f31` | `29` of `29` errors (`ModuleNotFoundError`) |
| `freeze` and `verify-freeze` | `4ca9a2c735` | `ok = true`, `files = ["freeze.json"]`, `83` upstream files hashed |

## Residuals

1. **The sentence re-joining of `nltk` is not reproduced** (D-124). The authors' top-level scorer splits a document into sentences and joins them by newlines before the prompt is built; for a multi-sentence premise this can change the text. Here the premise goes into the prompt unchanged, as in the direct `Inferencer.tokenize` form and in training.
2. **The `512`-token check can refuse.** MV-115's hypothesis is a joined claim paragraph, not one sentence, and the template adds a few dozen tokens (not measured in Step 1). Whether `0` prompts exceed `512` tokens is not known in Step 1 (no data read). If the check refuses, Step 2 ends with a refusal and no score; the planner then decides (for example, a re-freeze at the authors' `2048`), not the run.
3. **The exact tokenizer keywords of `score` ran only against stubs.** Step 1 loads no tokenizer. The first session tokenized one synthetic pair with both templates (lease `52de1cd41f`); the keyword names were checked against the installed `transformers 5.27.1` source by reading. The control check in Step 2 is the first real call, before any real data.
4. **Code pins are `22` files, not the whole import closure.** The run's repo-local import closure is `96` files; the `74` others are reached only through the two rows' modules and were not pinned by those rows either. D-123 item 1 (run from the audited tree) covers them.
5. **The control margin is a judgment.** `2.0` log-odds with a sign condition on both medians was chosen without scores. The plain-pair call may pass it too; the control shows that the published format separates, not that the plain-pair call does not.
6. **The identical-pair reading does not gate.** In MV-121, `99 %` of FactCG aggregates exceeded the identical-sentence control under the plain-pair call; Step 2 shows the reading for all three calls side by side.
7. **Replay-guard tolerances are loose on purpose** (median absolute difference `0.1`, Pearson `0.99`): a re-run under `bfloat16` autocast with other batch compositions does not reproduce stored scores bit for bit. The guard detects a wrong pair order, not small numeric drift. The parity lock (`1e-12`) is on the evaluators, with the stored scores.
8. **Padding.** The pad token is set as the inference code sets it; under the attention mask this should not move a logit. Training padded differently (to the maximum length, with the pad token).
9. **MV-116** has the same plain-pair call and is not re-scored here.
10. **Latency under the templates** is for prompts a few dozen tokens longer than the plain pairs; the latency axes are shown and are outside the summary axis.
