# The probe's gate run on fresh sentences, LLM-built labels (R313/A88, EP-53): record of the reading, counts only

**LLM-built labels (MiniMax-M3 and deepseek-v4-flash), no expert judgment.** This file records the one run of EP-52
(PR #942, merge 42cc4c4, script `experiments/probe_gate_run.py`) by the confirmed record
`experiments/preregistration/probe_epistemic.json` (PR #940). It holds no corpus text. It proposes nothing. Every figure
below comes from the private outputs in `output/epistemic-dims/probe-gate-run/` (`results.json`, `labels.jsonl`,
`freeze.json`, `label_sessions.jsonl`) by the commands in the last section. None was copied from PR #942.

## Summary

- **Reading: PASS for all four dimensions** (general, attribution frame, prescriptive, hedged). The reason stored for each
  is "every condition met". Applying the record's rule to the stored figures by hand gives the same reading.
- **What a PASS means here: the probe agrees with two LLM readers, who agree with each other only in part** (kappa
  between MiniMax and deepseek 0.646, 0.561, 0.638 and 0.517, over yes, no and unsure, on the sentences both answered). No person judged a sentence.
- **Against each reader alone, on every sentence that reader answered**, the probe's AUC is: general 0.925 (MiniMax) and
  0.943 (deepseek); attribution frame 0.827 and 0.871; prescriptive 0.919 and 0.922; hedged 0.806 and 0.865. These are
  the figures to quote first. They leave no sentence out for disagreement; each leaves out only that reader's own
  "unsure" answers (deepseek 27, 20, 35 and 64; MiniMax 1, 3, 1 and 1) and the sentences MiniMax did not answer.
- The agreed headline (0.976, 0.907, 0.948, 0.877) is higher because it is read only where both readers said yes or both said
  no. Of the drawn no-hit sentences, 19.0 %, 12.7 %, 9.4 % and 13.4 % are outside it (114 of 600; 191, 141 and 201
  of 1,500): the readers did not both say yes or both say no (a yes or no conflict: 84, 148, 101 and 132; one or both
  "unsure": 28, 20, 35 and 64), or MiniMax did not answer (2, 23, 5 and 5).
- Hedged passed with the least room. Its narrowest margin is the agreed gain: 0.089 against the floor of 0.05 (+0.039),
  and its three gain low ends are 0.047 to 0.050 against 0.
- Under D-039 and D-040, the epistemic dimensions are features of moves, not the product.
- A pass wires nothing. The flag `epistemic_probe` and the architecture wording of EP-50 item 7 each need their own decision.

## What was run, and when

| Item | Value | Source |
| --- | --- | --- |
| Freeze sha256 | `165d1df9aa69213a854a96c2dba538f87d0035a553240ad06dabae906e1f4224` | sha256 of `freeze.json`; equals `results.json` `freeze_sha256` |
| Frozen at | 2026-12-06T13:57:04Z | `freeze.json` `frozen_at` |
| Record sha256 | `1f55d57c06311a92b40931a46d9a29bb59f87560112b827c4830f70bdccb9cc3` | `freeze.json` and `results.json` `record_sha256` |
| Script | `experiments/probe_gate_run.py` sha256 `7cb8386c…c1c2`, equal to the hash in the freeze | `freeze.json` `code_sha256`; sha256 of the file at 6410d7f |
| Label session started | 2026-12-06T13:57:20Z, not resumed | `label_sessions.jsonl` (one line) |
| First fresh label | after 13:57:21Z | the birth time of `labels.jsonl` (`stat`); see below |
| Calls | 2,397 including the 2 smoke calls (planned 2,280, cap 3,000) | `results.json` `calls`; `freeze.json` |
| Sent / replies / errors | 2,395 / 2,272 / 123 | `results.json` `calls`; `labels.jsonl` events agree |
| Errors per model | MiniMax 120, deepseek 3 | `labels.jsonl`, `error` events per provider |
| Failed batches | 8, all MiniMax (deepseek 0), of 1,140 | batches with no `reply` event per provider in `labels.jsonl` |
| Run time / peak memory | 4,614 s in all, 2,084 s of labelling / 318 MB | `results.json` `seconds`, `peak_rss_mb` |

**What "first label after the freeze" rests on.** `labels.jsonl` has no timestamps. The order rests on file birth times:
sample 13:57:02Z, freeze 13:57:04Z, session line 13:57:20Z, labels file 13:57:21Z. It also rests on the single session
line saying the run was not resumed.

**Failed batches.** Each of the 8 MiniMax batches failed all 3 attempts, which is 24 of MiniMax's 120 errors. The other
errors were retried and answered. Their 40 sentences count as unanswered by MiniMax. They drop out of the agreed labels
and out of MiniMax's labels alone. The record allows this, since each model alone is read "on every sentence it
answered". The unanswered counts (`None`) are 2, 23, 5 and 5 in the no-hit draws and 3 and 2 in the hit draws, 40 in all.

## Reading per dimension (fresh no-hit sentences)

Labels: agreed = both models yes (positive) or both no (negative). AUC values carry 95 % intervals from 2,000 document
resamples. Gain = probe AUC minus direction AUC on the same labels.

| | general | attribution frame | prescriptive | hedged |
| --- | --- | --- | --- | --- |
| Drawn / answered by both | 600 / 598 | 1,500 / 1,477 | 1,500 / 1,495 | 1,500 / 1,495 |
| Kappa between the models | 0.646 | 0.561 | 0.638 | 0.517 |
| Disagreements dropped | 112 | 168 | 136 | 196 |
| Agreed positives / negatives (documents) | 237 / 249 (61) | 131 / 1,178 (63) | 145 / 1,214 (62) | 129 / 1,170 (65) |
| Probe AUC | 0.976 [0.964, 0.985] | 0.907 [0.869, 0.942] | 0.948 [0.922, 0.965] | 0.877 [0.839, 0.911] |
| Direction AUC | 0.729 | 0.754 | 0.716 | 0.788 |
| Gain | 0.247 [0.205, 0.296] | 0.153 [0.105, 0.206] | 0.232 [0.189, 0.288] | 0.089 [0.048, 0.135] |
| MiniMax alone: positives / negatives | 257 / 340 | 268 / 1,206 | 224 / 1,270 | 258 / 1,236 |
| MiniMax alone: AUC | 0.925 [0.902, 0.943] | 0.827 [0.790, 0.859] | 0.919 [0.895, 0.938] | 0.806 [0.771, 0.837] |
| MiniMax alone: gain | 0.206 [0.158, 0.249] | 0.132 [0.087, 0.176] | 0.245 [0.208, 0.291] | 0.081 [0.047, 0.117] |
| deepseek alone: positives / negatives | 311 / 262 | 146 / 1,334 | 169 / 1,296 | 140 / 1,296 |
| deepseek alone: AUC | 0.943 [0.923, 0.960] | 0.871 [0.835, 0.906] | 0.922 [0.896, 0.942] | 0.865 [0.827, 0.899] |
| deepseek alone: gain | 0.267 [0.225, 0.310] | 0.130 [0.088, 0.177] | 0.223 [0.180, 0.275] | 0.093 [0.050, 0.142] |
| Cross, trained MiniMax → read deepseek | 0.937 | 0.869 | 0.919 | 0.864 |
| Cross, trained deepseek → read MiniMax | 0.913 | 0.823 | 0.905 | 0.799 |
| **Reading (reason)** | **PASS** (every condition met) | **PASS** (every condition met) | **PASS** (every condition met) | **PASS** (every condition met) |

Probe AUC with each of EP-32's rivals removed (residualised within the agreed sentences):

| Dimension | document | length | past tense | negation | first person | quotation marks | determiner share | modal word |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| general | 0.893 | 0.972 | 0.968 | 0.976 | 0.976 | 0.976 | 0.976 | 0.963 |
| attribution frame | 0.863 | 0.896 | 0.893 | 0.907 | 0.906 | 0.889 | 0.906 | 0.906 |
| prescriptive | 0.934 | 0.948 | 0.947 | 0.946 | 0.949 | 0.947 | 0.947 | 0.938 |
| hedged | 0.834 | 0.868 | 0.878 | 0.877 | 0.862 | 0.877 | 0.879 | 0.798 |

T2: probe AUC with each other probe's score removed:

| Dimension | general removed | frame removed | prescriptive removed | hedged removed |
| --- | --- | --- | --- | --- |
| general | — | 0.956 | 0.930 | 0.972 |
| attribution frame | 0.888 | — | 0.904 | 0.903 |
| prescriptive | 0.934 | 0.948 | — | 0.948 |
| hedged | 0.856 | 0.880 | 0.878 | — |

**The reading by the record's rule.** No FAIL line is met. In every dimension the agreed AUC is at least 0.70, the
agreed gain is above 0, and both models alone have AUC of at least 0.65. No NOT DECIDED condition holds either. Each
count of positives is at least 60, and every threshold below is met. So the reading is PASS in all four dimensions.

## Thresholds and margins

Thresholds come from the record (`t1`, `rivals`, `t2`, `labels_guard`, `stability`). Margin = figure minus threshold.

| Deciding figure (threshold) | general | attribution frame | prescriptive | hedged |
| --- | --- | --- | --- | --- |
| Agreed positives (≥ 60) | +177 | +71 | +85 | +69 |
| MiniMax / deepseek positives (≥ 60) | +197 / +251 | +208 / +86 | +164 / +109 | +198 / +80 |
| Agreed AUC (≥ 0.80) | +0.176 | +0.107 | +0.148 | +0.077 |
| Agreed AUC low end (≥ 0.70) | +0.264 | +0.169 | +0.222 | +0.139 |
| Agreed gain (≥ 0.05) | +0.197 | +0.103 | +0.182 | **+0.039** |
| Agreed gain low end (> 0) | +0.205 | +0.105 | +0.189 | +0.048 |
| Lowest rival removed (≥ 0.65) | +0.243 (document) | +0.213 (document) | +0.284 (document) | +0.148 (modal word) |
| Lowest T2 (≥ 0.65) | +0.280 (prescriptive) | +0.238 (general) | +0.284 (general) | +0.206 (general) |
| MiniMax alone AUC (≥ 0.75) | +0.175 | **+0.077** | +0.169 | +0.056 |
| MiniMax alone AUC low end (≥ 0.65) | +0.252 | +0.140 | +0.245 | +0.121 |
| MiniMax alone gain low end (> 0) | **+0.158** | +0.087 | +0.208 | +0.047 |
| deepseek alone AUC (≥ 0.75) | +0.193 | +0.121 | +0.172 | +0.115 |
| deepseek alone AUC low end (≥ 0.65) | +0.273 | +0.185 | +0.246 | +0.177 |
| deepseek alone gain low end (> 0) | +0.225 | +0.088 | +0.180 | +0.050 |
| Cross MiniMax → deepseek (≥ 0.70) | +0.237 | +0.169 | +0.219 | +0.164 |
| Cross deepseek → MiniMax (≥ 0.70) | +0.213 | +0.123 | +0.205 | +0.099 |

**The narrowest margin per dimension**, leaving out the counts of positives (bold above):

- general: MiniMax alone gain low end, 0.158 against 0 (+0.158).
- attribution frame: MiniMax alone AUC, 0.827 against 0.75 (+0.077).
- prescriptive: agreed AUC, 0.948 against 0.80 (+0.148).
- hedged: agreed gain, 0.089 against 0.05 (+0.039). The next three are gain low ends against 0: MiniMax alone 0.047,
  agreed 0.048 and deepseek alone 0.050. The cross reading deepseek → MiniMax (0.799 against 0.70, +0.099) is not among
  the narrowest.

The narrowest counts of positives are 69 agreed for hedged and 71 agreed for frame, against 60.

The FAIL lines are far off in every dimension. Agreed AUC minus 0.70 is at least +0.177 (hedged). Agreed gain above 0 is
at least +0.089 (hedged). Model alone AUC minus 0.65 is at least +0.156 (MiniMax, hedged).

## Reported only, deciding nothing

- **Spearman between the two single-model probe scores:** 0.933 (general), 0.842 (frame), 0.824 (prescriptive),
  0.855 (hedged). It was computed on the no-hit sentences; see the deviations below.
- **Cross gains:** MiniMax → deepseek 0.261, 0.128, 0.220, 0.091. deepseek → MiniMax 0.194, 0.129, 0.230, 0.074. The
  four dimensions are in the order of the tables above.
- **Hit stratum (general and frame only, 300 drawn each):** for general, kappa 0.852, agreed 130 / 145, AUC 0.990
  (low end 0.979), gain 0.147. For frame, kappa 0.547, agreed 196 / 49, AUC 0.871 (low end 0.802), gain 0.224.

## Deviations and disclosures

1. **Rehearsal before the freeze.** By the executor's account in PR #942, the full code path ran once before the freeze,
   in a scratch folder with a fake provider. It made the same deterministic draw, used random labels, made no provider
   call and saw no fresh label. The folder was deleted. The reviewer judged that this is not a deviation under the
   record, and that the claim itself cannot be verified (no folder, no call ledger).
2. **Spearman population.** The record says "on all fresh sentences". The run computed it on the no-hit sentences only.
   It decides nothing.
3. **`confirmed_at` before the merge.** The record's `confirmed_at` (2026-12-06T12:51:56Z) precedes the merge of
   PR #940 (2026-12-06T13:06:22Z, `gh pr view 940 --json mergedAt`). That is the write time. The merge commit is the
   proof (D-034). The freeze (13:57:04Z) came after the merge.

**Corrections to PR #942's body** (found by the review):

- The body said 122 of 123 errors were MiniMax's. `labels.jsonl` has 120 MiniMax errors and 3 deepseek errors.
- The body named hedged's narrowest margins as the MiniMax gain low end and the deepseek → MiniMax cross reading. The
  narrowest is the agreed gain, +0.039 against 0.05. The cross reading's margin is +0.099.

## Limits beside the reading (as EP-50 states them)

- The labels were built by two LLMs, MiniMax and DeepSeek. No expert judged anything. A pass says the probe ranks
  sentences the way these trial readers mark them. It is a distilled slow-layer reading, not one of D-026's two
  measurements.
- The rule was read on no-hit sentences only. The hit stratum is reported and decides nothing.
- The headline, rivals and T2 rest on sentences both models labelled alike. These are easier cases: 112, 168, 136 and 196
  disagreements were dropped. The model-alone and cross lines are the stated guard against that.
- For hedged, NOT DECIDED was stated in advance as a likely outcome. Its margins are the narrowest of the four
  (+0.039 on the agreed gain). No rule was added after the run.
- The floor of 0.75 for each model alone was set after EP-48's single-model figures were known. The rival floor of 0.65 is
  a weak test on EP-48's figures.

## What the reviewer did not verify

The review of PR #942 (issuecomment-7460149186) reproduced 11 of the 12 probes and every figure it recomputed to 1e-9. It
did not verify the following: the prescriptive cross reading deepseek → MiniMax (stored 0.905, margin +0.205); the
reported-only hit stratum, Spearman and cross-gain figures; the two smoke calls; the provider side; the rehearsal claim.
This record reads the stored figures. It does not recompute any probe.

## What a pass does and does not do

The pass wires nothing. The record's outcome for a pass is that the probe *may* be wired behind the flag `epistemic_probe`
(removed by G-04). That wiring, and the architecture wording of EP-50 item 7, each need their own decision. Under D-039
and D-040 the probe scores serve as features of moves, not the product.

## Commands (every figure above)

`R=/work/embed-write/output/epistemic-dims/probe-gate-run`, run on 2026-12-06 in worktree head 6410d7f.

- Freeze and script hashes: `sha256sum $R/freeze.json experiments/probe_gate_run.py`,
  `jq -r '.frozen_at, .record_sha256, .code_sha256["experiments/probe_gate_run.py"], .planned_calls, .max_calls, .prior_calls' $R/freeze.json`
- Times: `stat -c '%n %w' $R/*`, `cat $R/label_sessions.jsonl`
- Calls, run time, memory, reading: `jq -c '.calls, .seconds, .peak_rss_mb, .reading' $R/results.json`
- Errors and replies per model: `jq -c 'select(.event!="sent") | [.event,.provider]' $R/labels.jsonl | sort | uniq -c`
- Failed batches: `jq -r 'select(.event=="reply") | "\(.provider) \(.batch)"' $R/labels.jsonl | sort -u | awk '{print $1}' | uniq -c`
  (1,140 batches; MiniMax 1,132 answered, deepseek 1,140)
- Per dimension, all deciding and reported figures:
  `jq '.dimensions[] | .no_hit | {drawn, answers, both_answered, kappa, disagreements_dropped, headline, alone, rivals, t2, cross, cross_gain_reported, spearman_single_model_probes_reported, verdict, reason}' $R/results.json`
- Hit stratum: `jq '.dimensions[] | .hit_reported_only | select(. != null) | {drawn, kappa, headline}' $R/results.json`
- Margins and the narrowest per dimension: a scratch script outside the repository (no code added here). It subtracts each
  threshold from the record from the figures above and sorts. Its output matches the margin table.
