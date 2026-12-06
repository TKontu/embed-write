# Probe confirmation on fresh sentences without a word-list hit (R313/A80, EP-48): counts only

**LLM-built, no expert judgment.** The labels come from the two D-019 trial models (MiniMax-M3 and deepseek-v4-flash).
The executor (Claude) wrote the script and this record. None of this is gate evidence, and nothing here was shown to the
operator. This file holds no corpus text. Script: `experiments/epistemic_probe_confirm.py` (one-shot, D-035 item 5).
Private outputs (draw, prompts with sentences, replies, results): `output/epistemic-dims/probe-confirm-r313/`.

## Reading per dimension

- **General: CONFIRMED.** The probe ranks fresh sentences without a word-list hit at AUC 0.936. That is 0.19 above the
  direction. It stays at 0.86 or more with each rival removed. There are 215 positives.
- **Attribution frame: CONFIRMED.** AUC 0.870, 0.15 above the direction, 0.82 or more with each rival removed. There are
  116 positives.
- **Prescriptive: CONFIRMED.** AUC 0.948, 0.19 above the direction, 0.93 or more with each rival removed. There are 100
  positives.
- **Hedged: CONFIRMED, by the narrowest margin.** AUC 0.856. The gain over the direction is +0.101, and its low end is
  0.051, just above 0. Removing the modal word leaves 0.804. There are 78 positives. It is the weakest dimension in the
  side figures as well (see below).

EP-45 found the probe strong among sentences without a word-list hit. On enough fresh positives, that holds for all four
dimensions under the frozen rule. Per D-036 item 1, the probe stays a candidate only: it is unwired, and it does not
replace D-026's two measurements that must agree. Any change to the architecture needs its own decision.

## Figures (basis of every number)

**Population.** Fresh version-3 sentences with no lexicon-6 hit for the dimension, drawn as frozen below.
**Labels.** LLM-built: positive = both models said yes, negative = both said no.
**Metric.** Unweighted Mann-Whitney AUC. All drawn sentences are in one stratum, so no weights apply.
**Reference.** The stored direction score on the same sentences (EP-45's projection).
**Intervals.** 95 %, from 2,000 document resamples.
**Probe.** Trained on EP-45's stored agreed labels only. The test sentence's document is never in training.

| Dimension | Pos / neg (docs) | AUC probe (95 %) | AUC direction | Probe − direction (95 %) | Lowest AUC with a rival removed | Reading |
| --- | --- | --- | --- | --- | --- | --- |
| general | 215 / 270 (58) | 0.936 (0.904 to 0.959) | 0.744 | +0.192 (0.143 to 0.242) | 0.858 (document) | CONFIRMED |
| attribution frame | 116 / 934 (65) | 0.870 (0.831 to 0.906) | 0.716 | +0.154 (0.117 to 0.196) | 0.823 (document) | CONFIRMED |
| prescriptive | 100 / 971 (63) | 0.948 (0.921 to 0.970) | 0.755 | +0.192 (0.148 to 0.247) | 0.931 (modal word) | CONFIRMED |
| hedged | 78 / 950 (64) | 0.856 (0.809 to 0.898) | 0.755 | +0.101 (0.051 to 0.148) | 0.804 (modal word) | CONFIRMED |

Probe AUC with each rival removed (score residualised on the rival within the fresh agreed sentences):

| Dimension | document | length | past tense | negation | first person | quotation marks | determiner share | modal word |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| general | 0.858 | 0.936 | 0.907 | 0.937 | 0.938 | 0.936 | 0.936 | 0.924 |
| attribution frame | 0.823 | 0.857 | 0.853 | 0.870 | 0.870 | 0.859 | 0.869 | 0.868 |
| prescriptive | 0.938 | 0.953 | 0.947 | 0.947 | 0.944 | 0.945 | 0.945 | 0.931 |
| hedged | 0.836 | 0.841 | 0.856 | 0.853 | 0.852 | 0.856 | 0.856 | 0.804 |

### Beside the rule (deciding nothing)

Each cell gives AUC probe, probe − direction (95 %) and what the rule would say.

| Dimension | MiniMax labels alone | deepseek labels alone | trained MiniMax → read deepseek | trained deepseek → read MiniMax |
| --- | --- | --- | --- | --- |
| general | 0.880, +0.139 (0.092 to 0.179), CONFIRMED | 0.896, +0.219 (0.168 to 0.269), CONFIRMED | 0.886, +0.208, CONFIRMED | 0.872, +0.131, CONFIRMED |
| attribution frame | 0.800, +0.129 (0.084 to 0.173), CONFIRMED | 0.818, +0.124 (0.086 to 0.167), CONFIRMED | 0.800, +0.106, CONFIRMED | 0.773, +0.102, not decided (AUC under 0.80) |
| prescriptive | 0.914, +0.202 (0.158 to 0.248), CONFIRMED | 0.915, +0.175 (0.135 to 0.226), CONFIRMED | 0.899, +0.159, CONFIRMED | 0.891, +0.179, CONFIRMED |
| hedged | 0.788, +0.057 (0.024 to 0.092), not decided (AUC under 0.80) | 0.824, +0.087 (0.039 to 0.135), CONFIRMED | 0.821, +0.084, CONFIRMED | 0.739, +0.009 (−0.042 to 0.060), not decided |

On a single model's labels, which include the sentences where the two models disagree, the hedged probe barely beats the
direction on MiniMax's reading. Probe and direction also sit close together on that reading.

### Agreement of the two models on the fresh sentences (LLM-built)

| Dimension | Drawn | Both answered | Raw agreement | Kappa | Disagreements dropped | yes: MiniMax / deepseek |
| --- | --- | --- | --- | --- | --- | --- |
| general | 600 | 595 | 0.820 | 0.659 | 110 | 231 / 290 |
| attribution frame | 1,200 | 1,180 | 0.890 | 0.584 | 130 | 212 / 141 |
| prescriptive | 1,200 | 1,185 | 0.905 | 0.598 | 114 | 163 / 123 |
| hedged | 1,200 | 1,200 | 0.858 | 0.431 | 172 | 203 / 92 |

Kappa is lower than in EP-45 (0.74 to 0.82). In hedged, MiniMax says yes more than twice as often as deepseek.

## Premises

1. **Holds.** EP-45's sample, labels and freeze are present. Its agreed sets (516, 522, 532 and 544) were recomputed
   exactly from `labels.jsonl`.
2. **Holds.** The stored vectors, the directions and the lexicon-6 scores were read through EP-45's own functions
   (`stored_scores`, `_numbers`). Nothing was re-embedded.
3. **Holds.** The rivals come from `epistemic_rivals.cues` (EP-32), computed from each fresh sentence at freeze time.
   Length is log words. Only the removed form is used.
4. **Holds.** Each model answered one smoke call on a synthetic sentence before the freeze.

## Freeze and commands

Freeze `output/epistemic-dims/probe-confirm-r313/freeze.json`:
- sha256 `769e022f41785cf0821a6472daac5e5c61ad44c69aa6823a9262f9cd80579947`.
- Written 2026-12-06T10:36:55Z, before any fresh label.
- Script committed at 91ca735 before the freeze (sha256 `2dc589e4…`, unchanged since).
- Sample sha256 `b8dca2f1…`. Results sha256 `01f6178c…`.

- **Draw.** Seed 4813 + 10 × dimension number, by `epistemic_critic.draw`. The draw sizes are 600 for general and 1,200
  for each of the others. No document gives more than 5 % of a draw: largest 30 for general, 60 for the others. The draws
  cover 59 to 65 documents.
- **Pool.** No lexicon-6 hit, minus EP-45's sample for the dimension (300 of whose sentences had no hit) and minus ep17
  pair texts (0 found). The pools are 35,385, 37,132, 39,554 and 38,759 sentences.
- **What the draw reads.** The word list and the document only. It reads no vector or score.
- **Labels.** EP-45 prompt version 1 (prompts sha256 unchanged), 5 sentences per call, temperature 0, 3 attempts, 4 call
  workers.
- **Probe.** `epistemic_support.choose_penalty` and `_fit`, unweighted, as in EP-45. EP-45's 10 document folds are used.
  A fresh sentence is scored by the model trained without its document's fold. A sentence from a document EP-45 never
  labelled is scored by the model trained on all of EP-45's labels.
- **Rule.** The row's text word for word, in `RULE['rule']`.
- Commands: `python -m experiments.epistemic_probe_confirm freeze --root /work/embed-write/output --out
  …/probe-confirm-r313 --prior-calls 2`, then `OMP_NUM_THREADS=2 nice -n 15 python -m experiments.epistemic_probe_confirm
  run --root /work/embed-write/output --out …/probe-confirm-r313` (one run, exit 0).

**Calls.** 1,770 in all, under the 3,000 cap: 2 smoke calls, then 1,768 sent for 1,680 planned.
- 1,672 replies (deepseek 840, MiniMax 832). Every reply parsed.
- 96 errors: MiniMax 54 failed requests and 41 truncated or empty replies; deepseek 1 failed request.
- 8 MiniMax batches (40 sentences) got no reply after 3 attempts. Those sentences drop out of the agreed set and of the
  MiniMax set.

**Peak memory.** 225 MB resident.

## What this does not show

- Nothing about expert judgment. These are two LLMs reading a one-line definition, and fresh kappa runs from 0.43 to
  0.66. The agreed set keeps only the sentences both models read alike. Those may be the easier cases.
- Hedged rests on 78 positives and a gain low end of 0.051. A small shift would make it NOT DECIDED. On MiniMax's labels
  alone it would be not decided.
- Nearly every chosen ridge penalty is 100, the smallest on EP-45's grid. The probe might do better or differently with a
  lighter penalty. That was not tested and may not be (no tuning).
- The figures cover no-hit sentences only. They are a yardstick for one linear probe trained on about 520 to 545
  labels. They are not a bound.
- No gate, page, threshold or architecture changes from this record.

## Deviations

None in the frozen run: one freeze, one run, and no prompt, draw or rule changed after a fresh label. Procedure: the
script was drafted before its tests were written. The tests passed before the freeze, and the script was committed before
the freeze.
