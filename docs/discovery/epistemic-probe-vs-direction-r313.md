# Probe against direction on the stored version-3 vectors (R313/A75, EP-45): counts only

**LLM-built.** The labels come from the two D-019 trial models (MiniMax-M3, deepseek-v4-flash). The script and
this record were written by the executor (Claude). No expert judged anything here. No corpus text is in this file.
Script: `experiments/epistemic_probe_vs_direction.py` (one-shot, D-035 item 5). Private outputs (sample, prompts with
sentences, replies, results): `output/epistemic-dims/probe-r313/`.

## Result

Every figure here: population = version-3 sentences sampled as below; labels LLM-built. The metric is document-held-out
AUC, weighted for the sampling. The reference is the word-list score M of lexicon 6.

| Dimension | Labelled (pos / neg, docs) | AUC word list | AUC direction | gain_direction (95 %) | AUC probe | gain_probe (95 %) | Frozen reading |
| --- | --- | --- | --- | --- | --- | --- | --- |
| general (G-01) | 245 / 271, 60 | 0.618 | 0.743 | +0.126 (0.074 to 0.180) | 0.940 | +0.322 (0.295 to 0.346) | keep |
| attribution frame (G-01) | 211 / 311, 61 | 0.667 | 0.787 | +0.120 (0.046 to 0.193) | 0.902 | +0.235 (0.179 to 0.285) | under 0.05 not excluded (point above) |
| prescriptive | 274 / 258, 59 | 0.608 | 0.716 | +0.108 (0.021 to 0.191) | 0.986 | +0.378 (0.340 to 0.403) | under 0.05 not excluded (point above) |
| hedged | 294 / 250, 60 | 0.655 | 0.787 | +0.132 (0.060 to 0.190) | 0.874 | +0.219 (0.144 to 0.278) | keep |

**No dimension meets the kill rule.** Every direction's point gain is above 0.05, so direction work stops for none of
the four. The probe on the full vectors adds about twice as much as the direction, or more, in every dimension.

**Read this with the caveat below. It changes what the gain means.** The weighted word-list AUC is low because the
sentences without a word-list hit carry 87 % to 98 % of the weight. There M is 0 for every sentence, so it ties at
AUC 0.5. Without the weights, the word list beats the direction in every dimension:

| Dimension | Unweighted AUC: word list / direction / probe / probe + word list | No-hit stratum only: direction / probe (pos / neg) |
| --- | --- | --- |
| general | 0.858 / 0.767 / 0.970 / 0.971 | 0.735 / 0.927 (117 / 126) |
| attribution frame | 0.822 / 0.756 / 0.913 / 0.915 | 0.787 / 0.881 (28 / 238) |
| prescriptive | 0.949 / 0.777 / 0.979 / 0.993 | 0.699 / 0.987 (21 / 251) |
| hedged | 0.941 / 0.786 / 0.916 / 0.971 | 0.784 / 0.851 (26 / 243) |

So the direction's gain comes only from ranking sentences the word list cannot rank (no hit). In the oversampled hit
stratum, and unweighted, the word list is stronger than the direction. The probe is the strongest score in both views,
except unweighted hedged, where the word list is 0.941 and the probe 0.916. In the frame, prescriptive and hedged
dimensions, the no-hit figures rest on fewer than 30 positives.

Adding M to the probe (score d) changes the weighted AUC by -0.002 to -0.028. Unweighted, it changes it by +0.001 to
+0.055.

## Repeats on each model's labels alone (weighted; gain_direction, gain_probe, reading)

| Dimension | MiniMax-M3 alone | deepseek-v4-flash alone |
| --- | --- | --- |
| general | +0.133 (0.079 to 0.190), +0.288, keep | +0.092 (0.045 to 0.145), +0.325, under 0.05 not excluded (point above) |
| attribution frame | +0.102 (0.051 to 0.156), +0.243, keep | +0.101 (0.028 to 0.177), +0.218, under 0.05 not excluded (point above) |
| prescriptive | +0.110 (0.029 to 0.183), +0.340, under 0.05 not excluded (point above) | +0.110 (0.028 to 0.187), +0.358, under 0.05 not excluded (point above) |
| hedged | +0.154 (0.088 to 0.214), +0.211, keep | +0.129 (0.059 to 0.185), +0.179, keep |

## Agreement of the two models (LLM-built, sentences both answered)

| Dimension | Both answered | Raw agreement | Kappa | Disagreements dropped from headline |
| --- | --- | --- | --- | --- |
| general | 595 | 0.874 | 0.758 | 79 |
| attribution frame | 600 | 0.870 | 0.736 | 78 |
| prescriptive | 595 | 0.894 | 0.792 | 63 |
| hedged | 600 | 0.907 | 0.816 | 56 |

Calls: 999 in all (2 smoke calls before the freeze, then 997 sent), under the 3,000 cap. Errors: 39, all from MiniMax:
26 failed requests and 13 replies that were truncated or empty. Two batches of five got no MiniMax reply, and 10
replies did not parse (5 for general, 5 for prescriptive). Those sentences drop out of the agreed set and of the
MiniMax set.

## Premises

1. **Holds.** The stored version-3 sentence vectors (`epistemic-dims/v3-vectors`, 40,791 rows, bge-m3, 1,024 dimensions)
   and the ep17 pair vectors were read without re-embedding. Only the sampled rows were read from the memory-mapped store.
   The directions are `epistemic_run_v3.directions(ep17, length=True)`: the headline writers and the length-bounded pairs
   of the ep30 run, which ep32 and the G-01 gate read. They were projected with
   `epistemic_projection.project_sentence_direction` and the ep30 encoding hashes.
2. **Holds.** The G-01 detectors are general and attribution frame. All six dimensions have a stored ep17 direction and
   a lexicon-6 word-list score. The cap is four, so the two other judged dimensions of ep21 (prescriptive, hedged) were
   included. Stance and inferred were left out.
3. **Holds.** One smoke call to each model on a synthetic sentence before the freeze. Both answered.

## Method as frozen

Freeze `output/epistemic-dims/probe-r313/freeze.json`, sha256
`6ef1d9c207dc64b8af967c0d108d39fa234eb881e8ad5a835ace1fa00248ba96`, written 2026-12-06T06:59Z before any label was
requested. The script was committed at 292e870 (script sha256 `847e1ef0…`, unchanged since). The sample sha256 is
`4e6767b1…` and the results sha256 is `d9f86270…`.

- **Sample.** For each dimension, the kept version-3 sentences (40,766: first occurrence of each text) were split into
  two strata. Hit = a lexicon-6 match of either pole family; no hit = no such match. 300 sentences were drawn per
  stratum with `epistemic_critic.draw`, seeded, with no document above 5 % of the stratum (15). The cap filled every
  stratum, from 59 to 62 documents per dimension. The rule reads no score, direction or vector. Weights = stratum
  population / 300:

  | Dimension | Hit population | No-hit population | Weight hit | Weight no hit |
  | --- | --- | --- | --- | --- |
  | general | 5,081 | 35,685 | 16.94 | 118.95 |
  | attribution frame | 3,334 | 37,432 | 11.11 | 124.77 |
  | prescriptive | 912 | 39,854 | 3.04 | 132.85 |
  | hedged | 1,707 | 39,059 | 5.69 | 130.20 |

- **Labels.** One plain-words question per dimension (universal, D-025), with no score and no marker shown. Five
  sentences of one dimension per call, no context, temperature 0, at most 3 attempts. Positive = both models said yes;
  negative = both said no.
- **Scores.** (a) M = (H - L) / (H + L + 1). (b) The stored direction score. (c) `epistemic_support.full_probe` on the
  full vectors: 10 folds of whole documents, ridge penalty chosen in 5 inner document folds, probe trained unweighted.
  (d) The same probe with M added as a column. Pair sentences found in the sample: 0 in each dimension.
- **Reading.** Gains are weighted AUC differences, with 95 % intervals from a 2,000-draw document bootstrap over the
  fixed held-out scores. The kill threshold is 0.05. A dimension needed at least 60 per class; every dimension met that.

## Deviations

None. One freeze and one run. No prompt, sample or rule was changed after the freeze.

## What this does not show

- Nothing about expert judgment. The labels are two LLMs' reading of a one-line definition. Kappa runs from 0.74 to 0.82.
- The headline gain over the word list depends on the frozen weighting. In this population most sentences have no
  word-list hit, and the word list cannot rank them. "Keep" means the direction ranks the unmarked sentences better than
  a constant does. It does not mean the direction beats the word list where the word list fires: unweighted, it does not.
- Probe figures are fitted on about 520 to 545 labels per dimension. They are a yardstick for one linear probe, not a
  bound. The probe was not weighted when it was trained.
- No gate, page or threshold changes from this record.
