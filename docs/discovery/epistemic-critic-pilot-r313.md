# EP-05 critic pilot (R313/A48): two LLM critics on 400 claim units, and the EP-23 reading

**LLM-built.** Both critics are LLMs (MiniMax-M3 and deepseek-v4-flash, D-019 cloud trial models). The sample, the
prompt, the reading rule and this record were made by an LLM executor. **Nothing here is an expert judgment.** No
expert read any label. Counts only: no sentence, heading, title or document name of the corpus appears here.

## Result

- **The two critics agree only fairly, less than expected.** On all 400 items: raw agreement 0.608 (0.557 to 0.660),
  Cohen's kappa 0.345 (0.278 to 0.415). Expected before any label: raw 0.65, kappa 0.40. Both observed values sit
  just under the expectation, and the expected values lie inside or at the edge of the intervals.
- **They disagree mostly in one direction.** In 102 items MiniMax-M3 says grounds given and deepseek-v4-flash says
  not given; the reverse happens 19 times. deepseek-v4-flash marks 192 of 400 as "grounds not given", MiniMax-M3 80.
- **The agreed set is large enough to read** (218 items: 59 agreed "grounds not given" in 25 documents, 159 agreed
  "grounds given" in 32 documents; limit 50 in 10 documents).
- **Ceiling: helps** on 9 of 10 fold-seed pairs. A probe on the masked vectors predicts the agreed "grounds not
  given" better than the baseline (gain 0.076 to 0.118) and adds 0.050 to 0.102 to the sixteen surface cues.
  So this label can show a gain, unlike the citation-mark label of EP-23 (ceiling not decided there).
- **No single score of the four helps.** Obligation (word list) and hedged (word list): **no gain**. General vs
  particular and attribution frame: **not decided**.

## What this means under the stopping rule (D-029)

Planner's reading, added after audit 1 of this record; no figure changed.

- **This is not the T4 reading.** D-029 reads test T4 on the anchor run with the surface-cue rival (EP-31, still
  running). This pilot is a second outside label of a different kind: the agreement of two LLM critics (kappa
  0.345) on 218 items. It is shown beside T4 and does not replace it.
- **General vs particular and the attribution frame stay provisional detectors.** "Not decided" neither passes
  nor fails them on this label. The ceiling's "helps" is a statement about the label and the full vectors; it is
  not a pass for any dimension.
- **Obligation and hedging (word lists).** Under T4's wording, "no gain" beside a ceiling that helps would park a
  dimension. Both are already kept as marker scores only, with their directions parked and outside the G-01
  claim, so no outcome changes. For EP-06 the pilot adds one fact: on this label the two word lists do not help
  to tell a claim whose grounds are missing. Whether they stay in the product remains the operator's question in
  EP-06; this record does not answer it.

## Freeze and commands

One freeze, before any label: 2026-12-05T09:56:59+0000, SHA-256 of `freeze.json`
`a39feacae8721c2e873b9ae82835beb0d40a89a42f94018a094ab9ecd2f87bc4`, sample hash
`19a908dddef70e69863b09fdb207783e39f6a30147cb2bdd6b4babb38e641091`, made with this branch's
`experiments/epistemic_critic.py` (the file hash in the freeze equals the committed file). The freeze holds the
prompt text (version 1) and its hash, both model ids, temperature 0, the label set {grounds_given,
grounds_not_given, not_a_claim}, the expected agreement with its reason, and the EP-23 plan: four rows read
(general_particular, attribution_frame, obligation word list, hedged word list), the ceiling first, lexicon 6, the
sixteen cues of `epistemic_anchor.CUES`, the ten fold-seed pairs (201/301 to 210/310) of `epistemic_support`, share
0.80, the "too few" limit, and an expected reading per row. No second freeze.

All commands from the branch checkout, `nice -n 15`, 2 threads (gate: 1), in the foreground, UTC 2026-12-05.

| Step | Command | Time |
| --- | --- | --- |
| premise | one smoke call per model, a synthetic non-corpus sentence; both answered | ended 09:52:34, under 5 s each |
| sample | `python -m experiments.epistemic_critic sample --out OUT --anchor anchor-r313 --support support-r313 --converted epistemic-corpus-v2/converted --pairs experiments/data/epistemic_contrast/ep17 --pair-vectors epistemic-dims/ep17` | 09:55:53 to 09:56:51 |
| freeze | `... freeze --out OUT --prior-calls 2` | 09:56:59 |
| label | `... label --out OUT` (4 workers) | 09:57:05 to 10:05:12 |
| label, resumed | same command, after one item failed all its attempts | 10:05:20 to 10:05:38 |
| report | `... report --out OUT`, three runs under a 10-minute limit; each fit kept in `fits.json` | 10:05:45 to 10:33:01 |

`OUT` is `/work/embed-write/output/epistemic-critic/r313-pilot/` (gitignored; sample, raw replies, fits, results).
Peak memory of sample and report: about 90 MB.

## Calls

828 calls in all, under the cap of 900: 2 smoke calls before the freeze, 826 by `label`. deepseek-v4-flash: 400
calls, 400 replies, no failure. MiniMax-M3: 426 calls, 400 replies, 26 failed attempts (17 transport failures, 9
truncated or empty replies), retried within the bound of 3 attempts per item and run; one item failed all 3 and was answered
on the resumed run, 5 attempts in all for that item (inside the 426). Every reply parsed to one label; none unparsed. Every reply ended with finish reason "stop".

## Agreement

Population: the 400 sampled units. Metric: raw agreement and Cohen's kappa over the three labels; 95 % interval
from 1,000 draws of whole documents (35 documents), seed 7305. Reference: each critic against the other. Built by:
two LLM critics.

| Label | MiniMax-M3 | deepseek-v4-flash |
| --- | --- | --- |
| grounds_given | 261 | 181 |
| grounds_not_given | 80 | 192 |
| not_a_claim | 59 | 27 |

| MiniMax-M3 \ deepseek-v4-flash | grounds_given | grounds_not_given | not_a_claim |
| --- | --- | --- | --- |
| grounds_given | 159 | 102 | 0 |
| grounds_not_given | 19 | 59 | 2 |
| not_a_claim | 3 | 31 | 25 |

| Figure | Read | Expected before |
| --- | --- | --- |
| Raw agreement | 0.608 (0.557 to 0.660) | 0.65 |
| Cohen's kappa | 0.345 (0.278 to 0.415) | 0.40 |

## EP-23 reading on the agreed items (in the shape of "Second check")

Population: the 218 items both critics give the same verdict on a claim (59 grounds not given, 159 grounds given;
34 documents); the 25 items both call not_a_claim are left out, as the freeze defines. Metric: held-out AUC for "grounds not given", folds of whole documents, gains with 95 % document
bootstrap intervals, the three readings of `epistemic_anchor` per fold-seed pair, a row reads what 80 % of the 10
pairs give. Reference: the baseline (log words of the masked text, place and its square, area) and baseline with
the sixteen surface cues; also random directions and marker scores. Built by: label LLM-built (two critics),
vectors BAAI/bge-m3 local (stored masked vectors of anchor-r313 and support-r313), directions from the tracked ep17
pairs (LLM-built), word lists of lexicon 6 (LLM-built). On the first pair, baseline AUC 0.607 and baseline with cues
0.631 (0.523 to 0.725).

| Row | Helps / no gain / not decided of 10 | Rule met without the cues | Gain over baseline, range over seeds | Added to cues, range | Reading | Expected before |
| --- | --- | --- | --- | --- | --- | --- |
| ceiling, full vectors | 9 / 0 / 1 | 9 of 10 | 0.076 to 0.118 | 0.050 to 0.102 | helps | not decided |
| general_particular | 0 / 0 / 10 | 0 | -0.002 to 0.011 | 0.006 to 0.022 | not decided | not decided |
| attribution_frame | 0 / 1 / 9 | 0 | -0.007 to 0.010 | -0.009 to 0.005 | not decided | not decided |
| obligation (word list) | 0 / 10 / 0 | 0 | -0.013 to -0.003 | -0.014 to -0.008 | no gain | not decided |
| hedged (word list) | 0 / 9 / 1 | 0 | -0.021 to -0.003 | -0.014 to -0.002 | no gain | not decided |

Rows read: 4 (and the ceiling), no correction for their number. "No gain" stands without a note because the ceiling
helps: this label can show a gain, and these two scores do not add one.

**Expected vs read.** Agreement came out a little under the expectation. The ceiling was expected "not decided" and
reads "helps": the critics' verdict, unlike the authors' citation marks, is something the masked vectors predict
beyond surface cues. The two word lists were expected "not decided" and read "no gain". General and frame read as
expected.

## Method, as frozen

- **Population.** Version-2 frame units the anchor run keeps (not a repeat, not excluded by its mask rules, at least
  4 words) whose masked text has a stored vector in anchor-r313 (5,277 texts) or support-r313 (4,988): 10,268 units
  in 45 documents. Units without a stored vector were not sampled, so all four scores exist for every item. This
  population over-represents sentences with a citation mark and documents whose authors use marks.
- **Draw.** Seed 7305; one permutation of the population, taken in order, skipping a unit whose document already
  has 20 (5 % of 400). 400 units in 35 documents, at most 20 per document; 199 with an anchor vector, 201 with a
  support vector.
- **Neighbourhood.** Up to 3 units before and after in the same document under the same heading. Paragraphs were
  not used: support-r313 recovered them for only 14.1 % of the sentences, and its own reach is 2 sentences under the
  same heading. The critic sees the unmasked text with the claim marked; the scores are of the masked text.
- **Critics.** One prompt, temperature 0, one answered call per item and model, at most 3 attempts per item,
  append-only log keyed by item and prompt hash.
- **Ceiling.** `epistemic_support.full_probe` (nested ridge penalty) with the baseline, and with baseline and cues,
  judged by `epistemic_support.judge` against baseline, random directions (2 columns, 20 draws), the four lexicon-6
  marker scores and the cues.
- **Rows.** Each score alone with the baseline (`judge_score`) against the baseline, one random direction, its own
  lexicon-6 marker score and the cues. For the two word-list rows the score is the marker score, so the marker
  rival is the baseline itself; that condition reduces to the baseline one.

## What this does not show

- Not the G-02 critic configuration: two cloud trial models with one short prompt, not the critic the product
  would use. A different model or prompt may label differently.
- Not an expert judgment, and not critic accuracy: no expert read any label. Agreement between two LLMs is not
  correctness; the agreed set keeps what both models see the same way, including shared errors.
- Version-2 frame only, and a seeded sample of 400 from a population tilted towards marked sentences and
  mark-using documents; 218 agreed items in 34 documents.
- The ceiling's "helps" says the label is learnable from the vectors, not which property the probe uses; it may be
  topic or section rather than grounding.
- No single score was shown to help, and "not decided" for general and frame says nothing against them. "No gain"
  for the two word lists is for this label on this sample only.
- No G-01 threshold, no operator page, no example sentence.

## Deviations and residuals

- Two smoke calls before the freeze count towards the 900 (recorded in the freeze as prior calls).
- `label` was resumed once to answer the one item that had failed all three attempts (2 more calls).
- Word-list rows: the marker rival is replaced by the baseline (above).
- Neighbourhood by heading, not paragraph (above).
- `report` ran in three parts under a 10-minute command limit (decided during the run, after the labels; no
  setting changed); the fits of earlier parts were reused from
  `fits.json` of the same freeze.
- Connection: `experiments/epistemic_critic.py` is unwired by design (EP-05 pilot); row EP-05 wires any follow-up.
