# PL-08: re-read of PL-07's items, word rule and careful reader (R313/A120)

LLM-built stand-in re-read by the two D-019 trial readers (MiniMax-M3, thinking left on; deepseek-v4-flash). No expert
judgment. Counts and figures only; the items, prompt and raw replies are private in `output/moves/pl08-r313/`.

## Freeze (committed before any provider call)

- Module and tests committed at `5f1400a` before `check` and `freeze`; the module docstring fixes every open choice.
  Module sha256 `379ebc544220a3434b0646c9a5acec708c26462397362b9f0cb316ee5c61031e`.
- `check`: PL-07's sample.jsonl, development.jsonl and labels.jsonl matched the pinned sha256; PL-07's labels read
  with its frozen prompt hash give its eight counts (39, 7, 40, 7, 47, 13, 42, 11). All 248 items matched exactly one
  source paragraph and the marked text gives back the frozen own paragraph. Sentence opens its paragraph: N candidates
  25, W candidates 24, N controls 13, W controls 16, development 1.
- sha256: items.jsonl `ad9419b22a49e12a27498094a9a47290823947ef3a0bf5f312315cbd122e5a67`; development.jsonl
  `4bc540058f53ff2ad6f0c9edeabfc6091b235faa0a3958b36ecf4bff2fe00fd0`; check.json
  `9354609677db332d040259a6c307e6de7d558abdcafb2577b1904b8867d43e58`; prompt (with parse rule)
  `95558bcf816dc17757b8012acdf75a8b2c4d0f91c6428b00d83c74aee49ea0a8`; freeze.json
  `2c1235988cc9e2024a6eb9731c8b0827a9af6874e3381e192f4ba692375c3230`.

## Run

- Smoke: 17 of 24 attempts (1 error, MiniMax invalid content); parsed 8 of 8 (MiniMax), 8 of 8 (DeepSeek); passed.
- Main read: 507 of 800 attempts, cap not reached; 476 of 480 item-reader pairs answered, 0 unparsed replies; 31
  errors, all MiniMax (22 cut at the 4,096-token budget, 9 invalid content). Unanswered: MiniMax 2 W candidates and
  2 W controls (3.3 % each); otherwise 0. No "cannot tell" from either reader. No resamples dropped.
- results.json sha256 `5550611485d94169d1b8fe12f9e9867390469b1b96555ef4829b35c01c10f7d5`.

## Reading

Label for both: LLM-built stand-in re-read of PL-07's 60 candidates, one draw; no expert judgment; the operator's
marks outrank it. Arm 2, careful reader; intervals 95 %, 65 documents, 2,000 resamples (`default_rng(20261209)`).

| Score | Reader | Candidates' rival rate | Controls' rival rate | Difference [95 % CI] |
| --- | --- | --- | --- | --- |
| N | MiniMax | 10/60 = 0.167 | 1/60 = 0.017 | 0.150 [0.040, 0.278] |
| N | DeepSeek | 20/60 = 0.333 | 6/60 = 0.100 | 0.233 [0.098, 0.362] |
| W | MiniMax | 7/60 = 0.117 | 1/60 = 0.017 | 0.100 [0.007, 0.203] |
| W | DeepSeek | 19/60 = 0.317 | 8/60 = 0.133 | 0.183 [0.030, 0.326] |

- **The neighbour list (N): careful readers agree weakly.** Both lower ends above 0; MiniMax's candidate rate 0.167
  is under 0.25.
- **The document-wide list (W): careful readers agree weakly.** Both lower ends above 0; MiniMax's candidate rate
  0.117 is under 0.25.

Word rule (Arm 1), beside each score, not changing it:

| Score | Candidates (cannot tell) | Controls (cannot tell) | Difference [95 % CI] | Reading |
| --- | --- | --- | --- | --- |
| N | 50/60 = 0.833 (5) | 7/60 = 0.117 (9) | 0.717 [0.586, 0.842] | words alone give the contrast |
| W | 47/60 = 0.783 (8) | 31/60 = 0.517 (8) | 0.267 [0.110, 0.409] | words alone give the contrast |

Rule agreement with PL-07's readers on the three-way answer: MiniMax 159/240 = 0.662; DeepSeek 153/240 = 0.637.

## Beyond words, beside, deciding nothing

- Items where the rule does not name the other paragraph: N candidates 10, N controls 53, W candidates 13, W controls
  29. Every reader and score: "cannot tell at this size" (under 30 candidates). Counts (candidates; controls), N then
  W: PL-07 MiniMax 0/10, 4/53; 8/13, 3/29. PL-07 DeepSeek 2/10, 4/53; 7/13, 1/29. Arm 2 MiniMax 0/10, 0/53; 0/13,
  1/29. Arm 2 DeepSeek 0/10, 5/53; 4/13, 2/29.
- Complementary stratum (the rule names the other paragraph): N candidates 50, controls 7 ("cannot tell at this size"
  for every reader; candidates PL-07 39/50, 38/50, Arm 2 10/50, 20/50). W candidates 47, controls 31: PL-07 MiniMax
  39/47 vs 10/31, 0.507 [0.304, 0.692]; PL-07 DeepSeek 35/47 vs 10/31, 0.422 [0.245, 0.588]; Arm 2 MiniMax 7/47 vs
  0/31, 0.149 [0.048, 0.270]; Arm 2 DeepSeek 15/47 vs 6/31, 0.126 [−0.062, 0.308].
- PL-07's rival answers kept by Arm 2 (same reader), N cand / W cand / N ctrl / W ctrl: MiniMax 8/39, 7/47, 1/7,
  0/13; DeepSeek 17/40, 18/42, 3/7, 4/11.
- Share of A, MiniMax / DeepSeek: N candidates 0.600 / 0.500; W candidates 0.517 / 0.483; N controls 0.483 / 0.467;
  W controls 0.500 / 0.467.
- Rival rate own first / own second, MiniMax; DeepSeek: N candidates 0.067 / 0.267; 0.333 / 0.333. W candidates
  0.100 / 0.133; 0.333 / 0.300. N controls 0.033 / 0.000; 0.133 / 0.067. W controls 0.033 / 0.000; 0.167 / 0.100.
- First-sentence / interior (items): N candidates (25/35) MiniMax 0.240 / 0.114, DeepSeek 0.400 / 0.286; W
  candidates (24/36) 0.125 / 0.111, 0.208 / 0.389; N controls (13/47) 0.077 / 0.000, 0.154 / 0.085; W controls
  (16/44) 0.062 / 0.000, 0.188 / 0.114.
- Cannot tell 0 everywhere; unanswered as in Run.
- Kappa between Arm 2's readers (both answered): N candidates 0.467 [0.210, 0.705] (60); W candidates 0.518 [0.304,
  0.726] (58); N controls 0.833 [0.683, 0.959] (60); W controls 0.724 [0.560, 0.876] (58).

## Limits (the row's words)

LLM readers, not people, and not shown to judge placement (no figure on plants); the prompt invites reasoning but the
reader's reasoning is not checked; the marker gives the own paragraph a visible gap, which may favour it, the opposite
bias to PL-07's; the controls are the lower half of the score; the same 240 items already read once, by different
prompts; showable sentences only; one draw; function words of 3 letters or more count as shared words; the reading per
score does not separate the careful readers from word matching: "careful readers agree with the list" can hold while
their answers follow shared words; only the beyond-words figures bear on that, they decide nothing, and under N the
audit's count (the rule favours the other paragraph for 51 of 60 candidates) leaves about 9 candidates there, so N is
expected to read "cannot tell at this size"; Arm 1 runs on items and answers that already exist and the audit computed
a near-identical rule, so its reading is a re-derivation, not a test fixed before its data; "the agreement does not
survive a careful reader" means not shown at 60 against 60, not shown absent; a true difference of about 0.1 would
usually read so. Thresholds were set with PL-07's figures and its audit's in view, which is why the reading asks for
each reader alone and keeps PL-07's bars; 0.25 is PL-07's bar. A strong-model audit recomputes the reading from the
private replies before it is reported (D-023); not yet run.
