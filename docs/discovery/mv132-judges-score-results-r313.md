# MV-132: what two outside judges say beside the two local readers

> **Standing (D-138):** LLM-built and provisional; public text only. No expert or operator judged a label. It decides nothing about the wording: M stays (D-152).

- **Row and lane:** MV-132, the one score, lane `R313/A606`, Claude Code CLI, Claude Opus 5.5, pinned base `8bae85e11a078e650ef37176a66d7311932c0520`.
- **Frozen by:** [the second freeze](mv132-second-trial-r313.md), command 9, and [the first one](mv132-outside-judges-r313.md). `verify-freeze` of both modules was ok before the score. No frozen file was changed.
- **Stored result:** `output/moves/mv132-r313/second/results.json` (private folder), sha256 `32d779a43e5db2eeae4fb0c3468e96c5c18e19c757c1ede53581a41b1704b8db`.
- **Earlier steps:** [first admission](mv132-outside-judges-results-r313.md), [second trial and reading](mv132-second-trial-results-r313.md), [local re-read](mv132-local-reread-results-r313.md).

**Result: a panel of two, MiniMax-M3 and Kimi.**

- **No difference between the wordings is shown.** Agreement of the judges with the local readers is 0.628 under P, 0.659 under M and 0.678 under C. On the sentences with a role under both, C is 0.045 above P, but the interval (-0.023 to 0.112) includes 0. For M against P and for M against C the panel has no figure.
- **Where Gemma and Qwen differ, both judges side with Qwen more often:** 20 of 40 sentences, against 8 for Gemma. In use one, where two sentences of the question differ, it was 12 and 5 of the same 40.
- **Judges almost never see two functions in a disputed sentence:** 1 of 40 for each.
- **The judges are steady enough to compare groups of sentences, not to settle a single one.** Under M about a quarter of the sentences did not get the same answer three times.

## 1. Which end applies, and why

The stored end is "a panel of two": two judges passed all three checks of admission and none was lost.

| Check | Bar | MiniMax | Kimi | DeepSeek |
| --- | --- | --- | --- | --- |
| Trial: parsed replies | 15 of 16 | 16 | 16 | 13, failed |
| Rule check: right of 84 | 0.85 | 79 (0.940) | 80 (0.952) | not asked |
| Repeat check: share equal, of 60 sentences | 0.88 | 0.883 | 0.917 | not asked |
| Used | | yes | yes | no |

MV-127 is stored as ended with status "frozen" and wording M. No `--ruling`, `--close` or `--lost` was given. C2 was never read by a judge.

## 2. How many answers, and how steady

Use one: 200 public sentences in 40 documents, three reads for each wording. Two equal reads give the role. Three different ones give none.

| Judge | Wording | Sentences with a role | All three reads equal | Two of three | Three different |
| --- | --- | ---: | ---: | ---: | ---: |
| MiniMax | P | 194 of 200 (0.970) | 145 (0.725) | 49 | 6 |
| MiniMax | M | 195 of 200 (0.975) | 147 (0.735) | 48 | 5 |
| MiniMax | C | 197 of 200 (0.985) | 153 (0.765) | 44 | 3 |
| Kimi | P | 197 of 200 (0.985) | 162 (0.810) | 35 | 3 |
| Kimi | M | 196 of 200 (0.980) | 156 (0.780) | 40 | 4 |
| Kimi | C | 197 of 200 (0.985) | 163 (0.815) | 34 | 3 |

- Every one of the 1,800 reads of each judge gave an answer (own count). A missing role always means three different answers.
- **This is not the repeat check.** That one compared two votes on other sentences. The same question was not voted on twice. 75 of these sentences were also voted on in use two, where two sentences of the question differ. On the 40 disputed ones the vote was the same for 31 (MiniMax) and 27 (Kimi), on the 35 others for 30 each (own count, not frozen).

## 3. Use one: agreement under P, M and C

Cohen's kappa with a 95 % interval from whole documents, then the number of sentences. Rounded to three decimals; section 9 has the stored digits.

| Pair | P | M | C |
| --- | ---: | ---: | ---: |
| MiniMax with Gemma | 0.611 (0.540 to 0.675), 194 | 0.616 (0.540 to 0.690), 195 | 0.672 (0.606 to 0.733), 197 |
| MiniMax with Qwen | 0.632 (0.546 to 0.711), 193 | 0.701 (0.629 to 0.768), 194 | 0.715 (0.631 to 0.789), 196 |
| Kimi with Gemma | 0.582 (0.508 to 0.655), 197 | 0.616 (0.532 to 0.696), 196 | 0.646 (0.565 to 0.715), 197 |
| Kimi with Qwen | 0.643 (0.558 to 0.719), 196 | 0.675 (0.583 to 0.756), 195 | 0.665 (0.584 to 0.740), 196 |
| Mean of these four | 0.628 (0.563 to 0.691), 190 | 0.659 (0.596 to 0.721), 190 | 0.678 (0.612 to 0.737), 194 |
| MiniMax with Kimi | 0.676 (0.599 to 0.750), 191 | 0.642 (0.550 to 0.729), 191 | 0.692 (0.614 to 0.763), 195 |
| Beside: Gemma with Qwen | 0.624 (0.547 to 0.701), 199 | 0.671 (0.592 to 0.745), 199 | 0.668 (0.595 to 0.735), 199 |

The columns rest on slightly different sentences. The fair comparison is on the same ones:

| Pair | M minus P | C minus P |
| --- | ---: | ---: |
| MiniMax with Gemma | not measured | +0.065 (-0.008 to +0.140), 191 |
| MiniMax with Qwen | not measured | +0.070 (-0.026 to +0.164), 190 |
| Kimi with Gemma | +0.030 (-0.031 to +0.092), 193 | +0.060 (-0.019 to +0.137), 194 |
| Kimi with Qwen | +0.023 (-0.043 to +0.086), 192 | +0.018 (-0.065 to +0.097), 193 |
| Mean of these four | not measured | +0.045 (-0.023 to +0.112), 185 |
| MiniMax with Kimi | not measured | +0.005 (-0.093 to +0.094), 186 |
| Beside: Gemma with Qwen | +0.047 (-0.015 to +0.113), 199 | +0.044 (-0.041 to +0.128), 199 |

- **Every measured difference reads "cannot tell" in the stored result.**
- **Why M against P is missing for four rows:** D-145 asks for a role under both wordings on 95 % of the 200 sentences, so 190. MiniMax has 189. One sentence more and there would be a figure. The rule is applied as frozen.
- **The module gives no figure for M against C,** and none for the panel with Gemma alone or with Qwen alone. The mean of the four pairs is its panel figure.
- **The judges agree with the local readers about as well as these agree with each other.** Under M that is 0.659 against 0.671. No interval for this gap is stored.

**Do the judges favour C?**

- All measured differences of C against P are above 0, and the means are highest under C. None is shown to be real.
- What it can mean: it points the same way as MV-127's round 1, where Gemma and Qwen agreed better under C than under P.
- What it cannot mean: that C is the better wording. Higher agreement is not correctness. D-148 also warns that, in a worst case, all of C's gain there came from sentences that became background for both readers. Whether that holds for the judges was not measured.
- It changes nothing. MV-127's own rule has chosen M (D-152).

## 4. Use two: the sentences on which Gemma and Qwen differ

40 sentences on which the local readers differ and 40 on which they agree, in 25 documents, under wording M. "Two functions" and "unclear" were allowed answers.

| Sentences on which the local readers differ | MiniMax | Kimi | Both judges the same |
| --- | ---: | ---: | ---: |
| Qwen's role | 22 | 24 | 20 |
| Gemma's role | 11 | 9 | 8 |
| Another role | 6 | 5 | 2 |
| Two functions, the two local roles | 1 | 1 | 1 |
| Three different answers | 0 | 1 | 0 |
| Judges differ | | | 9 |

| Sentences on which the local readers agree | MiniMax | Kimi | Both judges the same |
| --- | ---: | ---: | ---: |
| The role both local readers gave | 35 | 33 | 32 |
| Another role | 5 | 6 | 4 |
| Two functions, others | 0 | 1 | 0 |
| Judges differ | | | 4 |

**By pair of roles.** The stored result does not split the sides by role, as the packet expected. This table is this lane's own count from the same answers, made after the score and not frozen. Its totals equal the stored ones.

| The two local roles | Sentences | MiniMax: Qwen / Gemma / other answer | Kimi: Qwen / Gemma / other answer | Both judges: Qwen / Gemma |
| --- | ---: | ---: | ---: | ---: |
| `explain_mechanism_or_cause` / `provide_background_or_context` | 5 | 4 / 0 / 1 | 4 / 1 / 0 | 4 / 0 |
| `explain_mechanism_or_cause` / `report_finding_or_observation` | 4 | 2 / 2 / 0 | 3 / 1 / 0 | 2 / 1 |
| `compare_or_contrast` / `provide_background_or_context` | 3 | 2 / 1 / 0 | 2 / 1 / 0 | 2 / 1 |
| `define_or_classify` / `provide_background_or_context` | 3 | 1 / 1 / 1 | 1 / 1 / 1 | 1 / 1 |
| `describe_method_or_procedure` / `provide_background_or_context` | 3 | 1 / 2 / 0 | 1 / 1 / 1 | 1 / 1 |
| `explain_mechanism_or_cause` / `state_limitation_or_caveat` | 3 | 2 / 1 / 0 | 2 / 1 / 0 | 2 / 1 |
| the 12 other pairs together | 19 | 10 / 4 / 5 | 11 / 3 / 5 | 8 / 3 |
| All | 40 | 22 / 11 / 7 | 24 / 9 / 7 | 20 / 8 |

- **The largest pair is explanation against background.** In all 5 Gemma says background and Qwen explanation. Both judges choose explanation in 4.
- Every other pair has at most 4 sentences. Nothing can be concluded for a single pair.
- **Siding with Qwen does not show that Qwen is right.** The models may share errors, and no interval for the sides is stored.
- **Part of it may be how the text was cut.** The local readers read chunks of sentences, the judges one sentence in its whole section. Under wording P, moved chunk limits alone changed 13 % of Gemma's and 8 % of Qwen's roles.

**Two functions.** The share on disputed minus agreed sentences is 0.025 for MiniMax (0.000 to 0.075) and 0.000 for Kimi (-0.071 to 0.071). So this gives no sign that readers differ because a sentence does two things. The instruction to take the first role that fits may hold the answer down.

## 5. How often there is no panel answer

Two judges are no majority. Where they differ, the panel says nothing.

| | Judges differ | Of |
| --- | ---: | ---: |
| Use one, P (own count) | 51 | 191 |
| Use one, M (own count) | 56 | 191 |
| Use one, C (own count) | 48 | 195 |
| Use two, local readers differ (stored) | 9 | 40 |
| Use two, local readers agree (stored) | 4 | 40 |

- Use one counts only sentences on which both judges have a role.
- **The stored counts of use two are one too low in each group.** The module compares kinds of answer, and twice both judges gave "another role" but not the same one. By the answer itself they differ on 10 and 5 of 40 (own count).

## 6. Requests, replies and cost

| | MiniMax | Kimi | DeepSeek, second trial |
| --- | ---: | ---: | ---: |
| Reply limit in tokens | 128 | 1024 | 1024 |
| Requests | 2,669 | 2,673 | 16 |
| Http 429 | 0 | 0 | 0 |
| Replies cut at the limit | 0 | 0 | 2 |
| Replies longer than 128 tokens | 0 | 2 | 3 |
| Input tokens | 15,594,152 | 15,288,247 | 91,732 |
| of these from the cache | 13,488,263 | 11,887,356 | 90,752 |
| Output tokens | 21,986 | 27,915 | 3,095 |
| USD | 1.467446 | 5.244483 | 0.017543 |

- The row "cut" is counted from the two ledgers; the others are stored.
- **Total: 6.810776 USD,** 1.548750 in the first ledger and 5.262026 in the second. By phase: admission 1.440822, use one 4.664794, use two 0.705160.
- The first ledger also holds the first trials of DeepSeek and Kimi, 16 requests each, which the table leaves out.
- Kimi's two long replies were in use two. One of its 240 reads there ended without a usable answer after three attempts.
- This lane sent no request: 0.00 USD.

## 7. What it means for MV-130 and MV-131

**Is an outside judge steady enough? For comparing groups of sentences, yes, with limits. For a verdict on one sentence, no.**

- **The bar was passed narrowly.** MiniMax's repeat share is exactly at it (53 of 60). The freeze says that a judge with a true share of 0.84 passes in 24 % of cases.
- **Both had fewer equal reads on the hard cases, which are what MV-131 is about; the sample is too small to show it for MiniMax.** Under M in use one, all three reads were equal on these shares (own count, not frozen):

| | The 40 disputed sentences of use two | The other 160 |
| --- | ---: | ---: |
| MiniMax | 26 (0.650) | 121 (0.756) |
| Kimi | 24 (0.600) | 132 (0.825) |

- **MV-131:** a judge can be the held-back reader that compares two ways of asking over many sentences, with three reads and an interval, but only after a repeat check of its own on hard sentences: there the vote changed on 9 (MiniMax) and 13 (Kimi) of 40 when two sentences of the question changed. Here 200 sentences gave an interval of about 0.07 to each side, so a smaller difference needs more sentences. "Three different answers" and "judges differ" must stay allowed results.
- **MV-130 asks another question,** whether grounds are stated. Steadiness on roles does not carry over. It needs an admission check of its own.
- **Probably only MiniMax is left by then.** Kimi's provider plans to retire `kimi-k2.6` by the end of December 2026. One judge is reported alone and is no panel.
- Only public text: nothing private may be sent.

## 8. What this does not show

- **Steadiness and agreement are not correctness.** Models may share errors, and no person judged a label.
- **Kimi was admitted under a rule made after its first failure,** before any of its labels had been seen. DeepSeek is out, for the form of its replies; this says nothing about how well it labels.
- **The two judges had different reply limits.** No reply of either was cut.
- **Judges and local readers were asked differently:** one sentence against a chunk, three reads against one.
- **The two uses are not independent.** 75 of the 80 sentences of use two are also in use one, all 40 disputed ones among them.
- **arXiv and Gutenberg are not given apart.** The module has no such figure. The 200 sentences are 150 from arXiv and 50 from Gutenberg (own count).
- Nothing is said about private text.

## 9. Stored figures of use one

Kappa, or the difference of two kappas, with the ends of its interval, as stored.

| Pair | Figure | Sentences | Value | Lower | Upper |
| --- | --- | ---: | ---: | ---: | ---: |
| MiniMax with Gemma | P alone | 194 | 0.610702 | 0.540082 | 0.675465 |
| MiniMax with Gemma | M alone | 195 | 0.615886 | 0.540234 | 0.689695 |
| MiniMax with Gemma | C alone | 197 | 0.671688 | 0.605521 | 0.733248 |
| MiniMax with Qwen | P alone | 193 | 0.632345 | 0.546287 | 0.710698 |
| MiniMax with Qwen | M alone | 194 | 0.700944 | 0.628879 | 0.767628 |
| MiniMax with Qwen | C alone | 196 | 0.715401 | 0.630503 | 0.788562 |
| Kimi with Gemma | P alone | 197 | 0.581767 | 0.507587 | 0.655243 |
| Kimi with Gemma | M alone | 196 | 0.615711 | 0.531762 | 0.695597 |
| Kimi with Gemma | C alone | 197 | 0.646286 | 0.565402 | 0.714515 |
| Kimi with Qwen | P alone | 196 | 0.642516 | 0.557789 | 0.719328 |
| Kimi with Qwen | M alone | 195 | 0.675489 | 0.582873 | 0.756247 |
| Kimi with Qwen | C alone | 196 | 0.665108 | 0.584365 | 0.740066 |
| Mean of these four | P alone | 190 | 0.628382 | 0.562983 | 0.691136 |
| Mean of these four | M alone | 190 | 0.659497 | 0.595613 | 0.721108 |
| Mean of these four | C alone | 194 | 0.678059 | 0.612225 | 0.737374 |
| MiniMax with Kimi | P alone | 191 | 0.676174 | 0.598932 | 0.749721 |
| MiniMax with Kimi | M alone | 191 | 0.641951 | 0.550234 | 0.729021 |
| MiniMax with Kimi | C alone | 195 | 0.692419 | 0.614035 | 0.762671 |
| Beside: Gemma with Qwen | P alone | 199 | 0.624414 | 0.546775 | 0.70106 |
| Beside: Gemma with Qwen | M alone | 199 | 0.670923 | 0.592405 | 0.744775 |
| Beside: Gemma with Qwen | C alone | 199 | 0.668396 | 0.595433 | 0.735169 |
| MiniMax with Gemma | C minus P | 191 | 0.065085 | -0.007573 | 0.139516 |
| MiniMax with Qwen | C minus P | 190 | 0.069938 | -0.026036 | 0.164118 |
| Kimi with Gemma | M minus P | 193 | 0.029885 | -0.031441 | 0.092057 |
| Kimi with Gemma | C minus P | 194 | 0.0602 | -0.018985 | 0.136934 |
| Kimi with Qwen | M minus P | 192 | 0.022985 | -0.04321 | 0.086258 |
| Kimi with Qwen | C minus P | 193 | 0.017713 | -0.064673 | 0.096897 |
| Mean of these four | C minus P | 185 | 0.04498 | -0.022991 | 0.111746 |
| MiniMax with Kimi | C minus P | 186 | 0.005411 | -0.092961 | 0.093551 |
| Beside: Gemma with Qwen | M minus P | 199 | 0.046509 | -0.015039 | 0.113094 |
| Beside: Gemma with Qwen | C minus P | 199 | 0.043982 | -0.04101 | 0.128375 |

## 10. Runs

| Step | Module | Lease | Exit |
| --- | --- | --- | --- |
| `verify-freeze` | first | `cf538a4bbe` | 0 |
| `verify-freeze` | second | `be278d1a74` | 0 |
| `score-uses` | second | `acf21f2f0d` | 0 |

The score was started once, after both checks were ok. `score-uses` of the first module was not run. CPU only.
