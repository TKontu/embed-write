# MV-133: what Claude Sonnet 5.5 says as an outside judge

> **Standing (D-138, D-147):** LLM-built and provisional; public and synthetic text only. No expert or operator judged a label. It decides nothing about the wording: M stays (D-152).

- **Row and lane:** MV-133, the one score, lane `R313/A607`, Claude Code CLI, Claude Opus 5.5, pinned base `73c5b774d9b33ba3dd097e29ddf8eec3d7f79d00`.
- **Frozen by:** [the freeze](mv133-claude-judge-r313.md), its last command. `verify-freeze` was ok before the score. No frozen file was changed.
- **Stored result:** `output/moves/mv133-r313/results.json` (private folder), sha256 `a916827d33a8d5a1ecee9ecfc6f0c6d6153c89dd8992ece8481e03646f8424b9`.
- **Earlier steps:** [admission and reading](mv133-claude-judge-results-r313.md), [MV-132's score](mv132-judges-score-results-r313.md).

**Result: "Sonnet is reported beside the others".**

- **Sonnet is steady.** In the repeat check 57 of 60 votes were equal. In use one all three reads were equal on 92 % of the sentences under M; for MiniMax it was 73.5 % and for Kimi 78 %.
- **Where Gemma and Qwen differ, Sonnet sides with Qwen more often:** 24 of 40 sentences, against 10 for Gemma. MV-132's two judges lean the same way. This does not show that Qwen is right.
- **No difference between the wordings is shown.** Every measured difference reads "cannot tell". Sonnet is not independent on this question: Claude Opus wrote the wording advice and Claude lanes wrote the candidates.
- **Haiku failed the repeat check by two sentences, and the two cut reads did not decide it.** It had 51 equal of 60 and needed 53.
- **For later rows:** Sonnet is the first outside judge to try in MV-131, for comparing two ways of asking over many sentences, after a repeat check of its own there. How steady it is on a window of two to four sentences, or in such a comparison, has not been measured: every read here had one target sentence. No judge is supported for a verdict on a single sentence, and none yet for MV-130.

## 1. Which end applies, and why

Sonnet passed all three checks of admission and finished both uses, so the freeze gives the end "Sonnet is reported beside the others". MV-127 is stored as ended with status "frozen" and wording M. MV-132's stored end is "a panel of two", with MiniMax and Kimi. Its file had the expected sha256, `32d779a43e5db2eeae4fb0c3468e96c5c18e19c757c1ede53581a41b1704b8db`, before the score and in it. No `--ruling`, `--close` or `--without-mv132` was given.

## 2. Admission: the figures that were sealed until now

| Check, wording C | Bar | Sonnet | Haiku |
| --- | --- | ---: | ---: |
| Trial: calls with a plain label, of 16 | 15 | 16 | 15 |
| Rule check, voted: right of 84 synthetic sentences | 0.85 | 82 (0.976) | 81 (0.964) |
| Beside: the nine 1(c) cases right | | 9 | 9 |
| Repeat check, voted: share equal, of 60 sentences | 0.88 | 0.950 | 0.850 |
| Beside: the same for single reads | | 0.933 | 0.796 |
| End | | admitted | failed |

For comparison, MiniMax repeated 0.883 and Kimi 0.917 of their votes on the same sentences.

**Did Haiku's two cut reads decide its failure? No** (own count from the stored answers):

- Both cut reads belong to one sentence, one in each set of three reads. That sentence counted as not equal.
- Had it been equal, Haiku would have had 52, still below 53.
- It could not have been equal. In the first set the two other reads were whole replies without a plain label, so there was no majority whatever the cut read had said.

**What did decide it:**

- 25 of Haiku's 360 reads in the repeat check have no label: the 2 cut ones and 23 whole replies without a plain label. They fall on 6 sentences.
- Of the 9 sentences that were not equal, 4 have no vote in either set, the cut one among them. On 3 Haiku gave two different roles, and on 2 one set had three different answers.
- So the form of the replies was enough to make the difference, but not the only cause: 4 of the 9 sentences have no vote, and on the other 5 the roles themselves changed. If two of the other three sentences without a vote had been answered and equal, Haiku would have passed. The freeze counts a whole reply without a plain label as the model's fault, so the failure stands.
- Why those replies held no label is not known: the program does not store their text. A new reading would be a decision of the planner's.

## 3. How many answers, and how steady

Use one: 200 public sentences in 40 documents, three reads for each wording. Two equal reads give the role.

| Sonnet, wording | Sentences with a role | All three reads equal | Two of three | Three different |
| --- | ---: | ---: | ---: | ---: |
| P | 200 of 200 | 177 (0.885) | 23 | 0 |
| M | 200 of 200 | 184 (0.920) | 16 | 0 |
| C | 199 of 200 | 185 (0.925) | 14 | 1 |

All 1,800 reads of use one and all 240 of use two gave an answer at the first request, with no error and no refusal.

**On the hard sentences** (own counts, not frozen; the figures of MiniMax and Kimi are those of MV-132's record, counted again):

| | Sonnet | MiniMax | Kimi |
| --- | ---: | ---: | ---: |
| Use one, M: all three reads equal, the 40 disputed sentences | 37 | 26 | 24 |
| Use one, M: all three reads equal, the other 160 | 147 | 121 | 132 |
| Same vote in use one (M) and use two, the 40 disputed | 31 | 31 | 27 |
| Same vote in use one (M) and use two, 35 agreed ones | 30 | 30 | 30 |

- **Within one question Sonnet had more equal reads than both judges under M.** On the disputed sentences its share was as large as on the others under M, but lower under P (32 of 40 against 145 of 160) and C (34 of 40 against 151 of 160). Neither drop is shown to be real (own count).
- **When two sentences of the question change, it is not.** Its vote changed on 9 of the 40 disputed sentences, as often as MiniMax's. Use two also allows "two functions" as an answer, which use one does not. This is not a repeat check: the same question was not voted on twice on these sentences.
- **Steadiness is not correctness.** Sonnet answers only at temperature 1, so the three reads do show how far its answers move.

## 4. Use one: agreement under P, M and C

> **Sonnet is not independent on which wording is better.** Claude Opus wrote the wording advice (D-133) and Claude lanes wrote the candidate wordings. This holds for every comparison of P, M and C in this section.

Cohen's kappa with a 95 % interval from whole documents, then the number of sentences. Rounded to three decimals; section 9 has the stored digits.

| Pair | P | M | C |
| --- | ---: | ---: | ---: |
| Sonnet with Gemma | 0.548 (0.458 to 0.632), 200 | 0.589 (0.505 to 0.669), 200 | 0.611 (0.529 to 0.684), 199 |
| Sonnet with Qwen | 0.753 (0.684 to 0.816), 199 | 0.746 (0.663 to 0.820), 199 | 0.710 (0.637 to 0.770), 198 |
| Mean of these two | 0.650 (0.578 to 0.714), 199 | 0.667 (0.596 to 0.734), 199 | 0.662 (0.596 to 0.720), 198 |
| Sonnet with MiniMax | 0.609 (0.523 to 0.686), 194 | 0.658 (0.580 to 0.726), 195 | 0.690 (0.604 to 0.764), 196 |
| Sonnet with Kimi | 0.637 (0.557 to 0.711), 197 | 0.634 (0.554 to 0.708), 196 | 0.641 (0.555 to 0.717), 196 |
| Beside: Gemma with Qwen | 0.624 (0.547 to 0.701), 199 | 0.671 (0.592 to 0.745), 199 | 0.668 (0.595 to 0.735), 199 |

The fair comparison of wordings is on the same sentences:

| Pair | M minus P | C minus P |
| --- | ---: | ---: |
| Sonnet with Gemma | +0.041 (-0.018 to +0.100), 200 | +0.059 (-0.001 to +0.121), 199 |
| Sonnet with Qwen | -0.007 (-0.072 to +0.057), 199 | -0.048 (-0.112 to +0.022), 198 |
| Mean of these two | +0.017 (-0.034 to +0.068), 199 | +0.009 (-0.042 to +0.060), 198 |
| Sonnet with MiniMax | not measured | +0.070 (-0.011 to +0.146), 190 |
| Sonnet with Kimi | -0.007 (-0.073 to +0.051), 193 | +0.001 (-0.064 to +0.067), 193 |
| Beside: Gemma with Qwen | +0.047 (-0.015 to +0.113), 199 | +0.044 (-0.041 to +0.128), 199 |

- **Every measured difference reads "cannot tell" in the stored result.** With Gemma the figures rise from P to C, with Qwen they fall. Neither is shown to be real, and Sonnet would not be an independent witness if it were.
- **One figure is missing:** for M against P with MiniMax, MiniMax has a role under both wordings on 189 sentences, and D-145 asks for 190.
- **The module gives no figure for M against C.**
- **Sonnet is closer to Qwen than to Gemma.** On the same sentences its kappa with Qwen is higher by 0.207 (0.131 to 0.286) under P, 0.159 (0.069 to 0.243) under M and 0.095 (0.028 to 0.166) under C (own count with the frozen way of drawing documents, not frozen).
- **With the two local readers together Sonnet agrees about as well as these agree with each other:** under M 0.667 against 0.671. No interval for this gap is stored.

## 5. Use two: whom Sonnet sides with

40 public sentences on which Gemma and Qwen differ and 40 on which they agree, in wording M, the same pairs as in MV-132. "Two functions" and "unclear" were allowed answers. Here Sonnet's answers are worth more than in section 4, since the question is not which wording is better. Wording M itself was still written by a Claude lane.

| Sentences on which the local readers differ | Sonnet | MiniMax | Kimi |
| --- | ---: | ---: | ---: |
| Qwen's role | 24 | 22 | 24 |
| Gemma's role | 10 | 11 | 9 |
| Another role | 4 | 6 | 5 |
| Two functions, the two local roles | 0 | 1 | 1 |
| Two functions, others | 2 | 0 | 0 |
| Three different answers | 0 | 0 | 1 |

| Sentences on which the local readers agree | Sonnet | MiniMax | Kimi |
| --- | ---: | ---: | ---: |
| The role both local readers gave | 35 | 35 | 33 |
| Another role | 5 | 5 | 6 |
| Two functions, others | 0 | 0 | 1 |

- **The lean to Qwen:** the share for Qwen minus the share for Gemma is 0.350 (0.119 to 0.575) for Sonnet, 0.275 (0.028 to 0.525) for MiniMax and 0.375 (0.136 to 0.625) for Kimi (own count with intervals from 25 whole documents, not frozen).
- **In use one, under the same wording,** Sonnet gave Qwen's role on 27 and Gemma's on 8 of the same 40 sentences. For MiniMax it was 21 and 10, for Kimi 20 and 14 (own count). Kimi's lean there, 0.150 (-0.147 to 0.429), is not shown to be real.
- **All three outside models take the same side on 22 of 40:** Qwen's on 17, Gemma's on 5 (own count). Of the 20 on which MV-132's two judges both chose Qwen's role, Sonnet chose it on 17; of their 8 for Gemma's, on 5.
- **This does not show that Qwen is right.** The models may share errors. Part of it may be how the text was cut: the local readers read chunks of sentences, the outside models one sentence in its whole section.
- **Explanation against background** is the largest pair of roles, with 5 sentences. Gemma says background in all of them. Sonnet chose explanation on 3 and background on 2 (own count). That is too few to conclude anything for this pair or a smaller one.
- **Two functions:** the share on disputed minus agreed sentences is 0.050 (0.000 to 0.122). Sonnet saw two functions in 2 disputed sentences, and neither time was it the pair of the two local roles. The interval starts at 0, so this gives no clear sign that readers differ because a sentence does two things.

## 6. Sonnet beside MV-132's panel

Sonnet never enters the panel's mean. The panel stays MiniMax and Kimi.

| Under M | Kappa |
| --- | ---: |
| The panel with the two local readers, mean of four pairs (MV-132) | 0.659 (0.596 to 0.721), 190 |
| Sonnet with the two local readers, mean of two pairs | 0.667 (0.596 to 0.734), 199 |
| MiniMax with Kimi (MV-132) | 0.642 (0.550 to 0.729), 191 |
| Sonnet with MiniMax | 0.658 (0.580 to 0.726), 195 |
| Sonnet with Kimi | 0.634 (0.554 to 0.708), 196 |

- The rows rest on slightly different sentences, and no difference between them was tested.
- Sonnet agrees with the two judges about as well as they agree with each other. All are language models, so this is no proof that the label is right.

## 7. What it means for MV-130 and MV-131

| | For a comparison over many sentences (not measured here) | For a single sentence |
| --- | --- | --- |
| **MV-131,** hard cases asked again | Sonnet is the first to try, with the conditions below. MiniMax beside it | nobody |
| **MV-130,** are grounds stated | nobody yet; Sonnet is the first to try | nobody |

- **Why Sonnet for MV-131:** it passed the repeat bar with room (57 of 60, bar 53), where MiniMax stood exactly at it (4 sentences of 60, a difference that is not shown to be real), and under M it had more equal reads than both judges, also on the disputed sentences. Under P and C its own share was lower there than on the other sentences, so its steadiness on hard ones is open.
- **The conditions:**
  1. A repeat check of its own first, on hard sentences and with MV-131's own questions. A small change of the question moved 9 of 40 votes here. Without that check such a move could be taken for an effect of the window.
  2. Enough sentences. Here 200 sentences, most of them not disputed, gave intervals of about 0.05 to 0.08 to each side for a difference between two wordings. A smaller effect needs more.
  3. If a Claude model writes MV-131's questions, Sonnet is again not independent on which of them is better. MiniMax, reported apart, is then the check that is not a Claude model.
- **Why nobody for a single sentence:** the vote on a hard sentence still depends on how it is asked, and nothing here measures whether a label is right. Outside models gave another role than the one both local readers shared on 5 (Sonnet, MiniMax) and 6 (Kimi) of 40 sentences, and nobody knows who is right there.
- **MV-130 asks another question.** Steadiness on roles does not carry over. It needs an admission check of its own.
- **Haiku is supported for neither row.** Its labels were mostly right on the synthetic rules (81 of 84), but 23 of its 360 reads of real sentences in the repeat check were whole replies without a plain label.
- **Kimi** is planned by its provider to be retired by the end of December 2026 (MV-132's record).
- Only public text: nothing private may be sent.

## 8. Cost, and what this does not show

| | USD |
| --- | ---: |
| Sonnet, all phases | 22.713435 |
| Haiku, admission | 0.226311 |
| **The row** | 22.939747 |
| of this: admission of both | 4.654489 |
| of this: use one | 15.910970 |
| of this: use two | 2.374288 |

- This lane sent no request: 0.00 USD. 77.06 USD of the key's 100 are left.
- **For planning:** one wording on 200 sentences with three reads cost 5.30 USD with the cache working. All of Sonnet's 2,668 requests cost about 15 times MiniMax's 2,669.
- The ledger counts list prices. It has not been compared with the provider's console.

**Limits:**

- **Steadiness and agreement are not correctness.** Models may share errors, and no person judged a label.
- **Sonnet is not independent on which wording is better** (section 4).
- **Both Claude models answer only at temperature 1.**
- **Judges and local readers were asked differently:** one sentence against a chunk, three reads against one.
- **The two uses are not independent.** All 40 disputed sentences of use two are also in use one, and 35 of the 40 others.
- **arXiv and Gutenberg are not given apart.** The module has no such figure.
- Own counts were made after the stored result was seen. They are marked and decide nothing.
- Sonnet did not read C2. Nothing is said about private text.

## 9. Stored figures of use one

Kappa, or the difference of two kappas, with the ends of its interval, as stored. The row "Gemma with Qwen" is the same as in MV-132's record. Sonnet is not independent on which wording is better (section 4).

| Pair | Figure | Sentences | Value | Lower | Upper |
| --- | --- | ---: | ---: | ---: | ---: |
| Sonnet with Gemma | P alone | 200 | 0.548166 | 0.458432 | 0.632443 |
| Sonnet with Gemma | M alone | 200 | 0.589236 | 0.504725 | 0.669432 |
| Sonnet with Gemma | C alone | 199 | 0.610942 | 0.529473 | 0.684281 |
| Sonnet with Qwen | P alone | 199 | 0.753333 | 0.683548 | 0.816235 |
| Sonnet with Qwen | M alone | 199 | 0.746374 | 0.663381 | 0.819534 |
| Sonnet with Qwen | C alone | 198 | 0.710166 | 0.636782 | 0.770354 |
| Mean of these two | P alone | 199 | 0.649698 | 0.578164 | 0.713562 |
| Mean of these two | M alone | 199 | 0.666875 | 0.595855 | 0.733573 |
| Mean of these two | C alone | 198 | 0.662494 | 0.595883 | 0.719883 |
| Sonnet with MiniMax | P alone | 194 | 0.608575 | 0.523216 | 0.686293 |
| Sonnet with MiniMax | M alone | 195 | 0.657948 | 0.579908 | 0.725993 |
| Sonnet with MiniMax | C alone | 196 | 0.68953 | 0.603543 | 0.7642 |
| Sonnet with Kimi | P alone | 197 | 0.636587 | 0.556975 | 0.710663 |
| Sonnet with Kimi | M alone | 196 | 0.63385 | 0.554178 | 0.707889 |
| Sonnet with Kimi | C alone | 196 | 0.640685 | 0.554613 | 0.716869 |
| Beside: Gemma with Qwen | P alone | 199 | 0.624414 | 0.546775 | 0.70106 |
| Beside: Gemma with Qwen | M alone | 199 | 0.670923 | 0.592405 | 0.744775 |
| Beside: Gemma with Qwen | C alone | 199 | 0.668396 | 0.595433 | 0.735169 |
| Sonnet with Gemma | M minus P | 200 | 0.04107 | -0.018217 | 0.099919 |
| Sonnet with Gemma | C minus P | 199 | 0.059427 | -0.001222 | 0.121051 |
| Sonnet with Qwen | M minus P | 199 | -0.006959 | -0.071981 | 0.057499 |
| Sonnet with Qwen | C minus P | 198 | -0.047736 | -0.111981 | 0.022251 |
| Mean of these two | M minus P | 199 | 0.017177 | -0.034236 | 0.067651 |
| Mean of these two | C minus P | 198 | 0.008834 | -0.042044 | 0.06047 |
| Sonnet with MiniMax | C minus P | 190 | 0.069645 | -0.01115 | 0.14594 |
| Sonnet with Kimi | M minus P | 193 | -0.007257 | -0.072687 | 0.051423 |
| Sonnet with Kimi | C minus P | 193 | 0.001061 | -0.064392 | 0.066657 |
| Beside: Gemma with Qwen | M minus P | 199 | 0.046509 | -0.015039 | 0.113094 |
| Beside: Gemma with Qwen | C minus P | 199 | 0.043982 | -0.04101 | 0.128375 |

## 10. Runs

| Step | Lease | Exit |
| --- | --- | --- |
| `verify-freeze` | `55244848a6` | 0 |
| `score-uses` | `cfbf9e1513` | 0 |

The score was started once, after the check was ok. CPU only.
