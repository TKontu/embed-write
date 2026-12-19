# MV-127 Step 2, round 2: both readers on C2; the round ends in M (R313/A601)

## Plain reading

- **The reading is valid and the definition round ends. The frozen rule keeps M, the best wording of round 1.** C2 did not take over. There is no third round (D-132).
- **C2 misses all three conditions for taking over,** and any one would have been enough:
  1. It does not pass the overall bars. The lower end of C2 minus P is `-0.027` and had to be above `-0.02`. One collapse guard trips: Gemma's spread of roles is `0.886` of its spread under P, and the limit is `0.90`.
  2. It may be worse than M: the lower end of C2 minus M is `-0.032`, below `-0.02`.
  3. Its kappa on limitation, the label it was made for, is lower than M's: `0.604` against `0.646`.
- **Agreement over all roles is about the same in the three wordings:** P `0.627`, M `0.628`, C2 `0.620`. On all sources together no difference between two wordings is shown.
- **M is kept because it passes every bar, not because it was shown to be better than P.** M minus P is `+0.002` (`-0.016` to `+0.021`) here and was `+0.012` (`-0.008` to `+0.031`) in round 1.
- **The bar that stopped C is met by C2:** Gemma gets `8` and Qwen `9` of the nine 1(c) cases right. This is weaker evidence than C's share was, because C2 was written by someone who knew the cases.
- **Two labels are shown as weak under M:** `compare_or_contrast` and `provide_background_or_context`. In round 1 they were `state_limitation_or_caveat` and `provide_background_or_context`. See "The label outcomes".

## What this is not

- **LLM-built.** Two local language models read the sentences. No expert, no operator and no other person judged a sentence, a label or a wording.
- **Agreement is not correctness.** Two models can agree and both be wrong. CSAbstruct covers three of the eight roles, on abstracts only; the rule check shows that a rule is followed, not that it is right.
- **C was not read in round 2.** The arms are P, M and C2, so the result cannot say whether the amendment itself helped. Figures of C are round 1's, on other sentences.
- **C2 was written by someone who knew all `84` check sentences**, the nine 1(c) cases and Gemma's two misses among them. Its shares on the nine cases and on all `84` are therefore weaker evidence than C's were (D-148 item 5).
- **The private part says little:** `230` sentences in `3` documents.
- Nothing was trained, `test_half` was not opened, the outside judges' files were not opened (D-146 item 5), `0.00` USD.

## How it was run

- **Pinned base** `3dacdb09ae93be24ea606d98d869e68d7788f595`. Code, sample, seeds and bars are those of the freeze (`docs/discovery/mv127-definition-round-r313.md`); the wording C2 is that of the amendment (`docs/discovery/mv127-round2-amendment-r313.md`).
- **`amend` was tried in a scratch folder first**, with the repaired text (`amendment-2.json`). Both hashes and the tracked record matched. Then it ran once on the real folder: `arm-c2.json` has sha256 `602842039edfe1b3a3abb3a37901c88750de33494b2b6cad40d29adefbe91ffb`, and the tracked record `85ac68fccb11c973eebd5df9b316d6e99048d4e2366d2c072b6d5d9029e0ec70` stayed byte-identical. `verify-freeze` said `ok` before and after.
- **Cards (D-142):** Gemma on c2, Qwen on c0, as in round 1. Only the claim differs from the frozen command list. `$GQ_MODEL` was the card's id in both logs.
- **Both reads were submitted at once,** at 18:16 UTC, and waited for another project's job on both cards. Gemma then ran 32 minutes (lease `02772ffdf0`), Qwen 1 h 19 min (lease `e10e007e20`), model loading included. The freeze expected 46 and 92 minutes.
- **Qwen shared its server for about 4 minutes** (about 19:33 to 19:37 UTC) with lane A604's re-read beside MV-132. No text passes between the two, but the server can compute their requests together, which can change the rounding and so flip a near tie. Single Qwen answers may have changed for that reason; this was not measured.
- **No read stopped and none was run again.** Each command ran once and ended with exit 0. No repair was ordered.
- **Agreement was not looked at before both reads had ended.** Until then only counts of jobs, retries and minutes were shown.
- **`score --round 2` ran once** (lease `a1dd128efd`). `results-round-2.json` has sha256 `9dd4e31f79c4af672e8e641c06b9d242618e2d6713f8d7a0556497f30e5a2304`.

## The decision

`decide`, verbatim from `results-round-2.json`:

<!-- j:decision -->
```json
{
  "status": "frozen",
  "frozen": "M",
  "reasons": [
    "C2 did not take over; M stays"
  ],
  "named_label": "state_limitation_or_caveat",
  "named_pair": [
    "state_limitation_or_caveat",
    "report_finding_or_observation"
  ],
  "revert_to_m": [],
  "best": "M"
}
```

What the rule was given:

<!-- j:decision_input -->
```json
{
  "valid": true,
  "c2_passed": false,
  "c2_minus_best_low": -0.03196,
  "c2_label_kappa": 0.604096,
  "best_label_kappa": 0.645576
}
```

`reasons` names no single cause. All three conditions fail, as the first section says.

## Bars and guards

<!-- t:bars -->
| Bar | Needed | M | C2 |
| --- | --- | ---: | ---: |
| O1, kappa over all roles | at least 0.60 | 0.628, yes | 0.620, yes |
| O2, lower end of wording minus P | above -0.02 | -0.016, yes | -0.027, **no** |
| O3, guards that trip | 0 | 0, yes | 1, **no** |
| O4, sentences answered by both readers in every wording | at least 0.95 | sample 0.993, CSAbstruct 1.000, yes | sample 0.993, CSAbstruct 1.000, yes |
| O4, roles repeated | at least 0.90 | Gemma 0.965, Qwen 0.996, yes | Gemma 0.965, Qwen 0.996, yes |
| **Passed overall** (O1 to O3) |  | yes | **no** |

Guards that tripped, verbatim:

<!-- j:guards -->
```json
{
  "M": [],
  "C2": [
    "the spread of roles fell by more than 10 % for gemma"
  ]
}
```

**The guard that tripped.** The spread of roles is the exponential of their entropy: how many equally used roles would give the same spread. For Gemma it is `7.46` under P, `7.37` under M and `6.61` under C2, a fall of `11.4 %`. For Qwen the fall under C2 is `8.2 %`, inside the limit of `10 %`. Under C2 both readers use finding, method and background more, and the other five roles less.

**How near the other collapse guards are.** No role fell below half of its share under P. The nearest is `compare_or_contrast`, at `0.67` of its share under P. Limitation stands at `0.73`. The largest role of a reader under C2 holds `26.0 %`; the limit is `45 %`.

<!-- t:guard -->
| Role | M: share over P | C2: share over P | C2: mean share, per cent | Floor, per cent |
| --- | ---: | ---: | ---: | ---: |
| `propose_or_recommend` | 1.00 | 0.85 | 3.9 | 2.3 |
| `state_limitation_or_caveat` | 0.96 | 0.73 | 5.9 | 4.0 |
| `compare_or_contrast` | 0.94 | 0.67 | 4.5 | 3.3 |
| `define_or_classify` | 0.98 | 0.78 | 7.7 | 4.9 |
| `describe_method_or_procedure` | 1.05 | 1.26 | 19.0 | 7.6 |
| `report_finding_or_observation` | 1.00 | 1.21 | 24.8 | 10.2 |
| `explain_mechanism_or_cause` | 0.99 | 0.82 | 11.9 | 7.2 |
| `provide_background_or_context` | 1.04 | 1.13 | 20.1 | - |

Background has no floor in the freeze.

## Agreement of the two readers

Cohen's kappa, Gemma against Qwen, with 95 % intervals over 2,000 draws of whole documents inside each source. Only sentences that both readers answered under all three wordings count.

<!-- t:overall -->
| Sentences | P | M | C2 | M minus P | C2 minus P | C2 minus M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all (2612) | 0.627 (0.597 to 0.657) | 0.628 (0.592 to 0.662) | 0.620 (0.583 to 0.657) | +0.002 (-0.016 to +0.021) | -0.007 (-0.027 to +0.016) | -0.008 (-0.032 to +0.016) |
| arxiv (1800) | 0.639 (0.600 to 0.676) | 0.645 (0.599 to 0.688) | 0.661 (0.618 to 0.703) | +0.006 (-0.015 to +0.030) | +0.022 (-0.003 to +0.047) | +0.016 (-0.007 to +0.040) |
| gutenberg (586) | 0.567 (0.515 to 0.618) | 0.559 (0.496 to 0.622) | 0.505 (0.430 to 0.577) | -0.008 (-0.052 to +0.044) | -0.062 (-0.110 to -0.006) | -0.054 (-0.133 to +0.025) |
| private (226) | 0.620 (0.505 to 0.748) | 0.605 (0.472 to 0.716) | 0.491 (0.375 to 0.602) | -0.015 (-0.071 to +0.011) | -0.129 (-0.373 to -0.088) | -0.114 (-0.303 to -0.089) |

The stored result has no figure for the two public sources together. It was computed beside, with the same function and draws:

<!-- t:public -->
| Public text together | P | M | C2 | M minus P | C2 minus P | C2 minus M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| arxiv and gutenberg (2386) | 0.626 (0.595 to 0.658) | 0.630 (0.593 to 0.665) | 0.631 (0.592 to 0.668) | +0.003 (-0.016 to +0.024) | +0.005 (-0.017 to +0.028) | +0.001 (-0.025 to +0.027) |

**The sources differ.** On arXiv C2 has the highest kappa, with an interval against M that includes 0. On Gutenberg it is lower than P, and the interval excludes 0. On all public text together C2 and M are level (`0.631` and `0.630`). The private part, `226` sentences in 3 documents, pulls C2 below M in the total. The outcome does not hang on it: on public text alone C2 would also miss, with Gemma's spread at `0.890` of P, a lower end against M of `-0.025`, and limitation at `0.617` against `0.628` (counted by the D-023 audit, after the fact). Nothing was decided by source; the rule reads all sources together.

### Each role, all sources

`pass`: at least 0.60 with its lower end at least 0.50. `weak`: at least 0.50. `fail`: below.

<!-- t:roles -->
| Role | P | M | C2 |
| --- | ---: | ---: | ---: |
| `propose_or_recommend` | 0.689 (0.579 to 0.780) pass | 0.683 (0.567 to 0.786) pass | 0.641 (0.517 to 0.751) pass |
| `state_limitation_or_caveat` | 0.668 (0.593 to 0.737) pass | 0.646 (0.572 to 0.709) pass | 0.604 (0.519 to 0.668) pass |
| `compare_or_contrast` | 0.616 (0.555 to 0.679) pass | 0.586 (0.521 to 0.652) weak | 0.553 (0.469 to 0.640) weak |
| `define_or_classify` | 0.672 (0.615 to 0.732) pass | 0.644 (0.585 to 0.704) pass | 0.615 (0.537 to 0.695) pass |
| `describe_method_or_procedure` | 0.660 (0.612 to 0.705) pass | 0.683 (0.630 to 0.731) pass | 0.700 (0.646 to 0.749) pass |
| `report_finding_or_observation` | 0.627 (0.582 to 0.669) pass | 0.632 (0.573 to 0.685) pass | 0.623 (0.582 to 0.662) pass |
| `explain_mechanism_or_cause` | 0.630 (0.586 to 0.676) pass | 0.621 (0.569 to 0.672) pass | 0.586 (0.535 to 0.637) weak |
| `provide_background_or_context` | 0.528 (0.477 to 0.574) weak | 0.557 (0.501 to 0.610) weak | 0.569 (0.507 to 0.633) weak |

### Each role, differences between wordings

<!-- t:differences -->
| Role | M minus P | C2 minus P | C2 minus M |
| --- | ---: | ---: | ---: |
| `propose_or_recommend` | -0.006 (-0.034 to +0.019) | -0.048 (-0.108 to +0.010) | -0.042 (-0.101 to +0.016) |
| `state_limitation_or_caveat` | -0.023 (-0.048 to +0.002) | -0.064 (-0.133 to +0.000) | -0.041 (-0.106 to +0.016) |
| `compare_or_contrast` | -0.030 (-0.066 to +0.003) | -0.064 (-0.141 to +0.021) | -0.033 (-0.108 to +0.046) |
| `define_or_classify` | -0.029 (-0.056 to -0.004) | -0.058 (-0.137 to +0.014) | -0.029 (-0.101 to +0.035) |
| `describe_method_or_procedure` | +0.023 (-0.011 to +0.053) | +0.039 (-0.006 to +0.082) | +0.017 (-0.020 to +0.054) |
| `report_finding_or_observation` | +0.005 (-0.033 to +0.042) | -0.003 (-0.046 to +0.038) | -0.008 (-0.060 to +0.044) |
| `explain_mechanism_or_cause` | -0.009 (-0.039 to +0.019) | -0.044 (-0.088 to +0.000) | -0.035 (-0.085 to +0.013) |
| `provide_background_or_context` | +0.029 (-0.008 to +0.070) | +0.041 (-0.010 to +0.100) | +0.012 (-0.034 to +0.060) |

### Each role, public: arXiv

<!-- t:roles-arxiv -->
| Role | P | M | C2 |
| --- | ---: | ---: | ---: |
| `propose_or_recommend` | 0.667 (0.530 to 0.781) pass | 0.644 (0.488 to 0.778) weak | 0.590 (0.416 to 0.735) weak |
| `state_limitation_or_caveat` | 0.701 (0.597 to 0.776) pass | 0.677 (0.583 to 0.747) pass | 0.682 (0.602 to 0.744) pass |
| `compare_or_contrast` | 0.604 (0.502 to 0.693) pass | 0.588 (0.481 to 0.687) weak | 0.572 (0.454 to 0.678) weak |
| `define_or_classify` | 0.695 (0.632 to 0.760) pass | 0.658 (0.590 to 0.731) pass | 0.641 (0.549 to 0.732) pass |
| `describe_method_or_procedure` | 0.650 (0.598 to 0.699) pass | 0.667 (0.609 to 0.721) pass | 0.688 (0.624 to 0.745) pass |
| `report_finding_or_observation` | 0.657 (0.592 to 0.714) pass | 0.667 (0.594 to 0.733) pass | 0.685 (0.625 to 0.740) pass |
| `explain_mechanism_or_cause` | 0.628 (0.569 to 0.689) pass | 0.612 (0.539 to 0.684) pass | 0.592 (0.518 to 0.671) weak |
| `provide_background_or_context` | 0.570 (0.516 to 0.623) weak | 0.623 (0.565 to 0.675) pass | 0.663 (0.606 to 0.714) pass |

### Each role, public: Gutenberg

<!-- t:roles-gutenberg -->
| Role | P | M | C2 |
| --- | ---: | ---: | ---: |
| `propose_or_recommend` | 0.708 (0.416 to 0.900) weak | 0.749 (0.464 to 0.939) weak | 0.655 (0.277 to 0.901) weak |
| `state_limitation_or_caveat` | 0.479 (0.288 to 0.608) fail | 0.462 (0.215 to 0.635) fail | 0.382 (-0.003 to 0.575) fail |
| `compare_or_contrast` | 0.613 (0.525 to 0.718) pass | 0.573 (0.502 to 0.652) weak | 0.505 (0.364 to 0.650) weak |
| `define_or_classify` | 0.587 (0.516 to 0.682) weak | 0.596 (0.530 to 0.698) weak | 0.483 (0.235 to 0.637) fail |
| `describe_method_or_procedure` | 0.551 (-0.007 to 0.657) weak | 0.636 (-0.006 to 0.738) weak | 0.586 (-0.003 to 0.720) weak |
| `report_finding_or_observation` | 0.550 (0.467 to 0.618) weak | 0.558 (0.417 to 0.667) weak | 0.501 (0.426 to 0.557) weak |
| `explain_mechanism_or_cause` | 0.627 (0.544 to 0.719) pass | 0.615 (0.528 to 0.700) pass | 0.552 (0.480 to 0.626) weak |
| `provide_background_or_context` | 0.411 (0.327 to 0.487) fail | 0.385 (0.291 to 0.487) fail | 0.394 (0.226 to 0.574) fail |

### Each role, private

<!-- t:roles-private -->
| Role | P | M | C2 |
| --- | ---: | ---: | ---: |
| `propose_or_recommend` | 0.759 (0.470 to 1.000) weak | 0.759 (0.470 to 1.000) weak | 0.795 (0.648 to 1.000) pass |
| `state_limitation_or_caveat` | 0.767 (0.632 to 1.000) pass | 0.739 (0.670 to 0.889) pass | 0.487 (0.000 to 0.658) fail |
| `compare_or_contrast` | 0.680 (0.591 to 0.793) pass | 0.590 (0.543 to 0.657) weak | 0.605 (0.557 to 0.660) pass |
| `define_or_classify` | 0.426 (-0.017 to 0.791) fail | 0.426 (-0.017 to 0.791) fail | 0.521 (0.000 to 0.793) weak |
| `describe_method_or_procedure` | 0.644 (0.000 to 0.798) weak | 0.696 (-0.015 to 0.854) weak | 0.564 (0.000 to 0.713) weak |
| `report_finding_or_observation` | 0.623 (0.000 to 0.699) weak | 0.586 (0.000 to 0.655) weak | 0.527 (0.222 to 0.610) weak |
| `explain_mechanism_or_cause` | 0.566 (0.555 to 0.578) weak | 0.602 (0.491 to 0.674) weak | 0.550 (0.234 to 0.682) weak |
| `provide_background_or_context` | 0.428 (0.291 to 0.646) fail | 0.405 (0.260 to 0.646) fail | 0.255 (0.137 to 0.368) fail |

### Counts

<!-- t:counts -->
| Role | P both / only Gemma / only Qwen | M both / only Gemma / only Qwen | C2 both / only Gemma / only Qwen |
| --- | ---: | ---: | ---: |
| `propose_or_recommend` | 85 / 6 / 66 | 84 / 7 / 66 | 67 / 2 / 69 |
| `state_limitation_or_caveat` | 146 / 17 / 112 | 136 / 20 / 113 | 96 / 13 / 102 |
| `compare_or_contrast` | 112 / 71 / 54 | 100 / 81 / 46 | 67 / 41 / 59 |
| `define_or_classify` | 182 / 36 / 117 | 171 / 41 / 122 | 129 / 33 / 110 |
| `describe_method_or_procedure` | 281 / 49 / 180 | 303 / 61 / 160 | 376 / 75 / 167 |
| `report_finding_or_observation` | 375 / 132 / 185 | 379 / 121 / 193 | 464 / 153 / 214 |
| `explain_mechanism_or_cause` | 258 / 170 / 70 | 252 / 155 / 88 | 197 / 167 / 61 |
| `provide_background_or_context` | 279 / 328 / 39 | 302 / 326 / 28 | 340 / 330 / 38 |

### Share of each role, per cent of the sentences

<!-- t:shares -->
| Role | P Gemma | P Qwen | M Gemma | M Qwen | C2 Gemma | C2 Qwen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `other` | 3.3 | 2.7 | 2.8 | 2.6 | 2.4 | 2.1 |
| `propose_or_recommend` | 3.5 | 5.8 | 3.5 | 5.7 | 2.6 | 5.2 |
| `state_limitation_or_caveat` | 6.2 | 9.9 | 6.0 | 9.5 | 4.2 | 7.6 |
| `compare_or_contrast` | 7.0 | 6.4 | 6.9 | 5.6 | 4.1 | 4.8 |
| `define_or_classify` | 8.3 | 11.4 | 8.1 | 11.2 | 6.2 | 9.2 |
| `describe_method_or_procedure` | 12.6 | 17.6 | 13.9 | 17.7 | 17.3 | 20.8 |
| `report_finding_or_observation` | 19.4 | 21.4 | 19.1 | 21.9 | 23.6 | 26.0 |
| `explain_mechanism_or_cause` | 16.4 | 12.6 | 15.6 | 13.0 | 13.9 | 9.9 |
| `provide_background_or_context` | 23.2 | 12.2 | 24.0 | 12.6 | 25.7 | 14.5 |

## Limitation, the label C2 was made for

Kappa is `0.668` under P, `0.646` under M and `0.604` under C2. C2 minus M is `-0.041` (`-0.106` to `+0.016`). Under C2 the label still passes its own bar.

**The audit's warning: C2 can pass the bar on limitation by using the label less.** These counts decide nothing.

<!-- t:limitation -->
| Sentences | P Gemma | P Qwen | M Gemma | M Qwen | C2 Gemma | C2 Qwen | P both | M both | C2 both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 163 | 258 | 156 | 249 | 109 | 198 | 146 | 136 | 96 |
| arxiv | 106 | 168 | 102 | 164 | 84 | 133 | 99 | 93 | 76 |
| gutenberg | 28 | 54 | 26 | 51 | 16 | 43 | 21 | 19 | 12 |
| private | 29 | 36 | 28 | 34 | 9 | 22 | 26 | 24 | 8 |

- **Both readers use the label less under C2 than under M:** Gemma `109` times instead of `156`, Qwen `198` instead of `249`.
- **It did not buy agreement.** The sentences that both call limitation fell from `136` to `96`, and kappa fell with them. So the pass mark of the label under C2 is no sign of a better label.
- **Little of it became agreed background:** `7` of the `269` sentences that at least one reader calls limitation under M. `27` became agreed finding, and on `125` the readers are apart.

<!-- t:limitation-fate -->
| Sentences | At least one reader says limitation under M | Agreed background under C2 | Agreed limitation under C2 | Agreed on another role under C2 | Apart under C2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| all | 269 | 7 | 96 | 41 | 125 |
| arxiv | 173 | 6 | 76 | 20 | 71 |
| gutenberg | 58 | 1 | 12 | 8 | 37 |
| private | 38 | 0 | 8 | 13 | 17 |

Where each reader's limitation labels went, and where those of C2 came from:

<!-- t:limitation-moves -->
| Role | Gemma: from limitation (M) to | Qwen: from limitation (M) to | Gemma: to limitation (C2) from | Qwen: to limitation (C2) from |
| --- | ---: | ---: | ---: | ---: |
| `propose_or_recommend` | 1 | 3 | 1 | 1 |
| `state_limitation_or_caveat` | 108 | 191 | 108 | 191 |
| `compare_or_contrast` | 1 | 0 | 0 | 1 |
| `define_or_classify` | 0 | 2 | 0 | 0 |
| `describe_method_or_procedure` | 2 | 10 | 0 | 0 |
| `report_finding_or_observation` | 31 | 32 | 0 | 0 |
| `explain_mechanism_or_cause` | 7 | 6 | 0 | 4 |
| `provide_background_or_context` | 6 | 5 | 0 | 1 |

The amendment's record expected Qwen to move from limitation to background, compared with C. That cannot be checked, because C was not read. Between M and C2 the labels went mostly to finding: of those Qwen gave up, `32` went to finding and `5` to background. Gemma moved to finding as well (`31` times).

**The named pair** (limitation against finding), in sentences:

<!-- t:named -->
| Wording | Sentences | Gemma limitation, Qwen finding | Qwen limitation, Gemma finding | Qwen limitation, Gemma background | All disagreements on limitation | Both limitation |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| P | all | 9 | 19 | 41 | 129 | 146 |
| P | arxiv | 1 | 16 | 28 | 76 | 99 |
| P | gutenberg | 5 | 1 | 9 | 40 | 21 |
| P | private | 3 | 2 | 4 | 13 | 26 |
| M | all | 11 | 19 | 44 | 133 | 136 |
| M | arxiv | 2 | 15 | 29 | 80 | 93 |
| M | gutenberg | 5 | 2 | 11 | 39 | 19 |
| M | private | 4 | 2 | 4 | 14 | 24 |
| C2 | all | 4 | 32 | 31 | 115 | 96 |
| C2 | arxiv | 0 | 15 | 22 | 65 | 76 |
| C2 | gutenberg | 3 | 7 | 6 | 35 | 12 |
| C2 | private | 1 | 10 | 3 | 15 | 8 |

The pair holds `36` disagreements under C2 and `30` under M. The side with Qwen on limitation and Gemma on finding grew from `19` to `32`. This compares C2 with M, which differ in far more than the amendment; C was not read here.

## What is confused with what

Share of all disagreements on a role that its largest pair holds:

<!-- t:largest -->
| Role | P: most often confused with | M: most often confused with | C2: most often confused with |
| --- | ---: | ---: | ---: |
| `propose_or_recommend` | `provide_background_or_context` 45.8 % | `provide_background_or_context` 42.5 % | `provide_background_or_context` 52.1 % |
| `state_limitation_or_caveat` | `provide_background_or_context` 33.3 % | `provide_background_or_context` 35.3 % | `report_finding_or_observation` 31.3 % |
| `compare_or_contrast` | `report_finding_or_observation` 44.0 % | `report_finding_or_observation` 48.0 % | `report_finding_or_observation` 54.0 % |
| `define_or_classify` | `provide_background_or_context` 29.4 % | `provide_background_or_context` 30.1 % | `describe_method_or_procedure` 34.3 % |
| `describe_method_or_procedure` | `provide_background_or_context` 42.4 % | `provide_background_or_context` 35.3 % | `provide_background_or_context` 38.4 % |
| `report_finding_or_observation` | `explain_mechanism_or_cause` 29.3 % | `explain_mechanism_or_cause` 28.7 % | `provide_background_or_context` 29.4 % |
| `explain_mechanism_or_cause` | `report_finding_or_observation` 38.8 % | `report_finding_or_observation` 37.0 % | `report_finding_or_observation` 41.7 % |
| `provide_background_or_context` | `describe_method_or_procedure` 26.4 % | `describe_method_or_procedure` 22.0 % | `report_finding_or_observation` 29.3 % |

Sentences in 1,000. "Gemma first" means that Gemma gave the first role of the pair and Qwen the second.

<!-- t:pairs -->
| Pair (first, second) | P: Gemma first / Qwen first | M: Gemma first / Qwen first | C2: Gemma first / Qwen first |
| --- | ---: | ---: | ---: |
| `provide_background_or_context`, `report_finding_or_observation` | 21.8 / 6.5 | 22.2 / 2.3 | 36.0 / 5.4 |
| `explain_mechanism_or_cause`, `report_finding_or_observation` | 24.9 / 10.7 | 23.0 / 11.5 | 26.8 / 9.6 |
| `provide_background_or_context`, `describe_method_or_procedure` | 32.9 / 4.2 | 26.8 / 3.1 | 32.2 / 3.4 |
| `compare_or_contrast`, `report_finding_or_observation` | 12.3 / 8.8 | 16.5 / 6.9 | 8.4 / 12.3 |
| `define_or_classify`, `describe_method_or_procedure` | 8.0 / 6.5 | 8.8 / 8.0 | 6.9 / 11.9 |
| `provide_background_or_context`, `propose_or_recommend` | 12.6 / 0.0 | 11.9 / 0.0 | 14.2 / 0.0 |
| `state_limitation_or_caveat`, `report_finding_or_observation` | 3.4 / 7.3 | 4.2 / 7.3 | 1.5 / 12.3 |
| `provide_background_or_context`, `define_or_classify` | 17.2 / 0.0 | 18.8 / 0.0 | 12.6 / 0.4 |
| `provide_background_or_context`, `explain_mechanism_or_cause` | 11.5 / 1.1 | 15.7 / 2.3 | 10.7 / 1.9 |
| `provide_background_or_context`, `state_limitation_or_caveat` | 15.7 / 0.8 | 16.8 / 1.1 | 11.9 / 0.4 |
| `provide_background_or_context`, `compare_or_contrast` | 6.5 / 1.9 | 5.4 / 1.5 | 3.8 / 1.1 |

## Agreement bought with background (D-148)

Of the sentences the readers disagreed on under P, how many both call background under the new wording, and who moved. This decides nothing.

<!-- t:background -->
| Became agreed background | Disagreed under P | Now both background | Only Gemma moved | Only Qwen moved | Both moved | The other way: agreed background under P, now apart |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M, all | 843 | 35 | 20 | 15 | 0 | 14 |
| M, public | 769 | 33 | 20 | 13 | 0 | 12 |
| M, private | 74 | 2 | 0 | 2 | 0 | 2 |
| C2, all | 843 | 70 | 23 | 43 | 4 | 21 |
| C2, public | 769 | 64 | 23 | 37 | 4 | 17 |
| C2, private | 74 | 6 | 0 | 6 | 0 | 4 |

The label each reader had under P, for the sentences that became agreed background (all sources):

<!-- t:background-labels -->
| Label under P | M Gemma | M Qwen | C2 Gemma | C2 Qwen |
| --- | ---: | ---: | ---: | ---: |
| `other` | 0 | 0 | 2 | 4 |
| `propose_or_recommend` | 0 | 0 | 0 | 6 |
| `state_limitation_or_caveat` | 0 | 1 | 1 | 4 |
| `compare_or_contrast` | 3 | 3 | 3 | 6 |
| `define_or_classify` | 0 | 0 | 0 | 6 |
| `describe_method_or_procedure` | 6 | 5 | 6 | 14 |
| `report_finding_or_observation` | 11 | 5 | 15 | 7 |
| `explain_mechanism_or_cause` | 0 | 1 | 0 | 0 |
| `provide_background_or_context` | 15 | 20 | 43 | 23 |

The gain if those sentences are counted as still disagreeing. Each keeps the two labels it had under the older wording:

<!-- t:worst -->
| Difference | As scored | Sentences counted as still disagreeing | Then | With the other way put back too |
| --- | ---: | ---: | ---: | ---: |
| M minus P | +0.002 (-0.016 to +0.021) | 35 | -0.014 (-0.029 to +0.003) | -0.008 (-0.022 to +0.008) |
| C2 minus P | -0.007 (-0.027 to +0.016) | 70 | -0.038 (-0.057 to -0.016) | -0.028 (-0.046 to -0.008) |
| C2 minus M | -0.008 (-0.032 to +0.016) | 50 | -0.030 (-0.052 to -0.007) | -0.020 (-0.041 to +0.001) |

- **Counted this way C2 is lower than P,** and the interval excludes 0. It is a worst case, because it takes away gains and keeps losses. With the sentences put back that went the other way, the interval still excludes 0.
- M's difference to P also turns negative in this count, and its interval includes 0.

On the sentences where nobody says background under P or under the wording:

<!-- t:nobackground -->
| Wording | Sentences where nobody says background under P or the wording | Kappa under P | Kappa under the wording | Difference |
| --- | ---: | ---: | ---: | ---: |
| M | 1916 | 0.712 (0.679 to 0.742) | 0.705 (0.669 to 0.739) | -0.007 (-0.021 to +0.006) |
| C2 | 1834 | 0.715 (0.680 to 0.745) | 0.700 (0.660 to 0.736) | -0.015 (-0.037 to +0.009) |

## The label outcomes

M is the wording, and `labels` in the stored result gives its outcomes on round 2's sentences. No label is merged.

<!-- t:labels -->
| Role | State | Kept | Shown as weak | Merged into |
| --- | --- | ---: | ---: | ---: |
| `propose_or_recommend` | pass | yes | no | - |
| `state_limitation_or_caveat` | pass | yes | no | - |
| `compare_or_contrast` | weak | yes | yes | - |
| `define_or_classify` | pass | yes | no | - |
| `describe_method_or_procedure` | pass | yes | no | - |
| `report_finding_or_observation` | pass | yes | no | - |
| `explain_mechanism_or_cause` | pass | yes | no | - |
| `provide_background_or_context` | weak | yes | yes | - |

**The weak labels are not the same in the two rounds.** Background is weak in both. Limitation under M was weak in round 1 (`0.581`) and passes here (`0.646`); comparison passed in round 1 (`0.621`) and is weak here (`0.586`). The rule takes the last sentences read. The text of M did not change, so the change comes from the sentences and not from the wording. Both labels lie around the bar of 0.60. Neither change is shown: limitation under M moved by `+0.064` (`-0.038` to `+0.166`) and comparison by `-0.035` (`-0.117` to `+0.048`) between the two rounds. A page that shows the weak labels should also say that limitation was weak in round 1.

## Rule check

84 invented sentences; a missing answer is wrong. C and C2 are judged on all 84 and on the nine 1(c) cases alone, M on the nine only. P is reported and not judged. **Only C2 was read in round 2;** the rows of P, M and C are round 1's answers.

<!-- t:rulecheck -->
| Wording | Reader | Judged on | Right | Share | Nine cases | Share of the nine | Holds |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| P | Gemma | the nine | 8 of 9 | 0.889 | 8 of 9 | 0.889 | yes |
| P | Qwen | the nine | 7 of 9 | 0.778 | 7 of 9 | 0.778 | **no** |
| M | Gemma | the nine | 8 of 9 | 0.889 | 8 of 9 | 0.889 | yes |
| M | Qwen | the nine | 8 of 9 | 0.889 | 8 of 9 | 0.889 | yes |
| C | Gemma | all 84 | 77 of 84 | 0.917 | 7 of 9 | 0.778 | **no** |
| C | Qwen | all 84 | 80 of 84 | 0.952 | 8 of 9 | 0.889 | yes |
| C2 | Gemma | all 84 | 79 of 84 | 0.940 | 8 of 9 | 0.889 | yes |
| C2 | Qwen | all 84 | 81 of 84 | 0.964 | 9 of 9 | 1.000 | yes |

The nine 1(c) cases, one by one:

<!-- t:nine -->
| Case | Invented sentence | Right role | Wrong answers |
| --- | --- | --- | --- |
| 1 | As shown in Figure 4, test perplexity plateaus once the context window exceeds 4,096 tokens. | `report_finding_or_observation` | none |
| 2 | Earlier longitudinal audits by Mercer and Sato (2020) recorded a 22% attrition rate among rural clinics. | `provide_background_or_context` | none |
| 3 | Proposition 2 establishes that the regularized estimator achieves minimax squared error of order n^{-2/3} over Sobolev balls. | `report_finding_or_observation` | C Gemma: `provide_background_or_context` |
| 4 | The encoder maps each input patch to a 512-dimensional vector via three depthwise-separable convolutional blocks. | `describe_method_or_procedure` | none |
| 5 | Following the variance-stabilizing protocol of Anscombe (1948), raw photon counts are square-root transformed prior to ridge regression. | `describe_method_or_procedure` | none |
| 6 | In their 2017 benchmark, Delacroix et al. collected tri-axial vibration traces from fourteen wind-tunnel airfoils at Mach 0.4. | `provide_background_or_context` | P Qwen: `describe_method_or_procedure` |
| 7 | Increasing annealing temperature from 450 C to 600 C reduced sheet resistivity by 31% across all twelve wafers. | `report_finding_or_observation` | none |
| 8 | Sheet resistivity drops above 550 C because grain-boundary coalescence eliminates carrier-scattering traps along the film interface. | `explain_mechanism_or_cause` | none |
| 9 | The absence of a secondary endothermic peak at 320 C indicates that residual solvent fully evaporated during vacuum drying. | `report_finding_or_observation` | P Gemma: `explain_mechanism_or_cause`; P Qwen: `explain_mechanism_or_cause`; M Gemma: `explain_mechanism_or_cause`; M Qwen: `explain_mechanism_or_cause`; C Gemma: `explain_mechanism_or_cause`; C Qwen: `explain_mechanism_or_cause`; C2 Gemma: `explain_mechanism_or_cause` |

C2's shares, on the nine cases and on all 84, are weaker evidence than C's: its writer knew all 84 sentences and the two cases Gemma missed.

## CSAbstruct `dev`

Share of a reader's answers that match the crowd label (`1,715` sentences with the label background, method or result). A guard trips if the share falls by more than 0.03, or if the interval of the change lies wholly below 0. Only C2 was read in round 2; P, M and C are round 1's answers.

<!-- t:csabstruct -->
| Reader | P | M | C | C2 | M minus P | C minus P | C2 minus P |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma | 0.528 | 0.540 | 0.542 | 0.545 | +0.012 (+0.003 to +0.021) | +0.014 (+0.001 to +0.027) | +0.017 (+0.002 to +0.031) |
| Qwen | 0.484 | 0.499 | 0.520 | 0.526 | +0.015 (+0.008 to +0.022) | +0.036 (+0.022 to +0.050) | +0.042 (+0.028 to +0.056) |

## `orient`, the derived label (decides nothing)

Background and `signposting_or_metadiscourse` = yes.

<!-- t:orient -->
| Wording | Kappa | Both yes | Sentences |
| --- | ---: | ---: | ---: |
| P | 0.684 (0.569 to 0.774) | 77 | 2610 |
| M | 0.677 (0.551 to 0.778) | 72 | 2610 |
| C2 | 0.703 (0.593 to 0.783) | 90 | 2611 |

## Answers, repeats and requests

- **Answered by both readers in every wording:** `0.993` of the sample (`2612` of `2630` sentences) and `1.000` of CSAbstruct. The bar is `0.95`.
- **Enough repeats to count them (D-143 item 2).** A repeated sentence counts if it has a role in both readings. The bar is `95 %`, and both readers are above it, so round 2 is measured.

<!-- t:repeats -->
| Reader | Repeated sentences | With a role in both readings, every wording | Share | Answers with a role in both / repeated | Same role | Share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma | 284 | 284 | 1.000 | 852 / 852 | 822 | 0.965 |
| Qwen | 284 | 282 | 0.993 | 846 / 852 | 843 | 0.996 |

Every request is for one wording. "Answers" counts each repeated sentence once for each of the three wordings.

Jobs that were asked in parts, both passes:

<!-- t:splits -->
| Stage | Wording | Gemma | Qwen |
| --- | --- | ---: | ---: |
| rulecheck2 | `C2` | 0 | 0 |
| round2 | `C2` | 2 | 4 |
| round2 | `M` | 2 | 4 |
| round2 | `P` | 2 | 5 |
| round2 | `signposting` | 2 | 0 |
| csabstruct2 | `C2` | 0 | 1 |

Agreement without the sentences of such requests (decides nothing):

<!-- t:without -->
| Without split requests | P | M | C2 | M minus P | C2 minus P | C2 minus M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2602 | 0.627 (0.598 to 0.657) | 0.630 (0.595 to 0.663) | 0.622 (0.586 to 0.657) | +0.003 (-0.015 to +0.022) | -0.005 (-0.026 to +0.017) | -0.008 (-0.031 to +0.017) |

Requests. "More than one request" counts retries and the parts of a split. Minutes are the gateway's reply times.

<!-- t:requests -->
| Reader | Stage | Jobs | Requests | Jobs with more than one request | Split | Cut | Jobs with an error | Sentences unanswered | Minutes | Starts |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma | rulecheck2 | 84 | 84 | 0 | 0 | 0 | 0 | 0 | 4.0 | 1 |
| Gemma | round2 | 1802 | 1950 | 8 | 8 | 0 | 0 | 37 | 19.5 | 1 |
| Gemma | csabstruct2 | 295 | 295 | 0 | 0 | 0 | 0 | 0 | 3.3 | 1 |
| **Gemma** | **all** | 2181 | 2329 | 8 | 8 | 0 | 0 | 37 | 26.8 |  |
| Qwen | rulecheck2 | 84 | 84 | 0 | 0 | 0 | 0 | 0 | 1.6 | 1 |
| Qwen | round2 | 1802 | 1929 | 16 | 13 | 0 | 0 | 30 | 64.3 | 1 |
| Qwen | csabstruct2 | 295 | 299 | 1 | 1 | 0 | 0 | 0 | 8.1 | 1 |
| **Qwen** | **all** | 2181 | 2312 | 17 | 14 | 0 | 0 | 30 | 74.0 |  |

No request timed out or got no reply, and no answer was cut. `3` of Qwen's jobs held one sentence each and stayed unanswered after three attempts; they are not splits.

## What is and is not supported

**Supported, for these two readers on these sentences:**

- The two readers do not agree more under C2 than under P or M. All three wordings lie within `0.008` of each other.
- C2 narrows the roles in use, for Gemma beyond the limit that was set before any reading.
- Background has the lowest kappa of the eight roles under P and M; under C2 only comparison is lower. Most of the disagreement on background is one-sided: Gemma says background where Qwen names another role.
- M passes every bar in both rounds, on different sentences. Its rule check and CSAbstruct were read once, in round 1, and count in both.

**Not supported:**

- **That M, P or C2 labels more sentences correctly.** No person judged a label. The only outside labels point the other way from the decision: each reader matches the crowd labels of CSAbstruct more often under C2 than under P, and its share is also higher than under M (Gemma `0.545` against `0.540`, Qwen `0.526` against `0.499`; the score gives no interval for this). They cover three roles on abstracts. The interval of C2 minus M, counted by the D-023 audit after the fact, is `-0.008` to `+0.018` for Gemma and `+0.013` to `+0.042` for Qwen. But where both readers say background, the crowd says so less often under C2: `351` of `517` (67.9 %), against `353` of `485` (72.8 %) under M and `342` of `473` (72.3 %) under P.
- **That M is better than P.** In neither round does the interval of the difference exclude 0.
- **That the amendment helped or harmed.** C was not read in round 2.
- **That C's gain of round 1 was real or was chance.** C read `0.659` there, on other sentences. C2 is C with six small changes and shows no gain here; whether the changes or the sentences made the difference cannot be told.
- **Anything firm about private text,** `226` counted sentences in 3 documents.
- **That literary text works as well.** On Gutenberg limitation and background fail under every wording.

## What comes next

The independent D-023 audit of this result, then the operator's page with the wording (D-132 item 3).

## Evidence

| Step | Result | Lease |
| --- | --- | --- |
| `verify-freeze`, before `amend` | ok, 8 files | `1cf09380a3` |
| `amend` in a scratch folder | both hashes match, record identical to the tracked file | `66e5cb301b` |
| `amend` on the real folder, once | exit 0, both hashes match, no tracked file changed | `7490af3105` |
| `verify-freeze`, after `amend` | ok, 8 files | `51eb91da24` |
| `read --reader gemma --round 2` | exit 0, 2,181 jobs | `02772ffdf0` |
| `read --reader qwen --round 2` | exit 0, 2,181 jobs | `e10e007e20` |
| `score --round 2`, once | exit 0, valid, `frozen`, M | `a1dd128efd` |
| Counts beside the score | exit 0 | `3be3a5a498` |

**Unloading (D-089).** The record's command ran for both models after the score: Gemma under lease `36f9f2bdea`, Qwen under `372cc6828d`, both exit 0. Both answered `left loaded`, because a queued job of another project names the same two models on the other cards. Neither model was in fact loaded: the gateway listed no loaded model just before and just after.

Private outputs: `/work/embed-write/output/moves/mv127-r313/`, the journals in `run/`, `arm-c2.json` and `results-round-2.json`. The checks at the final head stand in the pull request.
