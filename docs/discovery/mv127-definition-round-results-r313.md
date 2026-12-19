# MV-127 Step 2, round 1: both readers on the frozen wordings (R313/A591)

## Plain reading

- **The reading is valid, and the frozen rule asks for round 2. No wording is frozen.**
- **M passes every bar. C misses one:** Gemma gets `7` of the nine 1(c) cases right and needs `8`. On all `84` check sentences it gets `77`, which would be enough.
- **C has the highest agreement** on the same sentences: kappa `0.659`, against `0.633` for M and `0.621` for P. C minus P is `+0.037` (`+0.011` to `+0.063`). M minus P is `+0.012` (`-0.008` to `+0.031`), so M's gain is not shown.
- **The rule names one pair for round 2:** `state_limitation_or_caveat` against `report_finding_or_observation`. It holds `30` of the `114` disagreements of C's lowest label. **That is a tie:** limitation against background holds `30` as well (see "The decision").
- **That pair is not why C missed.** Gemma's two wrong cases are about finding against background and finding against explanation. See "The decision".
- **Both marks keep their present wording.** `cites_source` reads `0.876` (pass), `comparative_or_contrastive` `0.620` (pass).
- **`epistemic_certainty` becomes the word list.** It was measured: `338` of `343` cue sentences were answered by both readers, and the bar is `326`.

## What this is not

- **LLM-built.** Two local language models read the sentences. No expert and no operator judged a sentence, a label or a wording.
- **Agreement is not correctness.** Two models can agree and both be wrong. CSAbstruct covers three of the eight roles, on abstracts only; the rule check shows that a rule is followed, not that it is right.
- **No scheme is frozen here.** The wording goes to the operator's page first (D-132 item 3).
- **The private part says little:** `229` sentences in `3` documents. Its intervals rest on three documents, and a few sentences can decide a mark's private condition.
- Nothing was trained, `test_half` was not opened, `$0.00`.

## How it was run

- **Base:** `53d6f3d999de3591aa88019b2a81d7d6ab6eb738`. Code, wording, sample, seeds and bars are those of the freeze (`docs/discovery/mv127-definition-round-r313.md`); `verify-freeze` said `ok` before the first request.
- **The claims differ from the frozen command list (D-142).** The frozen `read` commands claim `llm=gemma-26b` and `llm=qwen3.8-27b-hq`. Under the queue's present setting `$GQ_MODEL` is then the plain name, and the frozen check accepts only an id on card c0 or c2. Both commands refused before any request (leases `39e15df8cd`, `a74922bb3f`). D-142 changes the claim only: `llm=c2.gemma-26b` and `llm=c0.qwen3.8-27b-hq`. **No reader had been asked before D-142**, so it was decided blind.
- **Cards:** Gemma on c2, Qwen on c0, each for its whole reading. `$GQ_MODEL` was the card's id in both leases.
- **Both reads were submitted at once**, at 13:01 UTC. Qwen started at once and ran 2 h 32 min (lease `70f21f28e9`). Gemma waited for its card until 14:30 and ran 52 min (lease `bbbbd614d4`). Expected were about 185 and 80 minutes.
- **No read stopped, none was run again, and no repair was ordered.** Each command ran once and ended with exit 0. Every reply came from the expected model, and no request timed out.
- **Agreement was not looked at before both reads had ended.** Until then only counts of jobs, retries and minutes were shown.
- **`score --round 1` ran once** (lease `ecc09e2335`). `results-round-1.json` has sha256 `b81be386a9d28701bb78acb68f14f645365a454cf7b648bba5648d955f51d6cd`.

## The decision

`decide`, verbatim from `results-round-1.json`:

<!-- j:decision -->
```json
{
  "status": "round_2",
  "frozen": null,
  "reasons": [
    "C misses the overall bar"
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

In words: C misses the overall bar, so round 2 repairs C. No label fails and none fell against P. C's `define_or_classify` and `provide_background_or_context` both pass, so neither is the cause. The rule then takes C's lowest label and its largest pair. **Two pairs are equally large:** limitation against finding (`7` with Gemma on limitation, `23` with Qwen) and limitation against background (`1` and `29`), `30` each; explanation follows with `27`. The code took finding because it stands first in the list of roles. Neither the freeze record nor a test names a rule for a tie; the frozen code's choice stands (D-148), and `amend` accepts only that pair. `best` is M: it stays if round 2 does not produce a better wording.

**The pair the rule names,** in sentences:

<!-- t:named -->
| Wording | Sentences | Gemma limitation, Qwen finding | Qwen limitation, Gemma finding | All disagreements on limitation | Both limitation |
| --- | --- | ---: | ---: | ---: | ---: |
| P | all | 14 | 21 | 143 | 114 |
| P | arxiv | 4 | 13 | 88 | 94 |
| P | gutenberg | 3 | 7 | 39 | 16 |
| P | private | 7 | 1 | 16 | 4 |
| M | all | 10 | 22 | 145 | 113 |
| M | arxiv | 3 | 13 | 88 | 96 |
| M | gutenberg | 1 | 8 | 40 | 12 |
| M | private | 6 | 1 | 17 | 5 |
| C | all | 7 | 23 | 114 | 85 |
| C | arxiv | 2 | 14 | 74 | 72 |
| C | gutenberg | 0 | 9 | 31 | 10 |
| C | private | 5 | 0 | 9 | 3 |

**For the planner, before the amendment is ordered.** C was stopped by the nine 1(c) cases. The named pair is not the cause: neither case that Gemma got wrong is limitation against finding. But finding is the right label of both, so round 2 can reach them through finding's own text:

- Case 3 (a proposition that this work proves) is finding against background. Gemma got it right under P and M and wrong under C.
- Case 9 ("indicates that") is finding against explanation. Both readers got it wrong under all three wordings.

The amendment may change finding's definition, question, examples and near misses, and the rule between limitation and finding. It may not change finding's rules against background and against explanation, nor any other role.

C2 is judged on the same nine cases, and each reader needs `8`. Gemma has `7` under C and must gain at least one; Qwen has `8` and may not fall below it. Otherwise C2 misses the same bar, and the rule then ends in M. This is a reading of the frozen rule, not a proposal to change it.

## Bars and guards

<!-- t:bars -->
| Bar | Needed | M | C |
| --- | --- | ---: | ---: |
| O1, kappa over all roles | at least 0.60 | 0.633, yes | 0.659, yes |
| O2, lower end of wording minus P | above -0.02 | -0.008, yes | +0.011, yes |
| O3, guards that trip | 0 | 0, yes | 1, **no** |
| O4, sentences answered by both readers in every wording | at least 0.95 | sample 0.998, CSAbstruct 1.000, yes | sample 0.998, CSAbstruct 1.000, yes |
| O4, roles repeated | at least 0.90 | Gemma 0.983, Qwen 0.999, yes | Gemma 0.983, Qwen 0.999, yes |
| **Passed overall** (O1 to O3) |  | yes | **no** |

Guards that tripped:

- **M:** none tripped
- **C:** rule check: gemma is below 85 %

No collapse guard and no CSAbstruct guard tripped, for M or for C. The guard text does not say which of its two bars failed. It was the nine cases: Gemma has `0.778` there and `0.917` on all 84, and each bar is 0.85.

## Agreement of the two readers

Cohen's kappa, Gemma against Qwen, with 95 % intervals over 2,000 draws of whole documents inside each source. Only sentences that both readers answered under all three wordings count.

<!-- t:overall -->
| Sentences | P | M | C | M minus P | C minus P | C minus M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all (2624) | 0.621 (0.592 to 0.650) | 0.633 (0.608 to 0.658) | 0.659 (0.632 to 0.685) | +0.012 (-0.008 to +0.031) | +0.037 (+0.011 to +0.063) | +0.026 (+0.002 to +0.048) |
| arxiv (1799) | 0.634 (0.595 to 0.670) | 0.658 (0.629 to 0.685) | 0.681 (0.652 to 0.710) | +0.025 (+0.001 to +0.050) | +0.048 (+0.017 to +0.079) | +0.023 (-0.003 to +0.051) |
| gutenberg (598) | 0.565 (0.516 to 0.611) | 0.529 (0.446 to 0.595) | 0.572 (0.507 to 0.631) | -0.036 (-0.084 to +0.006) | +0.007 (-0.053 to +0.071) | +0.043 (-0.014 to +0.094) |
| private (227) | 0.577 (0.534 to 1.000) | 0.609 (0.567 to 0.680) | 0.580 (0.000 to 0.638) | +0.033 (-0.366 to +0.051) | +0.003 (-1.000 to +0.024) | -0.030 (-0.634 to -0.008) |

The stored result holds arXiv, Gutenberg and private text apart; it has no figure for the two public sources together.

### Each role, all sources

`pass`: at least 0.60 with its lower end at least 0.50. `weak`: at least 0.50. `fail`: below.

<!-- t:roles -->
| Role | P | M | C |
| --- | ---: | ---: | ---: |
| `propose_or_recommend` | 0.706 (0.590 to 0.788) pass | 0.696 (0.577 to 0.775) pass | 0.671 (0.568 to 0.753) pass |
| `state_limitation_or_caveat` | 0.587 (0.505 to 0.669) weak | 0.581 (0.503 to 0.663) weak | 0.577 (0.479 to 0.669) weak |
| `compare_or_contrast` | 0.594 (0.536 to 0.649) weak | 0.621 (0.565 to 0.669) pass | 0.604 (0.538 to 0.667) pass |
| `define_or_classify` | 0.614 (0.527 to 0.686) pass | 0.606 (0.515 to 0.676) pass | 0.668 (0.587 to 0.738) pass |
| `describe_method_or_procedure` | 0.701 (0.645 to 0.754) pass | 0.724 (0.673 to 0.775) pass | 0.767 (0.723 to 0.804) pass |
| `report_finding_or_observation` | 0.633 (0.577 to 0.686) pass | 0.656 (0.609 to 0.696) pass | 0.646 (0.606 to 0.684) pass |
| `explain_mechanism_or_cause` | 0.639 (0.578 to 0.698) pass | 0.627 (0.571 to 0.684) pass | 0.622 (0.572 to 0.674) pass |
| `provide_background_or_context` | 0.526 (0.470 to 0.578) weak | 0.549 (0.489 to 0.608) weak | 0.619 (0.569 to 0.667) pass |

### Each role, differences between wordings

<!-- t:differences -->
| Role | M minus P | C minus P | C minus M |
| --- | ---: | ---: | ---: |
| `propose_or_recommend` | -0.010 (-0.048 to +0.021) | -0.034 (-0.098 to +0.035) | -0.024 (-0.080 to +0.041) |
| `state_limitation_or_caveat` | -0.005 (-0.034 to +0.024) | -0.009 (-0.068 to +0.048) | -0.004 (-0.066 to +0.056) |
| `compare_or_contrast` | +0.026 (-0.017 to +0.072) | +0.009 (-0.059 to +0.073) | -0.017 (-0.071 to +0.035) |
| `define_or_classify` | -0.008 (-0.064 to +0.039) | +0.055 (-0.011 to +0.121) | +0.063 (-0.021 to +0.148) |
| `describe_method_or_procedure` | +0.024 (+0.003 to +0.047) | +0.067 (+0.017 to +0.115) | +0.043 (-0.007 to +0.090) |
| `report_finding_or_observation` | +0.022 (-0.004 to +0.050) | +0.013 (-0.033 to +0.060) | -0.009 (-0.043 to +0.025) |
| `explain_mechanism_or_cause` | -0.012 (-0.069 to +0.036) | -0.016 (-0.051 to +0.021) | -0.005 (-0.048 to +0.045) |
| `provide_background_or_context` | +0.023 (-0.019 to +0.064) | +0.093 (+0.045 to +0.145) | +0.070 (+0.025 to +0.118) |

### Each role, public: arXiv

<!-- t:roles-arxiv -->
| Role | P | M | C |
| --- | ---: | ---: | ---: |
| `propose_or_recommend` | 0.659 (0.466 to 0.785) weak | 0.625 (0.439 to 0.754) weak | 0.527 (0.295 to 0.681) weak |
| `state_limitation_or_caveat` | 0.656 (0.554 to 0.743) pass | 0.660 (0.572 to 0.743) pass | 0.640 (0.519 to 0.742) pass |
| `compare_or_contrast` | 0.586 (0.509 to 0.651) weak | 0.629 (0.568 to 0.678) pass | 0.605 (0.522 to 0.674) pass |
| `define_or_classify` | 0.599 (0.503 to 0.676) weak | 0.596 (0.490 to 0.671) weak | 0.661 (0.568 to 0.741) pass |
| `describe_method_or_procedure` | 0.698 (0.640 to 0.748) pass | 0.724 (0.672 to 0.768) pass | 0.751 (0.705 to 0.790) pass |
| `report_finding_or_observation` | 0.670 (0.597 to 0.730) pass | 0.704 (0.656 to 0.748) pass | 0.700 (0.650 to 0.746) pass |
| `explain_mechanism_or_cause` | 0.614 (0.534 to 0.695) pass | 0.636 (0.579 to 0.695) pass | 0.610 (0.526 to 0.694) pass |
| `provide_background_or_context` | 0.586 (0.506 to 0.654) weak | 0.625 (0.558 to 0.686) pass | 0.693 (0.633 to 0.746) pass |

### Each role, public: Gutenberg

<!-- t:roles-gutenberg -->
| Role | P | M | C |
| --- | ---: | ---: | ---: |
| `propose_or_recommend` | 0.544 (0.272 to 0.754) weak | 0.556 (0.282 to 0.782) weak | 0.627 (0.500 to 0.757) pass |
| `state_limitation_or_caveat` | 0.422 (0.264 to 0.547) fail | 0.349 (0.200 to 0.506) fail | 0.374 (0.180 to 0.504) fail |
| `compare_or_contrast` | 0.601 (0.490 to 0.719) weak | 0.594 (0.456 to 0.718) weak | 0.589 (0.467 to 0.732) weak |
| `define_or_classify` | 0.750 (0.542 to 1.000) pass | 0.713 (0.576 to 1.000) pass | 0.709 (0.525 to 0.906) pass |
| `describe_method_or_procedure` | 0.346 (-0.006 to 0.815) fail | 0.346 (-0.006 to 0.798) fail | 0.805 (0.000 to 0.908) weak |
| `report_finding_or_observation` | 0.558 (0.417 to 0.667) weak | 0.536 (0.417 to 0.629) weak | 0.554 (0.465 to 0.638) weak |
| `explain_mechanism_or_cause` | 0.672 (0.585 to 0.745) pass | 0.580 (0.440 to 0.694) weak | 0.616 (0.563 to 0.675) pass |
| `provide_background_or_context` | 0.402 (0.326 to 0.469) fail | 0.368 (0.216 to 0.528) fail | 0.446 (0.330 to 0.557) fail |

### Each role, private

<!-- t:roles-private -->
| Role | P | M | C |
| --- | ---: | ---: | ---: |
| `propose_or_recommend` | 0.857 (0.764 to 1.000) pass | 0.854 (0.634 to 0.935) pass | 0.825 (0.000 to 0.938) weak |
| `state_limitation_or_caveat` | 0.296 (0.237 to 0.346) fail | 0.331 (0.209 to 0.413) fail | 0.380 (0.336 to 0.494) fail |
| `compare_or_contrast` | 0.654 (0.652 to 0.657) pass | 0.654 (0.652 to 0.657) pass | 0.655 (0.557 to 0.742) pass |
| `define_or_classify` | 0.380 (0.162 to 0.796) fail | 0.380 (0.162 to 0.796) fail | 0.591 (0.386 to 0.796) weak |
| `describe_method_or_procedure` | 0.524 (0.401 to 0.853) weak | 0.490 (0.397 to 0.796) fail | 0.500 (0.336 to 0.605) weak |
| `report_finding_or_observation` | 0.581 (0.459 to 0.703) weak | 0.645 (0.523 to 0.765) pass | 0.521 (0.493 to 0.574) weak |
| `explain_mechanism_or_cause` | 0.580 (0.391 to 0.919) weak | 0.691 (0.562 to 0.919) pass | 0.619 (0.493 to 0.826) weak |
| `provide_background_or_context` | 0.447 (0.363 to 0.524) fail | 0.473 (0.379 to 0.555) fail | 0.491 (0.481 to 0.509) fail |

### Counts

<!-- t:counts -->
| Role | P both / only Gemma / only Qwen | M both / only Gemma / only Qwen | C both / only Gemma / only Qwen |
| --- | ---: | ---: | ---: |
| `propose_or_recommend` | 76 / 7 / 53 | 71 / 4 / 55 | 69 / 6 / 58 |
| `state_limitation_or_caveat` | 114 / 33 / 110 | 113 / 28 / 117 | 85 / 18 / 96 |
| `compare_or_contrast` | 111 / 74 / 61 | 109 / 73 / 47 | 92 / 63 / 47 |
| `define_or_classify` | 145 / 47 / 112 | 132 / 45 / 106 | 121 / 16 / 93 |
| `describe_method_or_procedure` | 370 / 41 / 199 | 388 / 51 / 173 | 484 / 81 / 132 |
| `report_finding_or_observation` | 406 / 110 / 218 | 425 / 114 / 198 | 444 / 116 / 216 |
| `explain_mechanism_or_cause` | 235 / 157 / 59 | 224 / 147 / 70 | 212 / 164 / 48 |
| `provide_background_or_context` | 270 / 338 / 25 | 295 / 315 / 41 | 338 / 260 / 48 |

### Share of each role, per cent of the sentences

<!-- t:shares -->
| Role | P Gemma | P Qwen | M Gemma | M Qwen | C Gemma | C Qwen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `other` | 3.4 | 2.3 | 3.4 | 2.3 | 2.1 | 1.6 |
| `propose_or_recommend` | 3.2 | 4.9 | 2.9 | 4.8 | 2.9 | 4.8 |
| `state_limitation_or_caveat` | 5.6 | 8.5 | 5.4 | 8.8 | 3.9 | 6.9 |
| `compare_or_contrast` | 7.1 | 6.6 | 6.9 | 5.9 | 5.9 | 5.3 |
| `define_or_classify` | 7.3 | 9.8 | 6.7 | 9.1 | 5.2 | 8.2 |
| `describe_method_or_procedure` | 15.7 | 21.7 | 16.7 | 21.4 | 21.5 | 23.5 |
| `report_finding_or_observation` | 19.7 | 23.8 | 20.5 | 23.7 | 21.3 | 25.2 |
| `explain_mechanism_or_cause` | 14.9 | 11.2 | 14.1 | 11.2 | 14.3 | 9.9 |
| `provide_background_or_context` | 23.2 | 11.2 | 23.2 | 12.8 | 22.8 | 14.7 |

## What is confused with what

Share of all disagreements on a role that its largest pair holds:

<!-- t:largest -->
| Role | P: most often confused with | M: most often confused with | C: most often confused with |
| --- | ---: | ---: | ---: |
| `propose_or_recommend` | `provide_background_or_context` 45.0 % | `provide_background_or_context` 44.1 % | `provide_background_or_context` 31.2 % |
| `state_limitation_or_caveat` | `report_finding_or_observation` 24.5 % | `explain_mechanism_or_cause` 24.8 % | `report_finding_or_observation` 26.3 % |
| `compare_or_contrast` | `report_finding_or_observation` 36.3 % | `report_finding_or_observation` 41.7 % | `report_finding_or_observation` 38.2 % |
| `define_or_classify` | `describe_method_or_procedure` 25.2 % | `provide_background_or_context` 27.8 % | `describe_method_or_procedure` 31.2 % |
| `describe_method_or_procedure` | `provide_background_or_context` 39.2 % | `provide_background_or_context` 36.2 % | `provide_background_or_context` 27.2 % |
| `report_finding_or_observation` | `provide_background_or_context` 29.3 % | `provide_background_or_context` 30.8 % | `provide_background_or_context` 31.0 % |
| `explain_mechanism_or_cause` | `report_finding_or_observation` 37.5 % | `report_finding_or_observation` 33.6 % | `report_finding_or_observation` 39.2 % |
| `provide_background_or_context` | `report_finding_or_observation` 26.4 % | `report_finding_or_observation` 27.0 % | `report_finding_or_observation` 33.4 % |

Sentences in 1,000. "Gemma first" means that Gemma gave the first role of the pair and Qwen the second.

<!-- t:pairs -->
| Pair (first, second) | P: Gemma first / Qwen first | M: Gemma first / Qwen first | C: Gemma first / Qwen first |
| --- | ---: | ---: | ---: |
| `provide_background_or_context`, `report_finding_or_observation` | 34.3 / 2.3 | 30.9 / 5.7 | 34.7 / 4.6 |
| `provide_background_or_context`, `describe_method_or_procedure` | 33.9 / 1.9 | 29.3 / 1.5 | 20.6 / 1.5 |
| `explain_mechanism_or_cause`, `report_finding_or_observation` | 24.0 / 6.9 | 20.6 / 7.2 | 24.8 / 6.9 |
| `compare_or_contrast`, `report_finding_or_observation` | 10.7 / 8.0 | 11.4 / 7.6 | 8.0 / 8.0 |
| `provide_background_or_context`, `define_or_classify` | 15.2 / 0.0 | 14.1 / 1.9 | 10.3 / 0.0 |
| `define_or_classify`, `describe_method_or_procedure` | 11.1 / 4.2 | 9.5 / 5.0 | 3.0 / 9.9 |
| `state_limitation_or_caveat`, `report_finding_or_observation` | 5.3 / 8.0 | 3.8 / 8.4 | 2.7 / 8.8 |
| `provide_background_or_context`, `state_limitation_or_caveat` | 11.8 / 1.1 | 12.2 / 1.1 | 11.1 / 0.4 |
| `provide_background_or_context`, `explain_mechanism_or_cause` | 11.1 / 0.0 | 13.7 / 1.5 | 8.0 / 1.9 |
| `provide_background_or_context`, `propose_or_recommend` | 9.9 / 0.4 | 9.5 / 0.4 | 7.2 / 0.4 |
| `provide_background_or_context`, `compare_or_contrast` | 7.2 / 1.5 | 5.3 / 2.7 | 3.8 / 4.2 |

**Agreement bought with background** (decides nothing): of the sentences the readers disagreed on under P, how many both call background under the new wording.

<!-- t:background -->
| Wording | Disagreed under P | Now both background |
| --- | ---: | ---: |
| M | 852 | 34 |
| C | 852 | 83 |

## The label outcomes

No wording is frozen, so these are the outcomes that hold **if round 2 is invalid or does not take over** (`labels_if_round_2_is_invalid`, for M). No label is merged. `state_limitation_or_caveat` and `provide_background_or_context` would be shown as weak.

<!-- t:labels -->
| Role | State | Kept | Shown as weak | Merged into |
| --- | --- | ---: | ---: | ---: |
| `propose_or_recommend` | pass | yes | no | - |
| `state_limitation_or_caveat` | weak | yes | yes | - |
| `compare_or_contrast` | pass | yes | no | - |
| `define_or_classify` | pass | yes | no | - |
| `describe_method_or_procedure` | pass | yes | no | - |
| `report_finding_or_observation` | pass | yes | no | - |
| `explain_mechanism_or_cause` | pass | yes | no | - |
| `provide_background_or_context` | weak | yes | yes | - |

## Rule check

84 invented sentences; a missing answer is wrong. C is judged on all 84 and on the nine 1(c) cases alone, M on the nine only. P is reported and not judged.

<!-- t:rulecheck -->
| Wording | Reader | Judged on | Right | Share | Nine cases | Share of the nine | Holds |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| P | Gemma | the nine | 8 of 9 | 0.889 | 8 of 9 | 0.889 | yes |
| P | Qwen | the nine | 7 of 9 | 0.778 | 7 of 9 | 0.778 | **no** |
| M | Gemma | the nine | 8 of 9 | 0.889 | 8 of 9 | 0.889 | yes |
| M | Qwen | the nine | 8 of 9 | 0.889 | 8 of 9 | 0.889 | yes |
| C | Gemma | all 84 | 77 of 84 | 0.917 | 7 of 9 | 0.778 | **no** |
| C | Qwen | all 84 | 80 of 84 | 0.952 | 8 of 9 | 0.889 | yes |

The nine 1(c) cases, one by one:

<!-- t:nine -->
| Case | Invented sentence | Right role | Wrong answers |
| ---: | --- | --- | --- |
| 1 | As shown in Figure 4, test perplexity plateaus once the context window exceeds 4,096 tokens. | `report_finding_or_observation` | none |
| 2 | Earlier longitudinal audits by Mercer and Sato (2020) recorded a 22% attrition rate among rural clinics. | `provide_background_or_context` | none |
| 3 | Proposition 2 establishes that the regularized estimator achieves minimax squared error of order n^{-2/3} over Sobolev balls. | `report_finding_or_observation` | C Gemma: `provide_background_or_context` |
| 4 | The encoder maps each input patch to a 512-dimensional vector via three depthwise-separable convolutional blocks. | `describe_method_or_procedure` | none |
| 5 | Following the variance-stabilizing protocol of Anscombe (1948), raw photon counts are square-root transformed prior to ridge regression. | `describe_method_or_procedure` | none |
| 6 | In their 2017 benchmark, Delacroix et al. collected tri-axial vibration traces from fourteen wind-tunnel airfoils at Mach 0.4. | `provide_background_or_context` | P Qwen: `describe_method_or_procedure` |
| 7 | Increasing annealing temperature from 450 C to 600 C reduced sheet resistivity by 31% across all twelve wafers. | `report_finding_or_observation` | none |
| 8 | Sheet resistivity drops above 550 C because grain-boundary coalescence eliminates carrier-scattering traps along the film interface. | `explain_mechanism_or_cause` | none |
| 9 | The absence of a secondary endothermic peak at 320 C indicates that residual solvent fully evaporated during vacuum drying. | `report_finding_or_observation` | P Gemma: `explain_mechanism_or_cause`; P Qwen: `explain_mechanism_or_cause`; M Gemma: `explain_mechanism_or_cause`; M Qwen: `explain_mechanism_or_cause`; C Gemma: `explain_mechanism_or_cause`; C Qwen: `explain_mechanism_or_cause` |

- C misses its bar by one invented sentence. Case 9 is wrong for both readers under every wording, so in practice a reader must get the other eight right.
- Qwen gets `7` of `9` under P. P is not judged.

## CSAbstruct `dev`

Share of a reader's answers that match the crowd label (1,715 sentences with the label background, method or result). A guard trips if the share falls by more than 0.03, or if the interval of the change lies wholly below 0.

<!-- t:csabstruct -->
| Reader | P | M | C | M minus P | C minus P |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gemma | 0.528 | 0.540 | 0.542 | +0.012 (+0.003 to +0.021) | +0.014 (+0.001 to +0.027) |
| Qwen | 0.484 | 0.499 | 0.520 | +0.015 (+0.008 to +0.022) | +0.036 (+0.022 to +0.050) |

## The two marks (D-134)

**`cites_source`:** P is kept. Conditions of N that failed: lower end of N minus P, pooled; N minus P on the private sentences.

| Sentences | Wording | Kappa | Both yes | Only Gemma | Only Qwen | Counted | N minus P |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pooled | P | 0.876 (0.836 to 0.914) | 317 | 72 | 4 | 2624 |  |
| pooled | N | 0.890 (0.852 to 0.926) | 301 | 56 | 8 | 2624 | +0.014 (-0.008 to +0.036) |
| private | P | 0.488 (0.000 to 0.647) | 13 | 23 | 0 | 229 |  |
| private | N | 0.452 (0.321 to 0.551) | 10 | 21 | 0 | 229 | -0.036 (-0.106 to +0.071) |
| public | P | 0.907 (0.871 to 0.937) | 304 | 49 | 4 | 2395 |  |
| public | N | 0.921 (0.893 to 0.945) | 291 | 35 | 8 | 2395 | +0.014 (-0.008 to +0.037) |
| without split requests | P | 0.876 (0.836 to 0.914) | 317 | 72 | 4 | 2624 |  |
| without split requests | N | 0.890 (0.852 to 0.926) | 301 | 56 | 8 | 2624 | +0.014 (-0.008 to +0.036) |

| Check sentences right | Gemma | Qwen |
| --- | ---: | ---: |
| P | 16 of 16 | 16 of 16 |
| N | 16 of 16 | 16 of 16 |

Answered 0.998; repeated Gemma 1.000, Qwen 1.000. Reader against reader in the kept wording: 0.876 (0.836 to 0.914), pass.

**`comparative_or_contrastive`:** P is kept. Conditions of N that failed: lower end of N minus P, pooled.

| Sentences | Wording | Kappa | Both yes | Only Gemma | Only Qwen | Counted | N minus P |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pooled | P | 0.620 (0.557 to 0.684) | 222 | 208 | 16 | 2623 |  |
| pooled | N | 0.649 (0.578 to 0.716) | 197 | 162 | 19 | 2623 | +0.029 (-0.005 to +0.064) |
| private | P | 0.506 (0.462 to 0.586) | 8 | 13 | 1 | 229 |  |
| private | N | 0.650 (0.644 to 0.657) | 8 | 8 | 0 | 229 | +0.144 (+0.071 to +0.182) |
| public | P | 0.625 (0.557 to 0.689) | 214 | 195 | 15 | 2394 |  |
| public | N | 0.648 (0.573 to 0.718) | 189 | 154 | 19 | 2394 | +0.023 (-0.011 to +0.060) |
| without split requests | P | 0.620 (0.557 to 0.684) | 222 | 208 | 16 | 2621 |  |
| without split requests | N | 0.649 (0.578 to 0.716) | 197 | 162 | 19 | 2621 | +0.029 (-0.005 to +0.064) |

| Check sentences right | Gemma | Qwen |
| --- | ---: | ---: |
| P | 16 of 16 | 16 of 16 |
| N | 16 of 16 | 15 of 16 |

Answered 0.998; repeated Gemma 0.994, Qwen 1.000. Reader against reader in the kept wording: 0.620 (0.557 to 0.684), pass.

N misses on `cites_source` because its gain over P is not shown (the interval includes 0) and because it is lower than P on the private sentences. It misses on `comparative_or_contrastive` only because the lower end of its gain is `-0.005` and had to be above 0; the private condition held there. Under N both readers passed the check for both marks.

Earlier figures, reader against reader in the present wording, beside and deciding nothing:

| Mark | MV-67 | MV-73 | MV-78 | OOD-01 (public) |
| --- | ---: | ---: | ---: | ---: |
| `cites_source` | 0.694 | 0.617 | 0.520 | 0.887 |
| `comparative_or_contrastive` | 0.631 | 0.475 | 0.592 | 0.598 |
| `evaluative` | 0.626 | - | 0.648 | 0.597 |

MV-73 read `cites_source` with a prompt that differs in cross-reference names (freeze record, section 6).

## `epistemic_certainty`

Verbatim from `results-round-1.json`:

<!-- j:certainty -->
```json
{
  "kappa": 0.935313,
  "ci95": [
    0.83879,
    0.98559
  ],
  "both_yes": 42,
  "sentences": 338,
  "word_list_hits": 43,
  "list_agreement": 0.987988,
  "shared_answers": 333,
  "outcome": "word_list"
}
```

- **Outcome: the word list.** Two of the three conditions hold: kappa and its lower end, and at least 30 agreed yes. The third does not: the list agrees with the readers' shared answer on `0.988` of the sentences, and a trained mark needed less than 0.80. On these sentences the list already does what the mark would do.
- **Measured (D-141):** `sentences` is `338` of `343`, above the bar of 326. "Unsure" counts as unanswered; neither reader said it here. Gemma left `5` cues unanswered, Qwen `3`.
- **The stability of the certainty answers was not measured.** The cues are read once, and a repair would not read them again.

## `orient`, the derived label (decides nothing)

Background and `signposting_or_metadiscourse` = yes.

<!-- t:orient -->
| Wording | Kappa | Both yes | Sentences |
| --- | ---: | ---: | ---: |
| P | 0.573 (0.472 to 0.664) | 54 | 2621 |
| M | 0.561 (0.458 to 0.648) | 52 | 2620 |
| C | 0.692 (0.618 to 0.764) | 75 | 2621 |

## Answers, repeats and requests split

- **Answered by both readers in every wording:** `0.998` of the sample (`2624` of `2629` sentences) and `1.000` of CSAbstruct.
- **Enough repeats to count them (D-143 item 2):** `249` of `249` repeated sentences have a role in both readings, for each reader and each wording; the bar is `95 %`. Round 1 is measured.
- **Roles repeated:** Gemma `0.983` (`734` of `747` answers), Qwen `0.999` (`746` of `747`). The marks' own repeat shares stand above.
- **Cut answers:** `1`, from Qwen. **Requests that timed out or got no reply:** `0`.
- The fallback was needed for `11` jobs of Gemma and `15` of Qwen, out of `5190` each. `8` more single-sentence requests (certainty cues) stayed unanswered after three attempts.

Jobs that were asked in parts, both passes:

<!-- t:splits -->
| Stage | Wording | Gemma | Qwen |
| --- | --- | ---: | ---: |
| rulecheck | `C` | 0 | 0 |
| rulecheck | `M` | 0 | 0 |
| rulecheck | `P` | 0 | 0 |
| markcheck | `cites_source:N` | 0 | 0 |
| markcheck | `cites_source:P` | 0 | 0 |
| markcheck | `comparative_or_contrastive:N` | 0 | 0 |
| markcheck | `comparative_or_contrastive:P` | 0 | 0 |
| round1 | `C` | 0 | 2 |
| round1 | `M` | 0 | 5 |
| round1 | `P` | 0 | 5 |
| round1 | `signposting` | 2 | 0 |
| marks | `cites_source:N` | 2 | 0 |
| marks | `cites_source:P` | 1 | 0 |
| marks | `comparative_or_contrastive:N` | 4 | 0 |
| marks | `comparative_or_contrastive:P` | 2 | 0 |
| csabstruct | `C` | 0 | 0 |
| csabstruct | `M` | 0 | 3 |
| csabstruct | `P` | 0 | 0 |
| cues | `certainty` | 0 | 0 |

Agreement without the sentences of such requests (decides nothing):

<!-- t:without -->
| Without split requests | P | M | C | M minus P | C minus P | C minus M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2616 | 0.622 (0.593 to 0.651) | 0.633 (0.608 to 0.658) | 0.660 (0.635 to 0.686) | +0.011 (-0.008 to +0.030) | +0.038 (+0.012 to +0.063) | +0.027 (+0.004 to +0.049) |

Requests. "More than one request" counts retries and the parts of a split. Minutes are the gateway's reply times.

<!-- t:requests -->
| Reader | Stage | Jobs | Requests | Jobs with more than one request | Split | Cut | Jobs with an error | Sentences unanswered | Unsure | Minutes | Starts |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma | rulecheck | 252 | 252 | 0 | 0 | 0 | 0 | 0 | 0 | 4.8 | 1 |
| Gemma | markcheck | 64 | 64 | 0 | 0 | 0 | 0 | 0 | 0 | 0.1 | 1 |
| Gemma | round1 | 1802 | 1818 | 2 | 2 | 0 | 0 | 4 | 0 | 18.8 | 1 |
| Gemma | marks | 1844 | 1912 | 9 | 9 | 0 | 0 | 16 | 1 | 10.9 | 1 |
| Gemma | csabstruct | 885 | 885 | 0 | 0 | 0 | 0 | 0 | 0 | 10.2 | 1 |
| Gemma | cues | 343 | 353 | 5 | 0 | 0 | 0 | 5 | 0 | 0.5 | 1 |
| **Gemma** | **all** | 5190 | 5284 | 16 | 11 | 0 | 0 | 25 | 1 | 45.3 |  |
| Qwen | rulecheck | 252 | 252 | 0 | 0 | 0 | 0 | 0 | 0 | 3.0 | 1 |
| Qwen | markcheck | 64 | 64 | 0 | 0 | 0 | 0 | 0 | 0 | 0.4 | 1 |
| Qwen | round1 | 1802 | 1877 | 13 | 12 | 1 | 0 | 13 | 0 | 69.3 | 1 |
| Qwen | marks | 1844 | 1844 | 0 | 0 | 0 | 0 | 0 | 0 | 41.2 | 1 |
| Qwen | csabstruct | 885 | 897 | 3 | 3 | 0 | 0 | 0 | 0 | 27.4 | 1 |
| Qwen | cues | 343 | 349 | 3 | 0 | 0 | 0 | 3 | 0 | 2.9 | 1 |
| **Qwen** | **all** | 5190 | 5283 | 19 | 15 | 1 | 0 | 16 | 0 | 144.1 |  |

## What is and is not supported

**Supported, for these two readers on these sentences:**

- The two readers agree more under C than under P, and the interval excludes 0. They also agree more under C than under M, by `+0.026` (`+0.002` to `+0.048`).
- C's largest gains are in `provide_background_or_context` (`+0.093`) and `describe_method_or_procedure` (`+0.067`) against P. No role fell by more than 0.05.
- The gain was not bought by a loss against CSAbstruct: each reader matches the crowd labels slightly more often under M and C than under P. This does not hold for background: the abstract sentences that both readers call background match the crowd label less often under C (`348` of `513`, 67.8 %) than under P (`342` of `473`, 72.3 %) or M (`353` of `485`, 72.8 %). Counted by the D-023 audit, after the fact and read by no rule.
- The largest disagreement is the same in every wording: Gemma says background where Qwen says finding. Under C the second largest is no longer background against method but Gemma's explanation against Qwen's finding (`24.8` in 1,000). C narrows background against method (from `33.9` to `20.6` sentences in 1,000) and not for finding (`34.3` and `34.7`).

**Not supported:**

- **That C or M labels more sentences correctly.** The crowd labels cover three roles on abstracts. For the rest only a person can tell.
- **That C's gain is free of agreement bought with background.** `83` of the `852` sentences the readers disagreed on under P became agreed background under C, against `34` under M. The collapse guard does not see this, and nobody judged those sentences. In the other direction, `24` sentences that both called background under P are disagreed on under C. Counted by the D-023 audit, after the fact and read by no rule:

  | Became agreed background | Sentences | Only Gemma moved | Only Qwen moved | Both moved |
  | --- | ---: | ---: | ---: | ---: |
  | C, all | 83 | 12 | 60 | 11 |
  | C, public | 76 | 12 | 54 | 10 |
  | C, private | 7 | 0 | 6 | 1 |
  | M, all | 34 | 4 | 25 | 5 |
  | M, public | 33 | 4 | 24 | 5 |
  | M, private | 1 | 0 | 1 | 0 |

  - In the `60`, Gemma already said background. Qwen had said method `26` times, finding `13`, compare `6`, other `5`, propose `4`, define `4` and limitation `2`.
  - **Worst case:** with the `83` counted as still disagreeing, C's gain over P is `+0.0002` (`-0.024` to `+0.025`) and not `+0.037`. It is a worst case because it takes away gains and keeps losses; with the `24` put back too it is `+0.011` (`-0.013` to `+0.034`).
  - **Against a pure fallback:** on the `1,895` sentences where nobody says background under P or C, kappa still rises from `0.707` to `0.731`, and more sentences became agreed method (`108`) than agreed background.
  - **For a fallback:** on CSAbstruct `99` sentences became agreed background in the same way. The crowd calls `27` of them background, `27` method, `9` result, `35` objective and `1` other. Of the `63` with a scored label 43 % are background, against 41 % of all scored sentences the readers disagreed on under P. C's text puts a document's aims under background, so the `35` may follow its rule.
- **Anything firm about private text.** `229` sentences in `3` documents were read and `227` count for the roles. The interval of C minus P there runs from `-1.000` to `+0.024`.
- **That literary text works as well.** On Gutenberg `state_limitation_or_caveat` and `provide_background_or_context` fail under every wording.
- **That N is worse than P for the two marks.** Its gain was not shown; that is all.

## Evidence

| Step | Result | Lease |
| --- | --- | --- |
| `verify-freeze`, before the first request | ok, 8 files | `03cb2e9c32` |
| `read --reader qwen --round 1` | exit 0, 5,190 jobs | `70f21f28e9` |
| `read --reader gemma --round 1` | exit 0, 5,190 jobs | `bbbbd614d4` |
| `score --round 1` | exit 0, valid, `round_2` | `ecc09e2335` |
| Refused before D-142, no request sent | exit 1, both readers | `39e15df8cd`, `a74922bb3f` |

**Unloading (D-089).** The record's command ran for both models after the score, when no repair was ordered: Gemma under lease `191080a116`, Qwen under `275a86f8f3`, both exit 0. Both answered `left loaded`, because lane R313/A595 of this project holds leases on the same two models. Under D-089 the last lane that uses them unloads them.

Private outputs: `/work/embed-write/output/moves/mv127-r313/`, the journals in `run/` and `results-round-1.json`. The checks at the final head stand in the pull request.
