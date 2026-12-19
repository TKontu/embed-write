# OOD-05 Step 2 results: the self-consistency-filtered public top-up set (R313/A576)

## Plain reading

- **The top-up gate passed** (`topup_gate_verdict = topup_gate_passed`), in one run without a halt or a resume.
- **Role labels:** `639` of `837` candidates were kept. Both reads agreed on `644` (`76.9 %`); `5` of those agreed on `other`, which is never a label.
- **Role heads:** all `8` reach the effective floor of `25`. The smallest is `state_limitation_or_caveat` with `40`.
- **Marks:** both mark heads are masked. `epistemic_certainty` misses all three of its conditions; `boosted` misses agreement. The dataset holds **no mark label at all**.
- **Spend:** `$2.85` by the module's ledger, against a cap of `$10.00` and an estimate of `$5.50`.
- **Main catch for the next freeze:** `414` of the `639` role labels stand in sections that also hold OOD-01 evaluation sentences. Dropping those sections leaves `225` labels, and only `4` of `8` heads at `25` or more.

## What this is not

- LLM-built and provisional (D-110, D-115, D-117, D-119). No expert or operator judgment is in it.
- Both reads come from one model, `deepseek-v4-pro`. Agreement shows that the model is stable, **not that the label is correct**; an error shared by both reads passes the filter.
- Not a gate pass in the project's sense: `0` of `12` gates read passed. `topup_gate_passed` only says that the pre-registered conditions of this set were met.
- The private `test_half` is untouched. No private text was read or sent; the requests held public arXiv CC BY and Project Gutenberg text, plus the module's synthetic smoke sentences.
- It decides nothing for MV-33, MV-43, MV-44 or MV-46. Nothing was trained and MV-122 was not touched.

## Pre-registered verdicts

Verbatim from `results.json`:

```
run_integrity_verdict = valid_run
role_topup_verdict = role_topup_sufficient
mark_topup_verdict = rare_marks_masked
topup_gate_verdict = topup_gate_passed
```

| Condition | Measured | Needed | Met |
| --- | ---: | ---: | --- |
| Role read coverage | `1.0` | `0.95` | yes |
| Mark read coverage | `1.0` | `0.95` | yes |
| I9 violations | `0` | `0` | yes |
| Labelled OOD-01 evaluation sentences | `0` | `0` | yes |
| Run spend (USD) | `2.85361` | at most `10.00` | yes |
| Smoke accuracy, each of the four prompts | `1.0` | `0.75` roles, `0.80` marks | yes |
| Budget halt | none | none | yes |
| Role acceptance | `0.7694` | `0.60` | yes |
| Role labels kept | `639` | `310` | yes |
| Role heads at `25` or more | `8` | `6` | yes |

The floors `310` and `25` are the effective values of Planner Amendment 1 for `837` candidates, fixed before any request. The planned values were `500` and `40`. This result also meets those: `639` labels, and all `8` heads at `40` or more.

Cohen's kappa between the two role reads is `0.7354`.

## Role labels

Acceptance is the share of candidates on which both reads agree, as pre-registered. It counts agreed `other`, so "kept" can be lower.

| Stratum | Candidates | Agreed | Kept | Acceptance |
| --- | ---: | ---: | ---: | ---: |
| `rare_compare` | 250 | 196 | 196 | 0.784 |
| `rare_define` | 86 | 68 | 66 | 0.791 |
| `rare_propose` | 120 | 92 | 92 | 0.767 |
| `rare_limitation` | 150 | 104 | 103 | 0.693 |
| `pair_background_method` | 34 | 28 | 28 | 0.824 |
| `pair_background_finding` | 34 | 29 | 29 | 0.853 |
| `pair_explain_finding` | 33 | 29 | 29 | 0.879 |
| `unfiltered` | 130 | 98 | 96 | 0.754 |
| **All** | **837** | **644** | **639** | **0.769** |

By source: arXiv `366` of `445` agreed (`0.822`), `364` kept; Gutenberg `278` of `392` agreed (`0.709`), `275` kept.

A stratum names the cue words that selected the sentence, not its label. The next table counts labels. Its last column leaves out every section that holds an OOD-01 evaluation sentence.

| Head | Kept | Effective floor | At floor | Documents | Kept outside evaluation sections |
| --- | ---: | ---: | --- | ---: | ---: |
| `propose_or_recommend` | 104 | 25 | yes | 26 | 59 |
| `state_limitation_or_caveat` | 40 | 25 | yes | 22 | 15 |
| `compare_or_contrast` | 57 | 25 | yes | 26 | 23 |
| `define_or_classify` | 82 | 25 | yes | 25 | 26 |
| `describe_method_or_procedure` | 74 | 25 | yes | 24 | 4 |
| `report_finding_or_observation` | 75 | 25 | yes | 25 | 14 |
| `explain_mechanism_or_cause` | 99 | 25 | yes | 25 | 54 |
| `provide_background_or_context` | 108 | 25 | yes | 33 | 30 |
| **All** | **639** | **310** | **8 of 8** | **39** | **225** |

Two further observations, neither of them pre-registered:

- At least one read flagged an ambiguous boundary on `459` of the `639` kept labels. Agreement therefore does not mean that the sentence was an easy case.
- The two framings lean differently. Read 1 gave `compare_or_contrast` `93` times and `report_finding_or_observation` `86` times; read 2 gave them `68` and `130` times.

## Marks

| Head | Agreement (needs `0.95`) | Kappa | Agreed positives (needs `30`) | Documents with one (needs `10`) | Outcome |
| --- | ---: | ---: | ---: | ---: | --- |
| `epistemic_certainty` | 0.9037 | 0.4318 | 15 | 9 | masked |
| `boosted` | 0.7054 | 0.3637 | 58 | 10 | masked |

| Stratum | Candidates | `epistemic_certainty` agreed | of these yes | `boosted` agreed | of these yes |
| --- | ---: | ---: | ---: | ---: | ---: |
| `certainty_cue` | 55 | 38 | 12 | 40 | 34 |
| `booster_cue` | 150 | 135 | 1 | 69 | 20 |
| `hard_negative_cue` | 148 | 146 | 2 | 140 | 4 |
| **All** | **353** | **319** | **15** | **249** | **58** |

The disagreement runs one way. For `epistemic_certainty`, read 1 said yes `15` times and read 2 `49` times. For `boosted`, it was `156` and `64`. So the wording of the question moves the answer on both heads, and this run cannot say which wording is right. The amendment expected `epistemic_certainty` to be masked.

## What the set holds

- `topup_dataset.jsonl`: `263` whole sections from `39` documents (`102` arXiv, `161` Gutenberg) with `639` role labels and no mark label, in MV-122's row format.
- `topup_sentences.jsonl`: the audit trail, one row for each of the `639` labelled sentences. Both masked mark heads are null there.

## Use limits

1. **OOD-01 is context-exposed (audit finding M1, D-125 item 5).** No evaluation sentence has a label here, but the rows hold whole sections. Among the candidates, `162` sections hold up to `2,250` of OOD-01's `3,360` evaluation sentences. In the finished set it is `140` sections with `1,988` evaluation sentences as unlabelled context. A model trained on this set must not report OOD-01 as document-disjoint. A top-up freeze must either **drop those sections or state the exposure**.
2. **Dropping them is costly.** It leaves `123` sections and `225` role labels. That is below the `310` and the `6` heads at floor that this gate asked for, with `describe_method_or_procedure` at `4`. The passed gate covers the full set only, not the reduced one.
3. **The set is cue-enriched.** Fit no calibration and no threshold on it, and read no class frequency from it.
4. **MV-122's reader accepting the file proves format only**, not label quality.
5. A checkpoint with this set needs its own freeze (D-123 item 4).

## Spend and requests

| Ledger item | Value |
| --- | ---: |
| Requests sent | 1,025 |
| Reserved in total, worst case for each request (USD) | 13.927819 |
| Settled in total (USD) | 2.853610 |
| Reservations left unsettled | 0 |
| Replies billed above their reservation | 0 |
| Spent on the DeepSeek line before this run (USD) | 3.41 |
| **Cumulative on the DeepSeek line (USD)** | **6.26** of `50.00` |

- The reserved total is above the cap by design: a reservation is replaced by the settled amount when its reply arrives, so the two are never both outstanding. The committed sum ended at `$2.85`.
- The ledger prices the provider's reported token counts at the frozen peak rates, with cache hits at the peak cache rate. **The provider's bill was not read.** The run fell on a Saturday, which the pricing page lists as off-peak at half the peak rates, so the bill may be lower.
- Rates were checked before the first request, at `2026-12-19T03:13:36Z`, on the public pricing page: `deepseek-v4-pro` peak `$1.32` input and `$3.96` output per 1M tokens, equal to the frozen values.
- `1,016` batches and `8` smoke requests make `1,024`, so there was `1` retry, after a reply that did not parse completely. All `1,016` batches ended `ok`. Transport failures `0`, halts `0`, resumes `0`.

## Commands and leases

Run from the lane worktree at `08cbc4579cec8cdf749438680a9c787004dc3fd6`. All four commands were submitted exactly as the runbook writes them, each once, in this order. Claim `cpu:2` and thread cap `2` throughout; `--allow-cloud` on `adjudicate` only.

| Command | Lease | Exit | Note |
| --- | --- | ---: | --- |
| `verify-freeze` | `bc466941d3` | 0 | `ok = true`, `files = ["freeze.json"]` |
| `build-batches` | `a99af5e452` | 0 | `837` role and `353` mark candidates, `1,016` requests, `$5.498836`, scale `1.0` |
| `adjudicate --allow-cloud` | `a1c6e075c8` | 0 | `03:13:46Z` to `03:55:02Z`, 41 min |
| `evaluate` | `ae34d2ed12` | 0 | finished `03:55:15Z` |
| Counts for this record (read-only, not a frozen step) | `442ac922ea` | 0 | strata, documents and evaluation-section counts |

No local model was loaded, so there was nothing to unload. The checks at the final head are in the pull request.

## Artifact SHA-256

Private files in `/work/embed-write/output/public-ood-topup/`:

| File | SHA-256 |
| --- | --- |
| `freeze.json` | `e33ee78b68294fbda7cd9257dc54a04834a9d2d93cb43be02443d723bf9624e9` |
| `batches_manifest.json` | `c8a027b4817f0566dbb03595145dbef89e193e85d383029fa7d77a4d62e02307` |
| `smoke_result.json` | `a2da87129a647c43d0c6f13fe5a301cf49c82c6118f9658fdcece5ef5488862b` |
| `spend_ledger.jsonl` | `c92862d4511c02bf87d4f0e3ba8239217aa783f13a9cfc89bb3cb890e8ea6afa` |
| `journal.jsonl` | `8917e87a296bd13db89b49f7e8f52430aacea94a7824f8711cf27e8dfd665283` |
| `adjudicate_summary.json` | `f05e4acc610823cdab0931972431b385895d32fca715c2ae4dc958879e6d760c` |
| `topup_dataset.jsonl` | `eb3e5ee461fb80023de7ca693298d39d427f4a6baba34477224e76a413e9ac2c` |
| `topup_sentences.jsonl` | `7ed232cd41537d610f2d2ca59214873592c169897b97f8cc60162b250ac69521` |
| `results.json` | `df54c69eb939140a176a4de923fbf1fb50a4eaca2ad0c50bb3f1768447305108` |
| `adjudicate.lock` (empty) | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |

Preregistration record: `fbb3769eca0c82396cc3cd951fa46b4a75e94c806eccdf686a473d2e6248ad56`. Next: the planner's D-023 audit.
