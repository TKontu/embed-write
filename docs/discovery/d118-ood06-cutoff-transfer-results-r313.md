# OOD-06 · D-118 The repetition cut-off, transferred and not refit: Step 2 results (R313)

**Plain reading: yes, against the bars set here.** One cut-off for the zero-shot NLI score, taken from the private discovery labels alone (`5.5625`), works unchanged on the `40` public documents: it catches `459` of `480` LLM-written paraphrases and leaves alone `100` of `108` recap pairs and `233` of `240` topical-overlap pairs. The frozen verdict is `cutoff_transfers`. It pools `12` recap pairs from prose; read on the `96` arXiv recap pairs alone (`93` of `96`) it is also `cutoff_transfers`, so the two readings do not differ for this score. They do differ for the secondary `bge_cosine` score (section 4). **Recap in prose is unmeasured** (`2` documents, `12` pairs), so the "yes" does not cover telling a recap from a repetition in prose.

| `deberta_nli_bidir_min`, all `40` public documents | Public, private cut-off unchanged | 95 % interval | Bar | MV-117 at the same cut-off (private, in-sample) | OOD-04 at cut-offs refit on public labels |
| --- | ---: | :---: | ---: | ---: | ---: |
| Recall on paraphrases | **`0.9563`** (`459` of `480`) | `0.9333` to `0.9750` | `>= 0.80` (the lane's, not OOD-04's) | `0.9434` (`300` of `318`) | `0.9458` (`454` of `480`, derived) |
| Recap specificity, all `108` pairs (**governs**) | **`0.9259`** (`100` of `108`) | `0.8241` to `0.9917` | `>= 0.80` (OOD-04) | `0.9833` (`59` of `60`) | `0.9352` (`101` of `108`) |
| Recap specificity, `96` arXiv pairs (`not_a_rule`) | `0.9688` (`93` of `96`) | `0.9333` to `1.0000` | none of its own | as above | `0.9792` (`94` of `96`) |
| Topical-overlap specificity | **`0.9708`** (`233` of `240`) | `0.9458` to `0.9917` | `>= 0.80` (OOD-04) | `0.9793` (`142` of `145`) | `0.9708` (`233` of `240`) |

- **The recall bar is the lane's (audit M1).** OOD-04 froze bars for the two specificities and none for recall. The recall bar `0.80` was set by the lane of OOD-06 Step 1 and committed before the cut-offs were fitted.
- **The frozen summary governs (audit M2).** It reads recap specificity over all `108` pairs, `12` of them from prose. The arXiv-only reading stands beside it and is not a rule.
- **This run was not blind to public results.** It is a rule-bound transfer: the cut-off came from MV-117's stored scores by a rule fixed beforehand, but OOD-04's public figures were known to the planner and the lane. Two figures known before the freeze are missing from the runbook (audit m2): the balanced accuracy `0.9528` of this score at refit cut-offs, and its prose recap specificity `0.583`.
- **The bars read point estimates.** For this score the lower interval bounds in the three governing rows are above `0.80` too; that is an observation, not a rule.

> **Standing (D-023, D-034, D-069, D-081, D-118, D-123, I9):** LLM-built and provisional. Every positive pair holds LLM-written text (a local model's paraphrase of a sentence) and no negative does; the labels of the negatives are assumed from section types, not judged. No expert or operator judgment. Not a gate pass: `0` of `12` gates read passed, and this does not change that. Unwired in product code. CPU only, `$0.00` USD, no model run. `test_half` was not read by this row. This record holds no pair text and no document or section id.

- **Row and lane:** `OOD-06` Step 2 of `docs/todo-01-experiments.md`, lane `R313/A583` (2026-12-19), Claude Code (D-120), Claude Opus 5.5.
- **Tree:** the lane worktree at `1749375c0a5d61bfe28485d6afcc76533c34ae84`. The four files of the freeze PR `#1653` are byte-identical there to its audited head `5f0973a6ae0489af504cd8fcf9140cf9eb6cbbbd`. No frozen file was changed.
- **Frozen protocol:** runbook `docs/discovery/d118-ood06-cutoff-transfer-r313.md`; tracked record `experiments/preregistration/d118_ood06_cutoff_transfer.json`, SHA-256 `51de4f22719e78240db388f60491d72a6067ff7324cf3800727eba731f110d7c` (the anchor of the freeze, audit m4).

## 1. Verdicts, verbatim from `results.json`

| Axis or reading | Value | Rule or not |
| --- | --- | --- |
| `ood06_cutoff_transfer_verdict` (primary arm, all `40` documents) | **`cutoff_transfers`** | The frozen summary |
| `not_a_rule.summary_if_recap_were_read_on_arxiv_pairs_only` | `cutoff_transfers` | Not a rule |
| `stratum_readings.stem_arxiv` (`30` documents) | `cutoff_transfers` | Frozen stratum reading |
| `stratum_readings.gutenberg_prose` (`10` documents) | `transfers_against_topical_overlap_recap_unmeasured` | Frozen stratum reading |
| `recap_in_prose` | `unmeasured` | Fixed, whatever the figures |
| `other_arm_readings.bge_cosine`: `all` / `stem_arxiv` / `gutenberg_prose` | `cutoff_transfers_in_part` / `cutoff_transfers` / `transfers_against_topical_overlap_recap_unmeasured` | Secondary; the summary never reads it |
| `other_arm_readings.factcg_bidir_min`: `all` / `stem_arxiv` / `gutenberg_prose` | `cutoff_does_not_transfer` / `cutoff_does_not_transfer` / `does_not_transfer_against_topical_overlap_recap_unmeasured` | Secondary; the summary never reads it |

No verdict comes from a missing input: every figure a rule reads is present and finite.

## 2. Basis

- **Public pairs (OOD-04's stored scores and labels):** `828` pairs from `40` open-licence or public-domain documents. Labels are built by rule and by local LLMs.

| Stratum | Documents | Paraphrases | Recap | Topical overlap | Documents with a recap pair |
| --- | ---: | ---: | ---: | ---: | ---: |
| `stem_arxiv` | `30` | `360` | `96` | `180` | `16` |
| `gutenberg_prose` | `10` | `120` | `12` | `60` | `2` |
| All | `40` | `480` | `108` | `240` | `18` |

- **MV-117's pairs, where the cut-offs come from:** `523` pairs (`318` paraphrases, `60` recap, `145` topical overlap). They come from `17` private discovery documents, the recap pairs from `6` (audit m1; the runbook's section 8 says `24`, which is the size of the population they were mined from). The private recap side of the cut-off therefore rests on few documents.
- **The MV-117 column is in-sample:** the cut-off was chosen on those same pairs, so those figures flatter it.
- **The OOD-04 column uses cut-offs refit on public labels,** out of fold by document. OOD-04 stored no recall at them. The recall figures are derived here from its stored figures: twice the balanced accuracy, minus the specificity on all non-paraphrase pairs. Each comes out as a whole number of pairs, and the two strata add up to the total.
- **Intervals:** whole-document bootstrap, `2,000` draws, seed `606100`, 2.5th to 97.5th percentile.
- **Rule:** a pair is flagged as a repetition when its score `>=` the cut-off. The cut-offs maximize Youden's J on MV-117's pairs.

## 3. Primary score by stratum

`deberta_nli_bidir_min`, cut-off `5.5625` (`0x1.6400000000000p+2`).

| Stratum | Figure | Public, private cut-off unchanged | 95 % interval | Bar | OOD-04 at refit cut-offs |
| --- | --- | ---: | :---: | ---: | ---: |
| `30` arXiv documents | Recall on paraphrases | `0.9500` (`342` of `360`) | `0.9250` to `0.9750` | `>= 0.80` | `0.9361` (`337`, derived) |
| | Recap specificity | `0.9688` (`93` of `96`) | `0.9333` to `1.0000` | `>= 0.80` | `0.9792` (`94`) |
| | Topical-overlap specificity | `0.9889` (`178` of `180`) | `0.9722` to `1.0000` | `>= 0.80` | `0.9889` (`178`) |
| `10` Gutenberg documents | Recall on paraphrases | `0.9750` (`117` of `120`) | `0.9500` to `1.0000` | `>= 0.80` | `0.9750` (`117`, derived) |
| | Recap specificity | `0.5833` (`7` of `12`), **unmeasured** | `0.1667` to `1.0000` (`1,802` valid draws) | none | `0.5833` (`7`) |
| | Topical-overlap specificity | `0.9167` (`55` of `60`) | `0.8500` to `0.9833` | `>= 0.80` | `0.9167` (`55`) |

- **arXiv:** `cutoff_transfers`, with all three figures well above their bars.
- **Prose:** `transfers_against_topical_overlap_recap_unmeasured`. The cut-off separates paraphrases from topical overlap there, and nothing more is shown.
- **The five prose recap errors** all come from one document, and they are the five prose recap pairs with `BGE-M3` cosine above `0.9999`. OOD-04's record counts `5` of the `12` as the same sentence twice. No score that looks only at the two sentences can call such a pair a recap; that needs the section it stands in. This was looked at after the run and enters no verdict.
- **Nearly the same decisions as a refit:** over all documents the private cut-off catches `5` more paraphrases than the refit ones and wrongly flags `1` more recap pair; the topical count is equal.

## 4. The two other scores (secondary)

| Score and cut-off | Scope | Recall on paraphrases | Recap specificity | Topical-overlap specificity |
| --- | --- | ---: | ---: | ---: |
| `bge_cosine`, `0.8466656620643117` | All public | `0.9125` (`438` of `480`), `0.8812` to `0.9417` | `0.7870` (`85` of `108`), `0.6491` to `0.9167` | `0.8542` (`205` of `240`), `0.7875` to `0.9208` |
| | arXiv | `0.9389` (`338` of `360`), `0.9111` to `0.9639` | `0.8229` (`79` of `96`), `0.7051` to `0.9298` | `0.8167` (`147` of `180`), `0.7333` to `0.8944` |
| | Gutenberg | `0.8333` (`100` of `120`), `0.7667` to `0.9000` | `0.5000` (`6` of `12`), **unmeasured**, `0.0000` to `1.0000` | `0.9667` (`58` of `60`), `0.9167` to `1.0000` |
| | MV-117, in-sample | `0.9182` (`292` of `318`) | `0.7500` (`45` of `60`) | `0.8759` (`127` of `145`) |
| | OOD-04, refit | `0.8646` (`415` of `480`, derived) | `0.8426` (`91` of `108`) | `0.8917` (`214` of `240`) |
| `factcg_bidir_min`, `1.197265625` | All public | `0.5479` (`263` of `480`), `0.4896` to `0.6083` | `0.3889` (`42` of `108`), `0.2738` to `0.5000` | `0.4667` (`112` of `240`), `0.3833` to `0.5417` |
| | arXiv | `0.4889` (`176` of `360`), `0.4361` to `0.5417` | `0.3750` (`36` of `96`), `0.2812` to `0.4643` | `0.5056` (`91` of `180`), `0.4221` to `0.5946` |
| | Gutenberg | `0.7250` (`87` of `120`), `0.6165` to `0.8333` | `0.5000` (`6` of `12`), **unmeasured**, `0.0000` to `1.0000` | `0.3500` (`21` of `60`), `0.2000` to `0.5000` |
| | MV-117, in-sample | `0.6950` (`221` of `318`) | `0.3500` (`21` of `60`) | `0.4069` (`59` of `145`) |
| | OOD-04, refit | `0.7896` (`379` of `480`, derived) | `0.2037` (`22` of `108`) | `0.2292` (`55` of `240`) |

- **`bge_cosine` transfers in part.** Recap specificity misses its bar by a little over all `108` pairs (`0.7870`) and clears it on the `96` arXiv pairs (`0.8229`). Here the `12` prose pairs decide the reading. It also missed `0.80` on MV-117's own pairs (`0.7500`), so this is a weak cut-off at home too, not one lost in transfer.
- **`factcg_bidir_min` does not transfer.** It barely separated the classes in MV-117 (Youden's J `0.0852`), so there was little to carry over.

## 5. What a prose set with recap sections would need

This is the lane's proposal, not a frozen design:

1. **Prose documents that have recap sections:** summaries, introductions or conclusions that restate the body, such as reports, essays or non-fiction books. Only `2` of the `10` Gutenberg documents gave any recap pair.
2. **Enough documents, not only enough pairs.** The interval resamples whole documents. The arXiv side has `16` documents with `6` recap pairs each; a prose set should have at least as many.
3. **Pairs with identical sentences kept apart:** counted and reported on their own, since a score on the two sentences cannot separate them. They were `5` of the `12`.
4. **Section types checked for prose headings,** because the recap label is assumed from them. A person's check of a sample of the recap labels would show whether the assumption holds.
5. **Its own freeze before any score is joined with a label,** with this same cut-off `5.5625` and a recap bar for prose alone.

## 6. Checks

| Check | Result |
| --- | --- |
| Packet SHA-256 | `bebbfbd3ab7659a73dccf06473c94d050b5a82ac4e938b74287b55d7b63819e1` |
| Premises: base and clean tree; four frozen files equal to the audited head; `verify-freeze` `ok = true` with `cutoffs.json` and `freeze.json` only; tracked record `51de4f22…` | All true |
| `apply` | Run once, exit `0`. It repeated the freeze check, then met the frozen population exactly |
| Recount with the lane's own code from OOD-04's stored scores and labels | `27` of `27` cells (three scores, three scopes, three classes) equal in pairs and correct pairs; intervals not recomputed |

### Leases (2026-12-19, UTC)

Every run had one claim, `cpu:2`, and a thread cap of `2` (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`).

| Step | Lease | Granted to ended | Exit |
| --- | --- | --- | ---: |
| `verify-freeze` (frozen command 1) | `91340fad8e` | 06:13:14 to 06:13:15 | `0` |
| `apply` (frozen command 2) | `0124679087` | 06:13:20 to 06:13:21 | `0` |
| Recount of the `27` cells | `02532dfa78` | 06:13:43 to 06:13:44 | `0` |
| Derived recall and the look at the prose recap errors | `ea35836825` | 06:14:06 to 06:14:07 | `0` |

Both frozen commands ran exactly as the runbook writes them. The checks at the final head (tests, signal gates, privacy scan, full gate) stand with their lease ids in the pull request, because this file cannot cite its own commit. **Model unload:** not applicable, no model was loaded.

### Private artifacts (`/work/embed-write/output/public-ood/ood06-r313/`)

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `results.json` (new) | `9,809` | `8044bebce0e3795b3cb85e6708c376f57a93729fda562c7f59629feef533d40d` |
| `freeze.json` (Step 1, unchanged) | `10,208` | `2abd0e7334ebf0597fffad521acc2e672d6a5f95fcafbd3439bc00a72c63239b` |
| `cutoffs.json` (Step 1, unchanged) | `3,047` | `7963f35d0f0fab18b76b6843528d642695b97340ebc0945f5b01b04c8f9f8987` |

`verify-freeze` refuses from now on, by design, because `results.json` exists (audit m3).

## 7. What this does and does not support

- **Supported:** OOD-04 left open whether a working cut-off had to be refit on public labels. For the zero-shot NLI score it did not: the private cut-off does about as well as the refit ones on these `40` documents.
- **Not supported:** anything about recap in prose; anything about repetitions a writer makes unintentionally, since every positive is an LLM paraphrase; any claim that rests on expert labels; the fitted models of MV-117, which were never stored and not applied.
- **Next, by the row:** the planner's D-023 audit of this record. Nothing here changes a gate, a flag or product code.

## Audit note (planner, 2026-12-19, after the D-023 audit of PR #1659)

The record above is the audited text, unchanged. The independent audit (`claude-opus-5-5`, `ready-with-nits`, `issuecomment-7862475497`) recomputed `162` of `162` values, intervals included, with its own code and no difference, and asks for four additions.

1. **Same paraphrasers (material).** The public and the private paraphrases come from the same two local models (`qwen4-35b-a3b-iq4`, `qwen3.8-27b-hq`), with the same prompt and the same pair-mining settings. The `480` public paraphrases are `240` sentences, each paraphrased twice. The transfer shown is across documents, **not across paraphrasers**; other paraphrasers belong under "Not supported". Row OOD-07 asks that question. *(Answered on 2026-12-20 for one new family, Gemma: the cut-off holds; `docs/discovery/ood07-new-paraphraser-results-r313.md`.)*
2. **The recall bar.** When `0.80` was committed, OOD-04's balanced accuracy of `0.9528` (recall about `0.946`) was already known.
3. **The arXiv recap bar.** The first table reads "none of its own". The frozen stratum reading uses `0.80` for it; the frozen summary does not read it.
4. **Few documents carry recap:** `18` public and `6` private ones. This belongs beside the lead's "yes".

The auditor also resampled the `17` private documents `400` times (post hoc): the cut-off falls between `4.60` and `6.45` (95 %), and all `400` values keep the public verdict (range `2.74` to `7.78`).
