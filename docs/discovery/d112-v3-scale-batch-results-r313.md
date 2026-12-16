# MV-78 (D-112 v3) · `2,404`-Sentence Fresh Zero-Overlap Scale-Up Batch: Step 2 Results & MV-67 Replication

**Status:** MV-78 Step 2 complete (R313/A441, 2026-12-16; `$0.00` USD cloud spend; two independent local RTX 3090 readers on `c0` and `c2`; pre-registered verdict **`partial_replication`**).
**Basis & authority:** **LLM-built provisional scale-up experiment under D-112, D-110, D-034, D-023, and D-102; unaudited until D-023 clean-room audit; NOT MV-44's or MV-46's final operator-edited scheme; zero expert/operator judgment; `$0.00` USD cloud spend; decides nothing for MV-33, MV-43, MV-44, or MV-46.** Reference baseline figures come from D-023-audited MV-67 Step 2 (`PR #1472`, merge `036f090`, `output/moves/mv67-r313/run/report.json`, SHA-256 `916646d7c8d0ec4606b1fae9c6fb464ecf5a246b0b3557ba9bec8c8329081000`).
**Privacy:** Strictly aggregate counts, reliability statistics, SHA-256 digests, and public synthetic role/mark names from `experiments/d112_v3_scheme.py`. **Zero private corpus text, zero document IDs, zero section IDs, zero titles/headings, and zero corpus 6-grams appear in this note** (verified at `0` 6-gram + forbidden-token hits across `mv78-r313`, `mv64-r313`, `mv67-r313`, and `mv73-r313`).
**Bootstrap protocol:** All 95 % confidence intervals use the frozen MV-78 parameters (`2,000` whole-document bootstrap resamples, fixed seed `78001`, across all `9` documents; `0` resamples left out on every role, mark, and `outside` metric).

---

## 1. Pre-registered verdict & condition-by-condition audit

Evaluated mechanically by `experiments.d112_v3_scale_batch.evaluate_verdict` (`report.json` SHA-256 `71c4953c78c7fb0b86e8dc2347856f29d3782737326311f3497924405df95f6b`):

**Verdict: `partial_replication`** — run integrity passes cleanly, all three role/coverage replication gates (`R1`, `R2`, `R3`) pass (with overall role kappa `+0.0399` higher and `outside` share `-1.50` pp lower than MV-67), **zero** failure gates (`F1`–`F4`) trigger, and only `R4` (`marks_passing_060 >= 7/9`) misses at `5/9` (`comparative_or_contrastive = 0.5923`, `0.0077` below `0.60`, plus `cites_source = 0.5198`, `boosted = 0.4867`, `scope_or_limitation = 0.4618`).

| Check | Rule / threshold | Observed value | Status |
| --- | --- | --- | --- |
| Integrity: role coverage | `n_both_roles / n_total >= 0.95` | `2,340 / 2,404 = 0.9734` (`97.34 %`) | **VALID** |
| Integrity: Reader A relabel | `micro_share >= 0.85` & `10/10` tasks hold | `0.9955` (`2,442/2,443` compared, `10/10` hold) | **VALID** |
| Integrity: Reader B relabel | `micro_share >= 0.85` & `10/10` tasks hold | `0.9890` (`2,426/2,443` compared, `10/10` hold) | **VALID** |
| `R1_outside_controlled` | `outside_mean <= 0.05` & both readers `<= 0.15` | `mean = 0.0231` (`A = 0.0265`, `B = 0.0197`) | **PASS** |
| `R2_overall_role_kappa_ge_058` | `overall_role_kappa >= 0.58` | `0.6525` (`95 %` CI `[0.5813, 0.6889]`) | **PASS** |
| `R3_roles_passing_ge_6_of_8` | `roles_passing_060 >= 6 / 8` | `6 / 8` | **PASS** |
| `R4_marks_passing_ge_7_of_9` | `marks_passing_060 >= 7 / 9` | `5 / 9` (`comparative_or_contrastive` at `0.5923`) | **FAIL** |
| `F1_outside_gt_010` | `outside_mean > 0.10` | `0.0231` | Not triggered |
| `F2_overall_role_kappa_lt_050` | `overall_role_kappa < 0.50` | `0.6525` | Not triggered |
| `F3_roles_passing_lt_4_of_8` | `roles_passing_060 < 4 / 8` | `6 / 8` | Not triggered |
| `F4_marks_passing_lt_5_of_9` | `marks_passing_060 < 5 / 9` | `5 / 9` | Not triggered |

---

## 2. Run integrity, `outside` decomposition & `10 %` relabel stability

- **Population:** `9` documents, `4` corpus areas, `180` sections, `190` stretches, `2,404` main sentences (`0` overlap across all 12 prior exclusion sets / `5,941` excluded sentence keys).
- **Reader pairing note:** Per the frozen MV-78 preregistration, Reader A is `c0.qwen3.8-27b-hq` and Reader B is `c2.gemma-26b` (the two models are swapped across A/B slots relative to MV-67, where A was `c0.gemma-26b` and B was `c2.qwen3.8-27b-hq`).
- **Strict F1 `ok` / `partial` / `error` job breakdown (never promoted to `ok`):**
  - **Reader A (`c0.qwen3.8-27b-hq`, `3,540` planned jobs):** `3,528` `ok`, `1` `partial` (`label:roles:123`, `incomplete_parse:1/10`), `11` `error` (`10` `label:roles` chunks + `1` `relabel:roles` chunk, all deterministic `incomplete_parse` after `3` attempts, `finish_reason="stop"`, `0` mark errors); `3,564` total attempts, `74` unanswered cells (`64` main role sentences + `10` relabel role sentences), `cut_count = 0` (`3,540/3,540` `stop`), max prompt `47,310` B / `10,245` tokens, `total_seconds = 5,954.24 s` (`elapsed_seconds = 6,156.97 s`, `1h45m` lease runtime).
  - **Reader B (`c2.gemma-26b`, `3,540` planned jobs):** `3,532` `ok`, `0` `partial`, `8` `error` (`4` `label:roles` chunks, `3` `label:mark` chunks, `1` `relabel:roles` chunk, all deterministic `incomplete_parse` after `3` attempts, `finish_reason="stop"`); `3,556` total attempts, `46` unanswered cells (`31` main role sentences, `5` main mark cells, `10` relabel role sentences), `cut_count = 0` (`3,540/3,540` `stop`), max prompt `47,310` B / `10,531` tokens, `total_seconds = 1,786.18 s` (`elapsed_seconds = 2,016.66 s`, `36m` lease runtime).
- **`outside` (`other`) decomposition (`n_both = 2,340`):**
  - **Both assigned a named role (roles 1–8):** `2,264 / 2,340` (`96.75 %`).
  - **Symmetric `outside` (`both_other`):** `32 / 2,340` (`1.37 %`).
  - **Asymmetric `outside`:** `44 / 2,340` (`1.88 %`) — `30` `A=other / B=role` and `14` `A=role / B=other`.
  - **Per-reader `outside` share:** Reader A `2.65 %` (`62/2,340`), Reader B `1.97 %` (`46/2,340`), mean `2.31 %` (`95 %` CI `[1.09 %, 4.37 %]`, `0` bootstrap resamples left out).

### 2.1 `10 %` relabel self-agreement (`seed=78002`, bar `>= 0.85`)

| Task | Total | Compared | Unanswered | Reader A (`c0.qwen3.8-27b-hq`) | Reader B (`c2.gemma-26b`) |
| --- | ---: | ---: | ---: | --- | --- |
| `roles` | `278` | `268` | `10` | `0.9604` (`267/268`, holds) | `0.9460` (`263/268`, holds) |
| `mark 1` (`hedged`) | `254` | `254` | `0` | `1.0000` (`254/254`, holds) | `0.9961` (`253/254`, holds) |
| `mark 2` (`boosted`) | `247` | `247` | `0` | `1.0000` (`247/247`, holds) | `1.0000` (`247/247`, holds) |
| `mark 3` (`cites_source`) | `240` | `240` | `0` | `1.0000` (`240/240`, holds) | `0.9958` (`239/240`, holds) |
| `mark 4` (`quantified`) | `209` | `209` | `0` | `1.0000` (`209/209`, holds) | `0.9952` (`208/209`, holds) |
| `mark 5` (`evaluative`) | `237` | `237` | `0` | `1.0000` (`237/237`, holds) | `0.9916` (`235/237`, holds) |
| `mark 6` (`comparative_or_contrastive`) | `232` | `232` | `0` | `1.0000` (`232/232`, holds) | `0.9914` (`230/232`, holds) |
| `mark 7` (`scope_or_limitation`) | `258` | `258` | `0` | `1.0000` (`258/258`, holds) | `1.0000` (`258/258`, holds) |
| `mark 8` (`causal_or_explanatory`) | `237` | `237` | `0` | `1.0000` (`237/237`, holds) | `0.9831` (`233/237`, holds) |
| `mark 9` (`signposting_or_metadiscourse`) | `261` | `261` | `0` | `1.0000` (`261/261`, holds) | `0.9962` (`260/261`, holds) |
| **Micro overall** | **`2,453`** | **`2,443`** | **`10`** | **`0.9955` (`2,442/2,443`, `10/10` hold)** | **`0.9890` (`2,426/2,443`, `10/10` hold)** |

---

## 3. Per-role reliability (all 8 roles, `n_both = 2,340`)

Overall multi-class role Cohen's `kappa`: **`0.6525`** (`95 %` CI `[0.5813, 0.6889]`, `n_both = 2,340`, `0` bootstrap resamples left out) — **`6 / 8`** roles achieve `kappa >= 0.60` (the exact same `6` passing roles as MV-67, and the same `2` sub-`0.60` roles both improved over MV-67).

| # | Role | `share_A` | `share_B` | `mean_share` | `both_yes` | `A_only / B_only` | MV-78 `kappa` | `95 %` CI (9-doc boot) | `>= 0.60` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | `propose_or_recommend` | `0.1013` | `0.0769` | `0.0891` | `169` | `68 / 11` | **`0.7924`** | `[0.7147, 0.8326]` | **PASS** |
| 2 | `state_limitation_or_caveat` | `0.1030` | `0.0966` | `0.0998` | `162` | `79 / 64` | **`0.6599`** | `[0.6075, 0.6969]` | **PASS** |
| 3 | `compare_or_contrast` | `0.0274` | `0.0406` | `0.0340` | `50` | `14 / 45` | **`0.6164`** | `[0.5468, 0.6795]` | **PASS** |
| 4 | `define_or_classify` | `0.0350` | `0.0192` | `0.0271` | `38` | `44 / 7` | `0.5882` | `[0.4979, 0.6450]` | fail (borderline) |
| 5 | `describe_method_or_procedure` | `0.0816` | `0.0436` | `0.0626` | `94` | `97 / 8` | **`0.6200`** | `[0.4717, 0.6747]` | **PASS** |
| 6 | `report_finding_or_observation` | `0.4060` | `0.3449` | `0.3754` | `696` | `254 / 111` | **`0.6687`** | `[0.5345, 0.7515]` | **PASS** |
| 7 | `explain_mechanism_or_cause` | `0.0910` | `0.1068` | `0.0989` | `165` | `48 / 85` | **`0.6814`** | `[0.5731, 0.7160]` | **PASS** |
| 8 | `provide_background_or_context` | `0.1282` | `0.2517` | `0.1900` | `288` | `12 / 301` | `0.5759` | `[0.4594, 0.6316]` | fail (asymmetric) |

### 3.1 Top 10 cross-reader role confusion pairs

| Rank | Role 1 | Role 2 | Total | `A=Role 1, B=Role 2` | `A=Role 2, B=Role 1` |
| --- | --- | --- | ---: | ---: | ---: |
| 1 | `report_finding_or_observation` | `provide_background_or_context` | `133` | `126` | `7` |
| 2 | `state_limitation_or_caveat` | `report_finding_or_observation` | `75` | `36` | `39` |
| 3 | `describe_method_or_procedure` | `provide_background_or_context` | `54` | `53` | `1` |
| 4 | `report_finding_or_observation` | `explain_mechanism_or_cause` | `49` | `39` | `10` |
| 5 | `propose_or_recommend` | `provide_background_or_context` | `38` | `38` | `0` |
| 6 | `compare_or_contrast` | `report_finding_or_observation` | `36` | `8` | `28` |
| 7 | `describe_method_or_procedure` | `report_finding_or_observation` | `28` | `25` | `3` |
| 8 | `explain_mechanism_or_cause` | `provide_background_or_context` | `27` | `27` | `0` |
| 9 | `define_or_classify` | `provide_background_or_context` | `23` | `23` | `0` |
| 10 | `state_limitation_or_caveat` | `provide_background_or_context` | `21` | `20` | `1` |

---

## 4. Per-mark reliability (all 9 marks, `n_both = 2,391`–`2,403`)

Mean mark `kappa`: **`0.6502`** (`5 / 9` marks `>= 0.60`; `comparative_or_contrastive` sits `0.0077` below `0.60` at `0.5923`). Across all 9 marks, `c2.gemma-26b` (Reader B) maintains a systematically higher positive rate than `c0.qwen3.8-27b-hq` (Reader A), most sharply on `cites_source` (`20.81 %` vs `9.48 %`, `288` `A=no/B=yes` vs `16` `A=yes/B=no`).

| # | Mark | `n_both` | `share_A` | `share_B` | `mean_share` | `both_yes` | `A_yes/B_no` | `A_no/B_yes` | `unsure (A/B)` | MV-78 `kappa` | `95 %` CI (9-doc boot) | `>= 0.60` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | --- |
| 1 | `hedged` | `2,394` | `0.0736` | `0.1032` | `0.0884` | `172` | `5` | `75` | `0 / 10` | **`0.7935`** | `[0.7326, 0.8518]` | **PASS** |
| 2 | `boosted` | `2,395` | `0.0087` | `0.0217` | `0.0152` | `18` | `3` | `34` | `0 / 9` | `0.4867` | `[0.3611, 0.5999]` | fail |
| 3 | `cites_source` | `2,403` | `0.0948` | `0.2081` | `0.1515` | `212` | `16` | `288` | `0 / 1` | `0.5198` | `[0.3077, 0.5818]` | fail |
| 4 | `quantified` | `2,402` | `0.1772` | `0.2086` | `0.1929` | `414` | `12` | `87` | `0 / 2` | **`0.8679`** | `[0.8215, 0.8843]` | **PASS** |
| 5 | `evaluative` | `2,391` | `0.2043` | `0.3145` | `0.2594` | `457` | `34` | `295` | `1 / 12` | **`0.6478`** | `[0.5932, 0.6909]` | **PASS** |
| 6 | `comparative_or_contrastive` | `2,399` | `0.0416` | `0.0884` | `0.0650` | `96` | `4` | `116` | `0 / 4` | `0.5923` | `[0.5509, 0.6159]` | fail (borderline) |
| 7 | `scope_or_limitation` | `2,393` | `0.0171` | `0.0514` | `0.0342` | `39` | `2` | `84` | `0 / 8` | `0.4618` | `[0.3549, 0.5571]` | fail |
| 8 | `causal_or_explanatory` | `2,391` | `0.1997` | `0.2806` | `0.2402` | `449` | `30` | `222` | `0 / 13` | **`0.7140`** | `[0.6847, 0.7294]` | **PASS** |
| 9 | `signposting_or_metadiscourse` | `2,402` | `0.0474` | `0.0666` | `0.0570` | `107` | `7` | `53` | `0 / 2` | **`0.7682`** | `[0.5396, 0.8751]` | **PASS** |

---

## 5. Unpaired replication comparison vs D-023-audited MV-67 v3 baseline

Computed mechanically by `experiments.d112_v3_scale_batch compare` (`comparison.json` SHA-256 `3d3e6dcf9063c0ab2942f140ac038efe2daf6561fdb0e9f25088aa65f1651398`) against pinned `output/moves/mv67-r313/run/report.json` (`1,212` sentences / `14` docs vs MV-78's `2,404` fresh zero-overlap sentences / `9` docs):

| Metric | MV-67 v3 (`1,212` sents, `14` docs) | MV-78 v3 (`2,404` sents, `9` docs) | Point delta (`MV-78 - MV-67`) |
| --- | --- | --- | ---: |
| **Overall role `kappa`** | `0.6126` (`[0.5416, 0.6803]`) | **`0.6525`** (`[0.5813, 0.6889]`) | **`+0.0399`** |
| **`outside` mean share** | `0.0381` (`[0.0183, 0.0687]`) | **`0.0231`** (`[0.0109, 0.0437]`) | **`-0.0150`** |
| **Both assigned a named role** | `0.9494` | **`0.9675`** | **`+0.0181`** |
| **Roles passing `>= 0.60`** | `6 / 8` | `6 / 8` | `0` |
| **Marks passing `>= 0.60`** | `7 / 9` | `5 / 9` | `-2` |
| **Mean mark `kappa`** | `0.6645` | `0.6502` | `-0.0143` |
| Role 1: `propose_or_recommend` | `0.7439` | **`0.7924`** (`[0.7147, 0.8326]`) | `+0.0485` |
| Role 2: `state_limitation_or_caveat` | `0.6178` | **`0.6599`** (`[0.6075, 0.6969]`) | `+0.0421` |
| Role 3: `compare_or_contrast` | `0.6710` | **`0.6164`** (`[0.5468, 0.6795]`) | `-0.0546` |
| Role 4: `define_or_classify` | `0.5401` | `0.5882` (`[0.4979, 0.6450]`) | `+0.0481` |
| Role 5: `describe_method_or_procedure` | `0.6523` | **`0.6200`** (`[0.4717, 0.6747]`) | `-0.0323` |
| Role 6: `report_finding_or_observation` | `0.6450` | **`0.6687`** (`[0.5345, 0.7515]`) | `+0.0237` |
| Role 7: `explain_mechanism_or_cause` | `0.6412` | **`0.6814`** (`[0.5731, 0.7160]`) | `+0.0402` |
| Role 8: `provide_background_or_context` | `0.5089` | `0.5759` (`[0.4594, 0.6316]`) | `+0.0670` |
| Mark 1: `hedged` | `0.7514` | **`0.7935`** (`[0.7326, 0.8518]`) | `+0.0421` |
| Mark 2: `boosted` | `0.5803` | `0.4867` (`[0.3611, 0.5999]`) | `-0.0936` |
| Mark 3: `cites_source` | `0.6936` | `0.5198` (`[0.3077, 0.5818]`) | `-0.1738` |
| Mark 4: `quantified` | `0.8008` | **`0.8679`** (`[0.8215, 0.8843]`) | `+0.0671` |
| Mark 5: `evaluative` | `0.6255` | **`0.6478`** (`[0.5932, 0.6909]`) | `+0.0223` |
| Mark 6: `comparative_or_contrastive` | `0.6312` | `0.5923` (`[0.5509, 0.6159]`) | `-0.0389` |
| Mark 7: `scope_or_limitation` | `0.3981` | `0.4618` (`[0.3549, 0.5571]`) | `+0.0637` |
| Mark 8: `causal_or_explanatory` | `0.7222` | **`0.7140`** (`[0.6847, 0.7294]`) | `-0.0082` |
| Mark 9: `signposting_or_metadiscourse` | `0.7776` | **`0.7682`** (`[0.5396, 0.8751]`) | `-0.0094` |

**Interpretation of replication at `2x` scale:**
- **Roles replicated strongly at scale:** `6 / 8` roles improved over MV-67 (`overall_role_kappa` rose `+0.0399` from `0.6126` to `0.6525`, `outside` fell `-1.50` pp to `2.31 %`, and both sub-`0.60` roles moved closer to `0.60`: `define_or_classify` `+0.0481` to `0.5882`, `provide_background_or_context` `+0.0670` to `0.5759`).
- **Marks showed a `cites_source` domain-shift dip + borderline `comparative_or_contrastive`:** Mean mark kappa was nearly flat (`0.6645 -> 0.6502`, `-0.0143`), with strong gains on `quantified` (`0.8679`, `+0.0671`), `hedged` (`0.7935`, `+0.0421`), `scope_or_limitation` (`0.4618`, `+0.0637`), and `evaluative` (`0.6478`, `+0.0223`), while `cites_source` dropped `-0.1738` (`0.6936 -> 0.5198`) due to Reader B (`c2.gemma-26b`) flagging `20.81 %` vs Reader A's `9.48 %` (`288` `A=no/B=yes` vs `16` `A=yes/B=no`) and `comparative_or_contrastive` dipped `-0.0389` to `0.5923`.

---

## 6. Readiness for downstream experiments

Once this Step 2 PR passes its mandatory **D-023 clean-room audit**, `output/moves/mv78-r313/run/table.jsonl` (`2,404` fresh zero-overlap sentences across all `5` verbatim MV-75 document folds) is ready for:
1. **Zero-shot external validation of `MV-75`, `MV-76`, and `MV-77`:** evaluates trained `3x` encoders on `2,404` strictly unseen sentences under MV-67's exact verbatim v3 `8`-role + `9`-mark scheme (`scheme.json` SHA-256 `516c97ed...`).
2. **`5x` pooled zero-overlap encoder training (`6,037` sentences):** combines MV-64 + MV-67 + MV-73 (rolled-up) + MV-78 (`3,633 + 2,404 = 6,037` zero-overlap sentences, all `5` folds populated) to test whether encoder scaling continues beyond `3x`. Note that `cites_source` inter-reader divergence on the MV-78 slice should be monitored separately in any `5x` mark-head analysis.

---

## 7. Execution provenance, `gq` leases, D-089 unloads & SHA-256 manifest

All Step 2 stages ran against the unmodified Step 1 freeze (`verify_freeze` passed read-only before any model call; `$0.00` USD cloud spend):

| Stage | `gq` claim & thread cap (D-069 / D-081) | `gq` lease ID | Wall / elapsed | Outcome |
| --- | --- | --- | --- | --- |
| Reader A (`c0.qwen3.8-27b-hq`) | `llm=c0.qwen3.8-27b-hq`, threads `1` | `a93984db48` | `6,156.97 s` (`1h45m` lease) | `3,528` `ok`, `1` `partial`, `11` `error` (all deterministic `incomplete_parse`, `0` `cut`); exit `2` |
| Reader B (`c2.gemma-26b`) | `llm=c2.gemma-26b`, threads `1` | `c77357d6cf` | `2,016.66 s` (`36m` lease) | `3,532` `ok`, `0` `partial`, `8` `error` (all deterministic `incomplete_parse`, `0` `cut`); exit `2` |
| D-089 unload `c2.gemma-26b` | `llm=c2.gemma-26b` (`-e 1m`) | `2cc3401995` | `< 5 s` | `OK`, exit `0` |
| D-089 unload `c0.qwen3.8-27b-hq` | Verified via `gq status` at `05:38Z` immediately after `a93984db48` exited | *(already unloaded)* | — | `gq status` confirmed `llama-swap models: none loaded` & GPU 1 VRAM `0.0/24 GB` (reclaimed immediately by `r313-a446` `gpu.3090:14GB` leases `d386c6b6a0`/`cbca83ee5b`); no unload lease queued to avoid 1h22m+ wait on an already-unloaded model |
| `read` | `cpu:4`, threads `4` | `67fcd71dc7` | `~9 s` | Exit `0`, verdict `partial_replication` |
| `compare` vs MV-67 | `cpu:4`, threads `4` | `9b666b3eb9` | `~2 s` | Exit `0` |

### 7.1 Step 1 + Step 2 SHA-256 manifest

| Artifact | Scope | SHA-256 |
| --- | --- | --- |
| `output/moves/mv78-r313/scheme.json` | Step 1 private freeze (MV-67 v3 exact) | `516c97ed6f1c31aa4cdb023a7e0efaa25899ca29aa6649d23848532d3cbfe55b` |
| `output/moves/mv78-r313/sections.jsonl` | Step 1 private freeze (`9` docs, `2,404` sents) | `b6d524a87590e8d0af34f81390559cc83cd1f24b546ef07ce5bab4fedcaa8954` |
| `output/moves/mv78-r313/first_requests.json` | Step 1 private freeze | `5d58f5cfe140465fcafc41ae2b061979b89394c88345e549d86076f7cc8d252e` |
| `output/moves/mv78-r313/freeze.json` | Step 1 private freeze | `c0dddaac1ab7e470673ab0aed410b9da23a875807e1db9444665ffc51f7814d1` |
| `experiments/preregistration/d112_v3_scale_batch.json` | Tracked preregistration (unmodified) | `77a42f0108dd1f8fb7b55c97a98b462c3604e54e6eff5052380051a83fe616e8` |
| `experiments/d112_v3_scale_batch.py` | Tracked code (unmodified) | `b9d10cd993b1aac2a1b69978ea17db7a028911ec273e40c8be3748ef161d2448` |
| `output/moves/mv78-r313/run/requests-A.jsonl` | Step 2 private journal (Reader A) | `ebd87f735b3240f7c5e2d51bdb39735c57420b5aa3bd7b97dc62e9a17e6e6fbc` |
| `output/moves/mv78-r313/run/requests-B.jsonl` | Step 2 private journal (Reader B) | `f2a6fb83e584e09d67e4e8de9237b8d4e92bb31f14ede3ef2a8d24de5995bb96` |
| `output/moves/mv78-r313/run/table.jsonl` | Step 2 private labelled table (`2,404` rows) | `fb887d9ced644e2fe0aad8f9aea29b4e960bf9fdfbaf245d2a76b7e95f1c7db0` |
| `output/moves/mv78-r313/run/report.json` | Step 2 private aggregate report | `71c4953c78c7fb0b86e8dc2347856f29d3782737326311f3497924405df95f6b` |
| `output/moves/mv78-r313/run/comparison.json` | Step 2 private comparison vs MV-67 | `3d3e6dcf9063c0ab2942f140ac038efe2daf6561fdb0e9f25088aa65f1651398` |
| `output/moves/mv67-r313/run/report.json` | Pinned D-023 MV-67 reference | `916646d7c8d0ec4606b1fae9c6fb464ecf5a246b0b3557ba9bec8c8329081000` |
