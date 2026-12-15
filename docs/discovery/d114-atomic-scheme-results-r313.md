# MV-71 Step 2 (D-114) · Atomic Roles & Marks Experiment Results vs. MV-67 v3

**Status:** MV-71 Step 2 complete (R313/A408, 2026-12-15; `$0.00` USD cloud spend; two independent local RTX 3090 readers on `c0.qwen3.8-27b-hq` and `c2.gemma-26b`).
**Pre-registered verdict:** **`does not support atomic hypothesis`** (`F1_rolled_up_role_degradation = true`, `F4_no_metric_advance = true`; run integrity **PASS**).
**Basis & authority:** **LLM-built provisional experiment under D-114 and D-110, unaudited until D-023 clean-room audit; zero expert/operator judgment; `$0.00` USD cloud spend; NOT MV-44's or MV-46's final operator-edited scheme; decides nothing for MV-33, MV-43, MV-44, or MV-46.** All figures come from two local language models (`c0.qwen3.8-27b-hq` as Reader A, `c2.gemma-26b` as Reader B) labelling MV-67's exact SHA-pinned disjoint discovery population (`14` non-MV-33 documents, `5` areas, `62` sections, `75` stretches, `1,212` sentences; `0` overlap with MV-33 and all 9 prior slices). Not a reading attempt of D-078.
**Privacy:** Strictly aggregate counts, Cohen's `kappa`, bootstrap confidence intervals, lease IDs, and SHA-256 digests. **Zero private corpus text, zero document IDs, zero document titles, zero section headings, and zero corpus 6-grams appear in this report** (verified at `0` 6-gram hits against `output/moves/mv67-r313/sections.jsonl`).
**Bootstrap protocol:** All 95 % confidence intervals — including paired `MV-71_rolled_up - MV-67_v3` deltas — use `2,000` whole-document cluster bootstrap resamples (`seed = 67001`, `14` documents, `0` resamples left out on every metric).

---

## 1. Pre-registered verdict & falsifiable criteria (`V1`–`V4`, `F1`–`F4`, run integrity)

Evaluated mechanically by `experiments.d114_atomic_scheme.evaluate_verdict` against the D-023-audited MV-67 v3 baseline (`overall_role_kappa = 0.6126`, `outside_mean_share = 0.0381`, `6/8` roles `>= 0.60`, `7/9` marks `>= 0.60`, mean mark `kappa = 0.6645`):

| Criterion | Threshold / Rule | Observed MV-71 Value | Result |
| --- | --- | --- | --- |
| **Integrity 1** (`n_both_roles / 1,212`) | `>= 0.95` (`>= 1,152` sentences) | **`1,190 / 1,212` (`98.18 %`)** (`22` unanswered on A, `0` on B) | **PASS** |
| **Integrity 2** (`relabel` self-agreement, A) | `micro_share >= 0.85` & all tasks hold | **`99.85 %`** (`1,342 / 1,344`, `0` unanswered, `11/11` tasks hold) | **PASS** |
| **Integrity 3** (`relabel` self-agreement, B) | `micro_share >= 0.85` & all tasks hold | **`98.81 %`** (`1,328 / 1,334`, `10` unanswered, `11/11` tasks hold) | **PASS** |
| **`V1` (Coverage preserved)** | `outside_mean <= 0.0581` and both readers `<= 0.25` | `outside_mean = 0.0445` (`+0.64` pp vs `3.81 %`; `A = 4.12 %`, `B = 4.79 %`) | **TRUE** |
| **`V2` (Rolled-up roles improved)** | Rolled-up overall `>= 0.6326`, OR (`>= 0.6126` & `>= 7/8` roles `>= 0.60`) | Rolled-up overall `0.5910` (`delta = -0.0216`), `4/8` roles `>= 0.60` | **FALSE** |
| **`V3` (Atomic roles reliable)** | Atomic overall `>= 0.6000` AND `>= 9/12` atomic roles `>= 0.60` | Atomic overall `0.5755`, `4/12` atomic roles `>= 0.60` | **FALSE** |
| **`V4` (Marks improved)** | Rolled-up `>= 8/9` marks `>= 0.60`, OR (`delta_mean >= +0.0200` & `>= 7/9` rolled-up & `>= 8/10` atomic `>= 0.60`) | `7/9` rolled-up `>= 0.60`, `delta_mean = +0.0192` (`0.6837` vs `0.6645`), `7/10` atomic `>= 0.60` | **FALSE** |
| **`F1` (Rolled-up role degradation)** | Rolled-up overall `< 0.6026` (`delta < -0.0100`) AND `<= 6/8` parent roles `>= 0.60` | Rolled-up overall `0.5910` (`delta = -0.0216`), `4/8` parent roles `>= 0.60` | **TRIGGERED** |
| **`F2` (Atomic granularity collapse)** | Atomic overall `< 0.5500` OR `< 4/8` split child roles `>= 0.5500` | Atomic overall `0.5755`, `4/8` split child roles `>= 0.5500` (`orient_document`, `propose`, `define`, `provide_background`) | not triggered |
| **`F3` (Coverage breakdown)** | `outside_mean > 0.0881` (`> +5.00` pp vs `3.81 %`) | `outside_mean = 0.0445` (`+0.64` pp) | not triggered |
| **`F4` (No advance on any front)** | Rolled-up overall `delta <= 0`, parent roles `<= 6/8`, parent marks `<= 7/9`, atomic overall `<= 0.6126` | `delta = -0.0216`, `4/8` parent roles, `7/9` parent marks, atomic overall `0.5755` | **TRIGGERED** |
| **Final Verdict** | Pre-registered `evaluate_verdict` | **`does not support atomic hypothesis`** | **DECISIVE** |

**Headline summary:** The controlled atomic-category scheme preserved coverage (`V1 = true`, `outside = 4.45 %` vs MV-67's `3.81 %`), delivered real targeted gains on two of MV-67's worst-performing labels (`provide_background_or_context` rolled-up `+0.0938`, paired 95 % CI `[+0.0326, +0.1688]`; `boosted -> epistemic_certainty` `+0.1125` to `0.6928`; `scope_or_limitation` rolled-up `+0.1452` to `0.5433`; `quantified` `+0.0456` to `0.8464`, CI `[+0.0209, +0.0735]`), and achieved clean single-concept gains on `compare` (`0.7629`, `+0.0919`). However, splitting `state_limitation_or_caveat` caused a complete collapse of `state_caveat` (`0` `both_yes`, `49` `A_only` vs `2` `B_only`, `kappa = -0.0032`), dragging rolled-up `state_limitation_or_caveat` down by **`-0.2064`** (paired 95 % CI `[-0.3668, -0.0788]`), while `classify` (`0.3267`), `recommend` (`0.5295`), and `evaluative` (`0.5539`, `-0.0716`, CI `[-0.1259, -0.0059]`) also degraded. Net rolled-up overall role `kappa` fell by `-0.0216` (`0.6126 -> 0.5910`, paired 95 % CI `[-0.0580, +0.0186]`), and atomic overall role `kappa` was `0.5755` (`-0.0372`, CI `[-0.0768, +0.0087]`), triggering both `F1` and `F4`.

---

## 2. Coverage (`outside` / `other`) vs. MV-67 v3

Evaluated on `n_both = 1,190` sentences with role answers from both readers (`22` unanswered role sentences on Reader A across `2` `error` + `1` `partial` chunks; `0` unanswered role sentences on Reader B):

- **Both assigned a named atomic role (roles 1–12):** `1,116 / 1,190` (`93.78 %`, vs. MV-67 v3 `1,145 / 1,206 = 94.94 %`).
- **Symmetric `outside` (`both_other`):** `32 / 1,190` (`2.69 %`, vs. MV-67 v3 `31 / 1,206 = 2.57 %`).
- **Asymmetric `outside`:** `42 / 1,190` (`3.53 %`) — `17` `A=other / B=role` and `25` `A=role / B=other`.
- **Per-reader `outside` share:** Reader A (`c0.qwen3.8-27b-hq`) **`4.12 %`** (`0.0412`), Reader B (`c2.gemma-26b`) **`4.79 %`** (`0.0479`).
- **Mean `outside` share:** **`4.45 %`** (`0.0445`, 95 % CI `[0.0236, 0.0772]`, `0` left out) vs. MV-67 v3 **`3.81 %`** (`0.0381`, 95 % CI `[0.0183, 0.0687]`).
- **Paired delta (`MV-71 - MV-67`):** **`+0.64` pp** (`+0.0064`), paired 14-document bootstrap 95 % CI **`[-0.0008, +0.0147]`** (`0` left out) — cleanly satisfies `V1` (`<= 5.81 %` and both readers `<= 25 %`).

---

## 3. Atomic reliability (`12` roles + `other`, `10` marks)

### 3.1 Atomic roles (`n_both = 1,190`, overall multi-class `kappa = 0.5755`, 95 % CI `[0.5052, 0.6402]`)

`4 / 12` atomic roles pass `kappa >= 0.60` (`compare`, `orient_document`, `propose`, `report_finding`), and `4 / 8` split child roles reach `kappa >= 0.55` (`orient_document`, `propose`, `define`, `provide_background`).

| # | Atomic Role | MV-67 Parent | `share_A` | `share_B` | `mean_share` | `both_yes` | `A_only / B_only` | Atomic `kappa` | 95 % CI (14-doc boot) | `>= 0.60` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `recommend` | `propose_or_recommend` | `0.0378` | `0.0151` | `0.0265` | `17` | `28 / 1` | `0.5295` | `[0.2437, 0.7124]` | fail |
| 2 | `propose` | `propose_or_recommend` | `0.0403` | `0.0538` | `0.0471` | `37` | `11 / 27` | **`0.6443`** | `[0.5173, 0.7828]` | **PASS** |
| 3 | `state_limitation` | `state_limitation_or_caveat` | `0.0353` | `0.0361` | `0.0357` | `20` | `22 / 23` | `0.4510` | `[0.2424, 0.6363]` | fail |
| 4 | `state_caveat` | `state_limitation_or_caveat` | `0.0412` | `0.0017` | `0.0214` | `0` | `49 / 2` | `-0.0032` | `[-0.0074, 0.0000]` | fail (collapse) |
| 5 | `compare` | `compare_or_contrast` | `0.0319` | `0.0378` | `0.0349` | `32` | `6 / 13` | **`0.7629`** | `[0.6056, 0.8626]` | **PASS** |
| 6 | `define` | `define_or_classify` | `0.0521` | `0.0244` | `0.0382` | `26` | `36 / 3` | `0.5567` | `[0.4343, 0.8410]` | fail |
| 7 | `classify` | `define_or_classify` | `0.0118` | `0.0084` | `0.0101` | `4` | `10 / 6` | `0.3267` | `[0.0755, 0.6057]` | fail |
| 8 | `describe_method` | `describe_method_or_procedure` | `0.0782` | `0.0454` | `0.0618` | `45` | `48 / 9` | `0.5886` | `[0.5044, 0.6914]` | fail (borderline) |
| 9 | `report_finding` | `report_finding_or_observation` | `0.3202` | `0.2866` | `0.3034` | `261` | `120 / 80` | **`0.6029`** | `[0.4793, 0.6790]` | **PASS** |
| 10 | `explain_cause` | `explain_mechanism_or_cause` | `0.1008` | `0.1588` | `0.1298` | `99` | `21 / 90` | `0.5902` | `[0.4851, 0.6968]` | fail (borderline) |
| 11 | `orient_document` | `provide_background_or_context` | `0.0782` | `0.0824` | `0.0803` | `65` | `28 / 33` | **`0.6528`** | `[0.5725, 0.7272]` | **PASS** |
| 12 | `provide_background` | `provide_background_or_context` | `0.1311` | `0.2017` | `0.1664` | `124` | `32 / 116` | `0.5557` | `[0.4540, 0.6434]` | fail |
| — | **Overall (12 roles + `other`)** | — | — | — | — | — | — | **`0.5755`** | `[0.5052, 0.6402]` | `4 / 12` pass |

**Top 10 atomic cross-reader role confusion pairs:**

| Rank | Role 1 | Role 2 | Total | `A=Role 1, B=Role 2` | `A=Role 2, B=Role 1` |
| --- | --- | --- | --- | --- | --- |
| 1 | `report_finding` | `provide_background` | `60` | `41` | `19` |
| 2 | `report_finding` | `explain_cause` | `31` | `30` | `1` |
| 3 | `describe_method` | `report_finding` | `22` | `18` | `4` |
| 4 | `other` | `report_finding` | `21` | `9` | `12` |
| 5 | `state_limitation` | `report_finding` | `20` | `13` | `7` |
| 6 | `orient_document` | `provide_background` | `16` | `15` | `1` |
| 7 | `define` | `provide_background` | `15` | `14` | `1` |
| 8 | `explain_cause` | `provide_background` | `15` | `8` | `7` |
| 9 | `define` | `explain_cause` | `14` | `14` | `0` |
| 10 | `state_caveat` | `explain_cause` | `14` | `13` | `1` |

*(Also notable: `state_caveat` vs `provide_background` had `12` confusions [`12` `A=state_caveat, B=provide_background`] and `state_caveat` vs `state_limitation` had `10` [`10` `A=state_caveat, B=state_limitation`]; Reader B assigned `state_caveat` to only `2` sentences total across `1,190`, neither matching Reader A's `49`.)*

### 3.2 Atomic marks (`10` independent binary heads, `n_both = 1,198`–`1,212`)

`7 / 10` atomic marks pass `kappa >= 0.60` (mean atomic mark `kappa = 0.6629`):

| # | Atomic Mark | MV-67 Parent | `n_both` | `share_A` | `share_B` | `mean_share` | `both_yes` | `A_only / B_only` | `unsure (A/B)` | Atomic `kappa` | 95 % CI (14-doc boot) | `>= 0.60` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `hedged` | `hedged` | `1,210` | `0.0726` | `0.1264` | `0.0995` | `87` | `1 / 66` | `0 / 2` | **`0.6937`** | `[0.6206, 0.7722]` | **PASS** |
| 2 | `epistemic_certainty` | `boosted` | `1,202` | `0.0083` | `0.0108` | `0.0095` | `8` | `2 / 5` | `0 / 0` | **`0.6928`** | `[0.3966, 0.9328]` | **PASS** |
| 3 | `cites_source` | `cites_source` | `1,211` | `0.1023` | `0.1742` | `0.1383` | `120` | `4 / 91` | `0 / 1` | **`0.6744`** | `[0.5441, 0.7711]` | **PASS** |
| 4 | `quantified` | `quantified` | `1,211` | `0.1386` | `0.1726` | `0.1556` | `164` | `4 / 45` | `0 / 1` | **`0.8464`** | `[0.7503, 0.9189]` | **PASS** |
| 5 | `evaluative` | `evaluative` | `1,211` | `0.1090` | `0.2013` | `0.1552` | `116` | `16 / 128` | `0 / 0` | `0.5539` | `[0.4799, 0.6027]` | fail |
| 6 | `comparative` | `comparative_or_contrastive` | `1,202` | `0.0635` | `0.1223` | `0.0929` | `73` | `4 / 74` | `0 / 0` | **`0.6198`** | `[0.5492, 0.6864]` | **PASS** |
| 7 | `scope_bounded` | `scope_or_limitation` | `1,212` | `0.0173` | `0.0512` | `0.0342` | `19` | `2 / 43` | `0 / 0` | `0.4434` | `[0.2455, 0.5885]` | fail |
| 8 | `flags_limitation` | `scope_or_limitation` | `1,209` | `0.0743` | `0.1323` | `0.1033` | `77` | `13 / 83` | `0 / 3` | `0.5756` | `[0.4318, 0.6557]` | fail |
| 9 | `causal` | `causal_or_explanatory` | `1,201` | `0.1724` | `0.2265` | `0.1995` | `190` | `19 / 82` | `0 / 1` | **`0.7386`** | `[0.6802, 0.7966]` | **PASS** |
| 10 | `signposting` | `signposting_or_metadiscourse` | `1,198` | `0.0380` | `0.0576` | `0.0478` | `46` | `0 / 23` | `0 / 1` | **`0.7903`** | `[0.6747, 0.8847]` | **PASS** |
| — | **Mean atomic mark `kappa`** | — | — | — | — | — | — | — | — | **`0.6629`** | — | `7 / 10` pass |

**`epistemic_certainty` vs `evaluative` overlap:** Reader A `P(evaluative=yes | epistemic_certainty=yes) = 3 / 10 = 30.00 %`; Reader B `5 / 13 = 38.46 %` — closely aligned with MV-67's `boosted` overlap (`35.29 %` / `29.41 %`) while boosting agreement from `0.5803` to `0.6928` (`A = 0.83 %`, `B = 1.08 %`, virtually eliminating the `2.02x` rate mismatch).

---

## 4. Deterministic rolled-up parent reliability vs. MV-67 v3 (paired 14-doc bootstrap)

### 4.1 Rolled-up parent roles (`8` roles + `other`)

Overall rolled-up 8-role + `other` `kappa` is **`0.5910`** (95 % CI `[0.5201, 0.6582]`, `n_both = 1,190`) vs. MV-67 v3 **`0.6126`** (95 % CI `[0.5416, 0.6803]`, `n_both = 1,206`), paired delta = **`-0.0216`** (paired 14-doc bootstrap 95 % CI **`[-0.0580, +0.0186]`**, `0` left out). Atomic overall vs. MV-67 v3 delta = **`-0.0372`** (`0.5755` vs `0.6126`, paired 95 % CI **`[-0.0768, +0.0087]`**). `4 / 8` parent roles pass `kappa >= 0.60` vs. `6 / 8` in MV-67 v3.

| # | MV-67 Parent Role | Atomic Children | MV-71 Rolled-Up `kappa` (95 % CI) | MV-67 v3 `kappa` | Paired `Delta` (`MV-71 - MV-67`) | Paired 95 % CI (14-doc boot) | `>= 0.60` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `propose_or_recommend` | `recommend`, `propose` | **`0.6362`** (`[0.4980, 0.7383]`) | `0.7439` | `-0.1077` | `[-0.2243, +0.0734]` | **PASS** |
| 2 | `state_limitation_or_caveat` | `state_limitation`, `state_caveat` | `0.4114` (`[0.2325, 0.5623]`) | `0.6178` | **`-0.2064`** | **`[-0.3668, -0.0788]`** | fail (sig. drop) |
| 3 | `compare_or_contrast` | `compare` | **`0.7629`** (`[0.6056, 0.8626]`) | `0.6710` | **`+0.0919`** | `[-0.0342, +0.1877]` | **PASS** |
| 4 | `define_or_classify` | `define`, `classify` | `0.5183` (`[0.4163, 0.7437]`) | `0.5401` | `-0.0218` | `[-0.1438, +0.0858]` | fail |
| 5 | `describe_method_or_procedure` | `describe_method` | `0.5886` (`[0.5044, 0.6914]`) | `0.6523` | `-0.0637` | `[-0.1462, +0.0546]` | fail |
| 6 | `report_finding_or_observation` | `report_finding` | **`0.6029`** (`[0.4793, 0.6790]`) | `0.6450` | `-0.0421` | `[-0.1261, +0.0385]` | **PASS** |
| 7 | `explain_mechanism_or_cause` | `explain_cause` | `0.5902` (`[0.4851, 0.6968]`) | `0.6412` | `-0.0510` | `[-0.1295, +0.0534]` | fail |
| 8 | `provide_background_or_context` | `orient_document`, `provide_background` | **`0.6027`** (`[0.5509, 0.6652]`) | `0.5089` | **`+0.0938`** | **`[+0.0326, +0.1688]`** | **PASS** (sig. gain) |
| — | **Overall (8 roles + `other`)** | `12` atomic + `other` | `0.5910` (`[0.5201, 0.6582]`) | `0.6126` | `-0.0216` | `[-0.0580, +0.0186]` | `4 / 8` pass |

### 4.2 Rolled-up parent marks (`9` marks, Kleene 3-valued `OR` on split mark)

Mean rolled-up mark `kappa` rose from `0.6645` to **`0.6837`** (`+0.0192`, `0.0008` below V4's `+0.0200` bar), with `7 / 9` parent marks passing `>= 0.60` (unchanged count: `boosted -> epistemic_certainty` moved to **PASS**, while `evaluative` dropped to fail):

| # | MV-67 Parent Mark | Atomic Children | MV-71 Rolled-Up `kappa` (95 % CI) | MV-67 v3 `kappa` | Paired `Delta` (`MV-71 - MV-67`) | Paired 95 % CI (14-doc boot) | `>= 0.60` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `hedged` | `hedged` | **`0.6937`** (`[0.6206, 0.7722]`) | `0.7514` | `-0.0577` | `[-0.0983, -0.0189]` | **PASS** |
| 2 | `boosted` | `epistemic_certainty` | **`0.6928`** (`[0.3966, 0.9328]`) | `0.5803` | **`+0.1125`** | `[-0.1387, +0.3551]` | **PASS** (newly passing) |
| 3 | `cites_source` | `cites_source` | **`0.6744`** (`[0.5441, 0.7711]`) | `0.6936` | `-0.0192` | `[-0.0590, +0.0175]` | **PASS** |
| 4 | `quantified` | `quantified` | **`0.8464`** (`[0.7503, 0.9189]`) | `0.8008` | **`+0.0456`** | **`[+0.0209, +0.0735]`** | **PASS** (sig. gain) |
| 5 | `evaluative` | `evaluative` | `0.5539` (`[0.4799, 0.6027]`) | `0.6255` | **`-0.0716`** | **`[-0.1259, -0.0059]`** | fail (sig. drop) |
| 6 | `comparative_or_contrastive` | `comparative` | **`0.6198`** (`[0.5492, 0.6864]`) | `0.6312` | `-0.0114` | `[-0.1083, +0.0781]` | **PASS** |
| 7 | `scope_or_limitation` | `scope_bounded`, `flags_limitation` | `0.5433` (`[0.4376, 0.6261]`) | `0.3981` | **`+0.1452`** | `[-0.0563, +0.3603]` | fail (large lift) |
| 8 | `causal_or_explanatory` | `causal` | **`0.7386`** (`[0.6802, 0.7966]`) | `0.7222` | `+0.0164` | `[-0.0262, +0.0522]` | **PASS** |
| 9 | `signposting_or_metadiscourse` | `signposting` | **`0.7903`** (`[0.6747, 0.8847]`) | `0.7776` | `+0.0127` | `[-0.0932, +0.1032]` | **PASS** |
| — | **Mean parent mark `kappa`** | `10` atomic marks | **`0.6837`** | `0.6645` | **`+0.0192`** | — | `7 / 9` pass |

### 4.3 Model-family-aligned within-reader consistency (MV-71 rolled-up vs. MV-67 v3)

Because MV-67 assigned `gemma-26b` to Reader A and `qwen3.8-27b-hq` to Reader B whereas MV-71 assigned `qwen3.8-27b-hq` to Reader A and `gemma-26b` to Reader B, within-model consistency is aligned by model family:

- **`qwen3.8-27b-hq`** (MV-71 Reader A vs. MV-67 Reader B): **`989 / 1,190` (`83.11 %`)** identical rolled-up parent role.
- **`gemma-26b`** (MV-71 Reader B vs. MV-67 Reader A): **`933 / 1,212` (`76.98 %`)** identical rolled-up parent role.

---

## 5. Relabel self-agreement (`10 %` sample, `seed = 67002`, bar `>= 0.85`)

| Task | Reader A (`c0.qwen3.8-27b-hq`) | Reader B (`c2.gemma-26b`) |
| --- | --- | --- |
| `roles` (`n = 113`) | `1.0000` (`113/113`) | `0.9912` (`112/113`) |
| `mark 1` (`hedged`, `n = 125`) | `1.0000` (`125/125`) | `1.0000` (`125/125`) |
| `mark 2` (`epistemic_certainty`, `n = 122`) | `1.0000` (`122/122`) | `1.0000` (`122/122`) |
| `mark 3` (`cites_source`, `n = 127`) | `1.0000` (`127/127`) | `0.9921` (`126/127`) |
| `mark 4` (`quantified`, `n = 139`) | `0.9928` (`138/139`) | `1.0000` (`139/139`) |
| `mark 5` (`evaluative`, `n = 123`) | `1.0000` (`123/123`) | `0.9837` (`121/123`) |
| `mark 6` (`comparative`, `n = 109`) | `0.9908` (`108/109`) | `1.0000` (`109/109`) |
| `mark 7` (`scope_bounded`, `n = 114`) | `1.0000` (`114/114`) | `0.9912` (`113/114`) |
| `mark 8` (`flags_limitation`, `n = 122`) | `1.0000` (`122/122`) | `1.0000` (`122/122`) |
| `mark 9` (`causal`, `n = 120`) | `1.0000` (`120/120`) | `0.9917` (`119/120`) |
| `mark 10` (`signposting`, `n = 130`) | `1.0000` (`130/130`) | `0.9231` (`120/120` compared, `10` unans.) |
| **Micro overall (`n = 1,344`)** | **`0.9985` (`1,342/1,344`, `0` unans., `11/11` hold)** | **`0.9881` (`1,328/1,334`, `10` unans., `11/11` hold)** |

---

## 6. Execution, F1 chunk status counts, `gq` leases, D-089 unloads & SHA-256 manifest

All Step 2 stages executed on branch `task/r313-mv71-d114-atomic-scheme-step2` (worktree base `ee1a8acf44b472c8889232acfe0d5ad4b70f20ac`, packet base `bbc5b9d2020035a550f3d77278487e092d8906f9`) with `$0.00` USD cloud spend:

| Stage / Reader | `gq` claim & thread cap | `gq` lease ID | `ok` | `partial` (F1) | `error` | Attempts / retries | Unanswered cells | `cut` (`length`) | Max prompt bytes / tokens | Elapsed / wall | D-089 unload lease & outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Reader A (`c0.qwen3.8-27b-hq`) | `llm=c0.qwen3.8-27b-hq`, threads `1` | `770d73580f` | `1,789` | `2` | `2` | `1,801` (`8` retries) | `23` (`22` roles, `1` mark) | `0` (`1,793` `stop`) | `54,834` B / `11,270` tok | `3,159.98 s` (`55m` of `90m`, req sum `3,048.13 s`) | `a2c5380b59` — `OK`, `exit 0` |
| Reader B (`c2.gemma-26b`) | `llm=c2.gemma-26b`, threads `1` | `4187fda9f5` | `1,787` | `1` | `5` | `1,805` (`12` retries) | `53` (`0` roles, `53` marks) | `0` (`1,793` `stop`) | `54,834` B / `11,266` tok | `1,115.33 s` (`21m` of `60m`, req sum `997.81 s`) | `ee0948f304` — `OK`, `exit 0` |
| `read` | `cpu:4`, threads `4` | `bdab82e7c9` | — | — | — | — | — | — | — | `< 10 s` | n/a |
| `compare` | `cpu:4`, threads `4` | `efc3904965` | — | — | — | — | — | — | — | `< 10 s` | n/a |

*(Final PR-head 6-gram privacy scan [`cpu:2`, threads `2`], `analysis.signal_gates`, and full test gate [`cpu:8`, threads `8`] lease IDs are recorded at the exact PR head SHA in the PR description and `.agent-runs/R313/incoming/A408-1.json`.)*

- **F1 strict `ok` / `partial` / `error` breakdown (never promoted to `ok`):**
  - **Reader A (`1,789` `ok`, `2` `partial`, `2` `error`, exit code `2` per `d114_atomic_scheme.py:4299`):** `2` `error` role chunks (`incomplete_parse:10/10`, `incomplete_parse:6/6`), `1` `partial` role chunk (`incomplete_parse:6/10`), and `1` `partial` `mark 5` (`evaluative`) chunk (`incomplete_parse:1/9`), all after `3` deterministic attempts with `finish_reason="stop"`.
  - **Reader B (`1,787` `ok`, `1` `partial`, `5` `error`, exit code `2` per `d114_atomic_scheme.py:4299`):** `0` role errors; `1` `error` each on `mark 2` (`epistemic_certainty`), `mark 6` (`comparative`), and `mark 9` (`causal`) (`incomplete_parse:10/10`), plus `2` `error` (`incomplete_parse:10/10`, one label + one relabel) and `1` `partial` (`incomplete_parse:3/10`) on `mark 10` (`signposting`), all after `3` attempts with `finish_reason="stop"`.
- **D-089 unload verification:** After both conditional unloads (`ee0948f304` on `c2.gemma-26b`, `a2c5380b59` on `c0.qwen3.8-27b-hq`), `gq status` confirmed `llama-swap models: none loaded`.
- **Lease recording verification:** Both `requests-A.jsonl` (`lease_ids: ["770d73580f"]`) and `requests-B.jsonl` (`lease_ids: ["4187fda9f5"]`) recorded their exact `gq` lease IDs.

### 6.1 Verified Step 1 freeze & preregistration SHA-256s (unchanged)

- `experiments/preregistration/d114_atomic_scheme.json`: `212b65eb00c9d09735de616432eb6be3f8f20f1c31f2239f3dc28ba1a353b409`
- `output/moves/mv71-r313/scheme.json`: `4eb977a0b66464533a98186caafdc122474f34f9f8ef5ebec58562f9ee7e9d0a`
- `output/moves/mv71-r313/rollup_map.json`: `e4c97fd3f305b510350624daa6cb2688f8a6b0eff785b8a485f464a490f90372`
- `output/moves/mv71-r313/sections.jsonl`: `4123c97cc9c167ff5301155ec5bf79a823b44fc73178e83ca236b7b8846138b2`
- `output/moves/mv71-r313/freeze.json`: `9cc0825e96b32946a652a0b3d101e92db026885ea7fb207131b5d26b335b52ab`

### 6.2 Private Step 2 output SHA-256s (`output/moves/mv71-r313/run/`, gitignored)

*(Note: `experiments.d114_atomic_scheme` writes the reader journals as `requests-A.jsonl` and `requests-B.jsonl` and also writes `table_rolled_up.jsonl`; no separate `labels-*.jsonl` files exist.)*

- `run/report.json`: `d32c153bf5a3ba83ddc776ae9a8212b25cf3bbe284bf2b53a370a46ad9dfb87b`
- `run/table.jsonl`: `7568255ef38e992bf06a0563fd5bdf46b3bd0ee7c91332d1dc9aff450a0682e5`
- `run/table_rolled_up.jsonl`: `6a3f5be8ae90a0f9dc12343b4a5f4ce11d91c65caf0d22c380ad3e1db40aa6ea`
- `run/comparison.json`: `59792362df3562e0e00d7f9f3ba146ddb637a8933ca50895f43d9ae5e4c16e81`
- `run/requests-A.jsonl`: `4deccd7ae9303bb6833ecf0d732c7e5b569f1c0646f834a3f4ccad42d24c453a`
- `run/requests-B.jsonl`: `f3969191fccc86b4efa28dc43a51b632d556eb3f7956abd517cc7dd1a46121b5`

---

## 7. Diagnostic takeaways & residuals

1. **What worked (selective atomic & naming wins):**
   - Splitting `provide_background_or_context` into `orient_document` (`kappa = 0.6528`, PASS) and `provide_background` (`0.5557`) produced a statistically significant **`+0.0938`** rolled-up gain (paired 95 % CI `[+0.0326, +0.1688]`, lifting the parent above `0.60` for the first time at `0.6027`).
   - Replacing vague `boosted` with `epistemic_certainty` lifted mark `kappa` by **`+0.1125`** (`0.5803 -> 0.6928`, PASS), and splitting `scope_or_limitation` into `scope_bounded` (`0.4434`) + `flags_limitation` (`0.5756`) lifted the rolled-up parent by **`+0.1452`** (`0.3981 -> 0.5433`).
   - Simplifying `compare_or_contrast -> compare` lifted role `kappa` by **`+0.0919`** (`0.6710 -> 0.7629`), and `quantified` rose significantly by **`+0.0456`** (`0.8008 -> 0.8464`, CI `[+0.0209, +0.0735]`).
2. **Why the full atomic split failed (`does not support atomic hypothesis`):**
   - **`state_caveat` collapse:** Reader B (`c2.gemma-26b`) almost never assigned `state_caveat` (`2/1,190 = 0.17 %`) while Reader A (`c0.qwen3.8-27b-hq`) assigned it `49` times (`4.12 %`), yielding `0` `both_yes` (`kappa = -0.0032`) and pulling rolled-up `state_limitation_or_caveat` down by **`-0.2064`** (`0.6178 -> 0.4114`, CI `[-0.3668, -0.0788]`).
   - **Over-fragmentation of rare roles:** `classify` (`1.01 %` mean share, `4` `both_yes`, `kappa = 0.3267`) and `recommend` (`2.65 %` mean share, `A = 3.78 %` vs `B = 1.51 %`, `kappa = 0.5295`) lacked enough cross-reader consensus to match or beat their MV-67 parents.
   - **Mark calibration trade-off:** Tighter exclusions on `evaluative` compressed Reader A's share (`10.90 %` vs Reader B `20.13 %`), causing a significant **`-0.0716`** drop (`0.6255 -> 0.5539`, CI `[-0.1259, -0.0059]`).
3. **Residuals & next steps:**
   - **D-023 clean-room audit** is required on this Step 2 PR before reconciling or citing any figure as audited evidence.
   - **LLM-built / provisional boundary (D-110 / D-114):** Zero expert/operator judgment was used; this result decides nothing for MV-33, MV-43, MV-44, or MV-46. Any selective follow-up (e.g. keeping only the proven wins `orient_document` + `epistemic_certainty` + `compare` without splitting `state_limitation_or_caveat`) would require a separate planner decision.
