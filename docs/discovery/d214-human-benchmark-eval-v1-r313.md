# D-214 Lane 1: Zero-Shot External Human-Annotated Benchmark Evaluation of Published `v1` HF Model (`R313/A949`)

- **Date:** 2026-12-28
- **Round / Assignment:** `R313` / `A949` (`D214-v1-human-benchmark-eval`, under operator rulings **D-214**, **D-209**, **D-212**, **D-201**, **D-161**)
- **Model evaluated (read-only):** `/work/embed-write/output/hf-rhetorical-moves-v1/` (identical to live `kontitu/rhetorical-moves-modernbert-large`)
- **Code & tests:** `experiments/d214_human_benchmark_eval.py`, `tests/test_d214_human_benchmark_eval.py`
- **Aggregate metrics artifact (zero raw text):** `experiments/results/D214-v1-human-benchmark-eval.json`

## 1. Executive Summary & Basis Disclosure

- **Basis:** The `v1` checkpoint was trained strictly on dual local LLM consensus (`gemma-26b` + `qwen3.8-27b-hq`, `expert_count = 0`) over 80 open-license public documents. Here it is evaluated **zero-shot** (zero fine-tuning, zero threshold retuning) against **8 published human-annotated scientific corpora** (4 license-clean redistributable primary benchmarks + 4 local-only published human-expert corpora, metrics only with zero raw redistribution).
- **Compute & invariant compliance:** Offline `I9` inference (`HF_HUB_OFFLINE=1`), `cost_usd = 0.0`, right-sized to A2000 under `gq` (`D-209`):
  - Full 8-corpus run: `gq` lease `05a2be3baf` (`gpu.a2000:6GB`, `cpu:4`, GPU 4, `peak_vram_mb = 1079.72 MB`, `568.41 s` total).
  - `CSAbstruct` per-abstract cluster-CI fix rerun: `gq` lease `ec0693ede9` (`gpu.a2000:6GB`, `cpu:4`, GPU 4, `14.48 s`).
- **Key findings:**
  1. **Sentence-level discourse marks transfer strongly zero-shot where the unit matches:** `quantified` reaches **0.9633 AUROC / 0.8413 F1** on Pei & Jurgens `Number` (`n = 1,760`); `hedged` reaches **0.9341 AUROC / 0.7353 F1** on BioScope (`n = 14,541`, precision **0.9543**) and **0.8412–0.8663 AUROC** on Pei & Jurgens certainty (`n = 1,551`); `causal_or_explanatory` reaches **0.8318 AUROC / 0.6621 F1** on Yu 2019 (correlational excluded, `n = 2,063`) and **0.7926 AUROC / 0.5544 F1** (correlational as negative, `n = 3,061`); `comparative_or_contrastive` reaches **0.7516 AUROC / 0.5369 F1** on MultiCite citation intent (`n = 3,289`); `cites_source` reaches **0.9209 AUROC / 0.9382 recall** on MultiCite full text (`250` papers, `33,967` sentences); `states_own_conclusion` reaches **0.8265 AUROC** on ART/CoreSC and **0.8120 AUROC** on MuLMS-AZ.
  2. **Rhetorical roles transfer moderately-to-strongly on core empirical moves (`method`, `finding`, `background`, `other`) and reveal clear taxonomy-boundary gaps on `propose_or_recommend`:** Collapsed accuracy / κ is **0.6684 / 0.5578** on MuLMS-AZ (`50` papers, `7,582` sentences), **0.6479 / 0.5107** on CSAbstruct test (`226` abstracts, `1,349` sentences), and **0.6732 / 0.5222** on ART/CoreSC (`225` papers, `31,596` sentences). `v1` performs strongly on `describe_method_or_procedure` (F1 `0.67–0.80`), `report_finding_or_observation` (F1 `0.60–0.81`), and `other` (F1 `0.83`), while `propose_or_recommend` (`Motivation`/`OBJECTIVE`/`Mot+Goa+Hyp+Obj`) is consistently weak (F1 `0.15–0.28`) because IMRaD/AZ "objective/motivation" encompasses neutral study-aim statements that `v1` routes to `provide_background_or_context` or `describe_method_or_procedure`.
  3. **Selective prediction (`strict_5pct`, `tau = 0.8871`) monotonically improves zero-shot human accuracy on all 3 role corpora** at `55–59%` coverage (MuLMS-AZ collapsed `66.8% -> 75.7%`, CSAbstruct `64.8% -> 70.7%`, ART/CoreSC `67.3% -> 74.2%`), though selective error (`24–29%` collapsed) is well above the `5%` in-distribution LLM-consensus target due to taxonomy and domain shift.
  4. **Honest negative finding on MSciNLI:** On human-annotated MSciNLI pairs (`test n = 4,000`, `dev n = 1,000`) where linking phrases are stripped and the label is an inter-sentence NLI relation, `v1` is near-chance (`CONTRASTING -> comparative_or_contrastive` test AUROC **0.5637**, F1 **0.1462**; `REASONING -> causal_or_explanatory` test AUROC **0.5077**, F1 **0.2095**).
  5. **Explicitly `"not evaluable"` heads:** No public human gold benchmark exists for marks `evaluative` and `signposting_or_metadiscourse`, or for roles `state_limitation_or_caveat`, `compare_or_contrast`, and `define_or_classify`.

---

## 2. Primary Suite Results (4 License-Clean Redistributable Human Benchmarks)

All confidence intervals are **2,000-draw 95% bootstrap CIs** (`seed = 202601`): whole-document cluster bootstrap where document IDs exist (`MuLMS-AZ`, `CSAbstruct`), sentence bootstrap otherwise (`Pei & Jurgens`, `MSciNLI`).

### 2.1 Rhetorical Role Benchmarks (`MuLMS-AZ`, `CSAbstruct`)

| Corpus & Split | License | Docs / Sents | Eval Mode | Accuracy [95% CI] | Macro-F1 [95% CI] | Cohen's κ [95% CI] | Unmapped Pred Rate | `strict_5pct` Sel. Acc (Cov) | `balanced_10pct` Sel. Acc (Cov) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **MuLMS-AZ** (single-zone, 5 roles) | CC BY-SA 4.0 | 50 / 7,582 | Collapsed (5 roles) | 0.6684 [0.6381, 0.6968] | 0.5322 [0.5074, 0.5542] | 0.5578 [0.5212, 0.5919] | 0.0% | 0.7569 (59.5%) | 0.7157 (79.4%) |
| **MuLMS-AZ** (single-zone, 5 roles) | CC BY-SA 4.0 | 50 / 7,582 | Strict uncollapsed | 0.5711 [0.5404, 0.6012] | 0.5065 [0.4820, 0.5291] | 0.4609 [0.4278, 0.4929] | 18.7% | 0.6766 (59.5%) | 0.6274 (79.4%) |
| **CSAbstruct test** (5 roles) | Apache-2.0 | 226 / 1,349 | Collapsed (5 roles) | 0.6479 [0.6160, 0.6789] | 0.6206 [0.5805, 0.6560] | 0.5107 [0.4647, 0.5536] | 0.0% | 0.7074 (55.2%) | 0.6847 (78.1%) |
| **CSAbstruct test** (5 roles) | Apache-2.0 | 226 / 1,349 | Strict uncollapsed | 0.5360 [0.5048, 0.5671] | 0.5892 [0.5440, 0.6260] | 0.3951 [0.3526, 0.4365] | 16.6% | 0.6389 (55.2%) | 0.5859 (78.1%) |
| **CSAbstruct dev** (5 roles, secondary) | Apache-2.0 | 295 / 2,026 | Collapsed (5 roles) | 0.5469 [0.5205, 0.5742] | 0.5112 [0.4810, 0.5402] | 0.3760 [0.3414, 0.4119] | 0.0% | 0.6000 (54.3%) | 0.5722 (76.6%) |
| **CSAbstruct dev** (5 roles, secondary) | Apache-2.0 | 295 / 2,026 | Strict uncollapsed | 0.4373 [0.4136, 0.4616] | 0.4755 [0.4452, 0.5050] | 0.2791 [0.2496, 0.3095] | 19.4% | 0.5218 (54.3%) | 0.4762 (76.6%) |

Per-class collapsed F1 (support):
- **MuLMS-AZ:** `report_finding_or_observation` **0.8094** (`2,386`), `describe_method_or_procedure` **0.7992** (`1,966`), `provide_background_or_context` **0.5415** (`2,489`; precision `0.8218`, recall `0.4038`), `explain_mechanism_or_cause` **0.3582** (`472`), `propose_or_recommend` **0.1526** (`269`).
- **CSAbstruct test:** `other` **0.8305** (`61`), `provide_background_or_context` **0.7321** (`493`), `describe_method_or_procedure` **0.6667** (`421`), `report_finding_or_observation` **0.5969** (`219`), `propose_or_recommend` **0.2766** (`155`).

### 2.2 Discourse Mark Benchmarks (`Pei & Jurgens 2021`, `MSciNLI`, plus `MuLMS-AZ` mark tags)

| Corpus & Task | License | Target `v1` Mark | N (Pos / Neg) | F1 [95% CI] | Precision | Recall | Cohen's κ | AUROC [95% CI] | AUPRC [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Pei & Jurgens** (`certainty <= 4.0`, primary) | MIT | `hedged` | 1,551 (516 / 1,035) | 0.6376 [0.5984, 0.6766] | 0.9396 | 0.4826 | 0.5320 | 0.8412 [0.8181, 0.8637] | 0.8042 [0.7746, 0.8320] |
| **Pei & Jurgens** (`certainty < 4.0`, sensitivity) | MIT | `hedged` | 1,551 (298 / 1,253) | 0.7211 [0.6774, 0.7614] | 0.7660 | 0.6812 | 0.6596 | 0.8663 [0.8395, 0.8936] | 0.7817 [0.7402, 0.8216] |
| **Pei & Jurgens** (`Number != NotPresent`) | MIT | `quantified` | 1,760 (448 / 1,312) | 0.8413 [0.8142, 0.8671] | 0.9115 | 0.7813 | 0.7926 | 0.9633 [0.9534, 0.9729] | 0.9222 [0.9011, 0.9421] |
| **MSciNLI human test** (`CONTRASTING`, `[s1, s2]` -> `s2`) | CC BY-SA 4.0 | `comparative_or_contrastive` | 4,000 (1,000 / 3,000) | 0.1462 [0.1206, 0.1721] | 0.2874 | 0.0980 | 0.0218 | 0.5637 [0.5430, 0.5839] | 0.2851 [0.2651, 0.3091] |
| **MSciNLI human test** (`REASONING`, `[s1, s2]` -> `s2`) | CC BY-SA 4.0 | `causal_or_explanatory` | 4,000 (1,000 / 3,000) | 0.2095 [0.1868, 0.2334] | 0.2121 | 0.2070 | -0.0497 | 0.5077 [0.4885, 0.5255] | 0.2383 [0.2234, 0.2553] |
| **MSciNLI human dev** (`CONTRASTING`, `[s1, s2]` -> `s2`) | CC BY-SA 4.0 | `comparative_or_contrastive` | 1,000 (250 / 750) | 0.1552 [0.1027, 0.2069] | 0.3059 | 0.1040 | 0.0325 | 0.5599 [0.5177, 0.6003] | 0.2875 [0.2479, 0.3339] |
| **MSciNLI human dev** (`REASONING`, `[s1, s2]` -> `s2`) | CC BY-SA 4.0 | `causal_or_explanatory` | 1,000 (250 / 750) | 0.2021 [0.1542, 0.2536] | 0.2133 | 0.1920 | -0.0455 | 0.5271 [0.4867, 0.5666] | 0.2498 [0.2178, 0.2893] |
| **MuLMS-AZ** (`Conclusion` zone, 50 docs) | CC BY-SA 4.0 | `states_own_conclusion` | 9,268 (681 / 8,587) | 0.3067 [0.2752, 0.3414] | 0.1996 | 0.6623 | 0.2184 | 0.8120 [0.7915, 0.8306] | 0.2391 [0.2004, 0.2795] |
| **MuLMS-AZ** (`MEASUREMENT` tag, 50 docs) | CC BY-SA 4.0 | `quantified` | 9,268 (2,118 / 7,150) | 0.4779 [0.4467, 0.5073] | 0.4427 | 0.5194 | 0.3069 | 0.7064 [0.6837, 0.7292] | 0.4323 [0.3967, 0.4715] |

Note on Pei & Jurgens `hedged`: Spearman rank correlation between `p(hedged)` and `-certainty` is **0.5851** (`n = 1,551`). By released split (`certainty <= 4.0`): `test` (`n=136`) F1 **0.7179** / AUROC **0.8698**, `train` (`n=1,084`) F1 **0.6630** / AUROC **0.8530**, `val` (`n=136`) F1 **0.5570** / AUROC **0.7642**, `ext` (`n=195`) F1 **0.4615** / AUROC **0.8081**. (The released JSONL does not include an abstract-vs-news source column.)

---

## 3. Local-Only Published Human-Expert Corpora (Metrics Only, Zero Redistribution)

All 4 corpora were directly downloadable without registration walls and evaluated locally under `/work/embed-write/output/d214-human-benchmarks/` (gitignored; zero raw text or per-example labels committed).

### 3.1 ART/CoreSC (225 Full Chemistry Papers, CC BY-NC 3.0)

- **Roles (`31,596` non-`Con` sentences across `225` papers, 4 mapped roles):**
  - Collapsed (4 roles): Accuracy **0.6732** `[0.6588, 0.6868]`, Macro-F1 **0.5554** `[0.5455, 0.5660]`, κ **0.5222** `[0.5045, 0.5395]`. Per-class F1: `report_finding_or_observation` **0.7794** (`12,032`), `describe_method_or_procedure` **0.7293** (`10,047`), `provide_background_or_context` **0.5256** (`6,657`), `propose_or_recommend` **0.1874** (`2,860`).
  - Strict uncollapsed (`31.4%` unmapped predictions): Accuracy **0.4968** `[0.4820, 0.5125]`, Macro-F1 **0.4714** `[0.4610, 0.4820]`, κ **0.3551** `[0.3400, 0.3709]`.
  - Selective prediction (`strict_5pct` τ=0.8871, `56.9%` coverage): collapsed accuracy **0.7421** (strict **0.5945**). `balanced_10pct` (`77.7%` coverage): collapsed accuracy **0.7100** (strict **0.5454**).
- **Mark (`Con` -> `states_own_conclusion`, `34,679` sentences, `3,083` pos / `31,596` neg):**
  - AUROC **0.8265** `[0.8174, 0.8354]`, AUPRC **0.3081** `[0.2790, 0.3396]`, Recall **0.7668** `[0.7470, 0.7883]`, Precision **0.2246**, F1 **0.3474** `[0.3243, 0.3701]`, κ **0.2434**.

### 3.2 MultiCite, BioScope, and Yu 2019 (Mark Benchmarks)

| Corpus & Split | License (Local-Only) | Target `v1` Mark | Docs / Sents (Pos / Neg) | F1 [95% CI] | Precision | Recall | Cohen's κ | AUROC [95% CI] | AUPRC [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **MultiCite full-text** (first 250 sorted papers) | CC BY-NC 2.0 | `cites_source` | 250 / 33,967 (2,296 / 31,671) | 0.4753 [0.4573, 0.4927] | 0.3183 | 0.9382 | 0.4164 | 0.9209 [0.9140, 0.9268] | 0.3281 [0.3093, 0.3476] |
| **MultiCite test** (`similarities`/`differences`) | CC BY-NC 2.0 | `comparative_or_contrastive` | — / 3,289 (887 / 2,402) | 0.5369 [0.5071, 0.5665] | 0.6471 | 0.4589 | 0.4034 | 0.7516 [0.7321, 0.7724] | 0.5829 [0.5508, 0.6199] |
| **BioScope abstracts** (speculation cue) | Research-only | `hedged` | 1,273 / 11,871 (2,101 / 9,770) | 0.7568 [0.7407, 0.7723] | 0.9557 | 0.6264 | 0.7171 | 0.9418 [0.9347, 0.9485] | 0.8782 [0.8667, 0.8891] |
| **BioScope full papers** (speculation cue) | Research-only | `hedged` | 9 / 2,670 (519 / 2,151) | 0.6403 [0.5758, 0.7041] | 0.9472 | 0.4836 | 0.5859 | 0.9106 [0.8864, 0.9331] | 0.8171 [0.7715, 0.8632] |
| **BioScope pooled** (abstracts + full papers) | Research-only | `hedged` | 1,282 / 14,541 (2,620 / 11,921) | 0.7353 [0.7134, 0.7570] | 0.9543 | 0.5981 | 0.6927 | 0.9341 [0.9252, 0.9430] | 0.8649 [0.8509, 0.8788] |
| **Yu 2019** (Correlational = 0) | GPL-3.0 / PubMed | `causal_or_explanatory` | — / 3,061 (707 / 2,354) | 0.5544 [0.5255, 0.5823] | 0.5035 | 0.6167 | 0.4024 | 0.7926 [0.7730, 0.8110] | 0.5447 [0.5062, 0.5853] |
| **Yu 2019** (Correlational excluded) | GPL-3.0 / PubMed | `causal_or_explanatory` | — / 2,063 (707 / 1,356) | 0.6621 [0.6326, 0.6914] | 0.7148 | 0.6167 | 0.5050 | 0.8318 [0.8129, 0.8494] | 0.7104 [0.6734, 0.7467] |

---

## 4. Frozen Many-to-One Mapping Tables & `"Not Evaluable"` Heads

| Corpus | Source Label(s) | Mapped `D-161` Target | Excluded / Unmapped (`"not evaluable"`) |
| --- | --- | --- | --- |
| **MuLMS-AZ** | `Background`, `Background_PriorWork` -> `provide_background_or_context`; `Motivation` -> `propose_or_recommend`; `Experiment`, `Exp_Preparation`, `Exp_Characterization` -> `describe_method_or_procedure`; `Results` -> `report_finding_or_observation`; `Explanation`, `Explanation_Hypothesis`, `Explanation_Assumption` -> `explain_mechanism_or_cause` | 5 `D-161` roles (single-zone spans only; `1,076` multi-zone spans excluded; `597` `Conclusion`-only spans evaluated on `states_own_conclusion` mark; `MEASUREMENT` evaluated on `quantified` mark) | Roles: `state_limitation_or_caveat`, `compare_or_contrast`, `define_or_classify`, `other` |
| **CSAbstruct** | `background` -> `provide_background_or_context`; `objective` -> `propose_or_recommend`; `method` -> `describe_method_or_procedure`; `result` -> `report_finding_or_observation`; `other` -> `other` | 5 `D-161` roles | Roles: `state_limitation_or_caveat`, `compare_or_contrast`, `define_or_classify`, `explain_mechanism_or_cause` |
| **ART/CoreSC** | `Bac` -> `provide_background_or_context`; `Mot`, `Goa`, `Hyp`, `Obj` -> `propose_or_recommend`; `Met`, `Exp`, `Mod` -> `describe_method_or_procedure`; `Obs`, `Res` -> `report_finding_or_observation`; `Con` -> `states_own_conclusion` mark | 4 `D-161` roles + 1 mark | Roles: `state_limitation_or_caveat`, `compare_or_contrast`, `define_or_classify`, `explain_mechanism_or_cause`, `other` |
| **Pei & Jurgens** | `sentence-level-certainty <= 4.0` (primary) and `< 4.0` (sensitivity) -> `hedged`; `aspect-level-certainty.Number != "NotPresent"` -> `quantified` | 2 marks | — |
| **MSciNLI** | Human `dev`/`test` only (`train` excluded): `contrasting` -> `comparative_or_contrastive`; `reasoning` -> `causal_or_explanatory` (scored on `s2` given `[s1, s2]`) | 2 marks | — |
| **MultiCite** | Full text `sent_id in cite_sentences` -> `cites_source`; test `similarities` or `differences` (XML `<cite>` stripped) -> `comparative_or_contrastive` | 2 marks | — |
| **BioScope** | Sentence contains `<cue type="speculation">` -> `hedged` | 1 mark | — |
| **Yu 2019** | `1` (Direct causal) + `2` (Conditional causal) -> `causal_or_explanatory = 1`; `0` -> `0`; `3` (Correlational) reported both as `0` and excluded | 1 mark | — |

**Globally `"not evaluable"` in public human benchmarks:**
- **Marks (`2 / 8`):** `evaluative`, `signposting_or_metadiscourse`.
- **Roles (`3 / 9`):** `state_limitation_or_caveat`, `compare_or_contrast`, `define_or_classify`.

---

## 5. Honest Caveats & Failure-Mode Analysis

1. **IMRaD / AZ coarseness vs. `D-161` functional moves:** `CSAbstruct` and `ART/CoreSC` lack classes for `explain_mechanism_or_cause`, `compare_or_contrast`, `define_or_classify`, and `state_limitation_or_caveat`. Under strict uncollapsed scoring, `16.6–31.4%` of `v1`'s predictions fall into these finer `D-161` roles and are counted as errors even when functionally accurate. Both strict and collapsed scores are therefore reported side by side.
2. **MuLMS-AZ single-annotator bias & domain shift:** MuLMS-AZ is annotated primarily by a single materials-science graduate student (with high agreement reported on a double-annotated subset), and its `MEASUREMENT` tag includes qualitative/experimental measurement procedures without numeric values, explaining why `quantified` scores `0.9633` AUROC on Pei & Jurgens `Number` vs. `0.7064` AUROC on MuLMS-AZ `MEASUREMENT`.
3. **Pei & Jurgens mixed abstract/news corpus:** Roughly half of Pei & Jurgens findings originate from science news rather than peer-reviewed papers, and the released JSONL omits the abstract-vs-news source column; domain shift on news findings likely depresses recall (`0.4826` at `<=4.0`, `0.6812` at `<4.0`) while precision remains very high (`0.9396`).
4. **MSciNLI pair-unit mismatch & stripped linking phrases:** MSciNLI labels the *inferential relationship* between two sentences with explicit discourse connectives removed. `v1` is a single-sentence functional tagger, so near-chance performance (`0.56` / `0.51` AUROC) reflects a construct mismatch rather than an absence of comparative/causal capability (compare MultiCite `0.7516` AUROC for `comparative_or_contrastive` and Yu 2019 `0.8318` AUROC for `causal_or_explanatory`).
5. **MultiCite `cites_source` partial annotation of full papers:** In `full-v20210918.json`, `cite_sentences` only enumerates the specific target citations annotated for intent in `y`, not every bibliographic citation in the full paper. Consequently `v1` achieves `93.8%` recall and `0.9209` AUROC, while apparent false positives (`precision = 0.3183`) include real unannotated citations in the same papers.
6. **Zero public human gold set for 2 marks and 3 roles:** `evaluative`, `signposting_or_metadiscourse`, `state_limitation_or_caveat`, `compare_or_contrast`, and `define_or_classify` remain unvalidated by external human benchmarks and motivate a targeted in-house human gold set for `v2.0`.

---

## 6. Proposed HF `README.md` Addendum (For Operator Review — NOT Auto-Pushed)

> **Operator note (D-214, D-201):** The block below is drafted for review before any manual update to `kontitu/rhetorical-moves-modernbert-large`. `/work/embed-write/output/hf-rhetorical-moves-v1/` was kept strictly read-only.

```markdown
## Zero-Shot External Human-Annotated Benchmark Evaluation

To test out-of-distribution generalization beyond dual-LLM consensus (`expert_count = 0`), `v1` was evaluated **zero-shot** (no fine-tuning or threshold retuning) on 4 license-clean redistributable human-annotated scientific benchmarks (and cross-checked locally on 4 non-redistributed human-expert corpora). All CIs are 2,000-draw 95% bootstrap CIs (document-cluster where document IDs exist).

### Redistributable Human Benchmarks (Primary Suite)

| Benchmark (License) | Task / Target Head | N (Docs / Sents) | Key Metrics [95% CI] |
| --- | --- | --- | --- |
| **MuLMS-AZ** (CC BY-SA 4.0) | 5 mapped roles (collapsed / strict) | 50 / 7,582 | Acc 0.6684 [0.6381, 0.6968], κ 0.5578 (strict Acc 0.5711, κ 0.4609); `strict_5pct` sel. Acc 0.7569 at 59.5% cov |
| **CSAbstruct test** (Apache-2.0) | 5 mapped roles (collapsed / strict) | 226 / 1,349 | Acc 0.6479 [0.6160, 0.6789], Macro-F1 0.6206, κ 0.5107 (strict Acc 0.5360, Macro-F1 0.5892); `strict_5pct` sel. Acc 0.7074 at 55.2% cov |
| **Pei & Jurgens 2021** (MIT) | `quantified` (`Number != NotPresent`) | — / 1,760 | AUROC 0.9633 [0.9534, 0.9729], AUPRC 0.9222, F1 0.8413 [0.8142, 0.8671], κ 0.7926 |
| **Pei & Jurgens 2021** (MIT) | `hedged` (`certainty <= 4.0` / `< 4.0`) | — / 1,551 | AUROC 0.8412 [0.8181, 0.8637], F1 0.6376, Prec 0.9396 (at `< 4.0`: AUROC 0.8663, F1 0.7211, κ 0.6596; Spearman ρ = 0.5851) |
| **MSciNLI human test** (CC BY-SA 4.0) | `comparative_or_contrastive` / `causal_or_explanatory` (pair NLI) | — / 4,000 | Near-chance due to pair-unit mismatch & stripped connectives: AUROC 0.5637 / 0.5077, F1 0.1462 / 0.2095 |

### Local-Only Human-Expert Cross-Checks (Metrics Only, Zero Redistribution)

| Benchmark (License) | Task / Target Head | N (Docs / Sents) | Key Metrics [95% CI] |
| --- | --- | --- | --- |
| **ART/CoreSC** (CC BY-NC 3.0) | 4 mapped roles (collapsed / strict) | 225 / 31,596 | Acc 0.6732 [0.6588, 0.6868], κ 0.5222 (strict Acc 0.4968); `Con -> states_own_conclusion` AUROC 0.8265 |
| **BioScope** (Research-only) | `hedged` (speculation cues, pooled) | 1,282 / 14,541 | AUROC 0.9341 [0.9252, 0.9430], AUPRC 0.8649, F1 0.7353, Prec 0.9543, Rec 0.5981 |
| **Yu 2019** (PubMed conclusions) | `causal_or_explanatory` (corr. excl. / corr. = 0) | — / 2,063 (3,061) | AUROC 0.8318 [0.8129, 0.8494], F1 0.6621 (with corr. = 0: AUROC 0.7926, F1 0.5544) |
| **MultiCite** (CC BY-NC 2.0) | `cites_source` (250 papers) / `comparative_or_contrastive` (test) | 250 / 33,967 & 3,289 | `cites_source` AUROC 0.9209, Rec 0.9382; `comparative_or_contrastive` AUROC 0.7516, F1 0.5369 |

### External Benchmark Coverage Gaps (`not evaluable`)
- **Marks without public human gold:** `evaluative`, `signposting_or_metadiscourse`.
- **Roles without public human gold:** `state_limitation_or_caveat`, `compare_or_contrast`, `define_or_classify`.
- **Known taxonomy gap:** IMRaD/AZ `OBJECTIVE`/`Motivation` maps imperfectly to `propose_or_recommend` (zero-shot F1 0.15–0.28), whereas `describe_method_or_procedure` (F1 0.67–0.80) and `report_finding_or_observation` (F1 0.60–0.81) transfer reliably.
```
