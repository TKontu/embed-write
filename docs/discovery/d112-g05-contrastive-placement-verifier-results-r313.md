# MV-111 · D-112 `G-05` Placement Contrastive Stage-2 Verifier Rescue: Step 2 Results (D-034 Amendment 1)

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** D-112 discovery result (Round 222 / Amendment 1 Round 230, D-115) executed 100% offline/locally at **`$0.00` USD** cloud spend. It is **NOT** a `G-05` gate pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. All frozen Step-1 / Amendment-1 code, preregistration JSON, tests, `docs/todo*.md`, `docs/decisions.md`, and prior `output/moves/` directories remain strictly unmodified.

- **Row & lane:** `MV-111` Step 2 (D-034 Amendment 1 resume + offline evaluation) of `docs/todo-09-corpus.md`, lane `R313/A542` (2026-12-17), executing the D-034-approved Amendment 1 freeze (`PR #1615`, merge `3331e23d93936a0149e13854bc51403dfd619630`; original Step-1 freeze in `docs/discovery/d112-g05-contrastive-placement-verifier-r313.md`).
- **Basis & population:** Exact `MV-91`..`MV-108` `5,208`-item placement denominator (`246` planted positives + `4,962` unperturbed negatives across `246` multi-paragraph sections / `24` non-MV-33 discovery docs / `5` verbatim folds; private `test_half` untouched) on `MV-108`'s exact frozen `989`-candidate zero-truncation `r85` funnel (`207` planted positives, `782` unperturbed negatives; `mv108-r313/funnel_manifest.json`).
- **Amendment 1 1-item resume & cryptographic preservation:** `qwen38_27b` (`989/989` OK from `R313/A533`, lease `5997a8dbbb`) was preserved verbatim and NOT re-run. `qwen4_35b` resumed under lease `dda8fcd114` (`llm=qwen4-35b-a3b-iq4`), querying only `2` synthetic smoke items + the `1` pending funnel item (`requests_sent = 3`, `items_skipped_resume = 988`, `items_ok = 1`, `items_failed = 0`, `truncated_max_tokens = 0`), appending `507` bytes (`501,002` -> `501,509` bytes) while preserving the exact `501,002`-byte pre-amendment prefix SHA-256 (`eff5f0146a4045ba5f92cea64ec165ac9eef4d9f463672261567aadf302f7dfc`). Total cloud spend: **`$0.00` USD** (invariant I9).
- **Uncertainty intervals:** `2,000`-draw whole-document cluster bootstrap 95% CIs across all `24` docs (`BOOT_SEED = 111100`, linear quantiles `[0.025, 0.975]`, `valid_draws = 2,000` on every metric and delta).
- **Baseline parity lock:** Verified at `max_abs_diff = 0.0` (`<= 1e-12`) across all `56` checked fields against `mv108-r313/results.json` and `mv103-r313/results.json`.
- **Private artifacts (`gitignored`):** `/work/embed-write/output/moves/mv111-r313/` (`8` files: `freeze.json`, `freeze-superseded-a533.json`, `contrastive_qwen38_27b.jsonl`, `verify_summary_qwen38_27b.json`, `contrastive_qwen4_35b.jsonl`, `verify_summary_qwen4_35b_pre_amendment.json`, `verify_summary_qwen4_35b.json`, `results.json`).

## Pre-Registered Verdicts (All 3 Exhaustive Axes, Verbatim)

| Verdict Axis | Verbatim Pre-Registered Verdict | Governing Observed Values | Pre-Registered Rule Triggered |
| --- | --- | --- | --- |
| `mv111_placement_g05_rescue_verdict` | **`no_gain_over_mv108_and_mv103`** | Best primary arm `two_layer_combined_generic_plus_contrastive_oof` achieves `P@R50 = 0.8200`, `R@R50 = 0.5000`, `FF/doc@R50 = 1.1250` (`> 1.0`, `3` false flags above the `<= 1.0` G-05 bar); paired deltas vs `two_layer_mv102_qwen2m_oof` (`Δ PR-AUC = +0.0063 [-0.0145, +0.0283]`, `Δ R@1FF = +0.0203 [-0.0126, +0.0509]`) and `two_layer_mv99_qwen2m_oof` (`Δ PR-AUC = +0.0020 [-0.0297, +0.0367]`, `Δ R@1FF = +0.0325 [-0.0030, +0.0845]`) all have `ci_lo <= 0.0` | No primary arm clears `P@R50 >= 0.70`, `R@R50 >= 0.50`, AND `FF/doc@R50 <= 1.0`; and no primary arm has `delta_pr_auc.ci_lo > 0.0` or `delta_recall_at_1ff.ci_lo > 0.0` vs both `MV-108` and `MV-103` two-layer baselines |
| `mv111_contrastive_vs_generic_prompt_verdict` | **`contrastive_neutral_or_worse_than_generic`** | `contrastive_funnel_2m_qwen - mv108_mv102_funnel_2m_qwen`: `Δ PR-AUC = -0.0389 [-0.0854, +0.0017]`; `two_layer_contrastive_2m_oof - two_layer_mv102_qwen2m_oof`: `Δ PR-AUC = -0.0162 [-0.0510, +0.0177]` (both `ci_lo <= 0.0`) | Neither `contrastive_funnel_2m_qwen` vs `mv108_mv102_funnel_2m_qwen` nor `two_layer_contrastive_2m_oof` vs `two_layer_mv102_qwen2m_oof` has `delta_pr_auc.ci_lo > 0.0` |
| `mv111_target_para_hit_verdict` | **`target_para_hit_below_80pct`** | Detected-positive target-paragraph hit rate: `contrastive_qwen4_35b = 0.7843` (`120/153`, `< 0.80`), `contrastive_qwen38_27b = 0.7416` (`132/178`, `< 0.80`) | Neither `contrastive_qwen4_35b` nor `contrastive_qwen38_27b` binary flags achieves detected-positive target-paragraph hit rate `>= 0.80` |

## All 12 Evaluated Arms (`5` Parity-Locked Baselines + `7` Primary MV-111 Arms)

Population: `5,208` items (`246` positives, `4,962` unperturbed negatives, `24` discovery docs, `5` verbatim folds, `2,000` bootstrap draws, `BOOT_SEED = 111100`).

| Arm | Role | `PR-AUC` (95% CI) | `ROC-AUC` (95% CI) | `P@R50` (95% CI) | `R@R50` (95% CI) | `FF/doc@R50` (95% CI) | `P@1FF` (95% CI) | `R@1FF` (95% CI) | `Realized FF@1FF` (95% CI) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hybrid_mv102_mv97_bge_oof` | Stage-1 fast baseline (`MV-102`) | 0.5240 `[0.4613, 0.5945]` | 0.9232 `[0.8987, 0.9463]` | 0.4979 `[0.4121, 0.6148]` | 0.4919 `[0.4219, 0.5709]` | 5.0833 `[1.8333, 9.2094]` | 0.7033 `[0.6111, 0.8475]` | 0.2602 `[0.2013, 0.3057]` | 1.1250 `[0.2500, 2.3333]` |
| `mv108_mv102_funnel_2m_qwen` | Generic 2-model funnel baseline (`MV-108`) | 0.6419 `[0.5769, 0.7166]` | 0.9333 `[0.9108, 0.9539]` | 0.7702 `[0.7101, 0.8509]` | 0.5041 `[0.4375, 0.5951]` | 1.5417 `[0.5833, 2.7917]` | 0.8088 `[0.7456, 0.8889]` | 0.4472 `[0.3716, 0.5404]` | 1.0833 `[0.3750, 2.0000]` |
| `two_layer_mv102_qwen2m_oof` | Generic two-layer OOF baseline (`MV-108`) | 0.6576 `[0.5963, 0.7321]` | 0.9321 `[0.9087, 0.9547]` | 0.7898 `[0.7362, 0.8791]` | 0.5041 `[0.4500, 0.5725]` | 1.3750 `[0.4167, 2.5833]` | 0.8182 `[0.7537, 0.9194]` | 0.4756 `[0.4195, 0.5435]` | 1.0833 `[0.2500, 2.2094]` |
| `mv103_mv99_funnel_2m_qwen` | Generic 2-model funnel baseline (`MV-103`) | 0.6466 `[0.5826, 0.7226]` | 0.9331 `[0.9127, 0.9532]` | 0.7949 `[0.7447, 0.8596]` | 0.5041 `[0.4372, 0.5812]` | 1.3333 `[0.5417, 2.4167]` | 0.8099 `[0.7538, 0.8903]` | 0.4675 `[0.3860, 0.5579]` | 1.1250 `[0.3740, 2.1260]` |
| `two_layer_mv99_qwen2m_oof` | Generic two-layer OOF baseline (`MV-103`) | 0.6620 `[0.6032, 0.7340]` | 0.9311 `[0.9105, 0.9514]` | 0.7908 `[0.7447, 0.8493]` | 0.4919 `[0.4219, 0.5667]` | 1.3333 `[0.5417, 2.3333]` | 0.8143 `[0.7633, 0.8991]` | 0.4634 `[0.3864, 0.5389]` | 1.0833 `[0.3333, 2.0844]` |
| `contrastive_funnel_qwen4` | Primary contrastive funnel (`qwen4_35b`) | 0.5800 `[0.5024, 0.6651]` | 0.9346 `[0.9126, 0.9552]` | 0.6836 `[0.6136, 0.7409]` | 0.4919 `[0.3974, 0.6069]` | 2.3333 `[1.1250, 3.7500]` | 0.7476 `[0.6428, 0.8313]` | 0.3130 `[0.2293, 0.4108]` | 1.0833 `[0.4583, 1.8750]` |
| `contrastive_funnel_qwen38` | Primary contrastive funnel (`qwen38_27b`) | 0.5683 `[0.4746, 0.6643]` | 0.9325 `[0.9091, 0.9541]` | 0.5913 `[0.4949, 0.6614]` | 0.5000 `[0.4096, 0.6131]` | 3.5417 `[1.9167, 5.3750]` | 0.7573 `[0.6363, 0.8890]` | 0.3171 `[0.2488, 0.4125]` | 1.0417 `[0.2917, 2.0417]` |
| `contrastive_funnel_2m_qwen` | Primary contrastive 2-model funnel | 0.6030 `[0.5159, 0.6956]` | 0.9361 `[0.9141, 0.9564]` | 0.6875 `[0.6140, 0.7516]` | 0.4919 `[0.3828, 0.6073]` | 2.2917 `[1.0417, 3.7917]` | 0.7611 `[0.6299, 0.8625]` | 0.3496 `[0.2727, 0.4524]` | 1.1250 `[0.4583, 2.0000]` |
| `two_layer_contrastive_qwen4_oof` | Primary two-layer OOF (`Stage-1 + qwen4`) | 0.6341 `[0.5571, 0.7173]` | 0.9064 `[0.8805, 0.9412]` | 0.7410 `[0.6596, 0.8261]` | 0.5000 `[0.4238, 0.5805]` | 1.7917 `[0.6667, 3.1667]` | 0.7845 `[0.6860, 0.9143]` | 0.3699 `[0.2951, 0.4445]` | 1.0417 `[0.2083, 2.1667]` |
| `two_layer_contrastive_qwen38_oof` | Primary two-layer OOF (`Stage-1 + qwen38`) | 0.6064 `[0.5315, 0.7034]` | 0.9033 `[0.8778, 0.9382]` | 0.6927 `[0.5978, 0.8029]` | 0.5041 `[0.4369, 0.5752]` | 2.2917 `[0.7917, 4.2500]` | 0.7477 `[0.6444, 0.8909]` | 0.3252 `[0.2517, 0.3810]` | 1.1250 `[0.2083, 2.4167]` |
| `two_layer_contrastive_2m_oof` | Primary two-layer OOF (`Stage-1 + 2m contrastive`) | 0.6414 `[0.5627, 0.7300]` | 0.9058 `[0.8791, 0.9407]` | 0.7412 `[0.6556, 0.8061]` | 0.5122 `[0.4286, 0.5940]` | 1.8333 `[0.7917, 3.0417]` | 0.8000 `[0.6978, 0.9211]` | 0.3740 `[0.3086, 0.4503]` | 0.9583 `[0.2083, 2.0000]` |
| `two_layer_combined_generic_plus_contrastive_oof` | Primary two-layer OOF (`Stage-1 + generic + contrastive`) | 0.6640 `[0.5946, 0.7447]` | 0.9042 `[0.8775, 0.9396]` | 0.8200 `[0.7600, 0.8936]` | 0.5000 `[0.4246, 0.5922]` | 1.1250 `[0.3750, 2.0833]` | 0.8188 `[0.7500, 0.9052]` | 0.4959 `[0.4195, 0.5828]` | 1.1250 `[0.2917, 2.1667]` |

## Paired Bootstrap Deltas (`2,000` Whole-Doc Cluster Draws, `BOOT_SEED = 111100`)

### Vs `MV-108` Two-Layer Baseline (`two_layer_mv102_qwen2m_oof`)

| Primary Arm | `Δ PR-AUC` (95% CI) | `Δ R@1FF` (95% CI) |
| --- | ---: | ---: |
| `contrastive_funnel_qwen4` | -0.0776 `[-0.1250, -0.0369]` | -0.1626 `[-0.2227, -0.0937]` |
| `contrastive_funnel_qwen38` | -0.0893 `[-0.1397, -0.0544]` | -0.1585 `[-0.1957, -0.1176]` |
| `contrastive_funnel_2m_qwen` | -0.0546 `[-0.1061, -0.0131]` | -0.1260 `[-0.1729, -0.0659]` |
| `two_layer_contrastive_qwen4_oof` | -0.0236 `[-0.0588, +0.0065]` | -0.1057 `[-0.1679, -0.0628]` |
| `two_layer_contrastive_qwen38_oof` | -0.0512 `[-0.0967, -0.0111]` | -0.1504 `[-0.2367, -0.0871]` |
| `two_layer_contrastive_2m_oof` | -0.0162 `[-0.0510, +0.0177]` | -0.1016 `[-0.1500, -0.0654]` |
| `two_layer_combined_generic_plus_contrastive_oof` | +0.0063 `[-0.0145, +0.0283]` | +0.0203 `[-0.0126, +0.0509]` |

### Vs `MV-103` Two-Layer Baseline (`two_layer_mv99_qwen2m_oof`)

| Primary Arm | `Δ PR-AUC` (95% CI) | `Δ R@1FF` (95% CI) |
| --- | ---: | ---: |
| `contrastive_funnel_qwen4` | -0.0820 `[-0.1345, -0.0355]` | -0.1504 `[-0.1908, -0.0840]` |
| `contrastive_funnel_qwen38` | -0.0937 `[-0.1491, -0.0499]` | -0.1463 `[-0.1908, -0.0802]` |
| `contrastive_funnel_2m_qwen` | -0.0590 `[-0.1147, -0.0091]` | -0.1138 `[-0.1588, -0.0388]` |
| `two_layer_contrastive_qwen4_oof` | -0.0279 `[-0.0714, +0.0146]` | -0.0935 `[-0.1452, -0.0442]` |
| `two_layer_contrastive_qwen38_oof` | -0.0556 `[-0.1059, -0.0071]` | -0.1382 `[-0.2316, -0.0605]` |
| `two_layer_contrastive_2m_oof` | -0.0206 `[-0.0634, +0.0222]` | -0.0894 `[-0.1333, -0.0419]` |
| `two_layer_combined_generic_plus_contrastive_oof` | +0.0020 `[-0.0297, +0.0367]` | +0.0325 `[-0.0030, +0.0845]` |

### Vs `MV-108` Generic Funnel (`mv108_mv102_funnel_2m_qwen`) and `MV-102` Stage-1 Hybrid (`hybrid_mv102_mv97_bge_oof`)

| Primary Arm | `Δ PR-AUC` vs `MV-108` Funnel (95% CI) | `Δ R@1FF` vs `MV-108` Funnel (95% CI) | `Δ PR-AUC` vs `MV-102` Hybrid (95% CI) | `Δ R@1FF` vs `MV-102` Hybrid (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `contrastive_funnel_qwen4` | -0.0619 `[-0.1047, -0.0215]` | -0.1341 `[-0.1712, -0.0960]` | +0.0560 `[-0.0001, +0.1100]` | +0.0528 `[-0.0400, +0.1807]` |
| `contrastive_funnel_qwen38` | -0.0736 `[-0.1215, -0.0401]` | -0.1301 `[-0.1801, -0.0807]` | +0.0443 `[-0.0133, +0.0956]` | +0.0569 `[-0.0162, +0.1611]` |
| `contrastive_funnel_2m_qwen` | -0.0389 `[-0.0854, +0.0017]` | -0.0976 `[-0.1280, -0.0640]` | +0.0791 `[+0.0156, +0.1365]` | +0.0894 `[-0.0030, +0.2223]` |
| `two_layer_contrastive_qwen4_oof` | -0.0078 `[-0.0424, +0.0251]` | -0.0772 `[-0.1418, -0.0328]` | +0.1101 `[+0.0752, +0.1521]` | +0.1098 `[+0.0528, +0.1828]` |
| `two_layer_contrastive_qwen38_oof` | -0.0355 `[-0.0744, +0.0025]` | -0.1220 `[-0.2289, -0.0449]` | +0.0824 `[+0.0559, +0.1203]` | +0.0650 `[+0.0288, +0.0992]` |
| `two_layer_contrastive_2m_oof` | -0.0005 `[-0.0324, +0.0344]` | -0.0732 `[-0.1250, -0.0341]` | +0.1174 `[+0.0823, +0.1620]` | +0.1138 `[+0.0550, +0.1973]` |
| `two_layer_combined_generic_plus_contrastive_oof` | +0.0221 `[+0.0021, +0.0465]` | +0.0488 `[+0.0185, +0.0809]` | +0.1400 `[+0.1051, +0.1838]` | +0.2358 `[+0.1587, +0.3271]` |

## Binary `misplaced_flag` Operating Points & Target-Paragraph Hit Rates

| Verifier Arm | Flagged (`TP / FP`) | Precision (95% CI) | Recall (95% CI) | `FF/doc` (95% CI) | Target-Para Hit (Detected Positives) | Target-Para Hit (All `207` Funnel Positives) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mv108_generic_qwen4_35b` | `174` (`121 / 53`) | 0.6954 `[0.6373, 0.7529]` | 0.4919 `[0.4231, 0.5776]` | 2.2083 `[1.0000, 3.7083]` | `97 / 121` (`0.8017`) | `97 / 207` (`0.4686`) |
| `mv108_generic_qwen38_27b` | `206` (`133 / 73`) | 0.6456 `[0.5728, 0.7449]` | 0.5407 `[0.4800, 0.6313]` | 3.0417 `[1.2490, 5.2083]` | `109 / 133` (`0.8195`) | `109 / 207` (`0.5266`) |
| `contrastive_qwen4_35b` | `264` (`153 / 111`) | 0.5795 `[0.5338, 0.6291]` | 0.6220 `[0.5330, 0.7105]` | 4.6250 `[2.0406, 7.4167]` | `120 / 153` (`0.7843`) | `147 / 207` (`0.7101`) |
| `contrastive_qwen38_27b` | `395` (`178 / 217`) | 0.4506 `[0.3958, 0.4968]` | 0.7236 `[0.6447, 0.7884]` | 9.0417 `[4.1250, 14.8333]` | `132 / 178` (`0.7416`) | `139 / 207` (`0.6715`) |

## Diagnostic Summary

- **Standalone contrastive prompting over-flags relative to `MV-108`'s generic verifier:** Requiring both fit-margin and counterfactual-removal ratings increased raw binary recall (`0.6220` for `qwen4_35b`, `0.7236` for `qwen38_27b` vs `0.4919` / `0.5407` generic) and lifted unconditional target-paragraph localization across all `207` funnel positives (`0.7101` / `0.6715` vs `0.4686` / `0.5266`), but at the cost of substantially more unperturbed false flags (`4.6250` and `9.0417 FF/doc` vs `2.2083` and `3.0417 FF/doc`). Consequently, `contrastive_funnel_2m_qwen` trails `mv108_mv102_funnel_2m_qwen` by `Δ PR-AUC = -0.0389 [-0.0854, +0.0017]` (`Δ R@1FF = -0.0976 [-0.1280, -0.0640]`), yielding `contrastive_neutral_or_worse_than_generic`.
- **Detected-positive target-paragraph hit rate stays just below `80%`:** Because the contrastive prompt flags more borderline positives (`153` and `178` detected positives vs `121` and `133` generic), its conditional target-paragraph hit rate among detected positives is `0.7843` (`120/153`) for `qwen4_35b` and `0.7416` (`132/178`) for `qwen38_27b`, yielding `target_para_hit_below_80pct`.
- **Combining generic + contrastive Stage-2 signals approaches the `G-05` bar without crossing it:** `two_layer_combined_generic_plus_contrastive_oof` achieves the strongest operating point across all `12` arms (`PR-AUC = 0.6640 [0.5946, 0.7447]`, `P@R50 = 0.8200 [0.7600, 0.8936]`, `R@R50 = 0.5000`, `FF/doc@R50 = 1.1250 [0.3750, 2.0833]` — `27` false flags vs `24` needed for `<= 1.0 FF/doc` — and `R@1FF = 0.4959 [0.4195, 0.5828]`). It significantly beats `mv108_mv102_funnel_2m_qwen` (`Δ PR-AUC = +0.0221 [+0.0021, +0.0465]`, `Δ R@1FF = +0.0488 [+0.0185, +0.0809]`) and `hybrid_mv102_mv97_bge_oof` (`Δ PR-AUC = +0.1400 [+0.1051, +0.1838]`), but its paired gains over `two_layer_mv102_qwen2m_oof` (`Δ PR-AUC = +0.0063 [-0.0145, +0.0283]`) and `two_layer_mv99_qwen2m_oof` (`Δ PR-AUC = +0.0020 [-0.0297, +0.0367]`) straddle `0.0`, yielding `no_gain_over_mv108_and_mv103`.

## Verification Telemetry, Parity & Convergence Checks

| Check | Observed Value | Status |
| --- | --- | --- |
| Premise `verify-freeze` (pre-resume) | `ok = true`, `freeze_sha256 = 7a1f027b...`, `record_sha256 = 6534d659...`, `9` upstream + `4` intact + `501,002`-byte prefix verified | Pass |
| `qwen38_27b` verification (`R313/A533`, preserved intact) | `989/989` OK, `0` failed, `0` truncated, `0` HTTP errors, `0` parse repairs, `0` schema fallbacks, `smoke_ok = true` (`max_tokens = 8192`, lease `5997a8dbbb`) | Pass |
| `qwen4_35b` pre-amendment pass (`R313/A533`, archived) | `988/989` OK, `1` failed (`schema_validation_failed`), `0` truncated, `0` HTTP errors, `smoke_ok = true` (`max_tokens = 16384`, lease `1df6dbdf95`) | Archived |
| `qwen4_35b` Amendment 1 resume (`R313/A542`) | `queried_this_run = 1`, `items_skipped_resume = 988`, `items_ok = 1`, `items_failed = 0`, `requests_sent = 3` (`2` smoke + `1` pending), `0` truncated, `0` HTTP errors, `0` parse repairs, `0` schema fallbacks, `smoke_ok = true` (`max_tokens = 16384`, lease `dda8fcd114`); combined `989/989` OK | Pass |
| `qwen4_35b` D-089 conditional unload (`R313/A542`) | Lease `e241613053` (`llm=qwen4-35b-a3b-iq4`, exit `0`): `already unloaded: qwen4-35b-a3b-iq4` | Pass |
| `contrastive_qwen4_35b.jsonl` prefix lock | `501,002`-byte prefix SHA-256 `eff5f0146a4045ba5f92cea64ec165ac9eef4d9f463672261567aadf302f7dfc` intact; final length `501,509` bytes (`+507` bytes = `1` appended OK line) | Pass |
| `MV-108` & `MV-103` parity lock (`atol = 1e-12`) | `ok = true`, `checked_fields = 56`, `max_abs_diff = 0.0` | Pass |
| `two_layer_contrastive_qwen4_oof` L2-logistic convergence (`gtol = 1e-12`) | `converged = true` on `5/5` folds, `max_grad_norm = 5.276e-13` | Pass |
| `two_layer_contrastive_qwen38_oof` L2-logistic convergence (`gtol = 1e-12`) | `converged = true` on `5/5` folds, `max_grad_norm = 5.969e-13` | Pass |
| `two_layer_contrastive_2m_oof` L2-logistic convergence (`gtol = 1e-12`) | `converged = true` on `5/5` folds, `max_grad_norm = 6.040e-13` | Pass |
| `two_layer_combined_generic_plus_contrastive_oof` L2-logistic convergence (`gtol = 1e-12`) | `converged = true` on `5/5` folds, `max_grad_norm = 6.342e-13` | Pass |
| Bootstrap validity | `valid_draws = 2,000 / 2,000` across `24` docs on every metric and delta | Pass |

## Compute Leases (D-069, D-081, D-089)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| Premise `verify-freeze` (`R313/A542`) | `34c8bbb896` | `cpu:2` | 2 | 0 | `ok = true`, amended freeze + `9` upstream + `4` intact + `501,002`-byte prefix verified |
| `verify --model-arm qwen4_35b` Amendment 1 resume (`R313/A542`) | `dda8fcd114` | `llm=qwen4-35b-a3b-iq4` | 2 | 0 | `ok = true`, `queried_this_run = 1`, `items_ok = 1`, `items_failed = 0`, `items_skipped_resume = 988`, `$0.00` USD |
| D-089 conditional unload `qwen4_35b` (`R313/A542`) | `e241613053` | `llm=qwen4-35b-a3b-iq4` | — | 0 | `already unloaded: qwen4-35b-a3b-iq4` |
| Offline `evaluate` (`R313/A542`) | `2e400c28ed` | `cpu:2` | 2 | 0 | `ok = true`, `parity_check`: `56` fields `max_abs_diff = 0.0`, all `3` verdicts emitted (`18 s`) |
| Historical `qwen38_27b` verify (`R313/A533`, preserved intact) | `5997a8dbbb` | `llm=qwen3.8-27b-hq` | 2 | 0 | `989/989` OK, `0` failed, `0` truncated (NOT re-run in `A542`) |
| Historical `qwen4_35b` pre-amendment verify (`R313/A533`, preserved prefix) | `1df6dbdf95` | `llm=qwen4-35b-a3b-iq4` | 2 | 0 | `988/989` OK, `1` failed; `501,002`-byte prefix preserved verbatim |

## Artifact Hashes (`sha256`, Raw Bytes)

### Private Output Folder (`/work/embed-write/output/moves/mv111-r313/`)

| File | Bytes | `sha256` |
| --- | ---: | --- |
| `freeze.json` | `19,626` | `7a1f027b1b2d7dca500296f9906a189adb0e04b6f51b7b10e61710d6882c8d6b` |
| `freeze-superseded-a533.json` | `18,115` | `66c5cdb2642948205cbae7c3d2542ef2cd4f08490b60496c13df113395ff0dee` |
| `contrastive_qwen38_27b.jsonl` | `498,829` | `077e5d8f1999a9301ac2a4224856d13d18de4111ce5815b953969b251237edb0` |
| `verify_summary_qwen38_27b.json` | `448` | `7580fd18d1384bf8376b63de03885d64f94e26b208d0c3bc8b2870b95a7cfd11` |
| `contrastive_qwen4_35b.jsonl` (pre-resume `501,002`-byte prefix) | `501,002` | `eff5f0146a4045ba5f92cea64ec165ac9eef4d9f463672261567aadf302f7dfc` |
| `contrastive_qwen4_35b.jsonl` (final, `989/989` OK) | `501,509` | `2741371fb674b99396ceacfdcd248f394b64e415de340c4963cffc6e68ae01ed` |
| `verify_summary_qwen4_35b_pre_amendment.json` | `451` | `0ce6b4f2684e2caa5b7507b210b7b32b808d7fcb62ed445e1c4175f89327c840` |
| `verify_summary_qwen4_35b.json` | `447` | `26d330aca2bc04b52ca03739857fbe4db5da0bf0eab2f0b10cbf3c347cce2ffa` |
| `results.json` | `74,577` | `829d0632667813e5abc7879c70ef64fa885fc3b75a83a73820d1065c205a1230` |

### Tracked Step-1 / Amendment-1 Files (Unmodified)

| File | `sha256` |
| --- | --- |
| `experiments/d112_g05_contrastive_placement_verifier.py` | `31ec2e20b8490c219d33c0adfdf9051268b9179497c5de203b912709bc0d8ce4` |
| `experiments/preregistration/d112_g05_contrastive_placement_verifier.json` | `6534d659fcb0020f4f61d8843a1840d3b0fbef8bab753f5c353f7539fcbb038f` |
| `tests/test_d112_g05_contrastive_placement_verifier.py` | `4d095783d1a98755e9f577ac2898d1c1e9252bc9b7bb34489d5f8898045557b2` |
| `docs/discovery/d112-g05-contrastive-placement-verifier-r313.md` | `dfd21fb7bb0160d9438ab7c4cf016e2fce5ac52d89fb865edd8208d994d6da9b` |
