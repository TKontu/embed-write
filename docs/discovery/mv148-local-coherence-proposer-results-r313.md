# MV-148 step 2: Stage-1 fast-layer local-neighbor coherence + paragraph-centroid cross-paragraph misplacement flagging and two-layer proposer ceiling results on Discovery CV and Public OOD-01

> **Disclaimer (D-034, D-023, D-039, D-050, D-069, D-081, D-102, D-161, D-176, D-177, D-178, D-179, D-180, D-181, D-182):** strictly **LLM-built and provisional**, pure CPU only, `$0.00` USD, zero GPU/LLM/network calls, zero neural retraining. Both discovery (`MV-134` `table-discovery.jsonl`) and public OOD-01 (`MV-134` `table-public.jsonl`) reference roles are two local language models agreeing, student 9-head role+mark predictions come from `MV-135` OOF (discovery) and the `MV-141`-cleared `MV-135` production serve bundle (public OOD-01), `BGE-M3` embeddings come from `MV-92` (`bge_m3_indep`) and `public-ood-rd04` (`ood_bge_vectors.npz`), and Public OOD-01 perturbed sections and deterministic insertion slots come verbatim from `output/moves/mv146-r313/freeze.json` (100% like-for-like with `MV-147`). **No person judged a sentence**, this is **not a `G-05` pass**, it is **unwired by design**, and it changes no flag, gate, or default. Locked private `test_half` (`29` documents) and `MV-33` (`7` documents) were never opened: only their document IDs were compared (`0` overlap). Zero corpus document IDs or corpus text appear in this record. **Unaudited** until the independent D-023 clean-room audit completes.

- **Row, rulings, and lane:** `MV-148` (`docs/todo-09-corpus.md`), `D-182` (`docs/decisions.md`), under `D-034`, `D-023`, `D-039`, `D-050`, `D-069`, `D-081`, `D-102`, `D-161`, `D-176`, `D-177`, `D-178`, `D-179`, `D-180`, `D-181`; lane `R313/A687`, pinned base `2c322fc24aa6bc6172ac60ec7e26ca6343a08cd1`, executed on 2026-12-22 (UTC).
- **Frozen preregistration (Step 1, unchanged):** `docs/discovery/mv148-local-coherence-proposer-r313.md` (`PR #1763`, merge `3e45d849`), frozen module `experiments/d182_mv148_local_coherence_proposer.py` (SHA-256 `772c446502aa4c5819ec7dd55d7dd0840c55a76827cac411912687a84e6c63e2`; zero code, test, or freeze mutations).
- **Population and isolation (verified by `verify-freeze` and `verify-freeze --allow-step2`, both `ok: true`):**
  - Discovery CV (`discovery_cv`): `24` private discovery documents, `327` total sections (`6,037` evaluated sentences; `100.0%` `BGE-M3` alignment), `191` `MV-142` Part B teacher-agreed eligible multi-paragraph sections, `897` eligible paragraphs, `3,157` eligible sentences (`191` planted positives + `2,966` unperturbed negatives).
  - Public OOD-01 (`public_ood`): `40` public OOD-01 documents, `259` total sections (`3,360` evaluated sentences; `100.0%` `BGE-M3` alignment), `181` exact `MV-146` perturbed multi-paragraph sections (`start = 28`, `middle = 128`, `end = 25`), `506` eligible paragraphs, `1,657` eligible sentences (`181` planted positives + `1,476` unperturbed negatives).
  - Isolation: `discovery_public_overlap = 0`, `test_half_docs_checked = 29` (`test_half_overlap = 0`), `mv33_docs_checked = 7` (`mv33_overlap = 0`).
- **Bootstrap, grid, features, and seeds:** `2,000` whole-document cluster bootstrap draws (linear 2.5%–97.5% quantiles), `c_grid = [0.1, 1.0, 10.0]`, `10` total features (`5` `MV-145` baseline + `5` local-neighbor coherence), deterministic seeds `148100`–`148102` (Discovery CV) and `148200`–`148202` (Public OOD-01); `2,000 / 2,000` valid draws on every metric.
- **Compute, leases, and thread caps (`D-069`, `D-081`, `D-089`):** pure CPU (`$0.00` USD, `cloud_spend_usd = 0.0`), `LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none`, thread caps `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`, no GPU or llama-swap model loaded (`D-089` unload N/A):
  - `verify-freeze` (pre-run): lease `4af3f80ffd` (`cpu:2`, `-e 5m`, wall time `7 s`, `ok: true`, `files: ['freeze.json']`).
  - `run` (Step 2 evaluation): lease `0798fe7b12` (`cpu:2`, `-e 15m`, wall time `16 s`, exit `0`).
  - `verify-freeze --allow-step2` (post-run): lease `7bf0f4feb3` (`cpu:2`, `-e 5m`, wall time `4 s`, `ok: true`, `files: ['freeze.json', 'results.json']`).

## 1. Frozen verdicts and deterministic threshold checks (D-182 verbatim)

- **`local_coherence_over_mv145_verdict`:** **`partial_local_coherence_gain`**
- **`proposer_operational_bar_verdict`:** **`proposer_still_insufficient`**
- **No flag, gate, or default changes under any verdict.**

Evaluated deterministically in strict priority order by `evaluate_verdicts` from unrounded figures in `/work/embed-write/output/moves/mv148-r313/results.json`:

| Axis | Check | Frozen rule | Observed (4 dec) | Observed (unrounded) | Status |
| --- | --- | --- | ---: | ---: | --- |
| `local_coherence_over_mv145_verdict` | Discovery CV `Δ_pr_auc` CI lo / hi | P1: lo `> 0.0` (all 3); P2: `>= 1` of 3 lo `> 0.0`; P3: any hi `< 0.0` | `+0.0353` / `+0.1180` | `0.03534423018858757` / `0.1180391657921656` | Pass P1/P2 (`lo > 0.0`, `hi >= 0.0`) |
| `local_coherence_over_mv145_verdict` | Public OOD-01 `Δ_pr_auc` CI lo / hi | P1: lo `> 0.0` (all 3); P2: `>= 1` of 3 lo `> 0.0`; P3: any hi `< 0.0` | `-0.0583` / `+0.0340` | `-0.05832173639559539` / `0.034015360136163186` | Fail P1 (`lo <= 0.0`); no harm (`hi >= 0.0`) |
| `local_coherence_over_mv145_verdict` | Public OOD-01 `Δ_top2_recall_ceiling` CI lo / hi | P1: lo `> 0.0` (all 3); P2: `>= 1` of 3 lo `> 0.0`; P3: any hi `< 0.0` | `-0.0351` / `+0.0578` | `-0.03509287925696594` / `0.057805749923942794` | Fail P1 (`lo <= 0.0`); no harm (`hi >= 0.0`) |
| `local_coherence_over_mv145_verdict` | Discovery CV `Δ_funnel_recall_at_20pct` CI lo / hi | No-harm check: `hi >= 0.0` (all 5 primary) | `-0.0560` / `+0.0481` | `-0.055960551675802675` / `0.04814926372155332` | No harm (`hi >= 0.0`) |
| `local_coherence_over_mv145_verdict` | Public OOD-01 `Δ_funnel_recall_at_20pct` CI lo / hi | No-harm check: `hi >= 0.0` (all 5 primary) | `-0.0568` / `+0.0469` | `-0.05683470653189523` / `0.04687959558823527` | No harm (`hi >= 0.0`) -> **`partial_local_coherence_gain`** |
| `proposer_operational_bar_verdict` | Discovery CV `fast_local_coherence_logistic` OOF `P@R50` / `R@R50` / `FF/doc@R50` | P1: `P >= 0.70`, `R >= 0.50`, `FF/doc <= 1.0` | `0.2103` / `0.4503` / `13.4583` | `0.21026894865525672` / `0.450261780104712` / `13.458333333333334` | Fail P1 |
| `proposer_operational_bar_verdict` | Public OOD-01 `fast_local_coherence_logistic` OOF `P@R50` / `R@R50` / `FF/doc@R50` | P1: `P >= 0.70`, `R >= 0.50`, `FF/doc <= 1.0` | `0.3463` / `0.3923` / `3.3500` | `0.3463414634146341` / `0.39226519337016574` / `3.35` | Fail P1 |
| `proposer_operational_bar_verdict` | Public OOD-01 `fast_local_coherence_logistic` `top2_recall_ceiling` CI lo / est | P2: CI lo `>= 0.70` (OR both `funnel_recall_at_20pct` CI lo `>= 0.70`) | `0.4521` / `0.5359` | `0.452123903113355` / `0.5359116022099447` | Fail P2 (`ci_lo < 0.70`) |
| `proposer_operational_bar_verdict` | Discovery CV `fast_local_coherence_logistic` `funnel_recall_at_20pct` CI lo / est | P2: both splits `funnel_recall_at_20pct` CI lo `>= 0.70` | `0.5126` / `0.5707` | `0.5126050420168067` / `0.5706806282722513` | Fail P2 (`ci_lo < 0.70`) |
| `proposer_operational_bar_verdict` | Public OOD-01 `fast_local_coherence_logistic` `funnel_recall_at_20pct` CI lo / est | P2: both splits `funnel_recall_at_20pct` CI lo `>= 0.70` | `0.4400` / `0.5138` | `0.43999397590361444` / `0.5138121546961326` | Fail P2 (`ci_lo < 0.70`) -> **`proposer_still_insufficient`** |

**Key reading of the frozen verdicts:**

- **Partial local-coherence gain over `MV-145` (`partial_local_coherence_gain`):** Adding the `5` local-neighbor coherence features produces a clear paired `PR-AUC` gain on Discovery CV (`Δ_pr_auc = +0.0767 [+0.0353, +0.1180]`, `0.2072 -> 0.2839`), with no statistically significant harm on any of the `5` primary paired deltas across either split. However, the gain does **not** transfer to Public OOD-01: Public OOD-01 `Δ_pr_auc = -0.0119 [-0.0583, +0.0340]` (`0.3228 -> 0.3109`), `Δ_funnel_recall_at_20pct = -0.0110 [-0.0568, +0.0469]`, and primary `Δ_top2_recall_ceiling = +0.0110 [-0.0351, +0.0578]` (`95/181 = 52.49%` -> `97/181 = 53.59%`).
- **Operational bar still insufficient (`proposer_still_insufficient`):** `fast_local_coherence_logistic` remains far from the standalone `G-05` bar on both splits (Discovery CV `P@R50 = 0.2103`, `FF/doc@R50 = 13.4583`; Public OOD-01 `P@R50 = 0.3463`, `FF/doc@R50 = 3.3500`), and falls well short of the two-layer proposer readiness bar (`top2_recall_ceiling = 0.5359`, CI lo `0.4521 < 0.70`; `funnel_recall_at_20pct` CI lo `0.5126` on Discovery CV and `0.4400` on Public OOD-01). Descriptively, `top3_recall_ceiling` reaches `0.6906` (`125/181`) and `top4_recall_ceiling` reaches `0.8122` (`147/181`) on Public OOD-01.

## 2. Discovery 5-fold CV (`discovery_cv`)

Eligible multi-paragraph population: `docs = 24`, `eligible_sections = 191`, `eligible_paragraphs = 897`, `eligible_sentences = 3,157`, `n_positives = 191`, `n_negatives = 2,966`.

### Operational G-05 metrics (`discovery_cv`)

| Arm | Role | Metric | Tier | Estimate (4 dec) | 95% CI (4 dec) | Unrounded estimate | Unrounded CI lo | Unrounded CI hi | Docs | Draws |
| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `mv145_fast_oof_logistic` | Primary baseline (5 MV-145 features) | `PR-AUC` | Primary | `0.2072` | `[0.1438, 0.2628]` | `0.20718321754251012` | `0.14377785960827075` | `0.2627669786555349` | `24` | `2000` |
| `mv145_fast_oof_logistic` | Primary baseline (5 MV-145 features) | `ROC-AUC` | Secondary | `0.7453` | `[0.7029, 0.7860]` | `0.7453460334047654` | `0.7028831485731273` | `0.7859745256033982` | `24` | `2000` |
| `mv145_fast_oof_logistic` | Primary baseline (5 MV-145 features) | `funnel_recall_at_20pct` | Primary | `0.5675` | `[0.4937, 0.6667]` | `0.5675392670157072` | `0.49374599358974364` | `0.6666666666666666` | `24` | `2000` |
| `mv145_fast_oof_logistic` | Primary baseline (5 MV-145 features) | `funnel_recall_at_15pct` | Descriptive | `0.4764` | `[0.4059, 0.5678]` | `0.47643979057591623` | `0.40590138510080753` | `0.5677589134125636` | `24` | `2000` |
| `mv145_fast_oof_logistic` | Primary baseline (5 MV-145 features) | `P@R50` | OOF-calibrated | `0.1853` | `[0.1246, 0.2225]` | `0.18533604887983707` | `0.12457199109741483` | `0.2224752345301408` | `24` | `2000` |
| `mv145_fast_oof_logistic` | Primary baseline (5 MV-145 features) | `R@R50` | OOF-calibrated | `0.4764` | `[0.3813, 0.5592]` | `0.47643979057591623` | `0.38131277463904584` | `0.5592162771439088` | `24` | `2000` |
| `mv145_fast_oof_logistic` | Primary baseline (5 MV-145 features) | `FF/doc@R50` | OOF-calibrated | `16.6667` | `[9.3740, 25.7500]` | `16.666666666666668` | `9.373958333333334` | `25.75` | `24` | `2000` |
| `mv145_fast_oof_logistic` | Primary baseline (5 MV-145 features) | `P@1FF` | OOF-calibrated | `0.3947` | `[0.2368, 0.4872]` | `0.39473684210526316` | `0.23680340557275542` | `0.48717948717948717` | `24` | `2000` |
| `mv145_fast_oof_logistic` | Primary baseline (5 MV-145 features) | `R@1FF` | OOF-calibrated | `0.0785` | `[0.0393, 0.1235]` | `0.07853403141361257` | `0.039296430923861335` | `0.12346560846560842` | `24` | `2000` |
| `mv145_fast_oof_logistic` | Primary baseline (5 MV-145 features) | `FF/doc@1FF` | OOF-calibrated | `0.9583` | `[0.5000, 1.5427]` | `0.9583333333333334` | `0.5` | `1.5427083333333278` | `24` | `2000` |
| `fast_local_coherence_logistic` | Primary candidate (10 features) | `PR-AUC` | Primary | `0.2839` | `[0.2120, 0.3478]` | `0.2839186971254273` | `0.2119916734844765` | `0.34783185207359596` | `24` | `2000` |
| `fast_local_coherence_logistic` | Primary candidate (10 features) | `ROC-AUC` | Secondary | `0.7623` | `[0.7264, 0.8029]` | `0.762348501163271` | `0.7264464222075617` | `0.802916759013073` | `24` | `2000` |
| `fast_local_coherence_logistic` | Primary candidate (10 features) | `funnel_recall_at_20pct` | Primary | `0.5707` | `[0.5126, 0.6574]` | `0.5706806282722513` | `0.5126050420168067` | `0.6574101307189543` | `24` | `2000` |
| `fast_local_coherence_logistic` | Primary candidate (10 features) | `funnel_recall_at_15pct` | Descriptive | `0.4869` | `[0.4300, 0.5504]` | `0.4869109947643979` | `0.4299938016528926` | `0.5503893748666524` | `24` | `2000` |
| `fast_local_coherence_logistic` | Primary candidate (10 features) | `P@R50` | OOF-calibrated | `0.2103` | `[0.1477, 0.2527]` | `0.21026894865525672` | `0.14772412780945993` | `0.2527219623222032` | `24` | `2000` |
| `fast_local_coherence_logistic` | Primary candidate (10 features) | `R@R50` | OOF-calibrated | `0.4503` | `[0.3648, 0.5243]` | `0.450261780104712` | `0.36477639945793805` | `0.5243076727642276` | `24` | `2000` |
| `fast_local_coherence_logistic` | Primary candidate (10 features) | `FF/doc@R50` | OOF-calibrated | `13.4583` | `[6.8750, 21.7917]` | `13.458333333333334` | `6.875` | `21.791666666666668` | `24` | `2000` |
| `fast_local_coherence_logistic` | Primary candidate (10 features) | `P@1FF` | OOF-calibrated | `0.5082` | `[0.3793, 0.6316]` | `0.5081967213114754` | `0.379287045666356` | `0.6316058002148226` | `24` | `2000` |
| `fast_local_coherence_logistic` | Primary candidate (10 features) | `R@1FF` | OOF-calibrated | `0.1623` | `[0.1074, 0.2095]` | `0.16230366492146597` | `0.10743063754427391` | `0.20952764976958524` | `24` | `2000` |
| `fast_local_coherence_logistic` | Primary candidate (10 features) | `FF/doc@1FF` | OOF-calibrated | `1.2500` | `[0.4583, 2.2917]` | `1.25` | `0.4583333333333333` | `2.2916666666666665` | `24` | `2000` |
| `local_coherence_only_logistic` | Descriptive ablation (5 local features) | `PR-AUC` | Primary | `0.2102` | `[0.1596, 0.2674]` | `0.21021729408497508` | `0.1596163892029159` | `0.26736051280174455` | `24` | `2000` |
| `local_coherence_only_logistic` | Descriptive ablation (5 local features) | `ROC-AUC` | Secondary | `0.7349` | `[0.6957, 0.7836]` | `0.7349401418519839` | `0.6957160344928907` | `0.7836338584000382` | `24` | `2000` |
| `local_coherence_only_logistic` | Descriptive ablation (5 local features) | `funnel_recall_at_20pct` | Primary | `0.5183` | `[0.4384, 0.6040]` | `0.518324607329843` | `0.43835231645374784` | `0.6039603960396039` | `24` | `2000` |
| `local_coherence_only_logistic` | Descriptive ablation (5 local features) | `funnel_recall_at_15pct` | Descriptive | `0.4503` | `[0.3808, 0.5270]` | `0.450261780104712` | `0.38079641458891395` | `0.5270381645381644` | `24` | `2000` |
| `local_coherence_only_logistic` | Descriptive ablation (5 local features) | `P@R50` | OOF-calibrated | `0.1815` | `[0.1266, 0.2207]` | `0.1814516129032258` | `0.1265794862248697` | `0.2206735743048592` | `24` | `2000` |
| `local_coherence_only_logistic` | Descriptive ablation (5 local features) | `R@R50` | OOF-calibrated | `0.4712` | `[0.3684, 0.5674]` | `0.4712041884816754` | `0.3684210526315789` | `0.5674238854657485` | `24` | `2000` |
| `local_coherence_only_logistic` | Descriptive ablation (5 local features) | `FF/doc@R50` | OOF-calibrated | `16.9167` | `[8.6667, 26.8333]` | `16.916666666666668` | `8.666666666666666` | `26.833333333333332` | `24` | `2000` |
| `local_coherence_only_logistic` | Descriptive ablation (5 local features) | `P@1FF` | OOF-calibrated | `0.3878` | `[0.2381, 0.5095]` | `0.3877551020408163` | `0.23809523809523808` | `0.5094532152483634` | `24` | `2000` |
| `local_coherence_only_logistic` | Descriptive ablation (5 local features) | `R@1FF` | OOF-calibrated | `0.0995` | `[0.0588, 0.1319]` | `0.09947643979057591` | `0.05881398013750955` | `0.13187175860443184` | `24` | `2000` |
| `local_coherence_only_logistic` | Descriptive ablation (5 local features) | `FF/doc@1FF` | OOF-calibrated | `1.2500` | `[0.5833, 2.0833]` | `1.25` | `0.5833333333333334` | `2.0833333333333335` | `24` | `2000` |

### Sample counts and oracle descriptive upper bounds (`discovery_cv`)

| Arm | Pos | Neg | `TP@R50` | `FP@R50` | `TP@1FF` | `FP@1FF` | `P@R50_oracle` | `R@R50_oracle` | `FF/doc@R50_oracle` | `P@1FF_oracle` | `R@1FF_oracle` | `FF/doc@1FF_oracle` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mv145_fast_oof_logistic` | `191` | `2966` | `91` | `400` | `15` | `23` | `0.18426103646833014` | `0.5026178010471204` | `17.708333333333332` | `0.35135135135135137` | `0.06806282722513089` | `1.0` |
| `fast_local_coherence_logistic` | `191` | `2966` | `86` | `323` | `31` | `30` | `0.1927710843373494` | `0.5026178010471204` | `16.75` | `0.5636363636363636` | `0.16230366492146597` | `1.0` |
| `local_coherence_only_logistic` | `191` | `2966` | `90` | `406` | `19` | `30` | `0.1711229946524064` | `0.5026178010471204` | `19.375` | `0.38461538461538464` | `0.07853403141361257` | `1.0` |

### Two-layer proposer recall ceilings (`discovery_cv`, descriptive, 191 perturbed sections)

| Arm | Metric | Hits / Sections | Estimate (4 dec) | 95% CI (4 dec) | Unrounded estimate | Unrounded CI lo | Unrounded CI hi | Docs | Draws |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `mv145_fast_oof_logistic` | `top1_recall_ceiling` | `62 / 191` | `0.3246` | `[0.2314, 0.3861]` | `0.32460732984293195` | `0.23136983471074382` | `0.38607751597944606` | `24` | `2000` |
| `mv145_fast_oof_logistic` | `top2_recall_ceiling` | `102 / 191` | `0.5340` | `[0.4737, 0.5938]` | `0.5340314136125655` | `0.4736772116461366` | `0.5937547348484848` | `24` | `2000` |
| `mv145_fast_oof_logistic` | `top3_recall_ceiling` | `119 / 191` | `0.6230` | `[0.5591, 0.6782]` | `0.6230366492146597` | `0.5591318785578747` | `0.6781711822660097` | `24` | `2000` |
| `mv145_fast_oof_logistic` | `top4_recall_ceiling` | `136 / 191` | `0.7120` | `[0.6250, 0.7647]` | `0.7120418848167539` | `0.625` | `0.7647170231729055` | `24` | `2000` |
| `fast_local_coherence_logistic` | `top1_recall_ceiling` | `72 / 191` | `0.3770` | `[0.2844, 0.4545]` | `0.3769633507853403` | `0.2844014211189063` | `0.45454545454545453` | `24` | `2000` |
| `fast_local_coherence_logistic` | `top2_recall_ceiling` | `102 / 191` | `0.5340` | `[0.4684, 0.5714]` | `0.5340314136125655` | `0.46835443037974683` | `0.5714285714285714` | `24` | `2000` |
| `fast_local_coherence_logistic` | `top3_recall_ceiling` | `122 / 191` | `0.6387` | `[0.5556, 0.7031]` | `0.6387434554973822` | `0.5555555555555556` | `0.703125` | `24` | `2000` |
| `fast_local_coherence_logistic` | `top4_recall_ceiling` | `135 / 191` | `0.7068` | `[0.6094, 0.7731]` | `0.7068062827225131` | `0.609375` | `0.7731333644568937` | `24` | `2000` |
| `local_coherence_only_logistic` | `top1_recall_ceiling` | `68 / 191` | `0.3560` | `[0.2705, 0.4393]` | `0.35602094240837695` | `0.2704862649534781` | `0.4393063583815029` | `24` | `2000` |
| `local_coherence_only_logistic` | `top2_recall_ceiling` | `100 / 191` | `0.5236` | `[0.4426, 0.5795]` | `0.5235602094240838` | `0.4426193239518352` | `0.5794970414201184` | `24` | `2000` |
| `local_coherence_only_logistic` | `top3_recall_ceiling` | `120 / 191` | `0.6283` | `[0.5288, 0.6780]` | `0.6282722513089005` | `0.5288363821138211` | `0.6780307649667405` | `24` | `2000` |
| `local_coherence_only_logistic` | `top4_recall_ceiling` | `136 / 191` | `0.7120` | `[0.6087, 0.7800]` | `0.7120418848167539` | `0.6086899010812055` | `0.7800043103448275` | `24` | `2000` |

### Paired whole-document cluster bootstrap deltas (`discovery_cv`)

| Contrast | Metric | Tier | Delta (4 dec) | 95% CI (4 dec) | Unrounded delta | Unrounded CI lo | Unrounded CI hi | Docs | Draws |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `fast_local_coherence_logistic - mv145_fast_oof_logistic` | `Δ_pr_auc` | Primary | `+0.0767` | `[+0.0353, +0.1180]` | `0.07673547958291715` | `0.03534423018858757` | `0.1180391657921656` | `24` | `2000` |
| `fast_local_coherence_logistic - mv145_fast_oof_logistic` | `Δ_roc_auc` | Secondary | `+0.0170` | `[-0.0050, +0.0367]` | `0.01700246775850567` | `-0.004959490372488209` | `0.0366893202829635` | `24` | `2000` |
| `fast_local_coherence_logistic - mv145_fast_oof_logistic` | `Δ_funnel_recall_at_20pct` | Primary | `+0.0031` | `[-0.0560, +0.0481]` | `0.003141361256544073` | `-0.055960551675802675` | `0.04814926372155332` | `24` | `2000` |
| `fast_local_coherence_logistic - mv145_fast_oof_logistic` | `Δ_funnel_recall_at_15pct` | Descriptive | `+0.0105` | `[-0.0674, +0.0604]` | `0.010471204188481686` | `-0.06742115833469038` | `0.0604036064606534` | `24` | `2000` |
| `fast_local_coherence_logistic - mv145_fast_oof_logistic` | `Δ_top1_recall_ceiling` | Descriptive | `+0.0524` | `[-0.0306, +0.1177]` | `0.05235602094240838` | `-0.03057509838805326` | `0.11765460030165908` | `24` | `2000` |
| `fast_local_coherence_logistic - mv145_fast_oof_logistic` | `Δ_top2_recall_ceiling` | Primary (OOD) / Descriptive (CV) | `+0.0000` | `[-0.0645, +0.0479]` | `0.0` | `-0.06451612903225806` | `0.04794583733508567` | `24` | `2000` |
| `fast_local_coherence_logistic - mv145_fast_oof_logistic` | `Δ_top3_recall_ceiling` | Descriptive | `+0.0157` | `[-0.0328, +0.0550]` | `0.015706806282722512` | `-0.03278958153580673` | `0.055021992168642356` | `24` | `2000` |
| `fast_local_coherence_logistic - mv145_fast_oof_logistic` | `Δ_top4_recall_ceiling` | Descriptive | `-0.0052` | `[-0.0376, +0.0266]` | `-0.005235602094240838` | `-0.03763694461351187` | `0.026554598609355214` | `24` | `2000` |
| `local_coherence_only_logistic - mv145_fast_oof_logistic` | `Δ_pr_auc` | Primary | `+0.0030` | `[-0.0554, +0.0625]` | `0.0030340765424649585` | `-0.05535597088315976` | `0.062460671511508144` | `24` | `2000` |
| `local_coherence_only_logistic - mv145_fast_oof_logistic` | `Δ_roc_auc` | Secondary | `-0.0104` | `[-0.0488, +0.0242]` | `-0.010405891552781488` | `-0.048772779184397846` | `0.024166669875275062` | `24` | `2000` |
| `local_coherence_only_logistic - mv145_fast_oof_logistic` | `Δ_funnel_recall_at_20pct` | Primary | `-0.0492` | `[-0.1394, +0.0325]` | `-0.04921465968586425` | `-0.1394258720930232` | `0.03247727272727274` | `24` | `2000` |
| `local_coherence_only_logistic - mv145_fast_oof_logistic` | `Δ_funnel_recall_at_15pct` | Descriptive | `-0.0262` | `[-0.1189, +0.0417]` | `-0.026178010471204216` | `-0.11891954843041795` | `0.041666666666666685` | `24` | `2000` |
| `local_coherence_only_logistic - mv145_fast_oof_logistic` | `Δ_top1_recall_ceiling` | Descriptive | `+0.0314` | `[-0.0753, +0.1154]` | `0.031413612565445025` | `-0.07533154713841787` | `0.11539855072463762` | `24` | `2000` |
| `local_coherence_only_logistic - mv145_fast_oof_logistic` | `Δ_top2_recall_ceiling` | Primary (OOD) / Descriptive (CV) | `-0.0105` | `[-0.1067, +0.0735]` | `-0.010471204188481676` | `-0.106744789433056` | `0.07346202134337719` | `24` | `2000` |
| `local_coherence_only_logistic - mv145_fast_oof_logistic` | `Δ_top3_recall_ceiling` | Descriptive | `+0.0052` | `[-0.0816, +0.0636]` | `0.005235602094240838` | `-0.08163729128014842` | `0.06358996433403022` | `24` | `2000` |
| `local_coherence_only_logistic - mv145_fast_oof_logistic` | `Δ_top4_recall_ceiling` | Descriptive | `+0.0000` | `[-0.0588, +0.0480]` | `0.0` | `-0.058823529411764705` | `0.048` | `24` | `2000` |
| `fast_local_coherence_logistic - local_coherence_only_logistic` | `Δ_pr_auc` | Primary | `+0.0737` | `[+0.0362, +0.0997]` | `0.0737014030404522` | `0.03617644098887105` | `0.0997178559650669` | `24` | `2000` |
| `fast_local_coherence_logistic - local_coherence_only_logistic` | `Δ_roc_auc` | Secondary | `+0.0274` | `[+0.0101, +0.0461]` | `0.027408359311287156` | `0.010139969695170494` | `0.04614852695422662` | `24` | `2000` |
| `fast_local_coherence_logistic - local_coherence_only_logistic` | `Δ_funnel_recall_at_20pct` | Primary | `+0.0524` | `[-0.0152, +0.1355]` | `0.05235602094240832` | `-0.015234313674184981` | `0.13548858705904546` | `24` | `2000` |
| `fast_local_coherence_logistic - local_coherence_only_logistic` | `Δ_funnel_recall_at_15pct` | Descriptive | `+0.0366` | `[+0.0000, +0.0862]` | `0.0366492146596859` | `0.0` | `0.08622715093231528` | `24` | `2000` |
| `fast_local_coherence_logistic - local_coherence_only_logistic` | `Δ_top1_recall_ceiling` | Descriptive | `+0.0209` | `[-0.0235, +0.0568]` | `0.020942408376963352` | `-0.02353641456582633` | `0.056818181818181816` | `24` | `2000` |
| `fast_local_coherence_logistic - local_coherence_only_logistic` | `Δ_top2_recall_ceiling` | Primary (OOD) / Descriptive (CV) | `+0.0105` | `[-0.0370, +0.0608]` | `0.010471204188481676` | `-0.037037037037037035` | `0.06082115278543845` | `24` | `2000` |
| `fast_local_coherence_logistic - local_coherence_only_logistic` | `Δ_top3_recall_ceiling` | Descriptive | `+0.0105` | `[-0.0407, +0.0833]` | `0.010471204188481676` | `-0.04065455450472872` | `0.08333333333333333` | `24` | `2000` |
| `fast_local_coherence_logistic - local_coherence_only_logistic` | `Δ_top4_recall_ceiling` | Descriptive | `-0.0052` | `[-0.0355, +0.0331]` | `-0.005235602094240838` | `-0.035537527193618565` | `0.033059219528214105` | `24` | `2000` |

## 3. Public OOD-01 (`public_ood`, frozen transfer from all-24-doc Discovery fit)

Eligible multi-paragraph population: `docs = 40`, `eligible_sections = 181`, `eligible_paragraphs = 506`, `eligible_sentences = 1,657`, `n_positives = 181`, `n_negatives = 1,476`.

### Operational G-05 metrics (`public_ood`)

| Arm | Role | Metric | Tier | Estimate (4 dec) | 95% CI (4 dec) | Unrounded estimate | Unrounded CI lo | Unrounded CI hi | Docs | Draws |
| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `mv145_fast_oof_logistic` | Primary baseline (5 MV-145 features) | `PR-AUC` | Primary | `0.3228` | `[0.2491, 0.4205]` | `0.32280745080114226` | `0.24907237467333193` | `0.4204889878707464` | `40` | `2000` |
| `mv145_fast_oof_logistic` | Primary baseline (5 MV-145 features) | `ROC-AUC` | Secondary | `0.7315` | `[0.6769, 0.7843]` | `0.7314789860605788` | `0.6768924712105264` | `0.784252842262362` | `40` | `2000` |
| `mv145_fast_oof_logistic` | Primary baseline (5 MV-145 features) | `funnel_recall_at_20pct` | Primary | `0.5249` | `[0.4375, 0.6075]` | `0.5248618784530387` | `0.4374914617486339` | `0.607531017369727` | `40` | `2000` |
| `mv145_fast_oof_logistic` | Primary baseline (5 MV-145 features) | `funnel_recall_at_15pct` | Descriptive | `0.4144` | `[0.3321, 0.5000]` | `0.4143646408839779` | `0.3320884859625668` | `0.5` | `40` | `2000` |
| `mv145_fast_oof_logistic` | Primary baseline (5 MV-145 features) | `P@R50` | OOF-calibrated | `0.3036` | `[0.2500, 0.3640]` | `0.30357142857142855` | `0.24997923588039866` | `0.3639778527390337` | `40` | `2000` |
| `mv145_fast_oof_logistic` | Primary baseline (5 MV-145 features) | `R@R50` | OOF-calibrated | `0.4696` | `[0.3830, 0.5556]` | `0.4696132596685083` | `0.3829670968492036` | `0.5555697278911564` | `40` | `2000` |
| `mv145_fast_oof_logistic` | Primary baseline (5 MV-145 features) | `FF/doc@R50` | OOF-calibrated | `4.8750` | `[4.0750, 5.6500]` | `4.875` | `4.075` | `5.65` | `40` | `2000` |
| `mv145_fast_oof_logistic` | Primary baseline (5 MV-145 features) | `P@1FF` | OOF-calibrated | `0.6875` | `[0.4444, 0.9091]` | `0.6875` | `0.4444444444444444` | `0.9090909090909091` | `40` | `2000` |
| `mv145_fast_oof_logistic` | Primary baseline (5 MV-145 features) | `R@1FF` | OOF-calibrated | `0.0608` | `[0.0323, 0.0914]` | `0.06077348066298342` | `0.03225806451612903` | `0.09144170771756971` | `40` | `2000` |
| `mv145_fast_oof_logistic` | Primary baseline (5 MV-145 features) | `FF/doc@1FF` | OOF-calibrated | `0.1250` | `[0.0250, 0.2250]` | `0.125` | `0.025` | `0.225` | `40` | `2000` |
| `fast_local_coherence_logistic` | Primary candidate (10 features) | `PR-AUC` | Primary | `0.3109` | `[0.2493, 0.3949]` | `0.3108710090594216` | `0.24926242514869984` | `0.3948534424256802` | `40` | `2000` |
| `fast_local_coherence_logistic` | Primary candidate (10 features) | `ROC-AUC` | Secondary | `0.7481` | `[0.6912, 0.8008]` | `0.7480573148272919` | `0.6911629453086422` | `0.8008454213302862` | `40` | `2000` |
| `fast_local_coherence_logistic` | Primary candidate (10 features) | `funnel_recall_at_20pct` | Primary | `0.5138` | `[0.4400, 0.5989]` | `0.5138121546961326` | `0.43999397590361444` | `0.5988983050847456` | `40` | `2000` |
| `fast_local_coherence_logistic` | Primary candidate (10 features) | `funnel_recall_at_15pct` | Descriptive | `0.4309` | `[0.3548, 0.5122]` | `0.430939226519337` | `0.3548387096774194` | `0.5122140780993302` | `40` | `2000` |
| `fast_local_coherence_logistic` | Primary candidate (10 features) | `P@R50` | OOF-calibrated | `0.3463` | `[0.2857, 0.4105]` | `0.3463414634146341` | `0.2857142857142857` | `0.4105288583778286` | `40` | `2000` |
| `fast_local_coherence_logistic` | Primary candidate (10 features) | `R@R50` | OOF-calibrated | `0.3923` | `[0.3182, 0.4690]` | `0.39226519337016574` | `0.31817524960588545` | `0.46898349454255006` | `40` | `2000` |
| `fast_local_coherence_logistic` | Primary candidate (10 features) | `FF/doc@R50` | OOF-calibrated | `3.3500` | `[2.7750, 3.9250]` | `3.35` | `2.775` | `3.925` | `40` | `2000` |
| `fast_local_coherence_logistic` | Primary candidate (10 features) | `P@1FF` | OOF-calibrated | `0.5238` | `[0.3333, 0.7143]` | `0.5238095238095238` | `0.3333333333333333` | `0.7142857142857143` | `40` | `2000` |
| `fast_local_coherence_logistic` | Primary candidate (10 features) | `R@1FF` | OOF-calibrated | `0.0608` | `[0.0322, 0.0914]` | `0.06077348066298342` | `0.03224948524365134` | `0.0913978494623656` | `40` | `2000` |
| `fast_local_coherence_logistic` | Primary candidate (10 features) | `FF/doc@1FF` | OOF-calibrated | `0.2500` | `[0.1250, 0.4000]` | `0.25` | `0.125` | `0.4` | `40` | `2000` |
| `local_coherence_only_logistic` | Descriptive ablation (5 local features) | `PR-AUC` | Primary | `0.2496` | `[0.2048, 0.3139]` | `0.24960711920754966` | `0.20483794134046623` | `0.3138508474161636` | `40` | `2000` |
| `local_coherence_only_logistic` | Descriptive ablation (5 local features) | `ROC-AUC` | Secondary | `0.6910` | `[0.6340, 0.7414]` | `0.6909708185479645` | `0.6340200358843259` | `0.7414117511215088` | `40` | `2000` |
| `local_coherence_only_logistic` | Descriptive ablation (5 local features) | `funnel_recall_at_20pct` | Primary | `0.4530` | `[0.3846, 0.5175]` | `0.4530386740331492` | `0.3845945945945946` | `0.517452242524917` | `40` | `2000` |
| `local_coherence_only_logistic` | Descriptive ablation (5 local features) | `funnel_recall_at_15pct` | Descriptive | `0.3677` | `[0.3055, 0.4247]` | `0.3676795580110496` | `0.30554307116104873` | `0.42473118279569894` | `40` | `2000` |
| `local_coherence_only_logistic` | Descriptive ablation (5 local features) | `P@R50` | OOF-calibrated | `0.2994` | `[0.2424, 0.3603]` | `0.29936305732484075` | `0.24241953698475438` | `0.36025584146702155` | `40` | `2000` |
| `local_coherence_only_logistic` | Descriptive ablation (5 local features) | `R@R50` | OOF-calibrated | `0.2597` | `[0.2022, 0.3194]` | `0.2596685082872928` | `0.20224719101123595` | `0.3193717277486911` | `40` | `2000` |
| `local_coherence_only_logistic` | Descriptive ablation (5 local features) | `FF/doc@R50` | OOF-calibrated | `2.7500` | `[2.1750, 3.4000]` | `2.75` | `2.175` | `3.4` | `40` | `2000` |
| `local_coherence_only_logistic` | Descriptive ablation (5 local features) | `P@1FF` | OOF-calibrated | `0.4667` | `[0.2500, 0.7000]` | `0.4666666666666667` | `0.25` | `0.7` | `40` | `2000` |
| `local_coherence_only_logistic` | Descriptive ablation (5 local features) | `R@1FF` | OOF-calibrated | `0.0387` | `[0.0159, 0.0652]` | `0.03867403314917127` | `0.015870927318295737` | `0.06521739130434782` | `40` | `2000` |
| `local_coherence_only_logistic` | Descriptive ablation (5 local features) | `FF/doc@1FF` | OOF-calibrated | `0.2000` | `[0.0750, 0.3250]` | `0.2` | `0.075` | `0.325` | `40` | `2000` |

### Sample counts and oracle descriptive upper bounds (`public_ood`)

| Arm | Pos | Neg | `TP@R50` | `FP@R50` | `TP@1FF` | `FP@1FF` | `P@R50_oracle` | `R@R50_oracle` | `FF/doc@R50_oracle` | `P@1FF_oracle` | `R@1FF_oracle` | `FF/doc@1FF_oracle` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mv145_fast_oof_logistic` | `181` | `1476` | `85` | `195` | `11` | `5` | `0.2916666666666667` | `0.5027624309392266` | `5.525` | `0.5` | `0.22099447513812154` | `1.0` |
| `fast_local_coherence_logistic` | `181` | `1476` | `71` | `134` | `11` | `10` | `0.30033003300330036` | `0.5027624309392266` | `5.3` | `0.4666666666666667` | `0.19337016574585636` | `1.0` |
| `local_coherence_only_logistic` | `181` | `1476` | `47` | `110` | `7` | `8` | `0.21064814814814814` | `0.5027624309392266` | `8.525` | `0.38461538461538464` | `0.13812154696132597` | `1.0` |

### Two-layer proposer recall ceilings (`public_ood`, primary, exact 181 MV-146 perturbed sections)

| Arm | Metric | Hits / Sections | Estimate (4 dec) | 95% CI (4 dec) | Unrounded estimate | Unrounded CI lo | Unrounded CI hi | Docs | Draws |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `mv145_fast_oof_logistic` | `top1_recall_ceiling` | `67 / 181` | `0.3702` | `[0.2961, 0.4463]` | `0.3701657458563536` | `0.29606420001831674` | `0.4463397042913811` | `40` | `2000` |
| `mv145_fast_oof_logistic` | `top2_recall_ceiling` | `95 / 181` | `0.5249` | `[0.4451, 0.6077]` | `0.5248618784530387` | `0.4450851920225161` | `0.607740300100452` | `40` | `2000` |
| `mv145_fast_oof_logistic` | `top3_recall_ceiling` | `119 / 181` | `0.6575` | `[0.5799, 0.7374]` | `0.6574585635359116` | `0.5798732517482517` | `0.7373885918003564` | `40` | `2000` |
| `mv145_fast_oof_logistic` | `top4_recall_ceiling` | `140 / 181` | `0.7735` | `[0.7111, 0.8370]` | `0.7734806629834254` | `0.7110890151515151` | `0.8369595749877871` | `40` | `2000` |
| `fast_local_coherence_logistic` | `top1_recall_ceiling` | `68 / 181` | `0.3757` | `[0.3005, 0.4551]` | `0.3756906077348066` | `0.30053278688524593` | `0.45506697862189166` | `40` | `2000` |
| `fast_local_coherence_logistic` | `top2_recall_ceiling` | `97 / 181` | `0.5359` | `[0.4521, 0.6209]` | `0.5359116022099447` | `0.452123903113355` | `0.6209156534954405` | `40` | `2000` |
| `fast_local_coherence_logistic` | `top3_recall_ceiling` | `125 / 181` | `0.6906` | `[0.6175, 0.7571]` | `0.6906077348066298` | `0.6174545857332743` | `0.7570621468926554` | `40` | `2000` |
| `fast_local_coherence_logistic` | `top4_recall_ceiling` | `147 / 181` | `0.8122` | `[0.7421, 0.8785]` | `0.8121546961325967` | `0.7420965876229034` | `0.8784530386740331` | `40` | `2000` |
| `local_coherence_only_logistic` | `top1_recall_ceiling` | `63 / 181` | `0.3481` | `[0.2798, 0.4190]` | `0.34806629834254144` | `0.27978717477296783` | `0.4189985949887933` | `40` | `2000` |
| `local_coherence_only_logistic` | `top2_recall_ceiling` | `94 / 181` | `0.5193` | `[0.4505, 0.5909]` | `0.5193370165745856` | `0.4505422587883321` | `0.5909090909090909` | `40` | `2000` |
| `local_coherence_only_logistic` | `top3_recall_ceiling` | `117 / 181` | `0.6464` | `[0.5682, 0.7216]` | `0.6464088397790055` | `0.5681818181818182` | `0.7216066919191918` | `40` | `2000` |
| `local_coherence_only_logistic` | `top4_recall_ceiling` | `136 / 181` | `0.7514` | `[0.6821, 0.8168]` | `0.7513812154696132` | `0.6820743562795586` | `0.816761907802324` | `40` | `2000` |

### Public OOD-01 `slot_bucket` (`start` / `middle` / `end`) breakdown of `top2_recall_ceiling` (descriptive)

| Arm | `start` (`n=28`) | `middle` (`n=128`) | `end` (`n=25`) | Overall (`n=181`) |
| --- | --- | --- | --- | --- |
| `mv145_fast_oof_logistic` | `15/28` = `0.5357` (`0.5357142857142857`) | `69/128` = `0.5391` (`0.5390625`) | `11/25` = `0.4400` (`0.44`) | `95/181` = `0.5249` (`0.5248618784530387`) |
| `fast_local_coherence_logistic` | `14/28` = `0.5000` (`0.5`) | `73/128` = `0.5703` (`0.5703125`) | `10/25` = `0.4000` (`0.4`) | `97/181` = `0.5359` (`0.5359116022099447`) |
| `local_coherence_only_logistic` | `17/28` = `0.6071` (`0.6071428571428571`) | `67/128` = `0.5234` (`0.5234375`) | `10/25` = `0.4000` (`0.4`) | `94/181` = `0.5193` (`0.5193370165745856`) |

### Paired whole-document cluster bootstrap deltas (`public_ood`)

| Contrast | Metric | Tier | Delta (4 dec) | 95% CI (4 dec) | Unrounded delta | Unrounded CI lo | Unrounded CI hi | Docs | Draws |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `fast_local_coherence_logistic - mv145_fast_oof_logistic` | `Δ_pr_auc` | Primary | `-0.0119` | `[-0.0583, +0.0340]` | `-0.01193644174172065` | `-0.05832173639559539` | `0.034015360136163186` | `40` | `2000` |
| `fast_local_coherence_logistic - mv145_fast_oof_logistic` | `Δ_roc_auc` | Secondary | `+0.0166` | `[-0.0051, +0.0391]` | `0.016578328766713057` | `-0.005055970161616799` | `0.03905772785428532` | `40` | `2000` |
| `fast_local_coherence_logistic - mv145_fast_oof_logistic` | `Δ_funnel_recall_at_20pct` | Primary | `-0.0110` | `[-0.0568, +0.0469]` | `-0.011049723756906049` | `-0.05683470653189523` | `0.04687959558823527` | `40` | `2000` |
| `fast_local_coherence_logistic - mv145_fast_oof_logistic` | `Δ_funnel_recall_at_15pct` | Descriptive | `+0.0166` | `[-0.0312, +0.0636]` | `0.01657458563535913` | `-0.031224556557138586` | `0.06359305686248143` | `40` | `2000` |
| `fast_local_coherence_logistic - mv145_fast_oof_logistic` | `Δ_top1_recall_ceiling` | Descriptive | `+0.0055` | `[-0.0447, +0.0517]` | `0.0055248618784530384` | `-0.04469901450003139` | `0.05172413793103448` | `40` | `2000` |
| `fast_local_coherence_logistic - mv145_fast_oof_logistic` | `Δ_top2_recall_ceiling` | Primary (OOD) / Descriptive (CV) | `+0.0110` | `[-0.0351, +0.0578]` | `0.011049723756906077` | `-0.03509287925696594` | `0.057805749923942794` | `40` | `2000` |
| `fast_local_coherence_logistic - mv145_fast_oof_logistic` | `Δ_top3_recall_ceiling` | Descriptive | `+0.0331` | `[-0.0169, +0.0899]` | `0.03314917127071823` | `-0.016853932584269662` | `0.0899003364438519` | `40` | `2000` |
| `fast_local_coherence_logistic - mv145_fast_oof_logistic` | `Δ_top4_recall_ceiling` | Descriptive | `+0.0387` | `[-0.0108, +0.0929]` | `0.03867403314917127` | `-0.010754141238012207` | `0.09289617486338798` | `40` | `2000` |
| `local_coherence_only_logistic - mv145_fast_oof_logistic` | `Δ_pr_auc` | Primary | `-0.0732` | `[-0.1450, -0.0062]` | `-0.0732003315935926` | `-0.14500646198873274` | `-0.006212020208999802` | `40` | `2000` |
| `local_coherence_only_logistic - mv145_fast_oof_logistic` | `Δ_roc_auc` | Secondary | `-0.0405` | `[-0.0805, +0.0006]` | `-0.040508167512614324` | `-0.08050266904938626` | `0.0006287447717031402` | `40` | `2000` |
| `local_coherence_only_logistic - mv145_fast_oof_logistic` | `Δ_funnel_recall_at_20pct` | Primary | `-0.0718` | `[-0.1488, +0.0113]` | `-0.07182320441988949` | `-0.14881856748224148` | `0.011304305474381432` | `40` | `2000` |
| `local_coherence_only_logistic - mv145_fast_oof_logistic` | `Δ_funnel_recall_at_15pct` | Descriptive | `-0.0467` | `[-0.1229, +0.0207]` | `-0.046685082872928274` | `-0.12290932531155987` | `0.020671587086021227` | `40` | `2000` |
| `local_coherence_only_logistic - mv145_fast_oof_logistic` | `Δ_top1_recall_ceiling` | Descriptive | `-0.0221` | `[-0.1073, +0.0647]` | `-0.022099447513812154` | `-0.10734463276836158` | `0.06473658694246913` | `40` | `2000` |
| `local_coherence_only_logistic - mv145_fast_oof_logistic` | `Δ_top2_recall_ceiling` | Primary (OOD) / Descriptive (CV) | `-0.0055` | `[-0.0698, +0.0645]` | `-0.0055248618784530384` | `-0.06977056764191047` | `0.06451612903225806` | `40` | `2000` |
| `local_coherence_only_logistic - mv145_fast_oof_logistic` | `Δ_top3_recall_ceiling` | Descriptive | `-0.0110` | `[-0.0778, +0.0615]` | `-0.011049723756906077` | `-0.07778864059590317` | `0.06146114493754311` | `40` | `2000` |
| `local_coherence_only_logistic - mv145_fast_oof_logistic` | `Δ_top4_recall_ceiling` | Descriptive | `-0.0221` | `[-0.0924, +0.0452]` | `-0.022099447513812154` | `-0.09239130434782608` | `0.04519774011299435` | `40` | `2000` |
| `fast_local_coherence_logistic - local_coherence_only_logistic` | `Δ_pr_auc` | Primary | `+0.0613` | `[+0.0249, +0.1026]` | `0.06126388985187195` | `0.024868963534080128` | `0.10264223218951436` | `40` | `2000` |
| `fast_local_coherence_logistic - local_coherence_only_logistic` | `Δ_roc_auc` | Secondary | `+0.0571` | `[+0.0316, +0.0836]` | `0.05708649627932738` | `0.03157408496168741` | `0.08357747298699618` | `40` | `2000` |
| `fast_local_coherence_logistic - local_coherence_only_logistic` | `Δ_funnel_recall_at_20pct` | Primary | `+0.0608` | `[+0.0060, +0.1250]` | `0.06077348066298344` | `0.005951500422654248` | `0.12499999999999994` | `40` | `2000` |
| `fast_local_coherence_logistic - local_coherence_only_logistic` | `Δ_funnel_recall_at_15pct` | Descriptive | `+0.0633` | `[+0.0000, +0.1258]` | `0.0632596685082874` | `0.0` | `0.12580085009330283` | `40` | `2000` |
| `fast_local_coherence_logistic - local_coherence_only_logistic` | `Δ_top1_recall_ceiling` | Descriptive | `+0.0276` | `[-0.0421, +0.0983]` | `0.027624309392265192` | `-0.04211646136618141` | `0.09826826494835592` | `40` | `2000` |
| `fast_local_coherence_logistic - local_coherence_only_logistic` | `Δ_top2_recall_ceiling` | Primary (OOD) / Descriptive (CV) | `+0.0166` | `[-0.0389, +0.0675]` | `0.016574585635359115` | `-0.03889432029795158` | `0.06749025434560324` | `40` | `2000` |
| `fast_local_coherence_logistic - local_coherence_only_logistic` | `Δ_top3_recall_ceiling` | Descriptive | `+0.0442` | `[-0.0060, +0.0960]` | `0.04419889502762431` | `-0.005988023952095809` | `0.096045197740113` | `40` | `2000` |
| `fast_local_coherence_logistic - local_coherence_only_logistic` | `Δ_top4_recall_ceiling` | Descriptive | `+0.0608` | `[+0.0112, +0.1092]` | `0.06077348066298342` | `0.0111731843575419` | `0.10919775767853777` | `40` | `2000` |

## 4. Selected `C` values, OOF / frozen thresholds, and standardized full-discovery logistic weights

### Discovery 5-fold OOF fits (`selected_C`, `inner_oof_pr_auc`, `tau_r50`, `tau_1ff`)

| Arm | Fold | `selected_C` | `inner_oof_pr_auc` | `tau_r50` | `tau_1ff` | `converged` | `iters` |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `mv145_fast_oof_logistic` | `0` | `10.0` | `0.22846891129806676` | `-2.0533000663774112` | `-0.707256823166857` | `true` | `7` |
| `mv145_fast_oof_logistic` | `1` | `1.0` | `0.1829247811909563` | `-2.2140249397407175` | `-0.8445138166272126` | `true` | `7` |
| `mv145_fast_oof_logistic` | `2` | `10.0` | `0.22665366800708273` | `-2.0525862520319427` | `-0.6410680331358929` | `true` | `7` |
| `mv145_fast_oof_logistic` | `3` | `10.0` | `0.16555878958187364` | `-2.23676262199783` | `-1.0084955225287944` | `true` | `7` |
| `mv145_fast_oof_logistic` | `4` | `10.0` | `0.2143367534375204` | `-2.086579987484477` | `-0.7496360755877767` | `true` | `7` |
| `fast_local_coherence_logistic` | `0` | `10.0` | `0.2878626693968299` | `-1.960665211795047` | `-0.700553300931333` | `true` | `8` |
| `fast_local_coherence_logistic` | `1` | `0.1` | `0.25946665052015083` | `-2.09093068607853` | `-0.9513924062926029` | `true` | `7` |
| `fast_local_coherence_logistic` | `2` | `1.0` | `0.29569117188027894` | `-1.9561501591124009` | `-0.6174508014262745` | `true` | `7` |
| `fast_local_coherence_logistic` | `3` | `1.0` | `0.2747831716563567` | `-2.069358493332063` | `-0.8178016753126576` | `true` | `8` |
| `fast_local_coherence_logistic` | `4` | `1.0` | `0.31606898059560173` | `-1.9831037323593694` | `-0.6691097030393212` | `true` | `8` |
| `local_coherence_only_logistic` | `0` | `10.0` | `0.20035393458845313` | `-2.1679445969550533` | `-0.9013788212115892` | `true` | `7` |
| `local_coherence_only_logistic` | `1` | `0.1` | `0.20056566840965964` | `-2.2559219976280738` | `-1.089810227464488` | `true` | `7` |
| `local_coherence_only_logistic` | `2` | `10.0` | `0.21969435850746238` | `-2.1191901255677648` | `-0.7050884360583254` | `true` | `7` |
| `local_coherence_only_logistic` | `3` | `10.0` | `0.22002143309175679` | `-2.253606150443908` | `-0.9224936918711824` | `true` | `7` |
| `local_coherence_only_logistic` | `4` | `10.0` | `0.23446309424158637` | `-2.129502189155067` | `-0.8150116228178801` | `true` | `7` |

### Full-discovery (`24` docs) frozen transfer fits used on Public OOD-01

| Arm | `selected_C` | `inner_oof_pr_auc` | `tau_r50_frozen` | `tau_1ff_frozen` | Intercept `b` | `converged` | `iters` |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `mv145_fast_oof_logistic` | `10.0` | `0.20781568553664756` | `-2.1621739100692996` | `-0.7847306949961199` | `-3.1754983200141362` | `true` | `7` |
| `fast_local_coherence_logistic` | `1.0` | `0.2933098371257701` | `-2.0593558707770594` | `-0.7231318948945278` | `-3.318019835711972` | `true` | `8` |
| `local_coherence_only_logistic` | `10.0` | `0.2183902780397873` | `-2.1680432484864376` | `-0.8793429164621451` | `-3.161660124971127` | `true` | `7` |

### Descriptive standardized full-discovery logistic weights (all 10 features)

| Feature | Feature group | `fast_local_coherence_logistic` (10 feat) | `mv145_fast_oof_logistic` (5 feat) | `local_coherence_only_logistic` (5 feat) |
| --- | --- | ---: | ---: | ---: |
| `bge_centered_margin` | MV-145 baseline | `0.46822761807342633` | `-0.04104897718499451` | — |
| `bge_centered_own_sim` | MV-145 baseline | `0.8242836197694087` | `0.13704194193025276` | — |
| `bge_centered_margin_sec_z` | MV-145 baseline | `0.8812895090725191` | `1.122549923577578` | — |
| `d161_margin` | MV-145 baseline | `-0.1636073875495261` | `-0.20822629466671203` | — |
| `d161_own_sim` | MV-145 baseline | `0.03620244978748763` | `-0.17041017432532976` | — |
| `local_neighbor_sim` | Local-neighbor coherence | `-0.4919904970919887` | — | `0.432696341331142` |
| `local_neighbor_sim_sec_z` | Local-neighbor coherence | `-0.2909414302874984` | — | `-0.6785537571754525` |
| `local_bridge_drop` | Local-neighbor coherence | `0.44582483881878093` | — | `0.49031696599636904` |
| `local_best_other_neighbor_margin` | Local-neighbor coherence | `-0.42284502563258647` | — | `0.44548036864388746` |
| `d161_neighbor_sim` | Local-neighbor coherence | `-0.2521513374882373` | — | `-0.1694853197527763` |

## 5. Private artifacts, SHA-256 digests, and compute record

- **Private output directory (`/work/embed-write/output/moves/mv148-r313/`, strictly `2` files, gitignored):**
  - `freeze.json` (`11,458` bytes): SHA-256 `a7274b49af69ba96fda0feff643bc6cb6a16cef8707649c29645943f4c468657` (unchanged from Step 1).
  - `results.json` (`71,890` bytes): SHA-256 `be223d386e48438649b388c750c9d9b449f3bab0c5bcb44a3d65f93d0293e5b8`.
- **`gq` leases and execution parameters (`D-069`, `D-081`, `D-089`):**
  - Pre-run `verify-freeze`: lease `4af3f80ffd` (`cpu:2`, `-e 5m`, wall `7 s`, thread caps `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`, `LLAMASWAP_URL=http://127.0.0.1:9`, `ok: true`).
  - Step 2 `run`: lease `0798fe7b12` (`cpu:2`, `-e 15m`, wall `16 s`, thread caps `2`, `LLAMASWAP_URL=http://127.0.0.1:9`, `cloud_spend_usd = 0.0`).
  - Post-run `verify-freeze --allow-step2`: lease `7bf0f4feb3` (`cpu:2`, `-e 5m`, wall `4 s`, thread caps `2`, `LLAMASWAP_URL=http://127.0.0.1:9`, `ok: true`).
  - Zero GPU / zero LLM / zero network calls; `$0.00` USD; no llama-swap model loaded (`D-089` unload N/A).

## 6. Limits and caveats (D-182)

- **Strictly LLM-built and provisional:** both discovery and public OOD-01 reference roles (`MV-134`) are two local language models agreeing, student 9-head role+mark predictions come from `MV-135` OOF and `MV-141` production serve bundle, and `BGE-M3` embeddings come from `MV-92` and `public-ood-rd04`. **No person judged a sentence.**
- **Not a `G-05` pass:** unwired by design in product code; changes no flag, gate, or default.
- **Locked `test_half` untouched:** locked private `test_half` (`29` documents) and `MV-33` (`7` documents) were never opened; only their document IDs were compared (`0` overlap). Zero corpus document IDs, zero sentence text, and zero secret patterns appear in this record.
- **Unaudited until D-023 clean-room audit:** independent clean-room verification of `results.json` and this tracked record follows this Step 2 PR.
