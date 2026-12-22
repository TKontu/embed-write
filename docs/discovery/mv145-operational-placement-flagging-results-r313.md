# MV-145 step 2: Stage-1 operational G-05 cross-paragraph misplacement flagging and two-layer funnel recall results on Discovery CV and Public OOD-01

> **Disclaimer (D-034, D-023, D-039, D-050, D-102, D-161, D-171, D-176, D-177, D-178, D-179):** strictly **LLM-built and provisional**, pure CPU only, `$0.00` USD, zero GPU/LLM/network calls. Both discovery (`MV-134` `table-discovery.jsonl`) and public OOD-01 (`MV-134` `table-public.jsonl`) reference roles are two local language models agreeing, student 9-head role+mark predictions come from `MV-135` OOF (discovery) and the `MV-141`-cleared `MV-135` production serve bundle (public OOD-01), and `BGE-M3` embeddings come from `MV-92` (`bge_m3_indep`) and `public-ood-rd04` (`ood_bge_vectors.npz`). **No person judged a sentence**, this is **not a `G-05` pass**, it is **unwired by design**, and it changes no flag, gate, or default. Locked private `test_half` (`29` documents) and `MV-33` (`7` documents) were never opened: only their document IDs were compared (`0` overlap). Zero corpus document IDs or corpus text appear in this record. **Unaudited** until the independent D-023 clean-room audit completes.

- **Row, rulings, and lane:** `MV-145` (`docs/todo-09-corpus.md`), `D-179` (`docs/decisions.md`), under `D-034`, `D-023`, `D-039`, `D-050`, `D-069`, `D-081`, `D-102`, `D-161`, `D-171`, `D-176`, `D-177`, `D-178`; lane `R313/A678`, pinned base `5e50070303a063991c6a6bd72ce5a5248f48625f`, executed on 2026-12-22 (UTC).
- **Frozen preregistration (Step 1, unchanged):** `docs/discovery/mv145-operational-placement-flagging-r313.md` (`PR #1754`, merge `256df06b`), frozen module `experiments/d179_mv145_operational_placement_flagging.py` (SHA-256 `9054ff125b2fc1e03159fac84f165f0c44ee819b2b736916a6e0d50270e218c8`; zero code, test, or freeze mutations).
- **Population and isolation (verified by `verify-freeze` and `verify-freeze --allow-step2`, both `ok: true`):**
  - Discovery CV (`discovery_cv`): `24` private discovery documents, `327` total sections (`6,037` evaluated sentences; `100.0%` `BGE-M3` alignment), `191` `MV-142` Part B teacher-agreed eligible multi-paragraph sections, `897` eligible paragraphs, `3,157` eligible sentences (`191` planted positives + `2,966` unperturbed negatives).
  - Public OOD-01 (`public_ood`): `40` public OOD-01 documents, `259` total sections (`3,360` evaluated sentences; `100.0%` `BGE-M3` alignment), `181` `MV-142` Part B teacher-agreed eligible multi-paragraph sections, `506` eligible paragraphs, `1,657` eligible sentences (`181` planted positives + `1,476` unperturbed negatives).
  - Isolation: `discovery_public_overlap = 0`, `test_half_docs_checked = 29` (`test_half_overlap = 0`), `mv33_docs_checked = 7` (`mv33_overlap = 0`).
- **Bootstrap, grid, features, and seeds:** `2,000` whole-document cluster bootstrap draws (linear 2.5%–97.5% quantiles), `c_grid = [0.1, 1.0, 10.0]`, `pca_dims = [64, 128, 256]`, `fast_features = ['bge_centered_margin', 'bge_centered_own_sim', 'bge_centered_margin_sec_z', 'd161_margin', 'd161_own_sim']`, deterministic seeds `145100`–`145102` (Discovery CV) and `145200`–`145202` (Public OOD-01); `2,000 / 2,000` valid draws on every metric.
- **Compute, leases, and thread caps (`D-069`, `D-081`, `D-089`):** pure CPU (`$0.00` USD, `cloud_spend_usd = 0.0`), `LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none`, thread caps `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`, no GPU or llama-swap model loaded (`D-089` unload N/A):
  - `verify-freeze` (pre-run): lease `625f7d3411` (`cpu:2`, `-e 5m`, `ok: true`).
  - `run` (Step 2 evaluation): lease `aaf4a284e5` (`cpu:2`, `-e 15m`, exit `0`, wall time `25.97 s`).
  - `verify-freeze --allow-step2` (post-run): lease `f4094e6491` (`cpu:2`, `-e 5m`, `ok: true`).

## 1. Frozen verdicts and deterministic threshold checks (D-179 verbatim)

- **`centered_margin_verdict`:** **`centering_improves_flagging`**
- **`fast_oof_over_centered_verdict`:** **`fast_oof_improves_flagging`**
- **`fast_operational_bar_verdict`:** **`fast_insufficient_for_funnel`**
- **No flag, gate, or default changes under any verdict.**

Evaluated deterministically in strict priority order by `evaluate_verdicts` from unrounded figures in `/work/embed-write/output/moves/mv145-r313/results.json`:

| Axis | Check | Frozen rule | Observed (4 dec) | Observed (unrounded) | Status |
| --- | --- | --- | ---: | ---: | --- |
| `centered_margin_verdict` | Discovery CV `Δ_PR_AUC(bge_centered_margin - bge_only_margin)` CI lo / hi | P1: lo `> 0.0` (both); P2: hi `< 0.0` | `+0.0593` / `+0.1151` | `0.05927416335319748` / `0.11507455232673115` | Pass P1 (`lo > 0.0`) |
| `centered_margin_verdict` | Public OOD-01 `Δ_PR_AUC(bge_centered_margin - bge_only_margin)` CI lo / hi | P1: lo `> 0.0` (both); P2: hi `< 0.0` | `+0.0982` / `+0.1819` | `0.0981681260977807` / `0.18192499694910433` | Pass P1 (`lo > 0.0`) |
| `centered_margin_verdict` | Discovery CV `Δ_funnel_recall_at_20pct(bge_centered_margin - bge_only_margin)` CI lo / hi | P1: hi `>= 0.0` (no harm); P2: hi `< 0.0` | `+0.0213` / `+0.0976` | `0.021273781380164388` / `0.09756950366706457` | Pass P1 (`lo > 0.0`) |
| `centered_margin_verdict` | Public OOD-01 `Δ_funnel_recall_at_20pct(bge_centered_margin - bge_only_margin)` CI lo / hi | P1: hi `>= 0.0` (no harm); P2: hi `< 0.0` | `+0.1720` / `+0.2862` | `0.17203187631227332` / `0.2861774157801419` | Pass P1 (`lo > 0.0`) -> **`centering_improves_flagging`** |
| `fast_oof_over_centered_verdict` | Discovery CV `Δ_PR_AUC(fast_oof_logistic - bge_centered_margin)` CI lo / hi | P1: lo `> 0.0` (both); P3: hi `< 0.0` | `+0.0005` / `+0.0931` | `0.0005460445650119996` / `0.09306197643403792` | Pass P1 (`lo > 0.0`) |
| `fast_oof_over_centered_verdict` | Public OOD-01 `Δ_PR_AUC(fast_oof_logistic - bge_centered_margin)` CI lo / hi | P1: lo `> 0.0` (both); P3: hi `< 0.0` | `+0.0506` / `+0.1495` | `0.05058021582081293` / `0.14950446103207565` | Pass P1 (`lo > 0.0`) |
| `fast_oof_over_centered_verdict` | Discovery CV `Δ_funnel_recall_at_20pct(fast_oof_logistic - bge_centered_margin)` CI lo / hi | P1: hi `>= 0.0` (no harm); P3: hi `< 0.0` | `+0.0667` / `+0.1746` | `0.06666666666666698` / `0.17460357747159777` | Pass P1 (`lo > 0.0`) |
| `fast_oof_over_centered_verdict` | Public OOD-01 `Δ_funnel_recall_at_20pct(fast_oof_logistic - bge_centered_margin)` CI lo / hi | P1: hi `>= 0.0` (no harm); P3: hi `< 0.0` | `-0.0111` / `+0.1105` | `-0.011055966538689666` / `0.11046511627906974` | Pass P1 (`hi >= 0.0`) -> **`fast_oof_improves_flagging`** |
| `fast_operational_bar_verdict` | Discovery CV `fast_oof_logistic` OOF `P@R50` / `R@R50` / `FF/doc@R50` | P1: `P >= 0.70`, `R >= 0.50`, `FF/doc <= 1.0` | `0.2535` / `0.4712` / `11.0417` | `0.2535211267605634` / `0.4712041884816754` / `11.041666666666666` | Fail P1 |
| `fast_operational_bar_verdict` | Public OOD-01 `fast_oof_logistic` OOF `P@R50` / `R@R50` / `FF/doc@R50` | P1: `P >= 0.70`, `R >= 0.50`, `FF/doc <= 1.0` | `0.3745` / `0.4862` / `3.6750` | `0.37446808510638296` / `0.4861878453038674` / `3.675` | Fail P1 |
| `fast_operational_bar_verdict` | Discovery CV `fast_oof_logistic` `funnel_recall_at_20pct` CI lo / est | P2: CI lo `>= 0.70` (both) | `0.5869` / `0.6492` | `0.5869442628309905` / `0.6492146596858639` | Fail P2 (`ci_lo < 0.70`) |
| `fast_operational_bar_verdict` | Public OOD-01 `fast_oof_logistic` `funnel_recall_at_20pct` CI lo / est | P2: CI lo `>= 0.70` (both) | `0.4581` / `0.5525` | `0.4581005586592179` / `0.5524861878453039` | Fail P2 (`ci_lo < 0.70`) -> **`fast_insufficient_for_funnel`** |

**Key reading of the frozen verdicts:**

- **Document-mean centering over raw BGE-M3 (`centering_improves_flagging`):** `bge_centered_margin - bge_only_margin` clears `ci_lo > 0.0` on both `PR-AUC` and `funnel_recall_at_20pct` on both splits: Discovery CV `Δ_PR_AUC = +0.0821 [+0.0593, +0.1151]`, `Δ_funnel_recall_at_20pct = +0.0524 [+0.0213, +0.0976]`; Public OOD-01 `Δ_PR_AUC = +0.1356 [+0.0982, +0.1819]`, `Δ_funnel_recall_at_20pct = +0.2320 [+0.1720, +0.2862]`.
- **Fast OOF logistic combiner over centered margin (`fast_oof_improves_flagging`):** `fast_oof_logistic - bge_centered_margin` clears `ci_lo > 0.0` on `PR-AUC` on both splits (Discovery CV `+0.0513 [+0.0005, +0.0931]`; Public OOD-01 `+0.1001 [+0.0506, +0.1495]`), improves Discovery CV `funnel_recall_at_20pct` (`+0.1204 [+0.0667, +0.1746]`), and does not harm Public OOD-01 `funnel_recall_at_20pct` (`+0.0442 [-0.0111, +0.1105]`). Descriptively, the logistic weights are heavily dominated by `bge_centered_margin_sec_z` (within-section z-scored centered margin), and `bge_centered_margin_sec_z` alone achieves `PR-AUC = 0.2892` on Discovery CV and `0.3713` on Public OOD-01.
- **Operational G-05 and Stage-1 funnel bar (`fast_insufficient_for_funnel`):** Even with the best fast combiner (`fast_oof_logistic`), OOF-calibrated precision at ~50% recall is `0.2535` (`FF/doc = 11.0417`) on Discovery CV and `0.3745` (`FF/doc = 3.6750`) on Public OOD-01 (far from `P@R50 >= 0.70`, `FF/doc <= 1.0`), and `funnel_recall_at_20pct` is `0.6492` (CI lo `0.5869 < 0.70`) on Discovery CV and `0.5525` (CI lo `0.4581 < 0.70`) on Public OOD-01, falling short of the two-layer Stage-1 funnel readiness bar on both splits.

## 2. Discovery 5-fold CV (`discovery_cv`)

Eligible `MV-142` Part B teacher-agreed multi-paragraph population: `docs = 24`, `eligible_sections = 191`, `eligible_paragraphs = 897`, `eligible_sentences = 3,157`, `n_positives = 191`, `n_negatives = 2,966`.

### Primary arms and descriptive contrasts (metrics & OOF-calibrated operating points)

| Arm | Role | Metric | Tier | Estimate (4 dec) | 95% CI (4 dec) | Unrounded estimate | Unrounded CI lo | Unrounded CI hi | Docs | Draws |
| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `bge_only_margin` | Primary (Arm A) | `PR-AUC` | Primary | `0.1319` | `[0.0904, 0.1743]` | `0.1319274329857971` | `0.09036532626468569` | `0.17426473618042526` | `24` | `2000` |
| `bge_only_margin` | Primary (Arm A) | `ROC-AUC` | Secondary | `0.6891` | `[0.6465, 0.7327]` | `0.6890836107649345` | `0.6464866008963218` | `0.7326645886617499` | `24` | `2000` |
| `bge_only_margin` | Primary (Arm A) | `funnel_recall_at_20pct` | Primary | `0.4764` | `[0.3916, 0.5455]` | `0.47643979057591623` | `0.391600790513834` | `0.5454779756326147` | `24` | `2000` |
| `bge_only_margin` | Primary (Arm A) | `funnel_recall_at_15pct` | Descriptive | `0.3822` | `[0.3116, 0.4678]` | `0.38219895287958117` | `0.31156949934123845` | `0.4678467000835421` | `24` | `2000` |
| `bge_only_margin` | Primary (Arm A) | `P@R50` | OOF-calibrated | `0.1336` | `[0.0859, 0.1700]` | `0.13361462728551335` | `0.0859401457642524` | `0.16996091057421317` | `24` | `2000` |
| `bge_only_margin` | Primary (Arm A) | `R@R50` | OOF-calibrated | `0.4974` | `[0.4222, 0.5752]` | `0.4973821989528796` | `0.4222186147186147` | `0.5752242696084374` | `24` | `2000` |
| `bge_only_margin` | Primary (Arm A) | `FF/doc@R50` | OOF-calibrated | `25.6667` | `[15.2083, 37.1667]` | `25.666666666666668` | `15.208333333333334` | `37.166666666666664` | `24` | `2000` |
| `bge_only_margin` | Primary (Arm A) | `P@1FF` | OOF-calibrated | `0.1333` | `[0.0000, 0.2917]` | `0.13333333333333333` | `0.0` | `0.2916920731707316` | `24` | `2000` |
| `bge_only_margin` | Primary (Arm A) | `R@1FF` | OOF-calibrated | `0.0209` | `[0.0000, 0.0419]` | `0.020942408376963352` | `0.0` | `0.041917214522004934` | `24` | `2000` |
| `bge_only_margin` | Primary (Arm A) | `FF/doc@1FF` | OOF-calibrated | `1.0833` | `[0.4583, 1.7500]` | `1.0833333333333333` | `0.4583333333333333` | `1.75` | `24` | `2000` |
| `bge_centered_margin` | Primary (Arm B) | `PR-AUC` | Primary | `0.2140` | `[0.1654, 0.2683]` | `0.21404419816233153` | `0.1654249382532769` | `0.2683356114524421` | `24` | `2000` |
| `bge_centered_margin` | Primary (Arm B) | `ROC-AUC` | Secondary | `0.7609` | `[0.7269, 0.8028]` | `0.7609080927651252` | `0.7269102318101325` | `0.8028345134951502` | `24` | `2000` |
| `bge_centered_margin` | Primary (Arm B) | `funnel_recall_at_20pct` | Primary | `0.5288` | `[0.4550, 0.5920]` | `0.5287958115183246` | `0.45501443001443` | `0.5919649550224887` | `24` | `2000` |
| `bge_centered_margin` | Primary (Arm B) | `funnel_recall_at_15pct` | Descriptive | `0.4607` | `[0.3949, 0.5319]` | `0.4607329842931937` | `0.3948541353383457` | `0.5319183033278778` | `24` | `2000` |
| `bge_centered_margin` | Primary (Arm B) | `P@R50` | OOF-calibrated | `0.1643` | `[0.1088, 0.2072]` | `0.16431095406360424` | `0.1087714244562869` | `0.2072483542168605` | `24` | `2000` |
| `bge_centered_margin` | Primary (Arm B) | `R@R50` | OOF-calibrated | `0.4869` | `[0.4125, 0.5692]` | `0.4869109947643979` | `0.4124896978021978` | `0.569236111111111` | `24` | `2000` |
| `bge_centered_margin` | Primary (Arm B) | `FF/doc@R50` | OOF-calibrated | `19.7083` | `[11.5823, 28.6260]` | `19.708333333333332` | `11.582291666666666` | `28.626041666666662` | `24` | `2000` |
| `bge_centered_margin` | Primary (Arm B) | `P@1FF` | OOF-calibrated | `0.4054` | `[0.2632, 0.5625]` | `0.40540540540540543` | `0.2631578947368421` | `0.5625400641025639` | `24` | `2000` |
| `bge_centered_margin` | Primary (Arm B) | `R@1FF` | OOF-calibrated | `0.0785` | `[0.0539, 0.1127]` | `0.07853403141361257` | `0.05391581129095934` | `0.11269420647596912` | `24` | `2000` |
| `bge_centered_margin` | Primary (Arm B) | `FF/doc@1FF` | OOF-calibrated | `0.9167` | `[0.4167, 1.5000]` | `0.9166666666666666` | `0.4166666666666667` | `1.5` | `24` | `2000` |
| `d161_margin` | Primary (Arm C) | `PR-AUC` | Primary | `0.1131` | `[0.0880, 0.1464]` | `0.1131497108552573` | `0.08801334122263332` | `0.14639687798227666` | `24` | `2000` |
| `d161_margin` | Primary (Arm C) | `ROC-AUC` | Secondary | `0.5877` | `[0.5620, 0.6441]` | `0.5876742699989056` | `0.5620081636824983` | `0.6441108333073634` | `24` | `2000` |
| `d161_margin` | Primary (Arm C) | `funnel_recall_at_20pct` | Primary | `0.2880` | `[0.2403, 0.3793]` | `0.2879581151832461` | `0.24034125745499135` | `0.3793103448275862` | `24` | `2000` |
| `d161_margin` | Primary (Arm C) | `funnel_recall_at_15pct` | Descriptive | `0.2490` | `[0.2083, 0.3210]` | `0.2489528795811516` | `0.2083241150442478` | `0.32099867724867714` | `24` | `2000` |
| `d161_margin` | Primary (Arm C) | `P@R50` | OOF-calibrated | `0.0768` | `[0.0546, 0.0982]` | `0.07679603633360858` | `0.05455175875951661` | `0.09816261975632398` | `24` | `2000` |
| `d161_margin` | Primary (Arm C) | `R@R50` | OOF-calibrated | `0.4869` | `[0.4107, 0.6238]` | `0.4869109947643979` | `0.4107113292336802` | `0.6237683168316831` | `24` | `2000` |
| `d161_margin` | Primary (Arm C) | `FF/doc@R50` | OOF-calibrated | `46.5833` | `[27.1635, 67.9167]` | `46.583333333333336` | `27.163541666666667` | `67.91666666666667` | `24` | `2000` |
| `d161_margin` | Primary (Arm C) | `P@1FF` | OOF-calibrated | `0.2286` | `[0.1143, 0.3244]` | `0.22857142857142856` | `0.11428571428571428` | `0.324355751099937` | `24` | `2000` |
| `d161_margin` | Primary (Arm C) | `R@1FF` | OOF-calibrated | `0.0419` | `[0.0184, 0.0682]` | `0.041884816753926704` | `0.018404907975460124` | `0.06818181818181818` | `24` | `2000` |
| `d161_margin` | Primary (Arm C) | `FF/doc@1FF` | OOF-calibrated | `1.1250` | `[0.5000, 1.8750]` | `1.125` | `0.5` | `1.875` | `24` | `2000` |
| `fast_oof_logistic` | Primary (Arm D) | `PR-AUC` | Primary | `0.2654` | `[0.1997, 0.3350]` | `0.26537585641022027` | `0.19973549858321904` | `0.33495869554864505` | `24` | `2000` |
| `fast_oof_logistic` | Primary (Arm D) | `ROC-AUC` | Secondary | `0.7737` | `[0.7431, 0.8216]` | `0.7736758304413369` | `0.7431150403605284` | `0.8216373693558708` | `24` | `2000` |
| `fast_oof_logistic` | Primary (Arm D) | `funnel_recall_at_20pct` | Primary | `0.6492` | `[0.5869, 0.7019]` | `0.6492146596858639` | `0.5869442628309905` | `0.701869961675697` | `24` | `2000` |
| `fast_oof_logistic` | Primary (Arm D) | `funnel_recall_at_15pct` | Descriptive | `0.5550` | `[0.4891, 0.6115]` | `0.5549738219895288` | `0.4891202190258254` | `0.6115247457206647` | `24` | `2000` |
| `fast_oof_logistic` | Primary (Arm D) | `P@R50` | OOF-calibrated | `0.2535` | `[0.1715, 0.3185]` | `0.2535211267605634` | `0.17148392689540098` | `0.31852430555555555` | `24` | `2000` |
| `fast_oof_logistic` | Primary (Arm D) | `R@R50` | OOF-calibrated | `0.4712` | `[0.4094, 0.5378]` | `0.4712041884816754` | `0.4094276521886377` | `0.5377948717948717` | `24` | `2000` |
| `fast_oof_logistic` | Primary (Arm D) | `FF/doc@R50` | OOF-calibrated | `11.0417` | `[6.5000, 16.2510]` | `11.041666666666666` | `6.5` | `16.251041666666662` | `24` | `2000` |
| `fast_oof_logistic` | Primary (Arm D) | `P@1FF` | OOF-calibrated | `0.4898` | `[0.3333, 0.6000]` | `0.4897959183673469` | `0.3333333333333333` | `0.6` | `24` | `2000` |
| `fast_oof_logistic` | Primary (Arm D) | `R@1FF` | OOF-calibrated | `0.1257` | `[0.0789, 0.1848]` | `0.1256544502617801` | `0.07894736842105263` | `0.18479267310789044` | `24` | `2000` |
| `fast_oof_logistic` | Primary (Arm D) | `FF/doc@1FF` | OOF-calibrated | `1.0417` | `[0.5833, 1.5417]` | `1.0416666666666667` | `0.5833333333333334` | `1.5416666666666667` | `24` | `2000` |
| `bge_centered_pca256_margin` | Descriptive | `PR-AUC` | Primary | `0.2049` | `[0.1549, 0.2588]` | `0.2048844393023812` | `0.15493433394749745` | `0.25884323039139234` | `24` | `2000` |
| `bge_centered_pca256_margin` | Descriptive | `ROC-AUC` | Secondary | `0.7566` | `[0.7218, 0.8011]` | `0.7565745111260958` | `0.7217638876577568` | `0.8010519656514983` | `24` | `2000` |
| `bge_centered_pca256_margin` | Descriptive | `funnel_recall_at_20pct` | Primary | `0.5204` | `[0.4471, 0.5833]` | `0.5204188481675397` | `0.4471422764227642` | `0.5833485401459854` | `24` | `2000` |
| `bge_centered_pca256_margin` | Descriptive | `funnel_recall_at_15pct` | Descriptive | `0.4555` | `[0.3928, 0.5310]` | `0.45549738219895286` | `0.39283963585434173` | `0.5309734513274337` | `24` | `2000` |
| `bge_centered_pca256_margin` | Descriptive | `P@R50` | OOF-calibrated | `0.1626` | `[0.1064, 0.2068]` | `0.16258741258741258` | `0.10637422692442336` | `0.2068127903118779` | `24` | `2000` |
| `bge_centered_pca256_margin` | Descriptive | `R@R50` | OOF-calibrated | `0.4869` | `[0.4208, 0.5728]` | `0.4869109947643979` | `0.42075610572097694` | `0.5728244139237508` | `24` | `2000` |
| `bge_centered_pca256_margin` | Descriptive | `FF/doc@R50` | OOF-calibrated | `19.9583` | `[11.9167, 29.1667]` | `19.958333333333332` | `11.916666666666666` | `29.166666666666668` | `24` | `2000` |
| `bge_centered_pca256_margin` | Descriptive | `P@1FF` | OOF-calibrated | `0.2812` | `[0.1389, 0.4167]` | `0.28125` | `0.1388888888888889` | `0.4166666666666667` | `24` | `2000` |
| `bge_centered_pca256_margin` | Descriptive | `R@1FF` | OOF-calibrated | `0.0471` | `[0.0257, 0.0824]` | `0.04712041884816754` | `0.025748321778364697` | `0.08235597331716189` | `24` | `2000` |
| `bge_centered_pca256_margin` | Descriptive | `FF/doc@1FF` | OOF-calibrated | `0.9583` | `[0.4583, 1.5417]` | `0.9583333333333334` | `0.4583333333333333` | `1.5416666666666667` | `24` | `2000` |
| `bge_centered_pca128_margin` | Descriptive | `PR-AUC` | Primary | `0.1846` | `[0.1360, 0.2462]` | `0.18461393877599772` | `0.13600292893859708` | `0.24622737030146274` | `24` | `2000` |
| `bge_centered_pca128_margin` | Descriptive | `ROC-AUC` | Secondary | `0.7393` | `[0.7013, 0.7914]` | `0.739323149269381` | `0.7012610036879686` | `0.7913833813879789` | `24` | `2000` |
| `bge_centered_pca128_margin` | Descriptive | `funnel_recall_at_20pct` | Primary | `0.5026` | `[0.4202, 0.5573]` | `0.5026178010471204` | `0.4202074468085107` | `0.5572586637843681` | `24` | `2000` |
| `bge_centered_pca128_margin` | Descriptive | `funnel_recall_at_15pct` | Descriptive | `0.4346` | `[0.3622, 0.5169]` | `0.43455497382198954` | `0.36224049964813515` | `0.5168539325842697` | `24` | `2000` |
| `bge_centered_pca128_margin` | Descriptive | `P@R50` | OOF-calibrated | `0.1477` | `[0.0955, 0.1929]` | `0.14772727272727273` | `0.09550536491547727` | `0.19285824514991182` | `24` | `2000` |
| `bge_centered_pca128_margin` | Descriptive | `R@R50` | OOF-calibrated | `0.4764` | `[0.3956, 0.5652]` | `0.47643979057591623` | `0.39562481514344866` | `0.5652316933638443` | `24` | `2000` |
| `bge_centered_pca128_margin` | Descriptive | `FF/doc@R50` | OOF-calibrated | `21.8750` | `[13.2083, 31.5000]` | `21.875` | `13.208333333333334` | `31.5` | `24` | `2000` |
| `bge_centered_pca128_margin` | Descriptive | `P@1FF` | OOF-calibrated | `0.2759` | `[0.1304, 0.4643]` | `0.27586206896551724` | `0.13043478260869565` | `0.4643452380952378` | `24` | `2000` |
| `bge_centered_pca128_margin` | Descriptive | `R@1FF` | OOF-calibrated | `0.0419` | `[0.0179, 0.0870]` | `0.041884816753926704` | `0.017857142857142856` | `0.0869651483781918` | `24` | `2000` |
| `bge_centered_pca128_margin` | Descriptive | `FF/doc@1FF` | OOF-calibrated | `0.8750` | `[0.4167, 1.3750]` | `0.875` | `0.4166666666666667` | `1.375` | `24` | `2000` |
| `bge_centered_margin_sec_z` | Descriptive | `PR-AUC` | Primary | `0.2892` | `[0.2205, 0.3495]` | `0.28920892561907385` | `0.22048665385462995` | `0.3495361576423712` | `24` | `2000` |
| `bge_centered_margin_sec_z` | Descriptive | `ROC-AUC` | Secondary | `0.7776` | `[0.7464, 0.8238]` | `0.7775751713132782` | `0.7463629710064462` | `0.8237519454357322` | `24` | `2000` |
| `bge_centered_margin_sec_z` | Descriptive | `funnel_recall_at_20pct` | Primary | `0.6440` | `[0.5941, 0.6907]` | `0.643979057591623` | `0.594108455882353` | `0.6906540222367561` | `24` | `2000` |
| `bge_centered_margin_sec_z` | Descriptive | `funnel_recall_at_15pct` | Descriptive | `0.5759` | `[0.4999, 0.6333]` | `0.5759162303664922` | `0.4999381188118812` | `0.6333450704225351` | `24` | `2000` |
| `bge_centered_margin_sec_z` | Descriptive | `P@R50` | OOF-calibrated | `0.2573` | `[0.1764, 0.3070]` | `0.2572944297082228` | `0.1764490674318508` | `0.30698206414348683` | `24` | `2000` |
| `bge_centered_margin_sec_z` | Descriptive | `R@R50` | OOF-calibrated | `0.5079` | `[0.4333, 0.5734]` | `0.5078534031413613` | `0.43332802547770705` | `0.5733735613810742` | `24` | `2000` |
| `bge_centered_margin_sec_z` | Descriptive | `FF/doc@R50` | OOF-calibrated | `11.6667` | `[6.7083, 17.5427]` | `11.666666666666666` | `6.708333333333333` | `17.54270833333333` | `24` | `2000` |
| `bge_centered_margin_sec_z` | Descriptive | `P@1FF` | OOF-calibrated | `0.4783` | `[0.3030, 0.6130]` | `0.4782608695652174` | `0.3030126849894292` | `0.6129652605459054` | `24` | `2000` |
| `bge_centered_margin_sec_z` | Descriptive | `R@1FF` | OOF-calibrated | `0.1152` | `[0.0700, 0.1748]` | `0.11518324607329843` | `0.07002923127552897` | `0.17483307652799174` | `24` | `2000` |
| `bge_centered_margin_sec_z` | Descriptive | `FF/doc@1FF` | OOF-calibrated | `1.0000` | `[0.5417, 1.5000]` | `1.0` | `0.5416666666666666` | `1.5` | `24` | `2000` |

### Sample counts and split-level oracle descriptive upper bounds (`discovery_cv`)

| Arm | Role | Pos | Neg | `TP@R50` | `FP@R50` | `TP@1FF` | `FP@1FF` | `FF/doc@R50_oracle` (4 dec / unrounded) | `R@1FF_oracle` (4 dec / unrounded) | `P@R50_oracle` (unrounded) | `R@R50_oracle` (unrounded) | `P@1FF_oracle` (unrounded) | `FF/doc@1FF_oracle` (unrounded) | `tau_r50_oracle` | `tau_1ff_oracle` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bge_only_margin` | Primary (Arm A) | `191` | `2966` | `95` | `616` | `4` | `26` | `25.9583` (`25.958333333333332`) | `0.0209` (`0.020942408376963352`) | `0.13351877607788595` | `0.5026178010471204` | `0.14285714285714285` | `1.0` | `0.07818051381328373` | `0.26671648326356484` |
| `bge_centered_margin` | Primary (Arm B) | `191` | `2966` | `93` | `473` | `15` | `22` | `20.7917` (`20.791666666666668`) | `0.0785` (`0.07853403141361257`) | `0.16134453781512606` | `0.5026178010471204` | `0.38461538461538464` | `1.0` | `0.15710096349671498` | `0.45974533529932404` |
| `d161_margin` | Primary (Arm C) | `191` | `2966` | `93` | `1118` | `8` | `27` | `49.6250` (`49.625`) | `0.0366` (`0.03664921465968586`) | `0.07459207459207459` | `0.5026178010471204` | `0.22580645161290322` | `1.0` | `0.14069556037406827` | `0.8089025598789956` |
| `fast_oof_logistic` | Primary (Arm D) | `191` | `2966` | `90` | `265` | `24` | `25` | `12.8333` (`12.833333333333334`) | `0.1309` (`0.13089005235602094`) | `0.2376237623762376` | `0.5026178010471204` | `0.5102040816326531` | `1.0` | `-1.930824541450739` | `-0.6720329036074197` |
| `bge_centered_pca256_margin` | Descriptive | `191` | `2966` | `93` | `479` | `9` | `23` | `20.6250` (`20.625`) | `0.0576` (`0.05759162303664921`) | `0.16243654822335024` | `0.5026178010471204` | `0.3142857142857143` | `1.0` | `0.1676968929687683` | `0.49376675231120515` |
| `bge_centered_pca128_margin` | Descriptive | `191` | `2966` | `91` | `525` | `8` | `21` | `22.1250` (`22.125`) | `0.0576` (`0.05759162303664921`) | `0.15311004784688995` | `0.5026178010471204` | `0.3142857142857143` | `1.0` | `0.17782749634452677` | `0.5373796398154838` |
| `bge_centered_margin_sec_z` | Descriptive | `191` | `2966` | `97` | `280` | `22` | `24` | `11.9167` (`11.916666666666666`) | `0.1204` (`0.12041884816753927`) | `0.2513089005235602` | `0.5026178010471204` | `0.48936170212765956` | `1.0` | `1.232076353488164` | `2.3431300265026054` |

### Paired whole-document cluster bootstrap deltas (`discovery_cv`)

| Contrast | Metric | Tier | Delta (4 dec) | 95% CI (4 dec) | Unrounded delta | Unrounded CI lo | Unrounded CI hi | Docs | Draws |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `bge_centered_margin - bge_only_margin` | `pr_auc` | Primary | `+0.0821` | `[+0.0593, +0.1151]` | `0.08211676517653443` | `0.05927416335319748` | `0.11507455232673115` | `24` | `2000` |
| `bge_centered_margin - bge_only_margin` | `roc_auc` | Secondary | `+0.0718` | `[+0.0580, +0.0939]` | `0.07182448200019065` | `0.05797204527681363` | `0.09387275742320322` | `24` | `2000` |
| `bge_centered_margin - bge_only_margin` | `funnel_recall_at_20pct` | Primary | `+0.0524` | `[+0.0213, +0.0976]` | `0.05235602094240832` | `0.021273781380164388` | `0.09756950366706457` | `24` | `2000` |
| `bge_centered_margin - bge_only_margin` | `funnel_recall_at_15pct` | Descriptive | `+0.0785` | `[+0.0225, +0.1287]` | `0.07853403141361254` | `0.02247191011235955` | `0.12872085595656335` | `24` | `2000` |
| `fast_oof_logistic - bge_centered_margin` | `pr_auc` | Primary | `+0.0513` | `[+0.0005, +0.0931]` | `0.05133165824788874` | `0.0005460445650119996` | `0.09306197643403792` | `24` | `2000` |
| `fast_oof_logistic - bge_centered_margin` | `roc_auc` | Secondary | `+0.0128` | `[-0.0007, +0.0329]` | `0.012767737676211754` | `-0.0007209652448803894` | `0.03288497558006654` | `24` | `2000` |
| `fast_oof_logistic - bge_centered_margin` | `funnel_recall_at_20pct` | Primary | `+0.1204` | `[+0.0667, +0.1746]` | `0.12041884816753934` | `0.06666666666666698` | `0.17460357747159777` | `24` | `2000` |
| `fast_oof_logistic - bge_centered_margin` | `funnel_recall_at_15pct` | Descriptive | `+0.0942` | `[+0.0240, +0.1370]` | `0.09424083769633512` | `0.023986854460093916` | `0.13700201080809346` | `24` | `2000` |
| `fast_oof_logistic - bge_only_margin` | `pr_auc` | Primary | `+0.1334` | `[+0.0807, +0.1869]` | `0.13344842342442317` | `0.08065838151396439` | `0.18693916230583488` | `24` | `2000` |
| `fast_oof_logistic - bge_only_margin` | `roc_auc` | Secondary | `+0.0846` | `[+0.0637, +0.1189]` | `0.0845922196764024` | `0.06372026038046626` | `0.11894485803154536` | `24` | `2000` |
| `fast_oof_logistic - bge_only_margin` | `funnel_recall_at_20pct` | Primary | `+0.1728` | `[+0.1162, +0.2273]` | `0.17277486910994766` | `0.1161561264822134` | `0.2272727272727273` | `24` | `2000` |
| `fast_oof_logistic - bge_only_margin` | `funnel_recall_at_15pct` | Descriptive | `+0.1728` | `[+0.0991, +0.2167]` | `0.17277486910994766` | `0.09909909909909914` | `0.21666666666666667` | `24` | `2000` |
| `fast_oof_logistic - d161_margin` | `pr_auc` | Primary | `+0.1522` | `[+0.0921, +0.2092]` | `0.15222614555496297` | `0.09210652160876492` | `0.20922516465720697` | `24` | `2000` |
| `fast_oof_logistic - d161_margin` | `roc_auc` | Secondary | `+0.1860` | `[+0.1485, +0.2105]` | `0.18600156044243132` | `0.148545375458415` | `0.21052390124500106` | `24` | `2000` |
| `fast_oof_logistic - d161_margin` | `funnel_recall_at_20pct` | Primary | `+0.3613` | `[+0.2517, +0.4211]` | `0.3612565445026178` | `0.25173347547974373` | `0.4210782638414216` | `24` | `2000` |
| `fast_oof_logistic - d161_margin` | `funnel_recall_at_15pct` | Descriptive | `+0.3060` | `[+0.2127, +0.3617]` | `0.30602094240837724` | `0.21274983881366863` | `0.3617031986291589` | `24` | `2000` |

## 3. Public OOD-01 (`public_ood`, frozen transfer from all-24-doc Discovery fit)

Eligible `MV-142` Part B teacher-agreed multi-paragraph population: `docs = 40`, `eligible_sections = 181`, `eligible_paragraphs = 506`, `eligible_sentences = 1,657`, `n_positives = 181`, `n_negatives = 1,476`.

### Primary arms and descriptive contrasts (metrics & frozen-transfer operating points)

| Arm | Role | Metric | Tier | Estimate (4 dec) | 95% CI (4 dec) | Unrounded estimate | Unrounded CI lo | Unrounded CI hi | Docs | Draws |
| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `bge_only_margin` | Primary (Arm A) | `PR-AUC` | Primary | `0.1468` | `[0.1260, 0.1839]` | `0.1468160059270675` | `0.12603031956368155` | `0.18388050465913527` | `40` | `2000` |
| `bge_only_margin` | Primary (Arm A) | `ROC-AUC` | Secondary | `0.6168` | `[0.5587, 0.6708]` | `0.6168306158199703` | `0.5586807020274208` | `0.6708080320653244` | `40` | `2000` |
| `bge_only_margin` | Primary (Arm A) | `funnel_recall_at_20pct` | Primary | `0.2762` | `[0.2097, 0.3392]` | `0.27624309392265195` | `0.20966804201050263` | `0.33918660287081337` | `40` | `2000` |
| `bge_only_margin` | Primary (Arm A) | `funnel_recall_at_15pct` | Descriptive | `0.2044` | `[0.1503, 0.2604]` | `0.20441988950276244` | `0.1502512886597937` | `0.26036211129296233` | `40` | `2000` |
| `bge_only_margin` | Primary (Arm A) | `P@R50` | OOF-calibrated | `0.1494` | `[0.1189, 0.1804]` | `0.14936708860759493` | `0.11891797391797393` | `0.18037135278514588` | `40` | `2000` |
| `bge_only_margin` | Primary (Arm A) | `R@R50` | OOF-calibrated | `0.3260` | `[0.2579, 0.3947]` | `0.3259668508287293` | `0.25787194942663927` | `0.39473684210526316` | `40` | `2000` |
| `bge_only_margin` | Primary (Arm A) | `FF/doc@R50` | OOF-calibrated | `8.4000` | `[7.0750, 9.7000]` | `8.4` | `7.075` | `9.7` | `40` | `2000` |
| `bge_only_margin` | Primary (Arm A) | `P@1FF` | OOF-calibrated | `0.1875` | `[0.0000, 0.3810]` | `0.1875` | `0.0` | `0.38095238095238093` | `40` | `2000` |
| `bge_only_margin` | Primary (Arm A) | `R@1FF` | OOF-calibrated | `0.0166` | `[0.0000, 0.0374]` | `0.016574585635359115` | `0.0` | `0.0374331550802139` | `40` | `2000` |
| `bge_only_margin` | Primary (Arm A) | `FF/doc@1FF` | OOF-calibrated | `0.3250` | `[0.1750, 0.5000]` | `0.325` | `0.175` | `0.5` | `40` | `2000` |
| `bge_centered_margin` | Primary (Arm B) | `PR-AUC` | Primary | `0.2824` | `[0.2314, 0.3521]` | `0.28244780038306505` | `0.23144247120821662` | `0.35206299028829907` | `40` | `2000` |
| `bge_centered_margin` | Primary (Arm B) | `ROC-AUC` | Secondary | `0.7499` | `[0.6920, 0.7997]` | `0.7499251373729207` | `0.6920144200050684` | `0.7997490271845421` | `40` | `2000` |
| `bge_centered_margin` | Primary (Arm B) | `funnel_recall_at_20pct` | Primary | `0.5083` | `[0.4237, 0.5738]` | `0.5082872928176796` | `0.423728813559322` | `0.5737728204172876` | `40` | `2000` |
| `bge_centered_margin` | Primary (Arm B) | `funnel_recall_at_15pct` | Descriptive | `0.3867` | `[0.3142, 0.4674]` | `0.3867403314917127` | `0.31416590314136117` | `0.46740242817187894` | `40` | `2000` |
| `bge_centered_margin` | Primary (Arm B) | `P@R50` | OOF-calibrated | `0.2769` | `[0.2308, 0.3282]` | `0.2768729641693811` | `0.2307638888888889` | `0.3281757271777692` | `40` | `2000` |
| `bge_centered_margin` | Primary (Arm B) | `R@R50` | OOF-calibrated | `0.4696` | `[0.3802, 0.5580]` | `0.4696132596685083` | `0.38019510360962566` | `0.5580110497237569` | `40` | `2000` |
| `bge_centered_margin` | Primary (Arm B) | `FF/doc@R50` | OOF-calibrated | `5.5500` | `[4.4750, 6.6750]` | `5.55` | `4.475` | `6.675` | `40` | `2000` |
| `bge_centered_margin` | Primary (Arm B) | `P@1FF` | OOF-calibrated | `0.3158` | `[0.1363, 0.5294]` | `0.3157894736842105` | `0.1362878787878788` | `0.5294117647058824` | `40` | `2000` |
| `bge_centered_margin` | Primary (Arm B) | `R@1FF` | OOF-calibrated | `0.0331` | `[0.0110, 0.0592]` | `0.03314917127071823` | `0.01098901098901099` | `0.05918687290969891` | `40` | `2000` |
| `bge_centered_margin` | Primary (Arm B) | `FF/doc@1FF` | OOF-calibrated | `0.3250` | `[0.1500, 0.5500]` | `0.325` | `0.15` | `0.55` | `40` | `2000` |
| `d161_margin` | Primary (Arm C) | `PR-AUC` | Primary | `0.1769` | `[0.1421, 0.2262]` | `0.17692513227055426` | `0.1420710007997678` | `0.22619383078583763` | `40` | `2000` |
| `d161_margin` | Primary (Arm C) | `ROC-AUC` | Secondary | `0.6533` | `[0.6024, 0.7005]` | `0.653292458338948` | `0.6024265915992304` | `0.7005358282281561` | `40` | `2000` |
| `d161_margin` | Primary (Arm C) | `funnel_recall_at_20pct` | Primary | `0.3227` | `[0.2677, 0.4011]` | `0.3226519337016576` | `0.2677322404371585` | `0.4010702532761356` | `40` | `2000` |
| `d161_margin` | Primary (Arm C) | `funnel_recall_at_15pct` | Descriptive | `0.2652` | `[0.2067, 0.3279]` | `0.26519337016574585` | `0.20670391061452514` | `0.3278710558787237` | `40` | `2000` |
| `d161_margin` | Primary (Arm C) | `P@R50` | OOF-calibrated | `0.1773` | `[0.1466, 0.2097]` | `0.1773049645390071` | `0.14662208785806083` | `0.20965492676226688` | `40` | `2000` |
| `d161_margin` | Primary (Arm C) | `R@R50` | OOF-calibrated | `0.5525` | `[0.4802, 0.6191]` | `0.5524861878453039` | `0.480225988700565` | `0.6190543831168831` | `40` | `2000` |
| `d161_margin` | Primary (Arm C) | `FF/doc@R50` | OOF-calibrated | `11.6000` | `[9.8250, 13.5756]` | `11.6` | `9.825` | `13.575624999999995` | `40` | `2000` |
| `d161_margin` | Primary (Arm C) | `P@1FF` | OOF-calibrated | `0.1852` | `[0.0476, 0.3478]` | `0.18518518518518517` | `0.047619047619047616` | `0.34782608695652173` | `40` | `2000` |
| `d161_margin` | Primary (Arm C) | `R@1FF` | OOF-calibrated | `0.0276` | `[0.0057, 0.0506]` | `0.027624309392265192` | `0.005714285714285714` | `0.05056179775280899` | `40` | `2000` |
| `d161_margin` | Primary (Arm C) | `FF/doc@1FF` | OOF-calibrated | `0.5500` | `[0.3000, 0.8250]` | `0.55` | `0.3` | `0.825` | `40` | `2000` |
| `fast_oof_logistic` | Primary (Arm D) | `PR-AUC` | Primary | `0.3825` | `[0.3035, 0.4727]` | `0.38252999107082114` | `0.3034909855692316` | `0.47268582355660116` | `40` | `2000` |
| `fast_oof_logistic` | Primary (Arm D) | `ROC-AUC` | Secondary | `0.7510` | `[0.6869, 0.8073]` | `0.7510106454655707` | `0.686937703755149` | `0.8073100370280173` | `40` | `2000` |
| `fast_oof_logistic` | Primary (Arm D) | `funnel_recall_at_20pct` | Primary | `0.5525` | `[0.4581, 0.6369]` | `0.5524861878453039` | `0.4581005586592179` | `0.6368715083798883` | `40` | `2000` |
| `fast_oof_logistic` | Primary (Arm D) | `funnel_recall_at_15pct` | Descriptive | `0.4917` | `[0.4118, 0.5706]` | `0.49171270718232046` | `0.41175704656862744` | `0.5706214689265536` | `40` | `2000` |
| `fast_oof_logistic` | Primary (Arm D) | `P@R50` | OOF-calibrated | `0.3745` | `[0.3110, 0.4352]` | `0.37446808510638296` | `0.3110105885736886` | `0.43523595229587275` | `40` | `2000` |
| `fast_oof_logistic` | Primary (Arm D) | `R@R50` | OOF-calibrated | `0.4862` | `[0.4045, 0.5622]` | `0.4861878453038674` | `0.4044943820224719` | `0.562170608108108` | `40` | `2000` |
| `fast_oof_logistic` | Primary (Arm D) | `FF/doc@R50` | OOF-calibrated | `3.6750` | `[3.0500, 4.3250]` | `3.675` | `3.05` | `4.325` | `40` | `2000` |
| `fast_oof_logistic` | Primary (Arm D) | `P@1FF` | OOF-calibrated | `0.6552` | `[0.4545, 0.8182]` | `0.6551724137931034` | `0.45454545454545453` | `0.818240093240093` | `40` | `2000` |
| `fast_oof_logistic` | Primary (Arm D) | `R@1FF` | OOF-calibrated | `0.1050` | `[0.0555, 0.1632]` | `0.10497237569060773` | `0.055547882136279925` | `0.16317251461988297` | `40` | `2000` |
| `fast_oof_logistic` | Primary (Arm D) | `FF/doc@1FF` | OOF-calibrated | `0.2500` | `[0.1250, 0.3750]` | `0.25` | `0.125` | `0.375` | `40` | `2000` |
| `bge_centered_pca256_margin` | Descriptive | `PR-AUC` | Primary | `0.2868` | `[0.2343, 0.3576]` | `0.2868486701707717` | `0.2342930768303796` | `0.3575725937148389` | `40` | `2000` |
| `bge_centered_pca256_margin` | Descriptive | `ROC-AUC` | Secondary | `0.7549` | `[0.6979, 0.8024]` | `0.7549371902558805` | `0.6979008293279602` | `0.8023530426863829` | `40` | `2000` |
| `bge_centered_pca256_margin` | Descriptive | `funnel_recall_at_20pct` | Primary | `0.5105` | `[0.4278, 0.5843]` | `0.510497237569061` | `0.4277769749518304` | `0.5842696629213483` | `40` | `2000` |
| `bge_centered_pca256_margin` | Descriptive | `funnel_recall_at_15pct` | Descriptive | `0.4088` | `[0.3336, 0.4754]` | `0.4088397790055249` | `0.3336235119047618` | `0.47541648205582626` | `40` | `2000` |
| `bge_centered_pca256_margin` | Descriptive | `P@R50` | OOF-calibrated | `0.2773` | `[0.2286, 0.3259]` | `0.2772585669781931` | `0.22863858228409784` | `0.32588765776176554` | `40` | `2000` |
| `bge_centered_pca256_margin` | Descriptive | `R@R50` | OOF-calibrated | `0.4917` | `[0.4000, 0.5772]` | `0.49171270718232046` | `0.4` | `0.5771737451737451` | `40` | `2000` |
| `bge_centered_pca256_margin` | Descriptive | `FF/doc@R50` | OOF-calibrated | `5.8000` | `[4.7500, 6.9000]` | `5.8` | `4.75` | `6.9` | `40` | `2000` |
| `bge_centered_pca256_margin` | Descriptive | `P@1FF` | OOF-calibrated | `0.4375` | `[0.2173, 0.7273]` | `0.4375` | `0.2173136645962733` | `0.7272727272727273` | `40` | `2000` |
| `bge_centered_pca256_margin` | Descriptive | `R@1FF` | OOF-calibrated | `0.0387` | `[0.0160, 0.0674]` | `0.03867403314917127` | `0.01595533603512327` | `0.06741573033707865` | `40` | `2000` |
| `bge_centered_pca256_margin` | Descriptive | `FF/doc@1FF` | OOF-calibrated | `0.2250` | `[0.0500, 0.4250]` | `0.225` | `0.05` | `0.425` | `40` | `2000` |
| `bge_centered_pca128_margin` | Descriptive | `PR-AUC` | Primary | `0.2841` | `[0.2328, 0.3539]` | `0.2841196505017712` | `0.2328498433735491` | `0.3538682057373455` | `40` | `2000` |
| `bge_centered_pca128_margin` | Descriptive | `ROC-AUC` | Secondary | `0.7509` | `[0.6953, 0.7985]` | `0.7509395259698454` | `0.6952811265642446` | `0.7984712235727518` | `40` | `2000` |
| `bge_centered_pca128_margin` | Descriptive | `funnel_recall_at_20pct` | Primary | `0.4807` | `[0.4124, 0.5593]` | `0.48066298342541436` | `0.4124208418699944` | `0.5593274223572058` | `40` | `2000` |
| `bge_centered_pca128_margin` | Descriptive | `funnel_recall_at_15pct` | Descriptive | `0.3923` | `[0.3241, 0.4607]` | `0.39226519337016574` | `0.32414434523809527` | `0.46067562797811634` | `40` | `2000` |
| `bge_centered_pca128_margin` | Descriptive | `P@R50` | OOF-calibrated | `0.2613` | `[0.2184, 0.3063]` | `0.26126126126126126` | `0.2183882616214017` | `0.3063076081862209` | `40` | `2000` |
| `bge_centered_pca128_margin` | Descriptive | `R@R50` | OOF-calibrated | `0.4807` | `[0.3965, 0.5574]` | `0.48066298342541436` | `0.3965337643678161` | `0.5573899913718722` | `40` | `2000` |
| `bge_centered_pca128_margin` | Descriptive | `FF/doc@R50` | OOF-calibrated | `6.1500` | `[5.1750, 7.2006]` | `6.15` | `5.175` | `7.200624999999997` | `40` | `2000` |
| `bge_centered_pca128_margin` | Descriptive | `P@1FF` | OOF-calibrated | `0.6667` | `[0.3333, 1.0000]` | `0.6666666666666666` | `0.3333333333333333` | `1.0` | `40` | `2000` |
| `bge_centered_pca128_margin` | Descriptive | `R@1FF` | OOF-calibrated | `0.0331` | `[0.0109, 0.0595]` | `0.03314917127071823` | `0.010869565217391304` | `0.05946753819036424` | `40` | `2000` |
| `bge_centered_pca128_margin` | Descriptive | `FF/doc@1FF` | OOF-calibrated | `0.0750` | `[0.0000, 0.1750]` | `0.075` | `0.0` | `0.175` | `40` | `2000` |
| `bge_centered_margin_sec_z` | Descriptive | `PR-AUC` | Primary | `0.3713` | `[0.2911, 0.4627]` | `0.3712941845706703` | `0.29106474213837197` | `0.46269191910594326` | `40` | `2000` |
| `bge_centered_margin_sec_z` | Descriptive | `ROC-AUC` | Secondary | `0.7503` | `[0.6859, 0.8069]` | `0.7502994505083173` | `0.6858684040877782` | `0.806892304412494` | `40` | `2000` |
| `bge_centered_margin_sec_z` | Descriptive | `funnel_recall_at_20pct` | Primary | `0.5525` | `[0.4667, 0.6283]` | `0.5524861878453039` | `0.46665730337078654` | `0.6282722513089005` | `40` | `2000` |
| `bge_centered_margin_sec_z` | Descriptive | `funnel_recall_at_15pct` | Descriptive | `0.4917` | `[0.4072, 0.5629]` | `0.49171270718232046` | `0.4072055739996505` | `0.5628588895933339` | `40` | `2000` |
| `bge_centered_margin_sec_z` | Descriptive | `P@R50` | OOF-calibrated | `0.3913` | `[0.3255, 0.4560]` | `0.391304347826087` | `0.32545178877726044` | `0.45595854922279794` | `40` | `2000` |
| `bge_centered_margin_sec_z` | Descriptive | `R@R50` | OOF-calibrated | `0.4475` | `[0.3667, 0.5217]` | `0.44751381215469616` | `0.3666623036649214` | `0.5217391304347826` | `40` | `2000` |
| `bge_centered_margin_sec_z` | Descriptive | `FF/doc@R50` | OOF-calibrated | `3.1500` | `[2.6250, 3.7250]` | `3.15` | `2.625` | `3.725` | `40` | `2000` |
| `bge_centered_margin_sec_z` | Descriptive | `P@1FF` | OOF-calibrated | `0.5556` | `[0.2727, 0.7895]` | `0.5555555555555556` | `0.2727272727272727` | `0.7894736842105263` | `40` | `2000` |
| `bge_centered_margin_sec_z` | Descriptive | `R@1FF` | OOF-calibrated | `0.0552` | `[0.0216, 0.0984]` | `0.055248618784530384` | `0.02161871548968323` | `0.09836065573770492` | `40` | `2000` |
| `bge_centered_margin_sec_z` | Descriptive | `FF/doc@1FF` | OOF-calibrated | `0.2000` | `[0.0750, 0.3250]` | `0.2` | `0.075` | `0.325` | `40` | `2000` |

### Sample counts and split-level oracle descriptive upper bounds (`public_ood`)

| Arm | Role | Pos | Neg | `TP@R50` | `FP@R50` | `TP@1FF` | `FP@1FF` | `FF/doc@R50_oracle` (4 dec / unrounded) | `R@1FF_oracle` (4 dec / unrounded) | `P@R50_oracle` (unrounded) | `R@R50_oracle` (unrounded) | `P@1FF_oracle` (unrounded) | `FF/doc@1FF_oracle` (unrounded) | `tau_r50_oracle` | `tau_1ff_oracle` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bge_only_margin` | Primary (Arm A) | `181` | `1476` | `59` | `336` | `3` | `13` | `12.5500` (`12.55`) | `0.0442` (`0.04419889502762431`) | `0.15345699831365936` | `0.5027624309392266` | `0.16666666666666666` | `1.0` | `0.043060546535039435` | `0.20713958512756564` |
| `bge_centered_margin` | Primary (Arm B) | `181` | `1476` | `85` | `222` | `6` | `13` | `5.9000` (`5.9`) | `0.1326` (`0.13259668508287292`) | `0.2782874617737003` | `0.5027624309392266` | `0.375` | `1.0` | `0.14929625514113107` | `0.3392004285112382` |
| `d161_margin` | Primary (Arm C) | `181` | `1476` | `100` | `464` | `5` | `22` | `9.9000` (`9.9`) | `0.0608` (`0.06077348066298342`) | `0.1868583162217659` | `0.5027624309392266` | `0.21568627450980393` | `1.0` | `0.19426928502274882` | `0.6980254409176675` |
| `fast_oof_logistic` | Primary (Arm D) | `181` | `1476` | `88` | `147` | `19` | `10` | `4.0000` (`4.0`) | `0.2320` (`0.23204419889502761`) | `0.36254980079681276` | `0.5027624309392266` | `0.5121951219512195` | `1.0` | `-1.9139041584132028` | `-1.1643393625910203` |
| `bge_centered_pca256_margin` | Descriptive | `181` | `1476` | `89` | `232` | `7` | `9` | `5.8250` (`5.825`) | `0.1326` (`0.13259668508287292`) | `0.2808641975308642` | `0.5027624309392266` | `0.375` | `1.0` | `0.1617724018262869` | `0.3592906284328279` |
| `bge_centered_pca128_margin` | Descriptive | `181` | `1476` | `87` | `246` | `6` | `3` | `6.3250` (`6.325`) | `0.1271` (`0.1270718232044199`) | `0.26453488372093026` | `0.5027624309392266` | `0.36507936507936506` | `1.0` | `0.17256107299447887` | `0.40897782897516743` |
| `bge_centered_margin_sec_z` | Descriptive | `181` | `1476` | `81` | `126` | `10` | `8` | `4.4000` (`4.4`) | `0.2486` (`0.24861878453038674`) | `0.3408239700374532` | `0.5027624309392266` | `0.5294117647058824` | `1.0` | `1.066913517053043` | `1.7196966908377675` |

### Paired whole-document cluster bootstrap deltas (`public_ood`)

| Contrast | Metric | Tier | Delta (4 dec) | 95% CI (4 dec) | Unrounded delta | Unrounded CI lo | Unrounded CI hi | Docs | Draws |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `bge_centered_margin - bge_only_margin` | `pr_auc` | Primary | `+0.1356` | `[+0.0982, +0.1819]` | `0.13563179445599755` | `0.0981681260977807` | `0.18192499694910433` | `40` | `2000` |
| `bge_centered_margin - bge_only_margin` | `roc_auc` | Secondary | `+0.1331` | `[+0.1076, +0.1590]` | `0.13309452155295032` | `0.10758785709735047` | `0.15902301588356507` | `40` | `2000` |
| `bge_centered_margin - bge_only_margin` | `funnel_recall_at_20pct` | Primary | `+0.2320` | `[+0.1720, +0.2862]` | `0.23204419889502764` | `0.17203187631227332` | `0.2861774157801419` | `40` | `2000` |
| `bge_centered_margin - bge_only_margin` | `funnel_recall_at_15pct` | Descriptive | `+0.1823` | `[+0.1285, +0.2457]` | `0.18232044198895028` | `0.1284706072351421` | `0.24571667996807664` | `40` | `2000` |
| `fast_oof_logistic - bge_centered_margin` | `pr_auc` | Primary | `+0.1001` | `[+0.0506, +0.1495]` | `0.10008219068775609` | `0.05058021582081293` | `0.14950446103207565` | `40` | `2000` |
| `fast_oof_logistic - bge_centered_margin` | `roc_auc` | Secondary | `+0.0011` | `[-0.0177, +0.0200]` | `0.001085508092650067` | `-0.017673208067635646` | `0.019988386405846773` | `40` | `2000` |
| `fast_oof_logistic - bge_centered_margin` | `funnel_recall_at_20pct` | Primary | `+0.0442` | `[-0.0111, +0.1105]` | `0.04419889502762431` | `-0.011055966538689666` | `0.11046511627906974` | `40` | `2000` |
| `fast_oof_logistic - bge_centered_margin` | `funnel_recall_at_15pct` | Descriptive | `+0.1050` | `[+0.0500, +0.1604]` | `0.10497237569060774` | `0.04998626373626367` | `0.1604441154700221` | `40` | `2000` |
| `fast_oof_logistic - bge_only_margin` | `pr_auc` | Primary | `+0.2357` | `[+0.1673, +0.3071]` | `0.23571398514375363` | `0.1673145711017731` | `0.30705291589371775` | `40` | `2000` |
| `fast_oof_logistic - bge_only_margin` | `roc_auc` | Secondary | `+0.1342` | `[+0.1021, +0.1676]` | `0.13418002964560038` | `0.10211582334660757` | `0.16755220696527431` | `40` | `2000` |
| `fast_oof_logistic - bge_only_margin` | `funnel_recall_at_20pct` | Primary | `+0.2762` | `[+0.2000, +0.3552]` | `0.27624309392265195` | `0.2` | `0.35520978049458174` | `40` | `2000` |
| `fast_oof_logistic - bge_only_margin` | `funnel_recall_at_15pct` | Descriptive | `+0.2873` | `[+0.2265, +0.3552]` | `0.28729281767955805` | `0.2265060711052845` | `0.355200364298725` | `40` | `2000` |
| `fast_oof_logistic - d161_margin` | `pr_auc` | Primary | `+0.2056` | `[+0.1266, +0.2906]` | `0.20560485880026688` | `0.12656384249307773` | `0.2906090262170074` | `40` | `2000` |
| `fast_oof_logistic - d161_margin` | `roc_auc` | Secondary | `+0.0977` | `[+0.0249, +0.1672]` | `0.09771818712662272` | `0.024948044959968527` | `0.16722018225188434` | `40` | `2000` |
| `fast_oof_logistic - d161_margin` | `funnel_recall_at_20pct` | Primary | `+0.2298` | `[+0.1082, +0.3298]` | `0.22983425414364628` | `0.10824393981610476` | `0.32978723404255317` | `40` | `2000` |
| `fast_oof_logistic - d161_margin` | `funnel_recall_at_15pct` | Descriptive | `+0.2265` | `[+0.1322, +0.3235]` | `0.22651933701657462` | `0.13224694249284413` | `0.32354173512980605` | `40` | `2000` |

## 4. `fast_oof_logistic` fits, standardization, and OOF thresholds

All fits use strictly out-of-fold Discovery training folds (and all `24` Discovery documents for frozen transfer to Public OOD-01) with deterministic damped Newton-IRLS L2 logistic regression (`lam = 1 / C`, `C in {0.1, 1.0, 10.0}` selected by inner-LOFO `PR-AUC`, tie-breaking toward smaller `C`).

### Discovery 5-fold CV per-fold fits (`discovery_cv.fast_oof_logistic_fits`)

#### Discovery Fold 0

- **Selected `C`:** `10.0` (inner-LOFO `PR-AUC`: `0.2978` / `0.2978160930199323`; grid: `C=0.1`: `0.2566843000960929`, `C=1.0`: `0.29164680900314677`, `C=10.0`: `0.2978160930199323`)
- **Solver:** `converged = true`, `iters = 8`, intercept `b = -3.4006` (`-3.4006056678851264`)
- **OOF thresholds:** `tau_r50 = -1.7306` (`-1.7305725370108924`), `tau_1ff = -0.6926` (`-0.6926300597740163`)

| Feature | Weight `w` (4 dec) | Weight `w` (unrounded) | Train `mean` (unrounded) | Train `std` (unrounded) |
| --- | ---: | ---: | ---: | ---: |
| `bge_centered_margin` | `-0.3161` | `-0.31609389560694` | `-0.012731866408849095` | `0.20609282481243554` |
| `bge_centered_own_sim` | `-0.2391` | `-0.23908256088412705` | `0.28224288601563063` | `0.18377988510889848` |
| `bge_centered_margin_sec_z` | `+1.3320` | `1.3320365495921915` | `3.450999994744863e-18` | `0.9999999999999993` |
| `d161_margin` | `-0.0501` | `-0.05007552618413281` | `0.10134941501845626` | `0.298076108537026` |
| `d161_own_sim` | `-0.1335` | `-0.13349431807547782` | `0.5982688764010138` | `0.2716089363650684` |

#### Discovery Fold 1

- **Selected `C`:** `10.0` (inner-LOFO `PR-AUC`: `0.2387` / `0.23874590819582006`; grid: `C=0.1`: `0.23093811143532164`, `C=1.0`: `0.2374336606573764`, `C=10.0`: `0.23874590819582006`)
- **Solver:** `converged = true`, `iters = 8`, intercept `b = -3.4042` (`-3.4041987705787955`)
- **OOF thresholds:** `tau_r50 = -1.8051` (`-1.8050767822440033`), `tau_1ff = -0.7147` (`-0.7146699683651452`)

| Feature | Weight `w` (4 dec) | Weight `w` (unrounded) | Train `mean` (unrounded) | Train `std` (unrounded) |
| --- | ---: | ---: | ---: | ---: |
| `bge_centered_margin` | `-0.0328` | `-0.03280135948337815` | `-0.010304639381612185` | `0.20196396725454543` |
| `bge_centered_own_sim` | `-0.0998` | `-0.0997701003511543` | `0.2618024288954201` | `0.17244955273445028` |
| `bge_centered_margin_sec_z` | `+1.1132` | `1.1132361633642431` | `5.408393624696297e-18` | `0.9999999999999993` |
| `d161_margin` | `-0.0827` | `-0.08265895307700136` | `0.10669652401083232` | `0.27193535997258245` |
| `d161_own_sim` | `-0.2260` | `-0.22601089102397895` | `0.6085629063923164` | `0.2501446542934648` |

#### Discovery Fold 2

- **Selected `C`:** `10.0` (inner-LOFO `PR-AUC`: `0.2670` / `0.26700823291053877`; grid: `C=0.1`: `0.25238696548801864`, `C=1.0`: `0.2655672885075481`, `C=10.0`: `0.26700823291053877`)
- **Solver:** `converged = true`, `iters = 7`, intercept `b = -3.1925` (`-3.1925319996259556`)
- **OOF thresholds:** `tau_r50 = -1.8239` (`-1.8238645840335967`), `tau_1ff = -0.6025` (`-0.6024604985000432`)

| Feature | Weight `w` (4 dec) | Weight `w` (unrounded) | Train `mean` (unrounded) | Train `std` (unrounded) |
| --- | ---: | ---: | ---: | ---: |
| `bge_centered_margin` | `-0.0485` | `-0.048536727491183984` | `-0.016766809398921126` | `0.20168314913952493` |
| `bge_centered_own_sim` | `-0.0290` | `-0.028980097401299088` | `0.287484061116153` | `0.1803267885220644` |
| `bge_centered_margin_sec_z` | `+1.1353` | `1.1353489941267467` | `5.749444587806065e-18` | `0.9999999999999997` |
| `d161_margin` | `-0.0133` | `-0.013294414845084533` | `0.08836337834275186` | `0.28996700488927807` |
| `d161_own_sim` | `-0.0799` | `-0.079869860689499` | `0.6075797448012822` | `0.266702511967227` |

#### Discovery Fold 3

- **Selected `C`:** `10.0` (inner-LOFO `PR-AUC`: `0.2146` / `0.21464953828331768`; grid: `C=0.1`: `0.20590140634694812`, `C=1.0`: `0.21250121794034718`, `C=10.0`: `0.21464953828331768`)
- **Solver:** `converged = true`, `iters = 8`, intercept `b = -3.3058` (`-3.3058057131362046`)
- **OOF thresholds:** `tau_r50 = -1.9759` (`-1.9758916793860746`), `tau_1ff = -0.8841` (`-0.8840528866568849`)

| Feature | Weight `w` (4 dec) | Weight `w` (unrounded) | Train `mean` (unrounded) | Train `std` (unrounded) |
| --- | ---: | ---: | ---: | ---: |
| `bge_centered_margin` | `-0.1135` | `-0.11347908485995446` | `-0.002735795256552314` | `0.20020877958455763` |
| `bge_centered_own_sim` | `-0.0557` | `-0.05566768148653257` | `0.28210346593914387` | `0.18665099727337245` |
| `bge_centered_margin_sec_z` | `+1.1177` | `1.1176559460273343` | `4.8465677712011684e-18` | `0.999999999999999` |
| `d161_margin` | `-0.0534` | `-0.05342070370224405` | `0.10814394276510961` | `0.2856746524729313` |
| `d161_own_sim` | `-0.0940` | `-0.09403814163749133` | `0.616134502825816` | `0.26243388297302206` |

#### Discovery Fold 4

- **Selected `C`:** `10.0` (inner-LOFO `PR-AUC`: `0.2771` / `0.2770594657083515`; grid: `C=0.1`: `0.2631001239614951`, `C=1.0`: `0.27473838319358485`, `C=10.0`: `0.2770594657083515`)
- **Solver:** `converged = true`, `iters = 8`, intercept `b = -3.3501` (`-3.350051225154591`)
- **OOF thresholds:** `tau_r50 = -1.7968` (`-1.7967883644546232`), `tau_1ff = -0.5705` (`-0.5705147126870744`)

| Feature | Weight `w` (4 dec) | Weight `w` (unrounded) | Train `mean` (unrounded) | Train `std` (unrounded) |
| --- | ---: | ---: | ---: | ---: |
| `bge_centered_margin` | `+0.0397` | `0.03968764870017519` | `-0.011360601209315771` | `0.19943227916839948` |
| `bge_centered_own_sim` | `-0.0492` | `-0.04915484378505724` | `0.28807526418199375` | `0.1788530467387962` |
| `bge_centered_margin_sec_z` | `+1.1147` | `1.1146687838756686` | `6.674531990056866e-18` | `0.9999999999999987` |
| `d161_margin` | `-0.1046` | `-0.10460267644083811` | `0.09959841861968294` | `0.28734457766457955` |
| `d161_own_sim` | `-0.1673` | `-0.16726968254794794` | `0.6067045574968821` | `0.26587731605362463` |

### All-24-doc Discovery fit frozen-transferred to Public OOD-01 (`public_ood.fast_oof_logistic_frozen_transfer_fit`)

#### All-24-doc Discovery fit -> Public OOD-01

- **Selected `C`:** `10.0` (inner-LOFO `PR-AUC`: `0.2654` / `0.26537585641022027`; grid: `C=0.1`: `0.25372067804351317`, `C=1.0`: `0.264364212661504`, `C=10.0`: `0.26537585641022027`)
- **Solver:** `converged = true`, `iters = 8`, intercept `b = -3.3218` (`-3.3218103352097548`)
- **OOF thresholds:** `tau_r50 = -1.8649` (`-1.8648594373383114`), `tau_1ff = -0.6954` (`-0.6953722690896016`)

| Feature | Weight `w` (4 dec) | Weight `w` (unrounded) | Train `mean` (unrounded) | Train `std` (unrounded) |
| --- | ---: | ---: | ---: | ---: |
| `bge_centered_margin` | `-0.0967` | `-0.09667832444554085` | `-0.01087736078015482` | `0.20185266673817878` |
| `bge_centered_own_sim` | `-0.0839` | `-0.08392491899591561` | `0.2810403635986771` | `0.1808131992387879` |
| `bge_centered_margin_sec_z` | `+1.1717` | `1.1717067632523726` | `4.923383701220207e-18` | `0.999999999999999` |
| `d161_margin` | `-0.0611` | `-0.06108313355973007` | `0.10051700601391474` | `0.28713664236320763` |
| `d161_own_sim` | `-0.1383` | `-0.13828758673130845` | `0.6074273181686779` | `0.2638721920349327` |

## 5. Artifact SHA-256 digests and provenance

All private artifacts live under `/work/embed-write/output/moves/mv145-r313/` (strictly `2` files):

```text
a921b53a0eb85121ecf6880fe065126f86e0d6f6811d5e20e8018d77f2191e95  /work/embed-write/output/moves/mv145-r313/freeze.json
9b999b8b73a430f0e02ec897a972c2038e940c63d6ea4a93792d634e9f79fe99  /work/embed-write/output/moves/mv145-r313/results.json
```

- **`freeze.json` integrity:** unchanged from Step 1 (`a921b53a0eb85121ecf6880fe065126f86e0d6f6811d5e20e8018d77f2191e95`), verified before `run` (lease `625f7d3411`) and after `run` with `--allow-step2` (lease `f4094e6491`).
- **Code closure (`11` files):** identical to Step 1 (`docs/discovery/mv145-operational-placement-flagging-r313.md` §6); zero code, test, or freeze files modified in Step 2.

## 6. Limits, residuals, and next steps

- **Unaudited until D-023 clean-room audit:** this Step 2 results record awaits an independent D-023 clean-room audit recomputing metrics and verifying every figure against `/work/embed-write/output/moves/mv145-r313/results.json`.
- **LLM-built and provisional (D-179):** no person judged a sentence, not a `G-05` pass, unwired by design, changes no flag, gate, or default, pure CPU (`$0.00` USD), locked `test_half` (`29` docs) and `MV-33` (`7` docs) untouched.
