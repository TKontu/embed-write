# MV-144 step 2: Stage-1 document-centered BGE-M3, MV-137 128-dim PCA preservation, and centered hybrid placement results on Discovery CV and Public OOD-01

> **Disclaimer (D-034, D-023, D-039, D-050, D-102, D-161, D-171, D-176, D-177, D-178):** strictly **LLM-built and provisional**, pure CPU only, `$0.00` USD, zero GPU/LLM/network calls. Both discovery (`MV-134` `table-discovery.jsonl`) and public OOD-01 (`MV-134` `table-public.jsonl`) reference roles are two local language models agreeing, student 9-head role+mark predictions come from `MV-135` OOF (discovery) and the `MV-141`-cleared `MV-135` production serve bundle (public OOD-01), and `BGE-M3` embeddings come from `MV-92` (`bge_m3_indep`) and `public-ood-rd04` (`ood_bge_vectors.npz`). **No person judged a sentence**, this is **not a `G-05` pass**, it is **unwired by design**, and it changes no flag, gate, or default. Locked private `test_half` (`29` documents) and `MV-33` (`7` documents) were never opened: only their document IDs were compared (`0` overlap). Zero corpus document IDs or corpus text appear in this record. **Unaudited** until the independent D-023 clean-room audit completes.

- **Row, rulings, and lane:** `MV-144` (`docs/todo-09-corpus.md`), `D-178` (`docs/decisions.md`), under `D-034`, `D-023`, `D-039`, `D-050`, `D-069`, `D-081`, `D-102`, `D-161`, `D-171`, `D-176`, `D-177`; lane `R313/A675`, pinned base `dd5d185166ba60472f44f2ac66670d5e0db3126f`, executed on 2026-12-22 (UTC).
- **Frozen preregistration (Step 1, unchanged):** `docs/discovery/mv144-centered-pca-placement-r313.md` (`PR #1751`, merge `7bd7c108`), frozen module `experiments/d178_mv144_centered_pca_placement.py` (SHA-256 `d4f523e0d48ca00f64f99913a2e646ac2e0b8cc5f76e48ea280caebfc41ac7d7`; zero code, test, or freeze mutations).
- **Population and isolation (verified by `verify-freeze` and `verify-freeze --allow-step2`, both `ok: true`):**
  - Discovery CV (`discovery_cv`): `24` private discovery documents, `327` total sections (`6,037` evaluated sentences; `100.0%` `BGE-M3` alignment), `191` `MV-142` Part B teacher-agreed eligible multi-paragraph sections, `897` eligible paragraphs, `3,157` eligible sentences.
  - Public OOD-01 (`public_ood`): `40` public OOD-01 documents, `259` total sections (`3,360` evaluated sentences; `100.0%` `BGE-M3` alignment), `181` `MV-142` Part B teacher-agreed eligible multi-paragraph sections, `506` eligible paragraphs, `1,657` eligible sentences.
  - Isolation: `discovery_public_overlap = 0`, `test_half_docs_checked = 29` (`test_half_overlap = 0`), `mv33_docs_checked = 7` (`mv33_overlap = 0`).
- **Bootstrap, PCA, grid, and seeds:** `2,000` whole-document cluster bootstrap draws (linear 2.5%–97.5% quantiles), `pca_dims = [64, 128, 256]`, `pca_primary_dim = 128`, `pca_noninferiority_margin = -0.015`, `w_grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]`, deterministic seeds `144100`–`144102` (Discovery CV) and `144200`–`144202` (Public OOD-01); `2,000 / 2,000` valid draws on every metric.
- **Compute, leases, and thread caps (`D-069`, `D-081`, `D-089`):** pure CPU (`$0.00` USD, `cloud_spend_usd = 0.0`), `LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none`, thread caps `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`, no GPU or llama-swap model loaded (`D-089` unload N/A):
  - `verify-freeze` (pre-run): lease `cec976d175` (`cpu:2`, `-e 5m`, `ok: true`, wall time `5 s`).
  - `run` (Step 2 evaluation): lease `f1dbd5b09b` (`cpu:2`, `-e 15m`, exit `0`, wall time `43 s`).
  - `verify-freeze --allow-step2` (post-run): lease `318d57c5bb` (`cpu:2`, `-e 5m`, `ok: true`, wall time `6 s`).

## 1. Frozen verdicts and deterministic threshold checks (D-178 verbatim)

- **`centered_over_raw_verdict`:** **`centering_improves_placement`**
- **`pca128_preservation_verdict`:** **`pca128_inconclusive`**
- **`hybrid_over_centered_verdict`:** **`partial_hybrid_gain`**
- **No flag, gate, or default changes under any verdict.**

Evaluated deterministically in strict priority order by `evaluate_verdicts` from unrounded figures in `output/moves/mv144-r313/results.json`:

| Axis | Check | Frozen rule | Observed (4 dec) | Observed (unrounded) | Status |
| --- | --- | --- | ---: | ---: | --- |
| `centered_over_raw_verdict` | Discovery CV `Δ_home_pair_acc(bge_centered - bge_only)` CI lo / hi | P1: lo `> 0.0` (both); P2: hi `< 0.0` | `+0.0449` / `+0.0699` | `0.04491928751547949` / `0.06987300886287874` | Pass P1 (`lo > 0.0`) |
| `centered_over_raw_verdict` | Public OOD-01 `Δ_home_pair_acc(bge_centered - bge_only)` CI lo / hi | P1: lo `> 0.0` (both); P2: hi `< 0.0` | `+0.0880` / `+0.1338` | `0.08802261685076952` / `0.1338321410017363` | Pass P1 (`lo > 0.0`) |
| `centered_over_raw_verdict` | Discovery CV `Δ_intruder_auc(bge_centered - bge_only)` CI lo / hi | P1: hi `>= 0.0` (no harm); P2: hi `< 0.0` | `-0.0098` / `+0.0409` | `-0.009777909656282816` / `0.04086228039637123` | Pass P1 (`hi >= 0.0`) |
| `centered_over_raw_verdict` | Public OOD-01 `Δ_intruder_auc(bge_centered - bge_only)` CI lo / hi | P1: hi `>= 0.0` (no harm); P2: hi `< 0.0` | `+0.0126` / `+0.0845` | `0.01264716717130016` / `0.08447826414617295` | Pass P1 (`lo > 0.0`) -> **`centering_improves_placement`** |
| `pca128_preservation_verdict` | Discovery CV `Δ_home_pair_acc(bge_centered_pca128 - bge_centered)` CI lo / hi | P1: lo `>= -0.015` (all 4); P2: hi `< -0.015` | `-0.0218` / `-0.0103` | `-0.021767057805269267` / `-0.010252161170254523` | Fail P1 (`lo < -0.015`), no P2 (`hi >= -0.015`) |
| `pca128_preservation_verdict` | Public OOD-01 `Δ_home_pair_acc(bge_centered_pca128 - bge_centered)` CI lo / hi | P1: lo `>= -0.015` (all 4); P2: hi `< -0.015` | `-0.0283` / `+0.0019` | `-0.0283198833002405` / `0.0018709017623644072` | Fail P1 (`lo < -0.015`), no P2 (`hi >= -0.015`) |
| `pca128_preservation_verdict` | Discovery CV `Δ_intruder_auc(bge_centered_pca128 - bge_centered)` CI lo / hi | P1: lo `>= -0.015` (all 4); P2: hi `< -0.015` | `-0.0429` / `-0.0008` | `-0.04289354113565543` / `-0.000807338224546047` | Fail P1 (`lo < -0.015`), no P2 (`hi >= -0.015`) |
| `pca128_preservation_verdict` | Public OOD-01 `Δ_intruder_auc(bge_centered_pca128 - bge_centered)` CI lo / hi | P1: lo `>= -0.015` (all 4); P2: hi `< -0.015` | `-0.0354` / `+0.0173` | `-0.035389723305052495` / `0.017259824813103414` | Fail P1 (`lo < -0.015`), no P2 (`hi >= -0.015`) -> **`pca128_inconclusive`** |
| `hybrid_over_centered_verdict` | Discovery CV `Δ_home_pair_acc(hybrid_centered_plus_d161 - bge_centered)` CI lo / hi | P1: lo `> 0.0` (all 4); P2: Discovery or both `> 0.0`, no hi `< 0.0` | `-0.0048` / `+0.0017` | `-0.004768115584234109` / `0.0016972390084438193` | Crosses 0 (no harm: `hi >= 0.0`) |
| `hybrid_over_centered_verdict` | Discovery CV `Δ_intruder_auc(hybrid_centered_plus_d161 - bge_centered)` CI lo / hi | P1: lo `> 0.0` (all 4); P2: Discovery or both `> 0.0`, no hi `< 0.0` | `+0.0015` / `+0.0251` | `0.0014535347902497277` / `0.02510137641474999` | Positive on Discovery (`lo > 0.0`) |
| `hybrid_over_centered_verdict` | Public OOD-01 `Δ_home_pair_acc(hybrid_centered_plus_d161 - bge_centered)` CI lo / hi | P1: lo `> 0.0` (all 4); P3: hi `< 0.0` | `-0.0077` / `+0.0026` | `-0.007709666817236269` / `0.0025600113798008584` | Crosses 0 (no harm: `hi >= 0.0`) |
| `hybrid_over_centered_verdict` | Public OOD-01 `Δ_intruder_auc(hybrid_centered_plus_d161 - bge_centered)` CI lo / hi | P1: lo `> 0.0` (all 4); P3: hi `< 0.0` | `-0.0156` / `+0.0210` | `-0.015604478207165757` / `0.02102544063109628` | Crosses 0 (no harm: `hi >= 0.0`) -> **`partial_hybrid_gain`** |

**Key reading of the frozen verdicts:**

- **Document-mean centering over raw BGE-M3 (`centering_improves_placement`):** `bge_centered - bge_only` clears `ci_lo > 0.0` on `home_pair_acc` on both Discovery CV (`+0.0573 [+0.0449, +0.0699]`) and Public OOD-01 (`+0.1124 [+0.0880, +0.1338]`), and also clears `ci_lo > 0.0` on Public OOD-01 `intruder_auc` (`+0.0468 [+0.0126, +0.0845]`) with non-negative Discovery CV `intruder_auc` (`+0.0109 [-0.0098, +0.0409]`).
- **128-dim centered PCA preservation (`pca128_inconclusive`):** Relative to full `1,024`-dim `bge_centered`, `bge_centered_pca128` drops slightly on both splits (`Discovery CV Δ_home_pair_acc = -0.0161 [-0.0218, -0.0103]`, `Δ_intruder_auc = -0.0249 [-0.0429, -0.0008]`; `Public OOD-01 Δ_home_pair_acc = -0.0115 [-0.0283, +0.0019]`, `Δ_intruder_auc = -0.0092 [-0.0354, +0.0173]`). Every lower 95% CI falls below `-0.015` (so P1 non-inferiority fails), while every upper 95% CI stays above `-0.015` (so P2 `pca128_loses_placement` does not fire). Relative to raw `bge_only`, `bge_centered_pca128` still gains strongly on `home_pair_acc` on both splits (`Discovery CV +0.0412 [+0.0277, +0.0525]`, `Public OOD-01 +0.1009 [+0.0796, +0.1202]`) and on Public OOD-01 `intruder_auc` (`+0.0376 [+0.0009, +0.0746]`). Descriptively, `bge_centered_pca256` recovers most of the gap to `1,024`-dim `bge_centered` (`0.8247` vs `0.8288` on Discovery CV `home_pair_acc`; `0.6980` vs `0.7007` on Public OOD-01 `home_pair_acc`).
- **Centered hybrid over `bge_centered` (`partial_hybrid_gain`):** Blending frozen `D-161` `roles_plus_marks` with `bge_centered` (`w = 0.1` on 4 of 5 Discovery folds and on the all-24-doc fit transferred to Public OOD-01; `w = 0.3` on fold 3) improves Discovery CV `intruder_auc` (`+0.0093 [+0.0015, +0.0251]`) with no primary metric harmed on either split, while `home_pair_acc` on Discovery CV (`-0.0014 [-0.0048, +0.0017]`) and both primary metrics on Public OOD-01 (`Δ_home_pair_acc = -0.0024 [-0.0077, +0.0026]`, `Δ_intruder_auc = +0.0029 [-0.0156, +0.0210]`) span zero.

## 2. Discovery 5-fold CV (`discovery_cv`)

Eligible `MV-142` Part B teacher-agreed multi-paragraph population: `docs = 24`, `eligible_sections = 191`, `eligible_paragraphs = 897`, `eligible_sentences = 3,157`.

### Primary arms and descriptive contrasts

| Arm | Role | Metric | Tier | Estimate (4 dec) | 95% CI (4 dec) | Unrounded estimate | Unrounded CI lo | Unrounded CI hi | `n` | Docs | Draws |
| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bge_only` | Primary (Arm A) | `home_pair_acc` | Primary | `0.7715` | `[0.7383, 0.8013]` | `0.7715376226826608` | `0.7383499866943307` | `0.8012970394020816` | `22,008` | `24` | `2000` |
| `bge_only` | Primary (Arm A) | `intruder_auc` | Primary | `0.7568` | `[0.6972, 0.8098]` | `0.7567885285162772` | `0.6971623763141621` | `0.8098253531472175` | `191` | `24` | `2000` |
| `bge_only` | Primary (Arm A) | `home_top1_acc` | Descriptive | `0.5055` | `[0.4683, 0.5340]` | `0.5055432372505543` | `0.46832282366071426` | `0.5340338405476516` | `3,157` | `24` | `2000` |
| `bge_only` | Primary (Arm A) | `intruder_top1` | Descriptive | `0.5864` | `[0.4896, 0.6463]` | `0.5863874345549738` | `0.489640070475711` | `0.6463074749550474` | `191` | `24` | `2000` |
| `bge_centered` | Primary (Arm B) | `home_pair_acc` | Primary | `0.8288` | `[0.8012, 0.8528]` | `0.8287895310796074` | `0.801224289893426` | `0.852838468594504` | `22,008` | `24` | `2000` |
| `bge_centered` | Primary (Arm B) | `intruder_auc` | Primary | `0.7677` | `[0.7141, 0.8194]` | `0.7676678905736498` | `0.714079211547678` | `0.8193937499999999` | `191` | `24` | `2000` |
| `bge_centered` | Primary (Arm B) | `home_top1_acc` | Descriptive | `0.5461` | `[0.5066, 0.5754]` | `0.5460880582831802` | `0.506574008508945` | `0.5754331253324187` | `3,157` | `24` | `2000` |
| `bge_centered` | Primary (Arm B) | `intruder_top1` | Descriptive | `0.6126` | `[0.5448, 0.6667]` | `0.612565445026178` | `0.5447746025967722` | `0.6666666666666666` | `191` | `24` | `2000` |
| `bge_centered_pca128` | Primary (Arm C) | `home_pair_acc` | Primary | `0.8127` | `[0.7822, 0.8401]` | `0.8127044711014176` | `0.7821761099992717` | `0.8401463993073259` | `22,008` | `24` | `2000` |
| `bge_centered_pca128` | Primary (Arm C) | `intruder_auc` | Primary | `0.7428` | `[0.6793, 0.8049]` | `0.7427568504793637` | `0.6793260161855774` | `0.8049499600359417` | `191` | `24` | `2000` |
| `bge_centered_pca128` | Primary (Arm C) | `home_top1_acc` | Descriptive | `0.5252` | `[0.4803, 0.5588]` | `0.5251821349382325` | `0.4803434171574098` | `0.5587867796591606` | `3,157` | `24` | `2000` |
| `bge_centered_pca128` | Primary (Arm C) | `intruder_top1` | Descriptive | `0.5550` | `[0.5026, 0.6219]` | `0.5549738219895288` | `0.5025887208061031` | `0.6218537021107655` | `191` | `24` | `2000` |
| `hybrid_centered_plus_d161` | Primary (Arm D) | `home_pair_acc` | Primary | `0.8274` | `[0.7995, 0.8505]` | `0.8273809523809523` | `0.7995273130763261` | `0.8505265698225996` | `22,008` | `24` | `2000` |
| `hybrid_centered_plus_d161` | Primary (Arm D) | `intruder_auc` | Primary | `0.7769` | `[0.7268, 0.8311]` | `0.7769214206386982` | `0.726773003202532` | `0.8310928096265724` | `191` | `24` | `2000` |
| `hybrid_centered_plus_d161` | Primary (Arm D) | `home_top1_acc` | Descriptive | `0.5562` | `[0.5207, 0.5841]` | `0.5562242635413367` | `0.5207355606758832` | `0.5840874179923804` | `3,157` | `24` | `2000` |
| `hybrid_centered_plus_d161` | Primary (Arm D) | `intruder_top1` | Descriptive | `0.6073` | `[0.5563, 0.6596]` | `0.6073298429319371` | `0.5563184663536777` | `0.6595788823165886` | `191` | `24` | `2000` |
| `bge_centered_pca64` | Descriptive | `home_pair_acc` | Primary | `0.7897` | `[0.7597, 0.8180]` | `0.7897128316975646` | `0.7597166501667613` | `0.8179889821561231` | `22,008` | `24` | `2000` |
| `bge_centered_pca64` | Descriptive | `intruder_auc` | Primary | `0.7460` | `[0.7002, 0.7964]` | `0.7460022816043758` | `0.7002373257686308` | `0.7963689963496166` | `191` | `24` | `2000` |
| `bge_centered_pca64` | Descriptive | `home_top1_acc` | Descriptive | `0.4881` | `[0.4373, 0.5251]` | `0.48812163446309786` | `0.4373295343853497` | `0.525068126100661` | `3,157` | `24` | `2000` |
| `bge_centered_pca64` | Descriptive | `intruder_top1` | Descriptive | `0.5497` | `[0.5020, 0.6207]` | `0.5497382198952879` | `0.5019710470816632` | `0.6206987295825771` | `191` | `24` | `2000` |
| `bge_centered_pca256` | Descriptive | `home_pair_acc` | Primary | `0.8247` | `[0.7962, 0.8491]` | `0.8247455470737913` | `0.7961541607453599` | `0.849088631902838` | `22,008` | `24` | `2000` |
| `bge_centered_pca256` | Descriptive | `intruder_auc` | Primary | `0.7561` | `[0.7037, 0.8080]` | `0.7561495659663199` | `0.703679265105462` | `0.8080292084771684` | `191` | `24` | `2000` |
| `bge_centered_pca256` | Descriptive | `home_top1_acc` | Descriptive | `0.5436` | `[0.5043, 0.5730]` | `0.5435540069686411` | `0.5043141886818606` | `0.5730133637548892` | `3,157` | `24` | `2000` |
| `bge_centered_pca256` | Descriptive | `intruder_top1` | Descriptive | `0.5812` | `[0.5229, 0.6373]` | `0.581151832460733` | `0.5229305671392828` | `0.6372592019263845` | `191` | `24` | `2000` |
| `hybrid_pca128_plus_d161` | Descriptive | `home_pair_acc` | Primary | `0.8060` | `[0.7778, 0.8291]` | `0.8060250817884406` | `0.7778176442357265` | `0.8290998196660516` | `22,008` | `24` | `2000` |
| `hybrid_pca128_plus_d161` | Descriptive | `intruder_auc` | Primary | `0.7608` | `[0.7124, 0.8146]` | `0.7607902132771243` | `0.7124177551375827` | `0.8145772702104097` | `191` | `24` | `2000` |
| `hybrid_pca128_plus_d161` | Descriptive | `home_top1_acc` | Descriptive | `0.5233` | `[0.4790, 0.5546]` | `0.5232815964523282` | `0.4789944136474342` | `0.5545866526044854` | `3,157` | `24` | `2000` |
| `hybrid_pca128_plus_d161` | Descriptive | `intruder_top1` | Descriptive | `0.5654` | `[0.5049, 0.6531]` | `0.5654450261780105` | `0.5048543689320388` | `0.6530927185689088` | `191` | `24` | `2000` |
| `hybrid_centered_plus_roles` | Descriptive | `home_pair_acc` | Primary | `0.8290` | `[0.8035, 0.8510]` | `0.8290167211922937` | `0.803483389258098` | `0.850980931124499` | `22,008` | `24` | `2000` |
| `hybrid_centered_plus_roles` | Descriptive | `intruder_auc` | Primary | `0.7718` | `[0.7169, 0.8263]` | `0.7718206749620362` | `0.7169354294254324` | `0.826269552068615` | `191` | `24` | `2000` |
| `hybrid_centered_plus_roles` | Descriptive | `home_top1_acc` | Descriptive | `0.5508` | `[0.5115, 0.5800]` | `0.5508394044979411` | `0.5114706891746211` | `0.5800023215322112` | `3,157` | `24` | `2000` |
| `hybrid_centered_plus_roles` | Descriptive | `intruder_top1` | Descriptive | `0.6073` | `[0.5465, 0.6689]` | `0.6073298429319371` | `0.5465086310237353` | `0.6688802590572652` | `191` | `24` | `2000` |
| `roles_only` | Descriptive | `home_pair_acc` | Primary | `0.6551` | `[0.6315, 0.6749]` | `0.6551254089422028` | `0.6315176704747648` | `0.6749083525942556` | `22,008` | `24` | `2000` |
| `roles_only` | Descriptive | `intruder_auc` | Primary | `0.6587` | `[0.6267, 0.7037]` | `0.6587135377711293` | `0.6267247948797839` | `0.7037251245847175` | `191` | `24` | `2000` |
| `roles_only` | Descriptive | `home_top1_acc` | Descriptive | `0.3415` | `[0.2771, 0.3861]` | `0.34146341463414637` | `0.27710756192959585` | `0.38611101979451573` | `3,157` | `24` | `2000` |
| `roles_only` | Descriptive | `intruder_top1` | Descriptive | `0.4346` | `[0.3770, 0.5136]` | `0.43455497382198954` | `0.37695382397773214` | `0.5136394912427023` | `191` | `24` | `2000` |
| `roles_plus_marks` | Descriptive | `home_pair_acc` | Primary | `0.6574` | `[0.6275, 0.6814]` | `0.6573973100690658` | `0.6275133558872387` | `0.6813584146521646` | `22,008` | `24` | `2000` |
| `roles_plus_marks` | Descriptive | `intruder_auc` | Primary | `0.6886` | `[0.6661, 0.7373]` | `0.6885513700958728` | `0.6660591256228049` | `0.7372798987776928` | `191` | `24` | `2000` |
| `roles_plus_marks` | Descriptive | `home_top1_acc` | Descriptive | `0.3519` | `[0.2911, 0.3969]` | `0.3519163763066202` | `0.291111685071738` | `0.3969200302294762` | `3,157` | `24` | `2000` |
| `roles_plus_marks` | Descriptive | `intruder_top1` | Descriptive | `0.4503` | `[0.3901, 0.5294]` | `0.450261780104712` | `0.3901339131720298` | `0.5294205182072829` | `191` | `24` | `2000` |

### Paired whole-document cluster bootstrap deltas

| Contrast | Metric | Tier | Delta (4 dec) | 95% CI (4 dec) | Unrounded delta | Unrounded CI lo | Unrounded CI hi | `n` | Docs | Draws |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bge_centered - bge_only` | `home_pair_acc` | Primary | `+0.0573` | `[+0.0449, +0.0699]` | `0.057251908396946605` | `0.04491928751547949` | `0.06987300886287874` | `22,008` | `24` | `2000` |
| `bge_centered - bge_only` | `intruder_auc` | Primary | `+0.0109` | `[-0.0098, +0.0409]` | `0.01087936205737261` | `-0.009777909656282816` | `0.04086228039637123` | `191` | `24` | `2000` |
| `bge_centered - bge_only` | `home_top1_acc` | Descriptive | `+0.0405` | `[+0.0302, +0.0517]` | `0.04054482103262591` | `0.030163181783701722` | `0.0517253916671682` | `3,157` | `24` | `2000` |
| `bge_centered - bge_only` | `intruder_top1` | Descriptive | `+0.0262` | `[+0.0000, +0.0783]` | `0.02617801047120427` | `0.0` | `0.07826086956521738` | `191` | `24` | `2000` |
| `bge_centered_pca128 - bge_centered` | `home_pair_acc` | Primary | `-0.0161` | `[-0.0218, -0.0103]` | `-0.016085059978189764` | `-0.021767057805269267` | `-0.010252161170254523` | `22,008` | `24` | `2000` |
| `bge_centered_pca128 - bge_centered` | `intruder_auc` | Primary | `-0.0249` | `[-0.0429, -0.0008]` | `-0.02491104009428613` | `-0.04289354113565543` | `-0.000807338224546047` | `191` | `24` | `2000` |
| `bge_centered_pca128 - bge_centered` | `home_top1_acc` | Descriptive | `-0.0209` | `[-0.0345, -0.0085]` | `-0.020905923344947674` | `-0.03448588080205377` | `-0.008463148832212358` | `3,157` | `24` | `2000` |
| `bge_centered_pca128 - bge_centered` | `intruder_top1` | Descriptive | `-0.0576` | `[-0.0833, -0.0085]` | `-0.05759162303664922` | `-0.08333333333333326` | `-0.008545197740113083` | `191` | `24` | `2000` |
| `bge_centered_pca128 - bge_only` | `home_pair_acc` | Primary | `+0.0412` | `[+0.0277, +0.0525]` | `0.04116684841875684` | `0.027674038029708574` | `0.052482129410084` | `22,008` | `24` | `2000` |
| `bge_centered_pca128 - bge_only` | `intruder_auc` | Primary | `-0.0140` | `[-0.0409, +0.0323]` | `-0.01403167803691352` | `-0.04087040003559809` | `0.032260888539926286` | `191` | `24` | `2000` |
| `bge_centered_pca128 - bge_only` | `home_top1_acc` | Descriptive | `+0.0196` | `[+0.0052, +0.0326]` | `0.019638897687678236` | `0.005197605101749421` | `0.03259299516908215` | `3,157` | `24` | `2000` |
| `bge_centered_pca128 - bge_only` | `intruder_top1` | Descriptive | `-0.0314` | `[-0.0702, +0.0577]` | `-0.03141361256544495` | `-0.07017984660142819` | `0.05772058823529398` | `191` | `24` | `2000` |
| `hybrid_centered_plus_d161 - bge_centered` | `home_pair_acc` | Primary | `-0.0014` | `[-0.0048, +0.0017]` | `-0.001408578698655072` | `-0.004768115584234109` | `0.0016972390084438193` | `22,008` | `24` | `2000` |
| `hybrid_centered_plus_d161 - bge_centered` | `intruder_auc` | Primary | `+0.0093` | `[+0.0015, +0.0251]` | `0.009253530065048365` | `0.0014535347902497277` | `0.02510137641474999` | `191` | `24` | `2000` |
| `hybrid_centered_plus_d161 - bge_centered` | `home_top1_acc` | Descriptive | `+0.0101` | `[+0.0039, +0.0178]` | `0.010136205258156505` | `0.0038545680980901554` | `0.017836625932982762` | `3,157` | `24` | `2000` |
| `hybrid_centered_plus_d161 - bge_centered` | `intruder_top1` | Descriptive | `-0.0052` | `[-0.0492, +0.0395]` | `-0.005235602094240899` | `-0.04919127768739827` | `0.03949490662139209` | `191` | `24` | `2000` |
| `hybrid_pca128_plus_d161 - bge_centered_pca128` | `home_pair_acc` | Primary | `-0.0067` | `[-0.0130, -0.0015]` | `-0.006679389312977069` | `-0.012963338597936613` | `-0.0014926323329214743` | `22,008` | `24` | `2000` |
| `hybrid_pca128_plus_d161 - bge_centered_pca128` | `intruder_auc` | Primary | `+0.0180` | `[-0.0146, +0.0467]` | `0.018033362797760577` | `-0.014562183105113678` | `0.04673253501211092` | `191` | `24` | `2000` |
| `hybrid_pca128_plus_d161 - bge_centered_pca128` | `home_top1_acc` | Descriptive | `-0.0019` | `[-0.0129, +0.0100]` | `-0.001900538485904324` | `-0.012883079595500483` | `0.009982772042438876` | `3,157` | `24` | `2000` |
| `hybrid_pca128_plus_d161 - bge_centered_pca128` | `intruder_top1` | Descriptive | `+0.0105` | `[-0.0581, +0.0706]` | `0.010471204188481686` | `-0.0580834914611005` | `0.07059344091618953` | `191` | `24` | `2000` |

## 3. Public OOD-01 (`public_ood`)

Eligible `MV-142` Part B teacher-agreed multi-paragraph population: `docs = 40`, `eligible_sections = 181`, `eligible_paragraphs = 506`, `eligible_sentences = 1,657`.

### Primary arms and descriptive contrasts

| Arm | Role | Metric | Tier | Estimate (4 dec) | 95% CI (4 dec) | Unrounded estimate | Unrounded CI lo | Unrounded CI hi | `n` | Docs | Draws |
| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bge_only` | Primary (Arm A) | `home_pair_acc` | Primary | `0.5883` | `[0.5563, 0.6231]` | `0.5882874889086069` | `0.5563411994302313` | `0.6231285938799751` | `3,381` | `40` | `2000` |
| `bge_only` | Primary (Arm A) | `intruder_auc` | Primary | `0.6743` | `[0.6256, 0.7249]` | `0.674252389722003` | `0.6256481105699855` | `0.7248523470690957` | `181` | `40` | `2000` |
| `bge_only` | Primary (Arm A) | `home_top1_acc` | Descriptive | `0.5094` | `[0.4631, 0.5576]` | `0.5093542546771274` | `0.46313334595813865` | `0.557620139645122` | `1,657` | `40` | `2000` |
| `bge_only` | Primary (Arm A) | `intruder_top1` | Descriptive | `0.4365` | `[0.3614, 0.5114]` | `0.43646408839779005` | `0.3614410521667823` | `0.5113669017763846` | `181` | `40` | `2000` |
| `bge_centered` | Primary (Arm B) | `home_pair_acc` | Primary | `0.7007` | `[0.6749, 0.7259]` | `0.7006802721088435` | `0.674896261671867` | `0.7259114509342559` | `3,381` | `40` | `2000` |
| `bge_centered` | Primary (Arm B) | `intruder_auc` | Primary | `0.7211` | `[0.6639, 0.7751]` | `0.7210887485749364` | `0.6638531516885747` | `0.7750986848986001` | `181` | `40` | `2000` |
| `bge_centered` | Primary (Arm B) | `home_top1_acc` | Descriptive | `0.5854` | `[0.5454, 0.6260]` | `0.5853952926976463` | `0.5453913704427368` | `0.6260143777440135` | `1,657` | `40` | `2000` |
| `bge_centered` | Primary (Arm B) | `intruder_top1` | Descriptive | `0.5580` | `[0.4745, 0.6400]` | `0.5580110497237569` | `0.47448469387755104` | `0.6400112359550562` | `181` | `40` | `2000` |
| `bge_centered_pca128` | Primary (Arm C) | `home_pair_acc` | Primary | `0.6891` | `[0.6612, 0.7174]` | `0.689145223306714` | `0.6612266800854298` | `0.7174367432336036` | `3,381` | `40` | `2000` |
| `bge_centered_pca128` | Primary (Arm C) | `intruder_auc` | Primary | `0.7119` | `[0.6600, 0.7608]` | `0.7118806454441815` | `0.6599540275850548` | `0.7607986552346226` | `181` | `40` | `2000` |
| `bge_centered_pca128` | Primary (Arm C) | `home_top1_acc` | Descriptive | `0.5745` | `[0.5292, 0.6226]` | `0.5745322872661436` | `0.5291955229138652` | `0.6226199043447166` | `1,657` | `40` | `2000` |
| `bge_centered_pca128` | Primary (Arm C) | `intruder_top1` | Descriptive | `0.5304` | `[0.4438, 0.6150]` | `0.5303867403314917` | `0.44380580018220467` | `0.6149835458658988` | `181` | `40` | `2000` |
| `hybrid_centered_plus_d161` | Primary (Arm D) | `home_pair_acc` | Primary | `0.6983` | `[0.6710, 0.7242]` | `0.6983141082519965` | `0.6710142593419991` | `0.7241937422637448` | `3,381` | `40` | `2000` |
| `hybrid_centered_plus_d161` | Primary (Arm D) | `intruder_auc` | Primary | `0.7239` | `[0.6731, 0.7736]` | `0.7239454529509779` | `0.6731213731012119` | `0.7736300850030358` | `181` | `40` | `2000` |
| `hybrid_centered_plus_d161` | Primary (Arm D) | `home_top1_acc` | Descriptive | `0.5866` | `[0.5446, 0.6286]` | `0.5866022933011467` | `0.5446479628923906` | `0.6286072772898369` | `1,657` | `40` | `2000` |
| `hybrid_centered_plus_d161` | Primary (Arm D) | `intruder_top1` | Descriptive | `0.5691` | `[0.4870, 0.6497]` | `0.569060773480663` | `0.48704324119035347` | `0.6497175141242938` | `181` | `40` | `2000` |
| `bge_centered_pca64` | Descriptive | `home_pair_acc` | Primary | `0.6794` | `[0.6479, 0.7102]` | `0.6793847973972198` | `0.6478780291150867` | `0.7102383471958882` | `3,381` | `40` | `2000` |
| `bge_centered_pca64` | Descriptive | `intruder_auc` | Primary | `0.7004` | `[0.6481, 0.7475]` | `0.7003924405858107` | `0.648082545652387` | `0.7474882566488351` | `181` | `40` | `2000` |
| `bge_centered_pca64` | Descriptive | `home_top1_acc` | Descriptive | `0.5727` | `[0.5241, 0.6211]` | `0.5727217863608932` | `0.5240589479688857` | `0.6210613595942296` | `1,657` | `40` | `2000` |
| `bge_centered_pca64` | Descriptive | `intruder_top1` | Descriptive | `0.4972` | `[0.4225, 0.5714]` | `0.4972375690607735` | `0.4224539512774807` | `0.5714463397299216` | `181` | `40` | `2000` |
| `bge_centered_pca256` | Descriptive | `home_pair_acc` | Primary | `0.6980` | `[0.6708, 0.7249]` | `0.6980183377698905` | `0.6708293247709506` | `0.7249196243189809` | `3,381` | `40` | `2000` |
| `bge_centered_pca256` | Descriptive | `intruder_auc` | Primary | `0.7159` | `[0.6594, 0.7679]` | `0.7159409804437429` | `0.6594475733278319` | `0.7678643653245633` | `181` | `40` | `2000` |
| `bge_centered_pca256` | Descriptive | `home_top1_acc` | Descriptive | `0.5854` | `[0.5403, 0.6313]` | `0.5853952926976463` | `0.5403384214051539` | `0.6312894337533989` | `1,657` | `40` | `2000` |
| `bge_centered_pca256` | Descriptive | `intruder_top1` | Descriptive | `0.5470` | `[0.4607, 0.6307]` | `0.5469613259668509` | `0.4606741573033708` | `0.6306968956323006` | `181` | `40` | `2000` |
| `hybrid_pca128_plus_d161` | Descriptive | `home_pair_acc` | Primary | `0.7010` | `[0.6734, 0.7274]` | `0.7009760425909495` | `0.673357688012532` | `0.7274359177021588` | `3,381` | `40` | `2000` |
| `hybrid_pca128_plus_d161` | Descriptive | `intruder_auc` | Primary | `0.7347` | `[0.6881, 0.7823]` | `0.7346904323423662` | `0.6881201090012431` | `0.7822713809389633` | `181` | `40` | `2000` |
| `hybrid_pca128_plus_d161` | Descriptive | `home_top1_acc` | Descriptive | `0.5951` | `[0.5493, 0.6407]` | `0.5950512975256488` | `0.5492750984727116` | `0.6406527061029879` | `1,657` | `40` | `2000` |
| `hybrid_pca128_plus_d161` | Descriptive | `intruder_top1` | Descriptive | `0.5801` | `[0.5058, 0.6552]` | `0.580110497237569` | `0.5058122828120823` | `0.6551724137931034` | `181` | `40` | `2000` |
| `hybrid_centered_plus_roles` | Descriptive | `home_pair_acc` | Primary | `0.7051` | `[0.6787, 0.7319]` | `0.7051168293404318` | `0.6787131774126662` | `0.7318684204717394` | `3,381` | `40` | `2000` |
| `hybrid_centered_plus_roles` | Descriptive | `intruder_auc` | Primary | `0.7240` | `[0.6715, 0.7745]` | `0.7240287643602562` | `0.6714855030731764` | `0.7744675428650993` | `181` | `40` | `2000` |
| `hybrid_centered_plus_roles` | Descriptive | `home_top1_acc` | Descriptive | `0.5914` | `[0.5493, 0.6348]` | `0.5914302957151478` | `0.5492615194421971` | `0.6347938130653864` | `1,657` | `40` | `2000` |
| `hybrid_centered_plus_roles` | Descriptive | `intruder_top1` | Descriptive | `0.5580` | `[0.4823, 0.6347]` | `0.5580110497237569` | `0.4823423104181432` | `0.6347352913221177` | `181` | `40` | `2000` |
| `roles_only` | Descriptive | `home_pair_acc` | Primary | `0.6054` | `[0.5752, 0.6339]` | `0.6054421768707483` | `0.5751905297859` | `0.633928760974481` | `3,381` | `40` | `2000` |
| `roles_only` | Descriptive | `intruder_auc` | Primary | `0.6327` | `[0.5756, 0.6879]` | `0.6326712268701219` | `0.5755754173626513` | `0.6879295322091624` | `181` | `40` | `2000` |
| `roles_only` | Descriptive | `home_top1_acc` | Descriptive | `0.4925` | `[0.4517, 0.5315]` | `0.4924562462281231` | `0.45166627358490563` | `0.5315167947262479` | `1,657` | `40` | `2000` |
| `roles_only` | Descriptive | `intruder_top1` | Descriptive | `0.4144` | `[0.3371, 0.4944]` | `0.4143646408839779` | `0.33714285714285713` | `0.4943835830212234` | `181` | `40` | `2000` |
| `roles_plus_marks` | Descriptive | `home_pair_acc` | Primary | `0.6170` | `[0.5860, 0.6462]` | `0.6169772256728778` | `0.5860485825130934` | `0.6462492311286838` | `3,381` | `40` | `2000` |
| `roles_plus_marks` | Descriptive | `intruder_auc` | Primary | `0.6780` | `[0.6221, 0.7331]` | `0.6780496360606858` | `0.6221467445389859` | `0.7330790986689415` | `181` | `40` | `2000` |
| `roles_plus_marks` | Descriptive | `home_top1_acc` | Descriptive | `0.5094` | `[0.4694, 0.5495]` | `0.5093542546771274` | `0.46939306742426795` | `0.5494865015081716` | `1,657` | `40` | `2000` |
| `roles_plus_marks` | Descriptive | `intruder_top1` | Descriptive | `0.4586` | `[0.3829, 0.5376]` | `0.4585635359116022` | `0.38285714285714284` | `0.5375738081919323` | `181` | `40` | `2000` |

### Paired whole-document cluster bootstrap deltas

| Contrast | Metric | Tier | Delta (4 dec) | 95% CI (4 dec) | Unrounded delta | Unrounded CI lo | Unrounded CI hi | `n` | Docs | Draws |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bge_centered - bge_only` | `home_pair_acc` | Primary | `+0.1124` | `[+0.0880, +0.1338]` | `0.1123927832002366` | `0.08802261685076952` | `0.1338321410017363` | `3,381` | `40` | `2000` |
| `bge_centered - bge_only` | `intruder_auc` | Primary | `+0.0468` | `[+0.0126, +0.0845]` | `0.04683635885293347` | `0.01264716717130016` | `0.08447826414617295` | `181` | `40` | `2000` |
| `bge_centered - bge_only` | `home_top1_acc` | Descriptive | `+0.0760` | `[+0.0558, +0.0970]` | `0.07604103802051898` | `0.0557979403030984` | `0.09702093774884063` | `1,657` | `40` | `2000` |
| `bge_centered - bge_only` | `intruder_top1` | Descriptive | `+0.1215` | `[+0.0573, +0.1885]` | `0.12154696132596687` | `0.0572879464285715` | `0.18848391922213908` | `181` | `40` | `2000` |
| `bge_centered_pca128 - bge_centered` | `home_pair_acc` | Primary | `-0.0115` | `[-0.0283, +0.0019]` | `-0.011535048802129522` | `-0.0283198833002405` | `0.0018709017623644072` | `3,381` | `40` | `2000` |
| `bge_centered_pca128 - bge_centered` | `intruder_auc` | Primary | `-0.0092` | `[-0.0354, +0.0173]` | `-0.00920810313075493` | `-0.035389723305052495` | `0.017259824813103414` | `181` | `40` | `2000` |
| `bge_centered_pca128 - bge_centered` | `home_top1_acc` | Descriptive | `-0.0109` | `[-0.0282, +0.0056]` | `-0.010863005431502759` | `-0.028201560708061443` | `0.005552911930961933` | `1,657` | `40` | `2000` |
| `bge_centered_pca128 - bge_centered` | `intruder_top1` | Descriptive | `-0.0276` | `[-0.0734, +0.0173]` | `-0.027624309392265234` | `-0.07344632768361581` | `0.017348690921455183` | `181` | `40` | `2000` |
| `bge_centered_pca128 - bge_only` | `home_pair_acc` | Primary | `+0.1009` | `[+0.0796, +0.1202]` | `0.10085773439810708` | `0.07956193262550407` | `0.12016171598924137` | `3,381` | `40` | `2000` |
| `bge_centered_pca128 - bge_only` | `intruder_auc` | Primary | `+0.0376` | `[+0.0009, +0.0746]` | `0.03762825572217854` | `0.0009165849329784068` | `0.07455073676401003` | `181` | `40` | `2000` |
| `bge_centered_pca128 - bge_only` | `home_top1_acc` | Descriptive | `+0.0652` | `[+0.0400, +0.0896]` | `0.06517803258901622` | `0.04002537500815977` | `0.08959107027186518` | `1,657` | `40` | `2000` |
| `bge_centered_pca128 - bge_only` | `intruder_top1` | Descriptive | `+0.0939` | `[+0.0347, +0.1510]` | `0.09392265193370164` | `0.03467709786725133` | `0.15104611280487798` | `181` | `40` | `2000` |
| `hybrid_centered_plus_d161 - bge_centered` | `home_pair_acc` | Primary | `-0.0024` | `[-0.0077, +0.0026]` | `-0.00236616385684707` | `-0.007709666817236269` | `0.0025600113798008584` | `3,381` | `40` | `2000` |
| `hybrid_centered_plus_d161 - bge_centered` | `intruder_auc` | Primary | `+0.0029` | `[-0.0156, +0.0210]` | `0.0028567043760414634` | `-0.015604478207165757` | `0.02102544063109628` | `181` | `40` | `2000` |
| `hybrid_centered_plus_d161 - bge_centered` | `home_top1_acc` | Descriptive | `+0.0012` | `[-0.0068, +0.0085]` | `0.001207000603500319` | `-0.006787175960053698` | `0.008547130368681079` | `1,657` | `40` | `2000` |
| `hybrid_centered_plus_d161 - bge_centered` | `intruder_top1` | Descriptive | `+0.0110` | `[-0.0108, +0.0332]` | `0.011049723756906049` | `-0.010815265815265814` | `0.03315377532228361` | `181` | `40` | `2000` |
| `hybrid_pca128_plus_d161 - bge_centered_pca128` | `home_pair_acc` | Primary | `+0.0118` | `[+0.0014, +0.0222]` | `0.011830819284235461` | `0.0013637638581251387` | `0.02222492604256122` | `3,381` | `40` | `2000` |
| `hybrid_pca128_plus_d161 - bge_centered_pca128` | `intruder_auc` | Primary | `+0.0228` | `[-0.0049, +0.0514]` | `0.022809786898184692` | `-0.0048748499371294805` | `0.051399234317953464` | `181` | `40` | `2000` |
| `hybrid_pca128_plus_d161 - bge_centered_pca128` | `home_top1_acc` | Descriptive | `+0.0205` | `[+0.0071, +0.0348]` | `0.0205190102595052` | `0.007121345296524914` | `0.034766146773476295` | `1,657` | `40` | `2000` |
| `hybrid_pca128_plus_d161 - bge_centered_pca128` | `intruder_top1` | Descriptive | `+0.0497` | `[+0.0054, +0.0939]` | `0.04972375690607733` | `0.005374210616146097` | `0.09392752681182966` | `181` | `40` | `2000` |

## 4. Training-fold-only PCA explained-variance ratios and hybrid parameters

All PCA projections (`pca_dims = [64, 128, 256]`) and hybrid blend parameters (`w in {0.0, 0.1, 0.2, 0.3, 0.4, 0.5}` plus per-candidate score standardization `(mean, std)`) are fitted strictly on Discovery training folds (zero test-fold leakage). For Public OOD-01, a single frozen fit on all `24` Discovery documents is transferred with zero test-set tuning.

### Discovery 5-fold CV training-fold-only PCA explained-variance ratios (`discovery_cv.pca_oof_explained_variance_ratio`)

| Test fold | `bge_centered_pca64` (4 dec / unrounded) | `bge_centered_pca128` (4 dec / unrounded) | `bge_centered_pca256` (4 dec / unrounded) |
| ---: | --- | --- | --- |
| `0` | `0.4924` (`0.49241819751893345`) | `0.6804` (`0.6803637004038037`) | `0.8695` (`0.8695070006601446`) |
| `1` | `0.4969` (`0.4969156219699875`) | `0.6867` (`0.6866697934096878`) | `0.8735` (`0.873510100561677`) |
| `2` | `0.4894` (`0.489351558238651`) | `0.6772` (`0.6771701669218492`) | `0.8674` (`0.8673586156175622`) |
| `3` | `0.4903` (`0.4903287059887856`) | `0.6787` (`0.6786577911763708`) | `0.8686` (`0.8686390730464402`) |
| `4` | `0.4933` (`0.49325327187477325`) | `0.6816` (`0.6816216947694318`) | `0.8705` (`0.8705265151693738`) |

### All-24-doc Discovery fit PCA explained-variance ratios frozen-transferred to Public OOD-01 (`public_ood.pca_frozen_transfer_explained_variance_ratio`)

| Source fit | `bge_centered_pca64` (4 dec / unrounded) | `bge_centered_pca128` (4 dec / unrounded) | `bge_centered_pca256` (4 dec / unrounded) |
| --- | --- | --- | --- |
| All `24` Discovery docs | `0.4845` (`0.48454415180521937`) | `0.6725` (`0.672476028723659`) | `0.8645` (`0.8645460222449863`) |

### Discovery 5-fold CV out-of-fold hybrid fits (`discovery_cv.hybrid_oof_params`)

| Hybrid arm | Test fold | Selected `w` | Primary `mean` | Primary `std` | Secondary `mean` | Secondary `std` | Best train obj |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hybrid_centered_plus_d161` | `0` | `0.1` | `0.10398579713637886` | `0.1790632236137116` | `0.4822240432539002` | `0.2827828443026281` | `0.8121588339057406` |
| `hybrid_centered_plus_d161` | `1` | `0.1` | `0.07274331274398965` | `0.17221694614421132` | `0.4977531312481888` | `0.2646266600316453` | `0.8182496951630303` |
| `hybrid_centered_plus_d161` | `2` | `0.1` | `0.10943281716940202` | `0.1847911059260333` | `0.5057102788778178` | `0.27807369760962347` | `0.8031385383024621` |
| `hybrid_centered_plus_d161` | `3` | `0.3` | `0.0874759925296735` | `0.18083914349297614` | `0.49375537528408364` | `0.27247111236643984` | `0.795782445719747` |
| `hybrid_centered_plus_d161` | `4` | `0.1` | `0.10914666841144437` | `0.18283978082912344` | `0.5040242064573924` | `0.27573929919355517` | `0.8061488142706663` |
| `hybrid_pca128_plus_d161` | `0` | `0.3` | `0.13078090554812713` | `0.21891672129961104` | `0.4822240432539002` | `0.2827828443026281` | `0.800394834229057` |
| `hybrid_pca128_plus_d161` | `1` | `0.3` | `0.0908174808043128` | `0.21164950137626173` | `0.4977531312481888` | `0.2646266600316453` | `0.803529656503204` |
| `hybrid_pca128_plus_d161` | `2` | `0.3` | `0.1364680764595352` | `0.22470682994542768` | `0.5057102788778178` | `0.27807369760962347` | `0.788764986689771` |
| `hybrid_pca128_plus_d161` | `3` | `0.3` | `0.11048157372771862` | `0.22167444444668213` | `0.49375537528408364` | `0.27247111236643984` | `0.7845194872234809` |
| `hybrid_pca128_plus_d161` | `4` | `0.3` | `0.13667219385399393` | `0.22206600095690746` | `0.5040242064573924` | `0.27573929919355517` | `0.7949200655128592` |
| `hybrid_centered_plus_roles` | `0` | `0.2` | `0.10398579713637886` | `0.1790632236137116` | `0.5143042408649742` | `0.3572939094921584` | `0.8093258702466026` |
| `hybrid_centered_plus_roles` | `1` | `0.2` | `0.07274331274398965` | `0.17221694614421132` | `0.5203159796911971` | `0.33276594923056` | `0.8124761301018941` |
| `hybrid_centered_plus_roles` | `2` | `0.2` | `0.10943281716940202` | `0.1847911059260333` | `0.5337470286668929` | `0.35471161258029005` | `0.798321765569262` |
| `hybrid_centered_plus_roles` | `3` | `0.1` | `0.0874759925296735` | `0.18083914349297614` | `0.5232044570474869` | `0.34345702939071293` | `0.7893247443224831` |
| `hybrid_centered_plus_roles` | `4` | `0.2` | `0.10914666841144437` | `0.18283978082912344` | `0.5420384529259894` | `0.3450679595694841` | `0.8052326886596549` |

### All-24-doc Discovery hybrid fit frozen-transferred to Public OOD-01 (`public_ood.hybrid_frozen_transfer_params`)

| Hybrid arm | Source fit | Selected `w` | Primary `mean` | Primary `std` | Secondary `mean` | Secondary `std` | Best train obj |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hybrid_centered_plus_d161` | All `24` Discovery docs | `0.1` | `0.0966736168385694` | `0.18066021713602032` | `0.49670433947952075` | `0.27494760668687707` | `0.8066458633622218` |
| `hybrid_pca128_plus_d161` | All `24` Discovery docs | `0.2` | `0.12052936786061307` | `0.219807972371219` | `0.49670433947952075` | `0.27494760668687707` | `0.7942756439569119` |
| `hybrid_centered_plus_roles` | All `24` Discovery docs | `0.2` | `0.0966736168385694` | `0.18066021713602032` | `0.5269312106012589` | `0.3468590979174298` | `0.8029409841187949` |

## 5. Private Step 2 artifact digests

All private artifacts live under `/work/embed-write/output/moves/mv144-r313/` (`2` files total; `freeze.json` unchanged from Step 1):

```text
a4dfc1bb1ac0490296f3c2347440d44e0ba8509ba90b278603326984d68aa3bf  output/moves/mv144-r313/freeze.json
23b8d1c5d56c823456d0c188cccdb54b555539476dac39aabfae87588ccabd12  output/moves/mv144-r313/results.json
```

## 6. Limits, caveats, and next step

- **LLM-built and provisional:** both discovery and public OOD-01 reference roles (`MV-134`) are two local language models agreeing, student 9-head role+mark predictions come from `MV-135` OOF and the `MV-141`-cleared `MV-135` production serve bundle, and `BGE-M3` embeddings come from `MV-92` and `public-ood-rd04`. **No person judged a sentence.**
- **Not a `G-05` pass:** unwired by design in product code; changes no flag, gate, or default.
- **`test_half` untouched:** locked private `test_half` (`29` documents) and `MV-33` (`7` documents) were never opened; only their document IDs were compared (`0` overlap). Zero corpus document IDs or corpus text appear in this record.
- **Zero test-set tuning:** `Arm C` (`bge_centered_pca128`) and descriptive PCA arms fit PCA mean and top-`k` singular vectors strictly on Discovery training folds (and all `24` Discovery docs for frozen transfer to Public OOD-01); `Arm D` (`hybrid_centered_plus_d161`) and descriptive hybrid arms fit a single scalar `w in {0.0, 0.1, 0.2, 0.3, 0.4, 0.5}` and per-arm standardization strictly on Discovery training folds.
- **Unaudited:** independent D-023 clean-room audit is required before any downstream row relies on these results.
