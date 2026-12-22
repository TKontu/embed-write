# MV-143 step 2: Stage-1 hybrid BGE-M3 + frozen D-161 9-head role-and-mark paragraph placement results on Discovery CV and Public OOD-01

> **Disclaimer (D-034, D-023, D-039, D-050, D-102, D-161, D-171, D-176, D-177):** strictly **LLM-built and provisional**, pure CPU only, `$0.00` USD, zero GPU/LLM/network calls. Both discovery (`MV-134` `table-discovery.jsonl`) and public OOD-01 (`MV-134` `table-public.jsonl`) reference roles are two local language models agreeing, student 9-head role+mark predictions come from `MV-135` OOF (discovery) and the `MV-141`-cleared `MV-135` production serve bundle (public OOD-01), and `BGE-M3` embeddings come from `MV-92` (`bge_m3_indep`) and `public-ood-rd04` (`ood_bge_vectors.npz`). **No person judged a sentence**, this is **not a `G-05` pass**, it is **unwired by design**, and it changes no flag, gate, or default. Locked private `test_half` (`29` documents) and `MV-33` (`7` documents) were never opened: only their document IDs were compared (`0` overlap). Zero corpus document IDs or corpus text appear in this record. **Unaudited** until the independent D-023 clean-room audit completes.

- **Row, rulings, and lane:** `MV-143` (`docs/todo-09-corpus.md`), `D-177` (`docs/decisions.md`), under `D-034`, `D-023`, `D-039`, `D-050`, `D-069`, `D-081`, `D-102`, `D-161`, `D-171`, `D-176`; lane `R313/A672`, pinned base `2e8348d3757bfebbe851fc9d51aaeea6873962e5`, executed on 2026-12-22 (UTC).
- **Frozen preregistration (Step 1, unchanged):** `docs/discovery/mv143-hybrid-placement-r313.md` (`PR #1748`, merge `b9aa8f0e`), frozen module `experiments/d177_mv143_hybrid_placement.py` (SHA-256 `0054adf9b4f282b4670db49d6d13a0c5d4b71ef237c7b83995f4f2628a85acbb`; zero code, test, or freeze mutations).
- **Population and isolation (verified by `verify-freeze` and `verify-freeze --allow-step2`, both `ok: true`):**
  - Discovery CV (`discovery_cv`): `24` private discovery documents, `327` total sections (`6,037` evaluated sentences; `100.0%` `BGE-M3` alignment), `191` `MV-142` Part B teacher-agreed eligible multi-paragraph sections, `897` eligible paragraphs, `3,157` eligible sentences.
  - Public OOD-01 (`public_ood`): `40` public OOD-01 documents, `259` total sections (`3,360` evaluated sentences; `100.0%` `BGE-M3` alignment), `181` `MV-142` Part B teacher-agreed eligible multi-paragraph sections, `506` eligible paragraphs, `1,657` eligible sentences.
  - Isolation: `discovery_public_overlap = 0`, `test_half_docs_checked = 29` (`test_half_overlap = 0`), `mv33_docs_checked = 7` (`mv33_overlap = 0`).
- **Bootstrap, grid, and seeds:** `2,000` whole-document cluster bootstrap draws (linear 2.5%–97.5% quantiles), `w_grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]`, deterministic seeds `143100`–`143102` (Discovery CV) and `143200`–`143202` (Public OOD-01); `2,000 / 2,000` valid draws on every metric.
- **Compute, leases, and thread caps (`D-069`, `D-081`, `D-089`):** pure CPU (`$0.00` USD, `cloud_spend_usd = 0.0`), `LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none`, thread caps `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`, no GPU or llama-swap model loaded (`D-089` unload N/A):
  - `verify-freeze` (pre-run): lease `b1cf550fbf` (`cpu:2`, `-e 5m`, `ok: true`, wall time `2 s`).
  - `run` (Step 2 evaluation): lease `250f2c23dc` (`cpu:2`, `-e 15m`, exit `0`, wall time `12 s`).
  - `verify-freeze --allow-step2` (post-run): lease `6dca29ef83` (`cpu:2`, `-e 5m`, `ok: true`, wall time `2 s`).

## 1. Frozen verdicts and deterministic threshold checks (D-177 verbatim)

- **`marks_over_roles_verdict`:** **`no_clear_mark_gain`**
- **`hybrid_over_bge_verdict`:** **`no_gain_over_bge`**
- **`bge_baseline_verdict`:** **`bge_holds_and_transfers`**
- **No flag, gate, or default changes under any verdict.**

Evaluated deterministically in strict priority order by `evaluate_verdicts` from unrounded figures in `output/moves/mv143-r313/results.json`:

| Axis | Check | Frozen rule | Observed (4 dec) | Observed (unrounded) | Status |
| --- | --- | --- | ---: | ---: | --- |
| `marks_over_roles_verdict` | Discovery CV `Δ_home_pair_acc` CI lo / hi | P1: lo `> 0.0` (both); P2: hi `< 0.0` | `-0.0214` / `+0.0213` | `-0.021414413577484637` / `0.02131513320785221` | Crosses 0 (neither gain nor harm) |
| `marks_over_roles_verdict` | Public OOD-01 `Δ_home_pair_acc` CI lo / hi | P1: lo `> 0.0` (both); P2: hi `< 0.0` | `-0.0118` / `+0.0359` | `-0.011751695158087` / `0.03586808930627624` | Crosses 0 (neither gain nor harm) |
| `marks_over_roles_verdict` | Discovery CV `Δ_intruder_auc` CI lo / hi | P1: lo `> 0.0` (both); P2: hi `< 0.0` | `-0.0429` / `+0.0893` | `-0.04291267377727814` / `0.08930024183935444` | Crosses 0 (neither gain nor harm) |
| `marks_over_roles_verdict` | Public OOD-01 `Δ_intruder_auc` CI lo / hi | P1: lo `> 0.0` (both); P2: hi `< 0.0` | `-0.0481` / `+0.0428` | `-0.04807571318778854` / `0.04279754365012338` | Crosses 0 -> **`no_clear_mark_gain`** |
| `hybrid_over_bge_verdict` | Discovery CV `Δ_home_pair_acc` CI lo / hi | P1: lo `> 0.0` (all 4); P2: Discovery or both `> 0.0` | `-0.0008` / `+0.0125` | `-0.0007888945346323617` / `0.01245884821404813` | Fail P1 & P2 (`lo <= 0.0`) |
| `hybrid_over_bge_verdict` | Discovery CV `Δ_intruder_auc` CI lo / hi | P1: lo `> 0.0` (all 4); P2: Discovery or both `> 0.0` | `-0.0111` / `+0.0281` | `-0.011105807246703158` / `0.028136173417464768` | Fail P1 & P2 (`lo <= 0.0`) |
| `hybrid_over_bge_verdict` | Public OOD-01 `Δ_home_pair_acc` CI lo / hi | P1: lo `> 0.0` (all 4); P2: both `> 0.0` | `+0.0166` / `+0.0450` | `0.016568271597559237` / `0.044953043368496204` | Positive on Public only (`lo > 0.0`) |
| `hybrid_over_bge_verdict` | Public OOD-01 `Δ_intruder_auc` CI lo / hi | P1: lo `> 0.0` (all 4); P3: hi `< 0.0` | `-0.0186` / `+0.0510` | `-0.01864211273881375` / `0.051032375903593184` | Crosses 0 -> **`no_gain_over_bge`** |
| `bge_baseline_verdict` | Discovery CV `bge_only` `home_pair_acc` CI lo | P1: `> 0.70`; P2: `> 0.55` | `0.7392` | `0.7391566286116056` | Pass P1 & P2 (`> 0.70`) |
| `bge_baseline_verdict` | Discovery CV `bge_only` `intruder_auc` CI lo | P1: `> 0.70`; P2: `> 0.55` | `0.6993` | `0.6992611021770353` | Fail P1 (`<= 0.70`), Pass P2 (`> 0.55`) |
| `bge_baseline_verdict` | Public OOD-01 `bge_only` `home_pair_acc` CI lo | P1: `> 0.70`; P2: `> 0.55` | `0.5574` | `0.5573824246527674` | Fail P1 (`<= 0.70`), Pass P2 (`> 0.55`) |
| `bge_baseline_verdict` | Public OOD-01 `bge_only` `intruder_auc` CI lo | P1: `> 0.70`; P2: `> 0.55` | `0.6203` | `0.6203019793192207` | Pass P2 -> **`bge_holds_and_transfers`** |

**Key reading of the frozen verdicts:**

- **Marks over roles (`no_clear_mark_gain`):** Adding the 8 frozen `D-161` mark heads to the 9 role heads (`roles_plus_marks - roles_only`) yields small point deltas whose 95% whole-document cluster bootstrap CIs span zero on every primary and descriptive metric on both Discovery CV (`Δ_home_pair_acc = +0.0023 [-0.0214, +0.0213]`, `Δ_intruder_auc = +0.0050 [-0.0429, +0.0893]`) and Public OOD-01 (`Δ_home_pair_acc = +0.0115 [-0.0118, +0.0359]`, `Δ_intruder_auc = -0.0022 [-0.0481, +0.0428]`).
- **Hybrid over BGE-M3 (`no_gain_over_bge`):** Under the frozen Priority 2 rule (which requires a positive lower 95% CI on Discovery CV or on both splits), `hybrid_bge_plus_d161 - bge_only` misses by `0.0008` on Discovery CV `Δ_home_pair_acc` (`+0.0055 [-0.0008, +0.0125]`; `Δ_intruder_auc = +0.0080 [-0.0111, +0.0281]`). On external Public OOD-01 with zero test-set tuning (`w = 0.3` frozen from all 24 Discovery docs), `hybrid_bge_plus_d161` improves over raw `bge_only` on `home_pair_acc` (`+0.0311 [+0.0166, +0.0450]`), `home_top1_acc` (`+0.0223 [+0.0069, +0.0383]`), and `intruder_top1` (`+0.0608 [+0.0053, +0.1235]`), while `intruder_auc` crosses zero (`+0.0164 [-0.0186, +0.0510]`).
- **BGE-M3 baseline (`bge_holds_and_transfers`):** Raw `bge_only` clears `0.55` CI lo on both splits (`0.7392` and `0.6993` on Discovery CV; `0.5574` and `0.6203` on Public OOD-01), but falls below the `0.70` `bge_strong_and_transfers` bar. Descriptively, document-centered `bge_centered` is substantially higher than raw `bge_only` on both Discovery CV (`home_pair_acc = 0.8288`, `intruder_auc = 0.7580`) and Public OOD-01 (`home_pair_acc = 0.7007`, `intruder_auc = 0.7063`).

## 2. Discovery 5-fold CV (`discovery_cv`)

Eligible `MV-142` Part B teacher-agreed multi-paragraph population: `docs = 24`, `eligible_sections = 191`, `eligible_paragraphs = 897`, `eligible_sentences = 3,157`.

### Primary arms and descriptive contrasts

| Arm | Role | Metric | Tier | Estimate (4 dec) | 95% CI (4 dec) | Unrounded estimate | `n` | Docs | Draws |
| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `roles_only` | Primary (Arm A) | `home_pair_acc` | Primary | `0.6551` | `[0.6322, 0.6775]` | `0.6551254089422028` | `22,008` | `24` | `2000` |
| `roles_only` | Primary (Arm A) | `intruder_auc` | Primary | `0.6258` | `[0.5611, 0.6605]` | `0.6257768409600869` | `191` | `24` | `2000` |
| `roles_only` | Primary (Arm A) | `home_top1_acc` | Descriptive | `0.3415` | `[0.2737, 0.3850]` | `0.34146341463414637` | `3,157` | `24` | `2000` |
| `roles_only` | Primary (Arm A) | `intruder_top1` | Descriptive | `0.3770` | `[0.3105, 0.4338]` | `0.3769633507853403` | `191` | `24` | `2000` |
| `roles_plus_marks` | Primary (Arm B) | `home_pair_acc` | Primary | `0.6574` | `[0.6289, 0.6813]` | `0.6573973100690658` | `22,008` | `24` | `2000` |
| `roles_plus_marks` | Primary (Arm B) | `intruder_auc` | Primary | `0.6308` | `[0.5822, 0.6818]` | `0.6307740833918845` | `191` | `24` | `2000` |
| `roles_plus_marks` | Primary (Arm B) | `home_top1_acc` | Descriptive | `0.3519` | `[0.2914, 0.3967]` | `0.3519163763066202` | `3,157` | `24` | `2000` |
| `roles_plus_marks` | Primary (Arm B) | `intruder_top1` | Descriptive | `0.3613` | `[0.2953, 0.4194]` | `0.3612565445026178` | `191` | `24` | `2000` |
| `bge_only` | Primary (Arm C) | `home_pair_acc` | Primary | `0.7715` | `[0.7392, 0.8016]` | `0.7715376226826608` | `22,008` | `24` | `2000` |
| `bge_only` | Primary (Arm C) | `intruder_auc` | Primary | `0.7433` | `[0.6993, 0.7761]` | `0.7432947651534039` | `191` | `24` | `2000` |
| `bge_only` | Primary (Arm C) | `home_top1_acc` | Descriptive | `0.5055` | `[0.4667, 0.5330]` | `0.5055432372505543` | `3,157` | `24` | `2000` |
| `bge_only` | Primary (Arm C) | `intruder_top1` | Descriptive | `0.5340` | `[0.4643, 0.5776]` | `0.5340314136125655` | `191` | `24` | `2000` |
| `hybrid_bge_plus_d161` | Primary (Arm D) | `home_pair_acc` | Primary | `0.7771` | `[0.7477, 0.8026]` | `0.7770810614322065` | `22,008` | `24` | `2000` |
| `hybrid_bge_plus_d161` | Primary (Arm D) | `intruder_auc` | Primary | `0.7513` | `[0.7096, 0.7819]` | `0.7512724477384163` | `191` | `24` | `2000` |
| `hybrid_bge_plus_d161` | Primary (Arm D) | `home_top1_acc` | Descriptive | `0.5093` | `[0.4689, 0.5384]` | `0.509344314222363` | `3,157` | `24` | `2000` |
| `hybrid_bge_plus_d161` | Primary (Arm D) | `intruder_top1` | Descriptive | `0.5340` | `[0.4821, 0.5702]` | `0.5340314136125655` | `191` | `24` | `2000` |
| `marks_only` | Descriptive | `home_pair_acc` | Primary | `0.6101` | `[0.5801, 0.6352]` | `0.6101417666303163` | `22,008` | `24` | `2000` |
| `marks_only` | Descriptive | `intruder_auc` | Primary | `0.5754` | `[0.5215, 0.6485]` | `0.5754485770192577` | `191` | `24` | `2000` |
| `marks_only` | Descriptive | `home_top1_acc` | Descriptive | `0.3006` | `[0.2314, 0.3488]` | `0.300601837187203` | `3,157` | `24` | `2000` |
| `marks_only` | Descriptive | `intruder_top1` | Descriptive | `0.3246` | `[0.2586, 0.3986]` | `0.32460732984293195` | `191` | `24` | `2000` |
| `bge_centered` | Descriptive | `home_pair_acc` | Primary | `0.8288` | `[0.8018, 0.8518]` | `0.8287895310796074` | `22,008` | `24` | `2000` |
| `bge_centered` | Descriptive | `intruder_auc` | Primary | `0.7580` | `[0.7150, 0.7887]` | `0.7580332116981332` | `191` | `24` | `2000` |
| `bge_centered` | Descriptive | `home_top1_acc` | Descriptive | `0.5461` | `[0.5028, 0.5759]` | `0.5460880582831802` | `3,157` | `24` | `2000` |
| `bge_centered` | Descriptive | `intruder_top1` | Descriptive | `0.5602` | `[0.4868, 0.6048]` | `0.5602094240837696` | `191` | `24` | `2000` |
| `hybrid_w05` | Descriptive | `home_pair_acc` | Primary | `0.7658` | `[0.7395, 0.7878]` | `0.7658124318429662` | `22,008` | `24` | `2000` |
| `hybrid_w05` | Descriptive | `intruder_auc` | Primary | `0.7320` | `[0.6882, 0.7696]` | `0.7320374651526483` | `191` | `24` | `2000` |
| `hybrid_w05` | Descriptive | `home_top1_acc` | Descriptive | `0.4976` | `[0.4511, 0.5287]` | `0.4976243268926196` | `3,157` | `24` | `2000` |
| `hybrid_w05` | Descriptive | `intruder_top1` | Descriptive | `0.4921` | `[0.4362, 0.5473]` | `0.49214659685863876` | `191` | `24` | `2000` |
| `hybrid_bge_plus_roles` | Descriptive | `home_pair_acc` | Primary | `0.7759` | `[0.7466, 0.8037]` | `0.775945110868775` | `22,008` | `24` | `2000` |
| `hybrid_bge_plus_roles` | Descriptive | `intruder_auc` | Primary | `0.7378` | `[0.6972, 0.7606]` | `0.7378389353520243` | `191` | `24` | `2000` |
| `hybrid_bge_plus_roles` | Descriptive | `home_top1_acc` | Descriptive | `0.5125` | `[0.4707, 0.5418]` | `0.5125118783655369` | `3,157` | `24` | `2000` |
| `hybrid_bge_plus_roles` | Descriptive | `intruder_top1` | Descriptive | `0.5288` | `[0.4565, 0.5672]` | `0.5287958115183246` | `191` | `24` | `2000` |
| `roles_only_mv142_loo_ll` | Descriptive | `home_pair_acc` | Primary | `0.6273` | `[0.5946, 0.6591]` | `0.6272719011268629` | `22,008` | `24` | `2000` |
| `roles_only_mv142_loo_ll` | Descriptive | `intruder_auc` | Primary | `0.6072` | `[0.5746, 0.6324]` | `0.607227850683348` | `191` | `24` | `2000` |
| `roles_only_mv142_loo_ll` | Descriptive | `home_top1_acc` | Descriptive | `0.2791` | `[0.2235, 0.3195]` | `0.2790624010136205` | `3,157` | `24` | `2000` |
| `roles_only_mv142_loo_ll` | Descriptive | `intruder_top1` | Descriptive | `0.3508` | `[0.2880, 0.4030]` | `0.3507853403141361` | `191` | `24` | `2000` |

### Paired whole-document cluster bootstrap deltas

| Contrast | Metric | Tier | Delta (4 dec) | 95% CI (4 dec) | Unrounded delta | Unrounded CI lo | Unrounded CI hi | `n` | Docs | Draws |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `roles_plus_marks - roles_only` | `home_pair_acc` | Primary | `+0.0023` | `[-0.0214, +0.0213]` | `0.0022719011268629297` | `-0.021414413577484637` | `0.02131513320785221` | `22,008` | `24` | `2000` |
| `roles_plus_marks - roles_only` | `intruder_auc` | Primary | `+0.0050` | `[-0.0429, +0.0893]` | `0.004997242431797555` | `-0.04291267377727814` | `0.08930024183935444` | `191` | `24` | `2000` |
| `roles_plus_marks - roles_only` | `home_top1_acc` | Descriptive | `+0.0105` | `[-0.0152, +0.0397]` | `0.010452961672473837` | `-0.015199208126699702` | `0.03970490034929112` | `3,157` | `24` | `2000` |
| `roles_plus_marks - roles_only` | `intruder_top1` | Descriptive | `-0.0157` | `[-0.0497, +0.0318]` | `-0.01570680628272253` | `-0.049654255319148896` | `0.03175025329280646` | `191` | `24` | `2000` |
| `hybrid_bge_plus_d161 - bge_only` | `home_pair_acc` | Primary | `+0.0055` | `[-0.0008, +0.0125]` | `0.005543438749545659` | `-0.0007888945346323617` | `0.01245884821404813` | `22,008` | `24` | `2000` |
| `hybrid_bge_plus_d161 - bge_only` | `intruder_auc` | Primary | `+0.0080` | `[-0.0111, +0.0281]` | `0.007977682585012413` | `-0.011105807246703158` | `0.028136173417464768` | `191` | `24` | `2000` |
| `hybrid_bge_plus_d161 - bge_only` | `home_top1_acc` | Descriptive | `+0.0038` | `[-0.0064, +0.0128]` | `0.003801076971808759` | `-0.006355996526634813` | `0.012802003958829971` | `3,157` | `24` | `2000` |
| `hybrid_bge_plus_d161 - bge_only` | `intruder_top1` | Descriptive | `+0.0000` | `[-0.0297, +0.0480]` | `0.0` | `-0.029702970297029622` | `0.04802549019607834` | `191` | `24` | `2000` |
| `hybrid_bge_plus_d161 - roles_only` | `home_pair_acc` | Primary | `+0.1220` | `[+0.0918, +0.1478]` | `0.12195565249000362` | `0.0918335099033434` | `0.14780539429712392` | `22,008` | `24` | `2000` |
| `hybrid_bge_plus_d161 - roles_only` | `intruder_auc` | Primary | `+0.1255` | `[+0.0839, +0.1872]` | `0.12549560677832938` | `0.08393223224915697` | `0.18717860659500132` | `191` | `24` | `2000` |
| `hybrid_bge_plus_d161 - roles_only` | `home_top1_acc` | Descriptive | `+0.1679` | `[+0.1341, +0.2133]` | `0.16788089958821667` | `0.13407128159294976` | `0.21334487602805077` | `3,157` | `24` | `2000` |
| `hybrid_bge_plus_d161 - roles_only` | `intruder_top1` | Descriptive | `+0.1571` | `[+0.1053, +0.2120]` | `0.15706806282722513` | `0.10526315789473684` | `0.21196487126548452` | `191` | `24` | `2000` |
| `bge_only - roles_only` | `home_pair_acc` | Primary | `+0.1164` | `[+0.0801, +0.1461]` | `0.11641221374045796` | `0.0801427652015163` | `0.14614430714056154` | `22,008` | `24` | `2000` |
| `bge_only - roles_only` | `intruder_auc` | Primary | `+0.1175` | `[+0.0722, +0.1801]` | `0.11751792419331697` | `0.07219713986223446` | `0.18005408758523375` | `191` | `24` | `2000` |
| `bge_only - roles_only` | `home_top1_acc` | Descriptive | `+0.1641` | `[+0.1327, +0.2083]` | `0.1640798226164079` | `0.1327282104354641` | `0.20833447176684874` | `3,157` | `24` | `2000` |
| `bge_only - roles_only` | `intruder_top1` | Descriptive | `+0.1571` | `[+0.0794, +0.2222]` | `0.15706806282722513` | `0.07936507936507936` | `0.2222222222222222` | `191` | `24` | `2000` |

## 3. Public OOD-01 (`public_ood`)

Eligible `MV-142` Part B teacher-agreed multi-paragraph population: `docs = 40`, `eligible_sections = 181`, `eligible_paragraphs = 506`, `eligible_sentences = 1,657`.

### Primary arms and descriptive contrasts

| Arm | Role | Metric | Tier | Estimate (4 dec) | 95% CI (4 dec) | Unrounded estimate | `n` | Docs | Draws |
| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `roles_only` | Primary (Arm A) | `home_pair_acc` | Primary | `0.6054` | `[0.5753, 0.6336]` | `0.6054421768707483` | `3,381` | `40` | `2000` |
| `roles_only` | Primary (Arm A) | `intruder_auc` | Primary | `0.6391` | `[0.5874, 0.6866]` | `0.6391147066561431` | `181` | `40` | `2000` |
| `roles_only` | Primary (Arm A) | `home_top1_acc` | Descriptive | `0.4925` | `[0.4522, 0.5328]` | `0.4924562462281231` | `1,657` | `40` | `2000` |
| `roles_only` | Primary (Arm A) | `intruder_top1` | Descriptive | `0.4033` | `[0.3352, 0.4682]` | `0.40331491712707185` | `181` | `40` | `2000` |
| `roles_plus_marks` | Primary (Arm B) | `home_pair_acc` | Primary | `0.6170` | `[0.5846, 0.6448]` | `0.6169772256728778` | `3,381` | `40` | `2000` |
| `roles_plus_marks` | Primary (Arm B) | `intruder_auc` | Primary | `0.6369` | `[0.5883, 0.6864]` | `0.6369376479873717` | `181` | `40` | `2000` |
| `roles_plus_marks` | Primary (Arm B) | `home_top1_acc` | Descriptive | `0.5094` | `[0.4697, 0.5485]` | `0.5093542546771274` | `1,657` | `40` | `2000` |
| `roles_plus_marks` | Primary (Arm B) | `intruder_top1` | Descriptive | `0.3978` | `[0.3274, 0.4734]` | `0.39779005524861877` | `181` | `40` | `2000` |
| `bge_only` | Primary (Arm C) | `home_pair_acc` | Primary | `0.5883` | `[0.5574, 0.6196]` | `0.5882874889086069` | `3,381` | `40` | `2000` |
| `bge_only` | Primary (Arm C) | `intruder_auc` | Primary | `0.6724` | `[0.6203, 0.7258]` | `0.6723888450407787` | `181` | `40` | `2000` |
| `bge_only` | Primary (Arm C) | `home_top1_acc` | Descriptive | `0.5094` | `[0.4628, 0.5543]` | `0.5093542546771274` | `1,657` | `40` | `2000` |
| `bge_only` | Primary (Arm C) | `intruder_top1` | Descriptive | `0.4144` | `[0.3425, 0.4886]` | `0.4143646408839779` | `181` | `40` | `2000` |
| `hybrid_bge_plus_d161` | Primary (Arm D) | `home_pair_acc` | Primary | `0.6193` | `[0.5890, 0.6474]` | `0.6193433895297249` | `3,381` | `40` | `2000` |
| `hybrid_bge_plus_d161` | Primary (Arm D) | `intruder_auc` | Primary | `0.6888` | `[0.6290, 0.7508]` | `0.6888318863456985` | `181` | `40` | `2000` |
| `hybrid_bge_plus_d161` | Primary (Arm D) | `home_top1_acc` | Descriptive | `0.5317` | `[0.4863, 0.5768]` | `0.5316837658418829` | `1,657` | `40` | `2000` |
| `hybrid_bge_plus_d161` | Primary (Arm D) | `intruder_top1` | Descriptive | `0.4751` | `[0.3883, 0.5660]` | `0.47513812154696133` | `181` | `40` | `2000` |
| `marks_only` | Descriptive | `home_pair_acc` | Primary | `0.5818` | `[0.5434, 0.6197]` | `0.5817805383022774` | `3,381` | `40` | `2000` |
| `marks_only` | Descriptive | `intruder_auc` | Primary | `0.5973` | `[0.5467, 0.6449]` | `0.597342804525125` | `181` | `40` | `2000` |
| `marks_only` | Descriptive | `home_top1_acc` | Descriptive | `0.4870` | `[0.4408, 0.5327]` | `0.48702474351237174` | `1,657` | `40` | `2000` |
| `marks_only` | Descriptive | `intruder_top1` | Descriptive | `0.3425` | `[0.2682, 0.4167]` | `0.3425414364640884` | `181` | `40` | `2000` |
| `bge_centered` | Descriptive | `home_pair_acc` | Primary | `0.7007` | `[0.6760, 0.7250]` | `0.7006802721088435` | `3,381` | `40` | `2000` |
| `bge_centered` | Descriptive | `intruder_auc` | Primary | `0.7063` | `[0.6538, 0.7601]` | `0.7062812417784794` | `181` | `40` | `2000` |
| `bge_centered` | Descriptive | `home_top1_acc` | Descriptive | `0.5854` | `[0.5453, 0.6263]` | `0.5853952926976463` | `1,657` | `40` | `2000` |
| `bge_centered` | Descriptive | `intruder_top1` | Descriptive | `0.4586` | `[0.3699, 0.5519]` | `0.4585635359116022` | `181` | `40` | `2000` |
| `hybrid_w05` | Descriptive | `home_pair_acc` | Primary | `0.6279` | `[0.5995, 0.6543]` | `0.6279207335107956` | `3,381` | `40` | `2000` |
| `hybrid_w05` | Descriptive | `intruder_auc` | Primary | `0.6871` | `[0.6279, 0.7477]` | `0.6871283872665088` | `181` | `40` | `2000` |
| `hybrid_w05` | Descriptive | `home_top1_acc` | Descriptive | `0.5365` | `[0.4927, 0.5805]` | `0.5365117682558841` | `1,657` | `40` | `2000` |
| `hybrid_w05` | Descriptive | `intruder_top1` | Descriptive | `0.4807` | `[0.3989, 0.5668]` | `0.48066298342541436` | `181` | `40` | `2000` |
| `hybrid_bge_plus_roles` | Descriptive | `home_pair_acc` | Primary | `0.6105` | `[0.5794, 0.6397]` | `0.6104702750665484` | `3,381` | `40` | `2000` |
| `hybrid_bge_plus_roles` | Descriptive | `intruder_auc` | Primary | `0.6866` | `[0.6316, 0.7402]` | `0.6865627466456196` | `181` | `40` | `2000` |
| `hybrid_bge_plus_roles` | Descriptive | `home_top1_acc` | Descriptive | `0.5263` | `[0.4814, 0.5688]` | `0.5262522631261316` | `1,657` | `40` | `2000` |
| `hybrid_bge_plus_roles` | Descriptive | `intruder_top1` | Descriptive | `0.4420` | `[0.3606, 0.5272]` | `0.4419889502762431` | `181` | `40` | `2000` |
| `roles_only_mv142_loo_ll` | Descriptive | `home_pair_acc` | Primary | `0.6102` | `[0.5772, 0.6406]` | `0.6101745045844424` | `3,381` | `40` | `2000` |
| `roles_only_mv142_loo_ll` | Descriptive | `intruder_auc` | Primary | `0.6146` | `[0.5537, 0.6683]` | `0.614555380163115` | `181` | `40` | `2000` |
| `roles_only_mv142_loo_ll` | Descriptive | `home_top1_acc` | Descriptive | `0.4683` | `[0.4241, 0.5111]` | `0.4683162341581171` | `1,657` | `40` | `2000` |
| `roles_only_mv142_loo_ll` | Descriptive | `intruder_top1` | Descriptive | `0.4254` | `[0.3497, 0.4944]` | `0.425414364640884` | `181` | `40` | `2000` |

### Paired whole-document cluster bootstrap deltas

| Contrast | Metric | Tier | Delta (4 dec) | 95% CI (4 dec) | Unrounded delta | Unrounded CI lo | Unrounded CI hi | `n` | Docs | Draws |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `roles_plus_marks - roles_only` | `home_pair_acc` | Primary | `+0.0115` | `[-0.0118, +0.0359]` | `0.011535048802129522` | `-0.011751695158087` | `0.03586808930627624` | `3,381` | `40` | `2000` |
| `roles_plus_marks - roles_only` | `intruder_auc` | Primary | `-0.0022` | `[-0.0481, +0.0428]` | `-0.002177058668771381` | `-0.04807571318778854` | `0.04279754365012338` | `181` | `40` | `2000` |
| `roles_plus_marks - roles_only` | `home_top1_acc` | Descriptive | `+0.0169` | `[-0.0089, +0.0452]` | `0.016898008449004243` | `-0.008873901999890882` | `0.04521876167933224` | `1,657` | `40` | `2000` |
| `roles_plus_marks - roles_only` | `intruder_top1` | Descriptive | `-0.0055` | `[-0.0690, +0.0564]` | `-0.00552486187845308` | `-0.06896551724137934` | `0.05642045454545451` | `181` | `40` | `2000` |
| `hybrid_bge_plus_d161 - bge_only` | `home_pair_acc` | Primary | `+0.0311` | `[+0.0166, +0.0450]` | `0.03105590062111796` | `0.016568271597559237` | `0.044953043368496204` | `3,381` | `40` | `2000` |
| `hybrid_bge_plus_d161 - bge_only` | `intruder_auc` | Primary | `+0.0164` | `[-0.0186, +0.0510]` | `0.016443041304919803` | `-0.01864211273881375` | `0.051032375903593184` | `181` | `40` | `2000` |
| `hybrid_bge_plus_d161 - bge_only` | `home_top1_acc` | Descriptive | `+0.0223` | `[+0.0069, +0.0383]` | `0.022329511164755567` | `0.006947093038645095` | `0.03834861314488237` | `1,657` | `40` | `2000` |
| `hybrid_bge_plus_d161 - bge_only` | `intruder_top1` | Descriptive | `+0.0608` | `[+0.0053, +0.1235]` | `0.06077348066298344` | `0.005316378546099271` | `0.1235485211033565` | `181` | `40` | `2000` |
| `hybrid_bge_plus_d161 - roles_only` | `home_pair_acc` | Primary | `+0.0139` | `[-0.0161, +0.0466]` | `0.013901212658976592` | `-0.016105581905467386` | `0.04655179180791476` | `3,381` | `40` | `2000` |
| `hybrid_bge_plus_d161 - roles_only` | `intruder_auc` | Primary | `+0.0497` | `[-0.0030, +0.0994]` | `0.04971717968955536` | `-0.002989468311479232` | `0.09944600471643739` | `181` | `40` | `2000` |
| `hybrid_bge_plus_d161 - roles_only` | `home_top1_acc` | Descriptive | `+0.0392` | `[-0.0070, +0.0863]` | `0.03922751961375981` | `-0.006977622980081586` | `0.08626347853248881` | `1,657` | `40` | `2000` |
| `hybrid_bge_plus_d161 - roles_only` | `intruder_top1` | Descriptive | `+0.0718` | `[+0.0000, +0.1397]` | `0.07182320441988949` | `0.0` | `0.13966780801345594` | `181` | `40` | `2000` |
| `bge_only - roles_only` | `home_pair_acc` | Primary | `-0.0172` | `[-0.0525, +0.0220]` | `-0.01715468796214137` | `-0.052523913296302904` | `0.02196724234040231` | `3,381` | `40` | `2000` |
| `bge_only - roles_only` | `intruder_auc` | Primary | `+0.0333` | `[-0.0207, +0.0854]` | `0.033274138384635554` | `-0.020677945489311986` | `0.0854326164167324` | `181` | `40` | `2000` |
| `bge_only - roles_only` | `home_top1_acc` | Descriptive | `+0.0169` | `[-0.0302, +0.0649]` | `0.016898008449004243` | `-0.030233226569502326` | `0.06491271999474117` | `1,657` | `40` | `2000` |
| `bge_only - roles_only` | `intruder_top1` | Descriptive | `+0.0110` | `[-0.0552, +0.0774]` | `0.011049723756906049` | `-0.055223244717109765` | `0.07739087301587297` | `181` | `40` | `2000` |

## 4. Training-fold-only hybrid weight `w` and standardization `(mean, std)`

All hybrid parameters are fitted strictly on Discovery training folds (maximizing mean of training-fold `home_pair_acc` and `intruder_auc` over `w in {0.0, 0.1, 0.2, 0.3, 0.4, 0.5}`, tie-breaking toward smaller `w`). For Public OOD-01, a single frozen fit on all `24` Discovery documents is transferred with zero test-set tuning.

### Discovery 5-fold CV out-of-fold fits (`discovery_cv.hybrid_oof_params`)

| Hybrid arm | Test fold | Selected `w` | Primary `mean` (BGE) | Primary `std` (BGE) | Secondary `mean` | Secondary `std` | Best train obj |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hybrid_bge_plus_d161` | `0` | `0.2` | `0.5772766908084843` | `0.09019693423009206` | `0.4822240432539002` | `0.2827828443026281` | `0.7514973740921889` |
| `hybrid_bge_plus_d161` | `1` | `0.3` | `0.5714026471924591` | `0.08720022946457902` | `0.4977531312481888` | `0.2646266600316453` | `0.7807303396502792` |
| `hybrid_bge_plus_d161` | `2` | `0.3` | `0.5806825427022443` | `0.0880815257880024` | `0.5057102788778178` | `0.27807369760962347` | `0.7666550644725881` |
| `hybrid_bge_plus_d161` | `3` | `0.3` | `0.5746995340901301` | `0.08966848496172862` | `0.49375537528408364` | `0.27247111236643984` | `0.7657080316137711` |
| `hybrid_bge_plus_d161` | `4` | `0.2` | `0.5802860520489028` | `0.08970521445864828` | `0.5040242064573924` | `0.27573929919355517` | `0.770204743686437` |
| `hybrid_bge_plus_roles` | `0` | `0.1` | `0.5772766908084843` | `0.09019693423009206` | `0.5143042408649742` | `0.3572939094921584` | `0.7505744319257703` |
| `hybrid_bge_plus_roles` | `1` | `0.3` | `0.5714026471924591` | `0.08720022946457902` | `0.5203159796911971` | `0.33276594923056` | `0.7729393964571017` |
| `hybrid_bge_plus_roles` | `2` | `0.4` | `0.5806825427022443` | `0.0880815257880024` | `0.5337470286668929` | `0.35471161258029005` | `0.7625334193708544` |
| `hybrid_bge_plus_roles` | `3` | `0.1` | `0.5746995340901301` | `0.08966848496172862` | `0.5232044570474869` | `0.34345702939071293` | `0.7598301712601132` |
| `hybrid_bge_plus_roles` | `4` | `0.2` | `0.5802860520489028` | `0.08970521445864828` | `0.5420384529259894` | `0.3450679595694841` | `0.767375411173842` |

### All-24-doc Discovery fit frozen-transferred to Public OOD-01 (`public_ood.hybrid_frozen_transfer_params`)

| Hybrid arm | Source fit | Selected `w` | Primary `mean` (BGE) | Primary `std` (BGE) | Secondary `mean` | Secondary `std` | Best train obj |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hybrid_bge_plus_d161` | All `24` Discovery docs | `0.3` | `0.5768997376096486` | `0.08909242276824694` | `0.49670433947952075` | `0.27494760668687707` | `0.767136363751707` |
| `hybrid_bge_plus_roles` | All `24` Discovery docs | `0.2` | `0.5768997376096486` | `0.08909242276824694` | `0.5269312106012589` | `0.3468590979174298` | `0.7627096752436469` |

## 5. Private Step 2 artifact digests

All private artifacts live under `/work/embed-write/output/moves/mv143-r313/` (`2` files total; `freeze.json` unchanged from Step 1):

```text
d15310fdec73af7f2f89a1707920939eb9bfcc6cc5a45ccfc41252129fe8cb3b  output/moves/mv143-r313/freeze.json
55710f176a5ef4508228ab62404c52ab34eeb36ac8501967f53fea3a96636c08  output/moves/mv143-r313/results.json
```

## 6. Limits, caveats, and next step

- **LLM-built and provisional:** both discovery and public OOD-01 reference roles (`MV-134`) are two local language models agreeing, student 9-head role+mark predictions come from `MV-135` OOF and the `MV-141`-cleared `MV-135` production serve bundle, and `BGE-M3` embeddings come from `MV-92` and `public-ood-rd04`. **No person judged a sentence.**
- **Not a `G-05` pass:** unwired by design in product code; changes no flag, gate, or default.
- **`test_half` untouched:** locked private `test_half` (`29` documents) and `MV-33` (`7` documents) were never opened; only their document IDs were compared (`0` overlap). Zero corpus document IDs or corpus text appear in this record.
- **Fixed blend family:** `Arm D` (`hybrid_bge_plus_d161`) uses raw (uncentered) `bge_only` and tunes only a single scalar `w in {0.0, 0.1, 0.2, 0.3, 0.4, 0.5}` plus per-arm standardization on Discovery training folds; whether centering `BGE-M3` (`bge_centered`) before blending changes the hybrid gain is outside this frozen protocol.
- **Unaudited:** independent D-023 clean-room audit is required before any downstream row relies on these results.
