# MV-141 step 2: public OOD-01 collapse check results for the MV-135 production serve bundle

> **Disclaimer (D-034, D-171):** strictly **LLM-built and provisional**, `$0.00` USD, everything local and offline. Both the training labels (`MV-134`) and the public OOD-01 evaluation reference (`table-public.jsonl`) are two local language models agreeing. **No person judged a sentence**, it is **not a gate pass**, it is **unwired by design**, and it changes no flag, gate, or default. The locked private `test_half` (`29` documents) was never opened: only its document ids were compared (`0` overlap). **Unaudited** until the independent D-023 clean-room audit completes.

- **Row, rulings, and lane:** `MV-141` (`docs/todo-09-corpus.md`), `D-171` (`docs/decisions.md`), under `D-034`, `D-023`, `D-069`, `D-081`, `D-102`, `D-166`, `D-169`; lane `R313/A656`, pinned base `3312037aadc958cd1f7f2582bc9584356ef0c08d`, executed on 2026-12-21 (UTC).
- **Frozen preregistration (Step 1, unchanged):** `docs/discovery/mv141-prod-ood-check-r313.md` (`PR #1733`, merge `56c10cd5`, `experiments/d171_mv141_prod_ood_check.py`, `82` tracked Python files pinned, `12` upstream/input files pinned; zero code or freeze modifications).
- **Production serve bundle tested:** `output/moves/mv135p-r313/bundle/` (`bundle_sha256: 0ac18493de0589100b3ffea8b30e9424ccc74eea4a8e65e337c671c47910454c`, seed `135101`, `9/9` heads `shown: true`).
- **Population and isolation (verified by `verify-freeze --allow-step2`, `ok: true`):** `40` public OOD-01 documents (`30` arXiv papers, `10` Gutenberg books), `3,360` sentences, `2,283` agreed public roles; `test_half_docs_checked: 29` (`test_half_overlap: 0`), `discovery_docs_checked: 24` (`discovery_overlap: 0`, `discovery_test_half_overlap: 0`).
- **Bootstrap:** `2,000` whole-document bootstrap draws, seed `141001`, linear 2.5%–97.5% quantiles (`2,000/2,000` finite draws on every metric).

## 1. Verdict and frozen threshold checks (D-171 verbatim)

- **Observed verdict:** **`no_collapse_detected`**
- **What this verdict leads to (D-171 verbatim):** `checkpoint is cleared for rebuilding MV-123 (PR #1655) step 1 freeze (still never running test_half without operator authorization)`
- **No flag, gate, or default changes.**

Evaluated deterministically in strict priority order by `evaluate_verdict` from unrounded figures on agreed public sentences at frozen calibration (`role_accept_tau = 0.7301686230853879`, `role_temperature = 1.7187544612595582`, per-mark temperatures and thresholds verbatim from `bundle/calibration.json`):

| Check | Frozen rule | Observed (4 dec) | Observed (unrounded) | Status |
| --- | --- | ---: | ---: | --- |
| Collapse screen: `role_kappa` | `< 0.55` triggers `collapsed_on_public` | `0.7233` | `0.7233325133236445` | Not collapsed |
| Collapse screen: min mark head F1 | `< 0.25` triggers `collapsed_on_public` | `0.8077` (`causal_or_explanatory`) | `0.8076602830974188` | Not collapsed |
| Collapse screen: `calibrated_error_accepted` (`E`) | `>= 0.20` triggers `collapsed_on_public` | `0.0781` | `0.07805724197745013` | Not collapsed |
| Collapse screen: accepted agreed roles | `0` triggers `collapsed_on_public` | `1,153` | `1153` | Not collapsed |
| Clear rule: `role_kappa >= 0.65` | `>= 0.65` | `0.7233` | `0.7233325133236445` | **Pass** (`0.723333 >= 0.65`) |
| Clear rule: `states_own_conclusion` F1 `>= 0.75` | `>= 0.75` | `0.8817` | `0.8817204301075269` | **Pass** (`0.881720 >= 0.75`) |
| Clear rule: all `8` mark heads F1 `>= 0.25` | min F1 `>= 0.25` | `0.8077`–`0.9263` | min `0.8076602830974188` | **Pass** (all `8` marks F1 `>= 0.25`) |
| Clear rule: `calibrated_error_accepted <= 0.13` | `<= 0.13` | `0.0781` | `0.07805724197745013` | **Pass** (`0.078057 <= 0.13`) |

## 2. Role head and calibrated cutoff metrics (2,283 agreed public roles)

Frozen role calibration: `role_accept_tau = 0.7301686230853879`, `T = 1.7187544612595582` (`1.7188`). Counts: `n_sentences = 3,360`, `n_documents = 40`, `n_agreed_roles = 2,283`, `n_accepted_agreed = 1,153`, `n_accepted_all = 1,396`.

| Metric | Value (4 dec) | Value (unrounded) | 95% CI (4 dec) | 95% CI (unrounded) | Finite draws |
| --- | ---: | ---: | --- | --- | ---: |
| Role Cohen's kappa | `0.7233` | `0.7233325133236445` | `[0.6974, 0.7482]` | `[0.6974148859950778, 0.7481763023355154]` | `2000` |
| Role macro-F1 | `0.7438` | `0.743792906146482` | `[0.7184, 0.7660]` | `[0.7184159972851185, 0.7660068047602672]` | `2000` |
| Calibrated accepted role error (`E`) | `0.0781` | `0.07805724197745013` | `[0.0619, 0.0952]` | `[0.061890526510938085, 0.09515275309237718]` | `2000` |
| Coverage on agreed roles (`coverage_agreed`) | `0.5050` | `0.5050372317126588` | `[0.4736, 0.5340]` | `[0.47363121935144537, 0.5340191940685917]` | `2000` |
| Coverage on all sentences (`coverage_all`) | `0.4155` | `0.4154761904761905` | `[0.3881, 0.4423]` | `[0.3880952380952381, 0.44226190476190474]` | `2000` |
| Role error without cutoff (`error_without_cutoff`) | `0.2339` | `0.23390275952693823` | — | — | — |

## 3. Mark heads (all 8 heads on agreed public sentences)

`states_own_conclusion` is highlighted per D-171 (`f1 = 0.8817`, unrounded `0.8817204301075269`, 95% CI `[0.8493, 0.9067]`; `kappa = 0.8291`, unrounded `0.8291258909949135`, 95% CI `[0.7970, 0.8568]`). Every mark head had `2,000/2,000` finite bootstrap draws.

| Mark head | `n_agreed` | `n_pos` | `n_pred_pos` | `T` (frozen) | Threshold | F1 (4 dec) | F1 95% CI (4 dec) | Kappa (4 dec) | Kappa 95% CI (4 dec) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `hedged` | `3,196` | `196` | `184` | `1.2365` | `0.400` | `0.9263` | `[0.8963, 0.9515]` | `0.9217` | `[0.8900, 0.9483]` |
| `cites_source` | `3,231` | `422` | `397` | `1.3185` | `0.450` | `0.9182` | `[0.8786, 0.9535]` | `0.9063` | `[0.8605, 0.9467]` |
| `quantified` | `3,231` | `272` | `324` | `1.2373` | `0.425` | `0.8691` | `[0.8066, 0.9104]` | `0.8559` | `[0.7918, 0.8987]` |
| `evaluative` | `2,916` | `395` | `389` | `1.2998` | `0.375` | `0.8367` | `[0.8032, 0.8682]` | `0.8114` | `[0.7729, 0.8492]` |
| `comparative_or_contrastive` | `3,024` | `268` | `244` | `1.2256` | `0.375` | `0.8242` | `[0.7797, 0.8608]` | `0.8080` | `[0.7594, 0.8483]` |
| `causal_or_explanatory` | `2,889` | `561` | `640` | `1.3026` | `0.400` | `0.8077` | `[0.7796, 0.8335]` | `0.7575` | `[0.7236, 0.7891]` |
| `signposting_or_metadiscourse` | `3,128` | `458` | `451` | `1.3884` | `0.375` | `0.8669` | `[0.8298, 0.8993]` | `0.8443` | `[0.8023, 0.8822]` |
| **`states_own_conclusion`** | **`2,869`** | **`864`** | **`903`** | **`1.4230`** | **`0.450`** | **`0.8817`** | **`[0.8493, 0.9067]`** | **`0.8291`** | **`[0.7970, 0.8568]`** |

Unrounded mark head values matching `output/moves/mv141-r313/results.json`:

| Mark head | F1 (unrounded) | F1 95% CI (unrounded) | Kappa (unrounded) | Kappa 95% CI (unrounded) |
| --- | ---: | --- | ---: | --- |
| `hedged` | `0.9263157894736842` | `[0.8963372984139678, 0.951503948446696]` | `0.9216633752118436` | `[0.8899604090525071, 0.9482867402324852]` |
| `cites_source` | `0.9181929181929182` | `[0.8785697596795727, 0.9535469466665611]` | `0.9063324680966509` | `[0.8604881311403972, 0.9467480672888869]` |
| `quantified` | `0.8691275167785235` | `[0.8066477768090672, 0.9103696984585924]` | `0.855941969338409` | `[0.7917523786734291, 0.8986769029411903]` |
| `evaluative` | `0.8367346938775511` | `[0.8032323789714965, 0.868239582867284]` | `0.8113798327702073` | `[0.772946712491323, 0.8491756271529834]` |
| `comparative_or_contrastive` | `0.82421875` | `[0.7797322725339624, 0.8607608489415336]` | `0.808000541797413` | `[0.7593688920684508, 0.8483424219950642]` |
| `causal_or_explanatory` | `0.8076602830974188` | `[0.7796311504837812, 0.8334763907338869]` | `0.7574659044944247` | `[0.7235975100712293, 0.7890644426073457]` |
| `signposting_or_metadiscourse` | `0.8668866886688669` | `[0.8298000917529207, 0.8992892854678328]` | `0.8442587468871334` | `[0.8022870520142493, 0.8821689445351005]` |
| `states_own_conclusion` | `0.8817204301075269` | `[0.8493141257106223, 0.9067434653541141]` | `0.8291258909949135` | `[0.7969603626990401, 0.8567958097830933]` |

## 4. Stratum breakdown (`arxiv` vs `gutenberg`, descriptive only)

### Role metrics by stratum

| Stratum | Docs | Sentences | Agreed roles | Accepted (agreed / all) | Role kappa (95% CI) | Role macro-F1 (95% CI) | Calibrated error `E` (95% CI) | `coverage_agreed` (95% CI) | `coverage_all` (95% CI) | Error w/o cutoff |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- | ---: |
| `arxiv` | `30` | `2,520` | `1,776` | `945` / `1,123` | `0.7391` `[0.7152, 0.7636]` | `0.7408` `[0.7062, 0.7728]` | `0.0730` `[0.0561, 0.0919]` | `0.5321` `[0.5043, 0.5589]` | `0.4456` `[0.4194, 0.4706]` | `0.2179` |
| `gutenberg` | `10` | `840` | `507` | `208` / `273` | `0.6448` `[0.5766, 0.7033]` | `0.6806` `[0.5978, 0.7302]` | `0.1010` `[0.0638, 0.1355]` | `0.4103` `[0.3327, 0.4800]` | `0.3250` `[0.2762, 0.3690]` | `0.2899` |

Unrounded stratum role values:
- `arxiv`: `kappa = 0.7391278604151564` (`[0.7151557635218586, 0.7636436944108159]`), `macro_f1 = 0.7408471918615758` (`[0.7062120403814608, 0.7727994429480387]`), `calibrated_error_accepted = 0.07301587301587302` (`[0.05612024982406756, 0.09192951008369103]`), `coverage_agreed = 0.5320945945945946` (`[0.5043417318039345, 0.5588605907996843]`), `coverage_all = 0.44563492063492066` (`[0.41944444444444445, 0.47063492063492063]`), `error_without_cutoff = 0.2179054054054054`.
- `gutenberg`: `kappa = 0.6447921531994395` (`[0.5766046647356545, 0.7032828682085047]`), `macro_f1 = 0.6805819020620896` (`[0.5978429024261935, 0.7301963013458921]`), `calibrated_error_accepted = 0.10096153846153846` (`[0.06382495164410057, 0.13551599873277362]`), `coverage_agreed = 0.41025641025641024` (`[0.3327331367988316, 0.48000417536534445]`), `coverage_all = 0.325` (`[0.2761904761904762, 0.36904761904761907]`), `error_without_cutoff = 0.28994082840236685`.

### Mark heads by stratum

| Mark head | `arxiv` `n_agreed` (`pos`/`pred`) | `arxiv` F1 | `arxiv` kappa | `gutenberg` `n_agreed` (`pos`/`pred`) | `gutenberg` F1 | `gutenberg` kappa |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hedged` | `2,428` (`90`/`87`) | `0.9379` | `0.9355` | `768` (`106`/`97`) | `0.9163` | `0.9035` |
| `cites_source` | `2,447` (`365`/`344`) | `0.9394` | `0.9291` | `784` (`57`/`53`) | `0.7818` | `0.7654` |
| `quantified` | `2,418` (`229`/`277`) | `0.8696` | `0.8545` | `813` (`43`/`47`) | `0.8667` | `0.8589` |
| `evaluative` | `2,284` (`152`/`156`) | `0.8247` | `0.8120` | `632` (`243`/`233`) | `0.8445` | `0.7507` |
| `comparative_or_contrastive` | `2,298` (`185`/`162`) | `0.8242` | `0.8099` | `726` (`83`/`82`) | `0.8242` | `0.8017` |
| `causal_or_explanatory` | `2,151` (`385`/`477`) | `0.8121` | `0.7656` | `738` (`176`/`163`) | `0.7965` | `0.7359` |
| `signposting_or_metadiscourse` | `2,325` (`437`/`438`) | `0.8777` | `0.8494` | `803` (`21`/`13`) | `0.5882` | `0.5798` |
| `states_own_conclusion` | `2,161` (`372`/`415`) | `0.8158` | `0.7749` | `708` (`492`/`488`) | `0.9347` | `0.7879` |

## 5. Per-role breakdown (all 9 role classes, descriptive only)

| Role class | `n_agreed` | `n_shown_as` | `n_accepted_agreed_as` | F1 (4 dec) | Kappa OvR (4 dec) | Error when shown as | Error when agreed as | Coverage when agreed as |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `propose_or_recommend` | `88` | `27` | `30` | `0.7500` | `0.7416` | `0.0000` | `0.1000` | `0.3409` |
| `state_limitation_or_caveat` | `182` | `79` | `83` | `0.7463` | `0.7263` | `0.0380` | `0.0843` | `0.4560` |
| `compare_or_contrast` | `175` | `35` | `54` | `0.6483` | `0.6255` | `0.0571` | `0.3889` | `0.3086` |
| `define_or_classify` | `194` | `70` | `80` | `0.7718` | `0.7528` | `0.0286` | `0.1500` | `0.4124` |
| `describe_method_or_procedure` | `446` | `271` | `270` | `0.8198` | `0.7763` | `0.0517` | `0.0481` | `0.6054` |
| `report_finding_or_observation` | `452` | `247` | `217` | `0.7497` | `0.6864` | `0.1579` | `0.0415` | `0.4801` |
| `explain_mechanism_or_cause` | `318` | `167` | `172` | `0.7821` | `0.7447` | `0.0419` | `0.0698` | `0.5409` |
| `provide_background_or_context` | `400` | `247` | `237` | `0.7709` | `0.7159` | `0.0931` | `0.0549` | `0.5925` |
| `other` | `28` | `10` | `10` | `0.6552` | `0.6507` | `0.0000` | `0.0000` | `0.3571` |

## 6. Side-by-side comparison with MV-135 step 2 fold models (stored public figures)

Reference figures are read verbatim from `docs/discovery/mv135-retrain-results-r313.md` and `docs/discovery/mv138-role-cutoff-public-results-r313.md` (never refitted). The single all-discovery production serve bundle lands squarely inside (and near the top of) the `13` normal fold models' range on every public metric, and far from the `2` collapsed fold models:

| Model / group on public OOD-01 | `E` (`calibrated_error_accepted`) | `coverage_agreed` | `error_without_cutoff` | `role_kappa` | `states_own_conclusion` kappa |
| --- | ---: | ---: | ---: | ---: | ---: |
| **MV-135 production bundle (`MV-141`, seed `135101`)** | **`0.0781`** | **`0.5050`** | **`0.2339`** | **`0.7233`** | **`0.8291`** |
| MV-135 step 2: `13` normal fold models (range) | `0.0703`–`0.0854` | `0.4555`–`0.5169` | `0.2304`–`0.2646` | `0.6869`–`0.7277` | `0.7966`–`0.8334` |
| MV-135 step 2: collapsed fold 0, seed `84001` | `0.6402` | `0.2155` | `0.7464` | `0.1217` | — (`quantified` kappa `0.3042`) |
| MV-135 step 2: collapsed fold 2, seed `84003` | `0.3772` | `0.3228` | `0.5642` | `0.3325` | `0.6053` (`comparative_or_contrastive` kappa `0.2440`) |
| MV-135 step 2: all `15` models pooled / ensemble | `0.1339` `[0.1192, 0.1493]` (mean) | `0.4626` (mean) | — | `0.7219` (15-model ensemble) | `0.8339` (ensemble) / `0.8002` (single mean) |

## 7. Runtime, compute leases, and SHA-256 digests

### Inference telemetry (`score_meta.json`)

- **Device / card / precision:** `cuda`, `NVIDIA GeForce RTX 3090`, `bfloat16 autocast`, offline (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO`).
- **Throughput / latency (`264` timed section units, `3,360` sentences across `40` documents):**
  - `latency_total_s`: `8.6576` s
  - `latency_mean_ms`: `32.7887` ms (`32.78870936342035`)
  - `latency_p50_ms`: `29.0376` ms (`29.037571512162685`)
  - `latency_p95_ms`: `50.2244` ms (`50.22439063177443`)
  - `latency_max_ms`: `282.7274` ms (`282.7273510629311`)
- **Peak VRAM:** `1,595.56` MB (`1595.56494140625` MB).
- **Cloud spend:** `$0.00` USD. No llama-swap model was loaded (`D-089` unload N/A).

### `gq` compute leases (Step 2 execution)

- `verify-freeze` (`cpu:1`, `-e 3m`, thread caps `1`): lease `f8563208ba` (`ok: true`, `files: ["freeze.json"]`)
- `score` (`gpu.3090:1 -c cpu:2`, `-e 15m`, thread caps `2`): lease `0d2cf8251c` (`44` s wall time)
- `evaluate` (`cpu:2`, `-e 10m`, thread caps `2`): lease `07ea6d5c05` (`10` s wall time)
- `verify-freeze --allow-step2` (`cpu:1`, `-e 3m`, thread caps `1`): lease `6ba0f64b7c` (`ok: true`, `files: ["freeze.json", "predictions.npz", "results.json", "score_meta.json"]`)

### Artifact SHA-256 digests

```text
384730648863c4470fd6d1c31e6246bb9e2eec44a21a096bc884c417f8e61d94  output/moves/mv141-r313/freeze.json
50283f3a8488f3ae6922bcff2e5fb96b37287760323f3e761de36f6ac1ac9320  output/moves/mv141-r313/predictions.npz
8b2d34be3c531f61e0c7124240df272ed77f52e7eec5d1ffb081d1df14d79de7  output/moves/mv141-r313/score_meta.json
2ee9083c5bd2c2bc3497e015574e00b85ce44e8d11f8bd43b2df0c9c479016ad  output/moves/mv141-r313/results.json
0ac18493de0589100b3ffea8b30e9424ccc74eea4a8e65e337c671c47910454c  bundle_sha256 (output/moves/mv135p-r313/bundle/)
c86f4fa93e6ebba00c275fb764208959365a8f8ed937d39d4f7abdb7666490ba  public_keys_sha256 (score_meta.json)
```

## 8. Limits (D-171, verbatim from Step 1 Section 7)

- **LLM-built and provisional:** both the training labels (`MV-134`) and the public OOD-01 evaluation reference (`table-public.jsonl`) are two local language models agreeing. **No person judged a sentence.** Agreement with two local readers is not human correctness.
- **Not a gate pass:** this check is an offline collapse screen, unwired by design in product code, and changes no flag, gate, or default.
- **Public text only:** OOD-01 contains `30` arXiv papers and `10` Gutenberg books (`40` documents total). With `10` books, book-stratum confidence intervals are wide, and other text genres are untested.
- **`test_half` untouched:** the locked private `test_half` (`29` documents) was never opened; only its document ids were compared for `0` overlap.
- **Not a held-out private evaluation:** passing `no_collapse_detected` rules out gross OOD collapse on public text so `MV-123` (`PR #1655`) can be rebuilt safely; actual evaluation on private `test_half` belongs to `MV-123` and requires explicit operator authorization.
- **Spend:** `$0.00` USD; all inference and evaluation ran locally and offline.
