# MV-138 step 2: does the role cut-off fitted on private reports hold on public text, results

- **Status:** run once, as frozen. **LLM-built and provisional:** the training labels and the reference are two local readers agreeing; no person checked a label, it is no gate pass, and it changes no flag, gate or default. `$0.00` USD; `test_half` was not opened (only document ids were checked: `0` overlap).
- **Row, rulings and lane:** MV-138 of `docs/todo-09-corpus.md`; D-166, D-023, D-034, D-069, D-081, D-123, D-125, D-169; lane `R313/A651`, Gemini Neon (Medium), pinned base `ebb2c72331a40e5e9d491a721db4ee0d3dddd143`.
- **Bound by:** `docs/discovery/mv138-role-cutoff-public-r313.md`, `experiments/d166_role_cutoff_public.py`, `experiments/preregistration/d166_role_cutoff_public.json` (sha256 `2ac3f7b83776293bba0c5e6ea9c9383f5e65337e1b21227eb4cfe1a7184597f9`), and private `freeze.json` (sha256 `4af512e08617918323940cd254039f19ba5f32386b63fd1e59b6c9b655a1d963`). Before `evaluate`, a separate commit (`95adc200`) applied the two minor points of A644's review (`tests/test_d166_role_cutoff_public.py` and one clarifying sentence in section 3 of the freeze record); the module, preregistration record and private freeze stayed byte for byte. No figure was looked at before `evaluate` ran, and no other arm, bar, subset or seed was computed after it.
- **What it speaks of:** E counts only the `2,283` of `3,360` public sentences on whose role both readers of MV-134 agree (the easier ones; agreement with two local readers, not correctness), and speaks of MV-135's `15` fold models (each trained on about 80 % of the `24` private discovery documents), not of the served production checkpoint (trained on all `24`).

## 1. The reading and what it leads to

| Field | Value |
| --- | --- |
| Role temperature | `1.7188` (unrounded `1.7187544612595582`) |
| Role cut-off (`role_accept_tau`) | `0.7302` (unrounded `0.7301686230853879`) |
| `equal_to_the_production_checkpoint` | `false` (no production `calibration.json` existed yet, not that the numbers differ) |
| **Figure E** (mean over 15 models) | **`0.1339`** (unrounded `0.1338986666150509`) |
| **95 % interval of E** (2,000 document draws, seed `138001`) | **`0.1192` to `0.1493`** (unrounded `0.11917652412991024` to `0.1493248485003288`) |
| Mean agreed sentences shown per model | `1,056.1` of `2,283` across `40` documents (`2,000` finite draws) |
| **Reading** | **the promise does not carry over** |

**Rule that gave the reading (row MV-138, checked in order from unrounded values):**

1. **(a) no cut-off to test:** does not apply (`role_accept_tau` is `0.7301686230853879`, not null).
2. **(b) the promise carries over:** does not apply (upper end of E is `0.1493248485003288`, not under `0.13`).
3. **(c) the promise does not carry over:** **applies** (lower end of E is `0.11917652412991024`, above `0.10`).

**What it leads to (in the row's words):** on a kind of text the model was not trained on, a role is the candidate for being shown only after the slow layer confirms it, and this is named to the operator with G-04. No flag, gate or default changes.

**MV-135 status:** MV-135's audited readings (`role`: `no clear difference`, `marks`: `uncertain`, `states_own_conclusion`: `usable`, `leads_to`: `production_checkpoint`) give `checkpoint_follows: true`: a production checkpoint with this cut-off follows.

### Surprising figure: two of the 15 models drive E upward

All 15 individual model values of E (ordered by `(fold, seed)` as stored in `results.json`):

| Fold | Seed 1 (`84001`) | Seed 2 (`84002`) | Seed 3 (`84003`) |
| --- | ---: | ---: | ---: |
| Fold 0 | `0.6402` | `0.0725` | `0.0708` |
| Fold 1 | `0.0833` | `0.0812` | `0.0854` |
| Fold 2 | `0.0745` | `0.0704` | `0.3772` |
| Fold 3 | `0.0817` | `0.0800` | `0.0793` |
| Fold 4 | `0.0705` | `0.0712` | `0.0703` |

Two of the 15 models — fold 0 seed 1 (`0.6402`) and fold 2 seed 3 (`0.3772`) — have far higher error above the cut-off than the other 13 models, each of which lies between `0.0703` and `0.0854`. Those two are the same two models that MV-135's published record (`docs/discovery/mv135-retrain-results-r313.md`, section 7) noted as having failed on unseen text while passing every frozen training check. Both models also show far fewer agreed sentences (`0.2155` and `0.3228`, against `0.4555` to `0.5169` for the other 13) and have much higher error without a cut-off (`0.7464` and `0.5642`, against `0.2304` to `0.2646`). No subset excluding them was computed: the freeze binds the reading to all 15 models and forbids any other subset after `evaluate`.

## 2. Calibration numbers

Computed from MV-135's private out-of-fold predictions by the production checkpoint's calibration function (`_calibrate_head` of MV-122); nothing was fitted on public text and nothing was written to MV-135's production folder. `equal_to_the_production_checkpoint` is `false` because no `calibration.json` existed yet for the production checkpoint, not because any number differed; once that file exists, the comparison is made by hand.

| Head | Temperature | Threshold / cut-off |
| --- | ---: | ---: |
| `role` | `1.7188` | `0.7302` (`role_accept_tau`) |
| `hedged` | `1.2365` | `0.4000` |
| `cites_source` | `1.3185` | `0.4500` |
| `quantified` | `1.2373` | `0.4250` |
| `evaluative` | `1.2998` | `0.3750` |
| `comparative_or_contrastive` | `1.2256` | `0.3750` |
| `causal_or_explanatory` | `1.3026` | `0.4000` |
| `signposting_or_metadiscourse` | `1.3884` | `0.3750` |
| `states_own_conclusion` | `1.4230` | `0.4500` |

## 3. Figures beside, deciding nothing

### 3.1 Share shown and error without a cut-off

| Figure | Value | 95 % interval | Sentences | Finite draws |
| --- | ---: | ---: | ---: | ---: |
| `shown_of_agreed` | `0.4626` | `0.4371` to `0.4874` | `2,283.0` | `2,000` |
| `shown_of_all` | `0.3859` | `0.3655` to `0.4074` | `3,360.0` | `2,000` |
| `wrong_without_a_cutoff` | `0.3042` | `0.2854` to `0.3230` | `2,283.0` | `2,000` |

### 3.2 By source (arXiv and books apart)

| Source | Figure | Value | 95 % interval | Sentences | Finite draws |
| --- | --- | ---: | ---: | ---: | ---: |
| arXiv | `E` | `0.1257` | `0.1118` to `0.1411` | `856.2` | `2,000` |
| arXiv | `shown_of_agreed` | `0.4821` | `0.4585` to `0.5071` | `1,776.0` | `2,000` |
| arXiv | `wrong_without_a_cutoff` | `0.2907` | `0.2729` to `0.3081` | `1,776.0` | `2,000` |
| books | `E` | `0.1578` | `0.1281` to `0.1880` | `199.9` | `2,000` |
| books | `shown_of_agreed` | `0.3942` | `0.3427` to `0.4460` | `507.0` | `2,000` |
| books | `wrong_without_a_cutoff` | `0.3515` | `0.3091` to `0.3932` | `507.0` | `2,000` |

### 3.3 Each role

Where `interval` is `none`, at least one bootstrap draw had a model with zero sentences in that cell (the number of usable draws is shown). Where `value` is `none`, at least one model showed zero agreed sentences as that role in the full population (fold 0 seed 1 for `compare_or_contrast` and `define_or_classify`; fold 2 seed 3 for `other`).

| Role | Wrong when shown as it (95 % interval; draws; n) | Wrong when agreed as it (95 % interval; draws; n) | Shown when agreed as it (95 % interval; draws; n) |
| --- | --- | --- | --- |
| `propose_or_recommend` | `0.0598` (none; `1,971`; `24.2`) | `0.1600` (`0.1019` to `0.2618`; `2,000`; `27.3`) | `0.3106` (`0.2033` to `0.3941`; `2,000`; `88.0`) |
| `state_limitation_or_caveat` | `0.1471` (none; `1,266`; `65.7`) | `0.1953` (`0.1599` to `0.2384`; `2,000`; `70.9`) | `0.3894` (`0.3281` to `0.4488`; `2,000`; `182.0`) |
| `compare_or_contrast` | none (none; `0`; `29.7`) | `0.4582` (`0.3323` to `0.5799`; `2,000`; `49.8`) | `0.2846` (`0.2362` to `0.3371`; `2,000`; `175.0`) |
| `define_or_classify` | none (none; `0`; `58.0`) | `0.2287` (`0.1459` to `0.3349`; `2,000`; `69.3`) | `0.3574` (`0.2967` to `0.4170`; `2,000`; `194.0`) |
| `describe_method_or_procedure` | `0.0950` (`0.0758` to `0.1180`; `2,000`; `231.5`) | `0.0720` (`0.0500` to `0.0996`; `2,000`; `225.0`) | `0.5045` (`0.4517` to `0.5572`; `2,000`; `446.0`) |
| `report_finding_or_observation` | `0.1734` (`0.1162` to `0.2495`; `2,000`; `231.5`) | `0.1330` (`0.1072` to `0.1684`; `2,000`; `216.5`) | `0.4791` (`0.4146` to `0.5475`; `2,000`; `452.0`) |
| `explain_mechanism_or_cause` | `0.1224` (`0.0948` to `0.1508`; `2,000`; `161.1`) | `0.1199` (`0.0895` to `0.1539`; `2,000`; `159.1`) | `0.5002` (`0.4387` to `0.5701`; `2,000`; `318.0`) |
| `provide_background_or_context` | `0.1452` (`0.1145` to `0.1763`; `2,000`; `246.7`) | `0.0831` (`0.0538` to `0.1170`; `2,000`; `228.3`) | `0.5707` (`0.5201` to `0.6184`; `2,000`; `400.0`) |
| `other` | none (none; `0`; `7.6`) | `0.2330` (none; `1,951`; `9.9`) | `0.3524` (`0.2131` to `0.5714`; `2,000`; `28.0`) |

### 3.4 E on private text, nested

Three seeds pooled, without an interval (from the production checkpoint's nested triage on private out-of-fold predictions):

| Metric | Value |
| --- | ---: |
| `error_accepted` (E on private text, nested) | `0.1032` |
| `coverage` | `0.5203` |
| `error_all` | `0.2569` |

### 3.5 Each reader alone (all `3,360` sentences; `3,355` where both answered)

| Subset | Comparison | Value | 95 % interval | Sentences | Finite draws |
| --- | --- | ---: | ---: | ---: | ---: |
| Shown | Model against Gemma | `0.2033` | `0.1810` to `0.2267` | `1,294.5` | `2,000` |
| Shown | Model against Qwen | `0.2226` | `0.2004` to `0.2440` | `1,294.5` | `2,000` |
| Shown | Gemma against Qwen | `0.1906` | `0.1653` to `0.2138` | `1,294.5` | `2,000` |
| All | Model against Gemma | `0.4011` | `0.3821` to `0.4192` | `3,355.0` | `2,000` |
| All | Model against Qwen | `0.4178` | `0.3974` to `0.4386` | `3,355.0` | `2,000` |
| All | Gemma against Qwen | `0.3195` | `0.2901` to `0.3504` | `3,355.0` | `2,000` |

### 3.6 Each mark at its threshold

| Mark | Kappa | Wrong when yes (95 % interval; n) | Missed (95 % interval; n) |
| --- | ---: | --- | --- |
| `hedged` | `0.8612` | `0.0660` (`0.0389` to `0.0917`; `170.6`) | `0.1871` (`0.1464` to `0.2297`; `196.0`) |
| `cites_source` | `0.8469` | `0.0578` (`0.0353` to `0.0831`; `358.3`) | `0.1924` (`0.1431` to `0.2518`; `422.0`) |
| `quantified` | `0.7810` | `0.2689` (`0.1998` to `0.3682`; `341.1`) | `0.1069` (`0.0841` to `0.1387`; `272.0`) |
| `evaluative` | `0.7693` | `0.1769` (`0.1484` to `0.2134`; `375.9`) | `0.2209` (`0.1738` to `0.2793`; `395.0`) |
| `comparative_or_contrastive` | `0.7484` | `0.1756` (`0.1339` to `0.2230`; `243.5`) | `0.2736` (`0.2340` to `0.3130`; `268.0`) |
| `causal_or_explanatory` | `0.7164` | `0.2682` (`0.2383` to `0.3023`; `632.4`) | `0.1764` (`0.1417` to `0.2116`; `561.0`) |
| `signposting_or_metadiscourse` | `0.8331` | `0.1290` (`0.0947` to `0.1661`; `443.9`) | `0.1560` (`0.1196` to `0.2029`; `458.0`) |
| `states_own_conclusion` | `0.8002` | `0.1608` (`0.1235` to `0.2109`; `915.7`) | `0.1125` (`0.0887` to `0.1437`; `864.0`) |

All `2,000` draws were finite for every mark figure above.

### 3.7 The old model (MV-84's predictions with MV-122's numbers on the new labels)

Role temperature `1.5143` (unrounded `1.5142742734048371`), cut-off `0.7166` (unrounded `0.7166348850787811`):

| Figure | Value | 95 % interval | Sentences | Finite draws |
| --- | ---: | ---: | ---: | ---: |
| `E` | `0.1099` | `0.0948` to `0.1244` | `1,297.7` | `2,000` |
| `shown_of_agreed` | `0.5684` | `0.5449` to `0.5910` | `2,283.0` | `2,000` |
| `wrong_without_a_cutoff` | `0.2590` | `0.2402` to `0.2787` | `2,283.0` | `2,000` |

## 4. What the design could detect, and what it cannot show

- **What the design could detect (from section 6 of the freeze):** expected half-width of E's 95 % interval about `0.021` (measured half-width here: `0.0151`); four times in five it reads (b) if E is truly `0.0995` or lower, and (c) if E is truly `0.1305` or higher.
- **Not correctness:** E counts only the `2,283` of `3,360` sentences on which two local readers agree, which are the easier ones. On all text, disagreement with either reader alone is higher (`0.2033` against Gemma and `0.2226` against Qwen among shown sentences, where the two readers disagree with each other on `0.1906`).
- **Not the served checkpoint:** the `15` models are fold models, each trained on about 80 % of the `24` private discovery documents. The served production checkpoint is one model trained on all `24` and is not read here.
- **Not other kinds of text:** the public set is `40` documents (`30` arXiv papers and `10` Gutenberg books); with `10` books, the book figures alone are wide.
- **Sampling scope:** the interval covers which documents were drawn, not which seeds were trained.

## 5. Run facts

- **Times (UTC, 2026-12-21):**
  - `ready`: `20:46:39Z` to `20:46:53Z` (exit `0`)
  - `verify-freeze`: `20:46:53Z` to `20:46:59Z` (exit `0`)
  - `evaluate`: `20:46:59Z` to `20:47:31Z` (exit `0`)
- **Leases (all `cpu:1`, thread caps `1`, dead `LLAMASWAP_URL=http://127.0.0.1:9`, `LLAMASWAP_API_KEY=none`):**
  - Premise `verify-freeze`: `1bfd8fc41d`
  - Review test fault check: `7f1c25273b`, `b73927b1c7`
  - Frozen `ready`: `116783cc91`
  - Frozen `verify-freeze`: `2d750ad99b`
  - Frozen `evaluate`: `35ad8d71ac`
- **Isolation (from `results.json`):** `24` discovery docs, `29` `test_half` docs checked (`0` overlap), `7` MV-33 docs checked (`0` overlap), `40` public docs (`0` locked or trained on).
- **Inputs verified (`origin/main`):**
  - MV-135 `results.json`: `ac5f641aa4f62125ae321b6e36e63356562472ce6309305fcf5d9dac301bd79a`
  - MV-135 `score/score.json`: `6c78147f957e930fdfd9691425c10b1c7f4416abc8d44fe56096d16015b1bc5a`
  - MV-135 `score/predictions.npz`: `fded353a9d355e5ab582e131ca7b97938ac939bca914692ac3acd7a5c9c016b1`
  - MV-134 `table-discovery.jsonl`: `1c7eb69cb35ba4326d9809c795f2402a856661ad3163880ecc25afb64b1f3c9e`
  - MV-134 `table-public.jsonl`: `665f29fd790b0f57d6f99db3c4a081fbbd0542ee23e7a547e8e09c9344bde2c7`
- **Outputs in `/work/embed-write/output/moves/mv138-r313/` (`sha256sum`):**

```text
4af512e08617918323940cd254039f19ba5f32386b63fd1e59b6c9b655a1d963  freeze.json
2b73346b89dbf5df4bea1f8f29b448e57deeb71092165310078b694f6e210f51  results.json
```
