# MV-135 step 3, part 2: production checkpoint and calibrated serve bundle results

> **Disclaimer (D-034, D-110, D-112, D-159):** strictly **LLM-built and provisional**, `$0.00` USD, everything local and offline. **No person judged a sentence**, it is **not a gate pass**, it is **unwired by design**, and it changes no flag, gate, or default. The locked private `test_half` was never opened: only its list of document ids was compared. **No figure here estimates quality on new text**; an evaluation on unseen text is `MV-123` and needs the operator.

- **Row and lane:** `MV-135` (`docs/todo-09-corpus.md`), lane `R313/A650`, Gemini Neon (Medium) on `agy`, pinned base `ebb2c72331a40e5e9d491a721db4ee0d3dddd143`, run on 2026-12-21 (UTC).
- **Bound by:** `docs/discovery/mv135-production-r313.md`, `experiments/d159_mv135_production.py`, `experiments/preregistration/d159_mv135_production.json`, and `output/moves/mv135p-r313/freeze.json`; upstream MV-135 step 2 results record `docs/discovery/mv135-retrain-results-r313.md` (audited `ready`: role `no clear difference`, marks `uncertain`, `states_own_conclusion` `usable`, leads to `production_checkpoint`); D-165 (9 heads: `states_a_limitation` dropped).
- **Before any fit:** review finding 2 (`issuecomment-7888440074` on PR #1715) was applied to `tests/test_d159_mv135_production.py` in a commit of its own (`b6b48fbaefc472e93f45dd6766d7a3e34ece69dd`) after verifying each addition catches its fault. The frozen module, preregistration record, and private `freeze.json` stayed byte for byte unchanged.
- **Outcome:** `production_bundle_ready`. All six frozen commands of section 6 ran once, in order, and exited 0. The first seed (`135101`) converged with no stalled heads and no replacement seed was needed.

## 1. Frozen verdicts

Verbatim from `verify-bundle` (`results.json`), by the rules of section 4 of `docs/discovery/mv135-production-r313.md`:

| Verdict | Value | Rule summary |
| --- | --- | --- |
| `isolation_verdict` | `isolated` | 0 overlap with `test_half` (29 checked) and MV-33 (7 checked); 24 discovery documents |
| `training_verdict` | `trained_ok` | finite, 0 stalled heads, minimum training agreement 1.0 (bar 0.60) |
| `calibration_verdict` | `calibration_improves` | nested role NLL falls (`-0.120624`) and no mark NLL rises (max `-0.001744`) |
| `role_cutoff_verdict` | `role_cutoff_set` | `role_accept_tau` = `0.730169`, in `(0, 1]` |
| `serve_verdict` | `serve_ready` | parity `0.0` and reload `0.0` (bar `1e-6`), p95 `76.752584` ms (bar 100 ms) on RTX 3090 |
| `production_bundle_verdict` | `production_bundle_ready` | isolated, trained, serving, calibration not invalid, and role cutoff set |

`production_bundle_ready` means the run was isolated, the fit converged, the bundle reproduces the trained model within the latency bar, calibration figures are finite, and the role cutoff is set. It says nothing about quality on unseen text.

## 2. Isolation and training (`train`)

Population: 24 non-MV-33 discovery documents, 327 sections, 353 units, 6,037 labelled sentences (`table_rows` and `eval_sentences`), with MV-134's new labels (9 heads after D-165). No public top-up (`topup = null`, `topup_used = false`).

| Figure | Value |
| --- | --- |
| `discovery_docs` | 24 |
| `test_half_docs_checked` | 29 |
| `mv33_docs_checked` | 7 |
| `test_half_docs_overlap` | 0 |
| `mv33_docs_overlap` | 0 |
| `i9_violations` | 0 |
| Seed kept (attempts) | `135101` (1 attempt, 0 replacements) |
| Finite | `true` |
| Stalled heads | 0 |
| Updates | 8,472 |
| Fit time | 2217.2 s |
| Peak VRAM while training | 7801.0 MB |
| Precision | `bfloat16 autocast` |
| Card | `NVIDIA GeForce RTX 3090` |
| Minimum training agreement (bar 0.60) | 1.0 |

`i9_violations` is a constant 0 written by MV-122's training loop, not a measurement.

Training agreement is the share of agreed sentences on which the model gives the label it was trained on. Class-share loss is the reference loss of a constant guess, used only for stall detection. Training targets count every sentence with a target, including reader disagreements.

| Head | Training agreement | Agreed sentences | Class-share loss | Training targets |
| --- | ---: | ---: | ---: | ---: |
| `role` | 1.0 | 4,165 | 1.852194 | 5,980 |
| `hedged` | 1.0 | 5,749 | 0.296549 | 6,013 |
| `cites_source` | 1.0 | 5,465 | 0.400575 | 6,035 |
| `quantified` | 1.0 | 5,734 | 0.479882 | 6,031 |
| `evaluative` | 1.0 | 5,199 | 0.543497 | 6,004 |
| `comparative_or_contrastive` | 1.0 | 5,699 | 0.235230 | 6,031 |
| `causal_or_explanatory` | 1.0 | 5,383 | 0.526414 | 6,006 |
| `signposting_or_metadiscourse` | 1.0 | 5,814 | 0.236412 | 6,021 |
| `states_own_conclusion` | 1.0 | 5,131 | 0.593146 | 5,999 |

Agreement of `1.0` on every head means the checkpoint memorised its training labels. It confirms convergence and gives no estimate of held-out performance.

## 3. Calibration (`calibrate`)

Population: MV-135's private out-of-fold predictions on agreed sentences (15 models: 5 folds, 3 seeds pooled as single-model predictions, so each agreed sentence counts three times; never MV-84's predictions). Reference: the LLM-built agreed labels (`origin/main`). Reported figures are nested: each fold is scored with values fitted on the other four. Served values are refitted on all five folds. Tables show six decimals; full precision is in `calibration.json`.

### Served values

| Head | Temperature | Mark threshold |
| --- | ---: | ---: |
| `role` | 1.718754 | see role cutoff |
| `hedged` | 1.236521 | 0.4 |
| `cites_source` | 1.318511 | 0.45 |
| `quantified` | 1.237254 | 0.425 |
| `evaluative` | 1.299756 | 0.375 |
| `comparative_or_contrastive` | 1.225579 | 0.375 |
| `causal_or_explanatory` | 1.302599 | 0.4 |
| `signposting_or_metadiscourse` | 1.388393 | 0.375 |
| `states_own_conclusion` | 1.422979 | 0.45 |

### Role cutoff and coverage

- `role_accept_tau` = `0.7301686230853879` (`role_cutoff_set`). Sentences with calibrated `max_prob >= role_accept_tau` are accepted; the rest abstain.

| `nested_triage` | Value |
| --- | ---: |
| `coverage` | 0.520288 |
| `error_all` | 0.256903 |
| `error_accepted` | 0.103215 |

The cutoff targets at most 10% error among accepted roles, counted only on sentences where both readers agree (4,165 of 6,037 private sentences; 12,495 pooled predictions). Nested `error_accepted` is `10.32%` (`0.103215`), slightly above 10%, at `52.03%` (`0.520288`) coverage. No frozen verdict tests `error_accepted`.

### Nested calibration error

Lower is better for NLL, ECE, and Brier. `role_delta_nll` = `-0.120624`; `max_mark_delta_nll` = `-0.001744` (`comparative_or_contrastive`).

| Head | Predictions | NLL raw | NLL nested | NLL change | ECE raw | ECE nested | Brier raw | Brier nested |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `role` | 12,495 | 0.899906 | 0.779282 | -0.120624 | 0.097807 | 0.020954 | 0.381051 | 0.366982 |
| `hedged` | 17,247 | 0.059914 | 0.057771 | -0.002143 | 0.006027 | 0.001286 | 0.029031 | 0.028810 |
| `cites_source` | 16,395 | 0.116428 | 0.112890 | -0.003538 | 0.012680 | 0.002061 | 0.060022 | 0.059849 |
| `quantified` | 17,202 | 0.089700 | 0.087338 | -0.002362 | 0.009012 | 0.002959 | 0.047238 | 0.046991 |
| `evaluative` | 15,597 | 0.172082 | 0.165370 | -0.006712 | 0.018379 | 0.003690 | 0.099305 | 0.097767 |
| `comparative_or_contrastive` | 17,097 | 0.062075 | 0.060331 | -0.001744 | 0.006988 | 0.001847 | 0.033219 | 0.032748 |
| `causal_or_explanatory` | 16,149 | 0.153043 | 0.146655 | -0.006388 | 0.017710 | 0.003801 | 0.087134 | 0.085694 |
| `signposting_or_metadiscourse` | 17,442 | 0.068140 | 0.062521 | -0.005619 | 0.010816 | 0.002750 | 0.034005 | 0.032838 |
| `states_own_conclusion` | 15,393 | 0.220985 | 0.207944 | -0.013041 | 0.027537 | 0.003145 | 0.127174 | 0.124537 |

### Mark agreement before and after thresholds

The first two kappas are pooled single-model fold predictions from `calibrate`; the final column is MV-135 step 2's private three-seed mean kappa (`docs/discovery/mv135-retrain-results-r313.md`) for reference.

| Mark | Agreed positives | Kappa at 0.50 | Nested kappa at threshold | MV-135 step 2 3-seed kappa |
| --- | ---: | ---: | ---: | ---: |
| `hedged` | 439 | 0.864135 | 0.867986 | 0.8769 |
| `cites_source` | 495 | 0.745797 | 0.739099 | 0.7691 |
| `quantified` | 948 | 0.882890 | 0.885979 | 0.9256 |
| `evaluative` | 999 | 0.780617 | 0.779502 | 0.8021 |
| `comparative_or_contrastive` | 263 | 0.731302 | 0.732573 | 0.7919 |
| `causal_or_explanatory` | 1,046 | 0.809814 | 0.810801 | 0.8394 |
| `signposting_or_metadiscourse` | 309 | 0.767682 | 0.778643 | 0.7696 |
| `states_own_conclusion` | 1,418 | 0.787371 | 0.788474 | 0.8162 |

The fitted threshold slightly lowers nested kappa for `cites_source` and `evaluative`, and raises it for the other six marks.

### Temperatures by held-out fold

| Head | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `role` | 1.552629 | 1.800306 | 1.695972 | 1.786090 | 1.755249 |
| `hedged` | 1.238654 | 1.261923 | 1.251467 | 1.260016 | 1.171477 |
| `cites_source` | 1.374167 | 1.168726 | 1.303993 | 1.404872 | 1.307275 |
| `quantified` | 1.290321 | 1.243470 | 1.165743 | 1.262293 | 1.227628 |
| `evaluative` | 1.321601 | 1.313354 | 1.276248 | 1.314275 | 1.275580 |
| `comparative_or_contrastive` | 1.206462 | 1.264766 | 1.256738 | 1.243663 | 1.159720 |
| `causal_or_explanatory` | 1.319995 | 1.329423 | 1.294348 | 1.305888 | 1.267170 |
| `signposting_or_metadiscourse` | 1.426285 | 1.281035 | 1.417404 | 1.419079 | 1.374781 |
| `states_own_conclusion` | 1.430065 | 1.464272 | 1.346917 | 1.472010 | 1.405869 |

## 4. Serve bundle, parity, latency, and memory (`export-bundle`, `verify-bundle`)

- `bundle_sha256` (manifest digest): `0ac18493de0589100b3ffea8b30e9424ccc74eea4a8e65e337c671c47910454c`
- `schema`: `mv135-production-bundle/1`

### Parity and reload

| Check | Value | Bar |
| --- | --- | --- |
| `parity_max_abs_diff` (bundle vs trained model) | 0.0 | 1e-6 |
| `reload_max_abs_diff` (first load vs second load) | 0.0 | 1e-6 |
| `decisions_identical_on_reload` | `true` | none |
| `role_accept_share_on_training_text` | 0.666483 | none |

Parity covers all 7,241 sentences of the 327 training sections (labelled or not). `role_accept_share_on_training_text` (`0.6664825300372876`) is measured on the model's own training text and does not predict acceptance share on unseen text.

### Latency and memory on the card

| Figure | Value |
| --- | --- |
| `latency_mean_ms` | 37.261473 |
| `latency_p50_ms` | 30.986783 |
| `latency_p95_ms` (bar 100 ms) | 76.752584 |
| `latency_max_ms` | 158.756398 |
| `sections_timed` | 327 |
| `sentences` | 7,241 |
| `peak_vram_mb` | 1595.122070 |
| `card` | `NVIDIA GeForce RTX 3090` |

Population: the 327 training sections, one unbatched forward pass per unit on a dedicated RTX 3090, excluding tokenization and model load. This is not a product latency claim; the slowest section took `158.756398` ms (above the 100 ms p95 bar).

## 5. Which heads are shown

From `bundle/bundle_manifest.json` (`heads_read` and `no_head`):

| Head | Reading | `shown` | Notes |
| --- | --- | --- | --- |
| `role` | `kept` | `true` | 8 roles + `other`; calibrated cutoff `0.730169` |
| `hedged` | `kept` | `true` | threshold `0.4` |
| `cites_source` | `kept` | `true` | threshold `0.45` |
| `quantified` | `kept` | `true` | threshold `0.425` |
| `evaluative` | `kept` | `true` | threshold `0.375` |
| `comparative_or_contrastive` | `kept` | `true` | threshold `0.375` |
| `causal_or_explanatory` | `kept` | `true` | threshold `0.4` |
| `signposting_or_metadiscourse` | `kept` | `true` | threshold `0.375` |
| `states_own_conclusion` | `usable` | `true` | threshold `0.45` |

All 9 trained heads are marked `shown: true`. Three marks have no head in this bundle (`no_head` in the manifest):

- `epistemic_certainty`: found by the fixed word list, not trained (D-152, D-161): `certainty_hit` in `experiments/d132_definition_round.py`.
- `scope_or_limitation`: stays out of the scheme (D-161).
- `states_a_limitation`: dropped by MV-136 (D-162, D-165).

## 6. Limits (section 7 of the freeze, in full)

- **No figure here estimates quality on new text.** Training agreement is `1.0` on every head: the checkpoint memorised its training labels. **Critically, MV-135 step 2 (`docs/discovery/mv135-retrain-results-r313.md`) found that 2 of its 17 fold models collapsed on unseen text while passing every frozen training-text check** (fold 0 seed 84001: `role` kappa `0.2513` on private text against `0.6704` and `0.6649` for the other seeds; fold 2 seed 84003: `comparative_or_contrastive` kappa `0.2003` against `0.8427` and `0.8911`). **This single all-discovery checkpoint has no held-out check yet**, so a silent collapse on unseen text cannot be ruled out by any figure in this record. An evaluation on unseen text is `MV-123` and needs the operator.
- **The calibration is carried over** from MV-135's fold models, each trained on about 80% of the discovery documents, to a single model trained on all 24 documents. Nothing in this run can test that transfer.
- **One seed stands against means of three.** MV-135's audited kappas are means of three seeds (and of 15 models on public text). They overstate what a single-seed checkpoint can be expected to reach.
- **Role cutoff error is counted on agreed sentences only.** The cutoff targets 10% error among accepted roles on sentences where both readers agree (4,165 of 6,037 private sentences). On text that also contains sentences where readers disagreed, error may be higher. Here the nested error among accepted roles is `10.32%` (`0.103215`), above 10% (MV-122's was `10.14%`), and no verdict tests it.
- **`i9_violations` is a constant 0** in MV-122's training loop, not a measurement.
- **LLM-built reference only.** The reference is two local readers agreeing, and no person checked a label. The `usable` reading of `states_own_conclusion` holds for sentences on which the two readers agree.

## 7. Run facts, leases, software, and output digests

### Frozen commands and leases

All six commands of section 6 ran once, in order, with zero deviations from the frozen commands:

| Step | Lease | Claims | Thread cap | Card | Exit | Notes |
| --- | --- | --- | ---: | --- | ---: | --- |
| `ready` | `d321b2f802` | `cpu:1` | 1 | none | 0 | all 5 conditions `true` |
| `verify-freeze` | `d02eca4254` | `cpu:1` | 1 | none | 0 | `ok: true`, 81 code files, 24 upstream files |
| `train` | `da6f9cb6b7` | `gpu.3090:1`, `cpu:2` | 2 | GPU 0 (`NVIDIA GeForce RTX 3090`) | 0 | seed `135101`, 2,217.2 s fit (40m wall vs 35m est) |
| `calibrate` | `0064a9d824` | `cpu:1` | 1 | none | 0 | nested + full-fold calibration |
| `export-bundle` | `bb5745d525` | `cpu:1` | 1 | none | 0 | `bundle_sha256` `0ac18493…` |
| `verify-bundle` | `e1e197cc50` | `gpu.3090:1`, `cpu:2` | 2 | GPU 0 (`NVIDIA GeForce RTX 3090`) | 0 | `production_bundle_ready` |

- **Model unload (D-089):** not applicable; no llama-swap model was loaded.
- **Cloud spend:** `$0.00` USD.
- Leases for final-head checks (`verify-freeze --allow-step2`, targeted tests, scans, full gate) are recorded in the PR and `A650-1.json` because they run after this record is committed.

### Software versions (unpinned by the freeze; review finding 4)

| Package | `/work/embed-write-train/venv` (GPU steps) | `/work/embed-write/.venv` (CPU steps) |
| --- | --- | --- |
| `python` | `3.12.3` | `3.12.3` |
| `torch` | `2.15.0` | not installed |
| `transformers` | `5.27.1` | not installed |
| `tokenizers` | `0.23.3` | `0.23.3` |
| `numpy` | `2.5.5` | `2.5.5` |
| `safetensors` | `0.8.0` | not installed |

### Upstream and pin digests

- `output/moves/mv135p-r313/freeze.json`: `fcdca6b2220c893d442536f599e0f24cbcd15a850965e8a2ff117557f3eaa634`
- `experiments/preregistration/d159_mv135_production.json`: `2e13dd78f957970620a7c37313ba8956124f8bd0bbfd6cac0cf60c47268f37d1`
- `reference_units_sha256` (tokenized training units): `a6fabcd4ebe7148ea8fd811e06daea83124e63c822e7b9e5834229521ff8e206`
- `bundle_sha256` (manifest self-digest): `0ac18493de0589100b3ffea8b30e9424ccc74eea4a8e65e337c671c47910454c`
- Upstream MV-135 files in `basis.json`:
  - `results.json`: `ac5f641aa4f62125ae321b6e36e63356562472ce6309305fcf5d9dac301bd79a`
  - `score/score.json`: `6c78147f957e930fdfd9691425c10b1c7f4416abc8d44fe56096d16015b1bc5a`
  - `score/predictions.npz`: `fded353a9d355e5ab582e131ca7b97938ac939bca914692ac3acd7a5c9c016b1`
- Label tables in `basis.json`:
  - `table-discovery.jsonl`: `1c7eb69cb35ba4326d9809c795f2402a856661ad3163880ecc25afb64b1f3c9e`
  - `table-public.jsonl`: `665f29fd790b0f57d6f99db3c4a081fbbd0542ee23e7a547e8e09c9344bde2c7`

### Private outputs (`output/moves/mv135p-r313/`, SHA-256)

Every file in `/work/embed-write/output/moves/mv135p-r313/` (`freeze.json` from step 1 unchanged; the other 18 written by step 2):

```text
bcc80d7317b6f184283d01e4386e1c8cb908036db9d8cc389004a87d2f873352  basis.json
c7718bf3a187082e15417c498b87af9fc15f96290b88b728f5179cb6430462c1  bundle/bundle_manifest.json
47d251a0aafb7cf2e52a636ba741aeff086e8c65fecb1c263b7697e763550f29  bundle/calibration.json
55dca68059e98f0debf8eb63ab355c451c65b1f5d90fdca4754113fdaadd2cca  bundle/config.json
a1f8ed8bbac8c7df78dae467bf71709feecd909e5c40cd1a5f27556131845e4c  bundle/model.safetensors
ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049  bundle/special_tokens_map.json
9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1  bundle/tokenizer.json
3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2  bundle/tokenizer_config.json
47d251a0aafb7cf2e52a636ba741aeff086e8c65fecb1c263b7697e763550f29  calibration.json
a1f8ed8bbac8c7df78dae467bf71709feecd909e5c40cd1a5f27556131845e4c  checkpoint/model.safetensors
ebeb24a1653ac676b367b1b9fd00ff55242afc2255e84052c4a55fd1b9569178  checkpoint/parity_reference.npz
0971ca1d480e2753358600ba3a7620506097ebc31e4a2e689ed78ae57fb95bb2  checkpoint/train_summary.json
fcdca6b2220c893d442536f599e0f24cbcd15a850965e8a2ff117557f3eaa634  freeze.json
aa856e239aa7271a2afc1173c30fab1b33a22e35d3e5852238030f09db2433a9  inputs/config.json
c85545c676f3a258f5bb3c4dce57eadce55591834d309139012f2d0fb875fba2  inputs/plan.json
02046368a165f94dec734200a56e823160a5c03a99a17b37b7e91b1964706217  inputs/report.json
276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1  inputs/sections.jsonl
1c7eb69cb35ba4326d9809c795f2402a856661ad3163880ecc25afb64b1f3c9e  inputs/table.jsonl
536e684d67500b22d5ce9b06e3a717e366443d90d7d401134ee734d7f02b9531  results.json
```

## 8. Residuals

- Quality on unseen documents is unknown until `MV-123` is authorised and run; MV-135 step 2 showed that 2 of 17 fold models collapsed on unseen text while passing training-text checks.
- Calibration is transferred from fold models and untested on this all-discovery checkpoint.
- Nested `error_accepted` on agreed roles is `10.32%` (`0.103215`), slightly above the 10% target.
- Nothing in `analysis/` or `service/` loads this bundle; unwired by design until the gate passes.
- The planner's independent D-023 audit of this run comes next.
