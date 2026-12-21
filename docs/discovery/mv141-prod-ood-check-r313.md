# MV-141 step 1: public OOD-01 collapse check of the MV-135 production serve bundle, frozen blind

> **Disclaimer (D-034, D-171):** strictly **LLM-built and provisional**, `$0.00` USD, everything local and offline. **No person judged a sentence**, it is **not a gate pass**, it is **unwired by design**, and it changes no flag, gate, or default. The locked private `test_half` was never opened: only its `29` document ids were compared (`0` overlap). No model weights were loaded and no real public sentence was scored in Step 1.

- **Row, rulings, and lane:** `MV-141` (`docs/todo-09-corpus.md`), `D-171` (`docs/decisions.md`), under `D-034`, `D-023`, `D-069`, `D-081`, `D-102`, `D-166`, `D-169`; lane `R313/A654`, pinned base `85af5741950eac88d44574bba07dd1857e9d5a00`, frozen on 2026-12-21 (UTC).
- **Code and tests:** `experiments/d171_mv141_prod_ood_check.py` (caller: its own command line; unwired by design in product code), `tests/test_d171_mv141_prod_ood_check.py` (synthetic in-memory data only, sockets blocked).
- **Private freeze:** `/work/embed-write/output/moves/mv141-r313/freeze.json`, SHA-256 `384730648863c4470fd6d1c31e6246bb9e2eec44a21a096bc884c417f8e61d94` (only file in `output/moves/mv141-r313/`).

## 1. Hypothesis and motivation

`MV-135` step 3 part 2 (`docs/discovery/mv135-production-results-r313.md`, `PR #1731`) produced a single all-discovery production serve bundle (`output/moves/mv135p-r313/bundle/`, `bundle_sha256: 0ac18493de0589100b3ffea8b30e9424ccc74eea4a8e65e337c671c47910454c`, seed `135101`, `9/9` heads `shown: true`), trained on all `24` private discovery documents with no held-out check.

In `MV-135` step 2 (`docs/discovery/mv135-retrain-results-r313.md`) and `MV-138` step 2 (`docs/discovery/mv138-role-cutoff-public-results-r313.md`), `2` of `17` fold models collapsed silently on unseen text (`E = 0.6402` and `0.3772` on public text; public role kappa `0.1217` and `0.3325`) while passing every frozen training-text check, whereas the `13` normal fold models achieved `E = 0.0703`–`0.0854` and public role kappa `0.6869`–`0.7277`.

**Hypothesis:** Scoring the frozen `MV-135` production serve bundle once on `MV-134`'s public OOD-01 evaluation set (`40` public documents, `3,360` sentences, `2,283` agreed roles, never seen in training) distinguishes a non-collapsed checkpoint (`no_collapse_detected`) from a silently collapsed checkpoint (`collapsed_on_public`) before rebuilding `MV-123`'s one-shot `test_half` freeze (`PR #1655`).

## 2. Population, isolation, and frozen calibration

- **Public evaluation set:** `output/moves/mv134-r313/table-public.jsonl` (`40` public documents: `30` arXiv papers and `10` Gutenberg books; `3,360` sentences; `2,283` agreed public roles), tokenized from `output/public-ood-eval/sections.jsonl` and `eval_plan.json` via the bundle's own tokenizer (`bundle/tokenizer.json`).
- **Isolation (document ids only, verified during `freeze` and `verify-freeze`):**
  - `public_docs`: `40` (`public_sentences`: `3,360`)
  - `test_half_docs_checked`: `29` (`test_half_overlap`: `0`)
  - `discovery_docs_checked`: `24` (`discovery_overlap`: `0`, `discovery_test_half_overlap`: `0`)
- **Serve path:** `experiments/d159_mv135_production.py` (`load_bundle`) + `experiments/d119_mv122_production_checkpoint.py` (`BundleEngine`), reading only `output/moves/mv135p-r313/bundle/` offline (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO`).
- **Frozen calibration (read verbatim from `bundle/calibration.json`, never refitted):**
  - `role_accept_tau`: `0.7301686230853879`
  - `role` temperature `T`: `1.7187544612595582` (`1.7188`)
  - Mark temperatures and thresholds:

| Head | Temperature | Mark threshold |
| --- | ---: | ---: |
| `hedged` | `1.2365209259631722` | `0.400` |
| `cites_source` | `1.3185111948921815` | `0.450` |
| `quantified` | `1.2372543178945061` | `0.425` |
| `evaluative` | `1.2997562926593416` | `0.375` |
| `comparative_or_contrastive` | `1.2255785254397102` | `0.375` |
| `causal_or_explanatory` | `1.3025991163472597` | `0.400` |
| `signposting_or_metadiscourse` | `1.3883934273741556` | `0.375` |
| `states_own_conclusion` | `1.4229794239153880` | `0.450` |

- **Bootstrap:** `2,000` whole-document bootstrap draws, fixed seed `141001`, linear 2.5%–97.5% quantiles for 95% confidence intervals.

## 3. Exhaustive frozen verdict rules (D-171 verbatim)

Evaluated deterministically in strict order by `evaluate_verdict` from unrounded figures on agreed public sentences:

| Priority | Verdict | Rule | What it leads to |
| --- | --- | --- | --- |
| 1 | `collapsed_on_public` | `role_kappa < 0.55` **OR** any of the `8` mark heads has `f1 < 0.25` **OR** `calibrated_error_accepted >= 0.20` (or any required metric is non-finite/missing, or `0` accepted agreed roles) | Do not rebuild `PR #1655` (`MV-123`) on this checkpoint; retrain with a new seed/recipe. |
| 2 | `no_collapse_detected` | `role_kappa >= 0.65` **AND** `states_own_conclusion` `f1 >= 0.75` **AND** all `8` mark heads have `f1 >= 0.25` **AND** `calibrated_error_accepted <= 0.13` | Checkpoint is cleared for rebuilding `MV-123` (`PR #1655`) step 1 freeze (still never running `test_half` without operator authorization). |
| 3 | `borderline_public_check` | Otherwise | Report exact per-head figures before rebuilding `PR #1655`. |

No flag, gate, or default changes under any verdict.

## 4. Metrics reported and MV-135 reference context

`evaluate` writes `output/moves/mv141-r313/results.json` containing:
- Role Cohen's kappa and macro-F1 on the `2,283` agreed public roles (with 2,000-draw whole-document 95% CIs);
- All `8` mark heads' binary F1 and Cohen's kappa on agreed public sentences at their frozen bundle temperatures and thresholds (with 2,000-draw whole-document 95% CIs, and `states_own_conclusion` highlighted);
- Calibrated accepted role error `E` (`calibrated_error_accepted`) and coverage (`coverage_agreed`, `coverage_all`) at frozen `tau` and `T` (with 2,000-draw whole-document 95% CIs);
- Stratum breakdown (`arxiv` vs `gutenberg`) and per-role breakdown (all `9` role classes);
- Side-by-side reference to MV-135 step 2 / MV-138 stored figures (never refitted):
  - `13` normal fold models on public text: `E` `0.0703`–`0.0854`, `coverage_agreed` `0.4555`–`0.5169`, `role_kappa` `0.6869`–`0.7277`, `states_own_conclusion` kappa `0.7966`–`0.8334`.
  - `2` collapsed fold models on public text: fold 0 seed `84001` (`E = 0.6402`, `role_kappa = 0.1217`, `quantified` kappa `0.3042`) and fold 2 seed `84003` (`E = 0.3772`, `role_kappa = 0.3325`, `comparative_or_contrastive` kappa `0.2440`).

## 5. Exact Step 2 commands

Run Step 2 **only** after independent D-034 review and merge of Step 1, from a clean worktree at the merged head, in this exact order:

```sh
set -euo pipefail
/work/gpuqueue/bin/gq run -c cpu:1 -e 3m -n "embed-write MV-141 verify-freeze" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d171_mv141_prod_ood_check verify-freeze
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:2 -e 15m -n "embed-write MV-141 score" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO /work/embed-write-train/venv/bin/python -m experiments.d171_mv141_prod_ood_check score
/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-141 evaluate" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d171_mv141_prod_ood_check evaluate
```

After Step 2 completes, `verify-freeze --allow-step2` verifies the freeze alongside `predictions.npz`, `score_meta.json`, and `results.json`. No llama-swap model is loaded (`D-089` unload N/A). An independent D-023 clean-room audit follows Step 2.

## 6. Frozen SHA-256 pins

- **Private freeze (`output/moves/mv141-r313/freeze.json`):** `384730648863c4470fd6d1c31e6246bb9e2eec44a21a096bc884c417f8e61d94`
- **Production serve bundle self-digest (`bundle_sha256`):** `0ac18493de0589100b3ffea8b30e9424ccc74eea4a8e65e337c671c47910454c`
- **Code files pinned:** `82` tracked repository Python files (`experiments/d171_mv141_prod_ood_check.py`: `58d231ca5be036cf42a61655037430306d595a4d769e44624f0fd7a909ac9e22`)
- **Upstream records (`docs/discovery/`):**

```text
0928931c1f6772a90da92c581ba2d6fa60a6af136706e2ba828e863a5197df8a  mv135-production-results-r313.md
38f3b5b3dfa628692ab1cf54911b9c816b02b1580e6b2addfd601a1f48816b6b  mv135-retrain-results-r313.md
426f37810bd9e29349af74f67a63a837a970bf00b6d6e72702e0da2fec6a9c8a  mv138-role-cutoff-public-results-r313.md
f7c9de0b1f10ee2c3e0d73e2eda676e81c35858947b4c6b6605effe0f1bc01d7  mv134-relabel-results-r313.md
```

- **Private inputs:**

```text
c7718bf3a187082e15417c498b87af9fc15f96290b88b728f5179cb6430462c1  mv135p/bundle/bundle_manifest.json
47d251a0aafb7cf2e52a636ba741aeff086e8c65fecb1c263b7697e763550f29  mv135p/bundle/calibration.json
a1f8ed8bbac8c7df78dae467bf71709feecd909e5c40cd1a5f27556131845e4c  mv135p/bundle/model.safetensors
1c7eb69cb35ba4326d9809c795f2402a856661ad3163880ecc25afb64b1f3c9e  mv135p/inputs/table.jsonl
665f29fd790b0f57d6f99db3c4a081fbbd0542ee23e7a547e8e09c9344bde2c7  mv134/table-public.jsonl
dcb842787fd07815689e31095e7984c8f64a74a64ef4621620661181f7bc2588  mv40/freeze.json
b409b3f51668bda6ec4c87b78c2e7340b0552ac69f665ad11dd993ccb42b494d  ood01/eval_plan.json
9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc  ood01/sections.jsonl
```

## 7. Limits

- **LLM-built and provisional:** both the training labels (`MV-134`) and the public OOD-01 evaluation reference (`table-public.jsonl`) are two local language models agreeing. **No person judged a sentence.** Agreement with two local readers is not human correctness.
- **Not a gate pass:** this check is an offline collapse screen, unwired by design in product code, and changes no flag, gate, or default.
- **Public text only:** OOD-01 contains `30` arXiv papers and `10` Gutenberg books (`40` documents total). With `10` books, book-stratum confidence intervals are wide, and other text genres are untested.
- **`test_half` untouched:** the locked private `test_half` (`29` documents) was never opened; only its document ids were compared for `0` overlap.
- **Not a held-out private evaluation:** passing `no_collapse_detected` rules out gross OOD collapse on public text so `MV-123` (`PR #1655`) can be rebuilt safely; actual evaluation on private `test_half` belongs to `MV-123` and requires explicit operator authorization.
