# MV-70 · D-112 v2 midweight (`1/3` per mark) multi-head `ModernBERT-base` rehearsal: step 1 freeze (zero fits)

> **Disclaimer (D-110, D-112, D-034):** This is a strictly **LLM-built / provisional rehearsal** on MV-64's D-023-audited `table.jsonl` (labels of two local language models, `c0.gemma-26b` and `c2.qwen3.8-27b-hq`, over `1,220` non-MV-33 discovery sentences across `24` documents and `7` corpus areas). It is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 ran **zero GPU fits** and sent **zero model requests** (`$0.00` USD cloud spend; D-034 review-gated freeze).

- **Row & lane:** MV-70 Step 1 of `docs/todo-09-corpus.md` (Strategic Round 88), lane `R313/A402` (2026-12-15).
- **Module & tests:** `experiments/d112_v2_midweight_rehearsal.py` (`freeze`, `build_config`, `build_midweight_loss_weights`, `MIDWEIGHT_LOSS_WEIGHTS`, CLI; caller: CLI, unwired in product code by design until MV-46 / G-01 / G-04 pass), `tests/test_d112_v2_midweight_rehearsal.py` (`6` tests, `0` skips; tests-first red run under `gq` lease `ff8ca3392c`, green run under `gq` lease `d09df8af02`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Reuses verified helpers from `experiments/d112_v2_multihead_rehearsal.py` without modifying it; neither `experiments/move_tagger_multi.py` (MV-58), `experiments/move_tagger_serve.py` (MV-60), `experiments/d112_v2_multihead_rehearsal.py` (MV-66), `experiments/d112_v2_balanced_loss_rehearsal.py` (MV-68), `docs/todo*.md`, nor any `output/moves/mv61..mv69` artifact was modified.
- **Preregistration record:** `experiments/preregistration/d112_v2_midweight_rehearsal.json` (aggregate counts, fold/head summaries, midweight loss weights, and hashes only; zero corpus text, zero document IDs, zero section IDs, zero document titles).
- **Private freeze folder:** `/work/embed-write/output/moves/mv70-r313/` (`report_compat.json`, `table_compat.jsonl`, `config.json`, `plan.json`, `freeze.json`; zero checkpoints or predictions).
- **Freeze run evidence:** executed once under `gq` lease `e6c92d4ee3` (`cpu:4`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`), exit `0`, `0` fits, `0` model requests, `$0.00` USD.

## Motivation & Two-Point Bracket (MV-66 vs. MV-68)

Audited **MV-66** (`PR #1467`, merge `0c83343`) and audited **MV-68** (`PR #1477`, merge `f4fe189`) bracket the multi-head loss-weight trade-off on MV-64's identical 5-fold population (`24` docs, `7` areas, `1,220` sentences, `10` active heads):

| Endpoint | `loss_weights` (`role` / per mark / total) | Role share / Marks share | `role` `shared` kappa | `role` `D = shared - only:role` (95% CI) | `hedged` `shared` | `signposting_or_metadiscourse` `shared` | `quantified` `shared` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **MV-66** (`PR #1467`, `0c83343`) | `1.0` / `1.0` / `10.0` | `10%` / `90%` | `0.4553` | `-0.0498` (`[-0.0882, -0.0108]`) | `0.5532` | `0.5696` | `0.7711` |
| **MV-68** (`PR #1477`, `f4fe189`) | `1.0` / `1/9` / `2.0` | `50%` / `50%` | `0.5285` | `+0.0316` (`[-0.0020, +0.0689]`) | `0.4158` | `0.4776` | `0.7218` |
| **MV-70** (this freeze) | `1.0` / `1/3` / `4.0` | `25%` / `75%` | *Step 2* | *Step 2* | *Step 2* | *Step 2* | *Step 2* |

- Reducing per-mark loss weight from `1.0` (MV-66) to `1/9` (MV-68) reversed negative role interference (`D`: `-0.0498` -> `+0.0316`, `+0.0732` on `role` `shared`), but dropped `hedged` (`-0.1374`), `signposting_or_metadiscourse` (`-0.0920`), and `quantified` (`-0.0493`).

**MV-70 tests a single controlled delta bracketing MV-66 and MV-68:**

- **Geometric-midpoint `loss_weights`:** `role = 1.0` (`25%` of total loss weight) and each of the `9` active binary marks `= 1.0 / 3.0` (`0.3333333333333333`; geometric midpoint `sqrt(1.0 * 1/9) = 1/3`; total mark weight `= 3.0`, `75%` of total loss weight; total sum `= 4.0`), passed directly to unmodified `experiments/move_tagger_multi.py`.
- **Fresh MV-70 seeds:** `BASE_SEEDS = [70001, 70002, 70003]`, `REPLACEMENT_SEEDS = [70004, 70005]`, `BOOTSTRAP_SEED = 70100` (completely disjoint from both MV-66's `66001..66005, 66100` and MV-68's `68001..68005, 68100`).
- **Held constant vs. MV-66 and MV-68:** identical MV-64 `table.jsonl` population (`24` docs, `7` areas, `1,220` sentences, `5` folds `seed = 64004`, byte-identical `report_compat.json`, `table_compat.jsonl`, `plan_token_ids_sha256`, and `plan_targets_sha256`), identical `10` active heads (`skip_marks = []`), identical `arms = ["shared", "only:role"]`, `lr = 1e-4`, `epochs = 24`, `warmup_share = 0.1`, `stall = {epoch_share: 0.5, threshold: 0.95, max_replacements: 2}` (`judge_ep = 12` of `24`), and identical evaluation bars/margins.

## Step 2 Precondition (Mandatory Before Any GPU Fit)

MV-70 Step 2 is submitted by the planner **only after**:

1. **MV-70 Step 1 D-034 review & merge:** This freeze PR passes independent strong-model D-034 review (`gemini-4-neon-high`) and merges to `main`.

## Frozen Population, Folds, and Per-Head Counts

- **Population:** `24` non-MV-33 discovery documents (`0` MV-33 documents, `0` test-half documents) spanning `7` corpus areas (`biology`, `computing`, `engineering`, `essays`, `physics`, `social-science`, `top10`), `61` sections, `77` tokenized units (`max_tokens = 2048`, `include_heading_and_para_marks = false`), `1,220` `main` counting sentences (`0` top-up sentences; `top_up_in_train = false`).
- **Active heads (`10`, `skip_marks = []`):** `role` (`10` classes: `9` D-112 v2 roles + `other`, `762` agreed sentences, `1,219` soft training targets, `loss_weight = 1.0`) + `9` binary mark heads (`hedged`, `boosted`, `cites_source`, `quantified`, `evaluative`, `comparative_or_contrastive`, `scope_or_limitation`, `causal_or_explanatory`, `signposting_or_metadiscourse`, each `loss_weight = 1/3`).
- **Document-held-out folds (`5`, `seed = 64004`):**

| Fold | Documents | Eval sentences | Areas (`count`) | Area names | `role` CSL |
| ---: | ---: | ---: | ---: | --- | ---: |
| 0 | 4 | 257 | 3 | `engineering`, `physics`, `top10` | 1.688286 |
| 1 | 4 | 215 | 4 | `computing`, `engineering`, `essays`, `social-science` | 1.757559 |
| 2 | 6 | 247 | 3 | `biology`, `engineering`, `top10` | 1.749972 |
| 3 | 4 | 235 | 3 | `computing`, `essays`, `physics` | 1.757987 |
| 4 | 6 | 266 | 4 | `biology`, `computing`, `engineering`, `social-science` | 1.805690 |

## Frozen Training & Evaluation Settings (Zero Hidden Defaults)

- **Encoder:** local `ModernBERT-base` (`/work/embed-write-train/ModernBERT-base/8949b909ec900327062f0ebf497f51aef5e6f0c8`), `attention = "sdpa"`, `precision = "bf16"`, all 5 snapshot files sha256-pinned.
- **Arms (`2`):** `shared` (all 10 active heads, geometric-midpoint `loss_weights`: `role = 1.0`, each of 9 marks `= 1/3`, total mark weight `= 3.0`, total sum `= 4.0`, `25%` role / `75%` marks) and `only:role` (single-head role baseline).
- **Schedule:** `learning_rate = 1e-4`, `epochs = 24`, `warmup_share = 0.1`, `sections_per_update = 1`, `weight_decay = 0.01`, `betas = [0.9, 0.999]`, `epsilon = 1e-8`, `clip_grad_norm = 1.0`, `dropout = 0.1`.
- **Seeds & stall rule:** `3` base seeds (`70001`, `70002`, `70003`) + `2` replacement seeds (`70004`, `70005`); per-head stall rule `{epoch_share: 0.5, threshold: 0.95, max_replacements: 2}` (`judge_ep = 12` of `24`).
- **Planned fits:** `0` search fits, **`30` base final fits** (`2` arms × `5` folds × `3` base seeds), at most **`50` fits** if all replacement seeds are triggered.
- **Evaluation:** `role_other_is_miss = false`, per-head `bars = 0.60`, `margins = 0.02`, `min_train_floor = 0.60`, `bootstrap_draws = 2000`, `bootstrap_seed = 70100`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| Targeted unit tests (red, tests-first) | `ff8ca3392c` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| Targeted unit tests (green) | `d09df8af02` | `cpu:2` | 2 | 0 | `6` tests OK, `0` skips (`0.136 s`) |
| Step 1 `freeze` | `e6c92d4ee3` | `cpu:4` | 4 | 0 | `0` fits, `0` requests, `$0.00` USD, all 5 private files + preregistration JSON written |

## Pinned Hashes (sha256)

- **Private `output/moves/mv70-r313/report_compat.json`:** `de381a1fcfc1707ec7979ffec58cf1e3c3a8389869362ae58f32b5c54c65219c`
- **Private `output/moves/mv70-r313/table_compat.jsonl`:** `6744f6e3366fb2cfa1a4079a64b13dd13939ac7061ed18ba588efe437412d9c2`
- **Private `output/moves/mv70-r313/config.json`:** `1eac143046bfc5292db5743bce71709d2f1a464fc1907293333f99fe08cb9c96`
- **Private `output/moves/mv70-r313/plan.json`:** `a2b2c017f86498274974a28b0483ea487fa30f26e7e094165ac39c0cbf6449e6`
- **Private `output/moves/mv70-r313/freeze.json`:** `29cd15ef12b0e13155122aeef16e0f9198ee3dee787eb95c2bf11a54aca8e1bf`
- **Plan `token_ids_sha256`:** `5daab298750f5e220f68a290dc07af13da33b0b582214eb7af67634aa09064bc`
- **Plan `targets_sha256`:** `ceb1ec1fe2742deba5b7d8069526ec38a6122cf44fe1d67d5a5514e413fc8bb6`
- **Tracked `experiments/preregistration/d112_v2_midweight_rehearsal.json`:** `09dd52fe20e74ec33dcfe816d122a3997c78e67ee62400fdc6d0b2d827950b05`
- **MV-64 `freeze.json`:** `8a479d74cbb81744a8bb4ba105efcd765ae67e2d88c369fad9187474c1b47b82`
- **MV-64 `scheme.json`:** `d6c87535fc55a4a0c3641babbdbbf3edb3cb00db5924827463edc1703c9a3e07`
- **MV-64 `sections.jsonl`:** `9bb3c16a9c6592052521d9147a77468887e340f6f44d51c7097742564c621c69`
- **MV-64 `run/table.jsonl`:** `0f8326bd5a6edae80d40893e5d8a94c2d2672678926132aa05eebb0eaebe93e1`
- **MV-64 `run/report.json`:** `c48bed514d5cdeb9175f0d2a88c1d67237dca4bc1d4bd4993f471e648dc0487e`
- **ModernBERT-base `config.json`:** `1609d59e627c33eaed524b4f01e546d42e84190a079a5a5ded84b212c41c324f`
- **ModernBERT-base `model.safetensors`:** `340ac08b74eef0d7bdec2d7981a6a3d4249bf0e6aab60634b72ad02c2b8023a9`
- **ModernBERT-base `special_tokens_map.json`:** `ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049`
- **ModernBERT-base `tokenizer.json`:** `9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1`
- **ModernBERT-base `tokenizer_config.json`:** `3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2`
- **Module `experiments/d112_v2_midweight_rehearsal.py`:** `57a5b735f112ac8c58ee7f45f208668fb46d176c69fd92a918d160e4f3ad3bd4`
- **Module `experiments/d112_v2_multihead_rehearsal.py`:** `1987de7611ec41a19b5e71915a2249064cf22c2ad8dd7f899b7ec5df2d131919`
- **Module `experiments/move_tagger_multi.py`:** `4a5294a0f7d50076034eb800b2c084167d7e3337b640cd791e612556408bea82`
- **Module `experiments/move_tagger_serve.py`:** `02a0d6cdbe3960d80bcede8f54ad63aa6ca0b04c095d30a74b1487eefa371807`
- **Module `experiments/closed_labelling.py`:** `3bd0ead13a3733f9bc5eae93677cd843a5e4a3ff776d1bb63dbeec07b87698ca`
- **Module `experiments/moves_inventory.py`:** `87613248b7e01d0d88870d045ae9f2c9b4668cc944b9beb987f20ebe3db23487`

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. GPU fits across folds 0..4 (30 base fits; up to 50 with replacements)
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:4 -e 120m -n "embed-write MV-70 fit folds 0 1 2 3 4" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi fit \
  --out /work/embed-write/output/moves/mv70-r313 --folds 0 1 2 3 4

# 2. Held-out predictions across all 5 folds
/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:4 -e 15m -n "embed-write MV-70 predict" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi predict \
  --out /work/embed-write/output/moves/mv70-r313

# 3. Read held-out kappas, CIs, interference D, and train-floor checks
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-70 read" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.move_tagger_multi read \
  --out /work/embed-write/output/moves/mv70-r313

# 4. Export fold-0 shared serving bundle (MV-60)
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-70 serve export" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.move_tagger_serve export \
  --run-dir /work/embed-write/output/moves/mv70-r313 --arm shared --fold 0 \
  --out /work/embed-write/output/moves/mv70-r313/bundle-fold0

# 5. Live scoring & parity check against fold-0 held-out predictions
/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:4 -e 10m -n "embed-write MV-70 serve score" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_serve score \
  --bundle /work/embed-write/output/moves/mv70-r313/bundle-fold0 \
  --sections /work/embed-write/output/moves/mv64-r313/sections.jsonl \
  --out /work/embed-write/output/moves/mv70-r313/serve-preds-fold0.jsonl --device cuda
```
