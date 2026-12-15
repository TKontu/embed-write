# MV-66 · D-112 v2 multi-head `ModernBERT-base` rehearsal: step 1 freeze (zero fits)

> **Disclaimer (D-110, D-112, D-034):** This is a strictly **LLM-built provisional rehearsal** on MV-64's D-023-audited `table.jsonl` (labels of two local language models, `c0.gemma-26b` and `c2.qwen3.8-27b-hq`, over `1,220` non-MV-33 discovery sentences across `24` documents and `7` corpus areas). It is **NOT** MV-46's final operator-edited scheme, carries zero expert or operator judgment, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 ran **zero GPU fits** and sent **zero model requests** (`0.00` USD cloud spend; D-034 review-gated freeze).

- **Row & lane:** MV-66 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A380` (2026-12-15).
- **Module & tests:** `experiments/d112_v2_multihead_rehearsal.py` (`freeze`, `build_config`, `build_report_compat`, `build_table_compat`, `verify_mv64_inputs`; caller: CLI, unwired in product code by design), `tests/test_d112_v2_multihead_rehearsal.py` (`7` tests, `0` skips, lease `a2016141e4`). Neither `experiments/move_tagger_multi.py` (MV-58), `experiments/move_tagger_serve.py` (MV-60), `experiments/d112_v2_scheme.py` (MV-64), `experiments/provisional_multihead_rehearsal*.py` (MV-62/MV-65), nor any MV-61..MV-65 artifact was modified.
- **Preregistration record:** `experiments/preregistration/d112_v2_multihead_rehearsal.json` (aggregate counts, fold/head summaries, and hashes only; zero corpus text, zero document IDs, zero document titles).
- **Private freeze folder:** `/work/embed-write/output/moves/mv66-r313/` (`report_compat.json`, `table_compat.jsonl`, `config.json`, `plan.json`, `freeze.json`; zero checkpoints or predictions).
- **Freeze run evidence:** executed once under `gq` lease `6e200dc5c8` (`cpu:4`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`), exit `0`, `0` fits, `0` model requests, `$0.00` USD.

## Step 2 Preconditions (Mandatory Before Any GPU Fit)

MV-66 Step 2 is submitted by the planner **only after BOTH preconditions hold**:

1. **MV-66 Step 1 D-034 review & merge:** This freeze PR passes independent strong-model D-034 review and merges to `main`.
2. **MV-65 Step 2 stall-rule validation (`R313/A377`):** MV-65 Step 2 confirms that `stall[h].epoch_share = 0.5` (`judge_ep = 12` of `24`) completes cleanly (`results.json['complete'] = true`).

## Deterministic Compatibility Adapters (Unmodified `move_tagger_multi.plan`)

MV-64's `run/report.json` stores `roles` and `marks` as `list[dict]` and MV-64's `run/table.jsonl` stores 6 keys per row (`area`, `doc`, `marks`, `role`, `section`, `sentence`) without `use`, `counts`, `top_up`, or `fold`. To run `experiments.move_tagger_multi.plan` completely unmodified without editing `move_tagger_multi.py` or any MV-64 artifact, `d112_v2_multihead_rehearsal.py` writes two deterministic private adapters inside `/work/embed-write/output/moves/mv66-r313/`:

1. `report_compat.json`: converts MV-64's `run/report.json` into `move_tagger_multi.check_report` schema (`roles: [<9 D-112 v2 roles>, "other"]`, `marks: [<9 D-112 v2 marks>]`, `table_sha256: <mv64 run/table.jsonl sha256>`).
2. `table_compat.jsonl`: streams MV-64's `run/table.jsonl` (`1,220` rows), assigns `5` deterministic document-level folds using MV-64's pinned `freeze.json['gates']['folds']` (`closed_labelling.make_folds(sizes, number=5, seed=64004)`), and adds `use = "main"`, `counts = true`, `top_up = []`, `fold = fold_of_doc[doc]`.

`move_tagger_multi.plan` accepted all **10 heads** (`role` + all `9` D-112 v2 marks, `skip_marks = []`) cleanly on the first run. Even the rarest mark (`boosted`, `15` agreed positives overall) has `>= 1` agreed positive in every fold (`[1, 4, 2, 3, 5]`), so no mark was skipped.

## Frozen Population, Folds, and Per-Head Counts

- **Population:** `24` non-MV-33 discovery documents (`0` MV-33 documents, `0` test-half documents) spanning `7` corpus areas (`biology`, `computing`, `engineering`, `essays`, `physics`, `social-science`, `top10`), `61` sections, `77` tokenized units (`max_tokens = 2048`, `include_heading_and_para_marks = false`), `1,220` `main` counting sentences (`0` top-up sentences; `top_up_in_train = false`).
- **MV-64 audited reader agreement context:** overall role kappa `0.5547`, `outside` mean share `0.0324` (`3.24%`), `4/9` roles passing `>= 0.60`, `7/9` marks passing `>= 0.60` (sub-`0.60` roles: `state_limitation_or_caveat` `0.2874`, `refute_or_reject` `0.3668`, `define_or_classify` `0.5672`, `explain_mechanism_or_cause` `0.5308`, `provide_background_or_context` `0.4874`; sub-`0.60` marks: `boosted` `0.5079`, `scope_or_limitation` `0.5207`).
- **Document-held-out folds (`5`, `seed = 64004`):**

| Fold | Documents | Eval sentences | Areas (`count`) | Area names | `role` CSL |
| ---: | ---: | ---: | ---: | --- | ---: |
| 0 | 4 | 257 | 3 | `engineering`, `physics`, `top10` | 1.688286 |
| 1 | 4 | 215 | 4 | `computing`, `engineering`, `essays`, `social-science` | 1.757559 |
| 2 | 6 | 247 | 3 | `biology`, `engineering`, `top10` | 1.749972 |
| 3 | 4 | 235 | 3 | `computing`, `essays`, `physics` | 1.757987 |
| 4 | 6 | 266 | 4 | `biology`, `computing`, `engineering`, `social-science` | 1.805690 |

- **Per-fold mark class-share loss (CSL):**

| Fold | `hedged` | `boosted` | `cites_source` | `quantified` | `evaluative` | `comparative_or_contrastive` | `scope_or_limitation` | `causal_or_explanatory` | `signposting_or_metadiscourse` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.300834 | 0.101868 | 0.277597 | 0.391490 | 0.518491 | 0.256206 | 0.223387 | 0.485565 | 0.233180 |
| 1 | 0.301443 | 0.089516 | 0.305896 | 0.397759 | 0.516490 | 0.242756 | 0.223262 | 0.487666 | 0.223690 |
| 2 | 0.266068 | 0.104406 | 0.318034 | 0.397938 | 0.518082 | 0.276525 | 0.225403 | 0.478585 | 0.252066 |
| 3 | 0.286940 | 0.096487 | 0.300860 | 0.418430 | 0.499213 | 0.241846 | 0.204270 | 0.478418 | 0.225200 |
| 4 | 0.317368 | 0.076063 | 0.310649 | 0.434567 | 0.500824 | 0.197286 | 0.219542 | 0.480801 | 0.217296 |

- **Role head (`10` classes: `9` D-112 v2 roles + `other`; `762` agreed sentences, `1,219` soft training targets, `role_other_is_miss = false`):**

| Role class | Agreed (`main`) | Reader A (`main`) | Reader B (`main`) | Soft target mass |
| --- | ---: | ---: | ---: | ---: |
| `propose_or_recommend` | 52 | 58 | 95 | 76.5 |
| `state_limitation_or_caveat` | 14 | 18 | 74 | 46.0 |
| `refute_or_reject` | 6 | 14 | 18 | 16.0 |
| `compare_or_contrast` | 33 | 37 | 55 | 46.0 |
| `define_or_classify` | 41 | 50 | 89 | 69.5 |
| `describe_method_or_procedure` | 78 | 91 | 148 | 119.5 |
| `report_finding_or_observation` | 195 | 254 | 297 | 275.5 |
| `explain_mechanism_or_cause` | 149 | 278 | 202 | 240.0 |
| `provide_background_or_context` | 173 | 390 | 192 | 290.5 |
| `other` | 21 | 30 | 49 | 39.5 |

- **Mark heads (`9` active binary heads, `skip_marks = []`):**

| Mark head | Agreed `yes` | Agreed `no` | Agreed total | Train targets | Soft `yes` mass | Agreed `yes` by fold `[0..4]` |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `hedged` | 92 | 1,060 | 1,152 | 1,219 | 125.5 | `[17, 11, 24, 18, 22]` |
| `boosted` | 15 | 1,176 | 1,191 | 1,219 | 29.0 | `[1, 4, 2, 3, 5]` |
| `cites_source` | 80 | 1,050 | 1,130 | 1,220 | 125.0 | `[23, 11, 9, 17, 20]` |
| `quantified` | 181 | 950 | 1,131 | 1,217 | 224.0 | `[53, 38, 32, 28, 30]` |
| `evaluative` | 201 | 851 | 1,052 | 1,215 | 282.5 | `[25, 36, 43, 42, 55]` |
| `comparative_or_contrastive` | 68 | 1,080 | 1,148 | 1,219 | 103.5 | `[9, 12, 6, 9, 32]` |
| `scope_or_limitation` | 39 | 1,116 | 1,155 | 1,220 | 71.5 | `[5, 4, 11, 11, 8]` |
| `causal_or_explanatory` | 199 | 884 | 1,083 | 1,217 | 266.0 | `[40, 25, 47, 27, 60]` |
| `signposting_or_metadiscourse` | 67 | 1,081 | 1,148 | 1,220 | 103.0 | `[15, 13, 9, 16, 14]` |

## Frozen Training & Evaluation Settings (Zero Hidden Defaults)

- **Encoder:** local `ModernBERT-base` (`/work/embed-write-train/ModernBERT-base/8949b909ec900327062f0ebf497f51aef5e6f0c8`), `attention = "sdpa"`, `precision = "bf16"`, all 5 snapshot files sha256-pinned.
- **Arms (`2`):** `shared` (all 10 active heads, equal unit `loss_weights = 1.0`) and `only:role` (single-head role baseline).
- **Schedule:** `learning_rate = 1e-4`, `epochs = 24`, `warmup_share = 0.1`, `sections_per_update = 1`, `weight_decay = 0.01`, `betas = [0.9, 0.999]`, `epsilon = 1e-8`, `clip_grad_norm = 1.0`, `dropout = 0.1`.
- **Seeds & stall rule:** `3` base seeds (`66001`, `66002`, `66003`) + `2` replacement seeds (`66004`, `66005`); per-head stall rule `{epoch_share: 0.5, threshold: 0.95, max_replacements: 2}` (`judge_ep = 12` of `24`).
- **Planned fits:** `0` search fits, **`30` base final fits** (`2` arms × `5` folds × `3` base seeds), at most **`50` fits** if all replacement seeds are triggered.
- **Evaluation:** `role_other_is_miss = false`, per-head `bars = 0.60`, `margins = 0.02`, `min_train_floor = 0.60`, `bootstrap_draws = 2000`, `bootstrap_seed = 66100`.

## Pinned Hashes (sha256)

- **Private `output/moves/mv66-r313/report_compat.json`:** `de381a1fcfc1707ec7979ffec58cf1e3c3a8389869362ae58f32b5c54c65219c`
- **Private `output/moves/mv66-r313/table_compat.jsonl`:** `6744f6e3366fb2cfa1a4079a64b13dd13939ac7061ed18ba588efe437412d9c2`
- **Private `output/moves/mv66-r313/config.json`:** `0e1ce7ed2209944869c941f65bd05fea4e5531cbb2edd6f07ecba9aa68b5ad4a`
- **Private `output/moves/mv66-r313/plan.json`:** `1e0af17a5dca893d3618490ec175656768917c9642a72b5e7c10e2995036e635`
- **Private `output/moves/mv66-r313/freeze.json`:** `e1a217a76f9b0b63710bc5527ae91574e8ea889c5fb7850514307c6262f773f6`
- **Plan `token_ids_sha256`:** `5daab298750f5e220f68a290dc07af13da33b0b582214eb7af67634aa09064bc`
- **Plan `targets_sha256`:** `ceb1ec1fe2742deba5b7d8069526ec38a6122cf44fe1d67d5a5514e413fc8bb6`
- **Tracked `experiments/preregistration/d112_v2_multihead_rehearsal.json`:** `7707d18b3a5a30d67a62f075e87dce329e90b062a145402b5a059a446d1a345b`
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
- **Module `experiments/d112_v2_multihead_rehearsal.py`:** `1987de7611ec41a19b5e71915a2249064cf22c2ad8dd7f899b7ec5df2d131919`
- **Module `experiments/move_tagger_multi.py`:** `4a5294a0f7d50076034eb800b2c084167d7e3337b640cd791e612556408bea82`
- **Module `experiments/move_tagger_serve.py`:** `02a0d6cdbe3960d80bcede8f54ad63aa6ca0b04c095d30a74b1487eefa371807`
- **Module `experiments/closed_labelling.py`:** `3bd0ead13a3733f9bc5eae93677cd843a5e4a3ff776d1bb63dbeec07b87698ca`
- **Module `experiments/moves_inventory.py`:** `87613248b7e01d0d88870d045ae9f2c9b4668cc944b9beb987f20ebe3db23487`

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges AND MV-65 Step 2 Validates `epoch_share = 0.5`)

```sh
# 1. GPU fits across folds 0..4 (30 base fits; up to 50 with replacements)
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:4 -e 120m -n "embed-write MV-66 fit folds 0 1 2 3 4" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi fit \
  --out /work/embed-write/output/moves/mv66-r313 --folds 0 1 2 3 4

# 2. Held-out predictions across all 5 folds
/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:4 -e 15m -n "embed-write MV-66 predict" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi predict \
  --out /work/embed-write/output/moves/mv66-r313

# 3. Read held-out kappas, CIs, interference D, and train-floor checks
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-66 read" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.move_tagger_multi read \
  --out /work/embed-write/output/moves/mv66-r313

# 4. Export fold-0 shared serving bundle (MV-60)
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-66 serve export" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.move_tagger_serve export \
  --run-dir /work/embed-write/output/moves/mv66-r313 --arm shared --fold 0 \
  --out /work/embed-write/output/moves/mv66-r313/bundle-fold0

# 5. Live scoring & parity check against fold-0 held-out predictions
/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:4 -e 10m -n "embed-write MV-66 serve score" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_serve score \
  --bundle /work/embed-write/output/moves/mv66-r313/bundle-fold0 \
  --sections /work/embed-write/output/moves/mv64-r313/sections.jsonl \
  --out /work/embed-write/output/moves/mv66-r313/serve-preds-fold0.jsonl --device cuda
```
