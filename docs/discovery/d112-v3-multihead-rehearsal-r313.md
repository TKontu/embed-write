# MV-69 · D-112 v3 balanced-loss multi-head `ModernBERT-base` rehearsal: step 1 freeze (zero fits)

> **Disclaimer (D-110, D-112, D-034):** This is a strictly **LLM-built / provisional rehearsal** on MV-67's D-023-audited `table.jsonl` (labels of two local language models, `c0.gemma-26b` and `c2.qwen3.8-27b-hq`, over `1,212` non-MV-33 discovery sentences across `14` remaining disjoint documents and `5` corpus areas). It is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 ran **zero GPU fits** and sent **zero model requests** (`$0.00` USD cloud spend; D-034 review-gated freeze).

- **Row & lane:** MV-69 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A401` (2026-12-15).
- **Module & tests:** `experiments/d112_v3_multihead_rehearsal.py` (`freeze`, `verify_mv67_inputs`, `build_config`, `BALANCED_LOSS_WEIGHTS`, CLI; caller: CLI, unwired in product code by design until MV-46 / G-01 / G-04 pass), `tests/test_d112_v3_multihead_rehearsal.py` (`6` tests, `0` skips; tests-first red run under `gq` lease `fa2b0ec6c3`, green run under `gq` lease `76db278880`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Reuses verified helpers from `experiments/d112_v2_multihead_rehearsal.py` and `experiments/d112_v2_balanced_loss_rehearsal.py` without modifying either; neither `experiments/move_tagger_multi.py` (MV-58), `experiments/move_tagger_serve.py` (MV-60), `experiments/d112_v2_multihead_rehearsal.py` (MV-66), `experiments/d112_v2_balanced_loss_rehearsal.py` (MV-68), `docs/todo*.md`, nor any `output/moves/mv61..mv68` artifact was modified.
- **Preregistration record:** `experiments/preregistration/d112_v3_multihead_rehearsal.json` (aggregate counts, fold/head summaries, balanced weights, and hashes only; zero corpus text, zero document IDs, zero section IDs, zero document titles).
- **Private freeze folder:** `/work/embed-write/output/moves/mv69-r313/` (`report_compat.json`, `table_compat.jsonl`, `config.json`, `plan.json`, `freeze.json`; zero checkpoints or predictions).
- **Freeze run evidence:** executed once under `gq` lease `e88fbbda6e` (`cpu:4`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`), exit `0`, `0` fits, `0` model requests, `$0.00` USD.

## Motivation: Isolating D-112 v3 Scheme Quality Under MV-68's Balanced-Loss Recipe

In **MV-68** (`PR #1471`, Step 2 lane `R313/A394`), balancing the 10-head loss (`role = 1.0`, each of `9` marks `= 1/9`, total sum `2.0`, 50% role / 50% total marks) reversed MV-66's negative role interference on MV-64's D-112 v2 labels:

- **MV-68 `role` held-out kappa (MV-64 v2 labels):** `shared = 0.5285` (`[0.4834, 0.5738]`) vs. `only:role = 0.4970` (`[0.4353, 0.5561]`), interference **`D = +0.0316`** (`[-0.0020, +0.0689]`, `costs_more_than_margin = false`).

Separately, **MV-67** tightened the D-112 scheme from v2 (MV-64: overall role kappa `0.5547`, `4/9` roles `>= 0.60`) to **v3** (MV-67: overall role kappa **`0.6126`**, **`6/8`** roles `>= 0.60`, **`7/9`** marks `>= 0.60`, `outside = 3.81%`, collapsing ultra-rare `refute_or_reject` and adding contrastive boundary rules).

**MV-69 isolates scheme quality under MV-68's exact balanced-loss recipe:**

- **Controlled delta (scheme / label quality):** replaces MV-64 v2 labels (`9` roles + `other`) with MV-67's D-023-audited v3 labels (`8` tightened roles + `other` = `9` role classes, `9` binary marks, `1,212` sentences across `14` remaining disjoint non-MV-33 discovery documents spanning `5` corpus areas, `62` sections, `5` document-level folds `seed = 67004`).
- **Fresh MV-69 seeds:** `BASE_SEEDS = [69001, 69002, 69003]`, `REPLACEMENT_SEEDS = [69004, 69005]`, `BOOTSTRAP_SEED = 69100` (disjoint from MV-66 `66001..66100` and MV-68 `68001..68100`).
- **Held constant vs. MV-68:** identical `ModernBERT-base` encoder (`sdpa`, `bf16`), identical balanced `loss_weights` (`role = 1.0`, each of `9` marks `= 1/9`, total sum `2.0`), identical `10` active heads (`skip_marks = []`), identical `arms = ["shared", "only:role"]`, `lr = 1e-4`, `epochs = 24`, `warmup_share = 0.1`, `stall = {epoch_share: 0.5, threshold: 0.95, max_replacements: 2}` (`judge_ep = 12` of `24`), and identical evaluation bars (`0.60`), margins (`0.02`), and `min_train_floor = 0.60`.

## Step 2 Precondition (Mandatory Before Any GPU Fit)

MV-69 Step 2 is submitted by the planner **only after**:

1. **MV-69 Step 1 D-034 review & merge:** This freeze PR passes independent strong-model D-034 review (`gemini-4-neon-high`) and merges to `main`.

## Frozen Population, Folds, and Per-Head Class Counts

- **Population:** `14` remaining disjoint non-MV-33 discovery documents (`0` MV-33 documents, `0` test-half documents) spanning `5` corpus areas (`computing`, `engineering`, `physics`, `social-science`, `top10`), `62` sections, `75` tokenized units (`max_tokens = 2048`, `include_heading_and_para_marks = false`), `1,212` `main` counting sentences (`0` top-up sentences; `top_up_in_train = false`).
- **Active heads (`10`, `skip_marks = []`):** `role` (`9` classes: `8` D-112 v3 named roles + `other`, `826` agreed sentences, `1,206` soft training targets, `loss_weight = 1.0`) + `9` binary mark heads (`hedged`, `boosted`, `cites_source`, `quantified`, `evaluative`, `comparative_or_contrastive`, `scope_or_limitation`, `causal_or_explanatory`, `signposting_or_metadiscourse`, each `loss_weight = 1/9`).

### Document-Held-Out Folds (`5`, `seed = 67004`)

| Fold | Documents | Eval sentences | Areas (`count`) | Area names | `role` CSL |
| ---: | ---: | ---: | ---: | --- | ---: |
| 0 | 3 | 215 | 3 | `engineering`, `physics`, `top10` | 1.737133 |
| 1 | 3 | 296 | 3 | `computing`, `engineering`, `social-science` | 1.779489 |
| 2 | 3 | 282 | 2 | `social-science`, `top10` | 1.766129 |
| 3 | 2 | 218 | 2 | `computing`, `top10` | 1.758940 |
| 4 | 3 | 201 | 3 | `engineering`, `physics`, `top10` | 1.705427 |

### Role Class Counts (`9` Classes = `8` D-112 v3 Named Roles + `other`)

| Role class | Agreed (`main`) | Reader A (`main`) | Reader B (`main`) | Soft mass (`main`) |
| --- | ---: | ---: | ---: | ---: |
| `propose_or_recommend` | 40 | 42 | 64 | 53.0 |
| `state_limitation_or_caveat` | 48 | 57 | 94 | 75.0 |
| `compare_or_contrast` | 43 | 66 | 60 | 62.5 |
| `define_or_classify` | 35 | 37 | 88 | 62.5 |
| `describe_method_or_procedure` | 55 | 65 | 98 | 81.5 |
| `report_finding_or_observation` | 294 | 366 | 409 | 387.5 |
| `explain_mechanism_or_cause` | 101 | 160 | 135 | 147.5 |
| `provide_background_or_context` | 179 | 383 | 202 | 290.5 |
| `other` | 31 | 36 | 56 | 46.0 |

### Binary Mark Class Counts (`9` Active Marks, `skip_marks = []`)

| Mark head | Agreed `yes` | Agreed `no` | Agreed total | Train targets | Soft `yes` mass | Agreed `yes` by fold (`0..4`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `hedged` | 95 | 1,050 | 1,145 | 1,200 | 122.5 | `[22, 19, 26, 13, 15]` |
| `boosted` | 15 | 1,164 | 1,179 | 1,200 | 25.5 | `[1, 5, 6, 1, 2]` |
| `cites_source` | 119 | 1,005 | 1,124 | 1,211 | 162.5 | `[16, 49, 34, 5, 15]` |
| `quantified` | 161 | 985 | 1,146 | 1,211 | 193.5 | `[27, 40, 43, 33, 18]` |
| `evaluative` | 177 | 870 | 1,047 | 1,199 | 253.0 | `[39, 70, 25, 13, 30]` |
| `comparative_or_contrastive` | 59 | 1,091 | 1,150 | 1,212 | 90.0 | `[10, 18, 13, 9, 9]` |
| `scope_or_limitation` | 11 | 1,159 | 1,170 | 1,202 | 27.0 | `[0, 4, 1, 4, 2]` |
| `causal_or_explanatory` | 209 | 876 | 1,085 | 1,201 | 267.0 | `[42, 52, 44, 38, 33]` |
| `signposting_or_metadiscourse` | 67 | 1,100 | 1,167 | 1,202 | 84.5 | `[12, 19, 11, 18, 7]` |

## Frozen Training & Evaluation Settings (Zero Hidden Defaults)

- **Encoder:** local `ModernBERT-base` (`/work/embed-write-train/ModernBERT-base/8949b909ec900327062f0ebf497f51aef5e6f0c8`), `attention = "sdpa"`, `precision = "bf16"`, all 5 snapshot files sha256-pinned.
- **Arms (`2`):** `shared` (all 10 active heads, balanced `loss_weights`: `role = 1.0`, each of 9 marks `= 1/9`, total sum `= 2.0`) and `only:role` (single-head role baseline).
- **Schedule:** `learning_rate = 1e-4`, `epochs = 24`, `warmup_share = 0.1`, `sections_per_update = 1`, `weight_decay = 0.01`, `betas = [0.9, 0.999]`, `epsilon = 1e-8`, `clip_grad_norm = 1.0`, `dropout = 0.1`.
- **Seeds & stall rule:** `3` base seeds (`69001`, `69002`, `69003`) + `2` replacement seeds (`69004`, `69005`); per-head stall rule `{epoch_share: 0.5, threshold: 0.95, max_replacements: 2}` (`judge_ep = 12` of `24`).
- **Planned fits:** `0` search fits, **`30` base final fits** (`2` arms × `5` folds × `3` base seeds), at most **`50` fits** if all replacement seeds are triggered.
- **Evaluation:** `role_other_is_miss = false`, per-head `bars = 0.60`, `margins = 0.02`, `min_train_floor = 0.60`, `bootstrap_draws = 2000`, `bootstrap_seed = 69100`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| Targeted unit tests (red, tests-first) | `fa2b0ec6c3` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| Targeted unit tests (green) | `76db278880` | `cpu:2` | 2 | 0 | `6` tests OK, `0` skips (`0.194 s`) |
| Step 1 `freeze` | `e88fbbda6e` | `cpu:4` | 4 | 0 | `0` fits, `0` requests, `$0.00` USD, all 5 private files + preregistration JSON written |

## Pinned Hashes (sha256)

- **Private `output/moves/mv69-r313/report_compat.json`:** `4a9cf9772ce55e79d794516affbdf0bf08bcdd7852708cd72568280d2f4156a8`
- **Private `output/moves/mv69-r313/table_compat.jsonl`:** `357e2f070f1237e38e95432c9754e7ab614a27c900f4f3b668fe963f8d05a1e6`
- **Private `output/moves/mv69-r313/config.json`:** `c259a3e53dc07c1012b67d39851ccfba1e1db272a3fb3e103c8f423cc43a1b87`
- **Private `output/moves/mv69-r313/plan.json`:** `6491cba1d5518b4ad2cffd0251f6839012a6310ac2299305bc6a61c579eb5ad5`
- **Private `output/moves/mv69-r313/freeze.json`:** `d597d9a3f0ffa74fbef3c5af1829fda7a0dc1a5988f23da386a1090ae53a523d`
- **Plan `token_ids_sha256`:** `dd0fe4212daaf184c04ea223ddc50a6a0413b8072b32249168a00ac7a860affe`
- **Plan `targets_sha256`:** `357abacde2e3a09f0a38e917b6efa6473619970abe8b029fd1d624fce97f63f8`
- **Tracked `experiments/preregistration/d112_v3_multihead_rehearsal.json`:** `e0caca3df633b62b1998d12b392ccda49a25806c03e2be60f022b4f3ab19287b`
- **MV-67 `freeze.json`:** `7544f63a4fafd0ee9e8636fc44dd48c80288fc083c31b56d098af6e1da3faa9a`
- **MV-67 `scheme.json`:** `516c97ed6f1c31aa4cdb023a7e0efaa25899ca29aa6649d23848532d3cbfe55b`
- **MV-67 `config.json`:** `61f72d0911b95083eab7845a4038448409e42ef0782720dcdf34ff26a5abf0d3`
- **MV-67 `sections.jsonl`:** `4123c97cc9c167ff5301155ec5bf79a823b44fc73178e83ca236b7b8846138b2`
- **MV-67 `run/report.json`:** `916646d7c8d0ec4606b1fae9c6fb464ecf5a246b0b3557ba9bec8c8329081000`
- **MV-67 `run/table.jsonl`:** `dea9631c5559f90007ca6459fe2bd221c0a0c732cb944ddd081586ea47ce1023`
- **ModernBERT-base `config.json`:** `1609d59e627c33eaed524b4f01e546d42e84190a079a5a5ded84b212c41c324f`
- **ModernBERT-base `model.safetensors`:** `340ac08b74eef0d7bdec2d7981a6a3d4249bf0e6aab60634b72ad02c2b8023a9`
- **ModernBERT-base `special_tokens_map.json`:** `ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049`
- **ModernBERT-base `tokenizer.json`:** `9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1`
- **ModernBERT-base `tokenizer_config.json`:** `3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2`
- **Module `experiments/d112_v3_multihead_rehearsal.py`:** `ed2fa06fd83b63190967c7a3a9cac19c773b167323ad936efc913fde6d8dd33b`
- **Module `experiments/d112_v2_balanced_loss_rehearsal.py`:** `f1894f40a744b4fb0c1c658e4eb711e9f2a9d99200fbbf3381f9d89a9bbaf03f`
- **Module `experiments/d112_v2_multihead_rehearsal.py`:** `1987de7611ec41a19b5e71915a2249064cf22c2ad8dd7f899b7ec5df2d131919`
- **Module `experiments/move_tagger_multi.py`:** `4a5294a0f7d50076034eb800b2c084167d7e3337b640cd791e612556408bea82`
- **Module `experiments/move_tagger_serve.py`:** `02a0d6cdbe3960d80bcede8f54ad63aa6ca0b04c095d30a74b1487eefa371807`
- **Module `experiments/closed_labelling.py`:** `3bd0ead13a3733f9bc5eae93677cd843a5e4a3ff776d1bb63dbeec07b87698ca`
- **Module `experiments/moves_inventory.py`:** `87613248b7e01d0d88870d045ae9f2c9b4668cc944b9beb987f20ebe3db23487`

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. GPU fits across folds 0..4 (30 base fits; up to 50 with replacements)
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:4 -e 120m -n "embed-write MV-69 fit folds 0 1 2 3 4" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi fit \
  --out /work/embed-write/output/moves/mv69-r313 --folds 0 1 2 3 4

# 2. Held-out predictions across all 5 folds
/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:4 -e 15m -n "embed-write MV-69 predict" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi predict \
  --out /work/embed-write/output/moves/mv69-r313

# 3. Read held-out kappas, CIs, interference D, and train-floor checks
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-69 read" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.move_tagger_multi read \
  --out /work/embed-write/output/moves/mv69-r313

# 4. Export fold-0 shared serving bundle (MV-60)
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-69 serve export" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.move_tagger_serve export \
  --run-dir /work/embed-write/output/moves/mv69-r313 --arm shared --fold 0 \
  --out /work/embed-write/output/moves/mv69-r313/bundle-fold0

# 5. Live scoring & parity check against fold-0 held-out predictions
/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:4 -e 10m -n "embed-write MV-69 serve score" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_serve score \
  --bundle /work/embed-write/output/moves/mv69-r313/bundle-fold0 \
  --sections /work/embed-write/output/moves/mv67-r313/sections.jsonl \
  --out /work/embed-write/output/moves/mv69-r313/serve-preds-fold0.jsonl --device cuda
```
