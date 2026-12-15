# MV-72 · D-112 v3 midweight (`1/3` per mark) multi-head `ModernBERT-base` rehearsal: step 1 freeze (zero fits)

> **Disclaimer (D-110, D-112, D-034):** This is a strictly **LLM-built / provisional rehearsal** on MV-67's D-023-audited `table.jsonl` (labels of two local language models, `c0.gemma-26b` and `c2.qwen3.8-27b-hq`, over `1,212` non-MV-33 discovery sentences across `14` remaining disjoint documents and `5` corpus areas). It is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 ran **zero GPU fits** and sent **zero model requests** (`$0.00` USD cloud spend; D-034 review-gated freeze).

- **Row & lane:** MV-72 Step 1 of `docs/todo-09-corpus.md` (Round 94), lane `R313/A409` (2026-12-15).
- **Module & tests:** `experiments/d112_v3_midweight_rehearsal.py` (`freeze`, `verify_mv67_inputs`, `build_config`, `MIDWEIGHT_LOSS_WEIGHTS`, CLI; caller: CLI, unwired in product code by design until MV-46 / G-01 / G-04 pass), `tests/test_d112_v3_midweight_rehearsal.py` (`6` tests, `0` skips; tests-first red run under `gq` lease `8fb9494b6c` at `b9f54568`, green run under `gq` lease `a3ed1602b6` at `a19b84dc`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Reuses verified helpers from `experiments/d112_v3_multihead_rehearsal.py`, `experiments/d112_v2_midweight_rehearsal.py`, and `experiments/d112_v2_multihead_rehearsal.py` without modifying any of them; neither `experiments/move_tagger_multi.py` (MV-58), `experiments/move_tagger_serve.py` (MV-60), `experiments/d112_v2_*.py`, `experiments/d112_v3_multihead_rehearsal.py`, `docs/todo*.md`, nor any `output/moves/mv61..mv71` artifact was modified.
- **Preregistration record:** `experiments/preregistration/d112_v3_midweight_rehearsal.json` (aggregate counts, fold/head summaries, midweight loss weights, and hashes only; zero corpus text, zero document IDs, zero section IDs, zero document titles).
- **Private freeze folder:** `/work/embed-write/output/moves/mv72-r313/` (`report_compat.json`, `table_compat.jsonl`, `config.json`, `plan.json`, `freeze.json`; zero checkpoints or predictions).
- **Freeze run evidence:** executed once under `gq` lease `542cd84ac3` (`cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`), exit `0`, `0` fits, `0` model requests, `$0.00` USD.
- **MV-69 adapter byte-identity verified (`cmp -s` exit `0`):**
  - `report_compat.json` (`4a9cf9772ce55e79d794516affbdf0bf08bcdd7852708cd72568280d2f4156a8`) is **byte-identical** to `/work/embed-write/output/moves/mv69-r313/report_compat.json`.
  - `table_compat.jsonl` (`357e2f070f1237e38e95432c9754e7ab614a27c900f4f3b668fe963f8d05a1e6`) is **byte-identical** to `/work/embed-write/output/moves/mv69-r313/table_compat.jsonl`.
  - `plan_token_ids_sha256` (`dd0fe4212daaf184c04ea223ddc50a6a0413b8072b32249168a00ac7a860affe`) and `plan_targets_sha256` (`357abacde2e3a09f0a38e917b6efa6473619970abe8b029fd1d624fce97f63f8`) also match MV-69 identically.

## Motivation: Completing the 2×2 Matrix (Scheme Quality × Mark Loss Weight)

Two audited Step 2 rehearsals independently lifted multi-head `ModernBERT-base` performance along orthogonal axes:

- **MV-69 (`PR #1485`, merge `b0c53b1` — D-112 v3 labels + balanced `1/9`/mark):** replacing MV-64 v2 labels with MV-67's tightened D-112 v3 labels (`14` docs / `5` areas) lifted `role` (`shared = 0.5350 [0.4704, 0.5959]`, `only:role = 0.5378 [0.4787, 0.5925]`, `D = -0.0028 [-0.0393, +0.0311]`, `0` shared stalls) and multiple marks (`quantified = 0.7758`, `causal_or_explanatory = 0.6448`, `hedged = 0.5678`, `comparative_or_contrastive = 0.5047`).
- **MV-70 (`PR #1486`, merge `0dc04b2` — D-112 v2 labels + midweight `1/3`/mark):** raising mark loss weights from `1/9` to the geometric midpoint `1/3` (`total mark weight = 3.0`, `sum = 4.0`, `25%` role / `75%` marks) on MV-64 achieved **`0` stalls across all 30 models**, zero role penalty vs MV-68 (`role shared = 0.5272 [0.4751, 0.5802]`, `D = -0.0028 [-0.0260, +0.0202]`), and `+0.10` mark recovery on `hedged` (`0.5189`, `+0.1031`) and `signposting_or_metadiscourse` (`0.5775`, `+0.0999`).

**MV-72 completes the 2×2 matrix** (`{v2, v3} × {1/9 balanced, 1/3 midweight}`):

- **Controlled delta vs. MV-69:** holds MV-67's identical D-023-audited v3 population, folds (`seed = 67004`), byte-identical `report_compat.json` and `table_compat.jsonl`, `ModernBERT-base` encoder (`sdpa`, `bf16`), `10` active heads (`skip_marks = []`), `arms = ["shared", "only:role"]`, `lr = 1e-4`, `epochs = 24`, `warmup_share = 0.1`, `stall = {epoch_share: 0.5, threshold: 0.95, max_replacements: 2}` (`judge_ep = 12` of `24`), and evaluation settings constant, changing **only** `loss_weights` to MV-70's geometric-midpoint `1/3` per mark (`role = 1.0`, each of 9 marks `= 1/3`, total mark weight `= 3.0`, total sum `= 4.0`, `25%` role / `75%` marks) and fresh MV-72 seeds (`BASE_SEEDS = [72001, 72002, 72003]`, `REPLACEMENT_SEEDS = [72004, 72005]`, `BOOTSTRAP_SEED = 72100`, disjoint from MV-66, MV-68, MV-69, and MV-70).

## Step 2 Precondition (Mandatory Before Any GPU Fit)

MV-72 Step 2 is submitted by the planner **only after**:

1. **MV-72 Step 1 D-034 review & merge:** This freeze PR passes independent strong-model D-034 review (`gemini-4-neon-high`) and merges to `main`.

## Frozen Population, Folds, and Per-Head Class Counts

- **Population:** `14` remaining disjoint non-MV-33 discovery documents (`0` MV-33 documents, `0` test-half documents) spanning `5` corpus areas (`computing`, `engineering`, `physics`, `social-science`, `top10`), `62` sections, `75` tokenized units (`max_tokens = 2048`, `include_heading_and_para_marks = false`), `1,212` `main` counting sentences (`0` top-up sentences; `top_up_in_train = false`).
- **Active heads (`10`, `skip_marks = []`):** `role` (`9` classes: `8` D-112 v3 named roles + `other`, `826` agreed sentences, `1,206` soft training targets, `loss_weight = 1.0`) + `9` binary mark heads (`hedged`, `boosted`, `cites_source`, `quantified`, `evaluative`, `comparative_or_contrastive`, `scope_or_limitation`, `causal_or_explanatory`, `signposting_or_metadiscourse`, each `loss_weight = 1/3`).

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
- **Arms (`2`):** `shared` (all 10 active heads, midweight `loss_weights`: `role = 1.0`, each of 9 marks `= 1/3`, total mark weight `= 3.0`, total sum `= 4.0`, `25%` role / `75%` marks) and `only:role` (single-head role baseline).
- **Schedule:** `learning_rate = 1e-4`, `epochs = 24`, `warmup_share = 0.1`, `sections_per_update = 1`, `weight_decay = 0.01`, `betas = [0.9, 0.999]`, `epsilon = 1e-8`, `clip_grad_norm = 1.0`, `dropout = 0.1`.
- **Seeds & stall rule:** `3` base seeds (`72001`, `72002`, `72003`) + `2` replacement seeds (`72004`, `72005`); per-head stall rule `{epoch_share: 0.5, threshold: 0.95, max_replacements: 2}` (`judge_ep = 12` of `24`).
- **Planned fits:** `0` search fits, **`30` base final fits** (`2` arms × `5` folds × `3` base seeds), at most **`50` fits** if all replacement seeds are triggered.
- **Evaluation:** `role_other_is_miss = false`, per-head `bars = 0.60`, `margins = 0.02`, `min_train_floor = 0.60`, `bootstrap_draws = 2000`, `bootstrap_seed = 72100`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| Targeted unit tests (red, tests-first) | `8fb9494b6c` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| Targeted unit tests (green) | `a3ed1602b6` | `cpu:2` | 2 | 0 | `6` tests OK, `0` skips (`0.279 s`) |
| Step 1 `freeze` | `542cd84ac3` | `cpu:2` | 2 | 0 | `0` fits, `0` requests, `$0.00` USD, all 5 private files + preregistration JSON written |

## Pinned Hashes (sha256)

- **Private `output/moves/mv72-r313/report_compat.json` (byte-identical to MV-69):** `4a9cf9772ce55e79d794516affbdf0bf08bcdd7852708cd72568280d2f4156a8`
- **Private `output/moves/mv72-r313/table_compat.jsonl` (byte-identical to MV-69):** `357e2f070f1237e38e95432c9754e7ab614a27c900f4f3b668fe963f8d05a1e6`
- **Private `output/moves/mv72-r313/config.json`:** `860ec4dad46cfca3564dead71d4fe218f2d9d5feeac708cdc64c76f37471ecde`
- **Private `output/moves/mv72-r313/plan.json`:** `000ee9f0dc7c6dace0abe999d407b67b2d28657acc9dad368eebe4ec1b869705`
- **Private `output/moves/mv72-r313/freeze.json`:** `739afbb12adafe7562dd4c3d4ea71f9cc20793a423d73b4aaec4021153eaff5f`
- **Plan `token_ids_sha256` (identical to MV-69):** `dd0fe4212daaf184c04ea223ddc50a6a0413b8072b32249168a00ac7a860affe`
- **Plan `targets_sha256` (identical to MV-69):** `357abacde2e3a09f0a38e917b6efa6473619970abe8b029fd1d624fce97f63f8`
- **Tracked `experiments/preregistration/d112_v3_midweight_rehearsal.json`:** `83dd5dc321f876cbb9ef81b46aa3e15a906527ba9238bf540f7e2e1b2695d2b4`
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
- **Module `experiments/d112_v3_midweight_rehearsal.py`:** `43c0a02552005905de77d963f9dede9a348244723405a0876df0bbfbca3d58fd`
- **Module `experiments/d112_v3_multihead_rehearsal.py`:** `ed2fa06fd83b63190967c7a3a9cac19c773b167323ad936efc913fde6d8dd33b`
- **Module `experiments/d112_v2_midweight_rehearsal.py`:** `57a5b735f112ac8c58ee7f45f208668fb46d176c69fd92a918d160e4f3ad3bd4`
- **Module `experiments/d112_v2_multihead_rehearsal.py`:** `1987de7611ec41a19b5e71915a2249064cf22c2ad8dd7f899b7ec5df2d131919`
- **Module `experiments/move_tagger_multi.py`:** `4a5294a0f7d50076034eb800b2c084167d7e3337b640cd791e612556408bea82`
- **Module `experiments/move_tagger_serve.py`:** `02a0d6cdbe3960d80bcede8f54ad63aa6ca0b04c095d30a74b1487eefa371807`
- **Module `experiments/closed_labelling.py`:** `3bd0ead13a3733f9bc5eae93677cd843a5e4a3ff776d1bb63dbeec07b87698ca`
- **Module `experiments/moves_inventory.py`:** `87613248b7e01d0d88870d045ae9f2c9b4668cc944b9beb987f20ebe3db23487`

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. GPU fits across folds 0..4 (30 base fits; up to 50 with replacements)
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:4 -e 120m -n "embed-write MV-72 fit folds 0 1 2 3 4" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi fit \
  --out /work/embed-write/output/moves/mv72-r313 --folds 0 1 2 3 4

# 2. Held-out predictions across all 5 folds
/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:4 -e 15m -n "embed-write MV-72 predict" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi predict \
  --out /work/embed-write/output/moves/mv72-r313

# 3. Read held-out kappas, CIs, interference D, and train-floor checks
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-72 read" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.move_tagger_multi read \
  --out /work/embed-write/output/moves/mv72-r313

# 4. Export fold-0 shared serving bundle (MV-60)
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-72 serve export" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.move_tagger_serve export \
  --run-dir /work/embed-write/output/moves/mv72-r313 --arm shared --fold 0 \
  --out /work/embed-write/output/moves/mv72-r313/bundle-fold0

# 5. Live scoring & parity check against fold-0 held-out predictions
/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:4 -e 10m -n "embed-write MV-72 serve score" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_serve score \
  --bundle /work/embed-write/output/moves/mv72-r313/bundle-fold0 \
  --sections /work/embed-write/output/moves/mv67-r313/sections.jsonl \
  --out /work/embed-write/output/moves/mv72-r313/serve-preds-fold0.jsonl --device cuda
```
