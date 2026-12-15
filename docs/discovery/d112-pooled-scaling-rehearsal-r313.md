# MV-74 · D-112 pooled-data scaling (`MV-64` + `MV-67`) multi-head `ModernBERT-base` rehearsal: step 1 freeze (zero fits)

> **Disclaimer (D-110, D-112, D-034):** This is a strictly **LLM-built / provisional rehearsal** pooling D-023-audited **MV-67** (`1,212` sentences across `14` non-MV-33 discovery documents, `62` unique sections) and **MV-64** (`1,220` sentences across `24` non-MV-33 discovery documents, `61` unique sections; labels of two local language models, `c0.gemma-26b` and `c2.qwen3.8-27b-hq`). It is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 ran **zero GPU fits** and sent **zero model requests** (`$0.00` USD cloud spend; D-034 review-gated freeze).

- **Row & lane:** MV-74 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A419` (2026-12-15).
- **Module & tests:** `experiments/d112_pooled_scaling_rehearsal.py` (`verify_inputs`, `build_pooled_compat`, `build_config`, `freeze`, `compare_subsets`, `BALANCED_LOSS_WEIGHTS`, CLI; caller: CLI, unwired in product code by design until MV-46 / G-01 / G-04 pass), `tests/test_d112_pooled_scaling_rehearsal.py` (`7` tests, `0` skips; tests-first red commit `777c56c99221a4ca0ce35548dfafd6a4ff523d71` under `gq` lease `bad55a4368`, green run under `gq` lease `ecaf78ff7d`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Reuses verified helpers from `experiments/d112_v3_multihead_rehearsal.py`, `experiments/d112_v2_balanced_loss_rehearsal.py`, and `experiments/d112_v2_multihead_rehearsal.py`, and delegates tokenization/plan to unmodified `experiments/move_tagger_multi.py` and `experiments/move_tagger_serve.py`.
- **Preregistration record:** `experiments/preregistration/d112_pooled_scaling_rehearsal.json` (aggregate counts, fold/head/source comparisons, balanced weights, pre-registered Step 2 comparison rules, and hashes only; zero corpus text, zero document IDs, zero section IDs, zero document titles or headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv74-r313/` (`sections_compat.jsonl`, `report_compat.json`, `table_compat.jsonl`, `slice_map.json`, `config.json`, `plan.json`, `freeze.json`; zero checkpoints or predictions).
- **Freeze run evidence:** executed under `gq` lease `8aefbb7613` (`cpu:4`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`), exit `0`, `0` fits, `0` model requests, `$0.00` USD.

## Motivation: Doubling Per-Fold Training Sentences (`2x`) at `$0.00` USD

From audited **MV-69** (`PR #1485`) and **MV-72** (`PR #1493`), training on MV-67 alone (`14` docs / `1,212` sentences; `~970` sentences / `~50` sections per fold) exposed fresh-seed slow-start sensitivity and acute rare-mark sparsity (`boosted`: `15` agreed `yes`; `scope_or_limitation`: `11` agreed `yes`, with `0` positives in fold 0).

Pooling D-023-audited **MV-64** (`24` docs, `7` areas, `61` unique sections, `1,220` sentences) and **MV-67** (`14` docs — strict subset of MV-64's `24` non-MV-33 discovery docs — `62` unique sections, `1,212` sentences) yields:

- **`0` sentence-key overlap** `(doc, section, sentence)` across all `2,432` sentences (`1,212` MV-67 + `1,220` MV-64).
- **`10/10` exact canonical match** (`paragraphs`, `heading`, `area`) on all `10` shared `(doc, section)` entries -> **`113` unique sections**, **`135` tokenized units**, **`2,432` main eval sentences** (`~1,945` training sentences per fold vs. `~970` in MV-69).
- **`0` MV-33 overlap** and **`0` test-half overlap** (verified from MV-64 and MV-67 provenance).
- **Clean handling of retired v2 role `refute_or_reject`:** on the **`26`** MV-64 rows where either reader answered `refute_or_reject`, the role cell is deterministically masked (`{"A": None, "B": None, "soft": None}`) so `move_tagger_multi` skips role loss and role eval on those rows while preserving all `9` shared marks verbatim with **zero invented label mapping**.
- **Zero document leakage & verbatim MV-67 folds:** all `14/14` MV-67 documents keep their exact MV-67 / MV-69 fold assignment (`seed = 67004`, cross-checked verbatim against `mv69-r313/table_compat.jsonl`). The remaining `10` MV-64-only documents are assigned deterministically across folds `0..4` (`2` docs per fold, stratified by area, `seed = 74000`), ensuring every fold holds documents from both sources and every document belongs to exactly one fold.

## Step 2 Precondition (Mandatory Before Any GPU Fit)

MV-74 Step 2 is submitted by the planner **only after**:

1. **MV-74 Step 1 D-034 review & merge:** This freeze PR passes independent strong-model D-034 review and merges to `main`.

## Frozen Population, Folds, and Per-Head Source Comparison

- **Population:** `24` non-MV-33 discovery documents (`14` MV-67 + `10` MV-64-only; `0` MV-33 docs, `0` test-half docs) spanning `7` corpus areas (`biology`, `computing`, `engineering`, `essays`, `physics`, `social-science`, `top10`), `113` unique sections, `135` tokenized units (`max_tokens = 2048`, `include_heading_and_para_marks = false`), `2,432` `main` counting sentences (`0` top-up sentences; `top_up_in_train = false`).
- **Active heads (`10`, `skip_marks = []`):** `role` (`9` classes: `8` D-112 v3 named roles + `other`, `1,582` agreed sentences, `2,399` soft training targets, `26` `refute_or_reject` rows masked, `loss_weight = 1.0`) + `9` binary mark heads (each `loss_weight = 1/9`, total sum `2.0`).

### Document-Held-Out Folds (`5`, MV-67 `seed = 67004` + MV-64-only `seed = 74000`)

| Fold | Docs (MV-67 + MV-64-only) | Sections | Eval sents (MV-67 + MV-64) | Areas (`count`) | Area names | `role` CSL |
| ---: | --- | ---: | --- | ---: | --- | ---: |
| 0 | 5 (`3 + 2`) | 17 | 481 (`215 + 266`) | 4 | `computing`, `engineering`, `physics`, `top10` | 1.799503 |
| 1 | 5 (`3 + 2`) | 26 | 619 (`296 + 323`) | 5 | `biology`, `computing`, `engineering`, `physics`, `social-science` | 1.816052 |
| 2 | 5 (`3 + 2`) | 25 | 528 (`282 + 246`) | 3 | `essays`, `social-science`, `top10` | 1.844025 |
| 3 | 4 (`2 + 2`) | 22 | 425 (`218 + 207`) | 3 | `computing`, `engineering`, `top10` | 1.792206 |
| 4 | 5 (`3 + 2`) | 23 | 379 (`201 + 178`) | 4 | `biology`, `engineering`, `physics`, `top10` | 1.731798 |

### Role Class Counts (`9` Classes = `8` D-112 v3 Named Roles + `other`; `26` MV-64 `refute_or_reject` Masked)

| Role class | Agreed pooled | Agreed MV-67 | Agreed MV-64 | Reader A (`main`) | Reader B (`main`) | Soft mass (`main`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `propose_or_recommend` | 92 | 40 | 52 | 100 | 159 | 129.5 |
| `state_limitation_or_caveat` | 62 | 48 | 14 | 75 | 164 | 119.0 |
| `compare_or_contrast` | 76 | 43 | 33 | 103 | 115 | 108.5 |
| `define_or_classify` | 76 | 35 | 41 | 87 | 177 | 132.0 |
| `describe_method_or_procedure` | 133 | 55 | 78 | 156 | 246 | 201.0 |
| `report_finding_or_observation` | 489 | 294 | 195 | 616 | 702 | 659.0 |
| `explain_mechanism_or_cause` | 250 | 101 | 149 | 431 | 337 | 384.0 |
| `provide_background_or_context` | 352 | 179 | 173 | 772 | 394 | 580.5 |
| `other` | 52 | 31 | 21 | 66 | 105 | 85.5 |

### Binary Mark Class Counts (`9` Active Marks, `skip_marks = []`)

| Mark head | Agreed `yes` pooled | Agreed `yes` MV-67 | Agreed `yes` MV-64 | Agreed total | Train targets | Soft `yes` mass | Agreed `yes` by fold (`0..4`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `hedged` | 187 | 95 | 92 | 2,297 | 2,419 | 248.0 | `[36, 42, 48, 18, 43]` |
| `boosted` | 30 | 15 | 15 | 2,370 | 2,419 | 54.5 | `[3, 5, 12, 4, 6]` |
| `cites_source` | 199 | 119 | 80 | 2,254 | 2,431 | 287.5 | `[32, 82, 51, 10, 24]` |
| `quantified` | 342 | 161 | 181 | 2,277 | 2,428 | 417.5 | `[50, 112, 73, 72, 35]` |
| `evaluative` | 378 | 177 | 201 | 2,099 | 2,414 | 535.5 | `[105, 101, 79, 39, 54]` |
| `comparative_or_contrastive` | 127 | 59 | 68 | 2,298 | 2,431 | 193.5 | `[23, 36, 31, 16, 21]` |
| `scope_or_limitation` | 50 | 11 | 39 | 2,325 | 2,422 | 98.5 | `[11, 13, 8, 10, 8]` |
| `causal_or_explanatory` | 408 | 209 | 199 | 2,168 | 2,418 | 533.0 | `[93, 98, 73, 68, 76]` |
| `signposting_or_metadiscourse` | 134 | 67 | 67 | 2,315 | 2,422 | 187.5 | `[22, 42, 23, 33, 14]` |

## Frozen Training & Evaluation Settings (Zero Hidden Defaults)

- **Encoder:** local `ModernBERT-base` (`/work/embed-write-train/ModernBERT-base/8949b909ec900327062f0ebf497f51aef5e6f0c8`), `attention = "sdpa"`, `precision = "bf16"`, all 5 snapshot files sha256-pinned.
- **Arms (`2`):** `shared` (all 10 active heads, MV-69 balanced `loss_weights`: `role = 1.0`, each of 9 marks `= 1/9`, total sum `= 2.0`) and `only:role` (single-head role baseline).
- **Schedule:** `learning_rate = 1e-4`, `epochs = 24`, `warmup_share = 0.1`, `sections_per_update = 1`, `weight_decay = 0.01`, `betas = [0.9, 0.999]`, `epsilon = 1e-8`, `clip_grad_norm = 1.0`, `dropout = 0.1`.
- **Seeds & stall rule:** `3` base seeds (`74001`, `74002`, `74003`) + `2` replacement seeds (`74004`, `74005`); per-head stall rule `{epoch_share: 0.5, threshold: 0.95, max_replacements: 2}` (`judge_ep = 12` of `24`).
- **Planned fits:** `0` search fits, **`30` base final fits** (`2` arms x `5` folds x `3` base seeds), at most **`50` fits** if all replacement seeds are triggered.
- **Evaluation & Pre-registered Step 2 Paired Subset Comparison (`compare` subcommand):**
  - `role_other_is_miss = false`, per-head `bars = 0.60`, `margins = 0.02`, `min_train_floor = 0.60`, `bootstrap_draws = 2000`, `bootstrap_seed = 74100`.
  - **`mv67_subset_vs_mv69`:** `MV-74 minus MV-69` on the `14`-doc / `1,212`-sentence MV-67 subset (enforces `14/14` verbatim fold equality, document-level paired bootstrap, `2,000` draws, `seed = 74100`) across `shared__role`, `only:role__role`, and all `9` shared marks.
  - **`mv64_subset_vs_mv68`:** `MV-74 minus MV-68` on the `24`-doc / `1,220`-sentence MV-64 subset (document-level paired bootstrap, `2,000` draws, `seed = 74200`; `26` `refute_or_reject` rows excluded from role intersection, all `9` marks evaluated on full agreed intersection).

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| Targeted unit tests (red, tests-first) | `bad55a4368` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| Targeted unit tests (green) | `ecaf78ff7d` | `cpu:2` | 2 | 0 | `7` tests OK, `0` skips (`1.217 s`) |
| Step 1 `freeze` | `8aefbb7613` | `cpu:4` | 4 | 0 | `0` fits, `0` requests, `$0.00` USD, all 7 private files + preregistration JSON written |

## Pinned Hashes (sha256)

- **Private `output/moves/mv74-r313/sections_compat.jsonl`:** `0c67a45097b365d3a40f81c76acd2fcd9891e4c1c3c41ab99b3b410b78390e3d`
- **Private `output/moves/mv74-r313/report_compat.json`:** `b2e730f67a3dd305d4dc35da7473641fb305d96fe4d6f99a4b0b2bfbc583c9ff`
- **Private `output/moves/mv74-r313/table_compat.jsonl`:** `711d6662a7e56c761156c984800ee7cfd1be4886242412b8277e87042937a298`
- **Private `output/moves/mv74-r313/slice_map.json`:** `ae87c46a710aeb8ab1e08b03f5e6dcdae3902706df591a70ba189a98ef0c7eed`
- **Private `output/moves/mv74-r313/config.json`:** `22762cb25dd869bcd104a1c4c5783b7a4cea49871eba9406ae50ec237a7918e1`
- **Private `output/moves/mv74-r313/plan.json`:** `9d2d75267b2a47f35dbd8473a9c789692de36727a0532fd1080e15d64bad112d`
- **Private `output/moves/mv74-r313/freeze.json`:** `a8c2462d1ccd5090170297cfc1bfbcab07d0c3d19fd345cdea7df770a11a3cdb`
- **Plan `token_ids_sha256`:** `894c24152457ab5686b3106ca357a89cea3f2c52ff883d90804228fa0bbfd72d`
- **Plan `targets_sha256`:** `7a6aa70b3e4d1249e76c7d66fa1bc7d5387f89f8d73861a8dea36f7a011f1630`
- **Tracked `experiments/preregistration/d112_pooled_scaling_rehearsal.json`:** `37f5b2dd7c0c620a30344f6ff209efdb3035b35225599b61677e7d6b7fe1f6d3`
- **Module `experiments/d112_pooled_scaling_rehearsal.py`:** `033a8c1e56844a36235d1af5de6988990bfe9aa3411538345e52729463205224`

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. GPU fits across folds 0..4 (30 base fits; up to 50 with replacements)
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:4 -e 180m -n "embed-write MV-74 fit folds 0 1 2 3 4" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi fit \
  --out /work/embed-write/output/moves/mv74-r313 --folds 0 1 2 3 4

# 2. Held-out predictions across all 5 folds
/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:4 -e 20m -n "embed-write MV-74 predict" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_multi predict \
  --out /work/embed-write/output/moves/mv74-r313

# 3. Read pooled held-out kappas, CIs, interference D, and train-floor checks
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-74 read" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.move_tagger_multi read \
  --out /work/embed-write/output/moves/mv74-r313

# 4. Paired document-level bootstrap subset comparisons (MV-74 vs MV-69 on MV-67; MV-74 vs MV-68 on MV-64)
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-74 compare subsets" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_pooled_scaling_rehearsal compare \
  --out /work/embed-write/output/moves/mv74-r313 \
  --mv69-dir /work/embed-write/output/moves/mv69-r313 \
  --mv68-dir /work/embed-write/output/moves/mv68-r313 \
  --write /work/embed-write/output/moves/mv74-r313/subset_compare.json

# 5. Export fold-0 shared serving bundle (MV-60)
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-74 serve export" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.move_tagger_serve export \
  --run-dir /work/embed-write/output/moves/mv74-r313 --arm shared --fold 0 \
  --out /work/embed-write/output/moves/mv74-r313/bundle-fold0

# 6. Live scoring & parity check against fold-0 held-out predictions
/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:4 -e 10m -n "embed-write MV-74 serve score" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.move_tagger_serve score \
  --bundle /work/embed-write/output/moves/mv74-r313/bundle-fold0 \
  --sections /work/embed-write/output/moves/mv74-r313/sections_compat.jsonl \
  --out /work/embed-write/output/moves/mv74-r313/serve-preds-fold0.jsonl --device cuda
```
