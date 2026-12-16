# MV-75 · D-112 `3x` pooled-data scaling (`MV-64` + `MV-67` + `MV-73` rolled-up) multi-head `ModernBERT-base` rehearsal: step 2 execution results

> **Disclaimer (D-110, D-112, D-034, D-023):** This is a strictly **LLM-built / provisional rehearsal** pooling D-023-audited **MV-67** (`1,212` sentences across `14` non-MV-33 discovery documents), **MV-64** (`1,220` sentences across `24` non-MV-33 discovery documents), and **MV-73 rolled-up** (`1,201` sentences across `13` non-MV-33 discovery documents; labels of two local language models, `c0.qwen3.8-27b-hq` and `c2.gemma-26b`, with zero pairwise sentence-key overlap across `3,633` main eval sentences). It carries **zero expert or operator judgment**, is **NOT** MV-46's final operator-edited scheme, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Cloud spend: **`$0.00` USD** (`0` LLM requests; 100% local RTX 3090 PyTorch + local CPU; zero llama-swap models loaded; PyTorch releases GPU VRAM automatically on process exit). Awaiting D-023 clean-room audit on this PR.

- **Row & lane:** MV-75 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A427` (2026-12-15/16), following MV-75 Step 1 (`PR #1502`, merge `2f0238da`, strong-model D-034 review `ready` `issuecomment-7751221651`).
- **Controlled `1x -> 2x -> 3x` data-scaling design:** Holds MV-69 (`1x`: `1,212` sents) and MV-74 (`2x`: `2,432` sents) balanced-loss multi-head `ModernBERT-base` recipe constant (`10` active heads, `skip_marks = []`, `loss_weights` `role = 1.0` and each of `9` marks `= 1/9`, total sum `2.0`, `arms = ['shared', 'only:role']`, `lr = 1e-4`, `24` epochs, `warmup_share = 0.1`, `stall.epoch_share = 0.5` -> `judge_ep = 12`, `threshold = 0.95`, `max_replacements = 2`, base seeds `75001..75003`, replacement seeds `75004..75005`, subset bootstrap seeds `75100` / `75200` / `75300`), while scaling the pooled training set to **`3x` (`3,633` main eval sentences, `160` unique sections, `182` tokenized units, `~2,906` training sentences per fold)** with **`24/24` MV-74 folds & `14/14` MV-67 folds preserved verbatim** (`26` MV-64 `refute_or_reject` roles masked while all `9` shared marks are kept; `0` None roles in MV-73 rolled-up).
- **Headline outcome (`results.json['complete'] = true`):**
  - Both parallel dual-3090 GPU fit jobs (`folds 0 1 2` and `folds 3 4`) exited `0`, fitting **`30` base models (`0` replacements, `0` stalls across all `5` folds, both arms, and all `10` heads; `0` non-finite models; `0` short cells; `train_floor.ok = true` with minimum final training agreement `1.0000` across all `30` models and all active heads)**.
  - **Pooled `24`-doc / `3,633`-sent held-out kappas (`shared`):** **`8/10` active heads clear the `0.60` point bar and `7/10` clear the `0.60` lower-95%-CI bar!**
    - **`role` (`shared`):** **`0.6440`** (`[0.6093, 0.6717]`, `2,408` agreed sents / `24` docs) — clears **both** the `0.60` point bar and `0.60` CI bar!
    - **`role` (`only:role`):** **`0.6388`** (`[0.5974, 0.6700]`) — slight positive transfer **`D = +0.0051`** (`[-0.0131, +0.0227]`, `margin = 0.02`, **`costs_more_than_margin = false`**).
    - **Marks (`shared`):** `quantified = 0.8849` (`[0.8402, 0.9151]`), `hedged = 0.8151` (`[0.7606, 0.8656]`), `causal_or_explanatory = 0.7589` (`[0.7079, 0.8077]`), `evaluative = 0.7426` (`[0.6880, 0.7883]`), `cites_source = 0.7347` (`[0.6086, 0.8312]`), `comparative_or_contrastive = 0.7100` (`[0.6424, 0.7609]`), `signposting_or_metadiscourse = 0.6936` (`[0.5897, 0.8010]`, meets point bar), `scope_or_limitation = 0.1639` (`[0.0876, 0.2587]`, lifted above zero across `152` agreed positives), `boosted = 0.0000` (`35` agreed positives).
  - **Clean monotonic `1x -> 2x -> 3x` scaling curve (paired document-level bootstrap on identical folds):**
    - On the **`14`-doc MV-67 slice** (`14/14` verbatim folds, `seed = 75100`): `shared__role` climbs `0.5350` (`1x` MV-69) -> `0.6136` (`2x` MV-74) -> **`0.6296`** (`3x` MV-75: **`+0.0946`** `[+0.0462, +0.1404]` vs. `1x`, `+0.0160` `[-0.0142, +0.0432]` vs. `2x`); `only:role__role` climbs `0.5378 -> 0.6238 -> 0.6395` (`+0.1017` vs. `1x`, `+0.0156` vs. `2x`). All `7` non-rare marks climb monotonically `1x -> 2x -> 3x`, with statistically significant `2x -> 3x` gains on `hedged` (`+0.0570`), `quantified` (`+0.0480`), `evaluative` (`+0.0504`), and `signposting_or_metadiscourse` (`+0.0826`).
    - On the **`24`-doc MV-64 slice** (`24/24` verbatim folds vs. MV-74, `seed = 75200`): `shared__role` climbs `0.5338` (`1x` MV-68) -> `0.6215` (`2x` MV-74) -> **`0.6492`** (`3x` MV-75: **`+0.1155`** `[+0.0852, +0.1473]` vs. `1x`, `+0.0277` `[-0.0033, +0.0563]` vs. `2x`). All `7` non-rare marks climb monotonically `1x -> 2x -> 3x`, with statistically significant `2x -> 3x` gains on `quantified` (`+0.0406`), `evaluative` (`+0.0749`), and `comparative_or_contrastive` (`+0.1426`).
    - On the **standalone `13`-doc MV-73 slice** (`1,201` sents, `seed = 75300`): `shared__role = 0.6482` (`[0.5801, 0.7025]`), `only:role__role = 0.6310` (`[0.5567, 0.6895]`), and all `7` non-rare marks score between `0.6640` and `0.9140`.
  - **`move_tagger_serve` fold-0 live parity:** `export --arm shared --fold 0` exited `0` (`bundle_sha256: 0974ead7930cbb8e54af1f17f6f99eed6f9d984bbe07dd2f8d9aa91a0cfa0f36`, `3` checkpoints `75001, 75002, 75003` across all `10` heads), and `score --device cuda` on `NVIDIA GeForce RTX 3090` achieved **bit-for-bit exact parity (`max_abs_diff = 0.000e+00`, `669/669` fold-0 held-out eval sentences and `827/827` all fold-0 document sentences, `100%` label parity across all `10` heads)** in `49.5334 s`.

## Step 1 Freeze & Premise Verification

Verified read-only before launching any GPU fit and re-verified byte-for-byte unchanged after all Step 2 steps completed:

- `experiments/preregistration/d112_pooled_3x_rehearsal.json` sha256: `6042715c17804808ccd437bc2ef7055b85396f514e3a3d92780754b9b424ab2a`
- `experiments/d112_pooled_3x_rehearsal.py` sha256: `a2283126b847c441730ef4431d9c924db1042f211dd9fa78199e5571ecff8140`
- `/work/embed-write/output/moves/mv75-r313/sections_compat.jsonl` sha256: `770c8809361dec0b38c2f75be9e865bdf015732dd706fb6576ca6a790c745935`
- `/work/embed-write/output/moves/mv75-r313/report_compat.json` sha256: `fcef39ce0215c55d4ca6c606c24fcf1d663011d16ebf36fec06db34d924109a6`
- `/work/embed-write/output/moves/mv75-r313/table_compat.jsonl` sha256: `3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512`
- `/work/embed-write/output/moves/mv75-r313/slice_map.json` sha256: `d08c121d8356074bcd91d396548417d8e52ff30152c21f8c8871e7b7161f5cba`
- `/work/embed-write/output/moves/mv75-r313/config.json` sha256: `c4ed05411aa6fa01d923182192d49e5a69f23123471bd09b5b7201bf26f14f0a`
- `/work/embed-write/output/moves/mv75-r313/plan.json` sha256: `f8c6f57fe775ba88eef11a66144e85d78c39c1ac0f8e09775bcd1e4c58966d4e`
- `/work/embed-write/output/moves/mv75-r313/freeze.json` sha256: `55d8d177b4744e6f7de09a7cacedb67142b2c57c6b674531a8731758fec1a7e9`
- Strictly those `7` private freeze files existed in `/work/embed-write/output/moves/mv75-r313/` (`0` prior checkpoints/predictions).
- Neither `experiments/move_tagger_multi.py`, `experiments/move_tagger_serve.py`, `experiments/d112_pooled_3x_rehearsal.py`, `experiments/preregistration/d112_pooled_3x_rehearsal.json`, any test, any Step 1 freeze file, any other `output/moves/` folder, nor `docs/todo*.md` was modified.

## Compute Leases & Execution Summary (D-069, D-081, D-102)

All heavy commands ran under `gq` leases with `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, and `MKL_NUM_THREADS` capped to match `cpu:N` (and `PYTHONDONTWRITEBYTECODE=1`). Zero llama-swap models were loaded (`$0.00` USD cloud spend, `0` LLM requests).

| Step | Lease ID | Claim | Thread cap | Active / total wall time | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Parallel GPU fit (folds `0 1 2`) | `30b86906de` | `gpu.3090:6GB` + `cpu:2` (GPU 0) | 2 | `1h41m20s` | 0 | `complete: true`, `18` models checked (`18` base, `0` replacements); revised honestly at 30m & 65m |
| Parallel GPU fit (folds `3 4`) | `1922deb85e` | `gpu.3090:6GB` + `cpu:2` (GPU 1) | 2 | `1h04m14s` | 0 | `complete: true`, `12` models checked (`12` base, `0` replacements); revised honestly at 30m |
| Held-out `predict` | `0bf05379b1` | `gpu.3090:6GB` + `cpu:2` (GPU 0) | 2 | `58s` (`42.364 s` inference) | 0 | `complete: true`, `short: []`, `nonfinite: []`, `predictions.npz` written |
| Held-out `read` | `1efab89b5f` | `cpu:4` | 4 | `26s` | 0 | `complete: true`, `train_floor.ok: true`, all `10` heads scored |
| Paired subset `compare` (`mv69`/`mv68`/`mv73`/`mv74`) | `26e0133b17` | `cpu:4` | 4 | `41s` | 0 | All `5` comparisons written to `subset_compare.json` (`1x -> 2x -> 3x` complete) |
| `move_tagger_serve export` (`shared`, fold `0`) | `9054aa2e14` | `cpu:2` | 2 | `30s` | 0 | `bundle_sha256` written, `n_models = 3` (`75001..75003`) across `10` heads |
| `move_tagger_serve score` (fold `0`, `cuda`, RTX 3090) | `35862d95d6` | `gpu.3090:6GB` + `cpu:2` (GPU 1) | 2 | `~1m` active (`2h01m59s` incl. queue) | 0 | `160` sections, `4,724` sents, `182` chunks, `49.5334 s` scoring, exact `0.000e+00` parity |

- **Combined GPU training time (`seconds` summed across `30` model logs):** `9,884.3 s` (`164.7 min`; `shared`: `5,520.2 s` / `92.0 min`, `only:role`: `4,364.1 s` / `72.7 min`).
- **Peak PyTorch VRAM across all `30` fits:** `3,296.60 MB` (`bfloat16 autocast` on 24 GB `NVIDIA GeForce RTX 3090`; `gq` peak GPU memory `4.1 / 6 GB`).
- **Cross-card diagnostic note:** While `35862d95d6` was queued behind `r313-a435`'s exclusive RTX 3090 leases, an exploratory check on idle GPU 4 (`NVIDIA RTX A2000 12GB`, lease `554c203fc0`, `44s`) confirmed `bfloat16` cross-card drift (`max_abs_diff = 1.642e-02`, `668/669` on `causal_or_explanatory`); waiting for the packet-specified RTX 3090 lease `35862d95d6` restored bit-for-bit exact `0.000e+00` (`669/669`, `827/827`) parity and overwrote `serve-preds-fold0.jsonl`.

## Fit, Replacement, and Stall Counts per Arm and Fold

Base seeds: `75001, 75002, 75003`; replacement seeds: `75004, 75005` (`max_replacements = 2`, `stall[h].epoch_share = 0.5` -> `judge_ep = 12` of `24`, `threshold = 0.95` of per-fold `class_share_loss`).

| Arm | Fold | Base fits | Replacement fits | Total fits | Fit wall time (s) | Epoch-12 stalled seed/head instances |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `shared` | 0 | 3 | 0 | 3 | 1,564.1 | None (`0`) |
| `shared` | 1 | 3 | 0 | 3 | 914.8 | None (`0`) |
| `shared` | 2 | 3 | 0 | 3 | 897.4 | None (`0`) |
| `shared` | 3 | 3 | 0 | 3 | 1,169.4 | None (`0`) |
| `shared` | 4 | 3 | 0 | 3 | 974.4 | None (`0`) |
| **`shared` total** | **0–4** | **15** | **0** | **15** | **5,520.2** | `5/5` folds reached `3/3` non-stalled finite seeds on all `10` heads (`0` stalls) |
| `only:role` | 0 | 3 | 0 | 3 | 1,121.7 | None (`0`) |
| `only:role` | 1 | 3 | 0 | 3 | 775.3 | None (`0`) |
| `only:role` | 2 | 3 | 0 | 3 | 777.7 | None (`0`) |
| `only:role` | 3 | 3 | 0 | 3 | 872.1 | None (`0`) |
| `only:role` | 4 | 3 | 0 | 3 | 817.2 | None (`0`) |
| **`only:role` total** | **0–4** | **15** | **0** | **15** | **4,364.1** | `5/5` folds reached `3/3` non-stalled finite seeds (`0` stalls) |
| **Combined** | **0–4** | **30** | **0** | **30** | **9,884.3** | `0` stalls; `0` replacements; `0` non-finite models; `0` short cells |

- **`results.json['stalled']`:** `0` across all `10` heads on `shared` and `0` on `only:role`.
- **`results.json['train_floor']`:** `bar = 0.60`, **`ok = true`**, `failures = []` (minimum final training agreement across all `30` models and all active heads was **`1.0000`**).

## Pooled `24`-Doc / `3,633`-Sent Held-Out Kappas, 95% CIs, and Interference `D` (All 10 Active Heads)

Basis: `24` non-MV-33 discovery documents (`7` corpus areas, `160` unique sections, `182` tokenized units, `5` document-level folds verbatim from MV-74), LLM-built pooled agreed labels (`MV-67` + `MV-64` + `MV-73` rolled-up, `26` MV-64 `refute_or_reject` roles masked), `2,000` document-cluster bootstrap draws, `role_other_is_miss = false`, `bar = 0.60`, `margin = 0.02`.

| Head | Eval sentences (docs) | MV-75 `shared` kappa (95% CI) | MV-75 `only:role` kappa (95% CI) | `D = shared - only:role` (95% CI) | Meets `0.60` bar / CI bar |
| --- | ---: | ---: | ---: | ---: | --- |
| `role` | 2,408 (24) | **`0.6440`** (`[0.6093, 0.6717]`) | **`0.6388`** (`[0.5974, 0.6700]`) | **`+0.0051`** (`[-0.0131, +0.0227]`) | **`true` / `true`** |
| `hedged` | 3,435 (24) | **`0.8151`** (`[0.7606, 0.8656]`) | n/a | n/a | **`true` / `true`** |
| `boosted` | 3,567 (24) | `0.0000` (`[0.0000, 0.0000]`) | n/a | n/a | `false` / `false` |
| `cites_source` | 3,366 (24) | **`0.7347`** (`[0.6086, 0.8312]`) | n/a | n/a | **`true` / `true`** |
| `quantified` | 3,431 (24) | **`0.8849`** (`[0.8402, 0.9151]`) | n/a | n/a | **`true` / `true`** |
| `evaluative` | 3,137 (24) | **`0.7426`** (`[0.6880, 0.7883]`) | n/a | n/a | **`true` / `true`** |
| `comparative_or_contrastive` | 3,420 (24) | **`0.7100`** (`[0.6424, 0.7609]`) | n/a | n/a | **`true` / `true`** |
| `scope_or_limitation` | 3,385 (24) | `0.1639` (`[0.0876, 0.2587]`) | n/a | n/a | `false` / `false` |
| `causal_or_explanatory` | 3,244 (24) | **`0.7589`** (`[0.7079, 0.8077]`) | n/a | n/a | **`true` / `true`** |
| `signposting_or_metadiscourse` | 3,472 (24) | **`0.6936`** (`[0.5897, 0.8010]`) | n/a | n/a | **`true` / `false`** |

- **Role interference diagnostics (`results.json['heads']['role']['interference']`):**
  - **`D = +0.0051`** (`[-0.0131, +0.0227]`), `margin = 0.02`, **`costs_more_than_margin = false`**.
  - Leave-one-seed-slot-out sensitivity:
    - `D_without_1`: **`+0.0255`** (`[+0.0098, +0.0444]`)
    - `D_without_2`: **`+0.0010`** (`[-0.0106, +0.0154]`)
    - `D_without_3`: **`+0.0452`** (`[+0.0281, +0.0637]`)

## Paired Subset Comparisons & `1x -> 2x -> 3x` Data-Scaling Curve (`subset_compare.json`)

All paired comparisons ran via `experiments.d112_pooled_3x_rehearsal compare` (lease `26e0133b17`, `2,000` paired document-cluster bootstrap draws) with fail-closed `plan_sha256` and `predictions_sha256` verification across `mv75-r313`, `mv74-r313`, `mv69-r313`, and `mv68-r313`.

### 1. Paired `mv67_subset_vs_mv69` (`1x -> 3x`) & `mv67_subset_vs_mv74` (`2x -> 3x`) — `14` Docs / `1,212` Sents, Identical `14/14` Folds (`seed = 75100`)

| Metric | Eval sents | `1x` MV-69 kappa (95% CI) | `2x` MV-74 kappa (95% CI) | `3x` MV-75 kappa (95% CI) | Delta `3x - 1x` (95% CI) | Delta `3x - 2x` (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `shared__role` | 826 | `0.5350` (`[0.4735, 0.5944]`) | `0.6136` (`[0.5480, 0.6687]`) | **`0.6296`** (`[0.5612, 0.6908]`) | **`+0.0946`** (`[+0.0462, +0.1404]`) | `+0.0160` (`[-0.0142, +0.0432]`) |
| `only:role__role` | 826 | `0.5378` (`[0.4799, 0.5940]`) | `0.6238` (`[0.5576, 0.6792]`) | **`0.6395`** (`[0.5655, 0.7008]`) | **`+0.1017`** (`[+0.0568, +0.1464]`) | `+0.0156` (`[-0.0067, +0.0396]`) |
| `shared__hedged` | 1,145 | `0.5678` (`[0.4860, 0.6451]`) | `0.7614` (`[0.6737, 0.8463]`) | **`0.8184`** (`[0.7587, 0.8803]`) | **`+0.2506`** (`[+0.1849, +0.3138]`) | **`+0.0570`** (`[+0.0034, +0.1116]`) |
| `shared__boosted` | 1,179 | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.0000` (`[+0.0000, +0.0000]`) | `+0.0000` (`[+0.0000, +0.0000]`) |
| `shared__cites_source` | 1,124 | `0.4196` (`[0.2931, 0.5551]`) | `0.6636` (`[0.4790, 0.8061]`) | **`0.6957`** (`[0.4920, 0.8415]`) | **`+0.2761`** (`[+0.1262, +0.3958]`) | `+0.0321` (`[-0.0501, +0.1109]`) |
| `shared__quantified` | 1,146 | `0.7758` (`[0.6603, 0.8585]`) | `0.8459` (`[0.7730, 0.9093]`) | **`0.8938`** (`[0.8596, 0.9249]`) | **`+0.1181`** (`[+0.0558, +0.2078]`) | **`+0.0480`** (`[+0.0093, +0.0934]`) |
| `shared__evaluative` | 1,047 | `0.5552` (`[0.4797, 0.6279]`) | `0.7068` (`[0.6257, 0.7634]`) | **`0.7572`** (`[0.6745, 0.8225]`) | **`+0.2020`** (`[+0.0904, +0.2906]`) | **`+0.0504`** (`[+0.0100, +0.0861]`) |
| `shared__comparative_or_contrastive` | 1,150 | `0.5047` (`[0.3641, 0.6194]`) | `0.6236` (`[0.4490, 0.7558]`) | **`0.7100`** (`[0.5793, 0.8287]`) | **`+0.2053`** (`[+0.0646, +0.3470]`) | `+0.0864` (`[-0.0521, +0.2409]`) |
| `shared__scope_or_limitation` | 1,170 | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `-0.0095` (`[-0.0144, -0.0032]`) | `-0.0095` (`[-0.0144, -0.0032]`) | `-0.0095` (`[-0.0144, -0.0032]`) |
| `shared__causal_or_explanatory` | 1,085 | `0.6448` (`[0.5427, 0.7293]`) | `0.6979` (`[0.6082, 0.7756]`) | **`0.7460`** (`[0.6697, 0.8128]`) | **`+0.1013`** (`[+0.0379, +0.1749]`) | `+0.0481` (`[-0.0121, +0.1122]`) |
| `shared__signposting_or_metadiscourse` | 1,167 | `0.4048` (`[0.2852, 0.5306]`) | `0.5365` (`[0.3792, 0.6952]`) | **`0.6192`** (`[0.4505, 0.7743]`) | **`+0.2144`** (`[+0.1068, +0.3194]`) | **`+0.0826`** (`[+0.0083, +0.1890]`) |

### 2. Paired `mv64_subset_vs_mv68` (`1x -> 3x`) & `mv64_subset_vs_mv74` (`2x -> 3x`) — `24` Docs / `1,220` Sents (`seed = 75200`; `26` `refute_or_reject` Excluded from Role Intersection; `24/24` Identical Folds vs. MV-74, `folds_identical = false` vs. MV-68)

| Metric | Eval sents | `1x` MV-68 kappa (95% CI) | `2x` MV-74 kappa (95% CI) | `3x` MV-75 kappa (95% CI) | Delta `3x - 1x` (95% CI) | Delta `3x - 2x` (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `shared__role` | 756 | `0.5338` (`[0.4893, 0.5814]`) | `0.6215` (`[0.5713, 0.6740]`) | **`0.6492`** (`[0.5923, 0.7062]`) | **`+0.1155`** (`[+0.0852, +0.1473]`) | `+0.0277` (`[-0.0033, +0.0563]`) |
| `only:role__role` | 756 | `0.5018` (`[0.4384, 0.5633]`) | `0.6404` (`[0.5937, 0.6920]`) | **`0.6410`** (`[0.5936, 0.6924]`) | **`+0.1392`** (`[+0.0989, +0.1806]`) | `+0.0005` (`[-0.0200, +0.0216]`) |
| `shared__hedged` | 1,152 | `0.4158` (`[0.2945, 0.5499]`) | `0.7749` (`[0.6963, 0.8405]`) | **`0.8143`** (`[0.7247, 0.8916]`) | **`+0.3985`** (`[+0.2835, +0.5068]`) | `+0.0394` (`[-0.0126, +0.0962]`) |
| `shared__boosted` | 1,191 | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `0.0000` (`[0.0000, 0.0000]`) | `+0.0000` (`[+0.0000, +0.0000]`) | `+0.0000` (`[+0.0000, +0.0000]`) |
| `shared__cites_source` | 1,130 | `0.4579` (`[0.3244, 0.5941]`) | `0.6834` (`[0.5752, 0.7820]`) | **`0.7189`** (`[0.6072, 0.8169]`) | **`+0.2610`** (`[+0.1366, +0.3665]`) | `+0.0355` (`[-0.0348, +0.1108]`) |
| `shared__quantified` | 1,131 | `0.7218` (`[0.6073, 0.8197]`) | `0.8028` (`[0.7213, 0.8780]`) | **`0.8434`** (`[0.7741, 0.9029]`) | **`+0.1216`** (`[+0.0583, +0.1942]`) | **`+0.0406`** (`[+0.0122, +0.0714]`) |
| `shared__evaluative` | 1,052 | `0.5696` (`[0.4937, 0.6440]`) | `0.6940` (`[0.6440, 0.7473]`) | **`0.7689`** (`[0.7089, 0.8260]`) | **`+0.1993`** (`[+0.1330, +0.2629]`) | **`+0.0749`** (`[+0.0263, +0.1197]`) |
| `shared__comparative_or_contrastive` | 1,148 | `0.3543` (`[0.1653, 0.5353]`) | `0.5509` (`[0.3993, 0.6942]`) | **`0.6935`** (`[0.5836, 0.7939]`) | **`+0.3392`** (`[+0.2088, +0.4772]`) | **`+0.1426`** (`[+0.0643, +0.2361]`) |
| `shared__scope_or_limitation` | 1,155 | `0.0946` (`[0.0000, 0.2174]`) | `0.1341` (`[0.0000, 0.3087]`) | `0.1879` (`[0.0574, 0.3105]`) | `+0.0934` (`[-0.0840, +0.2588]`) | `+0.0538` (`[-0.1793, +0.2542]`) |
| `shared__causal_or_explanatory` | 1,083 | `0.5298` (`[0.4419, 0.6090]`) | `0.7363` (`[0.6590, 0.7958]`) | **`0.7591`** (`[0.6923, 0.8156]`) | **`+0.2293`** (`[+0.1795, +0.2898]`) | `+0.0228` (`[-0.0231, +0.0697]`) |
| `shared__signposting_or_metadiscourse` | 1,148 | `0.4776` (`[0.3218, 0.5998]`) | `0.6983` (`[0.5867, 0.7899]`) | **`0.7853`** (`[0.6904, 0.8767]`) | **`+0.3078`** (`[+0.1920, +0.4454]`) | `+0.0870` (`[-0.0080, +0.2093]`) |

### 3. Standalone `mv73_subset` — `13` Docs / `1,201` Sents (`seed = 75300`)

| Metric | Eval sents | MV-75 held-out kappa (95% CI) |
| --- | ---: | ---: |
| `shared__role` | 826 | **`0.6482`** (`[0.5801, 0.7025]`) |
| `only:role__role` | 826 | **`0.6310`** (`[0.5567, 0.6895]`) |
| `shared__hedged` | 1,138 | **`0.8122`** (`[0.7044, 0.8935]`) |
| `shared__boosted` | 1,197 | `0.0000` (`[0.0000, 0.0000]`) |
| `shared__cites_source` | 1,112 | **`0.7976`** (`[0.6570, 0.8975]`) |
| `shared__quantified` | 1,154 | **`0.9140`** (`[0.8573, 0.9543]`) |
| `shared__evaluative` | 1,038 | **`0.6935`** (`[0.6148, 0.7494]`) |
| `shared__comparative_or_contrastive` | 1,122 | **`0.7348`** (`[0.6100, 0.8329]`) |
| `shared__scope_or_limitation` | 1,060 | `0.1820` (`[0.0807, 0.3391]`) |
| `shared__causal_or_explanatory` | 1,076 | **`0.7722`** (`[0.7025, 0.8332]`) |
| `shared__signposting_or_metadiscourse` | 1,157 | **`0.6640`** (`[0.5071, 0.8229]`) |

## `move_tagger_serve` Export & Fold-0 Live Scoring Parity (MV-60)

- **`export` (`--arm shared --fold 0`, lease `9054aa2e14`):** exited `0` in `30s`.
  - `bundle_sha256`: `0974ead7930cbb8e54af1f17f6f99eed6f9d984bbe07dd2f8d9aa91a0cfa0f36`
  - `n_models`: `3` unique checkpoints (`75001, 75002, 75003`) routed uniformly across all `10` active heads (`0` fold-0 stalls).
- **`score` (`--device cuda`, lease `35862d95d6`):** exited `0` (`49.5334 s` live scoring wall time across `160` sections / `4,724` sentences / `182` chunks / `3` models on `NVIDIA GeForce RTX 3090`, `bfloat16 autocast`).
- **Live scoring parity against `predictions.npz` (`shared` arm, mean of 3 selected seeds per head):**
  - Fold-0 held-out eval sentences (`table_compat.jsonl`, `fold == 0` and `counts == true`): **`669 / 669` matched**, **`max_abs_diff = 0.000e+00`** across all `10` heads, **`669 / 669` (`100%`) label parity** on `role` and all `9` binary marks.
  - All sentences in fold-0 documents: **`827 / 827` matched**, **`max_abs_diff = 0.000e+00`** across all `10` heads, **`827 / 827` (`100%`) label parity** on `role` and all `9` binary marks.

## Private Artifact Hashes (sha256, Gitignored)

### Step 1 Freeze Artifacts (Unchanged)

- `/work/embed-write/output/moves/mv75-r313/sections_compat.jsonl`: `770c8809361dec0b38c2f75be9e865bdf015732dd706fb6576ca6a790c745935`
- `/work/embed-write/output/moves/mv75-r313/report_compat.json`: `fcef39ce0215c55d4ca6c606c24fcf1d663011d16ebf36fec06db34d924109a6`
- `/work/embed-write/output/moves/mv75-r313/table_compat.jsonl`: `3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512`
- `/work/embed-write/output/moves/mv75-r313/slice_map.json`: `d08c121d8356074bcd91d396548417d8e52ff30152c21f8c8871e7b7161f5cba`
- `/work/embed-write/output/moves/mv75-r313/config.json`: `c4ed05411aa6fa01d923182192d49e5a69f23123471bd09b5b7201bf26f14f0a`
- `/work/embed-write/output/moves/mv75-r313/plan.json`: `f8c6f57fe775ba88eef11a66144e85d78c39c1ac0f8e09775bcd1e4c58966d4e`
- `/work/embed-write/output/moves/mv75-r313/freeze.json`: `55d8d177b4744e6f7de09a7cacedb67142b2c57c6b674531a8731758fec1a7e9`

### Step 2 Execution Artifacts

- `/work/embed-write/output/moves/mv75-r313/results.json`: `9afefbeb4f1dee22d9eea4805d7b2553a56a9877aad5afd3a8966bf0e93a6edc` (`5,938` bytes)
- `/work/embed-write/output/moves/mv75-r313/predictions.json`: `5fd381c77aa179e8ba0f422d1b13e47bcf3b8f9058412521ab5b41dfd25d346f` (`31,079` bytes)
- `/work/embed-write/output/moves/mv75-r313/predictions.npz`: `f04f4ce56100b52eea72f876616c4663075f654040006c1d3c04a2b658b8d034` (`4,084,586` bytes)
- `/work/embed-write/output/moves/mv75-r313/subset_compare.json`: `8095e232f3c041c3b70051a40ad51cb8c5065f210ed2a6c6cce7eb054dec585e` (`38,710` bytes)
- `/work/embed-write/output/moves/mv75-r313/bundle-fold0/bundle.json`: `532d86776ad6b7e1758e2159e3dc277e0d44d088c4275e6ba8b784930b77f7a2` (`3,320` bytes; `bundle_sha256`: `0974ead7930cbb8e54af1f17f6f99eed6f9d984bbe07dd2f8d9aa91a0cfa0f36`)
- `/work/embed-write/output/moves/mv75-r313/serve-preds-fold0.jsonl`: `e5caf885a6071eb06d3374aa49fec643c66fd6d10bc764ac849f4f155bc06b95` (`6,248,020` bytes)

## Residuals & Scope Boundaries

1. **LLM-built provisional rehearsal only (D-110, D-112):** All targets are local-LLM agreed labels (`MV-64` + `MV-67` + `MV-73` rolled-up), with zero expert or operator judgment. These numbers decide nothing for MV-33, MV-43, MV-44, or MV-46.
2. **Rare-mark sparsity (`boosted`, `scope_or_limitation`):** Even at `3x` (`3,633` sentences), `boosted` has only `35` agreed positives (`[3, 9, 13, 4, 6]` by fold) and remains at `0.0000`. `scope_or_limitation` (`152` agreed positives) lifts to `0.1639` pooled (`0.1879` on MV-64, `0.1820` on MV-73, `-0.0095` on the ultra-sparse `11`-positive MV-67 subset), still well below `0.60` under `1/9` per-mark weight.
3. **Unwired by design:** No product code was touched or wired; `experiments/move_tagger_multi.py` and `experiments/move_tagger_serve.py` remain CLI-only until MV-46 and G-01/G-04 pass.
4. **Independent D-023 audit pending:** This PR awaits clean-room audit before reconciliation.
