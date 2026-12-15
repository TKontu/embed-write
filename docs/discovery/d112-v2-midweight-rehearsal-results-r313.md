# MV-70 · D-112 v2 midweight (`1/3` per mark) multi-head `ModernBERT-base` rehearsal: step 2 execution results

> **Disclaimer (D-110, D-112, D-034, D-023):** This is a strictly **LLM-built / provisional rehearsal** on MV-64's D-023-audited `table.jsonl` (labels of two local language models, `c0.gemma-26b` and `c2.qwen3.8-27b-hq`, over `1,220` non-MV-33 discovery sentences across `24` documents and `7` corpus areas). It carries **zero expert or operator judgment**, is **NOT** MV-46's final operator-edited scheme, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Cloud spend: **`$0.00` USD** (100% local RTX 3090 PyTorch + local CPU; zero llama-swap models loaded; PyTorch releases GPU VRAM automatically on process exit). Awaiting D-023 clean-room audit on this PR.

- **Row & lane:** MV-70 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A405` (2026-12-15), following MV-70 Step 1 (`PR #1481`, merge `399ba26`, strong-model D-034 review `ready` `issuecomment-7740002273`).
- **Controlled geometric-midpoint bracket between MV-66 (`PR #1467`, `0c83343`) and MV-68 (`PR #1477`, `f4fe189`):** Identical dataset (`1,220` eval sentences across `24` docs / `7` areas / `61` sections / `77` tokenized units / `5` document-level folds `seed = 64004`), identical `10` active heads (`skip_marks = []`), identical optimizer/schedule (`lr = 1e-4`, `24` epochs, `stall.epoch_share = 0.5` -> `judge_ep = 12`), setting `loss_weights` to the geometric midpoint between MV-66 (`1.0`/mark) and MV-68 (`1/9`/mark): `role = 1.0` (`25%` of total loss weight), each of `9` D-112 v2 marks `= 1/3` (total mark weight `3.0`, `75%` of total loss weight; sum `4.0`), with fresh disjoint seeds (`70001..70005`, `bootstrap_seed = 70100`).
- **Headline outcome (`results.json['complete'] = true`):**
  - Both parallel dual-3090 GPU fit jobs (`folds 0 1 2` and `folds 3 4`) exited `0`, fitting **`30` models** (`15` `shared`, `15` `only:role`; `30` base seeds + **`0` replacement seeds**; `0` epoch-12 stalls across all `10` heads; `0` non-finite models; `0` short cells; `train_floor.ok = true` with minimum final training agreement **`0.9900`** across all `30` models and all active heads).
  - `move_tagger_multi predict` and `read` exited `0` with **`complete: true`**, `short: []`, `nonfinite: []`, and held-out kappas + 95% CIs across all **10 active heads** (`role` + `9` D-112 v2 marks).
  - **Midweight `1/3`/mark preserved MV-68's role gain with zero negative interference:** `role` `shared` reached **`0.5272`** (`[0.4751, 0.5802]`), matching MV-68's `0.5285` (`-0.0013`) and gaining **`+0.0719`** over MV-66's `0.4553`, against `only:role = 0.5300` (`[0.4771, 0.5824]`), yielding near-zero interference **`D = -0.0028`** (`[-0.0260, +0.0202]`, `margin = 0.02`, **`costs_more_than_margin = false`**), tightly centered on zero across all three leave-one-seed-slot-out checks (`-0.0011`, `-0.0031`, `+0.0063`).
  - **Midweight `1/3`/mark recovered the three major marks that dropped under MV-68's `1/9`/mark:** `hedged` rose **`+0.1031`** over MV-68 (`0.4158` -> **`0.5189`**, within `-0.0342` of MV-66's `0.5532`), `signposting_or_metadiscourse` rose **`+0.0999`** over MV-68 (`0.4776` -> **`0.5775`**, **`+0.0078`** above MV-66's `0.5696`), `quantified` rose **`+0.0338`** over MV-68 (`0.7218` -> **`0.7556`** `[0.6551, 0.8404]`, meeting both `0.60` bars, within `-0.0155` of MV-66's `0.7711`), and `causal_or_explanatory` reached **`0.5495`** (highest of all three points: `+0.0364` vs. MV-66, `+0.0197` vs. MV-68). Trade-offs: `cites_source` landed at `0.4036` (`-0.0518` vs. MV-66, `-0.0543` vs. MV-68), `comparative_or_contrastive` matched MV-66 at `0.2664` (`-0.0879` vs. MV-68), and sparse `scope_or_limitation` (`39` agreed positives) collapsed to `0.0000` (vs. `0.0873` MV-66 / `0.0946` MV-68), alongside `boosted` (`0.0000` across all three points).
  - `move_tagger_serve export --arm shared --fold 0` exited `0` (`bundle_sha256: c73d6ba2e0fd20f2556b1ff94d30a34de0cf695f7d9f764f046686ba1fe30463`, `3` unique checkpoints `70001, 70002, 70003` routed uniformly across all `10` heads), and `move_tagger_serve score` achieved **bit-for-bit exact parity (`max_abs_diff = 0.000e+00`, `257/257` fold-0 held-out eval sentences and `329/329` all fold-0 document sentences, `100%` label match across all `10` heads)** in `15.9125 s` on `NVIDIA GeForce RTX 3090` (`bfloat16 autocast`).

## Step 1 Freeze & Premise Verification

Verified read-only before launching any GPU fit and re-verified unchanged after execution:

- `experiments/preregistration/d112_v2_midweight_rehearsal.json` sha256: `09dd52fe20e74ec33dcfe816d122a3997c78e67ee62400fdc6d0b2d827950b05`
- `/work/embed-write/output/moves/mv70-r313/report_compat.json` sha256: `de381a1fcfc1707ec7979ffec58cf1e3c3a8389869362ae58f32b5c54c65219c`
- `/work/embed-write/output/moves/mv70-r313/table_compat.jsonl` sha256: `6744f6e3366fb2cfa1a4079a64b13dd13939ac7061ed18ba588efe437412d9c2`
- `/work/embed-write/output/moves/mv70-r313/config.json` sha256: `1eac143046bfc5292db5743bce71709d2f1a464fc1907293333f99fe08cb9c96`
- `/work/embed-write/output/moves/mv70-r313/plan.json` sha256: `a2b2c017f86498274974a28b0483ea487fa30f26e7e094165ac39c0cbf6449e6`
- `/work/embed-write/output/moves/mv70-r313/freeze.json` sha256: `29cd15ef12b0e13155122aeef16e0f9198ee3dee787eb95c2bf11a54aca8e1bf`
- Prior fits in `/work/embed-write/output/moves/mv70-r313/`: `0`.
- PR #1481 (`399ba26`) confirmed merged on `main`.
- Neither `experiments/move_tagger_multi.py`, `experiments/move_tagger_serve.py`, `experiments/d112_v2_midweight_rehearsal.py`, any Step 1 freeze file, any other `output/moves/` directory, nor `docs/todo*.md` was modified.

## Compute Leases & Execution Summary (D-069, D-081, D-102)

All heavy commands ran under `gq` leases with `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, and `MKL_NUM_THREADS` capped to match the claimed `cpu:N` (and `PYTHONDONTWRITEBYTECODE=1` on training/serving runs). Zero llama-swap models were loaded (`$0.00` USD cloud spend).

| Step | Lease ID | Claim | Thread cap | Execution wall time | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Parallel GPU fit (folds `0 1 2`) | `889180aafa` | `gpu.3090:1` + `cpu:2` (GPU 1) | 2 | `43m` | 0 | `complete: true`, `18` models checked (`18` base + `0` replacements) |
| Parallel GPU fit (folds `3 4`) | `4e97bee83c` | `gpu.3090:1` + `cpu:2` (GPU 0) | 2 | `27m` | 0 | `complete: true`, `12` models checked (`12` base + `0` replacements) |
| Held-out `predict` | `ddc73ff235` | `gpu.3090:6GB` + `cpu:2` (GPU 0) | 2 | `2m` (`33.889 s` inference) | 0 | `complete: true`, `short: []`, `nonfinite: []` |
| Held-out `read` | `0c17f098ed` | `cpu:2` | 2 | `<1m` | 0 | `complete: true`, `train_floor.ok: true`, all `10` heads scored |
| `move_tagger_serve export` (`shared`, fold `0`) | `6d95d8d006` | `cpu:2` | 2 | `41s` | 0 | `bundle_sha256` written, `n_models = 3` (`70001..70003`) across `10` heads |
| `move_tagger_serve score` (fold `0`, `cuda`) | `d9a61d214f` | `gpu.3090:6GB` + `cpu:2` (GPU 0) | 2 | `1m` (`15.9125 s` scoring) | 0 | `61` sections, `2,260` sentences, `77` chunks, exact `0.000e+00` parity |

- **Combined GPU training time (`seconds` summed across `30` model logs):** `4,063.6 s` (`67.7 min`; `shared`: `1,939.0 s` / `32.3 min`, `only:role`: `2,124.6 s` / `35.4 min`).
- **Peak PyTorch VRAM across all `30` fits:** `3,253.16 MB` (`bfloat16 autocast` on 24 GB `NVIDIA GeForce RTX 3090`; `gq` peak GPU memory `4.0 GB`).

## Fit, Replacement, and Stall Counts per Arm and Fold

Base seeds: `70001, 70002, 70003`; replacement seeds: `70004, 70005` (`max_replacements = 2`, `stall[h].epoch_share = 0.5` -> `judge_ep = 12` of `24`, `threshold = 0.95` of per-fold `class_share_loss`).

| Arm | Fold | Base fits | Replacement fits | Total fits | Fit wall time (s) | Epoch-12 stalled seed/head instances |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `shared` | 0 | 3 | 0 | 3 | 409.7 | None (`0`) |
| `shared` | 1 | 3 | 0 | 3 | 442.1 | None (`0`) |
| `shared` | 2 | 3 | 0 | 3 | 353.9 | None (`0`) |
| `shared` | 3 | 3 | 0 | 3 | 376.5 | None (`0`) |
| `shared` | 4 | 3 | 0 | 3 | 356.7 | None (`0`) |
| **`shared` total** | **0–4** | **15** | **0** | **15** | **1,939.0** | `5/5` folds reached `3/3` non-stalled finite seeds on all `10` heads |
| `only:role` | 0 | 3 | 0 | 3 | 392.2 | None (`0`) |
| `only:role` | 1 | 3 | 0 | 3 | 440.6 | None (`0`) |
| `only:role` | 2 | 3 | 0 | 3 | 464.8 | None (`0`) |
| `only:role` | 3 | 3 | 0 | 3 | 382.2 | None (`0`) |
| `only:role` | 4 | 3 | 0 | 3 | 444.9 | None (`0`) |
| **`only:role` total** | **0–4** | **15** | **0** | **15** | **2,124.6** | `5/5` folds reached `3/3` non-stalled finite seeds |
| **Combined** | **0–4** | **30** | **0** | **30** | **4,063.6** | `0` non-finite models; `0` short cells; `0` replacements |

- **`results.json['stalled']` counts by arm and head:**
  - `shared`: `0` on all `10` active heads (`role`, `hedged`, `boosted`, `cites_source`, `quantified`, `evaluative`, `comparative_or_contrastive`, `scope_or_limitation`, `causal_or_explanatory`, `signposting_or_metadiscourse`).
  - `only:role`: `role = 0`.
- **`results.json['train_floor']`:** `bar = 0.60`, **`ok = true`**, `failures = []` (minimum final training agreement across all `30` models and all active heads was **`0.9900`**, observed on `only:role` fold `0` seed `70003` head `role`).

## Held-Out Kappas, 95% CIs, and Interference `D` (MV-70, All 10 Active Heads)

Basis: `24` non-MV-33 discovery documents (`7` corpus areas, `5` document-level folds `seed = 64004`), LLM-built MV-64 agreed labels (`c0.gemma-26b` & `c2.qwen3.8-27b-hq`), `2,000` document-cluster bootstrap draws (`bootstrap_seed = 70100`), `role_other_is_miss = false`, `bar = 0.60`, `margin = 0.02`.

| Head | Eval sentences (docs) | MV-70 `shared` kappa (95% CI) | MV-70 `only:role` kappa (95% CI) | MV-70 `D = shared - only:role` (95% CI) | Meets `0.60` bar / CI bar |
| --- | ---: | ---: | ---: | ---: | --- |
| `role` | 762 (24) | **`0.5272`** (`[0.4751, 0.5802]`) | `0.5300` (`[0.4771, 0.5824]`) | **`-0.0028`** (`[-0.0260, +0.0202]`) | `false` / `false` |
| `hedged` | 1,152 (24) | `0.5189` (`[0.4023, 0.6365]`) | n/a | n/a | `false` / `false` |
| `boosted` | 1,191 (24) | `0.0000` (`[0.0000, 0.0000]`) | n/a | n/a | `false` / `false` |
| `cites_source` | 1,130 (24) | `0.4036` (`[0.2560, 0.5420]`) | n/a | n/a | `false` / `false` |
| `quantified` | 1,131 (24) | **`0.7556`** (`[0.6551, 0.8404]`) | n/a | n/a | **`true` / `true`** |
| `evaluative` | 1,052 (24) | `0.5576` (`[0.4826, 0.6391]`) | n/a | n/a | `false` / `false` |
| `comparative_or_contrastive` | 1,148 (24) | `0.2664` (`[0.1006, 0.4522]`) | n/a | n/a | `false` / `false` |
| `scope_or_limitation` | 1,155 (24) | `0.0000` (`[0.0000, 0.0000]`) | n/a | n/a | `false` / `false` |
| `causal_or_explanatory` | 1,083 (24) | `0.5495` (`[0.4701, 0.6201]`) | n/a | n/a | `false` / `false` |
| `signposting_or_metadiscourse` | 1,148 (24) | `0.5775` (`[0.4147, 0.6927]`) | n/a | n/a | `false` / `false` |

- **Role interference diagnostics (`results.json['heads']['role']['interference']`):**
  - `D = -0.0028` (`[-0.0260, +0.0202]`), `margin = 0.02`, **`costs_more_than_margin = false`**.
  - Leave-one-seed-slot-out sensitivity (all tightly near zero):
    - `D_without_1`: `-0.0011` (`[-0.0381, +0.0364]`)
    - `D_without_2`: `-0.0031` (`[-0.0366, +0.0266]`)
    - `D_without_3`: `+0.0063` (`[-0.0267, +0.0386]`)

## Three-Point Loss-Weight Bracket: MV-66 (`1.0`/mark) vs. MV-70 (`1/3`/mark) vs. MV-68 (`1/9`/mark)

All three runs share the exact same MV-64 5-fold population (`24` docs / `7` areas / `1,220` eval sentences, `seed = 64004`), `10` active heads (`skip_marks = []`), and training schedule (`lr = 1e-4`, `24` epochs, `judge_ep = 12`), differing only in `loss_weights` and disjoint seeds (`66001..66005`, `70001..70005`, `68001..68005`):

| Summary metric | MV-66 (`1.0`/mark; `10%` role / `90%` marks) | MV-70 (`1/3`/mark; `25%` role / `75%` marks) | MV-68 (`1/9`/mark; `50%` role / `50%` marks) |
| --- | ---: | ---: | ---: |
| Total models fit (`base + replacements`) | `35` (`30 + 5`) | **`30` (`30 + 0`)** | `31` (`30 + 1`) |
| `role` `shared` kappa (95% CI) | `0.4553` (`[0.4063, 0.5042]`) | **`0.5272`** (`[0.4751, 0.5802]`) | **`0.5285`** (`[0.4834, 0.5738]`) |
| `role` `only:role` kappa (95% CI) | `0.5050` (`[0.4533, 0.5580]`) | `0.5300` (`[0.4771, 0.5824]`) | `0.4970` (`[0.4353, 0.5561]`) |
| `role` `D = shared - only:role` (95% CI) | `-0.0498` (`[-0.0882, -0.0108]`) | **`-0.0028`** (`[-0.0260, +0.0202]`) | **`+0.0316`** (`[-0.0020, +0.0689]`) |

Per-head `shared` kappa comparison across all `10` active heads:

| Head | MV-66 (`1.0`/mark) | MV-70 (`1/3`/mark) | MV-68 (`1/9`/mark) | `MV-70 - MV-66` | `MV-70 - MV-68` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `role` | `0.4553` | **`0.5272`** | `0.5285` | **`+0.0719`** | `-0.0013` |
| `hedged` | `0.5532` | **`0.5189`** | `0.4158` | `-0.0342` | **`+0.1031`** |
| `boosted` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `cites_source` | `0.4554` | `0.4036` | `0.4579` | `-0.0518` | `-0.0543` |
| `quantified` | `0.7711` | **`0.7556`** | `0.7218` | `-0.0155` | **`+0.0338`** |
| `evaluative` | `0.5609` | `0.5576` | `0.5696` | `-0.0033` | `-0.0120` |
| `comparative_or_contrastive` | `0.2664` | `0.2664` | `0.3543` | `0.0000` | `-0.0879` |
| `scope_or_limitation` | `0.0873` | `0.0000` | `0.0946` | `-0.0873` | `-0.0946` |
| `causal_or_explanatory` | `0.5131` | **`0.5495`** | `0.5298` | **`+0.0364`** | **`+0.0197`** |
| `signposting_or_metadiscourse` | `0.5696` | **`0.5775`** | `0.4776` | **`+0.0078`** | **`+0.0999`** |

## `move_tagger_serve` Export & Fold-0 Live Scoring Parity (MV-60)

- **`export` (`--arm shared --fold 0`, lease `6d95d8d006`):** exited `0` in `41s`.
  - `bundle_sha256`: `c73d6ba2e0fd20f2556b1ff94d30a34de0cf695f7d9f764f046686ba1fe30463`
  - `n_models`: `3` unique checkpoints (`70001, 70002, 70003`) routed uniformly across all `10` active heads (zero fold-0 stalls).
- **`score` (`--device cuda`, lease `d9a61d214f`):** exited `0` in `1m` (`15.9125 s` live scoring wall time across `61` sections / `2,260` sentences / `77` chunks / `3` models on `NVIDIA GeForce RTX 3090`, `bfloat16 autocast`).
- **Live scoring parity against `predictions.npz` (`shared` arm, mean of 3 selected seeds per head):**
  - Fold-0 held-out eval sentences (`table_compat.jsonl`, `fold == 0` and `counts == true`): **`257 / 257` matched**, **`max_abs_diff = 0.000e+00`** across all `10` heads, **`257 / 257` (`100%`) label parity** on `role` and all `9` binary marks.
  - All sentences in fold-0 documents: **`329 / 329` matched**, **`max_abs_diff = 0.000e+00`** across all `10` heads, **`329 / 329` (`100%`) label parity** on `role` and all `9` binary marks.

## Private Artifact Hashes (sha256, Gitignored)

- `/work/embed-write/output/moves/mv70-r313/results.json`: `5f760a8969cf655c72cfbeea59e5e4b69f65a11444044844df5b3d04e5c8753a` (`5,912` bytes)
- `/work/embed-write/output/moves/mv70-r313/predictions.json`: `cc8febc6982285ec309cca5778e58a37db4847480c109b4b0459bbeb190ad244` (`31,079` bytes)
- `/work/embed-write/output/moves/mv70-r313/predictions.npz`: `29b26895c330f45258469d568ad2f440b915178fc5486c80a38978dc1cd5bde9` (`2,064,170` bytes)
- `/work/embed-write/output/moves/mv70-r313/bundle-fold0/bundle.json`: `d56f31d53c78219a12d8a094dc07b672c0b858faaa8b604211a1628c1b7e5954` (`3,344` bytes; `bundle_sha256`: `c73d6ba2e0fd20f2556b1ff94d30a34de0cf695f7d9f764f046686ba1fe30463`)
- `/work/embed-write/output/moves/mv70-r313/serve-preds-fold0.jsonl`: `1814ad50f04586545b512ad68e64c7f2eaafcd1ec39728601da524fb72805c11` (`3,079,823` bytes)

## Residuals & Scope Boundaries

1. **LLM-built provisional rehearsal only (D-110, D-112):** All targets are MV-64 local-LLM agreed labels (`c0.gemma-26b` & `c2.qwen3.8-27b-hq`), with zero expert or operator judgment. These numbers decide nothing for MV-33, MV-43, MV-44, or MV-46.
2. **Three-point bracket interpretation:** At `role = 1.0`, `1/3` per mark (`25%` role / `75%` marks), MV-70 matches MV-68's `role` `shared` kappa (`0.5272` vs. `0.5285`, `+0.0719` over MV-66) with zero epoch-12 stalls (`0` replacements vs. `5` in MV-66 and `1` in MV-68) and near-zero interference (`D = -0.0028`), while recovering `hedged` (`+0.1031`), `signposting_or_metadiscourse` (`+0.0999`), `quantified` (`+0.0338`), and `causal_or_explanatory` (`+0.0197`) relative to MV-68. However, `cites_source` (`0.4036`) and `comparative_or_contrastive` (`0.2664`) were lower than MV-68, and sparse `scope_or_limitation` dropped to `0.0000`. Final loss-weight selection belongs to MV-46 after operator sign-off.
3. **Low-support mark heads (`boosted`, `scope_or_limitation`):** `boosted` (`15` agreed positives across `1,191` sentences) and `scope_or_limitation` (`39` agreed positives across `1,155` sentences) both collapsed to `kappa = 0.0000` in MV-70. Both reflect sparse positive counts and lower MV-64 inter-reader agreement (`0.5079` and `0.5207`) rather than pipeline failure.
4. **Unwired by design:** No product code was touched or wired; `experiments/move_tagger_multi.py` and `experiments/move_tagger_serve.py` remain CLI-only until MV-46 and G-01/G-04 pass.
5. **Independent D-023 audit pending:** This PR awaits clean-room audit on `gemini-4-neon-high` before reconciliation.
