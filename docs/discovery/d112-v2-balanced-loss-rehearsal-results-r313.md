# MV-68 · D-112 v2 balanced-loss multi-head `ModernBERT-base` rehearsal: step 2 execution results

> **Disclaimer (D-110, D-112, D-034, D-023):** This is a strictly **LLM-built / provisional rehearsal** on MV-64's D-023-audited `table.jsonl` (labels of two local language models, `c0.gemma-26b` and `c2.qwen3.8-27b-hq`, over `1,220` non-MV-33 discovery sentences across `24` documents and `7` corpus areas). It carries **zero expert or operator judgment**, is **NOT** MV-46's final operator-edited scheme, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Cloud spend: **`$0.00` USD** (100% local RTX 3090 PyTorch + local CPU; zero llama-swap models loaded; PyTorch releases GPU VRAM automatically on process exit). Awaiting D-023 clean-room audit on this PR.

- **Row & lane:** MV-68 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A394` (2026-12-15), following MV-68 Step 1 (`PR #1471`, `4464058`, reconciled at `a9f8e26`, strong-model D-034 review `ready` `issuecomment-7736432150`).
- **Controlled delta vs. MV-66 (`PR #1467`, `0c83343`):** Identical dataset (`1,220` eval sentences across `24` docs / `7` areas / `61` sections / `77` tokenized units / `5` document-level folds `seed = 64004`), identical `10` active heads (`skip_marks = []`), identical optimizer/schedule (`lr = 1e-4`, `24` epochs, `stall.epoch_share = 0.5` -> `judge_ep = 12`), replacing equal unit `loss_weights = 1.0` per head (sum `10.0`) with balanced `loss_weights` (`role = 1.0`, each of `9` D-112 v2 marks `= 1/9`, total sum `2.0`, 50% role / 50% total mark weight) and fresh seeds (`68001..68005`, `bootstrap_seed = 68100`).
- **Headline outcome (`results.json['complete'] = true`):**
  - Both parallel dual-3090 GPU fit jobs (`folds 0 1 2` and `folds 3 4`) exited `0`, fitting **`31` models** (`16` `shared`, `15` `only:role`; `30` base seeds + `1` replacement seed; `0` non-finite models; `0` short cells; `train_floor.ok = true` with minimum final training agreement **`0.9896`** across all `31` models and all active heads).
  - Under the frozen `stall[h].epoch_share = 0.5` rule (`judge_ep = 12` of `24`, `threshold = 0.95` of per-fold `class_share_loss`, `max_replacements = 2`), every arm/fold/head cell reached `3/3` non-stalled finite seeds (down from `5` replacement fits / `35` models in MV-66 to `1` replacement fit / `31` models in MV-68).
  - `move_tagger_multi predict` and `read` exited `0` with **`complete: true`**, `short: []`, `nonfinite: []`, and held-out kappas + 95% CIs across all **10 active heads** (`role` + `9` D-112 v2 marks).
  - **Balanced loss reversed MV-66's negative role interference:** `role` held-out kappa moved from MV-66's `shared = 0.4553` vs. `only:role = 0.5050` (`D = -0.0498` `[-0.0882, -0.0108]`) to **`shared = 0.5285`** (`[0.4834, 0.5738]`, **`+0.0732`** over MV-66 `shared`) vs. **`only:role = 0.4970`** (`[0.4353, 0.5561]`), yielding positive interference **`D = +0.0316`** (`[-0.0020, +0.0689]`, `margin = 0.02`, **`costs_more_than_margin = false`**), positive across all three leave-one-seed-slot-out checks (`+0.0212`, `+0.0451`, `+0.0527`).
  - **Mark-head trade-off under `1/9` per-mark weight (`shared`):** `1/9` marks met both `0.60` bars (`quantified` = **`0.7218`** `[0.6107, 0.8243]`, `-0.0493` vs. MV-66's `0.7711`); five marks held steady or rose (`evaluative` `0.5696` `+0.0087`, `causal_or_explanatory` `0.5298` `+0.0167`, `cites_source` `0.4579` `+0.0025`, `comparative_or_contrastive` `0.3543` `+0.0879`, `scope_or_limitation` `0.0946` `+0.0073`); two marks dropped (`hedged` `0.4158` `-0.1374`, `signposting_or_metadiscourse` `0.4776` `-0.0920`); `boosted` remained `0.0000` on `15` agreed positives.
  - `move_tagger_serve export --arm shared --fold 0` exited `0` (`bundle_sha256: 03b986ef0588bfe23a3c48d34652e4197e7d2e9ba17d325ec8f0fb88d7c7a77a`, `3` unique checkpoints `68001, 68002, 68003` routed across all `10` heads), and `move_tagger_serve score` achieved **bit-for-bit exact parity (`max_abs_diff = 0.000e+00`, `257/257` fold-0 held-out eval sentences and `329/329` all fold-0 document sentences, `100%` label match across all `10` heads)** in `43.0385 s` on `NVIDIA GeForce RTX 3090` (`bfloat16 autocast`).

## Step 1 Freeze & Premise Verification

Verified read-only before launching any GPU fit and re-verified unchanged after execution:

- `experiments/preregistration/d112_v2_balanced_loss_rehearsal.json` sha256: `53a9662d22fc3435a714b07808e5e63b954556a38dcbb180ec140f9a56514f3c`
- `/work/embed-write/output/moves/mv68-r313/report_compat.json` sha256: `de381a1fcfc1707ec7979ffec58cf1e3c3a8389869362ae58f32b5c54c65219c`
- `/work/embed-write/output/moves/mv68-r313/table_compat.jsonl` sha256: `6744f6e3366fb2cfa1a4079a64b13dd13939ac7061ed18ba588efe437412d9c2`
- `/work/embed-write/output/moves/mv68-r313/config.json` sha256: `00c0282f728c37c412b9966acd251205d01086492a1de56e1d29f27a32adcddd`
- `/work/embed-write/output/moves/mv68-r313/plan.json` sha256: `fa491db12b6d167713ce8b364f86f2b8edd4dd21bc987408e187766cbff5dc7d`
- `/work/embed-write/output/moves/mv68-r313/freeze.json` sha256: `3d10600610f2d69d4ba46d5ce020152840af0ef223c03d34d18520be647cbb62`
- Prior fits in `/work/embed-write/output/moves/mv68-r313/`: `0`.
- PR #1471 (`4464058`, reconciled at `a9f8e26`) confirmed merged on `main`.
- Neither `experiments/move_tagger_multi.py`, `experiments/move_tagger_serve.py`, `experiments/d112_v2_balanced_loss_rehearsal.py`, any Step 1 freeze file, any MV-61..MV-67 file, nor `docs/todo*.md` was modified.

## Compute Leases & Execution Summary (D-069, D-081, D-102)

All heavy commands ran under `gq` leases with `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, and `MKL_NUM_THREADS` capped to match the claimed `cpu:N` (and `PYTHONDONTWRITEBYTECODE=1` on training/serving runs). Zero llama-swap models were loaded (`$0.00` USD cloud spend).

| Step | Lease ID | Claim | Thread cap | Wall time | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Parallel GPU fit (folds `0 1 2`) | `277f61073b` | `gpu.3090:1` + `cpu:4` (GPU 0) | 4 | `41m30s` | 0 | `complete: true`, `18` models checked (`18` base + `0` replacements) |
| Parallel GPU fit (folds `3 4`) | `6f2d924b35` | `gpu.3090:1` + `cpu:4` (GPU 1) | 4 | `27m05s` | 0 | `complete: true`, `13` models checked (`12` base + `1` replacement) |
| Held-out `predict` | `4b456ab7ee` | `gpu.3090:6GB` + `cpu:4` (GPU 0) | 4 | `1m31s` | 0 | `complete: true`, `short: []`, `nonfinite: []` (`63.091 s` inference) |
| Held-out `read` | `da9c629be1` | `cpu:4` | 4 | `37s` | 0 | `complete: true`, `train_floor.ok: true`, all `10` heads scored |
| `move_tagger_serve export` (`shared`, fold `0`) | `0164492161` | `cpu:4` | 4 | `42s` | 0 | `bundle_sha256` written, `n_models = 3` (`68001..68003`) across `10` heads |
| `move_tagger_serve score` (fold `0`, `cuda`) | `897de2e976` | `gpu.3090:6GB` + `cpu:4` (GPU 0) | 4 | `1m05s` | 0 | `61` sections, `2,260` sentences, `77` chunks, `43.0385 s` scoring, exact `0.000e+00` parity |

- **Combined GPU training time (`seconds` summed across `31` model logs):** `4,054.4 s` (`67.6 min`; `shared`: `2,208.3 s` / `36.8 min`, `only:role`: `1,846.1 s` / `30.8 min`).
- **Peak PyTorch VRAM across all `31` fits:** `3,250.83 MB` (`bfloat16 autocast` on 24 GB `NVIDIA GeForce RTX 3090`; `gq` peak GPU memory `4.0 GB`).

## Fit, Replacement, and Stall Counts per Arm and Fold

Base seeds: `68001, 68002, 68003`; replacement seeds: `68004, 68005` (`max_replacements = 2`, `stall[h].epoch_share = 0.5` -> `judge_ep = 12` of `24`, `threshold = 0.95` of per-fold `class_share_loss`).

| Arm | Fold | Base fits | Replacement fits | Total fits | Fit wall time (s) | Epoch-12 stalled seed/head instances (`ep12/CSL -> ep24/CSL`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `shared` | 0 | 3 | 0 | 3 | 452.2 | None (`0`) |
| `shared` | 1 | 3 | 0 | 3 | 427.7 | None (`0`) |
| `shared` | 2 | 3 | 0 | 3 | 419.8 | None (`0`) |
| `shared` | 3 | 3 | 1 | 4 | 554.5 | `68001`: `hedged` (`0.956 -> 0.178`), `scope_or_limitation` (`0.983 -> 0.301`) |
| `shared` | 4 | 3 | 0 | 3 | 354.2 | None (`0`) |
| **`shared` total** | **0–4** | **15** | **1** | **16** | **2,208.3** | `5/5` folds reached `3/3` non-stalled finite seeds on all `10` heads |
| `only:role` | 0 | 3 | 0 | 3 | 375.8 | None (`0`) |
| `only:role` | 1 | 3 | 0 | 3 | 426.4 | None (`0`) |
| `only:role` | 2 | 3 | 0 | 3 | 354.1 | None (`0`) |
| `only:role` | 3 | 3 | 0 | 3 | 340.9 | None (`0`) |
| `only:role` | 4 | 3 | 0 | 3 | 348.9 | None (`0`) |
| **`only:role` total** | **0–4** | **15** | **0** | **15** | **1,846.1** | `5/5` folds reached `3/3` non-stalled finite seeds |
| **Combined** | **0–4** | **30** | **1** | **31** | **4,054.4** | `0` non-finite models; `0` short cells |

- **`results.json['stalled']` counts by arm and head:**
  - `shared`: `hedged = 1`, `scope_or_limitation = 1`; all other `8` heads (`role`, `boosted`, `cites_source`, `quantified`, `evaluative`, `comparative_or_contrastive`, `causal_or_explanatory`, `signposting_or_metadiscourse`) = `0`.
  - `only:role`: `role = 0`.
- **`results.json['train_floor']`:** `bar = 0.60`, **`ok = true`**, `failures = []` (minimum final training agreement across all `31` models and all active heads was **`0.9896`**, observed on `only:role` fold `4` seed `68001` head `role`).

## Held-Out Kappas, 95% CIs, Interference `D`, and Comparison vs. MV-66 (All 10 Active Heads)

Basis: `24` non-MV-33 discovery documents (`7` corpus areas, `5` document-level folds `seed = 64004`), LLM-built MV-64 agreed labels (`c0.gemma-26b` & `c2.qwen3.8-27b-hq`), `2,000` document-cluster bootstrap draws (`bootstrap_seed = 68100`), `role_other_is_miss = false`, `bar = 0.60`, `margin = 0.02`. MV-66 baseline (`PR #1467`, `0c83343`) used equal unit `loss_weights = 1.0` across all `10` heads (`bootstrap_seed = 66100`).

| Head | Eval sentences (docs) | MV-68 `shared` kappa (95% CI) | MV-68 `only:role` kappa (95% CI) | MV-68 `D = shared - only:role` (95% CI) | MV-66 `shared` kappa | Delta (`MV-68 - MV-66` `shared`) | Meets `0.60` bar / CI bar |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `role` | 762 (24) | **`0.5285`** (`[0.4834, 0.5738]`) | `0.4970` (`[0.4353, 0.5561]`) | **`+0.0316`** (`[-0.0020, +0.0689]`) | `0.4553` | **`+0.0732`** | `false` / `false` |
| `hedged` | 1,152 (24) | `0.4158` (`[0.2917, 0.5517]`) | n/a | n/a | `0.5532` | `-0.1374` | `false` / `false` |
| `boosted` | 1,191 (24) | `0.0000` (`[0.0000, 0.0000]`) | n/a | n/a | `0.0000` | `0.0000` | `false` / `false` |
| `cites_source` | 1,130 (24) | `0.4579` (`[0.3164, 0.5971]`) | n/a | n/a | `0.4554` | `+0.0025` | `false` / `false` |
| `quantified` | 1,131 (24) | **`0.7218`** (`[0.6107, 0.8243]`) | n/a | n/a | `0.7711` | `-0.0493` | **`true` / `true`** |
| `evaluative` | 1,052 (24) | `0.5696` (`[0.4950, 0.6448]`) | n/a | n/a | `0.5609` | `+0.0087` | `false` / `false` |
| `comparative_or_contrastive` | 1,148 (24) | `0.3543` (`[0.1768, 0.5227]`) | n/a | n/a | `0.2664` | `+0.0879` | `false` / `false` |
| `scope_or_limitation` | 1,155 (24) | `0.0946` (`[0.0000, 0.2173]`) | n/a | n/a | `0.0873` | `+0.0073` | `false` / `false` |
| `causal_or_explanatory` | 1,083 (24) | `0.5298` (`[0.4458, 0.6032]`) | n/a | n/a | `0.5131` | `+0.0167` | `false` / `false` |
| `signposting_or_metadiscourse` | 1,148 (24) | `0.4776` (`[0.3196, 0.6015]`) | n/a | n/a | `0.5696` | `-0.0920` | `false` / `false` |

- **Role interference diagnostics (`results.json['heads']['role']['interference']`) vs. MV-66:**
  - MV-68 balanced weights (`role = 1.0`, each mark `= 1/9`): **`D = +0.0316`** (`[-0.0020, +0.0689]`), `margin = 0.02`, **`costs_more_than_margin = false`**.
  - MV-66 equal weights (`1.0` per head): `D = -0.0498` (`[-0.0882, -0.0108]`), `margin = 0.02`, `costs_more_than_margin = false` (shift in `D`: **`+0.0814`**; `only:role` baseline moved within seed noise from `0.5050` to `0.4970`, `-0.0080`, while `shared` gained `+0.0732`).
  - Leave-one-seed-slot-out sensitivity (all three positive in MV-68, vs. two negative in MV-66):
    - `D_without_1`: **`+0.0212`** (`[-0.0287, +0.0774]`) (MV-66: `-0.1383`)
    - `D_without_2`: **`+0.0451`** (`[-0.0001, +0.0913]`) (MV-66: `+0.0059`)
    - `D_without_3`: **`+0.0527`** (`[+0.0109, +0.0952]`) (MV-66: `-0.0390`)

## `move_tagger_serve` Export & Fold-0 Live Scoring Parity (MV-60)

- **`export` (`--arm shared --fold 0`, lease `0164492161`):** exited `0` in `42s`.
  - `bundle_sha256`: `03b986ef0588bfe23a3c48d34652e4197e7d2e9ba17d325ec8f0fb88d7c7a77a`
  - `n_models`: `3` unique checkpoints (`68001, 68002, 68003`) routed uniformly across all `10` active heads (zero fold-0 stalls).
- **`score` (`--device cuda`, lease `897de2e976`):** exited `0` in `1m05s` (`43.0385 s` live scoring wall time across `61` sections / `2,260` sentences / `77` chunks / `3` models on `NVIDIA GeForce RTX 3090`, `bfloat16 autocast`).
- **Live scoring parity against `predictions.npz` (`shared` arm, mean of 3 selected seeds per head):**
  - Fold-0 held-out eval sentences (`table_compat.jsonl`, `fold == 0` and `counts == true`): **`257 / 257` matched**, **`max_abs_diff = 0.000e+00`** across all `10` heads, **`257 / 257` (`100%`) label parity** on `role` and all `9` binary marks.
  - All sentences in fold-0 documents: **`329 / 329` matched**, **`max_abs_diff = 0.000e+00`** across all `10` heads, **`329 / 329` (`100%`) label parity** on `role` and all `9` binary marks.

## Private Artifact Hashes (sha256, Gitignored)

- `/work/embed-write/output/moves/mv68-r313/results.json`: `5b9a8a0b872b4a9791e5c3cc065e06a9c27ae3887782554b91ae3ea028f27885` (`5,938` bytes)
- `/work/embed-write/output/moves/mv68-r313/predictions.json`: `1b963510e409f776f3877bd3b1fd5b83d3877951078754e066c53f96c18de991` (`31,079` bytes)
- `/work/embed-write/output/moves/mv68-r313/predictions.npz`: `717b3b79b1a36e7f834c391a57c3a6ace0ab77a3c963032327808c3f3a613a3b` (`2,064,170` bytes)
- `/work/embed-write/output/moves/mv68-r313/bundle-fold0/bundle.json`: `eca77bda39db9f3c9e9e4550af29dbda3bc11876aa8b7b248adad3ea6dbc675e` (`3,344` bytes; `bundle_sha256`: `03b986ef0588bfe23a3c48d34652e4197e7d2e9ba17d325ec8f0fb88d7c7a77a`)
- `/work/embed-write/output/moves/mv68-r313/serve-preds-fold0.jsonl`: `bdc4e8d561c3b5f52d709cdbe2f7ce28ceeebd6362f7297f891a70f153a18159` (`3,076,349` bytes)

## Residuals & Scope Boundaries

1. **LLM-built provisional rehearsal only (D-110, D-112):** All targets are MV-64 local-LLM agreed labels (`c0.gemma-26b` & `c2.qwen3.8-27b-hq`), with zero expert or operator judgment. These numbers decide nothing for MV-33, MV-43, MV-44, or MV-46.
2. **Role vs. mark trade-off under `1/9` mark weight:** Giving `role` 50% of total loss weight eliminated MV-66's negative role interference (`D = -0.0498` -> `+0.0316`, `shared` `role` `+0.0732`) and reduced epoch-12 stalls from `5` replacements to `1`, at the cost of lower held-out kappa on `hedged` (`-0.1374`), `signposting_or_metadiscourse` (`-0.0920`), and `quantified` (`-0.0493`, still above both `0.60` bars). Whether an intermediate mark weight (or per-mark calibration on real operator-edited labels) is preferable belongs to MV-46 after operator sign-off.
3. **Low-support mark heads (`boosted`, `scope_or_limitation`):** `boosted` (`15` agreed positives across `1,191` sentences) remained at `kappa = 0.0000`, and `scope_or_limitation` (`39` agreed positives) scored `0.0946`. Both reflect sparse positive counts and lower MV-64 inter-reader agreement (`0.5079` and `0.5207`) rather than pipeline failure.
4. **Unwired by design:** No product code was touched or wired; `experiments/move_tagger_multi.py` and `experiments/move_tagger_serve.py` remain CLI-only until MV-46 and G-01/G-04 pass.
5. **Independent D-023 audit pending:** This PR awaits clean-room audit on `gemini-4-neon-high` before reconciliation.
