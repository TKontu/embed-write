# PT-03 Live Context-Features Ablation on Real BGE-M3 Embeddings (R313 / A739)

## Basis and provenance

- **Attribution:** **LLM-built (provisional)** — serve-bundle / BGE-M3 on public open-license OOD docs, no expert judgment (`reference_provenance="llm_built"`, `expert_count=0`).
- **Population:** `40` public open-license OOD documents (`259` sections, `7,581` sentences) from gitignored `output/moves/mv136-r313/public.jsonl` and `output/distill-r313/{labels,documents,vectors}.jsonl` (produced by `A732`). Zero private corpus text, zero private corpus document IDs, zero `test_half`, zero `MV-33`, `$0.00` USD.
- **PT-01 document-level split (`seed=0`, `held_out_fraction=0.2`):** `31` train documents (`5,694` sentences) and `9` held-out documents (`1,887` sentences).
- **Embeddings (G-03 passed default, D-193):** `BAAI/bge-m3` (`1024`-dim CLS+L2).
- **Reference labels (G-04 passed default, D-191 Option A, D-170):** `mv135p-r313/bundle` (`ModernBERT-large`, `source="llm_consensus"` adapted to `"slow_layer"` for `PT-01` resolution, `expert_count=0`).
- **Metrics:** 9-class held-out macro-F1, per-move F1, delta vs `baseline`, and `PT-03` `keep`/`drop` verdict (`delta > margin` with `margin=0.0`).
- **Invariants:** Strictly offline (`I9`), pure stdlib / Gate Python without `torch`, sentence-level embeddings only (`I2` — neighbour features are in-section sentence vectors, never paragraph or section vectors), no signal flag or gate changed (`I6`), no aggregate quality/coherence score (`I8`).

## Execution environment and `gq` lease

| Stage | Lease ID | Claim | Thread Caps (D-081) | Workers | Wall Time | Resource Usage |
|---|---|---|---|---:|---:|---|
| CPU 4-arm ablation (`logreg` + `mlp`) | `f67765bba0` | `cpu:4` | `OPENBLAS/OMP/MKL=4` | `4` (fork pool, 1 thread/worker) | `654.80 s` | `3.5` avg / `4.0` peak threads (`11m` of `25m` estimated) |

## Context map (`output/pt03-r313/context.jsonl`)

Built deterministically by streaming `public.jsonl` and `documents.jsonl` via `analysis.live_context_ablation.build_context_jsonl` with canonical section-type mapping (`normalize_section_type`):

- **Records:** `7,581` sentences across `40` documents and `259` sections (exact 1:1 ordering with `output/distill-r313/documents.jsonl`, 0-based in-section `index`).
- **Gitignored artifact digest:** `output/pt03-r313/context.jsonl` (`1,309,086` B, `sha256=a79146ce9f1c95abc9a2d896404ed901a7587bd496bbc900933051474b182634`).
- **Train-only section-type vocabulary (`8` canonical buckets):** `abstract`, `conclusion`, `discussion`, `introduction`, `methods`, `other`, `related_work`, `results`.
- **Canonical `section_type` sentence counts (`N = 7,581`):**
  - `other`: `3,443` (includes Project Gutenberg chapter/part headings and backmatter)
  - `introduction`: `1,297`
  - `methods`: `1,121`
  - `results`: `985`
  - `discussion`: `350`
  - `conclusion`: `189`
  - `related_work`: `184`
  - `abstract`: `12`

## 4-arm ablation results (`seed=0`, `margin=0.0`, LLM-built provisional)

Both models match the `A732` `docs/discovery/ds03-live-distillation-r313.md` hyperparameters (`logreg`: `epochs=20, lr=0.5, l2=1e-4`; `mlp`: `hidden=16, epochs=15, lr=0.5, l2=1e-4`) and reproduce the `A732` `1024`-dim baselines exactly (`logreg` `0.365880`, `mlp` `0.436865`).

| Model | Arm | Neighbours | Section | Feature Dim | Held-Out Macro-F1 | Delta vs Baseline | Verdict (`margin=0.0`) | Wall Time |
|---|---|---:|---:|---:|---:|---:|---|---:|
| `logreg` | `baseline` | No | No | `1024` | `0.365880` | `+0.000000` | `baseline` | `113.71 s` |
| `logreg` | `section_only` | No | Yes | `1032` | `0.370180` | `+0.004300` | **keep** | `114.04 s` |
| `logreg` | `neighbours_only` | Yes | No | `3072` | `0.380823` | `+0.014943` | **keep** | `391.59 s` |
| `logreg` | `both` | Yes | Yes | `3080` | `0.380190` | `+0.014310` | **keep** | `380.71 s` |
| `mlp` | `baseline` | No | No | `1024` | `0.436865` | `+0.000000` | `baseline` | `153.29 s` |
| `mlp` | `section_only` | No | Yes | `1032` | `0.430002` | `-0.006863` | **drop** | `146.49 s` |
| `mlp` | `neighbours_only` | Yes | No | `3072` | `0.423734` | `-0.013131` | **drop** | `504.28 s` |
| `mlp` | `both` | Yes | Yes | `3080` | `0.438881` | `+0.002016` | **keep** | `510.04 s` |

- **Best `logreg` context arm:** `neighbours_only` (`+0.014943`, overall verdict **keep**).
- **Best `mlp` context arm:** `both` (`+0.002016`, overall verdict **keep**).

## Per-move held-out F1 breakdown (`N = 1,887` held-out sentences, `9` docs)

### `logreg` (`epochs=20, lr=0.5, l2=1e-4`)

| Move Class | Support | `baseline` | `section_only` | `neighbours_only` | `both` |
|---|---:|---:|---:|---:|---:|
| `compare_or_contrast` | `97` | `0.040404` | `0.060000` | `0.097087` | `0.096154` |
| `define_or_classify` | `97` | `0.437500` | `0.427481` | `0.463768` | `0.460432` |
| `describe_method_or_procedure` | `293` | `0.605310` | `0.645051` | `0.632107` | `0.650641` |
| `explain_mechanism_or_cause` | `306` | `0.600985` | `0.602329` | `0.566164` | `0.568528` |
| `other` | `46` | `0.000000` | `0.000000` | `0.000000` | `0.000000` |
| `propose_or_recommend` | `36` | `0.000000` | `0.000000` | `0.054054` | `0.054054` |
| `provide_background_or_context` | `590` | `0.648797` | `0.650871` | `0.643728` | `0.651163` |
| `report_finding_or_observation` | `339` | `0.553672` | `0.542657` | `0.539726` | `0.537517` |
| `state_limitation_or_caveat` | `83` | `0.406250` | `0.403226` | `0.430769` | `0.403226` |
| **Macro-F1** | **`1,887`** | **`0.365880`** | **`0.370180`** | **`0.380823`** | **`0.380190`** |

### `mlp` (`hidden=16, epochs=15, lr=0.5, l2=1e-4`)

| Move Class | Support | `baseline` | `section_only` | `neighbours_only` | `both` |
|---|---:|---:|---:|---:|---:|
| `compare_or_contrast` | `97` | `0.268908` | `0.241379` | `0.326797` | `0.275362` |
| `define_or_classify` | `97` | `0.423358` | `0.523810` | `0.457711` | `0.517647` |
| `describe_method_or_procedure` | `293` | `0.590517` | `0.575163` | `0.638448` | `0.610236` |
| `explain_mechanism_or_cause` | `306` | `0.625216` | `0.596491` | `0.566372` | `0.569930` |
| `other` | `46` | `0.156863` | `0.148148` | `0.175439` | `0.145455` |
| `propose_or_recommend` | `36` | `0.217391` | `0.177778` | `0.217391` | `0.266667` |
| `provide_background_or_context` | `590` | `0.661829` | `0.638247` | `0.559596` | `0.648824` |
| `report_finding_or_observation` | `339` | `0.567537` | `0.500914` | `0.527027` | `0.542675` |
| `state_limitation_or_caveat` | `83` | `0.420168` | `0.468085` | `0.344828` | `0.373134` |
| **Macro-F1** | **`1,887`** | **`0.436865`** | **`0.430002`** | **`0.423734`** | **`0.438881`** |

## Interpretation and empirical verdict

1. **Linear head (`logreg`) clearly benefits from context:** Adding in-section neighbour sentence embeddings improves held-out macro-F1 by `+0.014943` (`0.365880` -> `0.380823`, **keep**), lifting minority classes (`compare_or_contrast` `0.040` -> `0.097`, `propose_or_recommend` `0.000` -> `0.054`, `define_or_classify` `0.438` -> `0.464`, `state_limitation_or_caveat` `0.406` -> `0.431`). Section-type one-hot alone adds `+0.004300` (**keep**), concentrated in `describe_method_or_procedure` (`0.605` -> `0.645`).
2. **Nonlinear head (`mlp`, `hidden=16, 15 ep`) shows mixed, marginal gain:** `section_only` (`-0.006863`, **drop**) and `neighbours_only` (`-0.013131`, **drop**) both underperform the `1024`-dim `mlp` baseline (`0.436865`), while `both` (`3080`-dim) edges past baseline by `+0.002016` (`0.438881`, **keep** at `margin=0.0`). At `hidden=16` and `15` epochs, tripling input dimensionality to `3080` increases per-arm training time by `3.3x` (`153 s` -> `510 s`) for a `+0.0020` single-seed delta.
3. **Provisional `PT-03` recommendation:** Under strict `delta > 0.0`, context features pass **keep** on both `logreg` (`neighbours_only`, `+0.0149`) and `mlp` (`both`, `+0.0020`). However, before wiring `3080`-dim context features into the production `PT-05` ONNX fast path, a follow-up check should (a) verify whether `mlp` with larger hidden width / more epochs or multi-seed evaluation widens the `+0.0020` margin, (b) benchmark `3080`-dim ONNX CPU latency against the `< 5.0 ms/sent` budget, and (c) re-run on expert-judged corpus labels once available.

## Limits and residuals

1. **LLM-built provisional labels (`expert_count=0`):** All labels come from `mv135p-r313/bundle` on public OOD papers (`40` docs, `9` held-out). This is not an expert-judged evaluation on the private corpus or `test_half`.
2. **Single split and fixed `A732` epoch budget:** Evaluated on `seed=0` (`31` train / `9` held-out docs) with `20` (`logreg`) and `15` (`mlp`) pure-Python SGD epochs. The `+0.002016` `mlp` `both` gain is within single-seed variance.
3. **Section-heading sparsity on Gutenberg docs:** `3,443 / 7,581` sentences (`45.4%`) fall into `other` because Project Gutenberg book chapters lack scientific IMRaD headings, diluting the `section_only` signal on mixed-genre OOD docs.
4. **Unwired by design (`I6`):** `analysis/live_context_ablation.py` is an offline CLI ablation runner; no signal flag, gate, or editor fast-path wiring was changed. The 100k-sentence memory/runtime bound remains untested.
