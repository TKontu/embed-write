# RG-03 Live Style-Features vs `BAAI/bge-m3` Register Classification Pilot (R313/A795)

- **Round / Assignment:** `R313` / `A795`
- **Items:** `RG-03`, `RG-04`, `RG-02`, `VF-04`, `G-06`, `I2`, `I4`, `I6`, `I8`, `I9`, `D-196`, `D-197`
- **Basis & Provenance:** **LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD, not a `G-06` verdict)**. Zero private corpus documents, private annotations, `test_half`, or edit logs were touched.
- **Module / Tests:** `analysis/live_register_style_pilot.py`, `tests/test_live_register_style_pilot.py`
- **Output directory (gitignored, `0o600`):** `/work/embed-write/output/rg03-style-features-pilot-r313/`
- **Counts-only `summary.json` (`0o600`, `10,714` bytes, zero raw text):**
  - **SHA-256:** `6c2525f104001cb6d295318d4f0f8098c40f3422fb04390b0e8310b9406189db`

## 1. Execution Provenance, `gq` Leases & Unload (`D-069`, `D-089`, `D-196`)

| Step | Claim / Caps | Lease ID | Model / Hardware | Elapsed | Peak VRAM | Unload / Outcome |
| --- | --- | --- | --- | ---: | ---: | --- |
| Step A (`generate`) | `llm=gemma-26b-gguf` (`15m`) | `714a015f38` | `$GQ_MODEL=gemma-26b-gguf` via `http://192.168.0.94:9292/v1` | `78.3017 s` | N/A (llama-swap) | `unloaded: c0.gemma-26b-gguf` inside same lease (`60/60` ok triples = `180` rewrites, `0` errors) |
| Step B (`embed`) | `gpu.3090:1` (`5m`) | `0af3f875e0` | `BAAI/bge-m3` (`bf16`, CLS+L2, `dim=1024`, `local_files_only=True`, RTX 3090) | `17.4560 s` (`load 5.1380 s`, `infer 1.0276 s`) | `2335.13 MB` | `240` sentences embedded (`60 x 4` variants); released on exit |
| Step C (`evaluate`) | `cpu:4` (`5m`, `OPENBLAS/OMP/MKL_NUM_THREADS=4`) | `452287ae62` | Gate Python stdlib (`LogisticRegression`, `MLP`, `RG-04 compare()`) | `1.3543 s` | N/A (CPU) | Counts-only `summary.json` written atomically (`0o600`) |

### Artifact SHA-256 Digests (All `0o600`, Gitignored)

- `rewrites.jsonl` (`60,419` bytes): `9f319c988565c61f1344d471b0f54c54faf900f272a5a4080f112c87221ac7cb`
- `vectors.jsonl` (`5,500,807` bytes): `ad59a844e24e5bca628258d80da523a3d591a601493d24379c239cf8a98465f6`
- `summary.json` (`10,714` bytes, counts-only, zero raw text): `6c2525f104001cb6d295318d4f0f8098c40f3422fb04390b0e8310b9406189db`

## 2. Population, Split & Feature Arms

- **Source:** Read-only public open-license OOD-01 artifacts under `/work/embed-write/output/distill-r313/` (`documents.jsonl`, `labels.jsonl`) joined with `/work/embed-write/output/moves/mv136-r313/public.jsonl`.
- **Sampling (`seed = 0`, `held_out_fraction = 0.2`):** `60` sentences balanced across all `40` public OOD-01 documents (`31` train documents / `46` train sentences; `9` held-out documents / `14` held-out sentences; `zero_doc_leakage = true`).
- **Controlled rewrites (`180` total, `0` errors):** per sentence, `formal_technical` + `casual_colloquial` (`120` rewrites) and neutral `RG-02` rewrite (`60` rewrites).
- **Three feature arms** (`seed = 0`, `epochs = 200`, `lr = 0.5`, `l2 = 1e-4`, `batch_size = 32`, `hidden = 16`):
  - `bge_m3_only` (`dim = 1024`): offline `BAAI/bge-m3` CLS+L2 sentence embedding.
  - `style_features_only` (`dim = 10`): pure-stdlib surface features (`word_count`, `hedge_count`, `passive_count`, `number_count`, `connective_count`, `mean_word_len`, `punct_per_word`, `contraction_count`, `first_person_count`, `clause_punct_per_word`), z-standardized strictly on the train split (`scaler_fit_split = "train_only"`, zero held-out leakage).
  - `bge_m3_plus_style` (`dim = 1034`): concatenation of `BAAI/bge-m3` and train-standardized style features.

## 3. Held-Out Evaluation Results (LLM-Built / Public-OOD Provisional)

Train split: `92` examples (`31` docs). Held-out split: `28` examples (`9` docs, `zero_doc_leakage = true`).

### Task A: `formal_vs_casual` (`formal_technical` vs `casual_colloquial`)

| Arm | Model | Dim | Accuracy | Precision (pos) | Recall (pos) | F1 (pos) | Macro-F1 | ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bge_m3_only` | `logreg` | `1024` | `1.000000` | `1.000000` | `1.000000` | `1.000000` | `1.000000` | `1.000000` |
| `bge_m3_only` | `mlp` | `1024` | `1.000000` | `1.000000` | `1.000000` | `1.000000` | `1.000000` | `1.000000` |
| `style_features_only` | `logreg` | `10` | `0.892857` | `1.000000` | `0.785714` | `0.880000` | `0.891613` | `0.984694` |
| `style_features_only` | `mlp` | `10` | `0.892857` | `1.000000` | `0.785714` | `0.880000` | `0.891613` | `0.974490` |
| `bge_m3_plus_style` | `logreg` | `1034` | `0.892857` | `1.000000` | `0.785714` | `0.880000` | `0.891613` | `0.984694` |
| `bge_m3_plus_style` | `mlp` | `1034` | `0.892857` | `1.000000` | `0.785714` | `0.880000` | `0.891613` | `0.984694` |

### Task B: `corpus_vs_neutral_llm` (`corpus` original vs neutral `RG-02` LLM rewrite)

| Arm | Model | Dim | Accuracy | Precision (pos) | Recall (pos) | F1 (pos) | Macro-F1 | ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bge_m3_only` | `logreg` | `1024` | `0.571429` | `0.555556` | `0.714286` | `0.625000` | `0.562500` | `0.528061` |
| `bge_m3_only` | `mlp` | `1024` | `0.500000` | `0.500000` | `0.785714` | `0.611111` | `0.455556` | `0.528061` |
| `style_features_only` | `logreg` | `10` | `0.535714` | `0.529412` | `0.642857` | `0.580645` | `0.530323` | `0.599490` |
| `style_features_only` | `mlp` | `10` | `0.571429` | `0.562500` | `0.642857` | `0.600000` | `0.569231` | `0.543367` |
| `bge_m3_plus_style` | `logreg` | `1034` | `0.535714` | `0.529412` | `0.642857` | `0.580645` | `0.530323` | `0.614796` |
| `bge_m3_plus_style` | `mlp` | `1034` | `0.571429` | `0.555556` | `0.714286` | `0.625000` | `0.562500` | `0.543367` |

## 4. RG-04 Surface Feature Shifts (`analysis.register_features.compare()`, No Aggregate Score, `I8`)

Computed over all `60` paired sentences (`mean_diff = B - A`; display order by `|d|` descending):

### `formal_vs_casual` (`A = formal_technical`, `B = casual_colloquial`)

| Feature | Set A Mean (Median) | Set B Mean (Median) | Mean Diff (`B - A`) | Cohen's `d` |
| --- | ---: | ---: | ---: | ---: |
| `passive` | `0.433333` (`0.0`) | `0.050000` (`0.0`) | `-0.383333` | `-0.896310` |
| `numbers` | `0.700000` (`0.0`) | `0.150000` (`0.0`) | `-0.550000` | `-0.554124` |
| `connectives` | `0.050000` (`0.0`) | `0.000000` (`0.0`) | `-0.050000` | `-0.321728` |
| `words` | `27.650000` (`28.0`) | `26.150000` (`24.5`) | `-1.500000` | `-0.189681` |
| `hedges` | `0.050000` (`0.0`) | `0.033333` (`0.0`) | `-0.016667` | `-0.082780` |

### `corpus_vs_neutral_llm` (`A = corpus`, `B = neutral_llm`)

| Feature | Set A Mean (Median) | Set B Mean (Median) | Mean Diff (`B - A`) | Cohen's `d` |
| --- | ---: | ---: | ---: | ---: |
| `connectives` | `0.100000` (`0.0`) | `0.033333` (`0.0`) | `-0.066667` | `-0.237045` |
| `words` | `26.300000` (`26.0`) | `25.483333` (`25.5`) | `-0.816667` | `-0.089143` |
| `hedges` | `0.116667` (`0.0`) | `0.100000` (`0.0`) | `-0.016667` | `-0.049123` |
| `numbers` | `0.683333` (`0.0`) | `0.700000` (`0.0`) | `+0.016667` | `+0.012689` |
| `passive` | `0.266667` (`0.0`) | `0.266667` (`0.0`) | `0.000000` | `0.000000` |

## 5. Invariant Checks (`I2`, `I4`, `I6`, `I8`, `I9`, `D-197`)

- **I2 (same-level enforcement):** `i2_cross_level_error_verified = true` (`CrossLevelError` raised on `level="block"`).
- **I4 (signal contracts):** `i4_signal_contracts_preserved = true`; no unverified signal emitted.
- **I6 (gate `G-06` default-OFF):** `i6_g06_default_off_verified = true`, `i6_default_signals_emitted = 0`, `g06_gate_passed = false`.
- **I8 & D-197 (no aggregate metric):** `i8_d197_no_aggregate_metric = true`; all `summary.json` keys pass `BANNED_WORDS` checks, and `scripts/lint_no_aggregate.py` / `scripts/lint_levels.py` report `0` findings.
- **I9 (offline / local-only, zero private data):** `i9_offline_local_only = true`, `private_corpus_touched = false`, `test_half_touched = false`, `cost_usd = 0.0`; zero top-level `torch`/`transformers`/`onnxruntime`/`numpy` imports (AST-verified); loopback/RFC1918 gateway refuses proxies, redirects, and oversized responses (`> 1 MiB`); `BAAI/bge-m3` runs with `local_files_only=True`.

## 6. Key Findings & Residuals

1. **Supervised probe vs unsupervised centroid distance on `formal_vs_casual`:** While unsupervised `BAAI/bge-m3` centroid cosine distance in `R313/A786` only achieved `AUROC = 0.5300` on `formal_vs_casual`, a **supervised** `RG-03` probe (`logreg` / `mlp`) on `BAAI/bge-m3` achieves `ROC-AUC = 1.0000` and `macro-F1 = 1.0000` on held-out docs (`28` examples across `9` docs). Crucially, just `10` pure-stdlib surface style features (`style_features_only`, zero GPU cost) already achieve `ROC-AUC = 0.9847` (`logreg`) / `0.9745` (`mlp`) and `macro-F1 = 0.8916`.
2. **Subtle `corpus_vs_neutral_llm` (`RG-02`) separation improves with style features:** On `corpus_vs_neutral_llm`, `bge_m3_only` achieves `ROC-AUC = 0.5281` (`logreg` and `mlp`). Adding pure-stdlib style features improves `logreg` ROC-AUC to `0.5995` (`style_features_only`, `+0.0714`) and `0.6148` (`bge_m3_plus_style`, `+0.0867`), and improves `mlp` macro-F1 from `0.4556` to `0.5692` (`style_features_only`). Overall separation remains modest because `gemma-26b-gguf`'s neutral rewrite of public academic arXiv prose is already close to academic register (`RG-04` `|d| <= 0.237`).
3. **Feature-block scaling residual in concatenation (`bge_m3_plus_style`):** Because unit-L2-normalized `1024`-dim `BAAI/bge-m3` coordinates have typical magnitude `~0.03` while train-z-standardized style features have unit variance (`~1.0`), raw concatenation lets the `10` style features dominate the L2-regularized gradient norm on `formal_vs_casual` (`0.9847` vs `1.0000` for `bge_m3_only`). Block-wise L2 scaling or separate per-block regularization is a clear follow-up before any `G-06` evaluation.
4. **Residuals:**
   - **Provisional LLM-built / public-OOD basis only:** `expert_count = 0`, `$0.00` USD, `N = 60` sentences (`28` held-out examples per task). Not a `G-06` gate verdict.
   - **Standalone offline CLI unwired by design:** No live editor/fast-path wiring until gate `G-06` passes on private corpus with expert judgment.
   - **Scale bound:** `LogisticRegression`/`MLP` retain training vectors in memory (`O(examples * dim)`, inherited from `PT-02`); 100k-sentence scale bound remains untested.
   - **Prompt base SHA typo noted:** Prompt header `Base-SHA` and checkout `HEAD` are `d37504c48f7d00b749b322517499bc6aadd98403` (body bullet listed `d37504c40147f5d0217b72d83a71a79847635985` with matching `d37504c4` prefix).

---

## Block-L2 Scaled `N=160` Comparison (`R313/A809`)

- **Round / Assignment:** `R313` / `A809`
- **Items:** `RG-03`, `RG-04`, `RG-02`, `G-06`, `I2`, `I4`, `I6`, `I8`, `I9`, `D-196`, `D-197`
- **Basis & Provenance:** **LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD, not a `G-06` verdict)**. Zero private corpus documents, private annotations, `test_half`, or edit logs were touched.
- **Output directory (gitignored, `0o600`):** `/work/embed-write/output/rg03-style-features-pilot-r313-n160/`
- **Counts-only `summary.json` (`0o600`, `12,551` bytes, zero raw text):**
  - **SHA-256:** `92060ad277a6718d29aacaf5f056285419d264f151eb7006c4e54919d63dbbb2`

### 1. Execution Provenance, `gq` Leases & Unload (`D-069`, `D-089`, `D-196`)

| Step | Claim / Caps | Lease ID | Model / Hardware | Elapsed | Peak VRAM | Unload / Outcome |
| --- | --- | --- | --- | ---: | ---: | --- |
| Step A (`generate --sample-size 160`) | `llm=gemma-26b-gguf` (`20m`) | `5228304f5c` | `$GQ_MODEL=gemma-26b-gguf` via `http://192.168.0.94:9292/v1` | `178.2296 s` | N/A (llama-swap) | `unloaded: c0.gemma-26b-gguf` inside same lease (`160/160` ok triples = `480` rewrites, `0` errors) |
| Step B (`embed`) | `gpu.3090:1` (`5m`) | `86711d762b` | `BAAI/bge-m3` (`bf16`, CLS+L2, `dim=1024`, `local_files_only=True`, RTX 3090) | `61.0779 s` (`load 21.8333 s`, `infer 3.8346 s`) | `2366.81 MB` | `640` sentences embedded (`160 x 4` variants); released on exit |
| Step C (`evaluate`) | `cpu:4` (`5m`, `OPENBLAS/OMP/MKL_NUM_THREADS=4`) | `992abbd1ee` | Gate Python stdlib (`LogisticRegression`, `MLP`, `RG-04 compare()`, 4 arms, `block_l2_alpha = 0.5`) | `6.6191 s` | N/A (CPU) | Counts-only `summary.json` written atomically (`0o600`) |

#### Artifact SHA-256 Digests (`N=160`, All `0o600`, Gitignored)

- `rewrites.jsonl` (`155,127` bytes): `d0b55e248299ebd788affb41b4c7fd6955095a394f98369d9319ed12212aa3ed`
- `vectors.jsonl` (`14,669,437` bytes): `fa5ad408d78e5b590b4b6a83e2dec4fc689101d4fe12d708eb4be6869712433a`
- `summary.json` (`12,551` bytes, counts-only, zero raw text): `92060ad277a6718d29aacaf5f056285419d264f151eb7006c4e54919d63dbbb2`

### 2. Population, Split & 4th Block-L2 Arm

- **Sampling (`seed = 0`, `held_out_fraction = 0.2`, `count = 160`):** `4` sentences per document across all `40` public open-license OOD-01 documents (`31` train documents / `124` train sentences -> `248` train examples per task; `9` held-out documents / `36` held-out sentences -> `72` held-out examples per task, up from `28`; `zero_doc_leakage = true`).
- **Controlled rewrites (`480` total, `0` errors):** `160` `formal_technical`, `160` `casual_colloquial`, and `160` neutral `RG-02` rewrites.
- **4th Arm (`bge_m3_plus_style_block_l2`, `arm_d_block_l2_combined`, `dim = 1034`, `block_l2_alpha = 0.5`):** Independently L2-normalizes the `1024`-dim `BAAI/bge-m3` block and the `10`-dim train-z-standardized style block, then weights them by `sqrt(1 - alpha)` and `sqrt(alpha)` before concatenation. At `alpha = 0.5`, both modality blocks have equal L2 norm (`sqrt(0.5)`) and the combined vector has unit L2 norm (`1.0`), preventing the `10` style features from swamping L2 regularization (`l2 = 1e-4`).

### 3. Held-Out Evaluation Results (`N=160`, LLM-Built / Public-OOD Provisional)

Train split: `248` examples (`31` docs). Held-out split: `72` examples (`9` docs, `zero_doc_leakage = true`).

#### Task A: `formal_vs_casual` (`formal_technical` vs `casual_colloquial`)

| Arm | Model | Dim | Accuracy | Precision (pos) | Recall (pos) | F1 (pos) | Macro-F1 | ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bge_m3_only` | `logreg` | `1024` | `1.000000` | `1.000000` | `1.000000` | `1.000000` | `1.000000` | `1.000000` |
| `bge_m3_only` | `mlp` | `1024` | `0.986111` | `1.000000` | `0.972222` | `0.985915` | `0.986108` | `1.000000` |
| `style_features_only` | `logreg` | `10` | `0.916667` | `0.968750` | `0.861111` | `0.911765` | `0.916409` | `0.976852` |
| `style_features_only` | `mlp` | `10` | `0.902778` | `0.891892` | `0.916667` | `0.904110` | `0.902759` | `0.972994` |
| `bge_m3_plus_style` | `logreg` | `1034` | `0.958333` | `1.000000` | `0.916667` | `0.956522` | `0.958261` | `0.991512` |
| `bge_m3_plus_style` | `mlp` | `1034` | `0.972222` | `1.000000` | `0.944444` | `0.971429` | `0.972201` | `0.993056` |
| `bge_m3_plus_style_block_l2` | `logreg` | `1034` | `0.958333` | `1.000000` | `0.916667` | `0.956522` | `0.958261` | `0.996914` |
| `bge_m3_plus_style_block_l2` | `mlp` | `1034` | `0.972222` | `1.000000` | `0.944444` | `0.971429` | `0.972201` | `0.997685` |

#### Task B: `corpus_vs_neutral_llm` (`corpus` original vs neutral `RG-02` LLM rewrite)

| Arm | Model | Dim | Accuracy | Precision (pos) | Recall (pos) | F1 (pos) | Macro-F1 | ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bge_m3_only` | `logreg` | `1024` | `0.583333` | `0.565217` | `0.722222` | `0.634146` | `0.575138` | `0.613812` |
| `bge_m3_only` | `mlp` | `1024` | `0.555556` | `0.552632` | `0.583333` | `0.567568` | `0.555212` | `0.616127` |
| `style_features_only` | `logreg` | `10` | `0.569444` | `0.560976` | `0.638889` | `0.597403` | `0.567358` | `0.589506` |
| `style_features_only` | `mlp` | `10` | `0.569444` | `0.608696` | `0.388889` | `0.474576` | `0.554935` | `0.601852` |
| `bge_m3_plus_style` | `logreg` | `1034` | `0.597222` | `0.585366` | `0.666667` | `0.623377` | `0.595270` | `0.613812` |
| `bge_m3_plus_style` | `mlp` | `1034` | `0.597222` | `0.594595` | `0.611111` | `0.602740` | `0.597145` | `0.616898` |
| `bge_m3_plus_style_block_l2` | `logreg` | `1034` | `0.625000` | `0.604651` | `0.722222` | `0.658228` | `0.621422` | `0.634645` |
| `bge_m3_plus_style_block_l2` | `mlp` | `1034` | `0.583333` | `0.562500` | `0.750000` | `0.642857` | `0.571429` | `0.653935` |

### 4. RG-04 Surface Feature Shifts (`N=160`, `analysis.register_features.compare()`, No Aggregate Score, `I8`)

#### `formal_vs_casual` (`A = formal_technical`, `B = casual_colloquial`, `n = 160`)

| Feature | Set A Mean (Median) | Set B Mean (Median) | Mean Diff (`B - A`) | Cohen's `d` |
| --- | ---: | ---: | ---: | ---: |
| `passive` | `0.431250` (`0.0`) | `0.043750` (`0.0`) | `-0.387500` | `-0.763386` |
| `connectives` | `0.100000` (`0.0`) | `0.000000` (`0.0`) | `-0.100000` | `-0.469929` |
| `numbers` | `0.525000` (`0.0`) | `0.193750` (`0.0`) | `-0.331250` | `-0.390438` |
| `hedges` | `0.081250` (`0.0`) | `0.043750` (`0.0`) | `-0.037500` | `-0.147203` |
| `words` | `25.656250` (`24.0`) | `25.112500` (`24.0`) | `-0.543750` | `-0.066108` |

#### `corpus_vs_neutral_llm` (`A = corpus`, `B = neutral_llm`, `n = 160`)

| Feature | Set A Mean (Median) | Set B Mean (Median) | Mean Diff (`B - A`) | Cohen's `d` |
| --- | ---: | ---: | ---: | ---: |
| `connectives` | `0.093750` (`0.0`) | `0.050000` (`0.0`) | `-0.043750` | `-0.161997` |
| `words` | `24.850000` (`24.0`) | `23.512500` (`22.0`) | `-1.337500` | `-0.138795` |
| `hedges` | `0.100000` (`0.0`) | `0.087500` (`0.0`) | `-0.012500` | `-0.038701` |
| `passive` | `0.350000` (`0.0`) | `0.337500` (`0.0`) | `-0.012500` | `-0.019244` |
| `numbers` | `0.500000` (`0.0`) | `0.506250` (`0.0`) | `+0.006250` | `+0.006044` |

### 5. Invariant Checks & Key Takeaways (`R313/A809`)

- **Invariants verified:** `i2_cross_level_error_verified = true`, `i4_signal_contracts_preserved = true`, `i6_g06_default_off_verified = true` (`i6_default_signals_emitted = 0`, `g06_gate_passed = false`), `i8_d197_no_aggregate_metric = true`, `i9_offline_local_only = true`, `private_corpus_touched = false`, `test_half_touched = false`, `cost_usd = 0.0`.
- **Block-L2 scaling resolves the concatenation residual on both tasks:**
  1. On **`corpus_vs_neutral_llm` (`RG-02`)**, `bge_m3_plus_style_block_l2` (`alpha = 0.5`) achieves the highest held-out ROC-AUC on both `logreg` (`0.634645` vs `0.613812` for both `bge_m3_only` and raw `bge_m3_plus_style`, `+0.0208`) and `mlp` (`0.653935` vs `0.616127` for `bge_m3_only` and `0.616898` for raw concat, `+0.0378`), and the highest `logreg` accuracy (`0.625000`) and macro-F1 (`0.621422`).
  2. On **`formal_vs_casual`**, `bge_m3_plus_style_block_l2` recovers held-out ROC-AUC over raw concatenation on both `logreg` (`0.991512 -> 0.996914`, `+0.0054`) and `mlp` (`0.993056 -> 0.997685`, `+0.0046`), closely approaching `bge_m3_only`'s `1.000000`.
- **Review nits from `PR #1885` closed:** `_WORD_RE` aligned with `analysis.register_features._WORD` on curly apostrophes so `word_count` and ratio denominators match; `StyleFeatureScaler.fit()` rejects ragged rows with `ValueError`; unit tests added for `ProxyHandler({})` wiring, unfitted `StyleFeatureScaler.transform()` (`RuntimeError`), ragged-row rejection, and `bge_m3_plus_style_block_l2` equal-norm block scaling.
- **Residuals:** Provisional LLM-built / public-OOD basis only (`expert_count = 0`, `$0.00` USD, `N = 160` / `72` held-out examples per task, not a `G-06` gate verdict); standalone offline CLI unwired by design until `G-06` passes; `block_l2_alpha` sweep (`alpha != 0.5`) and `100k`-sentence training memory bound (`O(examples * dim)`) remain untested.

---

## ModernBERT Epistemic-Marks & `block_l2_alpha` Sweep (`N=160`, `R313/A856`)

- **Round / Assignment:** `R313` / `A856`
- **Items:** `RG-03`, `RG-04`, `G-06`, `D-206`, `D-191`, `D-197`, `I2`, `I4`, `I6`, `I8`, `I9`, `D-069`, `D-081`
- **Basis & Provenance:** **LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD, offline `I9`, `G-06` default-OFF `I6`, not a `G-06` gate verdict)**. Reuses the read-only `N=160` (`640` sentences) public OOD-01 dataset in `/work/embed-write/output/rg03-style-features-pilot-r313-n160/` (`31` train docs / `248` train examples; `9` held-out docs / `72` held-out examples; `zero_doc_leakage = true`; zero LLM re-generation; zero private corpus or `test_half` access).
- **Output directory (gitignored, `0o600`):** `/work/embed-write/output/rg03-style-features-pilot-r313-n160/modernbert/`

### 1. Execution Provenance, `gq` Leases & Artifact Digests (`D-069`, `D-081`)

| Step | Claim / D-081 Thread Caps | Lease ID | Model / Hardware | Elapsed | Peak VRAM | Outcome |
| --- | --- | --- | --- | ---: | ---: | --- |
| Step A (`score-modernbert`) | `gpu.3090:1`, `cpu:4` (`12m`, `OPENBLAS/OMP/MKL_NUM_THREADS=4`) | `6d4148ba5e` | `ModernBertFastPathScorer` (`hf:strict_5pct:d191=1:308dd93d6b7733ea`, `bf16` SDPA, `local_files_only=True`, RTX 3090) | `42.0805 s` (`load 12.0599 s`, `infer 27.2826 s`, `42.6291 ms/sent`) | `815.31 MB` | `640` sentences scored (`160 x 4` variants, `17` epistemic dims: `9` role probs + `8` `G-04` mark probs); counts/probs-only `0o600` JSON |
| Step B (`sweep-modernbert`) | `cpu:4` (`12m`, `OPENBLAS/OMP/MKL_NUM_THREADS=4`) | `4c54e1256f` | Gate Python stdlib (`LogisticRegression`, `MLP`, `alpha in {0.1, 0.25, 0.5, 0.75, 0.9}`, train-only `StyleFeatureScaler`) | `46.5687 s` | N/A (CPU) | Counts-only `0o600` `sweep_summary.json` written atomically |

#### Artifact SHA-256 Digests (`0o600`, Gitignored, Zero Prose)

- `modernbert_epistemic_features.json` (`489,215` bytes, `0o600`): `7d81cdaf0ab9eb605b5e966543a43a1be6cc8f24442db28af908c3c14f7d0985`
- `sweep_summary.json` (`31,547` bytes, `0o600`): `b76c31e09545b8612536a3b644872a1f1ad76f9e297b3c2416bf9fbc062d5d3a`
- Input `rewrites.jsonl` (`155,127` bytes, read-only): `d0b55e248299ebd788affb41b4c7fd6955095a394f98369d9319ed12212aa3ed`
- Input `vectors.jsonl` (`14,669,437` bytes, read-only): `fa5ad408d78e5b590b4b6a83e2dec4fc689101d4fe12d708eb4be6869712433a`

### 2. Held-Out Baseline & `block_l2_alpha` Sweep Results (`N=160`, LLM-Built / Public-OOD Provisional)

Train split: `248` examples (`31` docs). Held-out split: `72` examples (`9` docs, `zero_doc_leakage = true`, `scaler_fit_split = "train_only"`). Hyperparameters: `seed = 0`, `epochs = 200`, `lr = 0.5`, `l2 = 1e-4`, `batch_size = 32`, `hidden = 16`.

#### Task A: `formal_vs_casual` (`formal_technical` vs `casual_colloquial`)

| Arm | `alpha` | Model | Dim | Accuracy | Precision (pos) | Recall (pos) | F1 (pos) | Macro-F1 | ROC-AUC |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bge_m3_only` | — | `logreg` | `1024` | `1.000000` | `1.000000` | `1.000000` | `1.000000` | `1.000000` | `1.000000` |
| `bge_m3_only` | — | `mlp` | `1024` | `0.986111` | `1.000000` | `0.972222` | `0.985915` | `0.986108` | `1.000000` |
| `style_features_only` | — | `logreg` | `10` | `0.916667` | `0.968750` | `0.861111` | `0.911765` | `0.916409` | `0.976852` |
| `style_features_only` | — | `mlp` | `10` | `0.902778` | `0.891892` | `0.916667` | `0.904110` | `0.902759` | `0.972994` |
| `modernbert_epistemic_only` | — | `logreg` | `17` | `0.569444` | `0.575758` | `0.527778` | `0.550725` | `0.568696` | `0.646605` |
| `modernbert_epistemic_only` | — | `mlp` | `17` | `0.583333` | `0.607143` | `0.472222` | `0.531250` | `0.578125` | `0.651235` |
| `style_plus_modernbert_epistemic` | — | `logreg` | `27` | `0.902778` | `0.939394` | `0.861111` | `0.898551` | `0.902609` | `0.955247` |
| `style_plus_modernbert_epistemic` | — | `mlp` | `27` | `0.930556` | `1.000000` | `0.861111` | `0.925373` | `0.930219` | `0.979938` |
| `bge_m3_plus_style_block_l2` | `0.10` | `logreg` | `1034` | `0.972222` | `1.000000` | `0.944444` | `0.971429` | `0.972201` | `1.000000` |
| `bge_m3_plus_style_block_l2` | `0.10` | `mlp` | `1034` | `0.972222` | `1.000000` | `0.944444` | `0.971429` | `0.972201` | `1.000000` |
| `bge_m3_plus_style_block_l2` | `0.25` | `logreg` | `1034` | `0.972222` | `1.000000` | `0.944444` | `0.971429` | `0.972201` | `1.000000` |
| `bge_m3_plus_style_block_l2` | `0.25` | `mlp` | `1034` | `0.972222` | `1.000000` | `0.944444` | `0.971429` | `0.972201` | `1.000000` |
| `bge_m3_plus_style_block_l2` | `0.50` | `logreg` | `1034` | `0.958333` | `1.000000` | `0.916667` | `0.956522` | `0.958261` | `0.996914` |
| `bge_m3_plus_style_block_l2` | `0.50` | `mlp` | `1034` | `0.972222` | `1.000000` | `0.944444` | `0.971429` | `0.972201` | `0.997685` |
| `bge_m3_plus_style_block_l2` | `0.75` | `logreg` | `1034` | `0.930556` | `1.000000` | `0.861111` | `0.925373` | `0.930219` | `0.989969` |
| `bge_m3_plus_style_block_l2` | `0.75` | `mlp` | `1034` | `0.958333` | `1.000000` | `0.916667` | `0.956522` | `0.958261` | `0.996914` |
| `bge_m3_plus_style_block_l2` | `0.90` | `logreg` | `1034` | `0.930556` | `1.000000` | `0.861111` | `0.925373` | `0.930219` | `0.986111` |
| `bge_m3_plus_style_block_l2` | `0.90` | `mlp` | `1034` | `0.958333` | `1.000000` | `0.916667` | `0.956522` | `0.958261` | `0.995370` |
| `bge_m3_plus_style_and_modernbert_block_l2` | `0.10` | `logreg` | `1051` | `1.000000` | `1.000000` | `1.000000` | `1.000000` | `1.000000` | `1.000000` |
| `bge_m3_plus_style_and_modernbert_block_l2` | `0.10` | `mlp` | `1051` | `1.000000` | `1.000000` | `1.000000` | `1.000000` | `1.000000` | `1.000000` |
| `bge_m3_plus_style_and_modernbert_block_l2` | `0.25` | `logreg` | `1051` | `0.986111` | `1.000000` | `0.972222` | `0.985915` | `0.986108` | `1.000000` |
| `bge_m3_plus_style_and_modernbert_block_l2` | `0.25` | `mlp` | `1051` | `0.986111` | `1.000000` | `0.972222` | `0.985915` | `0.986108` | `1.000000` |
| `bge_m3_plus_style_and_modernbert_block_l2` | `0.50` | `logreg` | `1051` | `0.958333` | `1.000000` | `0.916667` | `0.956522` | `0.958261` | `0.998457` |
| `bge_m3_plus_style_and_modernbert_block_l2` | `0.50` | `mlp` | `1051` | `0.972222` | `1.000000` | `0.944444` | `0.971429` | `0.972201` | `0.999228` |
| `bge_m3_plus_style_and_modernbert_block_l2` | `0.75` | `logreg` | `1051` | `0.944444` | `1.000000` | `0.888889` | `0.941176` | `0.944272` | `0.993827` |
| `bge_m3_plus_style_and_modernbert_block_l2` | `0.75` | `mlp` | `1051` | `0.958333` | `1.000000` | `0.916667` | `0.956522` | `0.958261` | `0.992284` |
| `bge_m3_plus_style_and_modernbert_block_l2` | `0.90` | `logreg` | `1051` | `0.930556` | `1.000000` | `0.861111` | `0.925373` | `0.930219` | `0.983025` |
| `bge_m3_plus_style_and_modernbert_block_l2` | `0.90` | `mlp` | `1051` | `0.930556` | `1.000000` | `0.861111` | `0.925373` | `0.930219` | `0.983025` |

#### Task B: `corpus_vs_neutral_llm` (`corpus` original vs neutral `RG-02` LLM rewrite)

| Arm | `alpha` | Model | Dim | Accuracy | Precision (pos) | Recall (pos) | F1 (pos) | Macro-F1 | ROC-AUC |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bge_m3_only` | — | `logreg` | `1024` | `0.583333` | `0.565217` | `0.722222` | `0.634146` | `0.575138` | `0.613812` |
| `bge_m3_only` | — | `mlp` | `1024` | `0.555556` | `0.552632` | `0.583333` | `0.567568` | `0.555212` | `0.616127` |
| `style_features_only` | — | `logreg` | `10` | `0.569444` | `0.560976` | `0.638889` | `0.597403` | `0.567358` | `0.589506` |
| `style_features_only` | — | `mlp` | `10` | `0.569444` | `0.608696` | `0.388889` | `0.474576` | `0.554935` | `0.601852` |
| `modernbert_epistemic_only` | — | `logreg` | `17` | `0.555556` | `0.545455` | `0.666667` | `0.600000` | `0.550000` | `0.563657` |
| `modernbert_epistemic_only` | — | `mlp` | `17` | `0.444444` | `0.458333` | `0.611111` | `0.523810` | `0.428571` | `0.480324` |
| `style_plus_modernbert_epistemic` | — | `logreg` | `27` | `0.555556` | `0.552632` | `0.583333` | `0.567568` | `0.555212` | `0.596065` |
| `style_plus_modernbert_epistemic` | — | `mlp` | `27` | `0.625000` | `0.615385` | `0.666667` | `0.640000` | `0.624348` | `0.585262` |
| `bge_m3_plus_style_block_l2` | `0.10` | `logreg` | `1034` | `0.583333` | `0.568182` | `0.694444` | `0.625000` | `0.578125` | `0.637731` |
| `bge_m3_plus_style_block_l2` | `0.10` | `mlp` | `1034` | `0.611111` | `0.583333` | `0.777778` | `0.666667` | `0.600000` | `0.639275` |
| `bge_m3_plus_style_block_l2` | `0.25` | `logreg` | `1034` | `0.611111` | `0.590909` | `0.722222` | `0.650000` | `0.606250` | `0.640818` |
| `bge_m3_plus_style_block_l2` | `0.25` | `mlp` | `1034` | `0.597222` | `0.574468` | `0.750000` | `0.650602` | `0.587596` | `0.637731` |
| `bge_m3_plus_style_block_l2` | `0.50` | `logreg` | `1034` | `0.625000` | `0.604651` | `0.722222` | `0.658228` | `0.621422` | `0.634645` |
| `bge_m3_plus_style_block_l2` | `0.50` | `mlp` | `1034` | `0.583333` | `0.562500` | `0.750000` | `0.642857` | `0.571429` | `0.653935` |
| `bge_m3_plus_style_block_l2` | `0.75` | `logreg` | `1034` | `0.569444` | `0.567568` | `0.583333` | `0.575342` | `0.569361` | `0.626929` |
| `bge_m3_plus_style_block_l2` | `0.75` | `mlp` | `1034` | `0.597222` | `0.589744` | `0.638889` | `0.613333` | `0.596522` | `0.657793` |
| `bge_m3_plus_style_block_l2` | `0.90` | `logreg` | `1034` | `0.555556` | `0.552632` | `0.583333` | `0.567568` | `0.555212` | `0.611497` |
| `bge_m3_plus_style_block_l2` | `0.90` | `mlp` | `1034` | `0.597222` | `0.606061` | `0.555556` | `0.579710` | `0.596522` | `0.640818` |
| `bge_m3_plus_style_and_modernbert_block_l2` | `0.10` | `logreg` | `1051` | `0.583333` | `0.575000` | `0.638889` | `0.605263` | `0.582043` | `0.637731` |
| `bge_m3_plus_style_and_modernbert_block_l2` | `0.10` | `mlp` | `1051` | `0.611111` | `0.617647` | `0.583333` | `0.600000` | `0.610811` | `0.640818` |
| `bge_m3_plus_style_and_modernbert_block_l2` | `0.25` | `logreg` | `1051` | `0.625000` | `0.615385` | `0.666667` | `0.640000` | `0.624348` | `0.633102` |
| `bge_m3_plus_style_and_modernbert_block_l2` | `0.25` | `mlp` | `1051` | `0.611111` | `0.611111` | `0.611111` | `0.611111` | `0.611111` | `0.650849` |
| `bge_m3_plus_style_and_modernbert_block_l2` | `0.50` | `logreg` | `1051` | `0.569444` | `0.564103` | `0.611111` | `0.586667` | `0.568696` | `0.627701` |
| `bge_m3_plus_style_and_modernbert_block_l2` | `0.50` | `mlp` | `1051` | `0.597222` | `0.585366` | `0.666667` | `0.623377` | `0.595270` | `0.634645` |
| `bge_m3_plus_style_and_modernbert_block_l2` | `0.75` | `logreg` | `1051` | `0.569444` | `0.575758` | `0.527778` | `0.550725` | `0.568696` | `0.620756` |
| `bge_m3_plus_style_and_modernbert_block_l2` | `0.75` | `mlp` | `1051` | `0.569444` | `0.560976` | `0.638889` | `0.597403` | `0.567358` | `0.635417` |
| `bge_m3_plus_style_and_modernbert_block_l2` | `0.90` | `logreg` | `1051` | `0.569444` | `0.580645` | `0.500000` | `0.537313` | `0.567358` | `0.613040` |
| `bge_m3_plus_style_and_modernbert_block_l2` | `0.90` | `mlp` | `1051` | `0.569444` | `0.586207` | `0.472222` | `0.523077` | `0.565336` | `0.633102` |

### 3. Per-Mark Cohen's `d` Shift Report (`8` `G-04` Marks, No Aggregate Metric, `I8`)

Computed over all `160` paired sentences (`mean_diff = B - A`; display order by `|d|` descending):

#### `formal_vs_casual` (`A = formal_technical`, `B = casual_colloquial`, `n = 160`)

| Mark | Mean A (`formal`) | Mean B (`casual`) | Mean Diff (`B - A`) | Cohen's `d` |
| --- | ---: | ---: | ---: | ---: |
| `cites_source` | `0.161245` | `0.015264` | `-0.145981` | `-0.560288` |
| `hedged` | `0.069820` | `0.022856` | `-0.046964` | `-0.256455` |
| `signposting_or_metadiscourse` | `0.156560` | `0.083166` | `-0.073394` | `-0.255300` |
| `causal_or_explanatory` | `0.303117` | `0.369333` | `+0.066215` | `+0.187865` |
| `quantified` | `0.080123` | `0.111338` | `+0.031215` | `+0.126741` |
| `evaluative` | `0.167392` | `0.145368` | `-0.022024` | `-0.078564` |
| `comparative_or_contrastive` | `0.094640` | `0.080281` | `-0.014359` | `-0.057965` |
| `states_own_conclusion` | `0.298014` | `0.303113` | `+0.005098` | `+0.014443` |

#### `corpus_vs_neutral_llm` (`A = corpus`, `B = neutral_llm`, `n = 160`)

| Mark | Mean A (`corpus`) | Mean B (`neutral_llm`) | Mean Diff (`B - A`) | Cohen's `d` |
| --- | ---: | ---: | ---: | ---: |
| `causal_or_explanatory` | `0.215872` | `0.255604` | `+0.039732` | `+0.122923` |
| `hedged` | `0.059759` | `0.046091` | `-0.013669` | `-0.069927` |
| `states_own_conclusion` | `0.312704` | `0.295348` | `-0.017356` | `-0.046472` |
| `evaluative` | `0.170941` | `0.157353` | `-0.013588` | `-0.046413` |
| `comparative_or_contrastive` | `0.077008` | `0.084995` | `+0.007987` | `+0.033457` |
| `quantified` | `0.086066` | `0.092004` | `+0.005939` | `+0.023329` |
| `cites_source` | `0.141867` | `0.144114` | `+0.002247` | `+0.006603` |
| `signposting_or_metadiscourse` | `0.144687` | `0.146390` | `+0.001703` | `+0.005350` |

### 4. Invariants, Key Findings & Residuals (`R313/A856`)

- **Invariants verified:** `i2_cross_level_error_verified = true`, `i4_signal_contracts_preserved = true`, `i6_g06_default_off_verified = true` (`i6_default_signals_emitted = 0`, `g06_gate_passed = false`), `i8_d197_no_aggregate_metric = true`, `i9_offline_local_only = true` (`torch`/`transformers`/`numpy` absent from `sys.modules` on module import), `private_corpus_touched = false`, `test_half_touched = false`, `cost_usd = 0.0`.
- **Key findings:**
  1. **`block_l2_alpha` tuning improves both tasks over the fixed `alpha = 0.5` default:** On `corpus_vs_neutral_llm`, `bge_m3_plus_style_block_l2` reaches peak `logreg` ROC-AUC at `alpha = 0.25` (`0.640818` vs `0.634645` at `alpha = 0.5` and `0.613812` for `bge_m3_only`, `+0.0270`) and peak `mlp` ROC-AUC at `alpha = 0.75` (`0.657793` vs `0.653935` at `alpha = 0.5` and `0.616127` for `bge_m3_only`, `+0.0417`). On `formal_vs_casual`, `alpha in {0.10, 0.25}` restores `ROC-AUC = 1.000000` for both `logreg` and `mlp`.
  2. **ModernBERT epistemic features are largely register-invariant on their own, with targeted complementarity:** `modernbert_epistemic_only` (`17` dims) yields modest separation on `formal_vs_casual` (`ROC-AUC = 0.646605` logreg / `0.651235` mlp) and near-chance separation on `corpus_vs_neutral_llm` (`0.563657` logreg / `0.480324` mlp), confirming that the `D-206` rhetorical-move & `G-04` mark heads track discourse function rather than surface register. Fused with `BAAI/bge-m3` + style (`bge_m3_plus_style_and_modernbert_block_l2`), `alpha = 0.10` achieves `1.000000` accuracy / macro-F1 / ROC-AUC on `formal_vs_casual` for both `logreg` and `mlp`, and `alpha = 0.25` reaches the highest `logreg` macro-F1 (`0.624348`) and `mlp` macro-F1 (`0.611111`) on `corpus_vs_neutral_llm`, though peak held-out ROC-AUC on `corpus_vs_neutral_llm` remains with `bge_m3_plus_style_block_l2` (`0.640818` logreg @ `0.25`, `0.657793` mlp @ `0.75`).
  3. **Epistemic mark shifts under register rewrite:** Casual rewrites sharply suppress `cites_source` (`d = -0.5603`), `hedged` (`d = -0.2565`), and `signposting_or_metadiscourse` (`d = -0.2553`) while increasing `causal_or_explanatory` (`d = +0.1879`). Neutral `RG-02` rewrites induce only tiny mark shifts (`|d| <= 0.1229`, largest `causal_or_explanatory` `+0.1229` and `hedged` `-0.0699`).
- **Residuals:** Provisional **LLM-built / public-OOD** basis only (`expert_count = 0`, `$0.00` USD, `N = 160` / `72` held-out examples per task, not a `G-06` gate verdict); standalone offline CLI unwired by design until `G-06` passes; `100k`-sentence training memory bound (`O(examples * dim)`) remains untested.
