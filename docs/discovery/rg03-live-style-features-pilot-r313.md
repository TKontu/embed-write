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
