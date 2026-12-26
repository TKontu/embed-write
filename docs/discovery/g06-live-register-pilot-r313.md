# G-06 Live Public-OOD Register Profile Pilot (R313/A773)

- **Basis:** LLM-built / public-OOD provisional (no expert judgment, not a `G-06` gate verdict)
- **Expert count:** `0`
- **Cost (USD):** `$0.00` (100% local/offline compute under `gq` leases)
- **Private corpus / `test_half` touched:** None (`public.jsonl` + read-only `output/distill-r313/` only)
- **Gate / Flag status:** `G-06` remains `pending`; `register_fit` remains strictly gated **OFF** by default (`I6`)
- **Runner module:** `analysis/live_register_pilot.py` (`rewrite`, `embed`, `evaluate`)
- **Output directory (gitignored, `0o600`):** `/work/embed-write/output/g06-register-pilot-r313/`

## 1. Execution Provenance & `gq` Leases

| Stage | `gq` Lease ID | Claim / Caps | Model / Hardware | Elapsed | Unload / Notes |
| --- | --- | --- | --- | --- | --- |
| `rewrite` (RG-02 + GE-04) | `aa85a9fec5` | `llm=gemma-26b-gguf` (`15m`) | `gemma-26b-gguf` via local LAN llama-swap (`http://192.168.0.94:9292/v1`) | `76.70 s` | `unloaded: c0.gemma-26b-gguf` inside lease (`D-089`/`D-196`) |
| `embed` (BGE-M3) | `0bd9f5b79d` | `gpu.3090:1` (`5m`) | `BAAI/bge-m3` (`bf16`, CLS+L2, `1024`-dim, `local_files_only=True`, RTX 3090) | `4.67 s` (`4.08 s` load + `0.58 s` infer; peak VRAM `2347.95 MB`) | `159` accepted rewrites embedded |
| `evaluate` (RG-01..05) | `ba8184972a` | `cpu:4` (`5m`, `OPENBLAS/OMP/MKL_NUM_THREADS=4`) | Gate Python stdlib (`CorpusVsLLMClassifier`, `GenreRegisterProfile`, `FeatureReport`) | `5.80 s` | Counts-only `register_pilot_summary.json` written atomically (`0o600`) |

*(Note: an initial rewrite attempt under lease `636cc8620a` exited with `160` connection-refused errors against `127.0.0.1:9292` before resolving `LLAMASWAP_URL` from `/work/gpuqueue/.env`; `already unloaded: gemma-26b-gguf` was reported and no stale state remained.)*

### Artifact SHA-256 Digests

- `rewrites.jsonl` (`130,707` bytes, `0o600`): `7cb5de8773097a76558fd7be95e813f5636d1e5505f3469a6f5f24f0a07e81f5`
- `rewrite_vectors.jsonl` (`3,636,901` bytes, `0o600`): `959db2c74e65f6f09ff17afe8eee9421577e7263685806e94d18d91e52273a92`
- Read-only `distill-r313/labels.jsonl` (`1,601,194` bytes): `2b94cb4e3c09ce15721cf960c9a2c8dabfc32933a472d9999459bfeb0b423b94`
- Read-only `distill-r313/vectors.jsonl` (`172,939,275` bytes): `ae7a13b663a3c4b63b76a02efa0e6abc45ef2f935276c8b644e8734ab4e84381`

## 2. RG-02 Baseline-LLM Rewrite Acceptance (`gemma-26b-gguf`)

Deterministic sampling (`seed = 0`, `4` sentences per document across all `40` public OOD-01 documents in `public.jsonl`; all `160` present in `distill-r313/{labels,vectors}.jsonl`):

- **Total attempted:** `160`
- **Accepted (`status == "ok"`):** `159` (`99.38%`)
- **Rejected (`status == "rejected"`):** `1` (`0.63%`, reason: `missing_or_mismatched_source_numbers: 1`)
- **Errors (`status == "error"`):** `0`
- **Paired with both corpus and rewrite vectors:** `159`

## 3. RG-04 Surface Feature Shifts (No Aggregate Score, `I8`)

Computed by `compare_rewrite_features` over all `159` accepted `(corpus, baseline-LLM)` sentence pairs (`mean_diff = LLM - corpus`; display order by `|d|` descending, no verdict or combined score):

| Feature | Corpus Mean (Median) | LLM Mean (Median) | Mean Diff (LLM - Corpus) | Cohen's `d` |
| --- | ---: | ---: | ---: | ---: |
| `words` | `24.7547` (`21.0`) | `23.4403` (`21.0`) | `-1.3145` | `-0.1025` |
| `hedges` | `0.1069` (`0.0`) | `0.0818` (`0.0`) | `-0.0252` | `-0.0777` |
| `passive` | `0.3711` (`0.0`) | `0.3899` (`0.0`) | `+0.0189` | `+0.0264` |
| `connectives` | `0.0881` (`0.0`) | `0.0818` (`0.0`) | `-0.0063` | `-0.0216` |
| `numbers` | `0.4906` (`0.0`) | `0.4906` (`0.0`) | `0.0000` | `0.0000` |

Exact `0.0000` shift on `numbers` confirms the `RG-02` / `SP-04` numeric-consistency filter across all accepted pairs.

## 4. RG-01 / RG-05 Genre Register Profile & Style-Distance Separation

- **Document split (`split_by_document`, `seed = 0`, `held_out_fraction = 0.2`):** `31` train documents, `9` held-out documents (`zero_doc_leakage = true`), `36` held-out sentence pairs, `0` unknown moves skipped.
- **Moves in profile:** `9` (`6` with `document_support >= 5`; `3` below `min_support = 5`: `compare_or_contrast` = 2, `other` = 2, `state_limitation_or_caveat` = 4).
- **Held-out cosine style distance to per-move corpus centroid (`BAAI/bge-m3`, `1024`-dim, sentence level `I2`):**
  - **Corpus (`n = 36`):** mean `0.373131`, median `0.372368`, std `0.065972` (min `0.240529`, max `0.545428`)
  - **Baseline-LLM (`n = 36`):** mean `0.379686`, median `0.379192`, std `0.063620` (min `0.257393`, max `0.529858`)
  - **Separation (LLM - corpus):** mean diff `+0.006555`, Cohen's `d = +0.101147`
- **`I6` default-OFF check:** `emit_register_signal` returned `None` for all `72` held-out assessments (`0` signals emitted under `default_flags()`).

## 5. RG-03 Corpus-vs-LLM Binary Classifier (`logreg` vs `mlp`)

Trained via `to_register_examples` (`I2` sentence-level enforced) on `246` train examples (`31` docs) and evaluated on `72` held-out examples (`9` docs: `36` corpus, `36` LLM; `zero_doc_leakage = true`):

| Model | Fit Time | Accuracy | Precision (LLM) | Recall (LLM) | F1 (LLM) | Macro-F1 | ROC-AUC | Default-OFF Emitted (`I6`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `logreg` | `0.4368 s` | `0.5556` | `0.5400` | `0.7500` | `0.6279` | `0.5381` | `0.6134` | `0` (verified) |
| `mlp` | `0.6151 s` | `0.5556` | `0.5400` | `0.7500` | `0.6279` | `0.5381` | `0.6049` | `0` (verified) |

## 6. Key Findings & Residuals

1. **End-to-end offline pipeline verified:** `RG-01`..`RG-05` and `GE-04` execute cleanly end-to-end on real local hardware (`gemma-26b-gguf` + `BAAI/bge-m3` + stdlib classifiers) with zero remote calls (`I9`), zero raw text in summary artifacts, `0o600` atomic outputs, and `register_fit` strictly gated OFF (`I6`).
2. **Weak separation on semantic `BAAI/bge-m3` embeddings:** On `159` content-controlled rewrites of public academic OOD-01 sentences, both arms achieve only small above-chance separation (`RG-01/RG-05` distance `d = +0.101`; `RG-03` held-out ROC-AUC `0.613`/`0.605`, macro-F1 `0.538`). Because `BAAI/bge-m3` is primarily a semantic encoder and `RG-02` holds content constant, this pilot provides empirical motivation to evaluate dedicated style embeddings and/or surface-feature + embedding combinations before attempting `G-06`.
3. **Residuals:**
   - **Provisional public-OOD basis only:** `expert_count = 0`; does not satisfy `G-06`, which requires private-corpus evaluation and expert review.
   - **Sample size & move support:** `159` sentences across `40` public OOD docs leaves `3` of `9` moves below `min_support = 5` in the `31`-doc train split.
   - **Scale bound:** `CorpusVsLLMClassifier.fit` retains training vectors in memory (`O(examples * dim)`, inherited from `PT-02`); 100k-sentence scale bound remains untested.
   - **Local gateway resolution:** Live runs on this host target `LLAMASWAP_URL` (`http://192.168.0.94:9292/v1`) from `/work/gpuqueue/.env` via `LLMClient` with a local/LAN-only host allowlist (`I9`).
