# VF-01 Live Public-OOD Move-Preservation Check Pilot (R313 / A783)

- **Round / Assignment:** R313 / A783 (`VF-01-live-move-check-pilot`)
- **Date (UTC):** 2026-12-26
- **Basis:** **LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD, not a gate verdict for `G-02` or `G-05`)**.
- **Inputs (read-only public open-license OOD-01 data):**
  - `/work/embed-write/output/distill-r313/` (`40` public open-license OOD-01 documents; `9` held-out documents / `1,887` held-out sentences under `held_out_seed=0, held_out_fraction=0.2`; `BAAI/bge-m3` `1024`-dim vectors; LLM-built provisional move labels from `mv135p-r313-bundle:0ac18493de05`).
  - Fast CPU ONNX model: `/work/embed-write/output/distill-r313/r313-mlp-candidate.onnx` (SHA-256: `a1d84197fe4b57b05b650d22b5b3753804e0f10c07b0bd809df5ea8f92d91fd7`, `CPUExecutionProvider`, `intra_op_num_threads=1`).
  - `/work/embed-write/output/moves/mv136-r313/public.jsonl` (public open-license OOD-01 sentence texts; zero private corpus text, zero `test_half`).
- **Output artifact (counts-only, `0o600`, zero raw text):**
  - Path: `/work/embed-write/output/vf01-move-check-pilot-r313/summary.json`
  - SHA-256: `53ad7d8dd036cd3fe0c2e6473772e6b98e0f6f13848f6f025c441dc032200c99`

## Exact Command & Compute Lease (D-069, D-089, D-196)

```sh
/work/gpuqueue/bin/gq run -c llm=gemma-26b-gguf -e 12m -n "embed-write R313/A783 VF-01 live move-check pilot" -- bash -c '
  echo "GQ_MODEL=$GQ_MODEL"
  /work/embed-write/.venv/bin/python -m service.live_move_check_pilot run \
    --model "$GQ_MODEL" \
    --out /work/embed-write/output/vf01-move-check-pilot-r313; rc=$?
  /work/embed-write/.venv/bin/python /work/embed-write/scripts/llm_unload.py "$GQ_MODEL" --own-leases 1
  exit $rc'
```

- **gq lease ID:** `3c21845a91`
- **`$GQ_MODEL`:** `gemma-26b-gguf`
- **Unload outcome (D-089 / D-196):** `unloaded: c0.gemma-26b-gguf`
- **Wall-clock duration:** `37s` (`$0.00` USD)

## Stratified Held-Out Pair Selection (`30` pairs, `seed=42`)

- **Population:** `9` held-out public OOD-01 documents (`1,887` sentences) excluded from `r313-mlp-candidate.onnx` training (`held_out_seed=0, held_out_fraction=0.2`).
- **Pairs:** `15` `same_move` (`expected_preserved=True`) + `15` `cross_move` (`expected_preserved=False`), stratified across all `9` D-161 rhetorical moves (`1`–`2` per move for both `same_move` and `cross_move` intended moves).
- **Document separation:** `30 / 30` pairs drawn from distinct public documents (`original.document_id != candidate.document_id`).

## Two-Layer Move Preservation Results (`VF-01` / `LY-04` / `GE-04`)

All metrics below are **LLM-built / public-OOD provisional** (`expert_count = 0`, `$0.00` USD, evaluated against `mv135p-r313-bundle` provisional move labels, **not a `G-02` or `G-05` gate verdict**).

| Layer | Pairs | TP | FP | TN | FN | Accuracy | Precision | Recall | F1 | Same-Move Preserved | Cross-Move Not-Preserved | Ref Move Exact Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast ONNX (`r313-mlp-candidate.onnx`) | 30 | 5 | 1 | 14 | 10 | `0.6333` | `0.8333` | `0.3333` | `0.4762` | `0.3333` (`5/15`) | `0.9333` (`14/15`) | `0.3333` (`10/30`) |
| Confirmed Slow LLM (`gemma-26b-gguf`) | 30 | 10 | 1 | 14 | 5 | `0.8000` | `0.9091` | `0.6667` | `0.7692` | `0.6667` (`10/15`) | `0.9333` (`14/15`) | `0.5333` (`16/30`) |

### `LY-04` Reconciliation & Latency

- **Slow-layer reliability:** `30 / 30` pairs confirmed (`0` HTTP errors, `0` JSON parse errors, `0` provisional fallbacks).
- **Precedence (`LY-04`):** `confirmed` superseded `provisional` on all `30 / 30` pairs (`confirmed_supersedes_provisional_verified = true`) with zero confidence blending (`no_confidence_blending_verified = true`).
- **Fast/slow agreement (`layers_agree`):** `8 / 30` (`26.67%`). The low agreement rate reflects the fast MLP's lower recall on rare/stratified moves (`33.33%` exact match on the balanced 9-move sample) while the slow `gemma-26b-gguf` reviewer lifted move-preservation F1 by `+0.2930` (`0.4762` -> `0.7692`) and accuracy by `+16.67 pp` (`63.33%` -> `80.00%`).
- **Fast ONNX latency (`CPUExecutionProvider`, `intra_op_num_threads=1`, `30` pairs):**
  - Median: `0.3336 ms` | p95: `0.5271 ms` | Mean: `0.3983 ms` (min `0.2962 ms`, max `1.9432 ms`)
- **Slow local LLM latency (`gemma-26b-gguf` over RFC1918 `llama-swap`, `30` pairs):**
  - Median: `431.51 ms` | p95: `535.73 ms` | Mean: `712.40 ms` (min `328.77 ms`, max `8,919.07 ms` including cold model load on the first request)

## `VF-07` Verification Panel & `VF-09` Default Rerank Group

Exercised `service.verify_panel.build_full_panel`, `service.proposal_filter.filter_candidates`, and `service.proposal_rerank.rerank_filtered` on a `4`-candidate synthetic group constructed from evaluated pairs with the `2` not-preserved candidates placed first (indices `0, 1`) and the `2` preserved candidates placed last (indices `2, 3`):

- **`I6` gated panel check (`require_gate=True`):** `Move preserved` remained `status == "not_available"` on all `4 / 4` candidates.
- **`VF-08` filter (`G-08` default-OFF):** `gate_active == False`, `hidden_count == 0`.
- **`VF-09` default lexicographic rerank (`ordering_kind == "default"`, `criteria == ["move_preserved", "register_fit"]`, zero combined score per `I8`):**
  - Rank 1: candidate `3` (`move_preserved=True`, `move_confidence=1.0`, `layer="confirmed"`)
  - Rank 2: candidate `2` (`move_preserved=True`, `move_confidence=0.95`, `layer="confirmed"`)
  - Rank 3: candidate `0` (`move_preserved=False`, `move_confidence=0.95`, `layer="confirmed"`)
  - Rank 4: candidate `1` (`move_preserved=False`, `move_confidence=0.95`, `layer="confirmed"`)

## Invariant Compliance Summary

- **I2:** Fast ONNX inference passes `LevelVector(Level.SENTENCE, vec)` with `level="sentence"`; `scripts/lint_levels.py` clean.
- **I4 / LY-04:** Confirmed predictions supersede provisional while retaining both `fast` and `slow` predictions and `layers_agree` with zero confidence averaging.
- **I5:** Reporting-only; all figures explicitly labeled LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD).
- **I6:** `move_axis_entry(..., require_gate=True)` returned `status="not_available"` on `30 / 30` pairs with `0` fast calls and `0` slow calls; `G-02`, `G-05`, and `G-08` remain default-OFF.
- **I8 / D-197:** Zero aggregate/combined/composite score fields in code or `summary.json`; `scripts/lint_no_aggregate.py` clean.
- **I9:** Zero top-level heavy ML imports (`onnxruntime` imported lazily only in the fast-classifier loader); local loopback/RFC1918-only transport with proxies disabled and redirects refused; zero private corpus data read; counts-only `0o600` atomic JSON output with zero raw text.

## Residuals & Limits

1. **Not a `G-02` or `G-05` gate verdict:** All figures are **LLM-built / public-OOD provisional** (`expert_count = 0`, `$0.00` USD) evaluated against `mv135p-r313-bundle` provisional labels on public OOD-01 sentences. Gates `G-02` and `G-05` still require expert-labeled evaluation on the private corpus.
2. **Cross-document proxy pairs:** Same-move and cross-move pairs were formed from distinct held-out public documents rather than real rewrite proposals from the same paragraph; real rewrite candidates share high lexical overlap with the original sentence and may exhibit different fast/slow agreement rates.
3. **Cold-load tail latency:** The first slow-layer request absorbed model loading (`8,919 ms` max vs `431.5 ms` median steady-state).
4. **Unwired by design:** `service/live_move_check_pilot.py` is an offline pilot module unwired from the live proposal UI until `UX-01`/`UX-02` and gates `G-02`/`G-05` pass.
5. **Metadata memory scale:** `vectors.jsonl` is streamed keeping only `O(n_pairs)` vectors in memory, while `documents.jsonl` and `labels.jsonl` metadata maps remain `O(sentences)` in memory (`100k+`-sentence scale untested).

---

# VF-01 Two-Phase ModernBERT vs ONNX Move-Check Pilot (R313 / A858)

- **Round / Assignment:** R313 / A858 (`VF-01-modernbert-move-check-pilot`)
- **Date (UTC):** 2026-12-27
- **Basis:** **LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD, offline `I9`, `G-02`/`G-05`/`G-08` default-OFF `I6`, unwired by design, not a gate verdict)**.
- **Inputs (read-only public open-license OOD-01 data):**
  - `/work/embed-write/output/distill-r313/` (`40` public open-license OOD-01 documents; `9` held-out documents / `1,887` held-out sentences under `held_out_seed=0, held_out_fraction=0.2`; exact same `30` stratified pairs under `seed=42`, `15` `same_move` + `15` `cross_move`, `30/30` distinct documents).
  - Fast GPU ModernBERT model: `/work/embed-write/output/hf-rhetorical-moves-v1/` (`ModernBertFastPathScorer`, `model_version=hf:strict_5pct:d191=1:308dd93d6b7733ea`, `bf16` SDPA on CUDA, `local_files_only=True`).
  - Paired CPU ONNX baseline: `/work/embed-write/output/distill-r313/r313-mlp-candidate.onnx` (SHA-256: `a1d84197fe4b57b05b650d22b5b3753804e0f10c07b0bd809df5ea8f92d91fd7`, `CPUExecutionProvider`, `intra_op_num_threads=1`).
  - `/work/embed-write/output/moves/mv136-r313/public.jsonl` (public open-license OOD-01 sentence texts; zero private corpus text, zero `test_half`).
- **Output artifacts (predictions/counts-only, `0o600`, zero raw text):**
  - Phase 1 scores: `/work/embed-write/output/vf01-move-check-pilot-r313/modernbert/modernbert_fast_scores.json`
    - SHA-256: `0ad3dc4986d32157f8c9341d2e4bc3468f835c96b9f6525ebd1ed02d6a320dbc`
  - Phase 2 summary: `/work/embed-write/output/vf01-move-check-pilot-r313/modernbert/summary.json`
    - SHA-256: `31ecae74dbbfebc5e9aa1840b7088b2e92bc077a15978bc6b5b7bfc8e1dae12b`

## Exact Two-Phase Commands & Compute Leases (D-069, D-081, D-089, D-196)

### Step A — RTX 3090 `score-modernbert` (PyTorch `bf16` SDPA, zero LLM calls)

```sh
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:4 -e 6m -n "embed-write R313/A858 vf01 modernbert score" -- \
  env OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  /opt/venv/bin/python3 -m service.live_move_check_pilot score-modernbert \
  --out /work/embed-write/output/vf01-move-check-pilot-r313/modernbert
```

- **gq lease ID:** `78d951536b` (`gpu.3090:1 cpu:4`, `CUDA_VISIBLE_DEVICES=1`)
- **Thread caps (D-081):** `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`
- **Model load time:** `2.8481 s` | **Peak VRAM:** `777.38 MB`
- **Wall-clock duration:** `11m59s` total including queue wait (~`10 s` active execution)
- **Unload outcome:** n/a (direct PyTorch `gpu.3090:1`, no `llama-swap` model loaded)

### Step B — Live `llm=gemma-26b-gguf` Paired Evaluation (with in-lease unload)

```sh
/work/gpuqueue/bin/gq run -c llm=gemma-26b-gguf -e 8m -n "embed-write R313/A858 vf01 modernbert evaluate" -- bash -c '
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  /work/embed-write/.venv/bin/python -m service.live_move_check_pilot \
    --fast-classifier modernbert-hf \
    --modernbert-scores /work/embed-write/output/vf01-move-check-pilot-r313/modernbert/modernbert_fast_scores.json \
    --model "$GQ_MODEL" \
    --out /work/embed-write/output/vf01-move-check-pilot-r313/modernbert; rc=$?
  /work/embed-write/.venv/bin/python scripts/llm_unload.py "$GQ_MODEL" --own-leases 1
  exit $rc'
```

- **gq lease ID:** `07600bf0d8` (`llm=gemma-26b-gguf`)
- **`$GQ_MODEL`:** `gemma-26b-gguf`
- **Thread caps (D-081):** `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`
- **Unload outcome (D-089 / D-196):** `unloaded: c0.gemma-26b-gguf`
- **Wall-clock duration:** `54 s` (`$0.00` USD)

## Paired ModernBERT vs ONNX Move Preservation Results (`30` pairs, `seed=42`)

All metrics below are **LLM-built / public-OOD provisional** (`expert_count = 0`, `$0.00` USD, evaluated on the exact same `30` held-out public OOD-01 pairs and the exact same `30 / 30` live `gemma-26b-gguf` slow-layer verdicts; **not a `G-02` or `G-05` gate verdict**).

### Against Provisional Reference Labels (`mv135p-r313-bundle`)

| Layer | Pairs | TP | FP | TN | FN | Accuracy | Precision | Recall | F1 | Same-Move Preserved | Cross-Move Not-Preserved | Ref Move Exact Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast ModernBERT (`hf-rhetorical-moves-v1`) | 30 | 10 | 1 | 14 | 5 | `0.8000` | `0.9091` | `0.6667` | `0.7692` | `0.6667` (`10/15`) | `0.9333` (`14/15`) | `0.6333` (`19/30`) |
| Paired Fast ONNX (`r313-mlp-candidate.onnx`) | 30 | 5 | 1 | 14 | 10 | `0.6333` | `0.8333` | `0.3333` | `0.4762` | `0.3333` (`5/15`) | `0.9333` (`14/15`) | `0.3333` (`10/30`) |
| Confirmed Slow LLM (`gemma-26b-gguf`) | 30 | 10 | 1 | 14 | 5 | `0.8000` | `0.9091` | `0.6667` | `0.7692` | `0.6667` (`10/15`) | `0.9333` (`14/15`) | `0.5333` (`16/30`) |

### Paired `fast_vs_slow` Against Live `gemma-26b-gguf` Confirmed Verdicts (`30 / 30`)

| Fast Classifier | `layers_agree` | Slow Move Exact Match | Preservation Accuracy vs Slow | Preservation Precision vs Slow | Preservation Recall vs Slow | Preservation F1 vs Slow |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `modernbert-hf` (`bf16` SDPA) | `0.5667` (`17/30`) | `0.5667` (`17/30`) | `0.8000` (`24/30`) | `0.7273` | `0.7273` | `0.7273` (`TP=8, FP=3, TN=16, FN=3`) |
| `onnx` (`r313-mlp-candidate.onnx`) | `0.2667` (`8/30`) | `0.2667` (`8/30`) | `0.6333` (`19/30`) | `0.5000` | `0.2727` | `0.3529` (`TP=3, FP=3, TN=16, FN=8`) |
| **Delta (`modernbert - onnx`)** | **`+0.3000`** (`+9/30`) | **`+0.3000`** | **`+0.1667`** | **`+0.2273`** | **`+0.4545`** | **`+0.3743`** |

- **Fast ModernBERT vs ONNX move agreement:** `8 / 30` (`26.67%`).
- **`LY-04` reconciliation:** `30 / 30` confirmed (`0` HTTP errors, `0` parse errors, `0` provisional fallbacks), `confirmed_supersedes_provisional_verified = true`, `no_confidence_blending_verified = true`.
- **Latency comparison (`30` pairs):**
  - Fast ModernBERT (`bf16` SDPA, RTX 3090, `777.38 MB` peak VRAM): median `33.50 ms` | p95 `75.34 ms` | mean `38.79 ms` (min `23.40 ms`, max `83.80 ms`)
  - Fast ONNX (`CPUExecutionProvider`, `intra_op_num_threads=1`): median `0.34 ms` | p95 `0.45 ms` | mean `0.35 ms` (min `0.28 ms`, max `0.72 ms`)
  - Slow LLM (`gemma-26b-gguf`, local `llama-swap`): median `364.07 ms` | p95 `500.43 ms` | mean `1,427.26 ms` (min `322.03 ms`, max `32,120.93 ms` including cold load on first request)

## `VF-07` / `VF-09` / `I6` / `I8` / `I9` Verification

- **`I6` default-OFF:** `move_axis_entry(..., require_gate=True)` returned `status="not_available"` on `30 / 30` pairs with `0` fast calls and `0` slow calls; `build_full_panel(..., require_gate=True)` kept `Move preserved` at `status="not_available"` on `4 / 4` candidates; `filter_candidates` kept `G-08` `gate_active == False` (`hidden_count == 0`).
- **`VF-09` default lexicographic rerank:** `ordering_kind == "default"`, `criteria == ["move_preserved", "register_fit"]`, `preserved_ranked_before_not_preserved == true` (`ranked_order`: candidates `[3, 2, 0, 1]`, all `layer="confirmed"`).
- **`I8` / `D-197`:** Zero aggregate/combined/composite score fields in code or JSON artifacts (`scripts/lint_no_aggregate.py` clean).
- **`I9`:** Zero top-level heavy ML imports (`torch`, `transformers`, `numpy`, `onnxruntime` verified absent from `sys.modules` in a fresh Python process); `0o600` atomic predictions/counts-only JSON with zero raw sentence text; unwired by design.
