# VF-01 Same-Document Rewrite Move-Preservation Pilot (R313 / A805)

- **Round / Assignment:** R313 / A805 (`VF-01-same-doc-rewrite-move-check-pilot`)
- **Date (UTC):** 2026-12-26
- **Basis:** **LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD, not a `G-02` or `G-05` gate verdict)**.
- **Purpose:** Directly closes Residual #2 from `R313/A783` (`docs/discovery/vf01-live-move-check-pilot-r313.md`), which evaluated `service/move_check.py` on cross-document proxy pairs (`fast ONNX F1 = 0.4762`, `slow LLM F1 = 0.7692`, `layers_agree = 26.67%`). Here we evaluate `service/move_check.py` (`VF-01` / `LY-04` / `VF-07` / `VF-09`) on **30 same-document local-LLM rewrites** (`15` same-move rewrites + `15` shifted-move rewrites) generated from `15` held-out public OOD-01 sentences and embedded live on RTX 3090 `BAAI/bge-m3`.
- **Inputs (read-only public open-license OOD-01 data):**
  - `/work/embed-write/output/distill-r313/` (`40` public open-license OOD-01 documents; `9` held-out documents / `1,887` held-out sentences under `held_out_seed=0, held_out_fraction=0.2`; LLM-built provisional move labels from `mv135p-r313-bundle:0ac18493de05`).
  - Fast CPU ONNX model: `/work/embed-write/output/distill-r313/r313-mlp-candidate.onnx` (SHA-256: `a1d84197fe4b57b05b650d22b5b3753804e0f10c07b0bd809df5ea8f92d91fd7`, `CPUExecutionProvider`, `intra_op_num_threads=1`).
  - `/work/embed-write/output/moves/mv136-r313/public.jsonl` (public open-license OOD-01 sentence texts; zero private corpus text, zero `test_half`).
- **Output artifact (gitignored, counts-only, `0o600`, zero raw text):**
  - Path: `/work/embed-write/output/vf01-same-doc-rewrite-pilot-r313/summary.json`
  - SHA-256: `8e5d163a60efc26e656248bdd0cfedb16c71496c1100179626aff2f00f8d57e4`
  - Supporting gitignored `0o600` artifacts: `rewrites.jsonl` (SHA-256 `5591400ae4469dc5632561d89620400f142df555db71654de3ded65dbdf92848`), `rewrite_vectors.jsonl` (SHA-256 `356cefa400082c3fb15cf9950c315ff6139d17302b14721a1bfdb27877d28572`).

## Compute Leases & Exact Commands (D-069, D-089, D-196)

| Step | Subcommand | Claim | Lease ID | Model / Card | Duration | Unload / Peak VRAM |
| --- | --- | --- | --- | --- | ---: | --- |
| Step A | `generate` | `llm=gemma-26b-gguf` | `9d3013ebf7` | `$GQ_MODEL=gemma-26b-gguf` | `37s` | `unloaded: c0.gemma-26b-gguf` |
| Step B | `embed` | `gpu.3090:1` | `da729508bb` | `BAAI/bge-m3` (`bf16`, `1024`-dim, `NVIDIA GeForce RTX 3090`) | `25s` | `peak_vram_mb = 2243.72 MB` (`load_s = 7.0761`, `infer_s = 0.6961`) |
| Step C | `evaluate` | `llm=gemma-26b-gguf` | `ddfe1ad2ac` | `$GQ_MODEL=gemma-26b-gguf` | `27s` | `unloaded: c0.gemma-26b-gguf` |

Total cloud API cost: **`$0.00` USD**.

```sh
# Step A: generate 15 same-move + 15 shifted-move rewrites
/work/gpuqueue/bin/gq run -c llm=gemma-26b-gguf -e 12m -n "embed-write R313/A805 Step A generate same-doc rewrites" -- bash -c '
  echo "GQ_LEASE_ID=$GQ_LEASE_ID GQ_MODEL=$GQ_MODEL"
  /work/embed-write/.venv/bin/python -m service.live_move_rewrite_pilot generate \
    --model "$GQ_MODEL" \
    --out /work/embed-write/output/vf01-same-doc-rewrite-pilot-r313 \
    --lease-id "$GQ_LEASE_ID"; rc=$?
  /work/embed-write/.venv/bin/python /work/embed-write/scripts/llm_unload.py "$GQ_MODEL" --own-leases 1
  exit $rc'

# Step B: embed 15 originals + 30 rewrites live on RTX 3090 BAAI/bge-m3
/work/gpuqueue/bin/gq run -c gpu.3090:1 -e 5m -n "embed-write R313/A805 Step B embed BAAI/bge-m3" -- \
  /opt/venv/bin/python3 -m service.live_move_rewrite_pilot embed \
    --out /work/embed-write/output/vf01-same-doc-rewrite-pilot-r313

# Step C: evaluate CPU ONNX fast + slow local LLM via service/move_check.py
/work/gpuqueue/bin/gq run -c llm=gemma-26b-gguf -e 10m -n "embed-write R313/A805 Step C evaluate same-doc rewrites" -- bash -c '
  echo "GQ_MODEL=$GQ_MODEL"
  /work/embed-write/.venv/bin/python -m service.live_move_rewrite_pilot evaluate \
    --model "$GQ_MODEL" \
    --out /work/embed-write/output/vf01-same-doc-rewrite-pilot-r313; rc=$?
  /work/embed-write/.venv/bin/python /work/embed-write/scripts/llm_unload.py "$GQ_MODEL" --own-leases 1
  exit $rc'
```

## Rewrite Overlap & Non-Verbatim Compliance (`30` pairs from `15` held-out sentences)

- **Originals:** `15` held-out public OOD-01 sentences across all `9` held-out documents, stratified across all `9` `D-161` moves (`1`–`2` per move: `compare_or_contrast: 2`, `define_or_classify: 2`, `describe_method_or_procedure: 2`, `explain_mechanism_or_cause: 2`, `other: 1`, `propose_or_recommend: 1`, `provide_background_or_context: 2`, `report_finding_or_observation: 2`, `state_limitation_or_caveat: 1`).
- **Non-verbatim guard (`normalized != original_normalized` and `token_jaccard < 0.90`):** `30 / 30` passed on the first attempt (`retries_used = 0`).

| Condition | Count | Jaccard Min | Jaccard Median | Jaccard p75 | Jaccard Max | Jaccard Mean | BGE-M3 Cosine Median | BGE-M3 Cosine Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `same_move` (`expected_preserved=True`) | 15 | `0.1026` | `0.3429` | `0.4510` | `0.5714` | `0.3368` | `0.8433` | `0.8549` |
| `shifted_move` (`expected_preserved=False`) | 15 | `0.0625` | `0.4118` | `0.4819` | `0.6905` | `0.3925` | `0.8398` | `0.8076` |
| All rewrites | 30 | `0.0625` | `0.3718` | `0.4618` | `0.6905` | `0.3646` | `0.8416` | `0.8312` |

Both conditions maintain high semantic similarity to the original sentence (`median BGE-M3 cosine = 0.8433` for `same_move` and `0.8398` for `shifted_move`), confirming that the shifted-move candidates are genuinely on-topic same-sentence rewrites rather than unrelated cross-document sentences.

## Two-Layer Move Preservation Results vs `R313/A783` Cross-Doc Proxy Baseline

All metrics below are **LLM-built / public-OOD provisional** (`expert_count = 0`, `$0.00` USD, **not a `G-02` or `G-05` gate verdict**).

| Pilot / Layer | Pairs | TP | FP | TN | FN | Accuracy | Precision | Recall | F1 | Same-Move Preserved | Shifted/Cross Not-Preserved | Target/Ref Move Exact Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A805 Same-Doc Rewrites — Fast ONNX (`r313-mlp-candidate.onnx`)** | 30 | 8 | 1 | 14 | 7 | `0.7333` | `0.8889` | `0.5333` | **`0.6667`** | `0.5333` (`8/15`) | `0.9333` (`14/15`) | `0.5667` (`17/30`) |
| **A805 Same-Doc Rewrites — Confirmed Slow LLM (`gemma-26b-gguf`)** | 30 | 11 | 2 | 13 | 4 | `0.8000` | `0.8462` | `0.7333` | **`0.7857`** | `0.7333` (`11/15`) | `0.8667` (`13/15`) | `0.7667` (`23/30`) |
| A783 Cross-Doc Proxy — Fast ONNX (`r313-mlp-candidate.onnx`) | 30 | 5 | 1 | 14 | 10 | `0.6333` | `0.8333` | `0.3333` | `0.4762` | `0.3333` (`5/15`) | `0.9333` (`14/15`) | `0.3333` (`10/30`) |
| A783 Cross-Doc Proxy — Confirmed Slow LLM (`gemma-26b-gguf`) | 30 | 10 | 1 | 14 | 5 | `0.8000` | `0.9091` | `0.6667` | `0.7692` | `0.6667` (`10/15`) | `0.9333` (`14/15`) | `0.5333` (`16/30`) |

### Key Findings (Side-by-Side Delta vs `R313/A783`)

- **Fast ONNX improves substantially on same-document rewrites (`+0.1905` F1):** Fast CPU ONNX rose from `0.4762` F1 (A783 cross-doc proxy) to `0.6667` F1 (A805 same-doc rewrites), with recall rising `+20.00 pp` (`33.33%` -> `53.33%`) and target move exact match rising `+23.33 pp` (`33.33%` -> `56.67%`). Critically, despite high lexical/embedding overlap (`median cosine = 0.8398`), fast ONNX still rejected `14 / 15` (`93.33%`) shifted-move rewrites (only `1` false positive).
- **Slow LLM remains the stronger confirmer (`0.7857` F1, `+0.1190` F1 over fast ONNX):** Confirmed slow `gemma-26b-gguf` achieved `0.7857` F1 (`+0.0165` over A783's `0.7692`), lifting recall by `+20.00 pp` over fast ONNX (`53.33%` -> `73.33%`) and reaching `76.67%` (`23 / 30`) exact target-move match.
- **Fast/slow agreement (`layers_agree`) rose `+16.67 pp`:** Agreement increased from `26.67%` (`8 / 30`) in A783's cross-doc proxy to **`43.33%` (`13 / 30`)** on same-document rewrites (`40.00%` on `same_move`, `46.67%` on `shifted_move`).
- **Reliability & latency:**
  - `30 / 30` pairs confirmed (`0` HTTP errors, `0` JSON parse errors, `0` provisional fallbacks).
  - Fast CPU ONNX (`CPUExecutionProvider`, `intra_op_num_threads=1`): median `0.3303 ms`, p95 `2.1682 ms`, mean `0.6405 ms` (min `0.3158 ms`, max `6.2265 ms`).
  - Slow local LLM (`gemma-26b-gguf` over RFC1918 `llama-swap`): median `424.22 ms`, p95 `507.84 ms`, mean `742.97 ms` (min `371.07 ms`, max `9,968.97 ms` including cold model load on request #1).

## `VF-07` Verification Panel & `VF-09` Default Lexicographic Rerank

Exercised `service.verify_panel.build_full_panel`, `service.proposal_filter.filter_candidates`, and `service.proposal_rerank.rerank_filtered` on a `4`-candidate group from the evaluated rewrites with the `2` not-preserved candidates placed first (indices `0, 1`) and the `2` preserved candidates placed last (indices `2, 3`):

- **`I6` gated panel check (`require_gate=True`):** `Move preserved` remained `status == "not_available"` on `4 / 4` candidates.
- **`VF-08` filter (`G-08` default-OFF):** `gate_active == False`, `hidden_count == 0`.
- **`VF-09` default rerank (`ordering_kind == "default"`, `criteria == ["move_preserved", "register_fit"]`, zero aggregate score per `I8`/`D-197`):**
  - Rank 1: candidate `3` (`move_preserved=True`, `move_confidence=1.0`, `layer="confirmed"`)
  - Rank 2: candidate `2` (`move_preserved=True`, `move_confidence=0.95`, `layer="confirmed"`)
  - Rank 3: candidate `1` (`move_preserved=False`, `move_confidence=1.0`, `layer="confirmed"`)
  - Rank 4: candidate `0` (`move_preserved=False`, `move_confidence=0.85`, `layer="confirmed"`)

## Invariant Checks (`I2`, `I4`, `I6`, `I8`, `I9`, `D-197`)

- **I2:** Fast ONNX inference passes `LevelVector(Level.SENTENCE, vec)` with `level="sentence"`; `scripts/lint_levels.py` clean.
- **I4 / LY-04:** Confirmed predictions superseded provisional on `30 / 30` pairs (`confirmed_supersedes_provisional_verified = true`) with zero confidence blending (`no_confidence_blending_verified = true`).
- **I5:** Reporting-only; all figures explicitly labeled **LLM-built / public-OOD provisional** (`expert_count = 0`, `$0.00` USD).
- **I6:** `move_axis_entry(..., require_gate=True)` returned `status="not_available"` on `30 / 30` pairs with `0` fast calls and `0` slow calls; `G-02`, `G-05`, and `G-08` remain default-OFF.
- **I8 / D-197:** Zero aggregate/combined/composite score fields in code or `summary.json`; `scripts/lint_no_aggregate.py` clean.
- **I9:** Zero top-level ML/numpy imports (`torch`, `transformers`, `onnxruntime`, `numpy` imported lazily only inside loaders); local loopback/RFC1918 transport with proxies disabled, redirects refused, and `4 MiB` bounded response size; public-only input and non-tracked output guards; `0o600` atomic counts-only `summary.json` with zero raw text.

## Residuals & Limits

1. **Not a `G-02` or `G-05` gate verdict:** All figures are **LLM-built / public-OOD provisional** (`expert_count = 0`, `$0.00` USD) evaluated on `15` held-out public OOD-01 sentences (`30` rewrites) against `mv135p-r313-bundle` provisional labels. Gates `G-02` and `G-05` require expert-labeled evaluation on the private corpus.
2. **Same-model generator/reviewer coupling:** Both rewrite generation (Step A) and slow-layer move confirmation (Step C) used local `gemma-26b-gguf` (`$0.00` USD). While Step C classified each rewrite independently without seeing the original sentence or target move, cross-model slow review (e.g., an independent judge model or expert review) may yield different slow-layer recall and `layers_agree` rates.
3. **Small stratified sample (`n = 30` pairs):** Useful for closing Residual #2's directional question on high-overlap same-doc rewrites, but per-move confidence intervals remain wide (`1`–`2` originals per move).
4. **Cold-load tail latency:** Request #1 of each `llm=gemma-26b-gguf` lease absorbed model loading (`9.86 s` in Step A, `9.97 s` in Step C vs `424 ms` median steady-state in Step C).
5. **Unwired by design:** `service/live_move_rewrite_pilot.py` is an offline pilot CLI unwired from the live proposal UI until `UX-01`/`UX-02` and gates `G-02`/`G-05` pass.
