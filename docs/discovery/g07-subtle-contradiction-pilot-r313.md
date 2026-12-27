# SP-03 Subtle Contradiction Support-Mapping Pilot: LLM vs DeBERTa-NLI (R313 / A807)

- **Round / Assignment:** R313 / A807 (`SP-03-subtle-contradiction-support-pilot`)
- **Date (UTC):** 2026-12-26
- **Closes:** `R313/A775` (`PR #1860`, `docs/discovery/g07-live-support-pilot-r313.md`) Residual #4 ("real-world subtle contradictions (entity swaps, negation, scope shifts) are untested here").
- **Basis:** **LLM-built / public-OOD synthetic-perturbation provisional** (`expert_count = 0`, `$0.00` USD, **not a `G-07` gate verdict**).
- **Inputs (read-only, public open-license OOD-01 only; zero private corpus text, zero `test_half`):**
  - `/work/embed-write/output/distill-r313/{documents,labels}.jsonl`
  - `/work/embed-write/output/moves/mv136-r313/public.jsonl`
- **Output artifacts (`0o600`, outside git):**
  - Unified counts-only summary (zero raw text): `/work/embed-write/output/g07-subtle-contradiction-pilot-r313/summary.json`
  - `summary.json` SHA-256: `7f4b31be072b0346c98c333ad30ca0d1ee6df95813e7ad0846fbe5daa5555841`
  - Private/scratch generated pair set (`0o600`, outside git): `/work/embed-write/output/g07-subtle-contradiction-pilot-r313/pairs.jsonl` (SHA-256: `b0d7efb0e69d17e889c2a7de1b364ad0f090e7a7aa6f8e239fbfa2feb8585740`, `pairs_sha256_match = true`)

## Exact Commands & Compute Leases (D-069, D-081, D-089, D-196)

### Step A — Pair Generation + Slow-Layer `SP-03` LLM (`llm=gemma-26b-gguf`)

```sh
/work/gpuqueue/bin/gq run -c llm=gemma-26b-gguf -e 15m -n "embed-write R313/A807 SP-03 subtle LLM" -- bash -c '
  echo "GQ_MODEL=$GQ_MODEL"
  /work/embed-write/.venv/bin/python -m analysis.live_support_subtle_pilot run-llm --model "$GQ_MODEL" --out /work/embed-write/output/g07-subtle-contradiction-pilot-r313
  rc=$?
  python3 /work/embed-write/scripts/llm_unload.py "$GQ_MODEL" --own-leases 1
  exit $rc'
```

- **gq lease ID:** `459f0f445c`
- **`$GQ_MODEL`:** `gemma-26b-gguf`
- **Unload outcome (D-089 / D-196):** `unloaded: c0.gemma-26b-gguf` (`gq status` confirmed `llama-swap models: none loaded`)
- **Wall-clock duration:** `1m50s` (`$0.00` USD; scoring wall time `70.0585 s` for 80 pairs)

### Step B — Batched RTX 3090 DeBERTa-NLI (`gpu.3090:1`, `fp16`)

```sh
/work/gpuqueue/bin/gq run -c gpu.3090:1 -e 10m -n "embed-write R313/A807 SP-03 subtle NLI" -- \
  env OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  /opt/venv/bin/python3 -m analysis.live_support_subtle_pilot score-nli \
  --out /work/embed-write/output/g07-subtle-contradiction-pilot-r313
```

- **gq lease ID:** `aa4238633a` (`gpu.3090:1`, `CUDA_VISIBLE_DEVICES=1`, `NVIDIA GeForce RTX 3090`)
- **Thread cap (D-081):** `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`
- **Model / precision:** `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, `fp16`, `batch_size = 32`, `local_files_only = True`, `HF_HUB_OFFLINE = 1`
- **Load / Inference / Peak VRAM:** load `2.1639 s`, inference `1,040.70 ms` total (`13.01 ms/pair` amortized), peak VRAM `1,305.59 MiB`
- **Unload outcome:** `n/a (direct PyTorch gpu.3090:1, no llama-swap model loaded)`
- **Wall-clock duration:** `15s` (`$0.00` USD)

## Controlled Evaluation Set (`80` Pairs from `20` Public OOD-01 Claims)

- **Sampling:** `20` public open-license OOD-01 claim sentences (`1` per distinct document, deterministic `seed = 42`, targeting `DEFAULT_PILOT_CLAIM_MOVES`, length `60..360` chars).
- **Non-verbatim & balanced:** `4` categories x `20` claims = `80` pairs (`20` `entailed_paraphrase`, `20` `negation_contradiction`, `20` `entity_or_qualifier_swap`, `20` `scope_shift`); every claim passes normalized non-verbatim check against its evidence sentence and mutual distinctness across categories.
- **Generation source breakdown (`gemma-26b-gguf` vs deterministic fallback):**
  - `entailed_paraphrase`: `18` LLM / `2` fallback
  - `negation_contradiction`: `20` LLM / `0` fallback
  - `entity_or_qualifier_swap`: `15` LLM / `5` fallback
  - `scope_shift`: `17` LLM / `3` fallback
  - **Total:** `70 / 80` LLM-generated, `10 / 80` deterministic fallback (`1,281.48 ms` median generation call latency per 4-variant sentence).

## Results: `SP-03` `llm=gemma-26b-gguf` vs Batched RTX 3090 `DeBERTa-v3-large` NLI

### Per-Category Label Breakdown (`80` Pairs, `0` Parse Errors)

| Category | Expected | Pairs | LLM `entails` / `neutral` / `contradicts` | DeBERTa-NLI `entails` / `neutral` / `contradicts` |
| --- | --- | ---: | :---: | :---: |
| `entailed_paraphrase` | entailed | 20 | `20` / `0` / `0` | `17` / `2` / `1` |
| `negation_contradiction` | contradicts | 20 | `0` / `0` / `20` | `1` / `0` / `19` |
| `entity_or_qualifier_swap` | contradicts | 20 | `0` / `2` / `18` | `1` / `6` / `13` |
| `scope_shift` | contradicts | 20 | `0` / `0` / `20` | `1` / `9` / `10` |

### Summary Comparison Table (Separate Axes per `I8` / `D-197` — Zero Aggregate Score)

| Metric | `SP-03` `gemma-26b-gguf` | RTX 3090 `DeBERTa-v3-large` (`fp16`, bs=32) | Delta (`LLM - NLI`) / Speedup |
| --- | ---: | ---: | ---: |
| `negation_contradiction` recall | **1.0000** (`20/20`) | 0.9500 (`19/20`) | `+0.0500` |
| `entity_or_qualifier_swap` recall | **0.9000** (`18/20`) | 0.6500 (`13/20`) | `+0.2500` |
| `scope_shift` recall | **1.0000** (`20/20`) | 0.5000 (`10/20`) | `+0.5000` |
| Overall contradiction recall (`60` pairs) | **0.9667** (`58/60`) | 0.7000 (`42/60`) | `+0.2667` |
| `entailed_paraphrase` recall (`20` pairs) | **1.0000** (`20/20`) | 0.8500 (`17/20`) | `+0.1500` |
| `entailed_paraphrase` false-contradiction rate | **0.0000** (`0/20`) | 0.0500 (`1/20`) | `-0.0500` |
| AUROC (`contradiction_prob`, contra vs entailed) | **0.9846** | 0.9750 | `+0.0096` |
| F1 (`label == "contradicts"`, contra vs entailed) | **0.9831** | 0.8155 | `+0.1675` |
| AUROC (`entailment_prob`, entailed vs contra) | **1.0000** | 0.9858 | `+0.0142` |
| F1 (`label == "entails"`, entailed vs contra) | **1.0000** | 0.8500 | `+0.1500` |
| Parse error rate | `0.0000` (`0/80`) | `0.0000` (`0/80`) | `0.0000` |
| Median latency (ms/pair) | `886.54` (p95 `1,085.73`) | **`13.01`** (amortized batch) | **68.15x faster (NLI)** |

- **`SP-04` deterministic numeric consistency (reported separately per `I8`):** flagged `2/20` `entailed_paraphrase`, `1/20` `entity_or_qualifier_swap`, `1/20` `negation_contradiction`, `1/20` `scope_shift` (note: this pilot tests non-numeric subtle contradictions rather than numeric conflicts; the `2` entailed paraphrase flags reflect LLM paraphrase number-format drift).

### Key Takeaways

1. **Speed vs subtle-contradiction recall tradeoff:** Batched RTX 3090 `DeBERTa-v3-large` (`fp16`) is **68.15x faster** per pair (`13.01 ms/pair` vs `886.54 ms/pair` median) and matches the LLM closely on explicit negation (`95%` vs `100%`), with strong probability ranking (`0.9750` AUROC).
2. **Where DeBERTa-NLI loses argmax recall:** On `scope_shift` (`50%` recall, `9/20` labeled `neutral`) and `entity_or_qualifier_swap` (`65%` recall, `6/20` labeled `neutral`), DeBERTa-NLI frequently assigns the modal label to `neutral` rather than `contradicts`, whereas `SP-03` `gemma-26b-gguf` achieves `100%` (`20/20`) on `scope_shift` and `90%` (`18/20`) on `entity_or_qualifier_swap` (`0%` false-contradiction rate on entailed paraphrases).
3. **Implication for future `SP-03` slow-layer design (provisional, pre-`G-07`):** Because DeBERTa-NLI maintains `0.9750` AUROC at `13 ms/pair` while failing mainly by predicting `neutral` on subtle scope/entity shifts, a two-stage slow-layer cascade (fast DeBERTa-NLI screen + LLM escalation on `neutral` or borderline contradiction probability) is a promising candidate to evaluate on real expert-annotated `G-07` pairs.

## Invariant Compliance Summary

- **I2:** Same-level `"sentence"` scope only; `scripts/lint_levels.py` clean.
- **I4:** Opt-in confirmed `Signal` objects (`60` for LLM, `63` for DeBERTa-NLI) passed 100% provenance validation (`confidence` in `[0, 1]`, non-empty `method_ref`, `layer="confirmed"`, UTC `computed_at`).
- **I6:** `default_flags()["support"].enabled == False`; `emit_confirmed_support_signals(..., flags=default_flags())` emitted **`0` signals** for both LLM and NLI; `G-07` remains pending and default-OFF.
- **I8 / D-197:** Zero aggregate/combined score keys in `summary.json` or code; `SP-04` numeric checks kept strictly separate from NLI/LLM entailment; `scripts/lint_no_aggregate.py` clean.
- **I9:** Zero top-level `torch`/`transformers`/`numpy`/`scipy`/`sklearn`/`lmdb` imports in `analysis/live_support_subtle_pilot.py`; local loopback/RFC1918 gateway only (`no proxies`, `no redirects`) and `local_files_only=True` + `HF_HUB_OFFLINE=1` for DeBERTa-NLI.
- **BM-02:** `analysis/retrieval.py` untouched; candidate retrieval remains BGE-M3 cosine only.

## Residuals

1. **Not a `G-07` gate verdict:** All numbers are **LLM-built / public-OOD synthetic-perturbation provisional** (`expert_count = 0`, `$0.00` USD). Gate `G-07` still requires expert-labeled corpus evaluation.
2. **Generator-evaluator model sharing bias:** `gemma-26b-gguf` generated `70 / 80` pairs (`10 / 80` used deterministic fallbacks) and also served as the slow-layer LLM evaluator, which may inflate `gemma-26b-gguf` recall relative to an independent cross-family generator or human-authored subtle contradictions.
3. **Deterministic fallback artifacts (`10 / 80`):** Fallback strings (`2` entailed, `5` entity swap, `3` scope shift) use explicit templates that are easier for both models than natural subtle edits; natural subtle contradiction difficulty should be re-measured on expert-written pairs.
4. **Unwired by design:** `analysis/live_support_subtle_pilot.py` is an offline pilot entrypoint and remains unwired from `service/` and the desktop editor shell until `G-07` passes.
5. **Runtime environment split:** Step B (`score-nli`) used `/opt/venv/bin/python3` (which includes `torch` + `transformers`), whereas `/work/embed-write/.venv/bin/python` omits `torch` and ran Step A and unit tests.

---

## Follow-Up: Bidirectional NLI & Two-Stage NLI→LLM Cascade (`R313 / A864`)

- **Round / Assignment:** R313 / A864 (`SP-03-subtle-nli-bidir-cascade-pilot`)
- **Date (UTC):** 2026-12-27
- **Evaluates:** Takeaway #3 above (two-stage DeBERTa-NLI screen + local LLM escalation) and bidirectional NLI (`evidence -> claim` and `claim -> evidence`) over the **unchanged** `80` public OOD-01 pairs in `/work/embed-write/output/g07-subtle-contradiction-pilot-r313/pairs.jsonl` (SHA-256 `b0d7efb0e69d17e889c2a7de1b364ad0f090e7a7aa6f8e239fbfa2feb8585740`, `pairs_sha256_match = true`).
- **Basis:** **LLM-built / public-OOD synthetic-perturbation provisional** (`expert_count = 0`, `$0.00` USD, offline `I9`, `G-07` default-OFF `I6`, **not a `G-07` gate verdict**).
- **Output artifacts (`0o600`, counts-only, zero raw prose, outside git):**
  - `/work/embed-write/output/g07-subtle-contradiction-pilot-r313/cascade/bidir_nli_scores.json` — SHA-256: `6e9fcd940468934a548b6130ca130f2045c2629745f36b3c74bc94450ae91b58`
  - `/work/embed-write/output/g07-subtle-contradiction-pilot-r313/cascade/cascade_summary.json` — SHA-256: `fdac84b91901c6ca0e21441f2db8a51ca7e2326a7680ad988b1f74a519c5f9fe`

### Exact Commands & Compute Leases (D-069, D-081, D-089, D-196)

#### Step A — Batched RTX 3090 Bidirectional DeBERTa-NLI (`gpu.3090:1`, `cpu:4`, `fp16`)

```sh
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:4 -e 10m -n "embed-write R313/A864 sp03 bidir nli" -- \
  env OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 \
  /opt/venv/bin/python3 -m analysis.live_support_subtle_pilot score-bidir-nli \
    --pairs /work/embed-write/output/g07-subtle-contradiction-pilot-r313/pairs.jsonl \
    --out /work/embed-write/output/g07-subtle-contradiction-pilot-r313/cascade
```

- **gq lease ID:** `2cc7b16748` (`gpu.3090:1`, `cpu:4`, `CUDA_VISIBLE_DEVICES=0`, `NVIDIA GeForce RTX 3090`)
- **Thread cap (D-081):** `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`
- **Model / precision:** `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, `fp16`, `batch_size = 32`, `local_files_only = True`, `HF_HUB_OFFLINE = 1`
- **Load / Inference / Peak VRAM:** load `3.0639 s`, forward `1,248.70 ms` (`15.61 ms/pair`), reverse `861.79 ms` (`10.77 ms/pair`), bidirectional total `2,110.50 ms` (`26.38 ms/pair`), peak VRAM `1,305.59 MiB`
- **Unload outcome:** `n/a (direct PyTorch gpu.3090:1, no llama-swap model loaded)`

#### Step B — Deduplicated Two-Stage Cascade LLM Evaluation (`llm=gemma-26b-gguf`)

```sh
/work/gpuqueue/bin/gq run -c llm=gemma-26b-gguf -e 10m -n "embed-write R313/A864 sp03 cascade llm" -- bash -c '
  echo "GQ_MODEL=$GQ_MODEL"
  /work/embed-write/.venv/bin/python -m analysis.live_support_subtle_pilot eval-cascade \
    --pairs /work/embed-write/output/g07-subtle-contradiction-pilot-r313/pairs.jsonl \
    --bidir-scores /work/embed-write/output/g07-subtle-contradiction-pilot-r313/cascade/bidir_nli_scores.json \
    --model "$GQ_MODEL" \
    --out /work/embed-write/output/g07-subtle-contradiction-pilot-r313/cascade
  rc=$?
  python3 /work/embed-write/scripts/llm_unload.py "$GQ_MODEL" --own-leases 1
  exit $rc'
```

- **gq lease ID:** `e16213799f` (`llm=gemma-26b-gguf`, `$GQ_MODEL=gemma-26b-gguf`)
- **Unique LLM calls (union deduplicated across Arms 3–5):** `23 / 80` pairs (`0` parse errors; `55.946 s` total LLM wall time, including `~35.7 s` cold model load on the first request)
- **Unload outcome (D-089 / D-196):** `unloaded: c0.gemma-26b-gguf` (`gq status` confirmed `llama-swap models: none loaded`)

### Arm Comparison Table (`80` Pairs, `0` Parse Errors, Separate Axes per `I8` / `D-197`)

| Arm | LLM Esc. (`n/80`, `%`) | `entailed` Rec. | `negation` Rec. | `entity_swap` Rec. | `scope_shift` Rec. | Overall Contra Rec. | Entailed False-Contra | Contra F1 | Entail F1 | Amortized ms/pair | Speedup vs A807 LLM (`886.54 ms`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `unidir_nli` | `0` (`0.0%`) | `0.8500` | `0.9500` | `0.6500` | `0.5000` | `0.7000` (`42/60`) | `0.0500` | `0.8155` | `0.8500` | `15.61` | `56.80x` |
| `bidir_nli_veto_0.30` | `0` (`0.0%`) | `0.6500` | `1.0000` | `0.7000` | `0.5000` | `0.7333` (`44/60`) | `0.0500` | `0.8381` | `0.7429` | `26.38` | `33.60x` |
| `bidir_nli_veto_0.50` | `0` (`0.0%`) | `0.6500` | `1.0000` | `0.7000` | `0.5000` | `0.7333` (`44/60`) | `0.0500` | `0.8381` | `0.7429` | `26.38` | `33.60x` |
| `bidir_nli_veto_0.70` | `0` (`0.0%`) | `0.6500` | `1.0000` | `0.6500` | `0.5000` | `0.7167` (`43/60`) | `0.0000` | `0.8350` | `0.7429` | `26.38` | `33.60x` |
| `cascade_unidir_neutral_to_llm` | `17` (`21.25%`) | `0.9500` | `0.9500` | `0.8500` | `0.9500` | `0.9167` (`55/60`) | `0.0500` | `0.9483` | `0.9048` | `645.99`* | `1.37x`* |
| `cascade_unidir_neutral_or_borderline_to_llm` | `19` (`23.75%`) | **`1.0000`** | **`1.0000`** | `0.8500` | `0.9500` | `0.9333` (`56/60`) | **`0.0000`** | `0.9655` | **`0.9524`** | `668.85`* | `1.33x`* |
| `cascade_bidir_neutral_to_llm` | `20` (`25.00%`) | `0.9500` | **`1.0000`** | **`0.9000`** | `0.9500` | **`0.9500`** (`57/60`) | `0.0500` | **`0.9661`** | `0.9268` | `689.36`* | `1.29x`* |

\*Observed amortized ms/pair includes the `35,669.51 ms` cold `llama-swap` model load on the first escalated request; warm escalated requests had `p95 = 1,040.46 ms` (so warm steady-state cascade latency at `21.25%–25.00%` escalation is `~4x` faster than full-LLM).

### Per-Category Label Breakdown (`entails` / `neutral` / `contradicts`, `0` Parse Errors)

| Arm | `entailed_paraphrase` (20) | `negation_contradiction` (20) | `entity_or_qualifier_swap` (20) | `scope_shift` (20) |
| --- | :---: | :---: | :---: | :---: |
| `unidir_nli` | `17` / `2` / `1` | `1` / `0` / `19` | `1` / `6` / `13` | `1` / `9` / `10` |
| `bidir_nli_veto_0.30` | `13` / `6` / `1` | `0` / `0` / `20` | `1` / `5` / `14` | `1` / `9` / `10` |
| `bidir_nli_veto_0.50` | `13` / `6` / `1` | `0` / `0` / `20` | `1` / `5` / `14` | `1` / `9` / `10` |
| `bidir_nli_veto_0.70` | `13` / `7` / `0` | `0` / `0` / `20` | `1` / `6` / `13` | `1` / `9` / `10` |
| `cascade_unidir_neutral_to_llm` | `19` / `0` / `1` | `1` / `0` / `19` | `1` / `2` / `17` | `1` / `0` / `19` |
| `cascade_unidir_neutral_or_borderline_to_llm` | `20` / `0` / `0` | `0` / `0` / `20` | `1` / `2` / `17` | `1` / `0` / `19` |
| `cascade_bidir_neutral_to_llm` | `19` / `0` / `1` | `0` / `0` / `20` | `1` / `1` / `18` | `1` / `0` / `19` |

### Key Takeaways & Residuals (`R313 / A864`)

1. **Pure bidirectional NLI (`0` LLM calls):** Recovers `+1` negation (`20/20`) and `+1` entity swap (`14/20`) at `veto=0.30/0.50` (`0.7333` overall contradiction recall vs `0.7000` unidir), and eliminates the entailed false-contradiction at `veto=0.70`, but cannot resolve `scope_shift` (`0.5000` across all vetoes) and moves `4` entailed paraphrases to `neutral` when requiring mutual entailment.
2. **Two-stage NLI→LLM cascades close almost the entire gap to full-LLM while skipping `75%–79%` of LLM calls:**
   - Escalating only forward `neutral` or borderline (`0.15 <= fwd_contra < 0.70`) pairs (`19/80 = 23.75%`) lifts overall contradiction recall from `0.7000` to `0.9333` (`scope_shift` `0.50 -> 0.95`), achieves `1.0000` entailed paraphrase recall with `0.0000` false-contradiction rate, and reaches `0.9655` contradiction F1 (`0.9524` entailment F1).
   - Escalating bidirectional (`veto=0.50`) `neutral` pairs (`20/80 = 25.00%`) achieves the highest overall contradiction recall (`0.9500`, `57/60`, matching `A807` full-LLM's `0.90` on `entity_swap` and `1.00` on `negation`) with `0.9661` contradiction F1.
3. **Invariants verified across all `7` arms:** `I2` (same-level `"sentence"` only), `I4` (opt-in confirmed provenance valid on `58–71` signals per arm), `I6` (`default_flags()["support"].enabled == False`, `0` default signals emitted across every arm), `I8` / `D-197` (separate axes, zero aggregate keys, `lint_non_directive_label` clean), and `I9` (zero top-level ML/numpy imports verified via runtime `sys.modules` check, offline/local only, `$0.00` USD).
4. **Residuals:**
   - Still **LLM-built / public-OOD synthetic-perturbation provisional** (`expert_count = 0`, `$0.00` USD, **not a `G-07` gate verdict**); generator-evaluator sharing (`gemma-26b-gguf`) and `10/80` fallback pairs from `A807` carry over.
   - Observed cascade amortized latency (`645.99–689.36 ms/pair`) includes one `35.7 s` cold `llama-swap` load; steady-state warm cascade latency should be measured on larger batches once expert-labeled `G-07` pairs exist.
   - `analysis/live_support_subtle_pilot.py` remains unwired from `service/` and the live editor shell until `G-07` passes (`I6`).
