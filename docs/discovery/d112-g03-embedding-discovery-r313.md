# MV-92 · D-112 `G-03` (`G-03.2`–`G-03.5`) Late-Chunking, Per-Level Whitening & `MV-84` OOF Representation Embedding Discovery: Step 1 D-034 freeze

> **Disclaimer (D-110, D-112, D-115, D-034, D-039, D-023, I9):** This is a strictly **LLM-built / provisional** Stage-1 embedding discovery benchmark exercising `G-03.2`–`G-03.5` across all `24` non-MV-33 discovery documents (`6,037` zero-overlap eval sentences / `327` unique sections / `5` verbatim document folds, zero document leakage) using **100% locally cached offline models (invariant I9, `$0.00` USD)**. It is **NOT** a `G-03` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero real-data vector, label, or prediction reads**, **zero `numpy.load` calls**, **zero `torch`/`transformers` imports**, **zero GPU runs**, **zero LLM requests**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-92 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A477` (2026-12-16; freezing ahead per D-102 and Strategic Round 167 D-115 so offline RTX 3090s `c0`/`c2` stay stocked right behind `A470` `MV-88`).
- **Module & tests:** `experiments/d112_g03_embedding_discovery.py` (`verify_inputs`, `freeze`, `verify_freeze`, `build_section_text_and_spans`, `pool_late_chunked_spans`, `normalize_raw`, `normalize_doc_centred`, `normalize_oof_zca_whitened`, `fit_multinomial_logistic_lbfgs`, `evaluate_task1_classification`, `evaluate_task2_retrieval`, `evaluate_task3_placement`, `project_oof_pca`, `latency_seconds_per_1k_words`, `evaluate_verdicts`, `embed`, `evaluate`, CLI; caller: CLI, unwired in product code by design until `G-03` passes), `tests/test_d112_g03_embedding_discovery.py` (`14` tests, `0` failed, `0` skipped, running cleanly on `.venv` without `torch`; TDD red commit `45bbe14df1823e09f654f1905231c1a3eba15699` under `gq` lease `6aaeaefb22`, green run under `gq` lease `4aec651a9f`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py` files, `docs/todo*.md`, `docs/decisions.md`, and all prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_g03_embedding_discovery.json` (aggregate structural & bijection counts, 9-class role & 9-mark vocabularies, exact 5 arms × 3 normalizations, OOF PCA truncation grid, bootstrap seeds `92100..92400`, exhaustive 5-axis pre-registered verdict rules, Step 2 commands, and SHA-256 digests for all `56` pinned upstream & local offline model files; zero corpus text, zero document IDs, zero section IDs, zero headings, zero real-data vector, label, or prediction summaries).
- **Private freeze folder:** `/work/embed-write/output/moves/mv92-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `vectors_npy_loaded = false`, `labels_inspected = false`, `gpu_runs = 0`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` and `verify-freeze` under `gq` lease `75547756b6` (`cpu:2`, thread cap `2`), exit `0`, `ok = true`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-039, D-112, D-115, I9)

MV-92 benchmarks five 100% locally cached offline embedding arms (`6,037` zero-overlap eval sentences across `24` non-MV-33 discovery documents / `327` unique sections / `5` verbatim folds):
1. **`bge_m3_indep` (`1,024`d):** stored independent-sentence `BAAI/bge-m3` baseline from `output/epistemic-dims/v3-vectors/vectors-sentence.npy` mapped via exact 1-to-1 bijection to `units-sentence.jsonl`.
2. **`bge_m3_late` (`1,024`d):** whole-section late-chunked `BAAI/bge-m3` (`5617a9f61b028005a4858fdac845db406aefb181`, `max_tokens = 2048`, `bf16` on RTX 3090, `local_files_only = True`), sentence-span token mean-pooling over last hidden states with boundary fallback and L2 normalization.
3. **`minilm_indep` (`384`d):** independent-sentence `paraphrase-multilingual-MiniLM-L12-v2` (`e8f8c211226b894fcb81acc59f3b34ba3efd5f42`, `bf16` on RTX 3090, `local_files_only = True`), attention-masked mean pooling.
4. **`modernbert_large_late` (`1,024`d):** frozen pretrained `ModernBERT-large` (`45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`, `max_tokens = 2048`, `bf16` on RTX 3090, `local_files_only = True`), sentence-span token mean-pooling matching `MV-84`'s exact windowing.
5. **`mv84_oof_hidden` (`1,024`d):** strictly out-of-fold last-hidden-state sentence representations extracted from `MV-84`'s audited `fold-{k}` 3-seed checkpoints (`shared-s8400{1,2,3}.safetensors`) evaluated **only** on held-out fold-`k` documents (`L2`-normalized per seed, averaged across 3 seeds, `L2`-normalized; zero document leakage).

Each arm is evaluated under three geometric normalizations:
- **`raw`:** L2-normalized per sentence.
- **`doc_centred`:** subtract document mean across that document's sentences, then L2-normalize.
- **`zca_whitened`:** regularized ZCA whitening (`eps = 1e-2`, `W_k = U (S + eps I)^{-1/2} U^T`) fit **strictly out-of-fold** on training folds `!= k`, applied to held-out fold `k`, then L2-normalized.

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `56` pinned upstream and local model files (`6` top-level `mv84` files + `30` `mv84` `fold-{0..4}` checkpoint/meta files + `3` v3 units/vectors files + `6` `bge_m3` snapshot files + `1` `bge_m3` sibling safetensors file + `5` `minilm` files + `5` `modernbert_large` files) as raw bytes only, verify structural metadata, `0` MV-33 overlap, and exact 1-to-1 bijection without reading any role/mark label, without importing `torch`/`transformers`, and without ever calling `numpy.load` (enforced by unit test `test_step1_blindness_forbids_np_load_torch_and_label_reads`).

## Verified Structural & Bijection Counts (Zero Overlap, Zero Fold Leakage)

| Cohort | Docs | Sections | Eval Sents | Context Sents | Matched to `units-sentence.jsonl` | Misses / Dups | Multi-Para Secs (`>= 2` paras `>= 2` sents) | Eligible Paras | Eligible Sents |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MV-84` (`5×` pooled) | 24 | 327 | 6,037 | 7,241 | 7,241 | 0 / 0 | 246 | 1,241 | 4,962 |

- **Verbatim 5-fold document split (`0` document fold leakage):** fold 0 (`5` docs, `1,252` sents), fold 1 (`5` docs, `1,596` sents), fold 2 (`5` docs, `917` sents), fold 3 (`4` docs, `1,252` sents), fold 4 (`5` docs, `1,020` sents).
- **Exact 1-to-1 vector bijection:** `units-sentence.jsonl` row count = `40,791` == `vectors-sentence.json` `done = 40,791`; `7,241/7,241` `mv84` context sentences map uniquely (`0` misses, `0` duplicates).
- **Zero MV-33 overlap:** `0` overlap with `MV-33` (`7` MV-33 documents checked).
- **Pinned `MV-84` checkpoints:** `15` safetensors + `15` JSON metadata files across `fold-{0..4}` × seeds `{84001, 84002, 84003}`.

## Frozen Evaluation Protocol & Exhaustive Verdicts (D-034)

- **Four benchmark tasks (`2,000`-draw whole-document cluster bootstrap across `24` docs, linear quantiles `[0.025, 0.975]`, seeds `92100..92400`):**
  1. **Task 1 (`G-03.3` Move Classification, seed `92100`):** deterministic OOF L2 multinomial logistic regression (`lambda = 1.0`, exact two-loop L-BFGS `||g||_inf <= 1e-10`) predicting `9` classes (`8` substantive roles + `other`/`outside`) on agreed-role sentences -> `macro_f1` & `cohen_kappa`.
  2. **Task 2 (`G-03.4` Cross-Document Exemplar Retrieval / `EX-02`, seed `92200`):** cosine top-`k` retrieval on agreed-role sentences strictly excluding same-document sentences (`same_doc_hits == 0` invariant) -> `Precision@1`, `Precision@5`, and `MRR`.
  3. **Task 3 (`MV-86` / `G-05` Cross-Paragraph Placement, seeds `92300` / `92301` / `92302`):** exact deterministic `MV-86` Task A (`home_pair_acc`, `home_top1_acc`) & size-matched Task B (`intruder_auc`, `intruder_top1`) across all eligible multi-paragraph sections (`246` sections / `1,241` paras / `4,962` sents).
  4. **Task 4 (`G-03.5` Truncated Dimensions & RTX 3090 Latency, seed `92400`):** real RTX 3090 `cold_s_per_1k_words`, `warm_s_per_1k_words`, and `peak_vram_mb` on `bge_m3_late`, `minilm_indep`, `modernbert_large_late`, and `mv84_oof_hidden` against `G-03`'s `< 2.0 s / 1,000 words cold` bar, PLUS strictly OOF PCA projection to `d ∈ {128, 256, 512, full}` (fit on `fold != k`, applied to `fold == k`, L2-normalized) on Tasks 1–3 for the winning general-purpose arm (`bge_m3_indep` vs `bge_m3_late`) and `mv84_oof_hidden`.
- **Exhaustive 5-axis pre-registered verdicts (`evaluate_verdicts`):**
  1. `late_chunking_verdict` (paired `bge_m3_late - bge_m3_indep` under `doc_centred` on Tasks 1 & 2):
     - `late_chunking_beats_independent`: `delta_cls_macro_f1_ci_lo > 0.0` AND `delta_ret_p5_ci_lo > 0.0`.
     - `late_chunking_hurts_vs_independent`: `delta_cls_macro_f1_ci_hi < 0.0` OR `delta_ret_p5_ci_hi < 0.0`.
     - `late_chunking_mixed_or_marginal`: otherwise.
  2. `whitening_verdict` (paired `zca_whitened - doc_centred` on `bge_m3_indep` Tasks 1, 2, 3):
     - `whitening_helps_broadly`: `delta_ret_p5_ci_lo > 0.0` AND `delta_place_acc_ci_lo >= -0.01`.
     - `whitening_hurts`: `delta_ret_p5_ci_hi < 0.0` AND `delta_place_acc_ci_hi < 0.0`.
     - `whitening_mixed_or_marginal`: otherwise.
  3. `oof_representation_retrieval_verdict` (paired `mv84_oof_hidden(raw) - best_frozen_bge(doc_centred)` on Task 2 `P@5` & `MRR`):
     - `mv84_oof_beats_frozen_for_exemplars`: `delta_ret_p5_ci_lo > 0.0` AND `delta_ret_mrr_ci_lo > 0.0`.
     - `frozen_bge_matches_or_beats_mv84_oof`: otherwise.
  4. `placement_embedding_verdict` (paired best non-baseline arm minus `bge_m3_indep(doc_centred)` on Task 3 `home_pair_acc`):
     - `new_arm_beats_bge_m3_indep_on_placement`: `delta_place_acc_ci_lo > 0.0`.
     - `bge_m3_indep_remains_best_on_placement`: otherwise.
  5. `latency_bar_verdict` (Task 4 RTX 3090 `cold_s_per_1k_words` vs `G-03` `< 2.0 s` bar for the winning arm):
     - `winning_arm_clears_2s_cold_bar`: `winner_cold_s_per_1k_words < 2.0`.
     - `winning_arm_exceeds_2s_cold_bar`: otherwise.

## Step 2 Precondition (Mandatory Before Any GPU Run or Real-Data Vector/Label Read)

MV-92 Step 2 (`embed` on RTX 3090 -> `evaluate` on CPU) runs **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`45bbe14df182`) | `6aaeaefb22` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| Targeted unit tests | `4aec651a9f` | `cpu:2` | 2 | 0 | `14` tests OK, `0` skipped (`1.458 s`, no `torch`) |
| Step 1 `freeze` & `verify-freeze` | `75547756b6` | `cpu:2` | 2 | 0 | `0` vector/label reads, `0` `np.load`, `0` GPU runs, `$0.00` USD, strictly `1` private file (`freeze.json`), `ok = true` |

## Pinned Hashes (sha256)

- **MV-92 Step 1 private file (`/work/embed-write/output/moves/mv92-r313/`):**
  - `freeze.json`: `538b1127376c73252c0cc55e35f81dc2fc342ead901c6a03c1ef3baccb72dbb5`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_g03_embedding_discovery.json`: `d3516c8df3ba85cbc008a8130446f724a35fc6f19c43abe56078fbc3b26378e6`
  - `experiments/d112_g03_embedding_discovery.py`: `cff03ba56a16c294f22628543410f29cbd3c3a1c774c6bf0c39990b8039dd1ab`
  - `experiments/d112_placement_discovery.py`: `2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a`
  - `experiments/d112_placement_rival.py`: `f183a8966c1001c7436cc12dcadd134819e9e2b0c9bc62673c9f0b456f9f0dda`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
  - `experiments/d112_pooled_3x_rehearsal.py`: `a2283126b847c441730ef4431d9c924db1042f211dd9fa78199e5571ecff8140`
  - `experiments/membership.py`: `88dab100f22e0a4c70b106831ad9ca0734bebb6e17233d641d06cd5e6fb0a121`
- **Upstream audited inputs & local offline models:** all `56` file SHA-256s (`mv84`, `v3_units`, `v3_vectors`, `bge_m3`, `bge_m3_safetensors`, `minilm`, `modernbert_large`) are pinned verbatim in `experiments/preregistration/d112_g03_embedding_discovery.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, zero vector/label reads, zero np.load)
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-92 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g03_embedding_discovery verify-freeze \
  --out /work/embed-write/output/moves/mv92-r313 \
  --record experiments/preregistration/d112_g03_embedding_discovery.json

# 2. Extract all 5 embedding arms + RTX 3090 cold/warm latencies & peak VRAM (offline I9, bf16)
/work/gpuqueue/bin/gq run -c "gpu.3090:14GB cpu:2" -e 20m -n "embed-write MV-92 Step 2 embed" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.d112_g03_embedding_discovery embed \
  --out /work/embed-write/output/moves/mv92-r313 \
  --record experiments/preregistration/d112_g03_embedding_discovery.json

# 3. Evaluate Tasks 1-4 (5 arms x 3 normalizations, OOF PCA truncation, 2,000-draw cluster bootstrap, 5 verdicts)
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-92 Step 2 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g03_embedding_discovery evaluate \
  --out /work/embed-write/output/moves/mv92-r313 \
  --record experiments/preregistration/d112_g03_embedding_discovery.json
```

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_g03_embedding_discovery.py` is CLI-only and unwired in product code until `G-03` passes.
- **Step 1 only:** Zero real-data vector/label/prediction reads, zero `np.load` calls, zero GPU runs, and zero Step 2 outputs in this PR (`step2_run = false`, `vectors_npy_loaded = false`, `labels_inspected = false`, `gpu_runs = 0`).
- **Offline I9 & memory bounds:** `embed` enforces `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_HUB_KERNELS=NO`, `local_files_only=True`, `use_kernels=False`, and `output_loading_info=True` (fail-closed on missing/mismatched keys or external kernels), and streams sections (`<= 8` sections / `max_tokens = 2048`), keeping VRAM `< 10 GB` and RAM `< 200 MB` across `6,037` vectors (`24.7 MB` per arm in `float32`).
- **Provisional / LLM-built:** NOT a `G-03` pass, NOT MV-46's final scheme, carries zero expert/operator judgment, and decides nothing for MV-33, MV-43, MV-44, or MV-46.
