# MV-117 · D-112 `RD-01`/`RD-02` Cross-Section Redundancy vs Intentional Recap Discovery: Step 2 Results (R313)

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** D-112 Step-2 discovery result executed against the frozen Step-1 protocol (`PR #1627`, merge `552351895757c251fa5c206a25dc28fa1e0be4da`, pinned base `f4f849244e58974f9ac6ae294e5714832c49cd31`) with **`$0.00` USD** cloud spend (100% offline/local I9). It carries **zero expert or operator judgment**, is **NOT** a `G-04` pass, is **NOT** `MV-46`'s final operator-edited scheme, remains **unwired by design** in product code, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Zero private corpus text, document IDs, section IDs, headings, or secrets appear in this report.

- **Row & lane:** `MV-117` Step 2 of `docs/todo-09-corpus.md`, lane `R313/A553` (2026-12-17).
- **Pinned Base SHA / Step-1 Freeze:** `f4f849244e58974f9ac6ae294e5714832c49cd31` (strictly read-only on frozen Step-1 code `experiments/d112_rd02_redundancy_vs_recap_discovery.py`, `tests/test_d112_rd02_redundancy_vs_recap_discovery.py`, `experiments/preregistration/d112_rd02_redundancy_vs_recap_discovery.json`, `docs/discovery/d112-rd02-redundancy-vs-recap-discovery-r313.md`, and `/work/embed-write/output/moves/mv117-r313/freeze.json`).
- **Private Step-2 output folder:** `/work/embed-write/output/moves/mv117-r313/` (`15` files total: untouched Step-1 `freeze.json` + `14` Step-2 artifacts; `freeze_sha256 = 8ca6770afb8c259ad7bc576756c9434dccfa380fb09bdb695623dfb01e9f7599`).
- **Cloud spend:** **`$0.00` USD** (`100%` local CPU + dual RTX 3090 under `gq` leases).

---

## 1. Verbatim Pre-Registered 4-Axis Verdicts (`results.json`)

| Verdict Axis | Verbatim Pre-Registered Outcome | Pre-Registered Criterion & Observed Value |
| --- | --- | --- |
| `rd02_repetition_bar_verdict` | **`clears_rd02_bar_cross_model`** | `two_layer_rd_oof`: `repetition_roc_auc = 0.992376 >= 0.85`, `ci_lo = 0.983674 >= 0.80`, `recap_specificity = 0.966667 >= 0.80`, `topical_overlap_specificity = 0.979310 >= 0.80` |
| `rd02_fast_vs_slow_verdict` | **`fast_matches_or_beats_slow`** | `fast_rd_oof` vs best slow arm (`slow_rd02_2m`, `0.972434`): paired `delta_roc_auc = +0.013131`, `ci_lo = -0.011769 >= -0.05` |
| `rd01_unperturbed_volume_verdict` | **`actionable_volume_after_section_rule`** | `rd01_ff_per_doc_at_085 = 1.666667` (`40 / 24` non-recap pairs/doc at `BGE-M3 cos >= 0.85` after normalized `section_rule`, within `[0.0, 5.0]`) |
| `fast_rd_latency_viability_verdict` | **`under_100ms_per_pair`** | Both `factcg.median_ms = 39.2698 ms` and `deberta_nli.median_ms = 36.4975 ms` are finite `> 0.0`, `min_median_ms = 36.4975 ms <= 100.0 ms` (`100.0%` of timed pairs under `100 ms`) |

---

## 2. Basis, Population & Cross-Model Pipeline Accounting

- **Corpus & folds:** Exact frozen `MV-84`/`MV-92` discovery population (`24` non-MV-33 documents, `5` verbatim `MV-84` document-held-out folds; private `test_half` untouched).
- **Seeds & resampling:** `DRAW_SEED = 117001`, `QUERY_SHUFFLE_SEED = 117002`, `BOOT_SEED = 117100` (`2,000`-draw whole-document cluster bootstrap over `24` docs; note `recap_specificity` has `n_valid_draws = 1999` because `1` bootstrap draw sampled zero documents containing Class B pairs).
- **Manifest (`pairs_manifest.json`):** `365` total pairs across `24` docs:
  - **Class A (`planted_repetition`, label `1`):** `160` pairs
  - **Class B (`intentional_recap`, label `0`):** `60` pairs
  - **Class C (`topical_overlap`, label `0`):** `145` pairs
- **Dual-generator Stage 3 (`generate`, `temperature = 0.0`, `0` HTTP errors, `0` schema fallbacks, `0` parse repairs):**
  - `qwen4_35b` (`qwen4-35b-a3b-iq4`): `smoke_ok = true`, `160 / 160` ok, `159` valid Class A paraphrases (`162` requests, `73.67 s`).
  - `qwen38_27b` (`qwen3.8-27b-hq`): `smoke_ok = true`, `159 / 160` ok, `159` valid Class A paraphrases (`164` requests, `161.23 s`).
- **Strictly cross-model Stage 4 (`verify`, `zero_self_judging = true`, `0` HTTP errors, `0` schema fallbacks, `0` parse repairs):**
  - `qwen4_35b` judging `qwen38_27b`'s `159` valid Class A paraphrases + `60` Class B + `145` Class C: `smoke_ok = true`, `364 / 364` ok (`366` requests, `302.56 s`).
  - `qwen38_27b` judging `qwen4_35b`'s `159` valid Class A paraphrases + `60` Class B + `145` Class C: `smoke_ok = true`, `364 / 364` ok (`366` requests, `852.16 s`).
- **Pooled cross-model evaluation (`score-fast` & `evaluate`):** `523` scored pairs (`318` valid Class A paraphrases across both generators + `60` Class B + `145` Class C).

---

## 3. Unperturbed `RD-01` Threshold Sweep & Raw vs Normalized `section_rule` Audit

Evaluated across all `24` unperturbed discovery documents (`rd01_sweep.json`):

| `BGE-M3` Threshold | Total Pairs | Pairs / Doc (Mean / Med / Max) | Raw Recap Hits (%) | Raw Non-Recap Pairs (Mean / Doc) | Norm Recap Hits (%) | Norm Non-Recap Pairs (Mean / Med / Max per Doc) |
| ---: | ---: | :---: | ---: | ---: | ---: | :---: |
| `0.75` | `430` | `17.9167` / `2.5` / `204` | `9` (`2.09%`) | `421` (`17.5417`) | `130` (`30.23%`) | `300` (`12.5000` / `2.5` / `115`) |
| `0.80` | `170` | `7.0833` / `0.0` / `93` | `5` (`2.94%`) | `165` (`6.8750`) | `70` (`41.18%`) | `100` (`4.1667` / `0.0` / `48`) |
| **`0.85` (Primary)** | **`69`** | **`2.8750` / `0.0` / `44`** | **`1` (`1.45%`)** | **`68` (`2.8333`)** | **`29` (`42.03%`)** | **`40` (`1.6667` / `0.0` / `28`)** |
| `0.90` | `32` | `1.3333` / `0.0` / `25` | `0` (`0.00%`) | `32` (`1.3333`) | `10` (`31.25%`) | `22` (`0.9167` / `0.0` / `18`) |

**Observation:** Raw `section_type` metadata triggers `is_recap_section_pair` on only `1.45%` (`1/69`) of unperturbed `>= 0.85` pairs because most headings carry generic raw types, whereas deterministic `normalize_heading_to_section_type` filters `42.03%` (`29/69`) of `>= 0.85` pairs as recap sections, leaving `1.6667` non-recap candidate pairs/doc (`median = 0.0`, `max = 28`).

---

## 4. 5-Fold Doc-Held-Out Arm Metrics & 95% Whole-Doc Bootstrap CIs

All metrics exact against `results.json` (`2,000`-draw whole-document cluster bootstrap, `BOOT_SEED = 117100`; OOF L2-logistic `lambda = 1.0`, `gtol = 1e-12`):

| Arm | Layer | `repetition_roc_auc` [95% CI] | `repetition_pr_auc` [95% CI] | `balanced_accuracy` [95% CI] | `recap_specificity` [95% CI] | `topical_overlap_specificity` [95% CI] |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| `bge_cosine` | Fast (single) | `0.9335` [`0.8613`, `0.9817`] | `0.9187` [`0.8282`, `0.9901`] | `0.8771` [`0.7850`, `0.9392`] | `0.7500` [`0.3800`, `0.9714`] | `0.8759` [`0.7185`, `0.9818`] |
| `factcg_bidir_min` | Fast (single) | `0.5387` [`0.4625`, `0.6262`] | `0.6301` [`0.5488`, `0.7260`] | `0.5159` [`0.4748`, `0.5617`] | `0.3667` [`0.2000`, `0.5603`] | `0.4000` [`0.2923`, `0.5071`] |
| `deberta_nli_bidir_min` | Fast (single) | `0.9812` [`0.9604`, `0.9964`] | `0.9904` [`0.9788`, `0.9980`] | `0.9564` [`0.9308`, `0.9794`] | `0.9833` [`0.9427`, `1.0000`] | `0.9724` [`0.9391`, `1.0000`] |
| `fast_rd_oof` | Fast (5-feat OOF) | `0.9856` [`0.9731`, `0.9956`] | `0.9904` [`0.9823`, `0.9975`] | `0.9564` [`0.9319`, `0.9803`] | `0.9833` [`0.9427`, `1.0000`] | `0.9724` [`0.9481`, `0.9935`] |
| `slow_rd02_qwen4` | Slow (cross-model) | `0.9684` [`0.9247`, `0.9959`] | `0.9293` [`0.8360`, `0.9919`] | `0.8537` [`0.7902`, `0.9189`] | `0.7333` [`0.4500`, `0.9504`] | `0.6966` [`0.5733`, `0.8188`] |
| `slow_rd02_qwen38` | Slow (cross-model) | `0.9278` [`0.8605`, `0.9776`] | `0.8451` [`0.7267`, `0.9501`] | `0.8512` [`0.7882`, `0.9178`] | `0.7833` [`0.4750`, `1.0000`] | `0.6690` [`0.5259`, `0.8074`] |
| `slow_rd02_2m` | Slow (2-model avg) | `0.9724` [`0.9336`, `0.9962`] | `0.9731` [`0.9286`, `0.9980`] | `0.8512` [`0.7882`, `0.9178`] | `0.7833` [`0.4750`, `1.0000`] | `0.6690` [`0.5259`, `0.8074`] |
| `two_layer_rd_oof` | Two-layer OOF | `0.9924` [`0.9837`, `0.9984`] | `0.9953` [`0.9896`, `0.9991`] | `0.9595` [`0.9340`, `0.9833`] | `0.9667` [`0.8854`, `1.0000`] | `0.9793` [`0.9571`, `1.0000`] |

### Paired Deltas (`fast_rd_oof` minus Slow Cross-Model Arms)

| Comparison | `delta_roc_auc` Point | 95% Whole-Doc Bootstrap CI | `n_valid_draws` |
| --- | ---: | :---: | ---: |
| `fast_rd_oof` vs `slow_rd02_qwen4` | `+0.017211` | `[-0.010345, +0.056887]` | `2000` |
| `fast_rd_oof` vs `slow_rd02_qwen38` | `+0.057724` | `[+0.014572, +0.118913]` | `2000` |
| `fast_rd_oof` vs `slow_rd02_2m` | `+0.013131` | `[-0.011769, +0.047867]` | `2000` |

### Transparent Methodological Note (PR `#1627` Review Nit 4: Class A `mv84_role_cosine` Proxy)

In the frozen Step-1 specification, `mv84_role_cosine` uses a section-mean proxy for Class A (`cosine(role_oof(source_sentence), mean_role_oof(target_section))`) because planted Class A paraphrases are not part of the precomputed `MV-84` sentence table. To verify that `fast_rd_oof` (`0.9856` ROC-AUC) is **not** an artifact of that proxy, compare `fast_rd_oof` against the single-feature arms that do **not** use `mv84_role_cosine` or `section_rule`:

- **`deberta_nli_bidir_min` alone** (zero-shot bidirectional entailment min from `DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, completely independent of `mv84_role_cosine` and `section_rule`) achieves **`0.9812` ROC-AUC** (`[0.9604, 0.9964]`), **`0.9904` PR-AUC**, **`0.9564` balanced accuracy**, **`0.9833` recap specificity**, and **`0.9724` topical-overlap specificity** — matching `fast_rd_oof` identically on balanced accuracy, recap specificity, topical-overlap specificity, and PR-AUC, and trailing `fast_rd_oof` by only `0.0044` ROC-AUC.
- **`bge_cosine` alone** achieves `0.9335` ROC-AUC (`[0.8613, 0.9817]`) and `0.8759` topical-overlap specificity (`0.7500` recap specificity).
- **`factcg_bidir_min` alone** is near-chance (`0.5387` ROC-AUC, `[0.4625, 0.6262]`), consistent with `FactCG` being trained for document-level factual grounding rather than symmetric sentence-pair entailment/paraphrase detection.
- **Standalone slow cross-model LLMs** (`slow_rd02_qwen4 = 0.9684`, `slow_rd02_qwen38 = 0.9278`, `slow_rd02_2m = 0.9724`) rank pairs strongly, but at the raw `0.5` operating threshold their standalone specificities (`recap_specificity = 0.7333`–`0.7833`, `topical_overlap_specificity = 0.6690`–`0.6966`) sit below `0.80`; combining fast + slow features in `two_layer_rd_oof` raises ROC-AUC to `0.9924` (`[0.9837, 0.9984]`) with `0.9667` recap specificity and `0.9793` topical-overlap specificity.
- **Scope limit:** Class A consists of LLM-generated paraphrases (`qwen4_35b` / `qwen38_27b`) rather than naturally authored unintentional repetitions judged by an expert; real-world unintentional repetition may have lower bidirectional NLI entailment than synthetic paraphrases.

---

## 5. RTX 3090 Fast Single-Pair Latency, VRAM & Polarity Controls (`score-fast`)

Measured on `NVIDIA GeForce RTX 3090` (`bfloat16_autocast`, `local_files_only = True`, `5` warmup pairs, `50` timed pairs, `torch.cuda.synchronize()`, scope: `gpu_single_pair_bidirectional_forward_pass_with_h2d_copy_after_pretokenization`; total `score-fast` wall time `23.14 s` for `523` pairs):

| Model | Polarity Control | Median (ms) | p95 (ms) | Mean (ms) | `% <= 100 ms` | Peak VRAM (MB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `FactCG-DeBERTa-v3-Large` (`factcg`, idx `1` grounded) | `ok = true` (`entailed = +0.7832`, `contra = -0.3926`) | `39.27` | `45.09` | `40.08` | `100.0%` | `2,288.23` |
| `DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`deberta_nli`, idx `0/1/2`) | `ok = true` (`entailed-contra = +8.4688`, `contra = -8.7969`) | `36.50` | `41.95` | `37.22` | `100.0%` | `885.59` |

---

## 6. Compute Leases & D-089 Unload Audit (D-069, D-081, D-089)

| Stage | Lease ID | Claim | Thread Cap | Wall Time | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Stage 1 `verify-freeze` | `6b3aee0986` | `cpu:2` | `2` | `< 2 s` | `0` | `ok = true`, `files = ["freeze.json"]` |
| Stage 2 `build-pairs` | `54a91e96e1` | `cpu:2` | `2` | `39m 21s` | `0` | `ok = true`, `n_docs = 24`, `n_items = 365`, `rd01_ff_per_doc_at_085 = 1.6667` (revised `+25m` at 30m) |
| Stage 3a `generate qwen4_35b` | `75f3c3c847` | `llm=qwen4-35b-a3b-iq4` | `2` | `73.67 s` | `0` | `smoke_ok = true`, `160/160` ok, `159` valid, `0` errors |
| Stage 3a D-089 unload (`qwen4_35b`) | `748b661e9f` | `llm=qwen4-35b-a3b-iq4` | — | `< 2 s` | `0` | `already unloaded: qwen4-35b-a3b-iq4` |
| Stage 3b `generate qwen38_27b` | `a3997d142e` | `llm=qwen3.8-27b-hq` | `2` | `161.23 s` | `0` | `smoke_ok = true`, `159/160` ok, `159` valid, `0` errors |
| Stage 3b D-089 unload (`qwen38_27b`) | `99e174bba3` | `llm=qwen3.8-27b-hq` | — | `< 2 s` | `0` | `left loaded: 2 leases name qwen3.8-27b-hq` (shared with queued lease) |
| Stage 4a `verify qwen4_35b` | `6ef84d0141` | `llm=qwen4-35b-a3b-iq4` | `2` | `302.56 s` | `0` | `smoke_ok = true`, `364/364` ok, `zero_self_judging = true`, `0` errors |
| Stage 4a D-089 unload (`qwen4_35b`) | `391f0691fe` | `llm=qwen4-35b-a3b-iq4` | — | `< 2 s` | `0` | `left loaded: 2 leases name qwen4-35b-a3b-iq4` (shared with active `r313-a556` lease) |
| Stage 4b `verify qwen38_27b` | `23a83b338a` | `llm=qwen3.8-27b-hq` | `2` | `852.16 s` | `0` | `smoke_ok = true`, `364/364` ok, `zero_self_judging = true`, `0` errors |
| Stage 4b D-089 unload (`qwen38_27b`) | `4fd95fd5ba` | `llm=qwen3.8-27b-hq` | — | `< 2 s` | `0` | `left loaded: 3 leases name qwen3.8-27b-hq` (shared with active/queued leases) |
| Stage 5 `score-fast` | `723689e76d` | `gpu.3090:1`, `cpu:4` | `4` | `23.14 s` | `0` | `523` scored pairs, both polarity controls `ok = true`, `min_median_ms = 36.50 ms` |
| Stage 6 `evaluate` | `75fa38ef08` | `cpu:4` | `4` | `< 5 s` | `0` | `ok = true`, all 4 pre-registered verdicts emitted |

---

## 7. Private Artifact SHA-256 Manifest (`/work/embed-write/output/moves/mv117-r313/`)

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `freeze.json` (Step 1, untouched) | `21,039` | `8ca6770afb8c259ad7bc576756c9434dccfa380fb09bdb695623dfb01e9f7599` |
| `rd01_sweep.json` | `2,708` | `8ceb059e224f106484ee9883bcecb6a829b0172b1280c931787abcc0abf3e018` |
| `pairs_manifest.json` | `434,831` | `f6e9cbd0d47beb184e0e4c7f2aa1235a3e3b6399e85e2fc68f2a0399c95de1b3` |
| `generated_qwen4_35b.jsonl` | `84,716` | `6aae96302d3db7735811c04d5dbf61b89db5b0932388de7d653246f1d22ce43e` |
| `generate_summary_qwen4_35b.json` | `627` | `b67a56314ac0d2d2ef96feba2e61386578a61290630eaba89a68ed6110fdf56e` |
| `generated_qwen38_27b.jsonl` | `82,609` | `9190f61c96b263b8c70e23c5b5fab336c7942e9084ae13294fe98b5fe9f263e8` |
| `generate_summary_qwen38_27b.json` | `626` | `5ccb11a2caa92b28ef16ad6ff60abaca4d87e31fc429077f1095996d1c5d0809` |
| `verify_qwen4_35b.jsonl` | `289,013` | `d8ba5c51a89cd47bb9b04d2ce7f54fc9feb6a5a449ffc1b20537ea5007db06be` |
| `verify_summary_qwen4_35b.json` | `676` | `b96f3cc939ced8857c2ae0e68a66d8da327902c0324a51265ca8e2235a11ecac` |
| `verify_qwen38_27b.jsonl` | `271,712` | `3f6856204e599038eb23fd619e4dd5eb4079e4c00d68c82caace3244b0f098a0` |
| `verify_summary_qwen38_27b.json` | `672` | `e3b9db9ea145b6d521d8e05adc5f874c3867a8dc6dcba16b0bc3569d0cd3209a` |
| `fast_scores.npz` | `99,898` | `5431a5e2f533b67204c7f8d6879a52d1db28cbbd339ee096a2aeab9614436e79` |
| `latency_benchmark.json` | `944` | `3a6cd0d2bdd8c72d8726ddce241365fee0679fb824d6a5f62ee61dfaa7c66932` |
| `score_fast_summary.json` | `1,916` | `f0cf8ac3886d3704ae496ad6b5711b2b2c0e15b66ab4d2f7335510c764156b19` |
| `results.json` | `13,144` | `8bd2b132fddfa5baf5dcb9922b06d390bebc5187aa1e652db0deff6731f008b3` |
