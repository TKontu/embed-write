# MV-58 · Multi-head encoder tool for MV-46, tried on invented data

**A tool, not an experiment reading (R313/A344, 2026-12-15; D-106, D-107).** No corpus text was read, no stored real-label output was touched, no cloud request was made, and nothing is decided for MV-46. Row MV-58 of `docs/todo-09-corpus.md`; module `experiments/move_tagger_multi.py`; tests `tests/test_move_tagger_multi.py`.

## The commands

```bash
cd <checkout>
# Gate Python (stdlib + numpy + tokenizers; no torch required) for plan and read:
PY_GATE="env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python"
# Training Python (PyTorch + transformers + safetensors) under a gq lease for fit and predict:
PY_TRAIN="env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write-train/venv/bin/python"
OUT=/work/embed-write/output/moves/<folder>   # private, outside tracked files

$PY_GATE -m experiments.move_tagger_multi plan \
  --table $IN/table.jsonl --sections $IN/sections.jsonl \
  --report $IN/report.json --config $IN/config.json --out $OUT

/work/gpuqueue/bin/gq run -c gpu.3090:10GB -c cpu:2 -e <estimate> -n "<row/lane> fit" -- \
  $PY_TRAIN -m experiments.move_tagger_multi fit --out $OUT --folds 0 1

/work/gpuqueue/bin/gq run -c gpu.3090:10GB -c cpu:2 -e <estimate> -n "<row/lane> predict" -- \
  $PY_TRAIN -m experiments.move_tagger_multi predict --out $OUT

$PY_GATE -m experiments.move_tagger_multi read --out $OUT
```

- `plan` hashes `table.jsonl`, `sections.jsonl`, `report.json`, `config.json`, all pinned HuggingFace model files (when `encoder.kind == "hf"`), and the module code (`move_tagger_multi.py`, `moves_inventory.py`) into `plan.json`. Every later stage (`fit`, `predict`, `read`) refuses on any mismatch.
- `fit` is resumable (skips already-completed `(arm, fold, seed)` models verified against `plan_sha256`), writes weights atomically (`.part` → `.safetensors`), and holds a per-fold exclusive lock (`fold-<k>/.lock`) so folds can run in parallel.
- `predict` refuses until every required `(arm, fold)` model stands with its verified weights; streams one model at a time on its held-out fold only.
- `read` verifies `plan.json` and `predictions.json`/`predictions.npz`, averages probabilities over the first `K` non-stalled seeds per `(arm, head, fold)`, and writes `results.json`.

## Input, config, and output schemas

### Inputs (MV-57 exact schema)

- `table.jsonl`: one JSON object per sentence (`doc`, `section`, `sentence`, `area`, `use`, `counts`, `top_up`, `fold`, `role: {A, B, soft}`, `marks: {name: {A, B, soft}}`). Refused: duplicate keys, duplicate `(doc, section, sentence)`, unknown section or out-of-range sentence, any document appearing in more than one fold, non-contiguous folds or fewer than 2 folds, any fold without `main` counting sentences, malformed probabilities, or unknown `top_up` category.
- `sections.jsonl`: one JSON object per section (`doc`, `section`, `area`, `use`, `heading`, `paragraphs` with `text` and `frame`, optional `stretch`). Duplicate lines for stretches of the same section are deduplicated after checking identical `area`, `heading`, and `paragraphs`.
- `report.json`: `roles` (unique strings including `"other"` and at least one named role) and `marks` (unique strings, disjoint from `"role"` and `roles`).

### Masking rules

- `counts == false` and `top_up == []`: excluded from **both** training and evaluation.
- `use == "top-up"` or `counts == false`: **never** enters any share, held-out prediction metric, or kappa. When `top_up_in_train == true` and `top_up` is non-empty, contributes training loss **only** to the head(s) named in `top_up` (role class names and `"role"` map to `"role"`; mark names map to that mark) when active in the arm and non-null.
- `null` soft targets add zero loss for that head and never enter that head's metrics.
- A section with zero labelled sentences for a head adds `0.0` loss for that head and still counts in section order and updates (matching MV-36/MV-54).

### `config.json` (zero hidden defaults)

- `encoder`: `{kind: "hf", model_dir, files_sha256, attention, precision}` or `{kind: "tiny", vocab_size, hidden_size, num_layers, num_heads, precision}`.
- `input`: `{max_tokens, include_heading_and_para_marks}` (plainer MV-36 sentence-SEP input when `false`).
- `heads`: `{active, skip_marks, loss_weights}` — every mark in `report.json` must appear in either `active` or `skip_marks` (disjoint); every active head has an explicit positive `loss_weight`.
- `top_up_in_train`: boolean.
- `arms`: list of `"shared"` and/or `"only:<head>"`.
- `training`: `{learning_rate (float or per-arm dict), epochs, warmup_share, sections_per_update, weight_decay, betas, epsilon, clip_grad_norm, dropout, seeds, replacement_seeds}`.
- `stall`: per-head `{epoch_share, threshold, max_replacements}` against `class_share_loss` over that head's training units.
- `evaluation`: `{role_other_is_miss, bars, margins, min_train_floor, bootstrap_draws, bootstrap_seed}`.

### Outputs (private folder)

- `plan.json`: pinned hashes, head/arm configuration, population counts, and per-fold rounded `class_share_loss`.
- `fold-<k>/<arm>-s<seed>.safetensors` and `.json`: weights, per-head epoch losses, finiteness, training agreement, peak VRAM, timing, lease id, and `weights_sha256`.
- `predictions.npz` and `predictions.json`: held-out probabilities per `(arm, head)` across the first `K` non-stalled seeds, plus any `short` list if a head exhausted replacements.
- `results.json`: per-head held-out Cohen's kappa with whole-document bootstrap 95% linear percentile CIs (`default_rng(bootstrap_seed + head_idx)`), bar checks, shared-vs-alone interference `D = kappa(shared) - kappa(alone)` and leave-one-place-out `D_without_1..K` with CIs on the same resamples, stalled-start counts by `(arm, head)`, and `min_train_floor` check on `only:<head>` arms.

## Verification on invented data

### Unit tests (CPU, `.venv` and PyTorch `venv`)

- **Tests-first red commit:** `826c984a368d24a5c916302a9a39a431963a0db0` (failed with `ImportError` before implementation; `/tmp/a344/tests-red.log`).
- **Gate Python (`/work/embed-write/.venv/bin/python`, lease `1ffcd3e303`, `cpu:2`, `OPENBLAS/OMP/MKL_NUM_THREADS=2`):** 10 tests discovered, 9 passed, 1 skipped (`TorchTinyEncoderTests` via `unittest.skipUnless(HAS_TORCH, ...)`), 0 failures, 1.085 s. Covers hash pinning/refusal, `counts`/`top-up`/`null` masking, document-in-two-folds refusal, `skip_marks` exclusion & overlap refusal, plainer vs marked input, per-head stall detection & seed replacement, resumable `fit`, `predict` refusal until all models exist, `read` kappa/CIs/`D`/leave-one-place-out/`min_train_floor`, tracked-repo output guard, and MV-57 `closed_labelling` → MV-58 end-to-end integration.
- **Training Python (`/work/embed-write-train/venv/bin/python`, lease `8c005eddf7`, `cpu:2`, `OPENBLAS/OMP/MKL_NUM_THREADS=2`):** 10/10 passed, 0 skipped, 7.661 s, including real PyTorch `TinyEncoder` end-to-end training/safetensors/prediction/reading on invented separable + noisy tasks.

### End-to-end GPU smoke with real `ModernBERT-base` weights (invented data)

- **Model weights:** `/work/embed-write-train/ModernBERT-base/8949b909ec900327062f0ebf497f51aef5e6f0c8` (all 5 files pinned by sha256 in `config.json`, `local_files_only=True`, `use_kernels=False`, `attention="sdpa"`, `bfloat16 autocast`).
- **Dataset:** 6 invented documents across 2 folds (24 `main` counting sentences + 1 targeted `top-up` sentence for `alpha`/`flag_a` + 1 dropped `counts == false, top_up == []` sentence), 2 named roles (`alpha`, `beta`) + `other`, 2 active marks (`flag_a`, `flag_b`) + 1 skipped mark (`rule_skip`).
- **Schedule:** 4 arms (`shared`, `only:role`, `only:flag_a`, `only:flag_b`), 2 base seeds (`58001`, `58002`) + 1 replacement seed (`58003`), 2 epochs, `lr = 1e-4`, `max_tokens = 2048`.
- **Lease & hardware:** `gq` lease `1ff20ade94` (`gpu.3090:6GB`, `cpu:2`, `OPENBLAS/OMP/MKL_NUM_THREADS=2`), `NVIDIA GeForce RTX 3090`, `bfloat16 autocast`, exit 0.
- **Observed timings & VRAM:**

| Stage / metric | Observed |
| --- | --- |
| `plan` | 0.989 s |
| `fit` (24 models: 4 arms × 2 folds × 3 seeds after 2-epoch stall triggers) | 294.848 s |
| `predict` | 17.595 s |
| `read` | 0.754 s |
| Peak PyTorch VRAM (`max_memory_allocated`) | 7,625.4 MB (gq reported 8.0 GB GPU memory; 1.0 peak CPU thread) |

- **Private output folder:** `/work/embed-write/output/moves/mv58-r313-smoke/run/` (gitignored):
  - `plan.json` sha256: `9be51d9684557ba8522ebfb957d3998681810a10678c79d2d412bb45022a1cfe`
  - `predictions.json` sha256: `331ee5fa37bbdaa93ac5f23256923650e99f520e23ef67d16d9957e01a2d766c`
  - `predictions.npz` sha256: `408f0517349f7aa61b8023fa4b6b9924428b46bd835fe62eb94b6d52f284584c`
  - `results.json` sha256: `0d92d1f4b49f5df8a9549b02bc10e3ba30e2ea0a7eb517f0803ab45901604208`
- **Operational note for MV-46:** peak GPU memory during 24 sequential `ModernBERT-base` fits reached 8.0 GB (`7,625.4 MB` allocated); MV-46 production leases should claim `gpu.3090:10GB` (or `gpu.3090:1`) with `cpu:2`.

## What MV-46's freeze still has to decide

1. **Scheme & active heads:** which roles and marks come out of MV-44's audited `table.jsonl`, and which marks go into `skip_marks` (handled by rules such as *quantified* or an MV-42 baseline).
2. **Hyperparameters & search:** learning rate(s) (shared or per-arm), epoch count, warmup share, `sections_per_update`, dropout, weight decay, `max_tokens`, and `include_heading_and_para_marks` (plainer MV-36 input by default).
3. **Top-up policy:** whether `top_up_in_train` is `true` or `false`.
4. **Seeds & stall rule:** number of base seeds `K`, `replacement_seeds`, and per-head `stall` (`epoch_share`, `threshold`, `max_replacements`).
5. **Evaluation bars & interference rules:** `role_other_is_miss`, per-head kappa `bars`, shared-vs-alone `margins`, `min_train_floor`, `bootstrap_draws`, `bootstrap_seed`, and the pre-registered weighting or splitting decision rule if a head crosses `-margin`.
6. **Public-data arm:** if MV-45's licence check admits a public dataset, adding it as an explicit comparison arm beside the same model without it.
