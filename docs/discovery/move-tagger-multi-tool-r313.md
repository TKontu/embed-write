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

/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:2 -e <estimate> -n "<row/lane> fit" -- \
  $PY_TRAIN -m experiments.move_tagger_multi fit --out $OUT --folds 0 1

/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:2 -e <estimate> -n "<row/lane> predict" -- \
  $PY_TRAIN -m experiments.move_tagger_multi predict --out $OUT

$PY_GATE -m experiments.move_tagger_multi read --out $OUT
```

- `plan` hashes `table.jsonl`, `sections.jsonl`, `report.json`, `config.json`, and the module code (`move_tagger_multi.py`, `moves_inventory.py`) into `plan.json`; when `encoder.kind == "hf"`, `plan` (and every rebuilt plan check in `fit`/`predict`/`read`) also verifies every local HuggingFace file digest in `config.json`'s `encoder.files_sha256`, which is pinned transitively via `config.json`'s sha256. Every later stage (`fit`, `predict`, `read`) refuses on any mismatch.
- `fit` is resumable (skips already-completed `(arm, fold, seed)` models verified against `plan_sha256`), writes weights atomically (`.part` → `.safetensors`), holds a per-fold exclusive lock (`fold-<k>/.lock`) so folds can run in parallel, applies `config.heads.loss_weights[h]` only on `shared` (using unit weight `1.0` on `only:<head>` arms), and releases optimizer/model GPU memory (`gc.collect()` + `torch.cuda.empty_cache()`) between models.
- `predict` holds an exclusive lock on `$OUT`, refuses until every required `(arm, fold)` model stands with its verified weights, refuses to write `predictions.npz` (recording `complete: false`, `short`, `nonfinite`) if any `(arm, fold, head)` has fewer than `K` non-stalled finite models or any resolved model is non-finite, and otherwise streams one model at a time (loading safetensors on CPU before moving to the device) on its held-out fold only, asserting all predicted probabilities are finite before saving.
- `read` holds an exclusive lock on `$OUT`, verifies `plan.json` and `predictions.json`, checks `short` and `nonfinite` across all arms first (withholding held-out figures with `complete: false, heads: null` if either is non-empty), verifies `predictions.json['complete'] is true`, `selected_models` (including `weights_sha256`) against resolved fold models on disk, `predictions.npz` sha256, and finiteness of all stored probabilities, then averages probabilities over the first `K` non-stalled finite seeds per `(arm, head, fold)` and writes `results.json`.

## Input, config, and output schemas

### Inputs (MV-57 exact schema)

- `table.jsonl`: one JSON object per sentence (`doc`, `section`, `sentence`, `area`, `use`, `counts`, `top_up`, `fold`, `role: {A, B, soft}`, `marks: {name: {A, B, soft}}`). Refused: duplicate keys, duplicate `(doc, section, sentence)`, unknown section or out-of-range sentence, any document appearing in more than one fold, non-contiguous folds or fewer than 2 folds, any fold without `main` counting sentences, malformed probabilities, or unknown `top_up` category.
- `sections.jsonl`: one JSON object per section (`doc`, `section`, `area`, `use`, `heading`, `paragraphs` with `text` and `frame`, optional `stretch`). Duplicate lines for stretches of the same section are deduplicated after checking identical `area`, `heading`, and `paragraphs`.
- `report.json`: `roles` (unique strings including `"other"` and at least one named role) and `marks` (unique strings, disjoint from `"role"` and `roles`).

### Masking rules

- `counts == false` and `top_up == []`: excluded from **both** training and evaluation; sections whose rows are all dropped (or all disabled `top-up` when `top_up_in_train == false`) are omitted from `plan.units`.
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
- `fold-<k>/<stem>.safetensors` and `.json`: weights, per-head epoch losses, finiteness, training agreement, peak VRAM, timing, lease id, and `weights_sha256`. `_model_stem(arm, seed)` encodes `<arm>` collision-freely by keeping ASCII alphanumerics and `-` and hex-escaping all other characters as `_<hex>_` (e.g., `shared-s58001`, `only_3a_role-s58001`, `only_3a_flag_5f_a-s58001`).
- `predictions.npz` and `predictions.json`: held-out probabilities per `(arm, head)` across the first `K` non-stalled finite seeds when `complete == true`; if `short` or `nonfinite` is non-empty, `predictions.npz` is not written and `predictions.json` records `complete: false`, `short`, and `nonfinite`.
- `results.json`: `complete`, `short`, `nonfinite`, stalled-start counts by `(arm, head)`, `min_train_floor` check on `only:<head>` arms, and (when `complete == true`, otherwise `heads: null`) per-head held-out Cohen's kappa with whole-document bootstrap 95% linear percentile CIs (`default_rng(bootstrap_seed + head_idx)`), bar checks, shared-vs-alone interference `D = kappa(shared) - kappa(alone)`, and leave-one-place-out `D_without_1..K` with CIs on the same resamples.

## Verification on invented data

### Unit tests (CPU, `.venv` and PyTorch `venv`)

- **Tests-first red commit:** `826c984a368d24a5c916302a9a39a431963a0db0` (failed with `ImportError` before implementation; `/tmp/a344/tests-red.log`).
- **Gate Python (`/work/embed-write/.venv/bin/python`, lease `5445781af1`, `cpu:2`, `OPENBLAS/OMP/MKL_NUM_THREADS=2`):** 17 tests discovered, 15 passed, 2 skipped (`TorchTinyEncoderTests` via `unittest.skipUnless(HAS_TORCH, ...)`), 0 failures, 3.241 s (`/tmp/a344/venv-tests-2.log`). Covers hash pinning/refusal, `counts`/`top-up`/`null` masking, dropped-only and disabled-top-up section omission, document-in-two-folds refusal, `skip_marks` exclusion & overlap refusal, plainer vs marked input, per-head stall detection & seed replacement (without inflating already-satisfied heads), short-fold refusal in `predict`/`read` (no `NaN` `predictions.npz`, withheld `heads: null`), non-finite refusal across both `shared` and `only:` arms, stale/non-finite `predictions.npz` refusal in `read`, collision-free `_model_stem` encoding and zero-`class_share_loss` guard, resumable `fit`, `predict` refusal until all models exist, `read` kappa/CIs/`D`/leave-one-place-out/`min_train_floor`, tracked-repo output guard, and MV-57 `closed_labelling` → MV-58 end-to-end integration.
- **Training Python (`/work/embed-write-train/venv/bin/python`, lease `2b3a99b0e0`, `cpu:2`, `OPENBLAS/OMP/MKL_NUM_THREADS=2`):** 17/17 passed, 0 skipped, 12.978 s (`/tmp/a344/torch-tests-2.log`), including `only:<head>` unit loss-weight parity and real PyTorch `TinyEncoder` end-to-end training/safetensors/prediction/reading on invented separable + noisy tasks.

### End-to-end GPU smoke with real `ModernBERT-base` weights (invented data)

- **Model weights:** `/work/embed-write-train/ModernBERT-base/8949b909ec900327062f0ebf497f51aef5e6f0c8` (all 5 files pinned by sha256 in `config.json`, `local_files_only=True`, `use_kernels=False`, `attention="sdpa"`, `bfloat16 autocast`).
- **Dataset:** 6 invented documents across 2 folds (24 `main` counting sentences + 1 targeted `top-up` sentence for `alpha`/`flag_a` + 1 dropped `counts == false, top_up == []` sentence), 2 named roles (`alpha`, `beta`) + `other`, 2 active marks (`flag_a`, `flag_b`) + 1 skipped mark (`rule_skip`).
- **Schedule:** 4 arms (`shared`, `only:role`, `only:flag_a`, `only:flag_b`), 2 base seeds (`58001`, `58002`) + 1 replacement seed (`58003`), 6 epochs, `lr = 1e-4`, `sections_per_update = 1`, `stall = {epoch_share: 1.0, threshold: 0.95, max_replacements: 1}`, `max_tokens = 2048`.
- **Lease & hardware:** `gq` lease `5bb4bde03c` (`gpu.3090:6GB`, `cpu:2`, `OPENBLAS/OMP/MKL_NUM_THREADS=2`), `NVIDIA GeForce RTX 3090`, `bfloat16 autocast`, exit 0.
- **Outcome:** `complete: true`, `short: []`, `nonfinite: []`, `0` stalled models across all 16 trained models (4 arms × 2 folds × 2 seeds), finite `predictions.npz`, and complete `results.json` with per-head kappa, CIs, `D`, and `D_without_1..2`.
- **Observed timings & VRAM:**

| Stage / metric | Observed |
| --- | --- |
| `plan` | 0.684 s |
| `fit` (16 models: 4 arms × 2 folds × 2 seeds, 0 stalled) | 194.007 s |
| `predict` | 22.686 s |
| `read` | 0.719 s |
| Peak PyTorch VRAM (`max_memory_allocated`) | 2,930.84 MB (flat across all 16 models; gq reported 3.3 of 6 GB GPU memory; 1.2 peak CPU threads of 2 claimed) |

- **Private output folder:** `/work/embed-write/output/moves/mv58-r313-smoke/run/` (gitignored; log `/tmp/a344/gpu-smoke-2.log`):
  - `plan.json` sha256: `d470efc73fd7fedd82706e9f039ebe203baca55743fce88834192f73d896c917`
  - `predictions.json` sha256: `c8b05a248ff59ea552923b003d4ee19b6360040da02005eb3d1aaecfb7efafe8`
  - `predictions.npz` sha256: `f22885f26630879a06aae0a0780cc517693b6e50559638d5a89836078eb3226b`
  - `results.json` sha256: `bfc13dfc4b8e86ed707a5b6ef35f67fc63f26fe975733d7d134f51bf556516bb`
- **Operational note for MV-46:** peak GPU memory stayed flat at `2,930.84 MB` (`gq` 3.3 GB) across 16 sequential `ModernBERT-base` fits on short invented sections; `gpu.3090:6GB` (or `gpu.3090:8GB` for longer 2,048-token sections) with `cpu:2` is sufficient.

## What MV-46's freeze still has to decide

1. **Scheme & active heads:** which roles and marks come out of MV-44's audited `table.jsonl`, and which marks go into `skip_marks` (handled by rules such as *quantified* or an MV-42 baseline).
2. **Hyperparameters & search:** learning rate(s) (shared or per-arm), epoch count, warmup share, `sections_per_update`, dropout, weight decay, `max_tokens`, and `include_heading_and_para_marks` (plainer MV-36 input by default).
3. **Top-up policy:** whether `top_up_in_train` is `true` or `false`.
4. **Seeds & stall rule:** number of base seeds `K`, `replacement_seeds`, and per-head `stall` (`epoch_share`, `threshold`, `max_replacements`).
5. **Evaluation bars & interference rules:** `role_other_is_miss`, per-head kappa `bars`, shared-vs-alone `margins`, `min_train_floor`, `bootstrap_draws`, `bootstrap_seed`, and the pre-registered weighting or splitting decision rule if a head crosses `-margin`.
6. **Public-data arm:** if MV-45's licence check admits a public dataset, adding it as an explicit comparison arm beside the same model without it.
