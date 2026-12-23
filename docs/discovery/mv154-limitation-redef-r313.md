# MV-154 step 1: Refined 3-gate `states_a_limitation` definition on held-out `public.jsonl`, frozen blind

> **Disclaimer (D-188, D-189, D-167, D-162, D-161, D-034, D-023, D-050, D-069, D-081, D-089, D-102):** strictly **LLM-built and provisional**, pure CPU only in Step 1, `$0.00` USD cloud spend, zero LLM calls, zero GPU calls, zero network calls. **No person judged a held-out sentence**, this is **unwired by design** in product code, and it changes no flag, gate, or default. Locked private `test_half` (`29` documents) and `MV-33` (`7` documents) were never opened: only their document IDs were compared (`0` overlap). Zero real sentence texts or real role/mark label values were inspected in Step 1 (`step2_run: false`, `llm_calls_made: 0`, `real_text_inspected: false`, `real_labels_inspected: false`).

- **Row, rulings, and lane:** `MV-154` (`docs/todo-09-corpus.md`), `D-188` and `D-189` (`docs/decisions.md`), under `D-167`, `D-162`, `D-161`, `D-034`, `D-023`, `D-050`, `D-069`, `D-081`, `D-089`, `D-102`; lane `R313/A708`, pinned base `6923be591d2c4aab1a6d4690bdde64c7825ec55b`, frozen on 2026-12-23 (UTC).
- **Code and tests:** `experiments/d189_mv154_limitation_redef.py` (caller: its own CLI; unwired by design in product code), `tests/test_d189_mv154_limitation_redef.py` (10 synthetic-only tests, blocked `LLAMASWAP_URL`, zero real corpus reads).
- **Private freeze:** `/work/embed-write/output/moves/mv154-r313/freeze.json`, SHA-256 `eb927c84905a09f75b9fe77f9e2b2c23f8dbf4c4501a0525e22ce09cac1d8e36` (strictly `1` file in `output/moves/mv154-r313/`, `gq` lease `9835a88f60`, `cpu:2`, thread caps `2`).

## 1. Motivation and scope

Under operator ruling **D-188** (*"i think based on my answers we should define the limitation better"*, including the rule that criticism of other people's work does not count as a limitation) and frozen protocol **D-189**, `MV-154` tests a refined 3-gate `states_a_limitation` definition (`Arm V2`, `mv154_refined`) paired directly against the `MV-136` baseline (`Arm V1`, `mv136_baseline`, pinned `mv136-r313/wording.json`) on `40` completely disjoint held-out Public OOD-01 documents (`3,360` sentences) in `output/moves/mv136-r313/public.jsonl`, joined to stored `MV-134` Wording-M role labels in `output/moves/mv134-r313/table-public.jsonl`.

The three orthogonal gates of `Arm V2` (all three must pass on `SENTENCE` itself, else `"no"`):

1. **Gate 1 (Apparatus vs. World):** limits epistemological or analytical machinery (study design, dataset, model, estimator, proof, inferential reach, or demonstrated operational bottleneck), NOT real-world hardships, history, institutions, or classified failure modes of the target system studied.
2. **Gate 2 (Ownership, honoring D-188 `general = No`):** bounds this work's own study/data/model/claims/benchmarks or states an intrinsic formal/inferential ceiling of an analyzed procedure, NOT critiques of external prior studies, motivating baselines, or rival authors/schools.
3. **Gate 3 (Unresolved, on `SENTENCE` itself):** remains an open constraint in `SENTENCE`, NOT overcome in a `"but/yet"` clause, prevented by design, motivating a completed robustness check, or bleeding from `Context before` / `Context after`. Non-catastrophic formal/inferential ceilings and operational bottlenecks count as `"yes"`.

## 2. Population, zero-leakage isolation, structural counts, and job plan (blind)

All counts below come exclusively from structural document/section/stretch indices and document-ID set intersections. Zero real sentence texts or real role/mark label values were read or summarized.

### Structural counts & alignment

| Metric | Value |
| --- | ---: |
| Held-out Public OOD-01 documents (`mv136-r313/public.jsonl`) | `40` |
| arXiv documents / sections / sentences | `30` / `188` / `2,520` |
| Gutenberg documents / sections / sentences | `10` / `71` / `840` |
| Total stretches / sentences | `259` / `3,360` |
| `mv134-r313/table-public.jsonl` rows | `3,360` |
| Exact `(doc, section, sentence)` coordinate alignment | `3,360 / 3,360` (`100.0%`) |
| Out-of-bounds stretches (`table_oob`) | `0` |

### Zero data-leakage isolation (6 pairwise document-ID checks)

| Reference pool | Pool docs | Overlap with `public.jsonl` (`40` docs) |
| --- | ---: | ---: |
| `MV-139b` (`key-limitation-public-r313-b-*.json`) | `20` | `0` |
| `MV-136` `sample.jsonl` | `40` | `0` |
| Discovery (`mv84-r313/table_compat.jsonl`) | `24` | `0` |
| Discovery superset (`mv40-r313/freeze.json`) | `33` | `0` |
| Locked `test_half` (`mv40-r313/freeze.json`) | `29` | `0` |
| `MV-33` (`mv33-r313/freeze.json`) | `7` | `0` |

### Deterministic Step-2 request plan (per reader: `c2.gemma-26b` and `c0.qwen3.8-27b-hq`)

| Stage | First requests | 10% repeat requests | Total requests | Sentences read twice |
| --- | ---: | ---: | ---: | ---: |
| `v1` (`Arm V1`, `mv136_baseline`) | `500` | `50` | `550` | `353` |
| `v2` (`Arm V2`, `mv154_refined`) | `500` | `50` | `550` | `353` |
| `check-v2` (`24`-item synthetic rule-check suite) | `24` | `0` | `24` | `0` |
| **Total calls per reader** | `1,024` | `100` | **`1,124`** | `706` |

The `24`-item synthetic rule-check suite (`SYNTHETIC_CHECKS`) contains `8` positives (`2` own-study sampling/data caveats, `2` formal non-invariance ceilings, `2` inferential ceilings, `2` demonstrated runtime bottlenecks) and `16` negatives (`3` cited prior-work critiques, `3` opponent polemics, `3` historical/world troubles, `3` target-system error-mode taxonomies, `2` overcome-in-sentence / completed-sensitivity checks, `2` two-sentence **no-context-bleed** checks where sentence 1 is neutral setup and sentence 2 begins `"However, ..."`). Verified `0` 5-gram overlap with `Arm V2` prompt text.

## 3. Binding gates and exhaustive frozen verdicts (D-189)

Evaluated deterministically and unrounded (exact `Fraction` for rates, validity, kappa, delta kappa, yes-rate stats, and complementarity; `2,000`-draw stratified whole-document cluster bootstrap with seed `154001` for 95% CIs):

1. **Per-`(reader, arm)` validity gate** (at most `1` repair pass for invalid readings): `answered >= 0.95`, `repeat_answered_twice >= 0.95`, `repeat_same >= 0.90`.
2. **Binding `24`-item synthetic rule-check gate on `Arm V2`**: each reader must score `>= 21/24` (`0.875`) overall AND `>= 5/6` on the `6` external-work + polemic items.
3. **Primary agreement, paired-delta, and base-rate bars (all must hold on `overall`)**:
   - `kappa(V2) >= 0.60`
   - paired `delta_kappa = kappa(V2) - kappa(V1) >= +0.10` with 95% CI lo `> 0.0`
   - `mean_yes_rate(V2) in [0.02, 0.15]`
   - `yes_rate_ratio(V2) = max(r_gemma, r_qwen) / min(r_gemma, r_qwen) <= 2.0`
4. **D-162 role complementarity diagnostic vs stored `MV-134` `table-public.jsonl`**: `beside_share >= 0.35`, `beside_of_all >= 0.01`, `beside_docs >= 10`.
5. **Exhaustive frozen verdicts**:
   - `not_measured`: validity fails for any `(reader, arm)` OR synthetic check fails for either reader.
   - `definition_agreed_and_adds_beyond_role`: valid & synthetic pass, all primary bars hold, AND all complementarity bars hold.
   - `definition_agreed_largely_covered_by_role`: valid & synthetic pass, all primary bars hold, AND complementarity does not hold.
   - `definition_below_agreement_bar`: otherwise.
   - `trigger_operator_page = verdict in {"definition_agreed_and_adds_beyond_role", "definition_agreed_largely_covered_by_role"}`. A fresh `30`-sentence held-out operator review page (`D-079`, `D-080`, strictly from `public.jsonl`) is built **only if** `trigger_operator_page` is `true`.

## 4. Exact Step 2 parallel `c0` + `c2` `gq` commands (with D-089 unloads)

Run Step 2 **only** after independent D-034 blind-freeze audit and merge of Step 1, from a clean worktree at the merged head. Run `read-gemma` (`c2`) and `read-qwen` (`c0`) in parallel under separate `gq` leases, unloading each model via the D-089 command when its run ends, then run pure-CPU `score` and `verify-freeze --allow-step2`:

```sh
set -euo pipefail
# 1. Verify blind freeze before any LLM call
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-154 verify-freeze" -- env PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d189_mv154_limitation_redef verify-freeze --out /work/embed-write/output/moves/mv154-r313

# 2a. Card c2 (Gemma) — run in parallel with 2b, then D-089 unload
/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 20m -n "embed-write MV-154 read-gemma" -- bash -c 'PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d189_mv154_limitation_redef read-gemma --out /work/embed-write/output/moves/mv154-r313 --model "$GQ_MODEL"'
/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 1m -n "embed-write MV-154 gemma unload" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c2.gemma-26b

# 2b. Card c0 (Qwen) — run in parallel with 2a, then D-089 unload
/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 52m -n "embed-write MV-154 read-qwen" -- bash -c 'PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d189_mv154_limitation_redef read-qwen --out /work/embed-write/output/moves/mv154-r313 --model "$GQ_MODEL"'
/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 1m -n "embed-write MV-154 qwen unload" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c0.qwen3.8-27b-hq

# 3. Pure-CPU score & post-Step-2 freeze verification
/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-154 score" -- env PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d189_mv154_limitation_redef score --out /work/embed-write/output/moves/mv154-r313
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-154 verify-freeze step2" -- env PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d189_mv154_limitation_redef verify-freeze --allow-step2 --out /work/embed-write/output/moves/mv154-r313
```

## 5. Frozen SHA-256 pins

- **Private freeze (`output/moves/mv154-r313/freeze.json`):** `eb927c84905a09f75b9fe77f9e2b2c23f8dbf4c4501a0525e22ce09cac1d8e36`

- **Wording & synthetic suite digests:**

```text
5f1618dee75964adc04ed82bfb3ee2596c0430757c97d241011a9cfd38eeb8ab  arm_v2_mark_sha256
0a878040ee493f868fbbf6939e7848cc4226f5ae5c3bbcde699262085dd4e465  arm_v2_prompt_probe_sha256
a19cb75bfb90b5e07d6388ca80a59b8900e6e2327016ba51a45b7479f4a98d4f  synthetic_checks_sha256
ceff7a96e9ddbe9600bb97ef3e3c8961365fc6a38808483d2fcddc150c2150c1  jobs_v1_sha256
52ad125712a4a94361d41cd5582adb4d9588ce654ba0c681d7400d9742fc757e  jobs_v2_sha256
ca19e618e609044571be9c32ee02a4ad3a8a7627cdb7d39a5e946b52d02449b1  jobs_check_v2_sha256
```

- **Code closure (`5` files):**

```text
e6c4453f85734c30d4fe565d7faaeb774a790ca68511bb2e66315c5910119019  experiments/d112_v3_scheme.py
fbcf37765be6ab132f71d6185570502ac1b46b0ede847edf5d69a05e72f570cb  experiments/d114_atomic_scheme.py
a3381126cbf303403e9373e12ae3852cd32dd080ad8ae6659fdee6c72dec87be  experiments/d132_definition_round.py
4d3cca4c1d148f832c67984b23b9d6cc1c1a6d90710ce274697f910bff5f395c  experiments/d162_limitation_mark.py
065bf0f1977d3b4cf71fff1317bb3fbf8e9e7a6224076a021a5f351e818dbdff  experiments/d189_mv154_limitation_redef.py
```

- **Pinned upstream inputs (`8` files):**

```text
81f2d74e5b5c9d16e0c9815518b11faea723e1458a32e753e4a112f92d23d4e7  mv136/public.jsonl
1c991c8ce8695a6ffbd3ca5fc5ce6ba124e2fab0d71f5495b892a525bf9764fb  mv136/wording.json
665f29fd790b0f57d6f99db3c4a081fbbd0542ee23e7a547e8e09c9344bde2c7  mv134/table-public.jsonl
75281b5a2eca9b262e6cf2170d5cd13773478edd2099e56d4418a5524d36286e  mv139b/key.json
262af980936ab88caa83104ad8b722d81ef80ad9cc73853424183e00d3fd0189  mv136/sample.jsonl
cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566  mv84/table_compat.jsonl
dcb842787fd07815689e31095e7984c8f64a74a64ef4621620661181f7bc2588  mv40/freeze.json
a6baae5f0973c22e0b95c72c83221c1b58390742d4a271b08ed08107cea32e7b  mv33/freeze.json
```

## 6. Limits and caveats

- **LLM-built and provisional:** Step 2 measures agreement between two local language models (`c2.gemma-26b` and `c0.qwen3.8-27b-hq`) and complementarity against LLM-built `MV-134` role labels. **No person judged a held-out sentence.** Human judgment occurs only on the conditional `[A→H]` operator review page if Step 2 clears the agreement bar.
- **Unwired by design:** `experiments/d189_mv154_limitation_redef.py` is called solely from its own CLI; it changes no product code, flag, gate, or default.
- **Zero data-leakage & strict blindness:** `public.jsonl` has `0` document overlap with `MV-139b`, `mv136/sample.jsonl`, Discovery (`24`/`33`), locked `test_half` (`29`), and `MV-33` (`7`). Step 1 inspected zero real sentence texts and zero real labels, and zero corpus document IDs appear in tracked code, tests, or this preregistration record.
- **Public OOD-01 register mix:** `30` arXiv papers (`2,520` sentences) and `10` Project Gutenberg books (`840` sentences); results are reported both overall and split by `arxiv` vs `gutenberg`.
