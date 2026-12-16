# MV-78 (D-112 v3) · `2,400`-Sentence Fresh Zero-Overlap Scale-Up Batch: Step 1 Freeze & Step 2 Preregistration

**Status:** Step 1 frozen under D-034 (R313/A440; `0` model requests sent, `0` GPU fits, `$0.00` USD cloud spend; strictly 4 private freeze files in `output/moves/mv78-r313/`). Step 2 dual-3090 execution is review-gated until independent D-034 review and merge of this freeze.
**Basis & authority:** **LLM-built provisional scale-up experiment under D-112, D-110, D-034, D-023, and D-102; NOT MV-44's or MV-46's final operator-edited scheme; zero expert/operator judgment; `$0.00` USD cloud spend; decides nothing for MV-33, MV-43, MV-44, or MV-46.** Reference baseline figures quoted below come from D-023-audited MV-67 Step 2 (`PR #1472`, merge `036f090`) and D-023-audited MV-75 Step 2 (`PR #1514`, merge `f27783e`).
**Privacy:** Strictly aggregate counts, SHA-256 digests, and 100 % synthetic/invented definitions and examples (reused verbatim from `experiments/d112_v3_scheme.py`). **Zero private corpus text, zero document IDs, zero section IDs, zero titles/headings, and zero corpus 6-grams appear in this note, in `experiments/d112_v3_scale_batch.py`, in `tests/test_d112_v3_scale_batch.py`, or in `experiments/preregistration/d112_v3_scale_batch.json`** (verified at `0` 6-gram + forbidden-token hits against `mv78-r313`, `mv64-r313`, `mv67-r313`, and `mv73-r313`).

---

## 1. Scientific motivation & verbatim MV-67 v3 scheme identity

D-023-audited **MV-75** (`PR #1514`, `3x` pooled `3,633` zero-overlap sentences) cleared `0.60` on `8/10` active heads (`7/10` CI-cleared, `role shared = 0.6440 [0.6093, 0.6717]`, `D = +0.0051`) with monotonic unsaturated `1x -> 2x -> 3x` gains on both MV-67 and MV-64 slices, while `722` unused non-MV-33 stretches (`8,553` sentences across `9` discovery documents spanning all `5` verbatim MV-75 document folds) remained untouched.

**MV-78** freezes a balanced `~2,400`-sentence fresh zero-overlap batch under **MV-67's exact audited D-112 v3 `8`-role + `9`-mark scheme** (reusing `experiments/d112_v3_scheme.py`'s exact scheme, prompt builders, parsers, and `10 %` relabel-stability protocol without modifying any frozen file; `scheme.json` SHA-256 `516c97ed6f1c31aa4cdb023a7e0efaa25899ca29aa6649d23848532d3cbfe55b` is byte-identical to `output/moves/mv67-r313/scheme.json`). Step 2 will deliver:
1. Large-scale out-of-sample replication of MV-67 v3 at `2x` MV-67's size (`2,404` vs. `1,200` sentences).
2. A true zero-shot external validation set for `MV-75` / `MV-76` / `MV-77`.
3. `5x` pooled zero-overlap training (`~6,037` sentences: MV-64 + MV-67 + MV-73 rolled-up + MV-78).

---

## 2. Fresh zero-overlap balanced population & strict exclusion audit

Drawn deterministically round-robin across all `9` remaining eligible non-MV-33 discovery documents (ordered by first appearance in `mv40['discovery']['order']`, prioritizing Tier 1 `unread_post_mv56` stretches first per document and then Tier 2 `mv40_mv56_open_only`), enforcing `per_doc_cap = 650` sentences (stop adding stretches to a doc once adding its next stretch would exceed `650`, and stop globally once `total >= 2,400` after finishing the current stretch) after excluding ALL prior slices **PLUS `MV-73`**:

- **Eligible remaining pool after excluding MV-73:** `722` stretches, `8,553` sentences across `9` documents spanning all `5` MV-75 folds:
  - Tier 1 (`unread_post_mv56`): `634` stretches, `7,406` sentences across `4` documents / `589` sections.
  - Tier 2 (`mv40_mv56_open_only`): `88` stretches, `1,147` sentences across `9` documents / `82` sections.
- **Frozen MV-78 main population:** **`9` documents**, **`4` corpus areas**, **`180` sections**, **`190` stretches**, **`2,404` main sentences** (`0` top-up).
  - Tier 1 (`unread_post_mv56`): `172` stretches, `2,074` sentences across `4` documents / `166` sections.
  - Tier 2 (`mv40_mv56_open_only`): `18` stretches, `330` sentences across `6` documents / `15` sections.
  - **Per-document balance:** `per_doc_cap = 650`, `max_doc_sentences = 646` (`26.87 %` max share), descending per-doc sentence counts: `[646, 634, 441, 431, 142, 65, 21, 19, 5]`.
- **MV-75 verbatim fold coverage** (read-only from pinned `mv75-r313/table_compat.jsonl`, SHA-256 `3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512`):

| MV-75 Fold | Documents | Stretches | Sentences |
| --- | ---: | ---: | ---: |
| `0` | `2` | `52` | `583` |
| `1` | `2` | `46` | `639` |
| `2` | `2` | `4` | `86` |
| `3` | `1` | `42` | `646` |
| `4` | `2` | `46` | `450` |
| **Total** | **`9`** | **`190`** | **`2,404`** |

- **Strict zero-overlap verification (mechanically asserted in `freeze()`):**
  - `MV-33` docs: `7` excluded -> **`0` overlap**.
  - `MV-40` test-half docs: `29` excluded -> **`0` overlap**.
  - `MV-42` / `MV-43` docs: `0` / `3` excluded -> **`0` overlap**.
  - `MV-51` / `MV-37` sections: `812` / `181` excluded -> **`0` overlap**.
  - `MV-61` / `MV-63` / `MV-64` stretches: `101` / `69` / `76` excluded -> **`0` overlap**.
  - `MV-67` / `MV-71` / **`MV-73`** stretches: `75` / `75` / `76` excluded -> **`0` overlap**.
  - **Sentence-key `(doc, section, sentence)` overlap across MV-61..MV-73:** `5,941` excluded keys -> **`0` overlap**.
- **Local dual-3090 readers & decoding (`$0.00` USD cloud spend):**
  - Reader `A`: `c0.qwen3.8-27b-hq` (`card: c0`, `provider: local`, `temperature = 0`, `presence_penalty = 0`, `max_tokens = 4096`, `roles_a_request = 10`, `marks_a_request = 10`).
  - Reader `B`: `c2.gemma-26b` (`card: c2`, `provider: local`, `temperature = 0`, `presence_penalty = 0`, `max_tokens = 4096`, `roles_a_request = 10`, `marks_a_request = 10`).
  - Fresh seeds: bootstrap `78001` (`2,000` whole-document resamples, `95 %` CI), relabel `78002` (`10 %` share, bar `>= 0.85`), examples `78003`, folds `78004`, audit `78005`.
  - Planned Step 2 requests per reader: `3,210` `label` (`321` chunks × `10` tasks) + `330` `relabel` (`33` chunks × `10` tasks) = **`3,540` total requests per reader** (`7,080` combined; `0` sent in Step 1).

---

## 3. Pre-registered exhaustive replication verdict rules (D-034)

Evaluated mechanically by `experiments.d112_v3_scale_batch.evaluate_verdict` (and compared unpaired against D-023-audited MV-67 v3 baseline `output/moves/mv67-r313/run/report.json`, `overall_role_kappa = 0.6126`, `outside_mean_share = 0.0381`, `6/8` roles `>= 0.60`, `7/9` marks `>= 0.60`, mean mark `kappa = 0.6645`):

0. **`invalid_run` (integrity precondition):** Triggered if `n_both_roles / n_total < 0.95`, OR either reader fails `10 %` relabel stability (`micro_share < 0.85` or any of the `10` tasks fails to hold), OR any core metric is missing.
1. **`replicates_v3_at_scale`** — requires **all four** conditions simultaneously (given valid run):
   - `outside_mean <= 0.05` AND both readers `outside <= 0.15`;
   - `overall_role_kappa >= 0.58`;
   - `>= 6/8` roles achieve `kappa >= 0.60`;
   - `>= 7/9` marks achieve `kappa >= 0.60`.
2. **`fails_replication`** — triggered if **any** failure condition holds (given valid run):
   - `outside_mean > 0.10`; OR
   - `overall_role_kappa < 0.50`; OR
   - `< 4/8` roles achieve `kappa >= 0.60`; OR
   - `< 5/9` marks achieve `kappa >= 0.60`.
3. **`partial_replication`** — all remaining valid runs where neither `replicates_v3_at_scale` nor `fails_replication` triggers.

---

## 4. Step 1 provenance, SHA-256 manifest & Step 2 commands

- **TDD provenance:** Red tests committed at `9c4bc614ff6662e93c088af34d6ef2da7a56e786` (`gq` lease `6862646a18`, `cpu:2`, thread cap `2`, intended `ImportError`); green implementation + `7/7` offline unit tests passed at `843e5de54d553e68c7647721b64c24462cc3eca1` (`gq` lease `732ad099e0`, `cpu:2`, thread cap `2`, `0` skips, `OK`).
- **Freeze execution:** `gq` lease **`6215d7ad4b`** (`cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`, exit `0`, `0` model requests, `0` fits, `$0.00` USD; strictly 4 private freeze files, zero `run/` directory, zero journals).

### 4.1 SHA-256 manifest

| Artifact | Scope | SHA-256 |
| --- | --- | --- |
| `output/moves/mv78-r313/scheme.json` | Private freeze (MV-67 v3 exact) | `516c97ed6f1c31aa4cdb023a7e0efaa25899ca29aa6649d23848532d3cbfe55b` |
| `output/moves/mv78-r313/sections.jsonl` | Private freeze (`9`-doc balanced) | `b6d524a87590e8d0af34f81390559cc83cd1f24b546ef07ce5bab4fedcaa8954` |
| `output/moves/mv78-r313/first_requests.json` | Private freeze | `5d58f5cfe140465fcafc41ae2b061979b89394c88345e549d86076f7cc8d252e` |
| `output/moves/mv78-r313/freeze.json` | Private freeze | `c0dddaac1ab7e470673ab0aed410b9da23a875807e1db9444665ffc51f7814d1` |
| `experiments/preregistration/d112_v3_scale_batch.json` | Tracked preregistration | `77a42f0108dd1f8fb7b55c97a98b462c3604e54e6eff5052380051a83fe616e8` |
| `experiments/d112_v3_scale_batch.py` | Tracked code | `b9d10cd993b1aac2a1b69978ea17db7a028911ec273e40c8be3748ef161d2448` |
| `experiments/d112_v3_scheme.py` | Pinned upstream code | `e6c4453f85734c30d4fe565d7faaeb774a790ca68511bb2e66315c5910119019` |
| `experiments/d112_v4_hybrid_scheme.py` | Pinned upstream code | `2fcfdf75e7aea54d8d6c5e343cc47b499ee9cfcf4872705539d52b986655528e` |
| `experiments/closed_labelling.py` | Pinned upstream code | `3bd0ead13a3733f9bc5eae93677cd843a5e4a3ff776d1bb63dbeec07b87698ca` |
| `experiments/card_rule.py` | Pinned upstream code | `737bc7e3bfdbef22e860d725431f0936964752eaf4a762612420ebdbec9410df` |
| `output/moves/mv67-r313/scheme.json` | Pinned MV-67 upstream | `516c97ed6f1c31aa4cdb023a7e0efaa25899ca29aa6649d23848532d3cbfe55b` |
| `output/moves/mv67-r313/sections.jsonl` | Pinned MV-67 exclusion | `4123c97cc9c167ff5301155ec5bf79a823b44fc73178e83ca236b7b8846138b2` |
| `output/moves/mv67-r313/freeze.json` | Pinned MV-67 upstream | `7544f63a4fafd0ee9e8636fc44dd48c80288fc083c31b56d098af6e1da3faa9a` |
| `output/moves/mv67-r313/run/report.json` | Pinned MV-67 reference | `916646d7c8d0ec4606b1fae9c6fb464ecf5a246b0b3557ba9bec8c8329081000` |
| `output/moves/mv73-r313/sections.jsonl` | Pinned MV-73 exclusion | `6f00a9af9d5c58c7c8031cbb5689696e329646da699dd61c66ab0ae1ed642e46` |
| `output/moves/mv73-r313/freeze.json` | Pinned MV-73 upstream | `eb78ff50ee1600d13cd36687968fce3b064159cab9cb0474c3528887104ec89a` |
| `output/moves/mv75-r313/table_compat.jsonl` | Pinned MV-75 fold map | `3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512` |

### 4.2 Planned Step 2 CLI commands (after independent D-034 review & merge; `$0.00` USD)

```sh
# Parallel local RTX 3090 readers on c0 (qwen3.8-27b-hq) and c2 (gemma-26b):
/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 180m -n "embed-write MV-78 label A" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_v3_scale_batch label A \
  --out /work/embed-write/output/moves/mv78-r313 --prereg experiments/preregistration/d112_v3_scale_batch.json

/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 120m -n "embed-write MV-78 label B" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_v3_scale_batch label B \
  --out /work/embed-write/output/moves/mv78-r313 --prereg experiments/preregistration/d112_v3_scale_batch.json

# D-089 conditional model unloads on c0 and c2 after each reader finishes:
/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 1m -n "embed-write MV-78 unload c0" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c0.qwen3.8-27b-hq

/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 1m -n "embed-write MV-78 unload c2" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c2.gemma-26b

# Scale-batch report + unpaired replication comparison vs MV-67 v3 reference:
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-78 read" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  /work/embed-write/.venv/bin/python -m experiments.d112_v3_scale_batch read \
  --out /work/embed-write/output/moves/mv78-r313 --prereg experiments/preregistration/d112_v3_scale_batch.json

/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-78 compare" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  /work/embed-write/.venv/bin/python -m experiments.d112_v3_scale_batch compare \
  --out /work/embed-write/output/moves/mv78-r313 --mv67-dir /work/embed-write/output/moves/mv67-r313 \
  --prereg experiments/preregistration/d112_v3_scale_batch.json
```
