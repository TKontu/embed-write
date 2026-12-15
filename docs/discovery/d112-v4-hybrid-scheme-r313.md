# MV-73 Step 1 (D-112 v4) · Selective Hybrid Scheme (`9` Roles + `10` Marks), Fresh Zero-Overlap Freeze & Preregistration

**Status:** MV-73 Step 1 frozen under D-034 (R313/A414, 2026-12-15; `0` model requests sent, `0` fits run, `$0.00` USD cloud spend). Awaiting independent strong-model D-034 review and merge before any Step 2 model call.
**Basis & authority:** **LLM-built provisional selective hybrid experiment under D-112, D-114, and D-110; NOT MV-44's or MV-46's final operator-edited scheme; zero expert/operator judgment; `$0.00` USD cloud spend; decides nothing for MV-33, MV-43, MV-44, or MV-46.** Reference figures quoted below come from D-023-audited MV-67 Step 2 (`PR #1472`, merge `036f090`) and D-023-audited MV-71 Step 2 (`PR #1488`, merge `e9c45a4`). Not a reading attempt of D-078.
**Privacy:** Strictly aggregate counts, SHA-256 digests, and 100 % synthetic/invented definitions and examples. **Zero private corpus text, zero document IDs or titles, zero section headings, and zero corpus 6-grams appear in this note, in `experiments/d112_v4_hybrid_scheme.py`, in `tests/test_d112_v4_hybrid_scheme.py`, or in `experiments/preregistration/d112_v4_hybrid_scheme.json`** (verified at `0` 6-gram + forbidden-token hits against both `output/moves/mv73-r313/sections.jsonl` and `output/moves/mv67-r313/sections.jsonl`).

---

## 1. Scientific motivation & surgical hybrid design (D-112 v4)

D-023-audited **MV-71** (`PR #1488`, `does not support atomic hypothesis`) proved that blanket splitting from `8` to `12` atomic roles degraded overall rolled-up reliability (`0.5910` vs. MV-67 v3 `0.6126`, `-0.0216`), driven by `state_caveat` collapse (`kappa = -0.0032`, pulling rolled-up `state_limitation_or_caveat` down `-0.2064`), rare-role over-fragmentation (`classify = 0.3267`, `recommend = 0.5295`), and mark over-tightening (`evaluative` `-0.0716`, `hedged` `-0.0577`).

At the same time, MV-71 isolated **four clear surgical wins** on MV-67's exact remaining weak spots:
1. Splitting `provide_background_or_context` (`0.5089` fail) into `orient_document` (`0.6528` PASS) + `provide_background` (`0.5557`) lifted the rolled-up parent by **`+0.0938`** (paired 95 % CI `[+0.0326, +0.1688]` -> `0.6027` PASS).
2. Tightening `compare_or_contrast` -> `compare` lifted role `kappa` by **`+0.0919`** (`0.6710 -> 0.7629`).
3. Replacing vague `boosted` (`0.5803` fail) with `epistemic_certainty` lifted mark `kappa` by **`+0.1125`** (`0.5803 -> 0.6928` PASS), resolving the `2.02x` reader rate skew.
4. Splitting `scope_or_limitation` (`0.3981` fail) into `scope_bounded` + `flags_limitation` lifted the rolled-up parent by **`+0.1452`** (`0.3981 -> 0.5433`), and adopting MV-71's `quantified` prompt lifted `quantified` by **`+0.0456`** (CI `[+0.0209, +0.0735]` -> `0.8464`).

**MV-73 (D-112 v4)** tests this surgical hybrid — keeping MV-67 v3's 6 proven compact roles and 6 proven marks **verbatim** while adopting ONLY those 4 MV-71 wins — on a **fresh, never-closed-labelled non-MV-33 population** (`0` overlap with MV-67/MV-71's `75` stretches and all prior closed slices) to eliminate post-hoc selection bias.

### 1.1 Hybrid roles (`9` roles + `other` -> deterministic rollup to `8` MV-67 v3 parent roles)

| Order | Hybrid Role (`d112-v4-hybrid`) | Source Origin | MV-67 v3 Parent Role | Design Rationale |
| --- | --- | --- | --- | --- |
| 1 | `propose_or_recommend` | MV-67 v3 **verbatim** | `propose_or_recommend` | Avoids MV-71's `-0.1077` split drop (`recommend = 0.5295`) |
| 2 | `state_limitation_or_caveat` | MV-67 v3 **verbatim** | `state_limitation_or_caveat` | Preserves Limitation-Priority rule; avoids `state_caveat` collapse (`-0.2064`) |
| 3 | `compare` | MV-71 D-114 **surgical win** | `compare_or_contrast` | Adopts MV-71's `+0.0919` single-concept definition (`0.7629`) |
| 4 | `define_or_classify` | MV-67 v3 **verbatim** | `define_or_classify` | Avoids MV-71's rare-class fragmentation (`classify = 0.3267`) |
| 5 | `describe_method_or_procedure` | MV-67 v3 **verbatim** | `describe_method_or_procedure` | Preserves Own-Work rule & MV-67 `0.6523` PASS |
| 6 | `report_finding_or_observation` | MV-67 v3 **verbatim** | `report_finding_or_observation` | Preserves Own-Work rule & MV-67 `0.6450` PASS |
| 7 | `explain_mechanism_or_cause` | MV-67 v3 **verbatim** | `explain_mechanism_or_cause` | Preserves Causal-Link rule & MV-67 `0.6412` PASS |
| 8 | `orient_document` | MV-71 D-114 **surgical win** | `provide_background_or_context` | Adopts MV-71's `+0.0938` sig. split (`orient_document = 0.6528` PASS) |
| 9 | `provide_background` | MV-71 D-114 **surgical win** | `provide_background_or_context` | Separates external domain/literature background from internal roadmaps |

### 1.2 Hybrid marks (`10` binary heads -> deterministic Kleene-OR rollup to `9` MV-67 v3 parent marks)

| # | Hybrid Mark (`d112-v4-hybrid`) | Source Origin | MV-67 v3 Parent Mark | Design Rationale |
| --- | --- | --- | --- | --- |
| 1 | `hedged` | MV-67 v3 **verbatim** | `hedged` | Preserves MV-67 `0.7514`; avoids MV-71's `-0.0577` drop |
| 2 | `epistemic_certainty` | MV-71 D-114 **surgical win** | `boosted` | Adopts MV-71's `+0.1125` PASS (`0.6928`, removing deontic `must`) |
| 3 | `cites_source` | MV-67 v3 **verbatim** | `cites_source` | Preserves MV-67 `0.6936` PASS |
| 4 | `quantified` | MV-71 D-114 **surgical win** | `quantified` | Adopts MV-71's `+0.0456` sig. prompt (`0.8464`) |
| 5 | `evaluative` | MV-67 v3 **verbatim** | `evaluative` | Preserves MV-67 `0.6255` PASS; avoids MV-71's `-0.0716` over-tightening |
| 6 | `comparative_or_contrastive` | MV-67 v3 **verbatim** | `comparative_or_contrastive` | Preserves MV-67 `0.6312` PASS |
| 7 | `scope_bounded` | MV-71 D-114 **surgical win** | `scope_or_limitation` | Splits regime/domain bounds from internal flaws (`+0.1452` parent lift) |
| 8 | `flags_limitation` | MV-71 D-114 **surgical win** | `scope_or_limitation` | Unlocks methodological flaw/data-gap detection (`~10 %` share) |
| 9 | `causal_or_explanatory` | MV-67 v3 **verbatim** | `causal_or_explanatory` | Preserves MV-67 `0.7222` PASS |
| 10 | `signposting_or_metadiscourse` | MV-67 v3 **verbatim** | `signposting_or_metadiscourse` | Preserves MV-67 `0.7776` PASS |

**Kleene 3-valued `OR` mark rollup (preserving F1 `None`):** For multi-child parent `scope_or_limitation` (`{scope_bounded, flags_limitation}`), if either child is `"yes"` -> `"yes"`; else if both are `"no"` -> `"no"`; else if either is `None` -> `None`; else `"unsure"`.

---

## 2. Fresh zero-overlap population & strict exclusion audit

Drawn deterministically round-robin across all `13` remaining eligible non-MV-33 discovery documents (prioritizing unread post-MV-56 stretches first per document, then MV-40/MV-56 open-only stretches) after excluding all `9` prior slices **PLUS MV-67/MV-71's `75` stretches**:

- **Frozen MV-73 main population:** **`13` documents**, **`5` corpus areas**, **`66` sections**, **`76` stretches**, **`1,201` main sentences** (`0` top-up).
  - Tier 1 (`unread_post_mv56`): `25` stretches, `356` sentences across `4` documents / `25` sections (from `659` eligible stretches / `7,762` sentences).
  - Tier 2 (`mv40_mv56_open_only`): `51` stretches, `845` sentences across `9` documents / `41` sections (from `139` eligible stretches / `1,992` sentences).
- **Strict zero-overlap verification (mechanically asserted in `freeze()`):**
  - `MV-33`: `7` docs excluded -> **`0` overlap**.
  - `MV-40` test half: `29` docs excluded -> **`0` overlap**.
  - `MV-42` / `MV-43`: `0` / `3` docs excluded -> **`0` overlap**.
  - `MV-51` / `MV-37`: `812` / `181` sections excluded -> **`0` overlap**.
  - `MV-61` / `MV-63` / `MV-64`: `101` / `69` / `76` stretches excluded -> **`0` overlap**.
  - **`MV-67` / `MV-71`:** `75` / `75` stretches excluded -> **`0` overlap**.
- **Local dual-3090 readers & decoding (`$0.00` USD cloud spend):**
  - Reader `A`: `c0.qwen3.8-27b-hq` (`card: c0`, `provider: local`, `temperature = 0`, `presence_penalty = 0`, `max_tokens = 4096`, `roles_a_request = 10`, `marks_a_request = 10`).
  - Reader `B`: `c2.gemma-26b` (`card: c2`, `provider: local`, `temperature = 0`, `presence_penalty = 0`, `max_tokens = 4096`, `roles_a_request = 10`, `marks_a_request = 10`).
  - Fresh seeds: bootstrap `73001` (`2,000` whole-document resamples, `95 %` CI), relabel `73002` (`10 %` share, bar `>= 0.85`), examples `73003`, folds `73004`, audit `73005`.
  - Planned Step 2 requests per reader: `1,617` `label` (`147` chunks × `11` tasks) + `165` `relabel` (`15` chunks × `11` tasks) = **`1,782` total requests per reader** (`3,564` combined; `0` sent in Step 1).

---

## 3. Pre-registered exhaustive verdict rules (D-034)

Evaluated mechanically by `experiments.d112_v4_hybrid_scheme.evaluate_verdict` against the D-023-audited MV-67 v3 reference (`overall_role_kappa = 0.6126`, `outside_mean_share = 0.0381`, `6/8` roles `>= 0.60`, `7/9` marks `>= 0.60`, mean mark `kappa = 0.6645`; unpaired fresh-population benchmark):

0. **`invalid_run` (integrity precondition):** Triggered if `n_both_roles / 1,201 < 0.95`, OR either reader fails `relabel` (`micro_share < 0.85` or any of the `11` tasks fails to hold), OR any core metric is missing.
1. **`supports hybrid v4`** — requires **all four** conditions `V1`–`V4`:
   - **`V1` (Coverage preserved):** `outside_mean <= 0.0581` (within `+2.00` pp of MV-67 `0.0381`) AND `outside_A <= 0.25` AND `outside_B <= 0.25`.
   - **`V2` (Rolled-up parent roles advance):** Rolled-up 8-role overall `kappa >= 0.6326` (`+0.0200` over `0.6126`), **OR** (rolled-up 8-role overall `kappa >= 0.6126` **AND** rolled-up parent roles `>= 0.60` reaches `>= 7/8`).
   - **`V3` (Hybrid 9-role reliability holds):** Hybrid 9-role overall `kappa >= 0.6000` **AND** `>= 7/9` hybrid roles achieve `kappa >= 0.60`.
   - **`V4` (Marks advance):** (Rolled-up parent marks `>= 0.60` reaches `>= 8/9` **AND** hybrid marks `>= 0.60` reaches `>= 8/10`), **OR** (rolled-up mean mark `kappa` improves by `>= +0.0200` with `>= 7/9` rolled-up and `>= 8/10` hybrid marks `>= 0.60`).
2. **`does not advance over v3`** — triggered if **any** failure condition `F1`–`F4` holds (given valid run and `supports hybrid v4` not met):
   - **`F1` (Rolled-up role degradation):** Rolled-up 8-role overall `kappa < 0.6026` (`delta < -0.0100`) **AND** rolled-up parent roles `>= 0.60` is `<= 6/8`.
   - **`F2` (Hybrid role collapse):** Hybrid 9-role overall `kappa < 0.5800` **OR** `< 6/9` hybrid roles achieve `kappa >= 0.60`.
   - **`F3` (Coverage breakdown):** `outside_mean > 0.0881` (`> +5.00` pp above `0.0381`) **OR** either reader `> 0.25`.
   - **`F4` (No advance on any front):** Rolled-up role `delta <= 0`, rolled-up roles `<= 6/8`, rolled-up marks `<= 7/9`, and hybrid overall role `kappa <= 0.6126`.
3. **`mixed / partial advance`** — all remaining valid outcomes where neither `supports hybrid v4` nor `does not advance over v3` triggers.

---

## 4. Step 1 provenance, SHA-256 manifest & Step 2 commands

- **TDD provenance:** Initial red tests committed at `66d3dcd8bdc5ac631b6f5e79c2e7e59fbb113bc3` (`gq` lease `fffd3e85d5`, `cpu:2`, threads `2`, intended `ImportError`); green implementation + `6/6` offline unit tests passed at `70e1710e4cd2666316b7420e4e4aed434bca6378` (`gq` lease `edf0c26419`, `cpu:2`, threads `2`, `0` skips, `OK`). Following independent D-034 review of PR `#1491`, 4 bounded repair tests (zero stale role names/ranges, zero stale mark names, `0.6026`/`0.6025` float boundary, missing/empty SHA-256 refusal in `verify_freeze`) were shown failing red (`gq` lease `f3c69078f4`, `cpu:2`, threads `2`, `4/10` failing) and then passing green (`gq` lease `267b033595`, `cpu:2`, threads `2`, `10/10` passing, `0` skips, `OK`).
- **Freeze execution:** `gq` lease **`52b9e24081`** (`cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`, exit `0`, `0` model requests, `0` fits, `$0.00` USD; strictly 4 private freeze files, zero `run/` directory, zero journals; `sections.jsonl` and `rollup_map.json` bit-identical to initial freeze).

### 4.1 SHA-256 manifest

| Artifact | Scope | SHA-256 |
| --- | --- | --- |
| `output/moves/mv73-r313/scheme.json` | Private freeze | `682fbb129f2e4d01e437942688a2a3256666feabf0610c2a89c98fdae743a3fe` |
| `output/moves/mv73-r313/rollup_map.json` | Private freeze | `ae46a1d19a9f9181a71528e4ba22a69fc80cf8b2f405041a4109244f56d4f6ea` |
| `output/moves/mv73-r313/sections.jsonl` | Private freeze (fresh 13-doc) | `6f00a9af9d5c58c7c8031cbb5689696e329646da699dd61c66ab0ae1ed642e46` |
| `output/moves/mv73-r313/freeze.json` | Private freeze | `eb78ff50ee1600d13cd36687968fce3b064159cab9cb0474c3528887104ec89a` |
| `experiments/preregistration/d112_v4_hybrid_scheme.json` | Tracked preregistration | `fbfddc6f9ad0da40e7c1093a6cf89bb88944c0e33c13584d6c3107b58f358fc3` |
| `experiments/d112_v4_hybrid_scheme.py` | Tracked code | `2fcfdf75e7aea54d8d6c5e343cc47b499ee9cfcf4872705539d52b986655528e` |
| `experiments/d114_atomic_scheme.py` | Pinned upstream code | `fbcf37765be6ab132f71d6185570502ac1b46b0ede847edf5d69a05e72f570cb` |
| `experiments/d112_v3_scheme.py` | Pinned upstream code | `e6c4453f85734c30d4fe565d7faaeb774a790ca68511bb2e66315c5910119019` |
| `experiments/closed_labelling.py` | Pinned upstream code | `3bd0ead13a3733f9bc5eae93677cd843a5e4a3ff776d1bb63dbeec07b87698ca` |
| `experiments/card_rule.py` | Pinned upstream code | `737bc7e3bfdbef22e860d725431f0936964752eaf4a762612420ebdbec9410df` |
| `output/moves/mv67-r313/scheme.json` | Pinned MV-67 upstream | `516c97ed6f1c31aa4cdb023a7e0efaa25899ca29aa6649d23848532d3cbfe55b` |
| `output/moves/mv67-r313/sections.jsonl` | Pinned MV-67 exclusion | `4123c97cc9c167ff5301155ec5bf79a823b44fc73178e83ca236b7b8846138b2` |
| `output/moves/mv67-r313/freeze.json` | Pinned MV-67 upstream | `7544f63a4fafd0ee9e8636fc44dd48c80288fc083c31b56d098af6e1da3faa9a` |
| `output/moves/mv67-r313/run/report.json` | Pinned MV-67 reference | `916646d7c8d0ec4606b1fae9c6fb464ecf5a246b0b3557ba9bec8c8329081000` |
| `output/moves/mv71-r313/scheme.json` | Pinned MV-71 upstream | `4eb977a0b66464533a98186caafdc122474f34f9f8ef5ebec58562f9ee7e9d0a` |
| `output/moves/mv71-r313/rollup_map.json` | Pinned MV-71 upstream | `e4c97fd3f305b510350624daa6cb2688f8a6b0eff785b8a485f464a490f90372` |
| `output/moves/mv71-r313/sections.jsonl` | Pinned MV-71 exclusion | `4123c97cc9c167ff5301155ec5bf79a823b44fc73178e83ca236b7b8846138b2` |
| `output/moves/mv71-r313/freeze.json` | Pinned MV-71 upstream | `9cc0825e96b32946a652a0b3d101e92db026885ea7fb207131b5d26b335b52ab` |

### 4.2 Planned Step 2 CLI commands (after independent D-034 review & merge; `$0.00` USD)

```sh
# Parallel local 3090 readers on c0 (qwen3.8-27b-hq) and c2 (gemma-26b):
/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 90m -n "embed-write MV-73 label A" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_v4_hybrid_scheme label A \
  --out /work/embed-write/output/moves/mv73-r313 --prereg experiments/preregistration/d112_v4_hybrid_scheme.json

/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 60m -n "embed-write MV-73 label B" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_v4_hybrid_scheme label B \
  --out /work/embed-write/output/moves/mv73-r313 --prereg experiments/preregistration/d112_v4_hybrid_scheme.json

# D-089 conditional model unloads on c0 and c2 after each reader finishes:
/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 1m -n "embed-write MV-73 unload c0" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c0.qwen3.8-27b-hq

/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 1m -n "embed-write MV-73 unload c2" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c2.gemma-26b

# Hybrid report + deterministic rolled-up benchmark vs MV-67 v3 reference:
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-73 read" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  /work/embed-write/.venv/bin/python -m experiments.d112_v4_hybrid_scheme read \
  --out /work/embed-write/output/moves/mv73-r313 --prereg experiments/preregistration/d112_v4_hybrid_scheme.json

/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-73 compare" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  /work/embed-write/.venv/bin/python -m experiments.d112_v4_hybrid_scheme compare \
  --out /work/embed-write/output/moves/mv73-r313 --mv67-dir /work/embed-write/output/moves/mv67-r313 \
  --prereg experiments/preregistration/d112_v4_hybrid_scheme.json
```
