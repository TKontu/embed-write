# MV-61 · Provisional-scheme closed-labelling rehearsal: step 1 freeze (zero model requests)

> **Disclaimer (D-110):** This is a strictly **LLM-built, provisional-scheme rehearsal** built from MV-42's audited 5 passing roles and 4 passing marks with M+D-agreed examples from MV-43's audited freeze. It is **NOT** MV-44's operator-edited final scheme, carries zero expert or operator judgment, and **decides nothing for MV-43, MV-44, or MV-46**. Step 1 sent **zero model requests** (`0.00` USD cloud spend; D-034 review-gated freeze).

- **Row & lane:** MV-61 of `docs/todo-09-corpus.md`, lane `R313/A347` (2026-12-15).
- **Module & tests:** `experiments/provisional_closed_rehearsal.py` (`freeze`; caller: its own command line, unwired by design), `tests/test_provisional_closed_rehearsal.py`.
- **Preregistration record:** `experiments/preregistration/provisional_closed_rehearsal.json` (counts and hashes only; zero corpus text, zero candidate names, zero document IDs).
- **Private freeze folder:** `/work/embed-write/output/moves/mv61-r313/` (`scheme.json`, `config.json`, `sections.jsonl`, `freeze.json`, `run/plan.json`; zero journal files).
- **Freeze run evidence:** run once at clean commit `b293d916611642a16681a7af9f59a1151ef5b992`, lease `5a60ebf4b2` (`cpu:4`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`), exit 0, log `/tmp/a347/freeze.log`.

## Provisional scheme counts (opaque slot numbers only)

- **Roles (`5`):** MV-42 passing slots `role-3`, `role-7`, `role-9`, `role-11` (using its standing set-2 revision from `mv42-r313/revisions.json`), `role-13`; `3` M+D-agreed prompt examples each (`[3, 3, 3, 3, 3]`).
- **Marks (`4`):** MV-42 passing slots `mark-1`, `mark-3`, `mark-4`, `mark-5` (`no` wording and `yes_line = false` from `mv42-r313/list.json`); `3` M+D-agreed prompt examples each (`[3, 3, 3, 3]`).
- **Prompt-example source:** `mv43-r313/freeze.json` (`6` non-MV-33 test-half sections across `3` documents, strictly disjoint from MV-61's discovery-half draw and from MV-33). Validated by `experiments.closed_labelling.check_scheme`.

## Disjoint population, exclusions, and draw counts

- **Pool after MV-56's stop:** `870` stretches, `10,648` sentences in MV-40's frozen discovery-half order.
- **Excluded from `mv56_rest`:** `3` stretches (`49` sentences) belonging to an MV-33 document (caught by document-level exclusion); `0` test-half docs, `0` MV-42 docs, `0` MV-43 docs, `0` MV-40 drawn stretches, `0` MV-56 drawn stretches, `0` MV-51 sections, `0` MV-37 sections.
- **Eligible unread discovery pool:** `867` stretches, `10,599` sentences, `780` sections, `9` documents.
- **Drawn (`target_sentences = 1,500`, deterministic frozen order):**
  - `101` stretches, `1,507` sentences, `81` sections, `9` documents, `4` of the `7` areas (`area_2: 362`, `area_3: 319`, `area_6: 270`, `area_7: 556`; largest document share `0.1958`; `790` sentences / `52.4%` from sections of over 40 sentences; section words min `51`, median `530`, max `5,037`).
  - `0` top-up sections (`plan_population.main = {sections: 81, sentences: 1507, documents: 9}`, `top-up = {0, 0, 0}`).
- **Remaining unread discovery after MV-61:** `766` stretches, `9,092` sentences, `708` sections, `4` documents (plus the entire unread test half intact for MV-44).
- **Verified overlap checks (all `0`):** `mv33_docs = 0`, `test_half_docs = 0`, `mv42_docs = 0`, `mv43_docs = 0`, `mv40_stretches = 0`, `mv56_stretches = 0`, `mv51_sections = 0`, `mv37_sections = 0`.

## Readers, explicit gates, `first_requests`, and runtime estimate

- **Readers (`0.00` USD cloud spend; both `provider: "local"`, `base_url: null`, `price: null`, `cap_usd: null`, `timeout: 900`, `max_tokens: 4096`, `roles_a_request: 10`, `marks_a_request: 10`, `tokens_per_byte: 0.5`):**
  - **Reader A:** `c0.qwen3.8-27b-hq` (`llm=c0.qwen3.8-27b-hq`)
  - **Reader B:** `c0.gemma-26b` (`llm=c0.gemma-26b`)
- **Explicit mechanical gates (`closed_labelling.check_config`):**
  - Gate 3 (`kappa`): `least = 0.60`
  - Gate 4 (`soft`): `most_without = 0.15`
  - Gate 6 (`relabel`): `share = 0.10`, `least = 0.85`, `seed = 61001`
  - Gate 7 (`examples`): `least = 50`, `documents = 3`, `areas = 2`, `seed = 61002`
  - Gate 8 (`folds`): `number = 5`, `seed = 61003` (9 documents >= 5 folds)
  - Gate 9 (`audit`): `number = 30`, `seed = 61004`
- **Exact `first_requests` (from `run/plan.json`):**
  - Reader A: `label = 940`, `relabel = 95` (`1,035` total first requests across 1 role task + 4 mark tasks).
  - Reader B: `label = 940`, `relabel = 95` (`1,035` total first requests across 1 role task + 4 mark tasks).
- **Estimated `c0` runtime:** Each closed-labelling prompt is shorter in output tokens than MV-40's open-ended JSON (MV-40's 364 open-label jobs on `c0.qwen3.8-27b-hq` took ~80 min, ~13 s/req; MV-56's 318 jobs took ~54 min, ~10 s/req). At ~6–12 s/req, `1,035` requests take roughly **100–180 min per reader** on `c0` (revise the `gq` estimate after the first ~50 requests; both readers run sequentially on `c0` and resume idempotently from their journals).

## Hashes (sha256)

- **Private `output/moves/mv61-r313/run/plan.json`:** `0693670f018c94c072ac4d2702feced9a19f42bfa5e4ea6ace7333ce1dd2f9d7`
- **Private `output/moves/mv61-r313/freeze.json`:** `96ca04380c9396b56da038be47a9ffed71a021938f1e3837126311a4aaed17b9`
- **Private `output/moves/mv61-r313/scheme.json`:** `377b424511c54a9e67f276b35d0ffe460a8c03c0d1ba09397e4806054becd87c`
- **Private `output/moves/mv61-r313/config.json`:** `45c771e8f155a9b9aa09000937e4bf52070d8e9d7b70d114353b1b0a0469906e`
- **Private `output/moves/mv61-r313/sections.jsonl`:** `424e400c62e79ab4c9e7faf9b152aa8b596912ee5343d38a40703cd8e1b97f12`
- **Tracked `experiments/preregistration/provisional_closed_rehearsal.json`:** `beb9dcc24a5bef368b21ab5b583e19bbfc26c06aae9c29cd9faca85b5ca42fe7`
- **Module `experiments/provisional_closed_rehearsal.py`:** `2599b76d66731afacaa48e20d088fed605a75e1497ab9ec47b95451d866f588e`
- **Module `experiments/closed_labelling.py`:** `3bd0ead13a3733f9bc5eae93677cd843a5e4a3ff776d1bb63dbeec07b87698ca`

## Step 2 commands (only after step 1 passes review and merges to `origin/main`)

Run Reader A and Reader B sequentially on `c0` (both share card `c0`), unloading each model on exit per D-089, then run `report` under `cpu:4`:

```sh
# 1. Reader A (c0.qwen3.8-27b-hq; 1,035 first requests; revise estimate after ~50 requests)
/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 180m -n "embed-write MV-61 label A" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /work/embed-write/.venv/bin/python -m experiments.closed_labelling label A \
  --out /work/embed-write/output/moves/mv61-r313/run

# 2. Unload Reader A (D-089)
/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 1m -n "embed-write MV-61 unload A" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c0.qwen3.8-27b-hq

# 3. Reader B (c0.gemma-26b; 1,035 first requests; revise estimate after ~50 requests)
/work/gpuqueue/bin/gq run -c llm=c0.gemma-26b -e 180m -n "embed-write MV-61 label B" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /work/embed-write/.venv/bin/python -m experiments.closed_labelling label B \
  --out /work/embed-write/output/moves/mv61-r313/run

# 4. Unload Reader B (D-089)
/work/gpuqueue/bin/gq run -c llm=c0.gemma-26b -e 1m -n "embed-write MV-61 unload B" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c0.gemma-26b

# 5. Report (table.jsonl, audit.json, report.json; mechanical gates 3/4/6/7/8/9)
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-61 report" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  /work/embed-write/.venv/bin/python -m experiments.closed_labelling report \
  --out /work/embed-write/output/moves/mv61-r313/run
```
