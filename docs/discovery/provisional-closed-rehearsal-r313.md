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

## Step 2 run results (unaudited until D-023 audit)

> **Disclaimer (D-110, D-023):** **LLM-built, provisional scheme under D-110, unaudited until D-023 clean-room audit, zero expert/operator judgment, decides nothing for MV-43/MV-44/MV-46.** All figures below are from local `c0` model runs (`0.00` USD cloud spend) over the merged Step 1 freeze (`96cec143e30c710175525ef527da3db4cbf3d60c`, `1,507` main sentences, `0` top-up sentences).

- **Lane & execution date:** `R313/A352` (2026-12-15), worktree `/work/embed-write-worktrees/r313-a352`, private run directory `/work/embed-write/output/moves/mv61-r313/run/`.
- **Premise hashes verified before first request:**
  - `run/plan.json`: `0693670f018c94c072ac4d2702feced9a19f42bfa5e4ea6ace7333ce1dd2f9d7`
  - `freeze.json`: `96ca04380c9396b56da038be47a9ffed71a021938f1e3837126311a4aaed17b9`
  - `experiments/preregistration/provisional_closed_rehearsal.json`: `beb9dcc24a5bef368b21ab5b583e19bbfc26c06aae9c29cd9faca85b5ca42fe7`

### Leases, model unloads (D-089), request counts, and runtimes

- **Reader A (`c0.qwen3.8-27b-hq`, `llm=c0.qwen3.8-27b-hq`):**
  - **Lease:** `823dbd4f59` (`-e 180m`, revised to `--remaining 50m` after 184 replies at ~2.86 s/req), `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`, exit `0`, log `/tmp/a352/label_A.log`.
  - **Elapsed:** `39m03s` (`2026-12-15T06:06:21Z` to `06:45:24Z`, including initial ~159 s model load).
  - **Requests & tokens:** `first_requests = {label: 940, relabel: 95}`, `sent = 1,035`, `replies = 1,035`, `retries = 0`, `lost = 0`, `cut = 0`, `jobs_unanswered = 0`, `unanswered_sentences = 0`, `replies_without_tokens = 0`, `tokens_in = 1,524,541`, `tokens_out = 33,939`, `reported_model = ["qwen3.8-27b"]`, cloud spend `$0.00`.
  - **Unload (D-089):** Immediately upon lease `823dbd4f59` exit, queued `c0.gemma-26b` lease `76b6ecce03` took GPU 1 and evicted `c0.qwen3.8-27b-hq`. Verified `c0.qwen3.8-27b-hq` absent from `gq status` (`llama-swap models`); redundant queued unload lease `67c4d728eb` was cancelled via `gq release 67c4d728eb`.
- **Reader B (`c0.gemma-26b`, `llm=c0.gemma-26b`):**
  - **Model metadata (`GET /upstream/c0.gemma-26b/v1/models`):** `id = "c0.gemma-26b"`, `owned_by = "vllm"`, `root = "cyankiwi/gemma-4-26B-A4B-it-qat-AWQ-INT4"`, `max_model_len = 65536`.
  - **Lease:** `9c43861ca9` (`-e 180m`, revised to `--remaining 10m` after 795 replies at ~0.62 s/req; earlier attempt under lease `7fce595e1c` exited with `waiting:` while model was still loading before retry-on-`waiting:` was enabled), `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`, exit `0`, log `/tmp/a352/label_B.log`.
  - **Elapsed:** `18m04s` total under lease (`2026-12-15T06:46:36Z` to `07:04:40Z`), of which `13m59s` was labelling (`06:50:41Z` to `07:04:40Z`) after ~4m05s model-load wait.
  - **Requests & tokens:** `first_requests = {label: 940, relabel: 95}`, `sent = 1,035`, `replies = 1,035`, `retries = 0`, `lost = 0`, `cut = 0`, `jobs_unanswered = 0`, `unanswered_sentences = 0`, `replies_without_tokens = 0`, `tokens_in = 1,508,566`, `tokens_out = 33,829`, `reported_model = ["c0.gemma-26b"]`, cloud spend `$0.00`.
  - **Unload (D-089):** Lease `36e006a43f` (`llm=c0.gemma-26b`, `-e 1m`, log `/tmp/a352/unload_B.log`), `POST /api/models/unload/c0.gemma-26b` returned `OK`; verified `llama-swap models: none loaded` in `gq status`.
- **Report (`experiments.closed_labelling report`):**
  - **Lease:** `5d93c17505` (`cpu:4`, `-e 5m`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`), exit `0`, log `/tmp/a352/report.log`.

### Mechanical gate outcomes (Gates 3, 4, 6, 7, 8, 9 — unaudited, LLM-built/provisional)

- **Sentences:** `main = 1,507`, `top_up = 0`. **Unanswered sentences:** `0` across all tasks (`roles`, `mark-1`, `mark-3`, `mark-4`, `mark-5`) for both Reader A and Reader B.
- **Unsure mark answers:** Reader A: `mark-1 = 0`, `mark-3 = 0`, `mark-4 = 0`, `mark-5 = 1`; Reader B: `mark-1 = 1`, `mark-3 = 0`, `mark-4 = 0`, `mark-5 = 8`.
- **`outside` (`other` role bucket) share:** Reader A `0.1088` (`10.88%`), Reader B `0.2190` (`21.90%`), mean share `0.1639` (`16.39%`), kappa `0.4789` (`1,507` sentences).
- **Gate 3 (`kappa`, bar `>= 0.60`):** **FAIL (`holds = false`)** — `5` of `9` categories pass (`role-3`, `role-13`, `mark-1`, `mark-4`, `mark-5`); `4` miss (`role-7`, `role-9`, `role-11`, `mark-3`):

| Opaque slot | Kind | Sentences | Share A | Share B | Mean share | Kappa | Gate 3 (`>= 0.60`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `role-3` | role | 1,507 | 0.0750 | 0.0610 | 0.0680 | 0.7542 | pass |
| `role-7` | role | 1,507 | 0.0166 | 0.0219 | 0.0192 | 0.5431 | fail |
| `role-9` | role | 1,507 | 0.0544 | 0.0319 | 0.0431 | 0.5352 | fail |
| `role-11` | role | 1,507 | 0.0750 | 0.0829 | 0.0790 | 0.5895 | fail |
| `role-13` | role | 1,507 | 0.6702 | 0.5833 | 0.6267 | 0.6384 | pass |
| `mark-1` | mark | 1,506 | 0.0657 | 0.0837 | 0.0747 | 0.7169 | pass |
| `mark-3` | mark | 1,507 | 0.1015 | 0.1964 | 0.1490 | 0.5757 | fail |
| `mark-4` | mark | 1,507 | 0.1347 | 0.1785 | 0.1566 | 0.8098 | pass |
| `mark-5` | mark | 1,499 | 0.1541 | 0.2021 | 0.1781 | 0.6986 | pass |

- **Gate 4 (`soft labels`, `most_without <= 0.15`):** **PASS (`holds = true`)** — sentences without a soft label: `roles = 0/1,507`, `mark-1 = 1/1,507`, `mark-3 = 0/1,507`, `mark-4 = 0/1,507`, `mark-5 = 8/1,507`.
- **Gate 6 (`relabelled`, `share = 0.10`, bar `>= 0.85`):** **PASS (`holds = true`)** — all 10 reader×task relabel checks pass (`0` unanswered):
  - Reader A: `roles = 143/145 (0.9862)`, `mark-1 = 162/162 (1.0000)`, `mark-3 = 154/154 (1.0000)`, `mark-4 = 151/151 (1.0000)`, `mark-5 = 138/138 (1.0000)`.
  - Reader B: `roles = 144/145 (0.9931)`, `mark-1 = 162/162 (1.0000)`, `mark-3 = 152/154 (0.9870)`, `mark-4 = 150/151 (0.9934)`, `mark-5 = 137/138 (0.9928)`.
- **Gate 7 (`examples`, `least = 50`, `documents >= 3`, `areas >= 2`):** **FAIL (`holds = false`)** — `7` of `9` categories pass; `2` miss on agreed-example count (`role-7`: `16` agreed examples across `6` docs / `3` areas; `role-9`: `36` agreed examples across `6` docs / `4` areas). Passing counts: `role-3 = 79 (9 docs, 4 areas)`, `role-11 = 74 (7 docs, 4 areas)`, `role-13 = 816 (9 docs, 4 areas)`, `mark-1 = 83 (7 docs, 4 areas)`, `mark-3 = 142 (9 docs, 4 areas)`, `mark-4 = 198 (8 docs, 4 areas)`, `mark-5 = 201 (9 docs, 4 areas)`.
- **Gate 8 (`folds`, `number = 5`):** **PASS (`holds = true`)** — `5` document-held-out folds across `9` documents with `main_sentences = [358, 257, 247, 350, 295]`.
- **Gate 9 (`audit sample`, `number = 30`):** **PASS (`holds = true`)** — `30` sentences drawn into private `audit.json` (`only: "the sample was drawn; nobody has read it"`).

### Step 2 private output hashes (sha256)

- **`output/moves/mv61-r313/run/requests-A.jsonl`:** `64b17c434bf16cf2b410f9ae2c540fc6dba644c7afaaa61569fdd08f33172b57` (`1,041,334` bytes)
- **`output/moves/mv61-r313/run/requests-B.jsonl`:** `abebfe0f13265bc12b99a72fdc1b647d9394952c10c03e87de9d8c5bd85102f4` (`1,043,356` bytes)
- **`output/moves/mv61-r313/run/report.json`:** `17466e3387ee3f48e13cb529bcb99b6e0eb8bc7b9f8dd731f6aada3eb86325da` (`9,213` bytes)
- **`output/moves/mv61-r313/run/table.jsonl`:** `3a024aadb9d8e665c0103e135c15735c9ab30fd2573881f32c478047144a1290` (`758,309` bytes)
- **`output/moves/mv61-r313/run/audit.json`:** `31013726ab7a1aba668b3087b68c31cee6f2ce76ca9bc29a019993b5380c4a4a` (`36,647` bytes)
