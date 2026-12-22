# MV-131 Part 1 Step 1 (D-173): paragraph-presence agreement and base-rate gate on the 16 frozen D-161 labels across public OOD-01 paragraphs

- **Status:** frozen (blind CPU-only Step 1), waiting for independent D-034 review and merge. Zero LLM calls were made (`LLAMASWAP_URL=http://127.0.0.1:9`), `$0.00` USD cloud spend, zero GPU usage.
- **Provenance & caveats:** LLM-built and provisional. Two local readers on public OOD-01 text only. No person (neither expert nor operator) judged any sentence or paragraph. Agreement is not correctness. Not a gate pass. No flag, gate, or product default is changed. Private discovery (`24`/`33` documents) and locked `test_half` (`29` documents) were never opened or touched (`0` doc-ID overlap verified before freeze).
- **Row & rulings:** `MV-131` (`docs/todo-09-corpus.md`), `D-173`, `D-136`, `D-137`, `D-161`, `D-140`, `D-142`, `D-143`, `D-034`, `D-023`, `D-069`, `D-081`, `D-089`.
- **Code & tests:** `experiments/d173_mv131_paragraph_presence.py` (caller: its own CLI; unwired in product code by design, Part 2 runs only if Part 1 admits `>= 1` label), `tests/test_d173_mv131_paragraph_presence.py`.
- **Private freeze artifact:** `/work/embed-write/output/moves/mv131-r313/freeze.json` (sole file in `output/moves/mv131-r313/` before Step 2), SHA-256:

```text
41e6fad8f9e16bea05c8004d36403a080ff2b6c358f8e9fdf00bfc12f82e691a
```

## 1. Question and scope

Before building the section→paragraph→sentence hierarchy and 2–4 sentence sliding-window fallback of `D-136`/`D-137`, Part 1 tests whether paragraph-level presence is a reliable, non-trivial anchor for each of the `16` frozen `D-161` labels. Only labels that agree strictly better at the paragraph level than on the paired sentences (`table-public.jsonl`) and are neither nearly always present nor nearly always absent advance to Part 2.

## 2. Population and isolation

Public OOD-01 text only (`output/public-ood-eval/sections.jsonl` and `output/moves/mv134-r313/table-public.jsonl`):

| Quantity | Value |
| --- | --- |
| Public OOD-01 documents | `40` (`30` arXiv, `10` Gutenberg) |
| Total sentences in `table-public.jsonl` | `3,360` |
| Eligible multi-sentence paragraphs (`>= 2` sentences, `100 %` covered in `table-public.jsonl`) | `525` |
| Paired sentences across the `525` paragraphs | `2,082` |
| By source (`paragraphs`) | `arxiv`: `464`, `gutenberg`: `61` |
| By paragraph-length stratum (`paragraphs`) | `2–3` sentences: `264`, `4+` sentences: `261` |
| Deterministic `10 %` repeat slice (`seed=131001`, stratified by source × length stratum) | `53` paragraphs |
| Synthetic rule-check suite (invented multi-sentence paragraphs, zero corpus text) | `16` (`roles`) + `16` (`marks`) = `32` paragraphs (`128` label decisions per task) |

- **Isolation guard (verified before freeze):** `29` locked `test_half` doc IDs checked (`0` overlap), `33` private discovery doc IDs checked (`0` overlap), `7` MV-33 doc IDs checked (`0` overlap). Zero corpus sentences (`>= 4` words) appear in the prompt templates or synthetic rule-check cases.
- **Pinned input SHA-256:**
  - `output/public-ood-eval/sections.jsonl`: `9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc`
  - `output/moves/mv134-r313/table-public.jsonl`: `665f29fd790b0f57d6f99db3c4a081fbbd0542ee23e7a547e8e09c9344bde2c7` (matches `docs/discovery/mv134-relabel-results-r313.md`)
- **Pinned prompt & check-suite SHA-256:**
  - `roles_template`: `10f44bc8face169caebb8e720d4cebaa1817c3a94c60fc8d1cb6e08827a7d422`
  - `marks_template`: `e66f85ab548470bdec641755eff00c3fa44a9e59d4c567d1873ec7cc18edf71d`
  - `check_cases_roles`: `ceac7af950c4eca45c8cf39f5fdc188308d65ec743cda592c912e040da4881b7`
  - `check_cases_marks`: `c899541d91d03605194a43f31e3fb75e1eeab6008be6c24cc4bdcf4581922191`
- **Pinned code modules:** `18` experiment/service Python files SHA-256 pinned in `freeze.json`.
- **Prompt byte lengths across the `525` paragraphs:** `roles` `20,562`–`22,987` bytes (median `20,969`), `marks` `9,200`–`11,625` bytes (median `9,607`), all well within the 32,768-token context window.

## 3. Exact 16 frozen D-161 labels (imported verbatim)

Two binary-presence tasks per paragraph (`roles` and `marks`), requesting strict JSON mapping each of the `8` exact label names to boolean `true` or `false` (no missing/extra keys, no non-boolean values):

- **Task `roles` (`8` roles in wording M, imported from `d132.build_arms()['M']['roles']` + `v3` decision rules; `other` excluded per D-161):**
  1. `propose_or_recommend`
  2. `state_limitation_or_caveat`
  3. `compare_or_contrast`
  4. `define_or_classify`
  5. `describe_method_or_procedure`
  6. `report_finding_or_observation`
  7. `explain_mechanism_or_cause`
  8. `provide_background_or_context`
- **Task `marks` (`8` trained marks: `7` kept marks imported from `d112_v3_scheme.build_v3_scheme()['marks']` via `d132.SEVEN_MARKS` + `d135.OWN_CONCLUSION`):**
  1. `hedged`
  2. `cites_source`
  3. `quantified`
  4. `evaluative`
  5. `comparative_or_contrastive`
  6. `causal_or_explanatory`
  7. `signposting_or_metadiscourse`
  8. `states_own_conclusion`

## 4. Readers and card pinning (D-142)

Pinned via `MODELS = {who: f'{d135.CARD[who]}.{name}' for who, name in d132.READERS.items()}`:

- **Gemma:** `c2.gemma-26b` (card `c2`)
- **Qwen:** `c0.qwen3.8-27b-hq` (card `c0`)

> **Note on model ID:** `D-173` prose wrote `c0.qwen3-32b` in parentheses beside the canonical expression `MODELS = {who: f'{d135.CARD[who]}.{name}' for who, name in d132.READERS.items()}`. The canonical expression and `gq claims` both define `c0.qwen3.8-27b-hq` (`c0.qwen3-32b` is not a model on `gq`). Code, `freeze.json`, and all Step 2 commands below pin `c0.qwen3.8-27b-hq` and refuse any other `--model`.

Decoding settings: `temperature=0`, `presence_penalty=0`, `max_tokens=1024`, up to `3` parse attempts per request.

## 5. Validity bars (D-140, D-143) and D-173 admission rules

### Validity bars (evaluated per reader and task, exact unrounded fractions)

| Bar | Minimum | Basis |
| --- | --- | --- |
| Main answered | `0.95` | `525` main paragraphs |
| Repeat answered twice (`D-143`) | `0.95` | `53` repeat paragraphs |
| Label-level repeat match (`D-140`) | `0.90` | `repeat_answered_twice * 8` binary label pairs (undefined if repeat answered twice `< 0.95`) |
| Synthetic rule-check accuracy | `0.85` | `16 * 8 = 128` binary label decisions (unanswered cases score `0/8`) |

- **Repair limit:** at most **one** repair pass per `(reader, task)` for unanswered/malformed items (or full repeat pass if answered bars hold but repeat match `< 0.90`). A second repair call is refused.
- A task (`roles` or `marks`) is valid iff **both** readers pass all four bars on that task.

### Admission rule for MV-131 Part 2 (unrounded, `2,000` whole-document stratified bootstrap draws, `seed=131002`)

A label $L$ advances to Part 2 iff **all five** conditions hold:

1. Its task (`roles` or `marks`) is valid for both readers.
2. Paragraph-presence binary Cohen's $\kappa_{\text{para}}(L) \ge 0.60$.
3. Lower `95 %` whole-document bootstrap CI $\ge 0.50$.
4. $\kappa_{\text{para}}(L) > \kappa_{\text{sent}}(L)$ **strictly**, where $\kappa_{\text{sent}}(L)$ is the paired sentence-level binary Cohen's $\kappa$ between Gemma (`A`) and Qwen (`B`) on the exact same `2,082` sentences in `table-public.jsonl` (one-vs-rest for roles, binary for marks).
5. Mean reader paragraph yes-rate $\in [0.05, 0.85]$.

### Exhaustive outcomes

- `candidates_for_part2`: `>= 1` label passes all admission conditions on its valid task.
- `no_label_advances`: `0` labels pass with both tasks valid (ends `MV-131` without building the hierarchy).
- `not_measured`: at least one task fails validity after at most one repair and `0` labels pass.

### Descriptive diagnostics reported beside (deciding nothing)

For each label on a valid task: per-reader paragraph yes-rates, agreed-yes rate, implied paragraph-presence $\kappa_{\text{implied}}(L)$ from stored sentence labels in `table-public.jsonl`, `arxiv` vs `gutenberg` strata, paragraph-length strata (`2–3` vs `4+` sentences), and per-reader paragraph-vs-sentence mismatch rates (`para_yes_sent_no` and `para_no_sent_yes`).

## 6. Step 2 commands (run only after independent D-034 review and merge)

Per reader: `16` check + `525` main + `53` repeat = `594` requests per task (`1,188` total per reader across `roles` and `marks`). Estimates include model load time (`~6` min on `c2`, `~3` min on `c0`) and `30 %` headroom: Gemma `45m`, Qwen `110m`. Run Gemma (`c2`) and Qwen (`c0`) in parallel under separate leases.

```bash
# 1. Verify freeze before any GPU lease
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-131 verify-freeze" -- env PYTHONPATH=. LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.d173_mv131_paragraph_presence verify-freeze

# 2. Gemma (c2): check + read for roles and marks
/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 45m -n "embed-write MV-131 read gemma" -- bash -c 'export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; PY=/work/embed-write/.venv/bin/python; $PY -m experiments.d173_mv131_paragraph_presence check --reader gemma --task roles --model "$GQ_MODEL" && $PY -m experiments.d173_mv131_paragraph_presence read --reader gemma --task roles --model "$GQ_MODEL" && $PY -m experiments.d173_mv131_paragraph_presence check --reader gemma --task marks --model "$GQ_MODEL" && $PY -m experiments.d173_mv131_paragraph_presence read --reader gemma --task marks --model "$GQ_MODEL"'

# 3. Qwen (c0): check + read for roles and marks (run in parallel with Gemma)
/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 110m -n "embed-write MV-131 read qwen" -- bash -c 'export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; PY=/work/embed-write/.venv/bin/python; $PY -m experiments.d173_mv131_paragraph_presence check --reader qwen --task roles --model "$GQ_MODEL" && $PY -m experiments.d173_mv131_paragraph_presence read --reader qwen --task roles --model "$GQ_MODEL" && $PY -m experiments.d173_mv131_paragraph_presence check --reader qwen --task marks --model "$GQ_MODEL" && $PY -m experiments.d173_mv131_paragraph_presence read --reader qwen --task marks --model "$GQ_MODEL"'

# 4. Score (CPU)
/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-131 score" -- env PYTHONPATH=. LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.d173_mv131_paragraph_presence score

# 5. Optional single repair pass (only for a (reader, task) that failed validity; at most once)
# /work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 25m -n "embed-write MV-131 repair gemma" -- bash -c 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d173_mv131_paragraph_presence repair --reader gemma --task <roles|marks> --model "$GQ_MODEL"'
# /work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 60m -n "embed-write MV-131 repair qwen" -- bash -c 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d173_mv131_paragraph_presence repair --reader qwen --task <roles|marks> --model "$GQ_MODEL"'

# 6. Unload models after last stage (D-089)
/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 1m -n "embed-write MV-131 gemma unload" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c2.gemma-26b

/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 1m -n "embed-write MV-131 qwen unload" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c0.qwen3.8-27b-hq
```
