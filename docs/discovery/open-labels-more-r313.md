# MV-56 · Open labels of further sections, and whether MV-41's codebook holds them

**Steps 1–3 run and audited (R313/A333 step 1, 2026-12-14; R313/A334 steps 2 and 3, 2026-12-14 to 2026-12-15; Claude/Gemini lane, D-008; D-023 audit passed with notes, 678/678 checks, 0 mismatches, PR #1410 `issuecomment-7719534998`, written by a language model, no person confirmed it).** Both parts have been run and audited to their readings, counts and figures only. No phrase or reply of MV-40 or MV-56 was opened by the run lane. The rule stands in row MV-56 of `docs/todo-09-corpus.md`, the record in `experiments/preregistration/open_labels_more.json`.

## What it asks

1. **Part 1:** what do MV-40's two readers say, by the same prompt and rules, about the next stretches of MV-40's own order? MV-40's figures and readings, beside MV-40's.
2. **Part 2, only after MV-41's seal:** how many of the new answers fit no entry of the sealed codebook, against the same share of the answers it was made from? A test of the codebook, which it cannot change. Part 2 tests the codebook's coverage, which it cannot change; it is no test that its roles would be made again (row MV-56, "What part 2 cannot say").

## Population

| Part of MV-40's discovery order | Stretches | Sentences | Sections |
| --- | ---: | ---: | ---: |
| Read by MV-40 | 189 | 3,007 | 126 |
| Beyond its stop | 998 | 12,735 | 859 |
| of these in MV-37's sections, left out | 4 | 81 | 2 |
| of these in MV-51's sections | 0 | 0 | 0 |
| **Drawn here** | **124** | **2,006** | **95** |
| of these in sections MV-40 read in part | 50 | 1,007 | 28 |
| of these in documents MV-40 read | 124 | 2,006 | 95 |
| Left after this row | 870 | 10,648 | 783 |

A section can give stretches to more than one line, so the sections do not add up.

**No new document.** The 2,006 sentences come from 15 documents in 5 of the 7 areas. Of the discovery half's 33 documents MV-40 used up 17, and one more falls out because only sections MV-37 read were left in it. So this sample is fresh in its sentences only, and a kind that other documents hold is not found here. No document of the test half is in the plan.

## The freeze

- `output/moves/mv56-r313/freeze.json` (private), sha256 `282b098eebb987a62d3ca216f1bb26d0ad3d7716e702a990e76ddc8522741c63`, made at commit b3b2c93 under lease 20d199bfcc. The plan rebuilt equal to it, and `smoke`, `annotate`, `read` and `place` refused.
- Module sha256 `d6595385d01185b2bbf156be29c756cf2ab9bbb3f8c52997fe4cc2de09e3fd9f`. It runs `open_labels.py` and `open_codebook_keyed.py` as they stand; neither file is changed.
- 245 first requests a reader; 497,138 words as sent with the smoke's prompt left out, the longest prompt 5,829 words. 39 pairs of sentences in one request begin alike, 6 sentences are not checked.
- DeepSeek: estimate 0.495 USD, cap 0.743 USD, at the peak price read on 2026-12-14 (0.30 in, 1.20 out per million). With it the line comes to at most about 13.78 of 18 USD: 0.59 spent, 0.15 for MV-41, 5.20 for MV-42, 7.10 for MV-44, the last two rough.
- The same page says that `deepseek-flash` is now served by DeepSeek-V4.1-Flash-1214. Reader D may so not be the model MV-40 asked.

## How step 2 runs (lane A334)

After the record is on origin/main, from a checkout that holds it. The two jobs can be queued at once; each goes on where it stopped by the same command. Before D's smoke the lane reads the provider's model listing (a GET), since a wrong model name would use up the smoke's tries, and compares the frozen caps of MV-41's G3 and MV-42 with the sum above.

```bash
cd /work/embed-write-worktrees/<run lane>
git fetch origin
GQ=/work/gpuqueue/bin/gq; PY=/work/embed-write/.venv/bin/python; KEYS=/work/embed-write/.env
CAPS="env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1"
again() {  # runs a command until it ends otherwise than with "waiting:"
  local log rc; log=$(mktemp)
  while :; do
    "$@" 2>&1 | tee $log; rc=${PIPESTATUS[0]}
    [ $rc = 0 ] && return 0
    grep -q '^waiting' $log || return $rc
    sleep 300
  done
}
unload() {  # D-089's command
  $GQ run -c llm=$1 -e 1m -n "embed-write MV-56 unload" -- bash -c '
    n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
    [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
    . /work/gpuqueue/.env
    printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
      curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ $1
}
M="$PY -m experiments.open_labels_more"
# the local half, on card c0
L=c0.qwen3.8-27b-hq
( again $GQ run -c llm=$L -e 65m -n "embed-write MV-56 L" -- $CAPS bash -c "$M smoke L --env-file $KEYS && $M annotate L --env-file $KEYS"; echo "L ended with $?"; unload $L ) &
# the DeepSeek half, no card and no lease
( again $CAPS $M smoke D --env-file $KEYS && again $CAPS $M annotate D --env-file $KEYS; echo "D ended with $?" ) &
wait
$GQ run -c cpu:4 -e 3m -n "embed-write MV-56 read" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $M read
```

## How step 3 runs

Only when part 1 gave reading (3) and the hashes of MV-41's seal stand under `docs/` on origin/main. In the same shell, after `git fetch origin`:

```bash
G=c0.granite-4.1-30b
again $GQ run -c llm=$G -e 100m -n "embed-write MV-56 place" -- $CAPS $M place --env-file $KEYS; echo "place ended with $?"; unload $G
```

It prints counts and entry numbers only. The answers without a place stand in `output/moves/mv56-r313/stability.json`, which nobody opens before MV-42 is frozen.

---

## Run record (R313/A334, 2026-12-14 to 2026-12-15; audited under D-023)

> **Audited (D-023, PR #1410 `issuecomment-7719534998`):** passes with notes — **678 / 678** independent recomputations from raw journals, freezes, and MV-41 sealed files, **0 mismatches**, **0 blocking findings** (*written by a language model; no person confirmed it*).

### Jobs, leases, exit codes, and logs kept

| Stage | Claim / model | Lease id | Exit code | Wall / GPU | Log kept | Notes |
| --- | --- | --- | ---: | --- | --- | --- |
| D (`smoke` + `annotate`) | cloud (`deepseek-flash`), no card/lease | none | `0` | ~8m (16:19–16:27 UTC) | `/tmp/a334/D.log` | 278 requests total (smoke: 1 request, 10/10 `a` and `b`, `words: 5829`, `prompt_tokens: 7527`, `completion_tokens: 428`, `cut: false`, `0.0027717` USD; full pass complete) |
| L context check + `smoke` + `annotate` | `llm=c0.qwen3.8-27b-hq` (`qwen3.8-27b`) | `e9c4b89134` | `0` | 57m of 65m | `/tmp/a334/L.log` | Context-size proof before smoke (`/tmp/a334/ctx.py`, GET `/upstream/c0.qwen3.8-27b-hq/v1/models`): `status: 200`, `max_model_len: [32768]`, `need_with_tenth_to_spare: 12848` for longest prompt (5,829 words); smoke: 3 requests, 9/10 `a` and `b` (1 `wrong beginning`), `prompt_tokens: 7957 / 7752 / 7594`, `completion_tokens: 547 / 276 / 71`, `cut: false`; 318 requests total, `without_schema: false` |
| L unload (D-089) | `llm=c0.qwen3.8-27b-hq` | `e478944dcc` (cancelled) | `1` (cancelled) | — | `/tmp/a334/L.log` | Skipped / lease released: `c0.qwen3.8-27b-hq` was already unloaded from GPU 1 and replaced by `c0.granite-4.1-30b` while `e478944dcc` was queued (`#3`). |
| Part 1 `read` (run once) | `cpu:4` (threads capped at 4, D-081) | `1fad2fd2ac` | `0` | 1m of 3m | `/tmp/a334/read.log` | Wrote private `output/moves/mv56-r313/results.json`; peak 0.6 threads of 4 claimed. |
| Part 2 `place` | `llm=c0.granite-4.1-30b` (G1) | `28a76d63fb` | `0` | 58m of 100m | `/tmp/a334/place.log` | MV-41 seal stood on `origin/main` (`codebook_sha256: b266c8c62d54e3569f3638c19d7573bfc236e5eef1bbf30a569e17a850843c17`, `marks_sealed: false`); wrote private `output/moves/mv56-r313/stability.json` (not opened). |
| G1 unload (D-089) | `llm=c0.granite-4.1-30b` | `6f166b2987` | `0` | <1m of 1m | `/tmp/a334/place.log` | Unloaded cleanly (`OK`); `gq status` afterward showed `llama-swap models: none loaded`. |

### Requests, tokens, and DeepSeek spend

| Reader / stage | Requests (tries) | Lost / refused / cut | Prompt tokens | Completion tokens | DeepSeek spend (USD) | Cap (USD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Part 1 L (`c0.qwen3.8-27b-hq`) | 318 (318) | 0 / 0 / 0 | 908,239 | 119,627 | — | — |
| Part 1 D (`deepseek-flash`) | 278 (278) | 0 / 0 / 0 | 746,576 | 84,345 | 0.3251868 | 0.7429743 |
| Part 2 G1 (`c0.granite-4.1-30b`, `place_a`) | 212 | 0 `ids_not_asked` | longest: 664 (459 words, 15.97 s) | — | — | — |

- **DeepSeek spend and new line total:** MV-56 spent **0.3251868 USD** (~0.33 USD, 0.66 of its 0.495 USD estimate and well under its 0.743 USD cap; includes smoke's 0.0027717 USD). Actual DeepSeek spend to date across merged records is **0.9080 USD** (0.5828 MV-40 + 0.00 MV-41 + 0.3252 MV-56; `0.915` USD if rounding MV-40 to `0.59`). With MV-42's frozen cap (`5.8423257` USD in `experiments/preregistration/candidate_test.json`) and rough MV-44 (`7.10` USD), the live projected line total is **13.85 USD** of 18 USD (compared with `13.37` / `14.01` USD under MV-56's conservative pre-freeze formulas), well under the 18 USD ceiling.

### Part 1 reading (audited, D-023)

- **Reading (3):** `"the open labels can be consolidated"` — *one local language model and one cloud language model, 15 documents of five of the seven areas, all of them among MV-40's 33, 69 % of the sentences from sections of over 40 sentences, no expert or operator judgment*.
- **Leads to:** part 2 of this row, once MV-41 has sealed its codebook (run and audited below).

#### Part 1 headline figures beside MV-40

| Metric | MV-56 L (n=2,006) | MV-56 D (n=2,006) | MV-40 L (n=3,007) | MV-40 D (n=3,007) |
| --- | ---: | ---: | ---: | ---: |
| Answered `a` / `b` | 1,993 / 1,993 | 2,005 / 2,005 | 2,977 / 2,977 | 2,943 / 2,943 |
| Without `a` (bar > 0.10) | 0.0065 | 0.0005 | 0.0100 | 0.0213 |
| Distinct `a` | 1,973 | 1,993 | 2,948 | 2,918 |
| Median words `a` (> 12 words) | 7 (0) | 6 (0) | 7 (0) | 6 (0) |
| Top 10 phrases `a` (bar > 0.60) | 0.0130 | 0.0105 | 0.0090 | 0.0093 |
| Top 10 first words `a` | 0.5354 | 0.4831 | 0.5484 | 0.4373 |
| `nothing` in `b` | 0.1495 | 0.0638 | 0.1606 | 0.0928 |
| `nothing` or missing `b` | 0.1550 | 0.0643 | 0.1689 | 0.1121 |
| Distinct `b` | 1,483 | 1,753 | 2,108 | 2,471 |
| Median words `b` (> 12 words) | 6 (0) | 5 (0) | 6 (0) | 4 (0) |
| Top 10 first words `b` | 0.8983 | 0.4746 | 0.9059 | 0.4353 |

- **Missing by reason (MV-56):** L had 13 `wrong beginning` in `a` and 13 in `b` (0 `not given`, `doubled`, `empty`, `no JSON`; `from_two_replies: 0`); D had 1 `wrong beginning` in `a` and 1 in `b` (0 for all others; `from_two_replies: 0`).

#### Part 1 beside, deciding nothing: by area and section length

| Slice | Sentences | L without `a` | L top-10 `a` | L `nothing` `b` | D without `a` | D top-10 `a` | D `nothing` `b` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Area 2 | 535 | 0.0112 | 0.0206 | 0.1059 | 0.0000 | 0.0187 | 0.0374 |
| Area 3 | 361 | 0.0028 | 0.0360 | 0.1639 | 0.0000 | 0.0360 | 0.0582 |
| Area 5 | 361 | 0.0055 | 0.0305 | 0.1421 | 0.0000 | 0.0332 | 0.0637 |
| Area 6 | 360 | 0.0000 | 0.0389 | 0.1472 | 0.0000 | 0.0333 | 0.0722 |
| Area 7 | 389 | 0.0103 | 0.0488 | 0.2052 | 0.0026 | 0.0308 | 0.0979 |
| Long sections (> 40 sentences) | 1,388 | 0.0058 | 0.0094 | 0.1601 | 0.0000 | 0.0122 | 0.0720 |
| Other sections (<= 40 sentences) | 618 | 0.0081 | 0.0421 | 0.1256 | 0.0016 | 0.0227 | 0.0454 |

### Part 2 reading (audited, D-023)

- **Scope:** MV-41 sealed roles (`a`) only (`marks_sealed: false`, `codebook_sha256: b266c8c62d54e3569f3638c19d7573bfc236e5eef1bbf30a569e17a850843c17`), so part 2 placed half `a` only.
- **Half `a` reading (3):** `"the codebook has a place for the new answers about as often as for its own"` — *placed by one local language model, the one that placed MV-41's answers; 15 documents, all of them read for the codebook too; no expert or operator judgment*.
- **MV-41's 0.30 bar:** passes (`over_mv41s_bar: false`; new fits-none share `0.1064 <= 0.30`).
- **Leads to:** MV-43 and MV-44 go on with no further open reading of this half for coverage.
- **What part 2 cannot say (PR #1391 merge note #1):** this reading measures coverage alone — how often G1, which made and placed the codebook, finds a place for a new answer among the sealed roles. It is not a test that the codebook or scheme is stable (MV-41's merge hangs on group order, and wide roles absorb new answers).
- **D-023 audit notes (`issuecomment-7719534998`, LLM-built, no person confirmed it):**
  - *Per-reader fits-none breakdown (addressing MV-56's DeepSeek model-version caveat):* Reader L `204 / 1,988 = 0.1026` (5 unplaced) vs MV-41 same 15 docs `192 / 1,816 = 0.1057` (`−0.0031`) and MV-41 whole `354 / 2,960 = 0.1196`; Reader D `220 / 1,996 = 0.1102` (9 unplaced) vs MV-41 same 15 docs `227 / 1,786 = 0.1271` (`−0.0169`) and MV-41 whole `402 / 2,932 = 0.1371`. Both readers individually show slightly lower fits-none than on MV-41's same 15 documents.
  - *`"X"` mapping under `marks_sealed: false`:* 25 distinct `a` phrases (25 answers: 11 L, 14 D) received `["X"]` and are counted in `fits_none` (`399 + 25 = 424`, `moved = 0`) per the frozen rule when marks are not sealed.

| Part 2 figure (half `a`, roles) | Value |
| --- | ---: |
| Answers (`a`, L + D) | 3,998 |
| Fits none (count / share of placed-or-none) | 424 / 0.1064 |
| MV-41 fits-none share (same 15 documents) | 0.1163 |
| MV-41 fits-none share (whole MV-41 sample) | 0.1283 |
| Difference D (new − MV-41 same 15 docs) | −0.0099 |
| 95 % percentile interval (2,000 doc resamples, 0 left out) | [−0.0293, 0.0100] |
| Unplaced after 3 tries (count / share; bar > 0.10) | 14 / 0.0035 |
| Moved to other half (count / share) | 0 / 0.0000 |
| `place_a` reply misses (`wrong beginning` / all other reasons / `pairs_alike`) | 285 / 0 / 19 |

#### Part 2 beside, deciding nothing: sealed role entry shares vs. MV-56

| Entry # | Kind | Sealed share (MV-41) | Here (MV-56) |
| ---: | --- | ---: | ---: |
| 1 | role | 0.0264 | 0.0305 |
| 2 | role | 0.0441 | 0.0378 |
| 3 | role | 0.0262 | 0.0173 |
| 4 | role | 0.0734 | 0.0695 |
| 5 | role | 0.0760 | 0.0598 |
| 6 | role | 0.0808 | 0.0823 |
| 7 | role | 0.0994 | 0.0951 |
| 8 | role | 0.0331 | 0.0415 |
| 9 | role | 0.0412 | 0.0405 |
| 10 | role | 0.0385 | 0.0425 |
| 11 | role | 0.0171 | 0.0213 |
| 12 | role | 0.0360 | 0.0278 |
| 13 | role | 0.0235 | 0.0172 |
| 14 | role | 0.0262 | 0.0288 |
| 15 | role | 0.0346 | 0.0530 |
| 16 | role | 0.0246 | 0.0280 |
| 17 | role | 0.0375 | 0.0358 |
| 18 | role | 0.1289 | 0.1618 |
