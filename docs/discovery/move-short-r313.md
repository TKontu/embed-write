# MV-51 · The local reader on very short sections no row has read

The rule is row MV-51 of `docs/todo-09-corpus.md` (D-102, D-101, D-085). Step 1 (R313/A318, 2026-12-14, a Claude lane, D-008) built the module, freeze and record `experiments/preregistration/move_short.json` (reviewed and merged in PR #1378, D-034). Step 2 (R313/A322, 2026-12-14 to 2026-12-15) ran the smoke and all three local passes on card c0 (counts only). Step 3 (R313/A342, 2026-12-15, PR #1418 merge `17dd629`, reviewed head `ff19c350`) ran the frozen `read` once after row MV-42 was ticked on `origin/main` (D-101 item 1). **D-023 audited (`passes with notes`, 404/404 independent checks, 0 mismatches, PR #1418 `issuecomment-7721389963`); reading (2) stands with the cold-start replay-synchronization note below.**

## The question

Does L (`c0.qwen4-35b-a3b-iq4`) answer steadily in sections of one to four mapped sentences, and does it give the same label there after the model was unloaded and loaded again? That decides whether a label of such a section must be stored once or may be asked again.

## What was left unread

Counted from the stored freezes and the text, with no label. The second to fourth groups overlap.

| | Sections | Mapped sentences | Documents |
| --- | ---: | ---: | ---: |
| The corpus, mapped | 3,021 | 40,607 | 65 |
| In a section draw of an earlier row | 426 | 9,692 | 51 |
| In MV-37's whole documents | 181 | 4,014 | 16 |
| In MV-40's pool, both halves | 1,549 | 27,568 | 62 |
| In none of these | 1,007 | 3,092 | 32 |
| of which in a document of MV-40's test half | 194 | 1,044 | 14 |
| of which too long for MV-40's pool, in another document | 1 | 236 | 1 |
| **of which MV-51's** | **812** | **1,812** | **17** |

MV-51's sections by number of mapped sentences: 293 of one, 191 of two, 175 of three, 153 of four. One document holds 593 of them with 1,253 sentences, so every reading must also hold without that document (559 sentences in 16 documents).

**Kept unread:** MV-40's pool whole, in both halves (MV-42's two sets are the start of the test half's order, and MV-44 may draw on the rest), and every document of the test half, also its sections outside the pool.

## What exists

- `experiments/move_short.py` with `freeze`, `smoke`, `local` and `read`: a private instance of MV-37's module, which is unchanged on disk, with D-103's card rule in its own client. Every stage after `freeze` refuses until the record stands on main; `read` refuses until row MV-42 is ticked there.
- One freeze, `output/moves/mv51-r313/freeze.json` (private), sha256 `ddfb82c7a765c1d73c200b820a0658df1f0eb492f41f20233eb0a4feb714bddd`, made at commit bd4b9d0 under lease 14e37b1e83. The plan rebuilt equal to it.
- 812 requests a pass, three passes and one smoke; 632,114 words as sent a pass, the longest prompt 1,571 words.

## Step 2: what ran

L (`c0.qwen4-35b-a3b-iq4`) ran on card c0, one request at a time, against freeze sha256 `ddfb82c7a765c1d73c200b820a0658df1f0eb492f41f20233eb0a4feb714bddd` (unchanged; every journal line carries that hash). Private journal: `output/moves/mv51-r313/requests-local.jsonl`, sha256 `f15aea999c5bc6653dbca07ef6997678be6c78cba3c3dd07332b12a6af6396ad`.

| | Pass 1 (`L1`) | Pass 2 (`L2`) | Pass 3 (`L3`) |
| --- | ---: | ---: | ---: |
| Jobs with an outcome, of 812 | 812 | 812 | 812 |
| Jobs settled at the first reply / after three replies | 772 / 40 | 768 / 44 | 772 / 40 |
| Sentences asked | 1,812 | 1,812 | 1,812 |
| Sentences left unanswered | 58 | 61 | 58 |
| Requests sent | 892 | 900 | 892 |
| Retry attempts (`attempt` events) | 80 | 88 | 80 |
| Requests lost in transport / without a reply | 0 | 0 | 0 |
| Answers cut off | 0 | 0 | 0 |
| Load numbers | 2 | 2 | 3 |
| Seconds per request, median | 0.314 | 0.287 | 0.306 |
| Seconds per request, 95th percentile | 0.471 | 0.457 | 0.438 |

The seconds leave out the first request of each load that loaded the model: 32.55 s in pass 1 (load 2) and 7.34 s in pass 3 (load 3). Passes 1 and 2 ran wholly in load 2; pass 3 ran wholly in load 3, a load of its own. With the smoke (1 request), 2,685 requests were sent against the cap of 3,000. No job was sent again after it had an outcome.

**Smoke (`smoke_L`):** 1 of 1 job settled at the first reply, 2 of 2 sentences answered (0 unanswered), 0 cut off, 0 lost, load 1, 40.55 s including model load. The journal records no token/context field and the run log did not query the server status page; by the freeze the longest prompt is 1,571 words (against a 65,536-token context).

## Loads, leases and unloads

Per PR #1378 review nit 4, the step-2 runner ran each D-089 unload unconditionally (`job …; rc=$?; unload`) so a failed unload would not halt the chain.

| Stage | Lease | Load | Outcome |
| --- | --- | ---: | --- |
| Smoke, first try | `ed826ba4ad` | none | exit 1 (`waiting: card c0 holds a leased model or one that names no card`), nothing sent |
| Smoke, retry | `c0a3b2b9d5` | 1 | exit 0, complete (1 request; 1m of 5m estimated) |
| Unload after smoke | `d179e657d0` | — | exit 0 (`OK`) |
| Passes 1 and 2 (`local 1`) | `f4c1f2fb8b` | 2 | exit 0, complete (1,793 cumulative requests; 17m of 30m estimated) |
| Unload after `local 1` | `dddbb602ea` | — | exit 0 (`OK`) |
| Pass 3 (`local 3`) | `08edd26490` | 3 | exit 0, complete (2,685 cumulative requests; 8m of 15m estimated) |
| Unload after `local 3` | `38e447b3d8` | — | exit 0 (`OK`); model no longer listed in `gq status` |

## Step 3: audited reading (D-023 audit passes with notes)

> **D-023 audited (PR #1418, merge `17dd629`, reviewed head `ff19c350`, `issuecomment-7721389963`):** independent strong-model review (`ready`, 0 blocking, 1 minor nit) and D-023 clean-room audit (`passes with notes`, 404/404 independent checks recomputed from raw `freeze.json` and `requests-local.jsonl` without importing `experiments.move_short`, 0 mismatches, 0 privacy hits; LLM-built, no person confirmed or judged it).

Ran `experiments.move_short read` once (lane R313/A342, 2026-12-15) after fetching `origin/main` and confirming row MV-42 ticked there, under `gq` lease `8ba59c313f` (`cpu:4`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, D-069, D-081; numpy `2.5.5`, exit 0). Private output: `output/moves/mv51-r313/results.json`, sha256 `807037371c9026e5fe20fa8207cfeb15d0000e37664028d6f4ebef71f48fe535`, computed against freeze sha256 `ddfb82c7a765c1d73c200b820a0658df1f0eb492f41f20233eb0a4feb714bddd` and journal sha256 `f15aea999c5bc6653dbca07ef6997678be6c78cba3c3dd07332b12a6af6396ad` (step-2 leases `c0a3b2b9d5`, `f4c1f2fb8b`, `08edd26490`).

- **Frozen reading (2) (audited):** "in very short sections a second read after a reload gives the same labels"
- **Qualifier (verbatim):** "on labels of one language model under the old moves, sections of one to four sentences in 17 documents, one of which holds 69 % of the sentences, one reload, no expert or operator judgment"
- **Leads to (active):** "the rule for storing labels needs no exception for very short sections"

### Main figures (`S`, passes 1–2 share, and difference)

Whole-document bootstrap: 2,000 draws, `seed = 51001`, 17 documents sorted by raw `doc_id`, 95 % linear percentile intervals. All figures unrounded; resamples left out (`left_out`) = `0` for every figure on both sets.

| Metric | *all* (1,812 sentences, 17 docs) | *the rest* (559 sentences, 16 docs) |
| --- | --- | --- |
| Unanswered in pass 1 (`L1`) | `0.03200883002207505` (58 / 1,812) | `0.016100178890876567` (9 / 559) |
| Unanswered in pass 2 (`L2`) | `0.0336644591611479` (61 / 1,812) | `0.016100178890876567` (9 / 559) |
| Unanswered in pass 3 (`L3`) | `0.03200883002207505` (58 / 1,812) | `0.016100178890876567` (9 / 559) |
| **`S`** (passes 1 & 3, loads 2 vs 3) | **`1.0`** (95 % CI `[1.0, 1.0]`; `left_out = 0`) | **`1.0`** (95 % CI `[1.0, 1.0]`; `left_out = 0`) |
| Entering `S` | 1,754 / 1,812 (`0.9679911699779249`), 17 docs | 550 / 559 (`0.9838998211091234`), 16 docs |
| **Passes 1–2 share** (one load, load 2) | **`0.956221198156682`** (95 % CI `[0.9451156459227958, 1.0]`; `left_out = 0`) | **`0.9835164835164835`** (95 % CI `[0.9544091710758377, 1.0]`; `left_out = 0`) |
| Entering passes 1–2 share | 1,736 / 1,812 (`0.9580573951434879`), 17 docs | 546 / 559 (`0.9767441860465116`), 16 docs |
| **`S` minus passes 1–2 share** | **`0.04377880184331795`** (95 % CI `[0.0, 0.054884354077204156]`; `left_out = 0`) | **`0.016483516483516536`** (95 % CI `[0.0, 0.04559082892416224]`; `left_out = 0`) |

Rule check: pass 1 unanswered shares (`0.0320` and `0.0161`) are both ≤ `0.10`; entering `S` shares (`0.9680` and `0.9839`) are both ≥ `0.90`; lower ends of the 95 % CI for `S` (`1.0` and `1.0`) are both > `0.90` → reading (2).

Counts and loads recorded in `results.json`: `L1` (`sent: 892`, `outcome: 812`, `attempt: 80`, load `[2]`), `L2` (`sent: 900`, `outcome: 812`, `attempt: 88`, load `[2]`), `L3` (`sent: 892`, `outcome: 812`, `attempt: 80`, load `[3]`), `smoke_L` (`sent: 1`, `outcome: 1`, load `[1]`).

### Beside, deciding nothing

**By number of sentences in the section:**

| Section size | Sentences entering `S` | Documents | `S` | Unanswered in pass 1 |
| --- | ---: | ---: | ---: | ---: |
| 1 sentence | 264 | 13 | `1.0` | `0.09897610921501707` |
| 2 sentences | 368 | 13 | `1.0` | `0.03664921465968586` |
| 3 sentences | 522 | 9 | `1.0` | `0.005714285714285714` |
| 4 sentences | 600 | 11 | `1.0` | `0.0196078431372549` |

**Share of the commonest label in pass 1:** `0.2451539338654504` (L did not collapse onto a single move).

**Seconds per request by section size** (excluding requests that loaded the model: `L1` `32.553277055034414` s, `L2` none, `L3` `7.341205604956485` s):

| Section size | `L1` reqs / mean s / median s | `L2` reqs / mean s / median s | `L3` reqs / mean s / median s |
| --- | --- | --- | --- |
| 1 sentence | 350 / `0.2445684127946983` / `0.25742058048490435` | 361 / `0.2702797950587914` / `0.2257757430197671` | 350 / `0.2377692137483973` / `0.24537692297599278` |
| 2 sentences | 205 / `0.3155909034500194` / `0.3120924769900739` | 203 / `0.28503614664823274` / `0.2813696769881062` | 205 / `0.2987276312381188` / `0.29624832601984963` |
| 3 sentences | 177 / `0.37629936637829114` / `0.3587840010295622` | 177 / `0.34513625204214554` / `0.322501590999309` | 177 / `0.35523173937114944` / `0.3398849199875258` |
| 4 sentences | 159 / `0.4044465101397239` / `0.3900154649745673` | 159 / `0.37733526803105016` / `0.35556383000221103` | 159 / `0.37596387055822583` / `0.3599907379830256` |

### D-023 clean-room audit & interpretive notes (`issuecomment-7721389963`)

1. **Cold-start replay-synchronization artifact (key interpretive note):** `L1` (load 2, `00:34:02Z–00:42:55Z`) and `L3` (load 3, `00:50:36Z–00:57:58Z`, separated by D-089 unload `dddbb602ea`) genuinely ran in distinct loads at distinct times, yet are bit-for-bit identical across all 812 jobs (`1,754/1,754` labels, `40/40` failed/retried jobs, `S = 1.0`, latency correlation `r = 0.928`), whereas `L2` (load 2, immediately following `L1` job 811) diverged across `jobs 0..592` (`93/593` jobs, `r = 0.459`) before permanently resynchronizing across `jobs 593..811` (`0/219` diffs, `r = 0.981`). Under `temperature = 0`, `c0.qwen4-35b-a3b-iq4` on `llama-server` is deterministic conditional on server KV/slot state history: starting from a fresh empty load and replaying the exact same 812 prompts in the same order caused `L3` to re-traverse `L1`'s exact trajectory, while warm `L2` ran out-of-phase. **Reading (2) and its `Leads to` still hold:** the out-of-phase cross-load comparison `L2` (load 2) vs `L3` (load 3) clears the `0.90` bar on both *all* (`1,660/1,736 = 0.9562`, 95 % CI `[0.9451, 1.0]`, `left_out = 0`) and *the rest* (`537/546 = 0.9835`, 95 % CI `[0.9544, 1.0]`, `left_out = 0`), and even strictly on the unsynchronized prefix `jobs 0..592` (*all* `1,129/1,205 = 0.9369`, 95 % CI `[0.9357, 1.0]`; *rest* `158/167 = 0.9461`, 95 % CI `[0.9406, 1.0]`). However, `S = 1.0` and `S minus passes 1–2 = +0.0438` (`+0.0165` *rest*) must **not** be read as "reloading eliminates drift" or "100 % cross-load steadiness"; realistic production out-of-phase steadiness is ~`0.94–0.96` (matching MV-32's `0.945`). Future reload tests should permute or reverse pass 3's job order.
2. **Resync concentration in *the rest*:** `379/546` (`69.4 %`) of *the rest*'s entering sentences in `L1`/`L2` (and `L2`/`L3`) lie in the synchronized tail `jobs 593..811`; on `jobs 0..592` (7 docs, 167 entering sentences), agreement is `0.9461` (`158/167`).
3. **1-sentence sections sit just under the unanswered bar:** Pass-1 unanswered on 1-sentence sections is `0.09898` (`29/293`, bar `0.10`), vs `0.0366` / `0.0057` / `0.0196` for 2–4 sentences.
4. **Zero retry recovery & unlogged raw replies:** Every job failing attempt 1 failed all 3 attempts (`40/40` `L1`, `44/44` `L2`, `40/40` `L3`; 0 cuts; 248 retries, 0 recoveries), though 22 jobs flipped between attempt-1 success and 3-attempt failure when server state differed between `L1` and `L2`; raw replies are not journaled.
5. **No label collapse:** Commonest pass-1 label (`report`) is `0.2452` (`430/1,754`), and all 9 moves appear. (Minor nit: the 51 `per document` seconds entries in `results.json` are not tabulated here; all 51 were audited with 0 mismatches.)

## What is open

Closed (D-023 audited and merged in PR #1418; row MV-51 ticked in part 286).

## Limits

The row's. Above all: the set is what other rows left over, one document carries 69 % of it, very short sections hold 6 % of the corpus's mapped sentences, and steadiness is not correctness.
