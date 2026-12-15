# MV-51 · The local reader on very short sections no row has read

The rule is row MV-51 of `docs/todo-09-corpus.md` (D-102, D-101, D-085). Step 1 (R313/A318, 2026-12-14, a Claude lane, D-008) built the module, freeze and record `experiments/preregistration/move_short.json` (reviewed and merged in PR #1378, D-034). Step 2 (R313/A322, 2026-12-14 to 2026-12-15) ran the smoke and all three local passes on card c0. **Counts only: no label of any pass was opened, no agreement was computed, and `read` was not run** (closed until row MV-42 is ticked on `origin/main`, D-101 item 1).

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

## What is open (step 3)

Only when row MV-42 is ticked on `origin/main`, run one `read` and then the D-023 audit before any reading is reported:

```bash
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-51 read" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /work/embed-write/.venv/bin/python -m experiments.move_short read
```

## Limits

The row's. Above all: the set is what other rows left over, one document carries 69 % of it, very short sections hold 6 % of the corpus's mapped sentences, and steadiness is not correctness.
