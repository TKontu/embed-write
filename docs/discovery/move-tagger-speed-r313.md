# MV-55 · How long does MV-36's encoder take to give a section's moves?

The rule is row MV-55 of `docs/todo-09-corpus.md` (D-107). The run and its reading, audited, are under "The run (step 2)". The sections before it are step 1's (R313/A331, 2026-12-14), written before any stored model was timed. The record is `experiments/preregistration/move_tagger_speed.json`; it counts from its strong-model review and merge (D-034). The row measures time only and says nothing about whether a move is right.

## What exists

- `experiments/move_tagger_speed.py`. Every stage after `freeze` refuses until the record stands on main. It calls MV-36's own functions and changes no file an earlier freeze pins.
- One freeze (private): `output/moves/mv55-r313/freeze.json`, sha256 `3d6d34e3c9008c1ccdeec2b8d70356267d8ec7002885ae62edda227cccc3cd9d`, made at commit 5452e64 under lease c45f2865a1.
- Of MV-36's output the module opens two files: its `freeze.json` (which sections, in which order, and the digest of their token numbers) and the weights `final-0-36001.safetensors`. Beside them it reads the sections' text and the published model's files. A log of every file opened during the freeze showed no label, prediction or training line.

## What the freeze drew

| Bin | Sections | Tokens a section | Sentences |
| --- | ---: | ---: | ---: |
| shortest quarter | 6 | 219 to 369 | 71 |
| second quarter | 6 | 432 to 591 | 100 |
| third quarter | 6 | 604 to 733 | 149 |
| longest quarter | 6 | 775 to 1,486 | 185 |
| longest section | 1 | 1,855 to 1,855 | 36 |
| whole report | 29 | 234 to 1,486 | 640 |

The report holds 20,018 tokens.

## For step 2

Only after the record is merged, from a clean checkout of a main that holds it, with `origin/main` fetched. The three timing jobs wait for nothing but the merge and can be queued at once.

```sh
GQ=/work/gpuqueue/bin/gq
CAPS="OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1"
PY=/work/embed-write-train/venv/bin/python
git fetch origin
$GQ run -c gpu.3090:1 -c cpu:4 -e 10m -n "embed-write MV-55 time 3090" -- env $CAPS $PY -m experiments.move_tagger_speed time gpu.3090 &
$GQ run -c gpu.a2000:1 -c cpu:4 -e 15m -n "embed-write MV-55 time A2000" -- env $CAPS $PY -m experiments.move_tagger_speed time gpu.a2000 &
$GQ run -c cpu:8 -e 45m -n "embed-write MV-55 time CPU" -- bash -c 'for n in 8 4 1; do env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=$n OMP_NUM_THREADS=$n MKL_NUM_THREADS=$n PYTHONDONTWRITEBYTECODE=1 "$1" -m experiments.move_tagger_speed time cpu-$n || exit 1; done' _ $PY &
wait
# once all three have ended
$GQ run -c cpu:4 -e 3m -n "embed-write MV-55 read" -- env $CAPS /work/embed-write/.venv/bin/python -m experiments.move_tagger_speed read
```

- Each machine's times are written once, at its end, to `output/moves/mv55-r313/<machine>/times.json`. A stopped job is started again with the same command: a machine already timed is not timed again, and one stopped half way starts from its beginning.
- `times.json` holds `gq status` as it was, with other projects' job names, so it stays private. `read` gives only the load averages and the number of leases granted.
- The card job refuses a card of another type. A paused card is never named in a claim.
- `read` refuses while a machine's times are absent, and runs once.
- No language model is loaded, so there is nothing to unload.
- Tests of the passes with a small random encoder: `tests/test_move_tagger_speed_training.py`, run in the training environment, apart from the gate, which skips them.

What the lane chose where the row is silent is in the module's docstring and in the record under `chosen_by_the_lane`. Limits are the row's.

## The run (step 2)

R313/A332, 2026-12-14. **Audited (D-023, 2026-12-14, issuecomment-7706436246 on PR #1393, LLM-built): 233 values checked, 0 differ.**

**Reading (3), verbatim:** "a small card gives the moves in time, the CPU alone does not". Its qualifier: "on a shared box, one encoder size, nine classes; no word on whether a move is right".

**Leads to** (the module's words): "the planner proposes for section 5.5 a move on every edit where there is a card, and in the background without one; MV-46's freeze keeps the base size unless a larger one is timed on the A2000 too".

**Basis:** 25 drawn sections of MV-36 and one made-up report of 29 of its sections (640 sentences), one model; time only, no label. Every answer in the timed series was a number; for the 20 extra cold starts the module keeps no such check.

### What decides

MV-36's own precision: bfloat16 autocast on a card, 32-bit on the CPU. Of the CPU arms only the one with 8 threads decides.

| Seconds, median / 95th percentile | 3090 | A2000 | CPU, 8 threads | CPU, 4 threads | CPU, 1 thread |
| --- | ---: | ---: | ---: | ---: | ---: |
| shortest quarter | 0.018 / 0.023 | 0.020 / 0.026 | 0.267 / 0.307 | 0.526 / 0.625 | 1.11 / 1.40 |
| second quarter | 0.018 / 0.023 | 0.021 / 0.027 | 0.376 / 0.509 | 0.763 / 1.00 | 1.71 / 2.33 |
| third quarter | 0.019 / 0.022 | 0.029 / 0.033 | 0.564 / 0.626 | 1.15 / 1.30 | 2.53 / 3.22 |
| longest quarter | 0.020 / 0.025 | 0.036 / 0.059 | 0.754 / 1.44 | 1.66 / 3.09 | 3.76 / 7.11 |
| longest section | 0.030 / 0.032 | 0.074 / 0.078 | 1.93 / 2.10 | 4.07 / 4.25 | 9.07 / 11.1 |
| whole report, one at a time | 0.578 / 0.599 | 0.826 / 0.836 | 17.9 / 104.7 | 31.2 / 33.1 | 74.4 / 79.6 |
| whole report, batches | 0.304 / 0.309 | 0.801 / 0.806 | 24.3 / 66.6 | 44.3 / 46.7 | 99.3 / 103.1 |
| **S**, largest of the five bins (0.3 at most) | **0.032** | **0.078** | **2.10** | **4.25** | **11.1** |
| **W**, the faster way (10 at most) | **0.309** | **0.806** | **66.6** | **33.1** | **79.6** |

- A bin of six sections has 180 times on a card and 60 on the CPU, the longest section 30 and 10, a report 10 and 5. **A 95th percentile from 5 or 10 rounds is close to the slowest time.**
- The CPU's W with 8 threads is above the one with 4 because of one slow round. The five rounds one at a time took 17.6, 18.7, 17.9, 17.9 and 126.2 s, in batches 23.0, 24.3, 24.3, 24.5 and 77.1 s.
- By the audit the reading is the same under four other ways to take the 95th percentile and without that round.
- The reading does not rest on that round: with 8 threads the median is over the bars too, 1.93 s for the longest section and 17.9 s for the report. Only the median of the shortest quarter, 0.267 s, is under 0.3 s; its 95th percentile, 0.307, is not.

### Beside, deciding nothing

| Card and precision | S | Report one at a time | Report in batches | Peak memory, GB |
| --- | ---: | ---: | ---: | ---: |
| 3090, bfloat16 autocast | 0.032 | 0.578 / 0.599 | 0.304 / 0.309 | 0.85 |
| 3090, 32-bit | 0.078 | 0.733 / 0.745 | 0.757 / 0.765 | 0.91 |
| 3090, bfloat16 weights | 0.028 | 0.481 / 0.560 | 0.282 / 0.289 | 0.69 |
| A2000, bfloat16 autocast | 0.078 | 0.826 / 0.836 | 0.801 / 0.806 | 0.85 |
| A2000, 32-bit | 0.250 | 2.21 / 2.22 | 2.57 / 2.57 | 0.91 |
| A2000, bfloat16 weights | 0.070 | 0.716 / 0.740 | 0.761 / 0.769 | 0.69 |

| Cold start, seconds, median / 95th percentile | Library | Load | First section | Total |
| --- | ---: | ---: | ---: | ---: |
| 3090 | 1.52 / 2.25 | 3.93 / 7.25 | 0.321 / 0.333 | 6.05 / 9.76 |
| A2000 | 1.36 / 1.65 | 4.20 / 14.3 | 0.290 / 0.323 | 6.08 / 16.0 |
| CPU, 8 threads | 2.63 / 2.90 | 7.39 / 14.7 | 7.85 / 12.6 | 21.2 / 26.3 |
| CPU, 4 threads | 1.78 / 2.27 | 5.53 / 6.73 | 4.16 / 5.22 | 11.3 / 13.2 |
| CPU, 1 thread | 3.14 / 3.29 | 6.20 / 28.2 | 10.6 / 15.3 | 20.0 / 46.8 |

Five fresh processes a machine. The weight file had just been read, so a first start after a reboot is not covered.

### What else the box was doing

The box has 20 CPU threads. Load is the one-minute average, from the module's two snapshots and a sample every minute. Over the whole box 6 to 9 leases were granted at the snapshots, this row's among them.

| Arm | Time (UTC) | Lease | Load, lowest to highest | Card job of this row beside it |
| --- | --- | --- | ---: | --- |
| 3090 | 15:46:02 to 15:48:29 | 12c9cb22ab | 14.5 to 17.3 | no; the CPU arm with 4 threads was |
| A2000 | 15:52:56 to 15:57:11 | 105b537dca | 7.3 to 12.5 | no; the CPU arm with 1 thread was |
| CPU, 8 threads | 15:25:52 to 15:37:10 | 1f2b24565a | 14.3 to 39.1 | none |
| CPU, 4 threads | 15:37:14 to 15:51:29 | 1f2b24565a | 14.5 to 33.3 | the 3090's, for its whole 2.5 minutes |
| CPU, 1 thread | 15:51:33 to 16:23:45 | 1f2b24565a | 7.3 to 52.9 | the A2000's, for its whole 4 minutes |

- **Cards:** no other lease shared either card while it was timed. Both jobs held a whole card; the other leases with a card were on other cards.
- **Temperatures,** core / hotspot / memory in °C: the 3090 went from 44 / 54 / 54 to 54 / 64 / 66, with 59 / 73 / 74 the highest sample. The A2000 began warm from a job just ended, 72 / 84 / 88, ended at 64 / 69 / 72, and the highest sample in between was 78 / 84 / 86. Neither was GPU 3.
- **The slow round:** the load rose from about 21 to 36 at 15:33, while the arm with 8 threads was running, and stayed there to its end. The cold starts of that arm came last, so they fall in the busy time as well. The rounds carry no clock time, so that the load caused the slow round is likely, not shown.
- Each job started once and ended with exit code 0. The CPU job took 58 minutes of 45 estimated, and its lease was revised before it ran out. `read` ran once, lease 1c74bc07ce, exit code 0.
- Private: `output/moves/mv55-r313/results.json`, sha256 `efbee6608b3f3f31238c5373f3539d8cd63e2ef812fe4b3e09cb1a37a9922a21`, and each machine's `times.json`. No language model was loaded, so nothing was unloaded.
