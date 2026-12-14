# MV-55 · How long does MV-36's encoder take to give a section's moves?

The rule is row MV-55 of `docs/todo-09-corpus.md` (D-107). This is step 1's part (R313/A331, 2026-12-14), written before any stored model was timed. The record is `experiments/preregistration/move_tagger_speed.json`; it counts from its strong-model review and merge (D-034). The row measures time only and says nothing about whether a move is right.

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
