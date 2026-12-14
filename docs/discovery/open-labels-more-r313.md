# MV-56 · Open labels of further sections, and whether MV-41's codebook holds them

**Step 1 only (R313/A333, 2026-12-14; Claude lane, D-008).** Row, module, tests and one private freeze. No request was sent to any model, no phrase was opened, and there is no reading. The rule stands in row MV-56 of `docs/todo-09-corpus.md`, the record in `experiments/preregistration/open_labels_more.json`.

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
