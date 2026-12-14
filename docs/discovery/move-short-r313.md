# MV-51 · The local reader on very short sections no row has read

The rule is row MV-51 of `docs/todo-09-corpus.md` (D-102, D-101, D-085). This is step 1's part (R313/A318, 2026-12-14, a Claude lane, D-008). The record is `experiments/preregistration/move_short.json`; it counts from its strong-model review and merge (D-034). **No request was sent, no label of any pass was opened, no reading exists.**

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

## How step 2 runs

After the record is on origin/main. At MV-37's pace of 0.8 s a request by the clock, passes 1 and 2 take about 22 minutes and pass 3 about 11. A queued lease on L makes the module wait, so the jobs follow one another and are not queued together. `-p -1` puts them below MV-41's, which have the default 0.

```bash
cd /work/embed-write-worktrees/<run lane>     # a checkout of origin/main that holds the merged record
git fetch origin
L=c0.qwen4-35b-a3b-iq4; GQ=/work/gpuqueue/bin/gq; PY=/work/embed-write/.venv/bin/python
unload() {  # D-089's command, repeated only while another lease names L (exit 75)
  local rc
  while :; do
    $GQ run -c llm=$L -e 1m -n "embed-write MV-51 unload" -- bash -c '
      n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
      [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 75; }
      . /work/gpuqueue/.env
      printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
        curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ $L
    rc=$?; [ $rc = 75 ] || break; sleep 60
  done
  sleep 15; return $rc
}
job() {  # estimate, stage: goes on after "waiting:", stops on anything else
  local est=$1 log rc; shift; log=$(mktemp)
  while :; do
    $GQ run -p -1 -c llm=$L -e $est -n "embed-write MV-51 $*" -- env PYTHONPATH=. \
      OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY -m experiments.move_short "$@" 2>&1 | tee $log
    rc=${PIPESTATUS[0]}
    [ $rc = 0 ] && return 0
    grep -q '^waiting' $log || return $rc
    sleep 300
  done
}
job 5m smoke && unload && job 30m local 1 && unload && job 15m local 3; rc=$?
unload; echo "MV-51 step 2 ended with $rc"
```

Step 3, only when row MV-42 is ticked on origin/main:

```bash
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-51 read" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /work/embed-write/.venv/bin/python -m experiments.move_short read
```

## Limits

The row's. Above all: the set is what other rows left over, one document carries 69 % of it, very short sections hold 6 % of the corpus's mapped sentences, and steadiness is not correctness.
