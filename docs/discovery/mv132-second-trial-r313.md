# MV-132 Step 1b: a second trial for DeepSeek and Kimi, frozen before any request of it

- **Status:** frozen, waiting for a short independent audit. This step asked no model, used no GPU and spent `0.00` USD.
- **What it is:** a second trial and admission for `deepseek-v4-pro` and `kimi-k2.6` only, then their use one and use two, and one score over all admitted judges. LLM-built and provisional; no expert or operator judged a label. It decides nothing about the wording (D-138 item 2).
- **Row, rulings:** MV-132; D-149, with D-138, D-139, D-145, D-146. **Code:** `experiments/d149_judges_second_trial.py` (caller: its own command line; not wired into the product by design). **Tests:** `tests/test_d149_judges_second_trial.py`. **Record:** `experiments/preregistration/d149_judges_second_trial.json`, sha256 `284a525c3337afb156f76ecd56ef4953bf38b0aec61ee2177e6ddc659e0e4f72`.
- **The first freeze stays as it is** ([record](mv132-outside-judges-r313.md)). Its record, sha256 `a868714b30e9a44973be7c545a868e55ecb138a1c3d46e37ab6737df9232e726`, is pinned here, and `verify-freeze` verifies it as well.
- **Private output:** `output/moves/mv132-r313/second/`, now only `plan.json`, the same file as the first one (sha256 `958a2f946ee7176326a6f5bc808d9b9cce44c4697c346bb98206b396f2f7e685`).

## 1. Why there is a second trial

The first admission ended on 2026-12-19 at 16:58Z. MiniMax was admitted. The two others failed the trial, where 15 of 16 replies must parse:

| Judge | Replies | Parsed | Refused | USD |
| --- | --- | --- | --- | --- |
| DeepSeek | 16 | 14 | 2 cut at 128 tokens | 0.0402 |
| Kimi | 16 | 0 | 16 as "thinking" | 0.0411 |

- All 16 of Kimi's replies finished normally, with 6 to 12 tokens each. The first module takes any reasoning token for thinking.
- **What the stored rows do not show:** they say "thinking", not which sign of it. That the sign was a count of one token comes from three synthetic sentences that the loop-manager sent by hand: a plain label, an empty `reasoning_content`, and `reasoning_tokens` 1. The second trial stores the count.
- **The two changes below were made after the first trial had failed.** No label quality of these two judges had been seen: neither was asked the rule check or the repeat check.

## 2. What changes, and for whom

| | DeepSeek and Kimi | MiniMax |
| --- | --- | --- |
| Trial that counts | the second | the first |
| Reply limit | 1024 tokens | 128 tokens |
| A reply holds thinking if | `reasoning_content` is not empty, or the text has a thinking tag, or more than 4 reasoning tokens are counted | the same signs, but any reasoning token counts |

- **Why four tokens:** an empty thinking block is counted with a token or so, and four tokens hold no reasoning.
- The number of reasoning tokens of every settled reply is stored in the ledger. A reply without token counts cannot be settled; its number, if any, is in the journal.
- The parser is the same. A long reply counts only if it gives a plain label. The commands show how many replies were longer than 128 tokens.
- **Everything else is the first module's:** sentences, finished prompts, private-text guard, the three bars, votes, figures. The module imports it and copies nothing. It replaces some of its globals in one place while a command runs and puts them back; a test checks that.
- **The trial is fresh.** The old rows are kept, counted above and not used again. Their 16 prompts equal the new ones by hash for both judges; the freeze checks it.
- **One repair only.** A judge that fails now is out for this row.

## 3. Beside MiniMax

- The new commands have their own lock, ledger and journals in `second/` and write nowhere else. They run while the first module holds its lock.
- They read the first ledger without touching it, also while a line is being written.
- **MiniMax is read by the first module alone,** use two and an amended wording (C2) included.
- **Only the new module's `score-uses` is run.** It reads both folders and gives the figures of D-145 and D-146 and the end over all admitted judges: a panel of three, of two, one judge reported alone, or no usable panel.
- Both modules must have read the same pairs in use two. The second one refuses other pairs than MiniMax's, and so does the score.
- **Sealed as before (D-146 item 5):** no label, count of labels or agreement is shown or stored outside the journals before MV-127's wording is final. The score refuses before it opens a journal.

- **Driven whole at full size** with fake replies and sockets blocked, on a scratch copy: the first admission as it really ended, MiniMax's uses by the first module, then the second trial with a kill and a resume, both uses and the score ("a panel of three", 200 sentences, 40 pairs). The finished prompts of DeepSeek and Kimi were MiniMax's by hash: 160 different ones in admission, 1,800 requests in use one and 240 in use two, in the same order. No file outside `second/` changed.

## 4. Money

| Phase | Requests a judge | DeepSeek, USD | Its stop | Kimi, USD | Its stop |
| --- | --- | --- | --- | --- | --- |
| Admission | 628 | 5.18 | 15.55 | 3.74 | 11.23 |
| Use one | 1800 | 16.94 | 50.82 | 12.23 | 36.70 |
| Use two | 240 | 2.43 | 7.29 | 1.75 | 5.26 |
| Only if C2 is chosen | 600 | 6.04 | 18.11 | 4.36 | 13.08 |

- **Estimate: 42.28 USD** (DeepSeek 24.55, Kimi 17.73), without C2. The basis is the first freeze's: 0.25 tokens a byte, 20 tokens a reply, no cache discount. The first trials measured 0.212 and 0.209 tokens a byte.
- Long replies can add little: if every reply of every phase, C2 included, ran to the limit, DeepSeek would cost 12.99 USD more and Kimi 13.12.
- The stop for a judge and phase is 3 times its estimate. **The row's stop of 150 USD holds for both ledgers together:** 20.92 is set aside for MiniMax's full caps and 0.08 is already spent on the two first trials, so 129.00 is left for these two.

## 5. The commands, in order

Run them from one worktree of its own at the merged base. The lease is the expected time; `timeout` is the deadline, which ends a judge that only waits on http 429. After it the same command resumes. MiniMax's 628 admission requests took about 15 minutes; the two judges run at the same time, each on its own.

1. **Condition:** the audit of this freeze is posted and the pull request is merged; one worktree of its own at that base.
   **Check:** gh pr view <the pull request of lane A600> --json state,comments.

```sh
/work/gpuqueue/bin/gq run -c cpu:1 -e 3m -n "embed-write MV-132 second verify-freeze" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d149_judges_second_trial verify-freeze
```

2. **Condition:** verify-freeze is ok. The run of MiniMax may go on beside it.
   **Check:** ls /work/embed-write/output/moves/mv132-r313/second/plan.json; /work/embed-write/output/moves/mv132-r313/second/admission.json is absent.

```sh
/work/gpuqueue/bin/gq run -c cpu:1 -e 30m -n "embed-write MV-132 second admission" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout -s TERM 90m /work/embed-write/.venv/bin/python -m experiments.d149_judges_second_trial admission --allow-cloud
```

3. **Condition:** admission has ended. After its deadline the same command resumes; if a judge is still open then, add --close, which gives it up for good.
   **Check:** the command refuses and names the judge that is open.

```sh
/work/gpuqueue/bin/gq run -c cpu:1 -e 3m -n "embed-write MV-132 second score-admission" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d149_judges_second_trial score-admission
```

4. **Condition:** the second admission is closed with DeepSeek or Kimi in it.
   **Check:** ls /work/embed-write/output/moves/mv132-r313/second/admission.json; the command refuses without it.

```sh
/work/gpuqueue/bin/gq run -c cpu:1 -e 120m -n "embed-write MV-132 second use-one" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout -s TERM 360m /work/embed-write/.venv/bin/python -m experiments.d149_judges_second_trial use-one --allow-cloud
```

5. **Condition:** MiniMax, by the first module: its use one has ended, and MV-127's round 1 has its final score with D-143's count stated.
   **Check:** ls /work/embed-write/output/moves/mv127-r313/results-round-1.json; the lock /work/embed-write/output/moves/mv132-r313/cloud.lock is free.

```sh
/work/gpuqueue/bin/gq run -c cpu:1 -e 20m -n "embed-write MV-132 minimax use-two" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout -s TERM 60m /work/embed-write/.venv/bin/python -m experiments.d138_outside_judges use-two --allow-cloud
```

6. **Condition:** the second use one has ended, and MV-127's round 1 has its final score with D-143's count stated; a ruling, if any, is the same for both modules.
   **Check:** ls /work/embed-write/output/moves/mv127-r313/results-round-1.json; the command refuses other pairs than in /work/embed-write/output/moves/mv132-r313/use-two.json.

```sh
/work/gpuqueue/bin/gq run -c cpu:1 -e 20m -n "embed-write MV-132 second use-two" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout -s TERM 60m /work/embed-write/.venv/bin/python -m experiments.d149_judges_second_trial use-two --allow-cloud
```

7. **Condition:** only if MV-127 has ended with C2: MiniMax reads it by the first module.
   **Check:** ls /work/embed-write/output/moves/mv127-r313/results-round-2.json.

```sh
/work/gpuqueue/bin/gq run -c cpu:1 -e 20m -n "embed-write MV-132 minimax use-one" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout -s TERM 120m /work/embed-write/.venv/bin/python -m experiments.d138_outside_judges use-one --allow-cloud
```

8. **Condition:** only if MV-127 has ended with C2: the two others read it.
   **Check:** ls /work/embed-write/output/moves/mv127-r313/results-round-2.json.

```sh
/work/gpuqueue/bin/gq run -c cpu:1 -e 40m -n "embed-write MV-132 second use-one" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout -s TERM 120m /work/embed-write/.venv/bin/python -m experiments.d149_judges_second_trial use-one --allow-cloud
```

9. **Condition:** MV-127's wording is final, round 2 included; all reading commands of both modules have ended; score-uses of the first module is never run. --ruling with one of round-1-not-measured, round-2-not-measured, round-2-not-approved only where the planner has ruled so. --close only if a judge has finished every use that was begun.
   **Check:** the command refuses, and names the round or the judge that is open.

```sh
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-132 second score-uses" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.d149_judges_second_trial score-uses
```

## 6. Rules that no code enforces

- Nobody opens a journal of use one or use two before MV-127's wording is final, and no one who writes or audits a wording ever does.
- The score of the first module is never run, and no score command runs beside a reading command.
- `--close` is final. A judge given up that way is "lost", not "failed".
- To end a command early, send SIGTERM to the Python process. A judge that was killed while it waited cannot be named with `--lost`; `--close` gives it up.
- A trial that failed by http errors is reported as an outage, and the planner decides.
- Keep the folder `r261-a1-out` until the row is scored. Every command reads it.

## 7. Limits

- A majority of models is not the truth, and they may share errors.
- DeepSeek labelled the public top-up (OOD-05), so it is not independent of a model trained on that.
- Nothing is said about private text.
- Repeating measures steadiness, not correctness.
- No expert judgment is replaced.
- The two judges were admitted, if they are, under a rule that was made after their first failure.
- The judges do not have the same reply limit. A label that MiniMax would have given after 128 tokens is a cut reply; none of its 628 admission replies was cut.
