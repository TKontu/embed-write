# MV-42 · Candidate test: `candidates` list recorded (no cloud request sent yet)

Stage `candidates` (R313/A336, 2026-12-14; Claude lane, D-008, resumed on `agy`, D-108), by row MV-42 of `docs/todo-09-corpus.md` and record `experiments/preregistration/candidate_test.json`. **Stage `candidates` audited (2026-12-14, part 280, PR #1406 `issuecomment-7717993680`, strong-model LLM-built, no person confirmed it; 30 MV-42 checks, 0 mismatches); step 2 run (`R313/A338`) started on `agy`.** Counts and hashes only; no candidate name, definition, test, or corpus text was opened.

## `candidates` stage outcome

- **Status:** `complete: true`; no cloud request sent (`smoke`, `label`, `revise`, `marks`, `read` have not run).
- **Counts:** 14 roles, 5 marks (from MV-41's step F; `ari` of MV-41's two other group orders beside the roles: 0.139 and 0.070).
- **First requests (set 1 + smoke):**
  - Reader `M` (`MiniMax-M3`): `smoke` 2, `set1` 1,094.
  - Reader `D` (`deepseek-flash`): `smoke` 2, `set1` 940.
- **Baselines:** none (`baselines: []` in the freeze, so no `baselines` stage is due).
- **Run evidence:** run once at head `9aed62232c2d4992aa6f2a80d0e5ec1ac69d89f6`, exit code 0, lease `081b1e4ef7` (`cpu:4`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`), log `/tmp/a336/logs/candidates.log`.

## Hashes

- **Candidate list, `output/moves/mv42-r313/list.json`:** `86b2cc08313d73f6c6fe23c77c18837975d3d060cc971abefbc408af86b0c99f`
- MV-42 freeze, `output/moves/mv42-r313/freeze.json`: `2648cf1ca7919e86d5b9011dbf86cfff70d62f6b75c227604262a59ed580dc92`
- MV-42 module, `experiments/candidate_test.py`: `9ca45cc9d206999c5c6f7ebc900e573bf77c70d760ea084cfffa7606d25c499e`
- MV-41 sealed codebook, `output/moves/mv41b-r313/codebook.json`: `b266c8c62d54e3569f3638c19d7573bfc236e5eef1bbf30a569e17a850843c17`
- MV-41 `results.json`: `267c02dd71465a9f8281a6e16efa8c107b99fb51b356193d1474fab0f14590b9`

## Step 2 commands, claims, and estimates (for the next lane, e.g. A338)

Prerequisite: this file merged to `origin/main` so `list.json`'s sha256 stands under `docs/` on `origin/main`. Run `git fetch origin` before each stage. No `baselines` stage is due. Readers `M` and `D` use cloud APIs (no local GPU/CPU `gq` lease) and have independent journals and locks, so they can run in parallel.

1. **Smokes (cloud APIs, no `gq` lease; 2 requests per reader, ~1–2 min each):**

```sh
git fetch origin
env PYTHONPATH=. /work/embed-write/.venv/bin/python -m experiments.candidate_test smoke M
env PYTHONPATH=. /work/embed-write/.venv/bin/python -m experiments.candidate_test smoke D
```

2. **Set 1 labelling (cloud APIs, no `gq` lease; M 1,094 first requests, D 940 first requests; ~30–90 min depending on API latency; M and D may run in parallel):**

```sh
git fetch origin
env PYTHONPATH=. /work/embed-write/.venv/bin/python -m experiments.candidate_test label M --set 1
env PYTHONPATH=. /work/embed-write/.venv/bin/python -m experiments.candidate_test label D --set 1
```

3. **One revision, if any candidate fails on kappa on set 1 (`cpu:4`, 5m each, math threads 4; fresh strong-model `claude -p --model fable` sessions with tools disabled between `briefs`/`same`/`settle`):**

```sh
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-42 revise briefs" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /work/embed-write/.venv/bin/python -m experiments.candidate_test revise briefs
# Run fresh strong-model revision sessions for each brief, then:
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-42 revise same" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /work/embed-write/.venv/bin/python -m experiments.candidate_test revise same
# Run fresh strong-model sameness sessions for each brief, then:
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-42 revise settle" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /work/embed-write/.venv/bin/python -m experiments.candidate_test revise settle
```

4. **Set 2 labelling, only if at least one revision stands** (first record `revisions.json`'s sha256 under `docs/` on `origin/main` and merge; cloud APIs, no `gq` lease; at most M 731 / D 629 first requests, ~20–60 min; M and D may run in parallel):

```sh
git fetch origin
env PYTHONPATH=. /work/embed-write/.venv/bin/python -m experiments.candidate_test label M --set 2
env PYTHONPATH=. /work/embed-write/.venv/bin/python -m experiments.candidate_test label D --set 2
```

5. **Read once (`cpu:4`, estimate 5m, math threads 4):**

```sh
git fetch origin
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-42 read" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /work/embed-write/.venv/bin/python -m experiments.candidate_test read
```

6. **Person check (`marks`), if `docs/discovery/move-gold-r313.md` stands on `origin/main`** (otherwise `read` still runs and `marks` is added later under its own heading; `briefs`/`crosswalk`/`score` under `cpu:4`, 5m, math threads 4; `ask --reader M` and `ask --reader D` cloud APIs, no `gq` lease):

```sh
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-42 marks briefs" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /work/embed-write/.venv/bin/python -m experiments.candidate_test marks briefs
# Run two independent strong-model crosswalk sessions, then:
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-42 marks crosswalk" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /work/embed-write/.venv/bin/python -m experiments.candidate_test marks crosswalk
env PYTHONPATH=. /work/embed-write/.venv/bin/python -m experiments.candidate_test marks ask --reader M
env PYTHONPATH=. /work/embed-write/.venv/bin/python -m experiments.candidate_test marks ask --reader D
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-42 marks score" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /work/embed-write/.venv/bin/python -m experiments.candidate_test marks score --file <MV-33_SAVED_ANSWERS>
```
