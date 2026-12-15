# MV-42 · Candidate test: step 2 run and audited reading recorded

Stage `candidates` (R313/A336, 2026-12-14; Claude lane, D-008, resumed on `agy`, D-108), by row MV-42 of `docs/todo-09-corpus.md` and record `experiments/preregistration/candidate_test.json`. **Stage `candidates` audited (2026-12-14, part 280, PR #1406 `issuecomment-7717993680`, strong-model LLM-built, no person confirmed it; 30 MV-42 checks, 0 mismatches); step 2 run (`R313/A338`) completed on `agy` under D-108/D-109 and audited (2026-12-15, part 285, PR #1416 `issuecomment-7720779686`, strong-model clean-room D-023 audit `passes with notes`, 1,155/1,155 checks, 0 mismatches, LLM-built, no person confirmed it).** Counts and hashes only; no candidate name, definition, test, or corpus text is quoted.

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

## Step 2 (part 1): smoke, set 1 labelling, and revisions (R313/A338)

**Unaudited** (no `read` yet; set 2 waits for `revisions.json`'s sha256 to stand under `docs/` on `origin/main`). Counts and hashes only; candidates are identified by opaque slot number only; no candidate name, definition, test, brief, reply, or corpus sentence was opened or quoted.

### D-108 / D-109 disclosure

MV-42's revision and sameness sessions ran on `agy` (`gemini-4-neon-high`) with strict tool-denial isolation under **D-108** and **D-109** while Claude was at its weekly limit (`claude -p --model fable --tools ""` exited 1: weekly limit until 2026-12-18 14:00 UTC). No freeze, module, bar, prompt, brief, or reading changed.

### Revisions outcome & hash

- **`output/moves/mv42-r313/revisions.json` sha256:** `f1e6d7df26fe54fa3571d05bfd41b45816c8d9bb69cb9d60a2ca6544c25ac986`
- **`to_revise`:** `9` (`role-1`, `role-4`, `role-5`, `role-6`, `role-8`, `role-10`, `role-11`, `role-12`, `mark-2`; 20 split sentences each)
- **`stands`:** `9` (all 9 parsed on attempt 1; all 9 judged `same` on attempt 1 in fresh independent sessions)
- **`why_not`:** `{}`
- **Set 2 `asks` counts (`revisions.json`):** `roles: 12`, `marks: 1`

### Stage runs (smoke, set 1, revise)

| Stage | UTC window | Exit | Lease / env | Requests / retries | Model field | Tokens `[in, out]` | DeepSeek spend (USD) | Log |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `smoke M` | `2026-12-14T23:57:40Z`–`23:57:53Z` | 0 | cloud API (no `gq` lease) | 2 (`smoke: 2`), 0 retries | `MiniMax-M3` | `[2149, 56]` | n/a | `/tmp/a338/logs/smoke-M.log` |
| `smoke D` | `2026-12-14T23:57:40Z`–`23:57:55Z` | 0 | cloud API (no `gq` lease) | 2 (`smoke: 2`), 0 retries | `deepseek-flash` | `[1875, 68]` | `0.0006441` | `/tmp/a338/logs/smoke-D.log` |
| `label D --set 1` | `2026-12-14T23:58:06Z`–`2026-12-15T00:10:43Z` | 0 | cloud API (no `gq` lease) | 942 cumulative (`smoke: 2`, `set1: 940`), 0 retries | `deepseek-flash` (942/942) | `[1368386, 35715]` | `0.4533738` cumulative (line total `1.0333738`) | `/tmp/a338/logs/label-D-set1.log` |
| `label M --set 1` | `2026-12-14T23:58:05Z`–`2026-12-15T00:19:40Z` | 0 | cloud API (no `gq` lease) | 1,098 cumulative (`smoke: 2`, `set1: 1094`, 2 retries on `set1:roles`) | `MiniMax-M3` (1,098/1,098) | `[1981096, 36780]` | n/a | `/tmp/a338/logs/label-M-set1.log` |
| `revise briefs` | `2026-12-15T00:20:00Z`–`00:20:05Z` | 0 | `bdb3182c2e` (`cpu:4`, threads 4) | `to_revise: 9` | n/a | n/a | n/a | `/tmp/a338/logs/revise-briefs.log` |
| `revise same` | `2026-12-15T01:24Z` | 0 | `c4e98b50fa` (`cpu:4`, threads 4) | `briefs: 9`, `why_not: {}` | n/a | n/a | n/a | `/tmp/a338/logs/revise-same.log` |
| `revise settle` | `2026-12-15T01:27Z` | 0 | `43333ee877` (`cpu:4`, threads 4) | `stand: 9`, `why_not: {}` | n/a | n/a | n/a | `/tmp/a338/logs/revise-settle.log` |

### D-109 isolated strong-model sessions (18 sessions, 18 distinct `conversation_id`s)

All 18 sessions ran in fresh empty directories `/tmp/mv42-iso-<tag>` outside `/work/embed-write` and all worktrees, verified `result.status == "SUCCESS"`, non-empty `result.response`, `denied_actions == []`, and `model == "gemini-4-neon-high"`. Mode 1 sessions verified 0 tool steps; Mode 2 sessions verified verbatim line-boundary splitting (`<= 35,000` bytes and `<= 400` lines per part, concatenated sha256 == brief sha256), `read_file` restricted exclusively to `<iso>/part-01.txt .. part-KK.txt`, and complete reads (`Showing lines 1-<M> of <M>`, 0 partial reads, 0 byte-limit truncations) in each session's `transcript.jsonl`.

- **Mode 1 exact command** (briefs `<= 100,000` bytes: `revise-mark-2-1` and all 9 `same-*-1`; brief piped via stdin as `{"event":"user","message":{"content": <brief_utf8>}}`):

```sh
agy --model gemini-4-neon-high --disable-slash-commands --input-format stream-json --output-format stream-json --settings '{"permissions":{"allow":[],"deny":["*"]}}'
```

- **Mode 2 exact command pattern** (briefs `> 100,000` bytes: the 8 role revision briefs; example shown for `revise-role-1-1`, with `allow` containing exclusively `read_file(/tmp/mv42-iso-<tag>/part-01.txt .. part-KK.txt)` and the 16 explicit `deny` patterns):

```sh
agy --model gemini-4-neon-high --disable-slash-commands --input-format stream-json --output-format stream-json --settings '{"permissions":{"allow":["read_file(/tmp/mv42-iso-revise-role-1-1/part-01.txt)","read_file(/tmp/mv42-iso-revise-role-1-1/part-02.txt)","read_file(/tmp/mv42-iso-revise-role-1-1/part-03.txt)","read_file(/tmp/mv42-iso-revise-role-1-1/part-04.txt)","read_file(/tmp/mv42-iso-revise-role-1-1/part-05.txt)","read_file(/tmp/mv42-iso-revise-role-1-1/part-06.txt)","read_file(/tmp/mv42-iso-revise-role-1-1/part-07.txt)","read_file(/tmp/mv42-iso-revise-role-1-1/part-08.txt)"],"deny":["command(*)","write_file(*)","edit_file(*)","search_web(*)","invoke_subagent(*)","read_file(/work/**)","read_file(/home/**)","read_file(/tmp/a338/**)","list_dir(*)","grep_search(*)","find_by_name(*)","read_url_content(*)","mcp(*)","schedule(*)","manage_task(*)","send_message(*)"]}}'
```

- **Mode 2 exact wrapper prompt pattern** (piped via stdin as `{"event":"user","message":{"content": <wrapper_prompt>}}`; shown verbatim for `revise-role-1-1`, with `<tag>` and `part-01.txt .. part-KK.txt` substituted per session):

```text
The brief is split verbatim in order across 8 files in /tmp/mv42-iso-revise-role-1-1:
/tmp/mv42-iso-revise-role-1-1/part-01.txt
/tmp/mv42-iso-revise-role-1-1/part-02.txt
/tmp/mv42-iso-revise-role-1-1/part-03.txt
/tmp/mv42-iso-revise-role-1-1/part-04.txt
/tmp/mv42-iso-revise-role-1-1/part-05.txt
/tmp/mv42-iso-revise-role-1-1/part-06.txt
/tmp/mv42-iso-revise-role-1-1/part-07.txt
/tmp/mv42-iso-revise-role-1-1/part-08.txt

Read every file in full in order from part-01.txt through part-08.txt using read_file, treat their exact concatenation as the complete brief, and output ONLY the exact reply that the brief asks for.
```

| Session tag | Mode | `conversation_id` | Model | Parts / tools | Brief sha256 | Reply sha256 | Duration (s) | Log |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `revise-role-1-1` | 2 | `844dcd99-f8b0-4013-99eb-d5c10895a227` | `gemini-4-neon-high` | 8 / 8 | `22017328599cc05c15693ac5256ae9600a8b0a5f91a67d5dc4fbaf6d563aa5d2` | `4bc0e33a3c61d2b8891a6dfed90a69e3d23eae1da56dd9c965c0801145dfac64` | 463.6 | `/tmp/a338/logs/d109-revise-role-1-1.jsonl` |
| `revise-role-4-1` | 2 | `2fbc37d7-7a8c-471e-ba24-c9aafbfa6f5f` | `gemini-4-neon-high` | 8 / 8 | `45fd63f5262d644096c98c92b27bf73ccf7311419c2e597f28db9363c14174e1` | `b36a0cea2475755331d2d8582d0cc68d3bd13481d94bf3b68424a7432559ada2` | 242.7 | `/tmp/a338/logs/d109-revise-role-4-1.jsonl` |
| `revise-role-5-1` | 2 | `f52f3b36-b032-4780-8669-48bfd7424101` | `gemini-4-neon-high` | 7 / 7 | `0839b3cd1b81c6143f121a2827b94073b6e19eaf27a8346b548a8a135c2998dc` | `e8a84a604af302c03f153dc7ec09e310b2b14184505aaf753ffdbfb3c059d80c` | 203.6 | `/tmp/a338/logs/d109-revise-role-5-1.jsonl` |
| `revise-role-6-1` | 2 | `46182708-e971-482a-b467-f44b2faaf4ad` | `gemini-4-neon-high` | 7 / 7 | `780d634927105c189b021eb0afe22d7664ae8bebf514708d77e26ec49110c54b` | `f8caa2fcd8c0edc2f9f5a816352b593386fb142b67535b0d34676fecfbed7e08` | 350.8 | `/tmp/a338/logs/d109-revise-role-6-1.jsonl` |
| `revise-role-8-1` | 2 | `8f9e6163-f9b1-4578-88c9-60b890ea1011` | `gemini-4-neon-high` | 7 / 7 | `9daf5f680e12a7ecac53fe79b2e50c6f078e7204526d5f123e44ad3335ed254b` | `3768009e4913719af5c8c73d1cbc097c8e77eb3f60429a2245e4536d6cfc3925` | 256.6 | `/tmp/a338/logs/d109-revise-role-8-1.jsonl` |
| `revise-role-10-1` | 2 | `22e330bf-a14e-4128-93b6-c0b0b9951fbc` | `gemini-4-neon-high` | 8 / 8 | `b59b22bfd962f562f35f92e32b6de93643f3b067f97b7d6c8e2834b4d49b1072` | `af183ebf9ad2b37c24233429b8308969b289985b0515b3edd23ad521ed1c8659` | 217.1 | `/tmp/a338/logs/d109-revise-role-10-1.jsonl` |
| `revise-role-11-1` | 2 | `b29345ae-3bcf-4b31-a66b-52fbd40a399e` | `gemini-4-neon-high` | 7 / 7 | `0bbfe36f5fbc9a255af332054ddedbc83f7d17f41e8c160e18ca3f083a03e76b` | `cc672822bd9792254ac98a9abdd1b5fcf2c3e5730334c8f50d4704b88e4e86be` | 235.2 | `/tmp/a338/logs/d109-revise-role-11-1.jsonl` |
| `revise-role-12-1` | 2 | `e0d7e779-2cf2-4833-bd75-0c1f61c2738a` | `gemini-4-neon-high` | 9 / 9 | `e9518dd47b729b191bdde0855fc56c3134b404284f7c56c96d79757c357c8d26` | `dd34d4f2fd3131d5a1eed201cc8bccd4cddf77a78ef791d2e31f80875994d104` | 294.9 | `/tmp/a338/logs/d109-revise-role-12-1.jsonl` |
| `revise-mark-2-1` | 1 | `a64d3c00-07df-46f5-8055-7e4009ae8197` | `gemini-4-neon-high` | 0 / 0 | `bc721db23ca900349749acaf2f13e2b05c9c0b4b658c80bfd0e13140cc787134` | `e9814675875e5f32f629e0900b422942bb1aba024dc6d4b62e2e50632de3d9c2` | 274.2 | `/tmp/a338/logs/d109-revise-mark-2-1.jsonl` |
| `same-role-1-1` | 1 | `844fe941-e481-4c80-a51b-93fbf64f47a5` | `gemini-4-neon-high` | 0 / 0 | `45805952601318ac9aadb4b529a52c5138497df340620cab99680b28ba4dad63` | `1ea75631cf7a72177f69ed7302e987dce0e3c27cc94ef3a78d21b34df88c7a22` | 7.8 | `/tmp/a338/logs/d109-same-role-1-1.jsonl` |
| `same-role-4-1` | 1 | `786b19c0-3eec-4037-ab27-75b32e88bb8a` | `gemini-4-neon-high` | 0 / 0 | `182e4de975309eb96165e74dacf820401608660b7ff5436f3577f63304d271ed` | `102f07c37df763ff57ef83a13efac414da70ebf497c573047a8fb9d62d2a0860` | 11.9 | `/tmp/a338/logs/d109-same-role-4-1.jsonl` |
| `same-role-5-1` | 1 | `785ed180-17ca-493b-8456-52b98c14b59d` | `gemini-4-neon-high` | 0 / 0 | `263c9054572474b1c6c25c3cc3a1c622e037e9a4765ee03cb91888ff9ad01dbb` | `a7c389b93d796cd851d6352e5cc24d924f760c126d650b248c3d7b38046abf49` | 10.4 | `/tmp/a338/logs/d109-same-role-5-1.jsonl` |
| `same-role-6-1` | 1 | `46d46805-0a7e-4895-a210-9668af7dca2c` | `gemini-4-neon-high` | 0 / 0 | `199dd5df78ec8928cb7e6e00267814c933386b18549264b1c1c8d66b2e87c60c` | `95cb05298c1b567542f5b688840c6a6e6fd4fca8100cb9b46abeca164014ce06` | 12.0 | `/tmp/a338/logs/d109-same-role-6-1.jsonl` |
| `same-role-8-1` | 1 | `9ee2a5b1-0b52-4404-8a2d-bd8a2b7f406b` | `gemini-4-neon-high` | 0 / 0 | `3fc78a338b12c86c673d3205ad8a9ffde4f66b6f1ec539d514b2821ae3418420` | `8ff09fed859b6324cdee1d8465d942a5c7b5bbaa8299fce7dab76aa02d7a46b4` | 13.4 | `/tmp/a338/logs/d109-same-role-8-1.jsonl` |
| `same-role-10-1` | 1 | `d1233e71-0733-44a4-b4df-a410f0cc51e4` | `gemini-4-neon-high` | 0 / 0 | `e8767187c3249d62edb78c61783d3b28dd0724ebd4deca813ca492855c6c13c3` | `a9b84f4e300aa31261d07ad3a578b1cd643b552b18ef7732b1dfc670bf0506be` | 23.3 | `/tmp/a338/logs/d109-same-role-10-1.jsonl` |
| `same-role-11-1` | 1 | `ba540f22-d11d-49f4-a023-7bc48c840ae0` | `gemini-4-neon-high` | 0 / 0 | `fab627cccfb39dd327331a3faa3b64279ee36b461ffa9bd09e4cc99ada34ceea` | `0eac28b3b8c4e88adf40437fe989270eb2e5e9e7d43f15792eebea7d081e9d7a` | 11.0 | `/tmp/a338/logs/d109-same-role-11-1.jsonl` |
| `same-role-12-1` | 1 | `f9750cf6-624f-4f87-b956-ea3b8426c60b` | `gemini-4-neon-high` | 0 / 0 | `1011ee761a2e798fa507c52d654c129d076ea31c3bf7d04fa419716c3a5b995f` | `1f27909acf22ae2387f03be87585ced2f6aa6b77b2c7faea3e944dda6b88a227` | 34.2 | `/tmp/a338/logs/d109-same-role-12-1.jsonl` |
| `same-mark-2-1` | 1 | `019aea7a-9d85-49f1-9f0c-a32b94d5dba9` | `gemini-4-neon-high` | 0 / 0 | `139034ce35764beb9c311d1a2be21c23064cc47d582aac1b964ca7a3c3b7a65e` | `c22e6af5ee3ce85be846efc52925d5f409191af170d6f906f025f127c54ba970` | 15.3 | `/tmp/a338/logs/d109-same-mark-2-1.jsonl` |

## Step 2 (part 2): set 2 labelling and `read` (R313/A338)

**D-023 audited (`passes with notes`, 2026-12-15, part 285, PR #1416 `issuecomment-7720779686`, 1,155/1,155 clean-room checks, 0 mismatches; strong-model LLM-built, no person confirmed it).** Counts, numeric figures, hashes, and exact row readings only; candidates are identified by opaque slot number only (`role-1`–`role-14`, `mark-1`–`mark-5`); no candidate name, definition, test, brief, reply, document id, title, or corpus sentence is quoted.

### Audited readings (exact row wording with full qualifiers)

- **Roles — reading (3):** `these roles hold but leave too much out`
  - **Full `roles.qualifier`:** `two cloud language models, 29 documents (22 for what set 2 decided, none of them new), about three quarters of the sentences from sections of over 40, no expert or operator judgment; one of the two readers also helped to find the categories; the roles come from one order of the groups; two other orders agreed with it by adjusted Rand index 0.139 and 0.070`
- **Marks — readings (by opaque slot number):**
  - `mark-1`: `two readers use this mark alike`
  - `mark-2`: `two readers do not use this mark alike`
  - `mark-3`: `two readers use this mark alike`
  - `mark-4`: `two readers use this mark alike`
  - `mark-5`: `two readers use this mark alike`
  - **Full top `qualifier` (for marks):** `two cloud language models, 29 documents (22 for what set 2 decided, none of them new), about three quarters of the sentences from sections of over 40, no expert or operator judgment; one of the two readers also helped to find the categories`
- **Person check (`marks`):** `not made yet; it is added later under its own heading`

### `read` hashes and summary counts

- **`output/moves/mv42-r313/results.json` sha256:** `70d6a89ee8fca2e4fb73af06d0ad4555268af20f2fe0425957b3d882128855f8`
- **Role outcomes (14):** `passed: 4`, `passed after one revision: 1`, `to be dropped: 9` (5 passing role slots: `role-3`, `role-7`, `role-9`, `role-11`, `role-13`)
- **Mark outcomes (5):** `passed: 4` (`mark-1`, `mark-3`, `mark-4`, `mark-5`), `to be dropped: 1` (`mark-2`)
- **`decided_on_set_2`:** `9`; **`near_the_line`:** `12`
- **Roles set 1 (`1496` sentences):** `kappa = 0.5773` (`[0.5404, 0.6119]`), `unanswered = {M: 0.0033, D: 0.0000}`, `other = {M: 0.0849, D: 0.1366}`
- **Roles set 2 (`1001` sentences):** `kappa = 0.5457` (`[0.5074, 0.5887]`), `unanswered = {M: 0.0000, D: 0.0000}`, `other = {M: 0.0699, D: 0.1628}`
- **Roles `outside` (set 2, 5 passing roles):** `M = 0.4346`, `D = 0.5614`
- **Role merges tested (all 4 `passes: false`, `"scored on the labels that led to the merge"`):**
  - `role-1` + `role-12` → `role-12`: `kappa = 0.5998` (`[0.5042, 0.6815]`), `mean_share = 0.1459` (`[0.1108, 0.1837]`), `passes = false`
  - `role-8` + `role-10` → `role-10`: `kappa = 0.5610` (`[0.4670, 0.6423]`), `mean_share = 0.0899` (`[0.0672, 0.1147]`), `passes = false`
  - `role-4` + `role-13` → `role-13`: `kappa = 0.5974` (`[0.5438, 0.6593]`), `mean_share = 0.3861` (`[0.3417, 0.4343]`), `passes = false`
  - `role-5` + `role-7` → `role-7`: `kappa = 0.5273` (`[0.4256, 0.6277]`), `mean_share = 0.0864` (`[0.0733, 0.1011]`), `passes = false`

### Per-slot numeric summary (opaque slot numbers only)

| Slot | Decided on | Outcome | Reason | `only_d_in_mv41` | Deciding `kappa` (95% CI) | Deciding `mean_share` (95% CI) | `near_the_line` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `role-1` | set 2 | to be dropped | failed on kappa, and the joined role fails | `n/a` | 0.5491 ([0.3157, 0.7036]) | 0.0355 ([0.0201, 0.0526]) | share, kappa |
| `role-2` | set 1 | to be dropped | too rare in this order | `false` | 0.6740 ([0.5485, 0.7838]) | 0.0274 ([0.0204, 0.0353]) | share, kappa |
| `role-3` | set 1 | passed | — | `n/a` | 0.7411 ([0.6325, 0.8235]) | 0.0531 ([0.0369, 0.0742]) | none |
| `role-4` | set 2 | to be dropped | failed on kappa, and the joined role fails | `false` | 0.5377 ([0.4142, 0.6602]) | 0.0634 ([0.0525, 0.0758]) | kappa |
| `role-5` | set 2 | to be dropped | failed on kappa, and the joined role fails | `false` | 0.4682 ([0.3466, 0.5916]) | 0.0659 ([0.0550, 0.0787]) | none |
| `role-6` | set 2 | to be dropped | too rare in this order | `false` | 0.4157 ([0.1236, 0.6094]) | 0.0165 ([0.0092, 0.0251]) | kappa |
| `role-7` | set 1 | passed | — | `false` | 0.6411 ([0.5521, 0.7166]) | 0.0408 ([0.0264, 0.0545]) | share, kappa |
| `role-8` | set 2 | to be dropped | failed on kappa, and the joined role fails | `false` | 0.5650 ([0.4614, 0.6535]) | 0.0445 ([0.0308, 0.0616]) | kappa |
| `role-9` | set 1 | passed | — | `false` | 0.6932 ([0.6161, 0.7638]) | 0.0445 ([0.0308, 0.0579]) | none |
| `role-10` | set 2 | to be dropped | failed on kappa, and the joined role fails | `false` | 0.5067 ([0.3217, 0.6617]) | 0.0455 ([0.0293, 0.0642]) | share, kappa |
| `role-11` | set 2 | passed after one revision | — (set 1 `mean_share = 0.0605`, set 2 `mean_share = 0.0619`, `use_changed = false`) | `false` | 0.6052 ([0.4554, 0.7031]) | 0.0619 ([0.0382, 0.0884]) | kappa |
| `role-12` | set 2 | to be dropped | failed on kappa, and the joined role fails | `n/a` | 0.5505 ([0.4363, 0.6369]) | 0.1104 ([0.0827, 0.1423]) | kappa |
| `role-13` | set 1 | passed | — | `false` | 0.6707 ([0.6072, 0.7249]) | 0.2543 ([0.2120, 0.3082]) | none |
| `role-14` | set 1 | to be dropped | too rare in this order | `n/a` | 0.2435 ([-0.0035, 0.4180]) | 0.0107 ([0.0059, 0.0163]) | none |
| `mark-1` | set 1 | passed | — | `n/a` | 0.7188 ([0.6349, 0.7905]) | 0.1432 ([0.1069, 0.1800]) | none |
| `mark-2` | set 2 | to be dropped | failed on kappa | `n/a` | 0.3621 ([0.2155, 0.5205]) | 0.0642 ([0.0435, 0.0872]) | none |
| `mark-3` | set 1 | passed | — | `n/a` | 0.6240 ([0.5322, 0.7063]) | 0.1018 ([0.0737, 0.1338]) | kappa |
| `mark-4` | set 1 | passed | — | `n/a` | 0.7096 ([0.5954, 0.8012]) | 0.1329 ([0.0990, 0.1711]) | kappa |
| `mark-5` | set 1 | passed | — | `n/a` | 0.6122 ([0.5385, 0.6753]) | 0.1947 ([0.1515, 0.2357]) | kappa |

- **Rule check on `mark-4`:** `stands_in = false`, `kappa_with = {M: 0.6000, D: 0.5311}`, `share = 0.2152`, `kappa_of_the_readers = 0.7096`, `easier_sentences kappa = 0.6130`.

### Stage runs (set 2 and `read`) and cumulative spend

| Stage | UTC window | Exit | Lease / env | Requests / retries | Model field | Tokens `[in, out]` | DeepSeek spend (USD) | Log |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `label D --set 2` | `2026-12-15T01:41:56Z`–`01:45:17Z` | 0 | cloud API (no `gq` lease) | 1,167 cumulative (`smoke: 2`, `set1: 940`, `set2: 225`; 0 retries, 0 lost, 0 cut, 0 unanswered) | `deepseek-flash` (1,167/1,167) | `[1930058, 43860]` | `0.6316494` cumulative (cap `5.8423257`; **reconciled line total `1.5396` USD** = `0.5828` MV-40 + `0.3252` MV-56 + `0.6316` MV-42; PR #1416 originally cited `1.2116494` omitting MV-56) | `/tmp/a338/logs/label-D-set2.log` |
| `label M --set 2` | `2026-12-15T01:41:51Z`–`01:49:29Z` | 0 | cloud API (no `gq` lease) | 1,427 cumulative (`smoke: 2`, `set1: 1094`, `set2: 327`; 4 retries total, 0 lost, 0 cut, 1 job unanswered) | `MiniMax-M3` (1,427/1,427) | `[2945638, 45201]` | n/a | `/tmp/a338/logs/label-M-set2.log` |
| `read` | `2026-12-15T01:49:36Z`–`01:49:43Z` | 0 | `765e90cbd3` (`cpu:4`, threads 4; run once) | n/a | n/a | n/a | n/a | `/tmp/a338/logs/read.log` |

## D-023 audit summary (2026-12-15, part 285, PR #1416 `issuecomment-7720779686`)

- **Verdict:** **`passes with notes`** (`ready-with-nits`, 0 blocking, 3 minor nits resolved in part 285; **1,155/1,155 independent clean-room checks, 0 mismatches** recomputed from raw D/M journals, freezes, revisions, and `results.json` without importing `experiments.candidate_test`; 0 privacy/blindness leaks; strong-model LLM-built, no person confirmed it).
- **Informational notes for MV-43 / operator framing:**
  1. **Set-2 drift beside revised roles:** all 4 set-1 passing roles cleared set-2 stability floors (`kappa >= 0.50`, `mean_share >= 0.015`); `role-7` share halved (`0.0408` → `0.0205`, kappa `0.6411` → `0.6266`) and `role-13` kappa dipped just below `0.60` (`0.6707` → `0.5926`, share `0.2543` → `0.3227`); `role-3` and `role-9` were the most stable.
  2. **Knife-edge slots (`near_the_line = 12/19`):** `role-11` (`passed after one revision`) cleared `0.60` by `0.0052` (LODO min `0.5550`, `>40`-sentence kappa `0.5725`); two merges missed `0.60` by `< 0.003` (`role-1+12` `0.5998`, `role-4+13` `0.5974`); `role-2` (`too rare in this order`) had kappa `0.6740` and missed `0.03` by `0.0026` (`0.0274`, CI `[0.0204, 0.0353]`), worth surfacing among dropped candidates on MV-43's page.
  3. **Long-section (`>40` sentences) drag:** nearly all roles show lower kappa in `>40`-sentence sections than in shorter sections (by `0.11`–`0.26`), contributing to modest role kappas since about three quarters of sentences come from `>40`-sentence sections.
  4. **Reader asymmetry & `only_d_in_mv41`:** `only_d_in_mv41 = false` for all 10 discovery roles. On set 2, D assigns `other` over twice as often as M (`0.1628` vs `0.0699`), driving D's higher `outside` share (`0.5614` vs M `0.4346`).
  5. **D-109 disclosure:** all 18 revision/sameness sessions ran on `gemini-4-neon-high` under D-108/D-109 while Claude was at its weekly limit, with hash-verified isolation and monotonic journal chronology.
