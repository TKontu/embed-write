# ZP-01 part 1: counts (R313/A132)

Counts only, machine-computed by `experiments/zone_probe.py` at commit a4ab5d0 (`count` and
`freeze --counts-only` on the draft record `experiments/preregistration/zone_probe.draft.json`). No provider call,
no label, nothing written under the output folder. No expert or LLM judgment enters these figures. Parts 2 and 3
add their figures here after the record is promoted (D-034).

## Population

Source paragraphs of the MV-12 membership with 3 or more frame sentences that pass D-047's filter, outside the
90 sections MV-10 and MV-16 spent.

| Step | Paragraphs |
| --- | ---: |
| mapped paragraphs | 15,433 |
| under 3 frame sentences | 9,295 |
| in spent sections (3 or more sentences) | 280 |
| failing D-047's filter | 1,702 |
| **population** | **4,156** |

They lie in 1,464 sections of 65 documents. By kind: engineering 1,849, top10 994, social-science 496, computing 447,
physics 199, biology 102, essays 69. Uncapped, the three largest documents hold 35.4 % of the population; the
largest holds 733 paragraphs.

## Draw, cap and halves

- Per-document cap **125**: the smallest cap (in steps of 5) at which the seeded draw reaches the 2,500 target
  (cap 100 draws 2,327; cap 120 draws 2,497).
- Drawn: 2,500 paragraphs in 837 whole sections from 65 documents. The largest document gives 5.0 % and the
  three largest 15.0 %; 7 documents are at the cap. No section is larger than the cap.
- Halves (documents dealt before the draw): 33 and 32 documents; 1,246 and 1,254 drawn paragraphs.
- Drawn by kind (half 0 / half 1): engineering 412 / 454, social-science 237 / 246, computing 223 / 214,
  top10 186 / 173, physics 101 / 84, biology 52 / 49, essays 35 / 34.
- Expected agreed labels: about 1,569 (2,500 × 0.913 both answered × 0.6875 raw agreement, both from MV-16).
  That is a thin margin over the kill's 1,500.

## Window and calls

- Sections over the 40-frame-sentence window: 174 of the population's 1,464, and 122 of the 837 drawn. Drawn
  sections are shown in 1,006 windows that hold a drawn paragraph.
- Planned first attempts: 2,041 (MiniMax 1,033, DeepSeek 1,006, smoke 2). Call cap 2,453 (adds 20 % retries and
  4 smoke retries).

## Part 2: the labelling run (R313/A134)

**Outcome: labelling completed** (`labelling.json`: completed true, no reading, not capped). No probe reading exists
yet: the reading is part 3's. Every label is LLM-built (MiniMax-M3 and deepseek-v4-flash, MV-16's settings); no expert
judged anything; one draw. One run under the confirmed record `experiments/preregistration/zone_probe.json`
(PR #1029), from the worktree at b17d8ef, the three commands of the record's `part_2_commands`, each once.
Figures below are counts taken from the stages' printed summaries, `early.json`, `labelling.json`, `smoke.json` and
counts of log lines by event and provider; no label or reply was read.

### Freeze

- Frozen at 2026-12-07T22:46:17Z; `freeze.json` sha256 `6f2e9519f55e227545ae51500efc6cacc8a6f48d7c6e13cc28905a2823967d16`.
- It binds the record (sha256 a03cb112…6453b144), the harness and the 26 code files by sha256, and every input's
  sha256; its counts equal the dry check's (population 4,156 / 1,464 / 65; drawn 2,500; halves 1,246 / 1,254;
  1,006 windows; planned first attempts 2,041).

### Smoke

| Reader | Attempts | Parsed |
| --- | ---: | --- |
| MiniMax-M3 | 1 | yes |
| deepseek-v4-flash | 1 | yes |

Passed; 2 calls.

### First-400 checkpoint

| Figure | Value | Bar |
| --- | ---: | --- |
| paragraphs | 400 | |
| both answered | 389 | |
| Kz | 0.6117 | early stop under 0.50: not met |
| MiniMax unanswered | 2.75 % | unsteady over 10 %: not met |
| DeepSeek unanswered | 0.00 % | unsteady over 10 %: not met |

No stop; the rest was sent. 345 calls had been made at the checkpoint (smoke included).

### Calls

| Phase | MiniMax | DeepSeek | Total |
| --- | ---: | ---: | ---: |
| smoke | 1 | 1 | 2 |
| first 400 | 178 | 165 | 343 |
| rest | 921 | 879 | 1,800 |
| **all** | **1,100** | **1,045** | **2,145** |

2,145 of the cap of 2,453 (87.4 %); the cap was not reached. Jobs with an outcome: 327 in the first phase,
1,712 in the rest.

Failed attempts, as counts by kind: replies that did not parse, MiniMax 15 + 67, DeepSeek 3 + 39 (first + rest);
client errors, all of kind `length` (reply budget reached): MiniMax 2 + 4, DeepSeek 0 + 9.

### Interruptions, wall time, files

- Interruptions: 0; continuations: 0. Both logs end in a newline (last byte checked); step (i) not needed.
- Wall time: freeze 22:46:16Z, smoke 22:46:25–22:46:27Z, label 22:46:31–22:56:06Z (9 min 35 s).
- sha256 (private, `output/moves/zp01-r313/`):
  - `first.jsonl` a51089e57b368465d74b5b1bb07fd59f7b97fc995375afbddea26e895e0167c2
  - `early.json` 4d92754042717e88a4d7d3fe49cca8057f1ec7e88fdc7e7cef0bb926385a83d1
  - `rest.jsonl` 84b5215c2909b9dfcdf5d718d512658a78752ed23eb9c1ff2f040ab42461fcaf
  - `labelling.json` b8ba2e9f3830f29ba59a22306bbbda3a582b873c79f33a6130818af5e31e41b4

### Deviations

None in the run. The last-byte check used `tail -c 1 | od` in place of `xxd` (absent on this host); same byte.
