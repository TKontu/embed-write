# MV-139 · Limitation page results & D-168 closure of MV-140

Supervised round 81 (`2026-12-22`; planner, `agy` / `gemini-4-neon-medium`), rows **MV-139** and **MV-140** of
`docs/todo-09-corpus.md`, decisions **D-167** and **D-168** (under D-034, D-023, D-069, D-079, D-080, D-165).

**Basis:** one person, a chosen sample (`30` public sentences from `MV-136`'s pool + `1` general question, page
`limitation-public-r313-b`, live since `2026-12-20T17:33Z`). No kappa, no rate for all text, and no figure for the scheme.
No sentence, heading, title, or document ID of the sample is quoted.

## 1. Frozen verification and inputs

Run under `gq` CPU lease `61ca5418f5` (`cpu:1`, thread caps `1`, `$0.00` USD, `service/review_limitation.py` unchanged):

- `verify-freeze --out /work/embed-write/output/moves/mv139b-r313`: `ok: true`, `freeze_sha256: 09fcbb2e5cf6e2a21e832d27229a5ffe0744962740f99d3acf5687d144b3482a`
- `page_sha256`: `e58c307aa3570b5b703815139f37cc6c361dcdd6092a054f555e230f5a7aa754`
- Private answers file: `output/review-server/answers.json` (`sha256: c82eeef308eb753c3f5d9d82d49fad3855fb6dac3b2437cf9bcfa57546dd54d0`, page `limitation-public-r313-b`, `exported_at: 2026-12-22T19:52:23.497Z`, `31` entries)

## 2. Frozen `report` counts (one person, a chosen sample)

Command: `python -m service.review_limitation report --out /work/embed-write/output/moves/mv139b-r313 --answers /work/embed-write/output/review-server/answers.json --page limitation-public-r313-b` (cross-checked directly against `key-limitation-public-r313-b-e58c307aa357.json` and `answers.json`, `0` differences):

- **Operator answers on the `30` sentences:** `11` yes, `17` no, `2` not sure, `0` unanswered (`28` answered with yes or no).
- **By draw group:**

| Group | Shown | Operator yes | Operator no | Not sure | Unanswered |
| --- | --- | --- | --- | --- | --- |
| Readers differ (`differ`) | 18 | 7 | 10 | 1 | 0 |
| Both yes (`both`) | 6 | 4 | 1 | 1 | 0 |
| Both no (`neither`) | 6 | 0 | 6 | 0 | 0 |
| **All** | **30** | **11** | **17** | **2** | **0** |

- **Each reader beside the operator (on sentences answered yes or no; one person, a chosen sample):**

| Reader | Part | Same / of | Both yes | Only operator yes | Only reader yes | Both no |
| --- | --- | --- | --- | --- | --- | --- |
| Gemma | All | 18 / 28 | 11 | 0 | 10 | 7 |
| Gemma | Readers differ (`differ`) | 8 / 17 | 7 | 0 | 9 | 1 |
| Gemma | Both yes (`both`) | 4 / 5 | 4 | 0 | 1 | 0 |
| Gemma | Both no (`neither`) | 6 / 6 | 0 | 0 | 0 | 6 |
| Qwen | All | 19 / 28 | 4 | 7 | 2 | 15 |
| Qwen | Readers differ (`differ`) | 9 / 17 | 0 | 7 | 1 | 9 |
| Qwen | Both yes (`both`) | 4 / 5 | 4 | 0 | 1 | 0 |
| Qwen | Both no (`neither`) | 6 / 6 | 0 | 0 | 0 | 6 |

- **Criticism of other people's work:**
  - General question ("Does criticism of other people's work count as a limitation?"): **`no`**.
  - `found_by_the_word_rule_for_criticism` (`6` drawn): `3` yes, `3` no, `0` not sure, `0` unanswered.
- **Operator notes:** `0`.

## 3. Application of D-168's frozen rule for MV-140

D-168 (frozen `2026-12-20`, before any answer existed) required:
1. Operator answers at least `20` of the `30` sentences with yes or no: **`28 / 30`** (`>= 20`, holds).
2. One and the same reader gives the operator's answer on at least three quarters (`>= 0.75`) of the answered sentences in **each** of two parts:
   - **Readers agree (`both` + `neither`, `11` answered yes/no):** Gemma `10 / 11` (`0.9091`), Qwen `10 / 11` (`0.9091`) — holds (`>= 0.75`).
   - **Readers differ (`differ`, `17` answered yes/no; bar `>= 13 / 17`):** Gemma **`8 / 17` (`0.4706`)**, Qwen **`9 / 17` (`0.5294`)** — **fails for both readers** (`< 0.75`).
3. Notes exception ("unless the operator's notes hold a rule that a question can ask for directly"): **`0` notes**, does not apply.

**Outcome (D-168 item 2):** **MV-140 closes without a run.** The role `state_limitation_or_caveat` stays the only place where the scheme holds limitations. No flag, gate, or default changes.
