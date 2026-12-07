# DE-07 placement in the margin: build and real-report run (R313/A122)

Counts only. The report copy and its sidecar are private under `/work/embed-write/output/demo-r313/`,
never committed, never quoted. No report is named here; no sentence is quoted.

- **Assignment:** R313/A122, row DE-07 (`docs/todo-06-editor.md`), base `57e3a89e1fe4bc14abe366ff4484142b775af838`.
- **Code:** built at `3e9ed44a14c0073f1b451646a6ae454ef16910e8` (clean checkout; recorded in the sidecar header).
- **Built by:** machine. The builder computes nothing new: it reads PL-03's stored scores. No model, no provider
  call, no network. No person has judged any suggestion.

## Inputs (sha256 checked by the builder before reading)

| Input | sha256 |
| --- | --- |
| `output/moves/pl03-r313/candidates.jsonl` (list N) | `830f2dedcc2c13fe923b94a393557fecbe4befdad635127228f6d17ef895f4da` |
| `output/epistemic-corpus-v3/frame.jsonl` | `cf6037973a91f4adf1f5ab1fbc6da49c93dc721cd9971fa1d5c9a60a84c9a9ab` |
| `output/op01-r313/out-2/freeze.json` | `e97dea3e94b043a55d4961aa1da9bc1970c684128405ffc555b97d36e5453832` |
| `output/op01-r313/out/freeze.json` | `5008f4e5a1b9dcaeb581cfbb8b69ca6ee9c644a9610f413be4c6334e0b7246a9` |

## Build: `python -m service.demo_placement build`

- **Candidates passed over:** 1 of the freeze's 15, rank 0, because it is the OP-01 page report. The chosen
  report is rank 1, so the first freeze's report (rank 12) was never reached. Neither OP-01 report was opened.
- **Candidate rows for the chosen report:** 77.
- **Showable suggestions:** 60.
- **Dropped:** 17. 13 because the other paragraph fails `eligible_flags`; 4 because the sentence fails
  `eligible_sentence`. None was dropped for being found 0 or several times in the Markdown, and none because the
  other paragraph's first sentence was not found exactly once.
- **Over the cap of 10:** 50.
- **Shown:** 10, strongest first by the PL-03 misfit.
- **Sidecar sha256:** `86783f377b46fa3de808ed7aa9aa44964cc9d5a0365e9524f8c8bd6a7e5f6899`.
- **Report copy sha256:** `80edaadcf64819a337aa32df26b073c5111986515def9397b4b10354183329fb`.

## Real-report run: `npm run smoke:browser -- --report OUT/report.md --placement OUT/report.placement.json`

Headless Chromium 141.0.7390.37 (playwright chromium-1194), relaunched with `--no-sandbox` because the host has no
usable sandbox. The run used two temporary copies beside the sidecar and removed them afterwards. 5 passed, 0 failed:

| Step | Result |
| --- | --- |
| P1 page loads with `--placement` | PASS: 0 exceptions, 0 console errors |
| P2 margin marks against the sidecar's items | PASS: 10 marks, 10 dotted underlines, 10 items; the limits line is shown and equals the sidecar's text |
| P3 mark → inspector → "show the other paragraph" | PASS: the label is "machine suggestion"; no forbidden word; 1 block outlined; the selection is in the outlined block |
| P4 no-edit save with `--placement` | PASS |
| P5 no-edit save without `--placement` | PASS: 0 marks; the save equals P4's (894880 bytes each) |

**Residual:** a no-edit save of this report does not equal the file as built, both with and without
`--placement`. This is the editor's existing Markdown round-trip, not this change.

**Still owed before the operator is told** (DE-07, D-023, D-043 item 5): a strong-model audit of the running demo
on this report, then the loop manager's look.

## After review: repair and re-run at `b70bf572c3d422395c38c7d7f9a25365122a495c` (planner record, supervised round 17)

- **First review** (review-lens, LLM-built) at `dba42e2`: 2 material defects. After an edit the action redrew the
  underlines and marks at the positions of the document as opened; the sidecar's `report_sha256` was never compared
  with the served report. Both repaired on the branch, tests first; the builder did not change, so the sidecar and
  the counts above stand.
- **Second review** at `b70bf57`: ready, 0 material.
- **Checks at `b70bf57`:** Python gate 3696 tests OK (4 skipped); editor tests 410 of 410; existing browser smoke
  29 of 29; real-report run 5 of 5 (10 marks, 10 underlines, 10 items; equal no-edit saves).

## D-023 audit of the running demo at `b70bf57`: pass with limits

Strong model, LLM-built, one auditor; no expert or operator judgment. Full text: PR #1002, comment 7485200082.

- **Held for all 10 items:** the underline is one whole sentence equal to the stored one, on its own block; the
  outlined block is the one the sidecar names and is whole prose; the inspector wording, score and action; the
  limits line (the PL-08 sentence compared by program, word for word); no forbidden word in the page's own text.
- **Counts recomputed from the inputs:** 0 mismatches (rows 77, showable 60, dropped 13 + 4, shown 10, the 10
  strongest in order). Not checked: "passed over 1" against the freeze files (from the code, the passed-over report
  is skipped by key before any report is read).
- **Limits:** the other paragraph is not adjacent for 2 of 10 (the page says "neighbouring"); 1 suggestion's own
  paragraph is a fragment split by a footnote; for those 2 the outline is mostly out of view after the scroll;
  10 small marks in 2,465 blocks are hard to find and the limits line scrolls away. Minor: 1 underline includes a
  footnote number; unrelated demo controls stay on the page; stacked marks not exercised (10 distinct blocks).
- **The auditor's own reading of the 10** (LLM-built, one reader, one pass, no person's judgment): 2 fit the other
  paragraph at least as well as their own, 8 look like shared words only (1 arguable), 0 clearly neither.
- **No-edit save against the file:** 72 lines differ, all backslash escaping; not visible in the page.

The operator has not been told. Row DE-08 (`docs/todo-06-editor.md`) takes up the limits; its run is recorded below
when it exists.
