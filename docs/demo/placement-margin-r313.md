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
