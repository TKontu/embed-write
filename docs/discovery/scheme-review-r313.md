# MV-43 · Scheme-edit review page: freeze, private preview build, and browser check

Prepared by lane R313/A343 (2026-12-15; `agy`, D-108) from MV-42's D-023-audited `results.json` (`70d6a89ee8fca2e4fb73af06d0ad4555268af20f2fe0425957b3d882128855f8`), under row MV-43 of `docs/todo-09-corpus.md` and decisions D-023, D-079, D-080, D-092 step 6, D-100, D-106. **Merged & D-023 audited (PR #1419 merge `c515daf`, reviewed head `da14986b`, `issuecomment-7721372047`; 471/471 checks, 908/908 privacy checks, 6 screenshots verified); held offline on private `preview-root` awaiting the loop manager's screenshot check and MV-33's marks.**

Counts, hashes, arguments, and browser verification metrics only; no candidate name, definition, test, document id, title, or corpus text is quoted.

## Code extensions (backward-compatible)

- `service/review_scheme.py`: optional per-candidate `note` and `fields` rendered in that candidate's right-margin bubble (never in `meta` above the text; `_meta` also refuses any dropped candidate name/definition/test); optional top-level `dropped` list rendered at the end of the paper as one `h2` block (`"Candidates dropped by MV-42"`) and one `p` block per dropped candidate with a right-margin `question` bubble (`options: ["Leave dropped", "Keep"]` with per-option hints), tracked separately in the private key and counted in `summary()` (`dropped`, `dropped_answered`, `dropped_choices`). Existing schemas without `dropped` or per-candidate `fields`/`note` remain 100% backward compatible. `TEMPLATE_SHA` unchanged (`4ae06ca19afceb65d6568fd083bf71e2f6020dab6d96ac06582bdcad6c9ba0a6`); `/work/reviewserver/templates/doc-review/` untouched.
- `service/scheme_inputs.py`: populates per-candidate `fields` (MV-42 outcome, deciding kappa and mean share, deciding set, `near_the_line`, set-2 check for set-1 passing roles, `only_d_in_mv41` when true, person-check state for roles) and `draft['dropped']` with each dropped candidate's `reason` and deciding `fields` (including failed merge figures where tested).
- Tests-first commit: `ed6d390` (4 new tests red before implementation); implementation commit: `40d6bd5` (26/26 unit tests green in `tests.test_review_scheme` and `tests.test_scheme_inputs`).

## Freeze arguments and counts

- **Command (`service.scheme_inputs`):**
  - `--out /work/embed-write/output/moves/mv43-r313 --sections 8 --examples 3 --longest-words 750 --seed 43001`
  - Lease `c77a67daa8` (`cpu:4`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, exit 0, log `/tmp/a343/scheme-inputs.log`).
- **Selection outcome:**
  - Proposed candidates: `9` (`5` roles, `4` marks)
  - Dropped candidates: `10` (`9` roles, `1` mark)
  - `without_example`: `0`; `too_few_examples`: `0` (all 9 proposed candidates have 3 real-text examples)
  - Real-text examples: `27` across `6` sections from `3` documents (`2,371` words in real-text sections; `2,499` words total including the dropped-candidates appendix; `104` blocks; `37` annotations)
  - `not_shown`: `7` documents (exact match with MV-33's `output/moves/mv33-r313/freeze.json`; `0` overlap with shown sections)
  - Estimated operator reading time: 30–45 minutes.
- **Global `meta` caveats included in `freeze.json`:** estimated time (30–45 min), MV-42 roles reading (3) (`43.5%` M / `56.1%` D outside, 4 merges tested and failed), MV-42 marks reading (4/5 passed, 1 failed on kappa, no text rule stood in), basis & limits (two cloud models, 29 docs / 22 set 2, ~3/4 from >40-sentence sections, no expert judgment, one reader helped find categories), group-order sensitivity (`ARI 0.139` and `0.070`), person check pending MV-33 and zero MV-33 documents shown.

## Private build and hashes

- **Command (`service.review_scheme build`):**
  - `--out /work/embed-write/output/moves/mv43-r313 --root /work/embed-write/output/moves/mv43-r313/preview-root`
  - Lease `615bbf85dc` (`cpu:4`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, exit 0, `code_commit: 40d6bd5123b1a029fb226b49a3ea025e044da392`, log `/tmp/a343/build.log`).
- **Artifact SHA-256 hashes (all private under `/work/embed-write/output/moves/mv43-r313/`):**
  - Input MV-42 `results.json`: `70d6a89ee8fca2e4fb73af06d0ad4555268af20f2fe0425957b3d882128855f8`
  - `draft.json`: `e3952338eaa7d866ac3e969a676d56aa4dbd21b1599b6f7401e5d4b83249062d`
  - `beside.json`: `2a38dffa4eaf17d5c32471eb9d0f36959cbecd0aac5baaca8725b8475a0b8d56`
  - `freeze.json`: `0889e6a5b60c35e0d04c6152d8f13d6670286feb160df050f52d5aed1f2b67d7`
  - `key-scheme-r313-81b15d97284b.json`: `1594d1eda17d30e83b320248cbcae7eec5a8cdefaf9facdee83bc7b16d6fe971`
  - `page_sha256` (embedded doc-review build SHA): `81b15d97284b9a7e1c4440dcabaa5b14513075f90acea17367c5763f06724995`
  - `preview-root/pages/scheme-r313.html` (file SHA): `9ee1b9d8d5dcdb9f405e3f15bf452a46c70068bfee722f51380514dc77a0e05b`
  - Pinned `doc-review` template SHA: `4ae06ca19afceb65d6568fd083bf71e2f6020dab6d96ac06582bdcad6c9ba0a6`

## Headless Chromium verification (D-079, D-080)

- Verified against a temporary loopback `service.review_server` serving `preview-root` (stopped cleanly by PID and synthetic test answers removed afterwards); lease `f126e6076d` (`cpu:4`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, exit 0, log `/tmp/a343/browser-look.log`).
- Browser: Chrome `141.0.7390.37` (`/home/dev/.cache/ms-playwright/chromium-1194/chrome-linux/chrome`); script `/work/embed-write/output/moves/mv43-r313/look/look.mjs`; JSON log `/work/embed-write/output/moves/mv43-r313/look/look.json`.

| Viewport | Anchors | Paper exact | Overlaps | On paper | Sideways scroll | Bubbles opened / visible | `fields` rendered | Max drift (px) | Save & reload (`q001`, `d001`) | Console/page errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `1440×900` | `37/37` | `true` | `0` | `0` | `0` | `37/37` / `37/37` | `37/37` | `4` (median `4`) | `ok: true` | `0` |
| `1000×800` | `37/37` | `true` | `0` | `0` | `0` | `37/37` / `37/37` | `37/37` | `4` (median `4`) | `ok: true` | `0` |
| `390×844` | `37/37` | `true` | `0` | n/a | `0` | `37/37` / `37/37` | `37/37` | `246` (bottom sheet) | `ok: true` | `0` |

- `service.review_scheme summary` on the synthetic saved answers (`q001: Keep`, `d001: Keep`) returned `candidates: 9, candidates_answered: 1, examples: 27, examples_answered: 1, dropped: 10, dropped_answered: 1, dropped_choices: {"Leave dropped": 0, "Keep": 1}`.
- Private screenshots (12 PNGs, never committed) saved under `/work/embed-write/output/moves/mv43-r313/look/shots/`:
  - `1440-{top,middle-selected,dropped,dropped-selected}.png`
  - `1000-{top,middle-selected,dropped,dropped-selected}.png`
  - `390-{top,middle-selected,dropped,dropped-selected}.png`

## Independent review & D-023 clean-room audit (merged)

- **PR #1419 (`c515daf`, reviewed head `da14986b`, `issuecomment-7721372047`; LLM-built, no person confirmed or judged it):** independent strong-model code review `ready-with-nits` (0 blocking, 4 minor nits) and D-023 clean-room audit `passes with notes` (**471/471** structured checks passed with 0 mismatches; **908/908** privacy checks with 0 hits; 6 private screenshots inspected across 1440×900, 1000×800, 390×844; local gate `4c663c973e` 5,591 run, 51 skipped, OK).
- Verified bit-for-bit HTML reproduction from `freeze.json`, exact partition of all 19 MV-42 candidates (9 proposed including `role-11`'s revised set-2 wording + 10 dropped with deciding figures/reasons), exact MV-33 exclusion (`not_shown = 7`, 0 overlap), 27/27 real-text examples confirmed verbatim and matched to raw settled M+D labels (all 3 `role-11` examples from set 2), `TEMPLATE_SHA` unchanged, and nothing published live.
- **Recorded non-blocking nits / notes:** (1) stale module docstrings in `review_scheme.py`/`scheme_inputs.py`; (2) template global Review menu lists shared `'Keep'` once with proposed hint (per-bubble hints/popovers/bottom-sheet are exact); (3) `_fmt()` bool check; (4) unit-test branch coverage of `'Merge tested'`/`'Set-2 check'`/`'Only D in MV-41'` (all exercised on real MV-42 data in audit); (5) `role-11` bubble omits set-1 share (`6.0%`, `use_changed=false`); `d001` tall bubble clips Note textarea edge at 1440×900/1000×800 until slight scroll; section 6 ends with a short non-English paragraph from genuine unaltered corpus text (not highlighted).

## Residuals / next steps

- Page is held offline on private `preview-root` (not linked on `/work/reviewserver` and not live to the operator).
- Completed: (1) independent code review and merge (`PR #1419`, `c515daf`), (2) D-023 clean-room audit (`issuecomment-7721372047`).
- Awaits: (1) loop manager's screenshot inspection from `/work/embed-write/output/moves/mv43-r313/look/shots/` (dashboard item `mv43-lm-check`), and (2) MV-33 operator marks before publishing live.
