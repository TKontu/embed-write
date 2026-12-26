# D-199 Cross-Section Consistency Side-by-Side Review (`d192-consistency-r313-v3`)

- **Assignment:** `R313/A816` (`D-199-consistency-diff-review-v3`)
- **Rulings:** `D-199`, `D-200` item 3, `D-202` (pure CPU / zero GPU), `D-080` (JSON-only on shared template, zero template edits), `D-197` (strictly non-directive labels)
- **Status / Epistemic basis:** **LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD)**. Public OOD-01 documents only; zero private corpus text; zero `test_half`.
- **Page path for loop-manager browser check & `review link`:** `/work/embed-write/output/d192-consistency-review-v3/page/` (not yet linked; awaiting PR merge and loop-manager check per `D-080`/`D-199`).

## Summary

Extended `service/review_consistency.py` with a `diff-review/1` builder (`build_diff_review_data`, `render_diff_review`, `diff_give_aways`, `build_diff_review_page`, `read_diff_answers`, plus CLI subcommands `build-diff` and `read-diff-answers`) while preserving all existing `v2` (`doc-review/1`) functions and tests.

The v3 page reuses the already-computed `v2` freeze and NLI scores read-only (zero GPU re-scoring, zero private corpus reads, zero `test_half`), injecting only `diff-review/1` JSON into the verbatim shared `/work/reviewserver/templates/diff-review/index.html` template.

## Pinned Inputs & Artifact Checksums

| Artifact | SHA-256 |
| --- | --- |
| Shared `diff-review` template (`index.html`) | `0ea821cb0a0bd7060090f0d6db094acf1483c5497b0291ddadb5080fdd4e49c7` |
| Input `freeze.json` (reused read-only from v2) | `4d2e6a10a581263c6a9427d9de608dacfab3ee29ebe24a3a395da42ba2943a18` |
| Input `nli_scores.json` (reused read-only from v2) | `ad64fe6e5c5803ab9b36761e4cbbe190f10883a597b53244cd17b2320b4b0c23` |
| Built `d192-consistency-r313-v3` JSON payload | `e0f40f7d811cab570c89d8a8ffdbb2d64f2a1a5aba2fc4a99747cd568497799c` |
| Built `index.html` | `6dac4665d0df39567682309f3855c6713a1872061c408a2bf50a2fb082ac335c` |

## Pair Counts (Counts-Only)

- **Page ID:** `d192-consistency-r313-v3` (`schema: "diff-review/1"`)
- **Total frozen pairs:** `30` across `22` public OOD-01 documents
  - `factual_contradiction` (DeBERTa-NLI): `15`
  - `quantity_conflict` (deterministic numerical scan): `10`
  - `date_conflict` (deterministic date scan): `5`
- **Blocks emitted:** `60` (`30` `h2` pair headers + `30` aligned full-segment `p` blocks with `ops` keyed `pair_01`..`pair_30`)
- **Changes / bubbles:** `30` (`Accept` = Real cross-section conflict, `Reject` = False alarm, `Revise` = Ambiguous or context-dependent; strictly non-directive per `D-197`/`I8`)
- **Give-away check (`diff_give_aways`):** `0` findings (zero leaked doc IDs, zero raw section keys, zero private paths, zero directive/quality words in chrome/headings/titles/hints)

## Real Headless Chromium Verification (`look.json`)

Served `/work/embed-write/output/d192-consistency-review-v3/page/` over loopback (`127.0.0.1`) and verified in headless Chromium (`look.json` saved at `/work/embed-write/output/d192-consistency-review-v3/look.json`):

- **Errors:** `0` console errors, `0` uncaught page errors, `0` failed local non-`/api/` requests.
- **`1440x900` Desktop — Side-by-side (`b`) view:**
  - Light & dark themes: `scrollWidth = 1425 <= innerWidth = 1440` (`0` horizontal overflow failures).
  - Rendered `.sbs` grid with `60` non-empty `.cell.old` cells and `60` non-empty `.cell.new` cells (`30` `h2` + `30` full-segment `p` per column).
  - `30` visible `.chg.del` highlights (left/earlier column) and `30` visible `.chg.ins` highlights (right/later column), `30` right-margin bubbles.
  - Clicking a highlight activated `.bub.on`; clicking `Accept` updated `exportJSON()` (`schema: "diff-review-answers/1"`, `decided: 1`, `accept: 1`, `total: 30`).
- **`1440x900` Desktop — Suggestions (`s`) view:**
  - Light & dark themes: `scrollWidth = 1425 <= innerWidth = 1440` (`0` overflow failures), `30` `h2`, `30` `.chg.del` + `30` `.chg.ins`, `30` right-margin bubbles, decision click + export verified.
- **`390x844` Mobile:**
  - Light & dark themes: `scrollWidth = 390 <= innerWidth = 390` (`0` overflow failures), `30` `h2`, `30` units, highlight click opens `#sheet.open`, decision click + export verified.
- **Overall:** `all_passed: true`.

## Next Step (Loop-Manager)

Inspect `/work/embed-write/output/d192-consistency-review-v3/page/` in a browser after PR merge and run:

```sh
/work/reviewserver/bin/review link d192-consistency-r313-v3 /work/embed-write/output/d192-consistency-review-v3/page
```
