# D-205 Original CC-BY arXiv PDF Overlay Showcase — Build & Chromium Verification (R313/A823)

- **Decision / Authority:** `D-205` (amending `D-203`: render original CC BY 4.0 arXiv PDF as-is with zero copied paper prose, translucent sentence highlight overlays, 0 px reflow, and non-overlapping left/right side-margin labels), `D-197` & `I8` (strictly descriptive, non-directive UI copy), `D-200` & `D-202` (pure CPU / zero GPU, `$0.00` USD), `I9` (100% offline, zero CDN, lazy `numpy` and `pymupdf` imports).
- **Assignment:** `R313/A823` (`task/r313-d205-pdf-overlay-showcase`, base `f7067dc29c068bfd75c20d8f4dea3e7f7f6fbbe6`).
- **Generator:** `scripts/build_showcase.py` (unwired by design in product code; deterministic CLI; schema `embed-write-showcase/2`; lazy `numpy` inside `_load_predictions_npz` and lazy `pymupdf` inside `_render_pdf_pages`).
- **Offline unit tests:** `tests/test_build_showcase.py` (`7/7` OK under `/work/embed-write/.venv/bin/python` with zero `pymupdf` dependency).

## Chosen Public Open-License Paper & Provenance

- **Paper:** *Beyond Elo: A Game-Theoretic Chess Rating System with Skill-Dependent Draw Propensity* (`arxiv_physics__2612.21702`, arXiv `2612.21702v2`, `physics.soc-ph`, 7 pages)
- **Source URL:** `https://arxiv.org/abs/2612.21702v2`
- **License:** `CC BY 4.0` (`http://creativecommons.org/licenses/by/4.0/`)
- **Cached original PDF:** `/work/embed-write/output/public-ood-eval/raw/arxiv_physics__2612.21702.pdf` (`290,126` bytes, 7 pages, rendered at `160` DPI via `pymupdf` `2.2` under `/opt/venv/bin/python3`).
- **Sentence alignment coverage:**
  - Total sentences in `output/public-ood-eval/sections.jsonl`: `104` across `7` sections (`103/104` aligned, `99.0%`).
  - Evaluated sentences in `output/moves/mv134-r313/table-public.jsonl` + `output/moves/mv141-r313/predictions.npz`: **`83/84` aligned (`98.8%`)**.
  - Unmatched evaluated sentence (`1/84`): `sec-6-s10` (crosses page 5 -> page 6 boundary around a figure/citation gap where PDF superscript citation digits and page break exceed local alignment threshold).
- **Predictions & calibration:** LLM-consensus distilled `ModernBERT-large` 9-head predictions (`expert_count = 0`, provisional; not a gate verdict). Frozen role calibration `tau = 0.7302` (`0.7301686230853879`), `T = 1.7188` (`1.7187544612595582`, `G-04` cautious mode): `35/83` aligned evaluated sentences (`42.2%`) above cutoff across `5` rhetorical roles (`provide_background_or_context`: `15`, `describe_method_or_procedure`: `9`, `explain_mechanism_or_cause`: `7`, `report_finding_or_observation`: `3`, `state_limitation_or_caveat`: `1`); `48/83` (`57.8%`) shown with quiet `below cutoff` indicator; all `8` binary discourse mark heads active at `p >= 0.50` (`signposting`: `30`, `own conclusion`: `26`, `causal`: `25`, `cites source`: `15`, `quantified`: `10`, `comparative`: `4`, `evaluative`: `3`, `hedged`: `2`).
- **Refresh path:** Refreshable from the `D-201`/`D-204` public-only HF checkpoint.
- **Zero-prose, offline & non-directive invariants:**
  - Copied paper sentence prose in `showcase-data.json` or `index.html`: **`0`** hits (`0` prose fields; overlay records store only page numbers, normalized bounding-box `rects`, anchor coordinates, and calibrated probabilities).
  - External CDN references in `index.html`: **`0`** (100% offline).
  - Non-directive label lint (`analysis.signals.lint_non_directive_label` / `NON_DIRECTIVE_BANNED_TERMS`): **`0`** violations.
  - Private data markers: **`0`** hits; `$0.00` USD, zero GPU leases.

## Generated Static Output (Gitignored)

Built to `/work/embed-write/output/showcase/` (ready for `review link embed-write-demo /work/embed-write/output/showcase`):

| File | Size | SHA-256 |
| --- | ---: | --- |
| `index.html` | `137,906 B` | `810fb2efc9f19cbe4150bf7f24c929a3f0217e322945a3bd838a454ea2c2db4d` |
| `showcase-data.json` | `173,245 B` | `aed581fe2da902d9c66a4c5ddb653ddc37c1b8af1e61a654779ffc88621f9ba3` |
| `pages/page-01.png` | `528,446 B` | `b7811a4c15c819bac9b0305f9169ad46b7212a1486bea037f20c55c9c78557fb` |
| `pages/page-02.png` | `513,934 B` | `9a62b8a7e4a22c710b823a3f944225843ce2163171770e1b9cc848aa634e7a18` |
| `pages/page-03.png` | `460,840 B` | `305df4100a2572169f3b7c0fa87cd63a964edc60996302cc407f4a2b2947c226` |
| `pages/page-04.png` | `413,711 B` | `dc0e87047bcbf470c37f825ca3a54aaf5bc535a1ec8a9193de8f918eaa0343a4` |
| `pages/page-05.png` | `565,816 B` | `3877de5792b1ea81f1783b5b06105512772221d6a7769efef72ec865660c219a` |
| `pages/page-06.png` | `539,072 B` | `81f97e5057fd830fa4204112b62b7f45bf871df4a5b72892d35b055de8243a95` |
| `pages/page-07.png` | `212,627 B` | `9364ba2235c23149a1a588d406d539c36a3dd46b11e3eb67c6f03c275aba488e` |

## Headless Chromium Verification (`chromium-1194` via CDP)

Verified `/work/embed-write/output/showcase/index.html` served over local HTTP at both desktop (`1440x900`) and mobile (`390x844`) viewports:

| Check | Desktop (`1440x900`) | Mobile (`390x844`) |
| --- | --- | --- |
| Console errors / uncaught page errors | `0` / `0` | `0` / `0` |
| Original PDF page images loaded (`naturalWidth > 0`) | `7/7` | `7/7` |
| Horizontal overflow (`scrollWidth <= clientWidth`, all modes & scroll) | `false` (`1425 <= 1425`) | `false` (`390 <= 390`) |
| Measured PDF page reflow (`max \|delta\|` across `scroll`/`all`/`clean`) | **`0 px`** | **`0 px`** |
| `Highlight on scroll` activation (`y = 0` -> scrolled to p. 2) | `4` -> `16` active sentences | `4` -> `11` active sentences |
| `Show all` mode active aligned sentences | `83` | `83` |
| Side-margin label vertical overlaps (`scroll` top / `scroll` mid / `Show all`) | `0/0` (`4/4`), `0/0` (`16/14`), `0/0` (`83/72` left/right) | n/a (margins hidden on mobile) |
| Filter chip toggle & clear (badge / dimmed -> cleared) | `1` / `82 -> 0` | `1` / `82 -> 0` |
| Click-to-pin detail panel open & close (zero prose) | `true` / `true` (`Section 1 · sentence 6 · page 1`) | `true` / `true` (`Section 1 · sentence 6 · page 1`) |
| Light/dark theme toggle & `localStorage` persistence | `light -> dark` (persisted) | `light -> dark` (persisted) |
