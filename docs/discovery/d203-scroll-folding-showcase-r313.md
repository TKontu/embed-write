# D-203 Scroll-Folding Model Showcase — Build & Chromium Verification (R313/A815)

- **Decision / Authority:** `D-203` (static scroll-folding model showcase webpage on `reviewserver`, `embed-write-demo`), `D-197` & `I8` (strictly descriptive, non-directive UI copy), `D-200` (pure CPU / zero GPU lane alongside `D-201`/`D-202`), `I9` (self-contained offline static HTML/JSON, zero top-level NumPy/PyTorch imports).
- **Assignment:** `R313/A815` (`task/r313-d203-scroll-folding-showcase`, base `bed59ff5a9324da13d6783c1790e209deea38603`).
- **Generator:** `scripts/build_showcase.py` (unwired by design in product code; deterministic CLI; lazy `numpy` import only inside `_load_predictions_npz`).
- **Offline unit tests:** `tests/test_build_showcase.py` (`5/5` OK).
- **Generated static output (gitignored, ready for loop-manager `review link embed-write-demo`):**
  - `/work/embed-write/output/showcase/index.html` (`72 KB`, sha256 `d5c2722801b37b44c6311810d331e2c944c8efe100ebb4a8bd2fb421797bb3d3`)
  - `/work/embed-write/output/showcase/showcase-data.json` (`75 KB`, sha256 `3fdc6e3c05560e3954a2e2a63faf21123b77029a9954f241d2806410e8616f85`)

## Chosen Public Open-License Excerpt & Provenance

- **Paper:** *SafeUMM: Safety Alignment of Unified Multimodal Models with Learned Refinement and Utility-Aware Rewards* (`arxiv_cs__2612.25141`, arXiv `2612.25141v1`, `cs.CL`)
- **Source URL:** `https://arxiv.org/html/2612.25141v1`
- **License:** `CC BY 4.0` (`http://creativecommons.org/licenses/by/4.0/`)
- **Excerpt structure:** `3` consecutive sections (`sec-2` *Related Work*, `sec-3` *Understanding the Safety–Utility Trade-off*, `sec-4` *SafeUMM: Learning to Refine with Utility-Aware Rewards*), `8` paragraphs, `42` sentences total (`40` evaluated in public OOD-01 `mv134-r313/table-public.jsonl` + `mv141-r313/predictions.npz`; `2` sentences outside the OOD-01 evaluation window clearly marked as such).
- **Predictions & calibration:** LLM-consensus distilled `ModernBERT-large` 9-head predictions (`expert_count = 0`, provisional; not a gate verdict). Frozen role calibration `tau = 0.7302` (`0.7301686230853879`), `T = 1.7188` (`1.7187544612595582`, `G-04` cautious mode): `25/40` sentences (`62.5%`) above cutoff across `6` rhetorical roles, `15/40` (`37.5%`) displayed with quiet `below cutoff · slow-layer triage` indicator; all `8` binary discourse mark heads active at `p >= 0.50` (`hedged`, `cites source`, `quantified`, `evaluative`, `comparative`, `causal`, `signposting`, `own conclusion`).
- **Refresh path:** Refreshable from the `D-201`/`D-202` public-only HF checkpoint once trained.
- **Isolation & non-directive checks:** `0` private data hits across code and generated HTML/JSON; `0` violations against `analysis.signals.lint_non_directive_label` / `NON_DIRECTIVE_BANNED_TERMS`; `$0.00` USD, zero GPU leases.

## Headless Chromium Verification (`chromium-1194` via CDP)

Verified `/work/embed-write/output/showcase/index.html` served over local HTTP at both desktop (`1440x900`) and mobile (`390x844`) viewports:

| Check | Desktop (`1440x900`) | Mobile (`390x844`) |
| --- | --- | --- |
| Console errors / uncaught page errors | `0` / `0` | `0` / `0` |
| Initial horizontal overflow (`scrollWidth <= clientWidth`) | `false` (`1425 <= 1425`) | `false` (`390 <= 390`) |
| `Fold on scroll` at `y = 0` (unfolded / folded of `40` evaluated) | `2` unfolded / `38` folded | `3` unfolded / `37` folded |
| After scroll (`y = 1242` desktop / `y = 2326` mobile) | `8` unfolded (`2` top folded back, `8` newly unfolded) | `5` unfolded (`3` top folded back, `5` newly unfolded) |
| Horizontal overflow after scroll | `false` | `false` |
| `Expand all` mode (unfolded / overflow) | `40` / `false` | `40` / `false` |
| `Clean text` mode (unfolded / overflow) | `0` / `false` | `0` / `false` |
| Filter chip toggle & clear (badge / dimmed -> cleared) | `1` / `36 -> 0` | `1` / `36 -> 0` |
| Click-to-pin detail panel open & close | `true` / `true` | `true` / `true` |
| Light/dark theme toggle & `localStorage` persistence | `light -> dark` (persisted) | `light -> dark` (persisted) |

## Next Step (Orchestrator / Loop-Manager)

`/work/embed-write/output/showcase/` is built and verified. Link via `/work/reviewserver/bin/review link embed-write-demo /work/embed-write/output/showcase` after review/merge per `D-203`.
