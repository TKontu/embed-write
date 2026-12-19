# OOD-06 · D-118 The repetition cut-off, transferred and not refit: Step 1 freeze (R313)

> **Standing (D-023, D-034, D-069, D-081, D-116, D-118, D-123, I9):** LLM-built and provisional. No expert or operator judgment, not a `G-04` pass, unwired in product code. CPU only, `$0.00` USD, no model run. No private text is opened: only MV-117's stored scores and the class letter in its pair keys. `test_half` is untouched. This record holds no pair text and no document or section id.

- **Row and lane:** `OOD-06` Step 1 of `docs/todo-01-experiments.md`, lane `R313/A577` (2026-12-19), Claude Code (D-120), pinned base `08cbc4579cec8cdf749438680a9c787004dc3fd6`.
- **Module and tests:** `experiments/d118_ood06_cutoff_transfer.py` (commands `fit-cutoff`, `freeze`, `verify-freeze`, `apply`; caller: its command line; unwired by design, OOD-06 Step 2 is the only caller) and `tests/test_d118_ood06_cutoff_transfer.py` (synthetic fixtures only). Every existing `experiments/*.py` and test is byte-identical.
- **Record:** `experiments/preregistration/d118_ood06_cutoff_transfer.json`.
- **Private folder:** `/work/embed-write/output/public-ood/ood06-r313/`, the path the packet names. OOD-04's folder is `/work/embed-write/output/public-ood-rd04/`; both sit in `/work/embed-write/output/`. After Step 1 it holds `cutoffs.json` and `freeze.json`.

## 1. What is already known, and what follows from it

This row is **not blind** to public results. OOD-04's record and its D-023 audit (PR #1649, finding M1) show what some cut-offs do on the public labels: at cut-off `0` the zero-shot NLI arm has recap specificity `0.435` and topical-overlap specificity `0.404`, and a cut-off refit on the public labels gave the favourable verdict (recap `0.935`, topical `0.971`). The planner and any reader of the repository know this.

So the row is a rule-bound transfer. The cut-off of each arm comes out of MV-117's stored outputs by the rule in section 2, fixed in the packet before MV-117's scores were opened for this purpose, and nothing public enters its choice. In Step 1 no OOD-04 output file is parsed, by the module or by the lane: its score and label files are pinned by the SHA-256 of their raw bytes, and the tests run `fit-cutoff`, `freeze` and `verify-freeze` against OOD-04 files that cannot be parsed at all.

## 2. The cut-off rule

A pair is flagged as a repetition when its score `>=` the cut-off. For each arm, in this order:

1. **Named cut-off.** If MV-117's frozen record or its audited `results.json` names an operating cut-off for the arm, that value is taken unchanged and its place is recorded. Mechanically: a number stored under a key that matches "cut-off" or "threshold", on a path that also names the arm. Two different values, or a named value that is not a finite number, are refused.
2. **Youden's J.** Otherwise the cut-off that maximizes recall on paraphrase pairs plus specificity on all non-paraphrase pairs minus one, on MV-117's stored scores for the arm against MV-117's own labels, all pairs once, ties to the higher cut-off, stored to full precision. The candidates are the observed scores: between two neighbouring scores every cut-off flags the same pairs, and the highest of them is the upper score. J is compared exactly, as an integer.

**Labels** come from the class letter that MV-117's own code wrote into each pair key of `fast_scores.npz` (`A` planted repetition, label `1`; `B` intentional recap and `C` topical overlap, label `0`). MV-117's manifest, generation files and judge journals, which hold text, are not opened.

**Out-of-fold scores:** not applicable. The three arms are stored scores that nothing was fit to produce, and MV-117 stored no out-of-fold score and no fitted model.

**What MV-117's own code did, for the reader:** its `evaluate` stage set a separate best-balanced-accuracy cut-off inside each of five training folds for the scalar arms and stored none of them, so `results.json` is expected to name no cut-off for these arms. Its record names one threshold on a score that is also an arm: the `BGE-M3` cosine `0.85` used to mine candidate pairs and read by its volume verdict. That threshold is named for pair mining, not for the `bge_cosine` arm, so branch 1 does not take it.

## 3. The arms

| Arm | Role | Why it can be formed |
| --- | --- | --- |
| `deberta_nli_bidir_min` | **Primary.** The zero-shot NLI score (entailment minus contradiction logit, the lower of the two directions), the arm of OOD-04's ROC-AUC `0.989`. The summary verdict reads this arm only. | The same score is stored for each pair by both rows. |
| `bge_cosine` | Reported beside it | Stored by both rows. |
| `factcg_bidir_min` | Reported beside it | Stored by both rows. Near chance in both rows; its cut-off carries little. |

Left out, because they cannot be formed without a new fit or have nothing to transfer:

- `fast_rd_oof`, `two_layer_rd_oof`: MV-117 fitted these logistic models inside `evaluate` and stored neither a model, nor fold models, nor out-of-fold scores (`results.json` holds summaries only). `fast_rd_oof` also takes `mv84_role_cosine`, which OOD-04 does not have.
- `slow_rd02_qwen4`, `slow_rd02_qwen38`, `slow_rd02_2m`: their operating point in MV-117 is the judge's own label (for `slow_rd02_2m`: that label on planted pairs and a mean score `>= 0.5` on the others), fixed in frozen code and not fit on private labels. OOD-04 already applied it unchanged, so there is no cut-off to transfer. Forming these arms would also open MV-117's judge journals, which hold model replies about private text.

## 4. The bars and the verdict rule

**What OOD-04 froze, and what it did not (a premise of the packet corrected, D-125 item 1).** The packet asks for "OOD-04's own frozen bars for recall on paraphrases and for specificity on recap and on topical pairs, unchanged". OOD-04's Step 1 record (`docs/discovery/d118-ood04-redundancy-generalization-r313.md`, line 38; `RD02_MIN_RECAP_SPEC` and `RD02_MIN_TOPICAL_SPEC` in its module) froze `recap_specificity >= 0.80` and `topical_overlap_specificity >= 0.80`, both on point estimates. It froze **no bar for recall** on paraphrases: on that side its rule has a ranking bar only (`repetition_roc_auc >= 0.85` with a lower bound `>= 0.80`), which no cut-off enters.

| Bar | Value | Source |
| --- | ---: | --- |
| Recap specificity | `>= 0.80` | OOD-04, unchanged |
| Topical-overlap specificity | `>= 0.80` | OOD-04, unchanged |
| Recall on paraphrases | `>= 0.80` | **Set in this row by the lane**, at the level of OOD-04's two rate bars, in the commit made before `fit-cutoff` ran. Not OOD-04's. See residual 1. |

**Summary axis `ood06_cutoff_transfer_verdict`** reads the primary arm only, on all `40` public documents, point estimates at the frozen cut-off:

- `cutoff_transfers`: recall, recap specificity and topical-overlap specificity each clear their bar.
- `cutoff_transfers_in_part`: recall clears its bar and exactly one of the two specificities clears its bar.
- `cutoff_does_not_transfer`: otherwise. A cut-off that flags everything or nothing therefore never reads as a transfer, in whole or in part.

Fail-closed: a figure that is `None`, `NaN`, infinite, a `bool`, not a number or outside `[0, 1]` gives `cutoff_does_not_transfer`.

**The same reading for the strata.** For the `30` arXiv documents: the same three-way reading. For the `10` Gutenberg documents: recall and topical-overlap specificity only (`transfers_against_topical_overlap_recap_unmeasured` when both clear their bars, else `does_not_transfer_against_topical_overlap_recap_unmeasured`).

**Recap in prose is unmeasured, whatever the figures** (`2` documents, `12` pairs). The prose recap figure is printed, tagged `unmeasured`, and no reading takes it as an input of its own. The summary reads recap specificity over all `108` recap pairs, as OOD-04's bar did, and `12` of those are the prose pairs; what the summary would read on the `96` arXiv pairs alone is reported beside it under `not_a_rule`.

**Intervals:** whole-document bootstrap, `2,000` draws, `BOOT_SEED = 606100`, the 2.5th to 97.5th percentile of the draws that hold at least one pair of the class. The bars read point estimates, as OOD-04's did.

**Other arms** get the same readings, reported beside the primary arm. The summary never reads them.

## 5. Inputs and their sizes

| Input | Size | Read in Step 1 | Read in Step 2 |
| --- | --- | --- | --- |
| MV-117 `fast_scores.npz` | `523` pairs, `99,898` bytes | Parsed: pair keys and three score columns | Hashed |
| MV-117 `results.json` | `13,144` bytes | Parsed: searched for a named cut-off | Hashed |
| MV-117 record `experiments/preregistration/d112_rd02_redundancy_vs_recap_discovery.json` (tracked) | `a0e444b4…88c4` | Parsed: searched for a named cut-off | Hashed |
| OOD-04 `fast_scores.npz` | `828` pairs, `308,600` bytes | **Hashed only** | Parsed: scores |
| OOD-04 `pairs_manifest.json` | `719,917` bytes | **Hashed only** | Parsed: class, label, document, stratum |

Step 2 expects the population of OOD-04's results record (section 4) and refuses any other: `828` pairs from `40` documents, `480` planted, `108` recap, `240` topical; arXiv `360` / `96` / `180` from `30` documents; Gutenberg `120` / `12` / `60` from `10`. The bootstrap holds a `2,000` by `40` matrix. Nothing here scales with the corpus.

## 6. Premise checks (before any code)

| Premise | Outcome |
| --- | --- |
| Worktree at the pinned base and clean | `08cbc457…3fd6`, clean |
| Packet SHA-256 against the round ledger | `feef3029b1bd7a45f68cad04e9e34c2d8deec814256253e42d1f89b1ddf19618`, equal |
| MV-117's and OOD-04's output folders exist where their records say | `/work/embed-write/output/moves/mv117-r313/` (`15` files) and `/work/embed-write/output/public-ood-rd04/` (`16` files); listed and hashed with `sha256sum`, OOD-04's not parsed. All `15` MV-117 hashes equal its results record; the two OOD-04 files this row pins equal OOD-04's results record |
| MV-117 stored a zero-shot NLI score and a label for each pair | Yes: `deberta_nli_bidir_min` has `523` entries, one for each of `523` pair keys (member names and array headers read; no score value). The label is the class letter in the pair key |
| OOD-04's test module passes at the base under `cpu:2` | `tests.test_d118_ood04_redundancy_generalization`: `6` tests OK, lease `7ca3c22962` |
| "OOD-04's own frozen bars for recall on paraphrases" | **False.** OOD-04 froze no recall bar. See section 4 and residual 1 |

## 7. Order of work

Every run below is under a `gq` lease with claim `cpu:2` and `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2` (D-069, D-081). Times are UTC on 2026-12-19.

| Step | Commit or lease | When | Outcome |
| --- | --- | --- | --- |
| (i) Red: the test file alone | commit `4669075e88fd9e51797d006e8d030ff0809c6a60`, lease `311801957d` | 03:25 | exit `1`: `ImportError`, the module did not exist; `1` error, none of the `35` tests loaded |
| (ii) Module and record with the rule, the arms and the bars | commit `3f0dff399ea4a2f34a00ff6f34fde4484784e154`, committed 03:31:38; tests lease `c1c48bad70` | 03:31 | `35` tests OK, `0` failed, `0` skipped. The record had `"cutoffs": null` |
| (iii) `fit-cutoff` | lease `c680e9456b` | started 03:32:09 (`started_at_utc` in `cutoffs.json`) | exit `0`; `523` pairs read once: `318` planted, `60` recap, `145` topical; no OOD-04 file opened |
| (iv) `freeze` | lease `894358ece1` | 03:32:22 (`frozen_at_utc`) | exit `0`; `5` upstream files and `2` code files hashed; OOD-04's two files hashed only |
| `verify-freeze` | lease `0f74c67aea` | 03:32 | `ok = true`, `files = ["cutoffs.json", "freeze.json"]` |

The module is byte-identical from commit (ii) to the freeze (`b752b87b…c199`), so the rule that chose the cut-offs is the rule committed before they were fit. Between (i) and (ii) the test file changed in two ways, both in commit (ii): three checks that no pair key leaks matched the field name `mv117_at_cutoff` and now match pair keys only, and the fixture for the tie test was corrected to hold a real tie.

## 8. The frozen cut-offs

Branch 1 found no cut-off named for any arm in MV-117's `results.json` or its record, so every arm takes branch 2 (Youden's J). Each maximum is unique: no tie had to be broken.

| Arm | Frozen cut-off (flag when score `>=`) | Exact (hex) | Branch | Distinct scores among `523` |
| --- | ---: | --- | --- | ---: |
| `deberta_nli_bidir_min` (**primary**) | `5.5625` | `0x1.6400000000000p+2` | 2, Youden's J | `315` |
| `bge_cosine` | `0.8466656620643117` | `0x1.b17e29626cc09p-1` | 2, Youden's J | `523` |
| `factcg_bidir_min` | `1.197265625` | `0x1.3280000000000p+0` | 2, Youden's J | `343` |

**MV-117's own recall and specificity at these cut-offs** (basis: MV-117's `523` scored pairs from `24` private discovery documents, labels built by rule and by local LLMs, no expert judgment; in-sample, because the cut-off was chosen on these same pairs):

| Arm | Recall on paraphrases (`318`) | Recap specificity (`60`) | Topical-overlap specificity (`145`) | Specificity on all non-paraphrase pairs (`205`) | Youden's J |
| --- | ---: | ---: | ---: | ---: | ---: |
| `deberta_nli_bidir_min` | `0.9434` (`300`) | `0.9833` (`59`) | `0.9793` (`142`) | `0.9805` (`201`) | `0.9239` |
| `bge_cosine` | `0.9182` (`292`) | `0.7500` (`45`) | `0.8759` (`127`) | `0.8390` (`172`) | `0.7573` |
| `factcg_bidir_min` | `0.6950` (`221`) | `0.3500` (`21`) | `0.4069` (`59`) | `0.3902` (`80`) | `0.0852` |

For comparison, MV-117's results record gives for `deberta_nli_bidir_min`, with cut-offs set out of fold, recap specificity `0.9833` and topical-overlap specificity `0.9724`. The `bge_cosine` cut-off came out close to the `0.85` of pair mining; it was not taken from it. The `factcg_bidir_min` cut-off has J near zero: the score barely separates the classes in MV-117, and its public reading will carry little.

Nothing here says what these cut-offs do on the public documents. That is Step 2.

## 9. Pinned hashes (SHA-256 of raw bytes, through `os.path.realpath`)

- **Private folder `/work/embed-write/output/public-ood/ood06-r313/`** (`2` files):
  - `freeze.json` (`10,208` bytes): `2abd0e7334ebf0597fffad521acc2e672d6a5f95fcafbd3439bc00a72c63239b`
  - `cutoffs.json` (`3,047` bytes): `7963f35d0f0fab18b76b6843528d642695b97340ebc0945f5b01b04c8f9f8987`
- **Record** `experiments/preregistration/d118_ood06_cutoff_transfer.json`: `51de4f22719e78240db388f60491d72a6067ff7324cf3800727eba731f110d7c` (equal to `freeze.json` plus its hash)
- **Code the run imports** (`2` files; the module imports the standard library and numpy `2.5.5` only):
  - `experiments/d118_ood06_cutoff_transfer.py`: `b752b87b6ae7e9aacca96c6709d0ad454536a4c8701b1fb7c593b50a4eccc199`
  - `experiments/__init__.py`: `d4b1271070ed50649e17d0888e43afbe6a57942f252fbfc1ebd1ecf281f47892`
- **MV-117's inputs** (`/work/embed-write/output/moves/mv117-r313/` and its tracked record):
  - `fast_scores.npz`: `5431a5e2f533b67204c7f8d6879a52d1db28cbbd339ee096a2aeab9614436e79`
  - `results.json`: `8bd2b132fddfa5baf5dcb9922b06d390bebc5187aa1e652db0deff6731f008b3`
  - `experiments/preregistration/d112_rd02_redundancy_vs_recap_discovery.json`: `a0e444b4dabdf824ed558525d30d5cbf277e7e62e09bddced85af1acecbd88c4`
- **OOD-04's stored score and label files** (`/work/embed-write/output/public-ood-rd04/`; hashed, not parsed):
  - `fast_scores.npz`: `bea4585fcd40e1a0f7d4147f03992aa445b4e8a0e1a04bb6e04e9a123158a8ef`
  - `pairs_manifest.json`: `4bb081cee2dc739a74bc507229ea9b0bd4971f6b04e25f6dd3923a8142f5ed51`

The four hashes of files in the private folders equal the ones in the tracked results records of MV-117 (section 7) and OOD-04 (section 12); the hash of MV-117's tracked record equals the one in MV-117's Step 1 record. `verify-freeze` refuses on a changed code file, a changed upstream file, a changed cut-off, an extra or missing file in the private folder, and a changed record; the tests show each refusal.

**While Step 2 has not run (D-123 item 1):** nothing that changes the two code files or MV-117's tracked record may merge, or Step 2 runs from a worktree at this PR's audited head.

## 10. Step 2 commands (not run in this lane; only after the D-034 audit and merge)

Each command has one claim for its one `-c`. `cpu:2` was checked against `CLAIM_RE` in `/work/gpuqueue/gpuqueue/core.py` (it matches: name `cpu`, amount `2`), and a test compares that expression with the copy it uses. Thread caps equal the claim (D-081). Estimates: both stages read two small tables; the tests run the same code on synthetic tables in under a second for each call.

```sh
# OOD-06 Step 2. Run from a worktree at the audited head of the freeze PR (D-123 item 1).
# 1. Check the freeze: folder, code, inputs, cut-offs and record (raw-byte hashes; no OOD-04 file is parsed)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write OOD-06 verify-freeze (thread cap 2)" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d118_ood06_cutoff_transfer verify-freeze \
  --out /work/embed-write/output/public-ood/ood06-r313 \
  --record experiments/preregistration/d118_ood06_cutoff_transfer.json

# 2. Apply the frozen cut-offs to OOD-04's stored public scores (nothing is fit; writes results.json)
/work/gpuqueue/bin/gq run -c cpu:2 -e 3m -n "embed-write OOD-06 Step 2 apply (thread cap 2)" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d118_ood06_cutoff_transfer apply \
  --out /work/embed-write/output/public-ood/ood06-r313 \
  --record experiments/preregistration/d118_ood06_cutoff_transfer.json
```

Then: the results record `docs/discovery/d118-ood06-cutoff-transfer-results-r313.md`, and the D-023 clean-room audit. The results record says plainly that recap in prose stays unmeasured and names what a prose set with recap sections would need.

**Queue (D-102):** this lane queues only its own tests, `fit-cutoff`, the freeze and the gate. The job that follows is `apply` on CPU; the planner submits it after the D-034 audit and merge. **Model unload:** not applicable, no model is loaded.

## 11. Carried from the D-023 audit of OOD-04 for this family

| Point | Here |
| --- | --- |
| If a fitted logistic model is applied, pin the solver's module | Not applicable: no fitted model is applied. The two logistic arms are left out because MV-117 stored no model (section 3) |
| Embedding leased apart from pair mining | Not applicable: no model run, CPU row |
| Per-pair latency timings stored | Not applicable: no model run |
| An unload command that tells "not running" from "could not list" | Not applicable: no model is loaded |

## 12. Residuals

1. **The recall bar is the lane's, not OOD-04's.** The packet took a recall bar from OOD-04 that does not exist. The lane set `0.80`, the level of OOD-04's two rate bars, and committed it before `fit-cutoff` ran. If the planner wants another value or another form (for example the `0.85` of OOD-04's ranking bar), that is an amendment to make before the D-034 audit; the cut-offs do not depend on the bar, so only the constant, the record and the freeze change.
2. **The summary pools the `12` prose recap pairs** into recap specificity over `108` pairs, as OOD-04's own bar did. The packet says no verdict rule reads recap in prose. The lane kept OOD-04's bar unchanged and reports beside it what the summary would be on the `96` arXiv recap pairs alone (`not_a_rule`).
3. **Branch 1 is mechanical.** It finds a cut-off only where a key says "cut-off" or "threshold" on a path that names the arm. It does not judge whether MV-117's verdict rule used the value. The `BGE-M3` cosine `0.85` of pair mining is not taken for `bge_cosine` (section 2).
4. **The Youden cut-off is fit on all MV-117 pairs at once**, so MV-117's own recall and specificity at it (section 8) are in-sample figures and flatter the cut-off; MV-117's published specificities used cut-offs set out of fold.
5. **Every positive is an LLM paraphrase** in both rows, and every label is built by rule or by a local LLM. A cut-off that transfers here says nothing about repetitions a writer makes unintentionally.
6. `apply` has run on synthetic tables only. Its checks of OOD-04's real files (population, keys against the manifest, the freeze hash both files carry) are first met in Step 2 and refuse without a result if one fails.
7. `verify-freeze` reports whether numpy's version equals the frozen one and does not refuse on a difference; `apply` stores the same flag in `results.json`.
