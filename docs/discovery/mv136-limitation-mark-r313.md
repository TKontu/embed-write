# MV-136 Step 1: one candidate mark, `states_a_limitation`, frozen before any reading

- **Status:** frozen, reviewed and merged (PR #1706). Step 2 has run: [its record](mv136-limitation-mark-results-r313.md). In Step 1 no request reached a model, also not from a test; `$0.00`; no GPU.
- **Basis:** LLM-built and provisional. No expert and no operator judged a sentence.
- **Rulings:** D-162 decides; D-161, D-114, D-034, D-140, D-142, D-143. **Code:** `experiments/d162_limitation_mark.py` (caller: its own command line; unwired by design, MV-135 reads the label files if the mark is added). **Tests:** `tests/test_d162_limitation_mark.py`. **Record:** `experiments/preregistration/d162_limitation_mark.json`, sha256 `bdea88200d7543d22a7f9c19566102242c0ad1c05942695d9c5dae0fded3456e`.
- `test_half` was not opened. The guard compares document ids before any private text is read: 29 locked documents checked, 0 among our 104.

## 1. The question

Do two local readers agree on which sentences state a limitation, and does that find limitations on sentences whose role is something else? One wording, one reading, one score. It ends in "added" or "not added"; a mark that is not added is dropped for good.

## 2. The wording

Source: `flags_limitation` in `experiments/d114_atomic_scheme.py`, and field 2 of the Track 1 mark prompt in `docs/discovery/d117-carbon-rubric-advisory-r313.md`. The source text of D-114:

```json
{
  "definition": "Explicitly flags a methodological weakness, missing or corrupted data, unmeasured confounder, measurement error source, bias, or model/system failure or breakdown (\"key limitation\", \"lacked a control group\", \"missing records\", \"unresolved drift\", \"breaks down\", \"failed to converge\").",
  "test": "Does the sentence explicitly flag an internal defect, methodological shortcoming, data omission/corruption, error/bias source, or model/system failure or breakdown?",
  "no": "Do NOT mark yes for neutral scope definitions or cost exclusions where nothing is defective or broken (\"costs are reported in 2022 euros excluding VAT\" -> scope_bounded), deliberate data-cleaning steps (\"we removed duplicate headers\"), or normal empirical findings without a flaw/failure.",
  "threshold_calibration": "STRICT POSITIVE THRESHOLD: Mark yes ONLY when the sentence explicitly identifies a methodological weakness, missing/corrupted data, unmeasured confounder, instrument/measurement error, or model/system breakdown/invalidity. Neutral method descriptions, deliberate preprocessing filters, and defect-free scope definitions MUST be marked NO.",
  "contrastive_boundaries": [
    {
      "against": "scope_bounded",
      "rule": "STRICT SPLIT BOUNDARY: flags_limitation marks an actual SHORTCOMING, DEFECT, DATA GAP, OR BREAKDOWN; scope_bounded marks an APPLICABILITY DOMAIN OR EXCLUSION BOUNDARY where nothing need be flawed. Mark both yes only if both cues explicitly appear in the sentence."
    },
    {
      "against": "evaluative",
      "rule": "flags_limitation specifically marks a study, data, method, or model limitation/defect/breakdown; positive quality praise (\"robust and accurate\") is evaluative=yes, flags_limitation=no."
    }
  ],
  "near_misses": [
    {
      "text": "This heat-transfer correlation applies exclusively to smooth circular tubes above Re = 10,000.",
      "why_not": "Neutral domain-of-validity specification with no flaw or defect -> no (scope_bounded=yes)."
    },
    {
      "text": "We removed duplicate telemetry frames using packet sequence numbers before computing hourly means.",
      "why_not": "Routine preprocessing step rather than an unresolved weakness or failure -> no."
    }
  ],
  "examples": [
    "A key methodological limitation is the lack of blinded radiological adjudication across follow-up scans.",
    "The one-dimensional acoustic approximation breaks down above 3 kHz due to transverse duct modes.",
    "Outage logs from two regional dispatch centers were incomplete during the 2021 migration window."
  ]
}
```

Every difference, in the order it is applied (`EDITS` in the module; a test shows that there is no other):

| Field | Change | Reason |
| --- | --- | --- |
| `name` | `states_a_limitation` | The name D-162 gives the mark. |
| `parent_mv67` | taken out | Not a field of the present marks and in no prompt. |
| `singular_example` | taken out | Not a field of the present marks and in no prompt. |
| `no` | ` -> scope_bounded` taken out | The scheme has no mark scope_bounded; the case stays a plain no. |
| `no` | added: `HARD EXCLUSIONS (force "no"): Critiques of external prior literature/baselines used solely to motivate the paper ("Existing heuristics suffer from high variance"). Solved/prevented problems ("Gradient clipping prevents divergence"). Neutral domain error/loss/noise variables or failure-rate measurements ("We minimize L2 error", "Outage rates fell 12%").` | The three hard exclusions of the D-117 advisory, word for word (D-162). |
| `contrastive_boundaries.1.rule` | `flags_limitation` becomes `states_a_limitation`, twice | The new name, twice. |
| `contrastive_boundaries.0` | the whole rule is taken out | The whole rule sets the mark against scope_bounded, which the scheme does not have; its no cases stand in the no text. |
| `near_misses.0.why_not` | ` (scope_bounded=yes)` taken out | The scheme has no mark scope_bounded; the near miss stays a plain no. |

- Definition, test, threshold, the three examples and both near-miss sentences are D-114's, word for word.
- **The advisory's fourth exclusion is left out** ("Defect-free domain/parameter specifications or cost exclusions"). It is not one of the three the operator named. D-114's own text already says nearly the same in its no text ("neutral scope definitions or cost exclusions where nothing is defective or broken") and in its threshold; those words stay.

The final prompt, shown on the invented section of MV-127:

```text
You read sentences from documents. For each numbered sentence, answer one question.

Question: Does the sentence explicitly flag an internal defect, methodological shortcoming, data omission/corruption, error/bias source, or model/system failure or breakdown?
yes: Explicitly flags a methodological weakness, missing or corrupted data, unmeasured confounder, measurement error source, bias, or model/system failure or breakdown ("key limitation", "lacked a control group", "missing records", "unresolved drift", "breaks down", "failed to converge").
no: Do NOT mark yes for neutral scope definitions or cost exclusions where nothing is defective or broken ("costs are reported in 2022 euros excluding VAT"), deliberate data-cleaning steps ("we removed duplicate headers"), or normal empirical findings without a flaw/failure. HARD EXCLUSIONS (force "no"): Critiques of external prior literature/baselines used solely to motivate the paper ("Existing heuristics suffer from high variance"). Solved/prevented problems ("Gradient clipping prevents divergence"). Neutral domain error/loss/noise variables or failure-rate measurements ("We minimize L2 error", "Outage rates fell 12%").
unsure: you cannot tell.

Positive-Threshold Calibration & Strict Exclusion Rules:
- STRICT POSITIVE THRESHOLD: Mark yes ONLY when the sentence explicitly identifies a methodological weakness, missing/corrupted data, unmeasured confounder, instrument/measurement error, or model/system breakdown/invalidity. Neutral method descriptions, deliberate preprocessing filters, and defect-free scope definitions MUST be marked NO.
Contrastive boundary rules:
- vs evaluative: states_a_limitation specifically marks a study, data, method, or model limitation/defect/breakdown; positive quality praise ("robust and accurate") is evaluative=yes, states_a_limitation=no.
Examples of yes:
- A key methodological limitation is the lack of blinded radiological adjudication across follow-up scans.
- The one-dimensional acoustic approximation breaks down above 3 kHz due to transverse duct modes.
- Outage logs from two regional dispatch centers were incomplete during the 2021 migration window.
Near-miss examples of no:
- This heat-transfer correlation applies exclusively to smooth circular tubes above Re = 10,000. [Neutral domain-of-validity specification with no flaw or defect -> no.]
- We removed duplicate telemetry frames using packet sequence numbers before computing hourly means. [Routine preprocessing step rather than an unresolved weakness or failure -> no.]

Reply with one line per sentence, in the form "<number>: yes", "<number>: no" or "<number>: unsure", and nothing else.

1. Context before: (none)
   SENTENCE: The valve opened.
   Context after: It closed later.
2. Context before: The valve opened.
   SENTENCE: It closed later.
   Context after: (none)
```

The role is asked in wording M by MV-127's own prompt; its hash on the invented section equals the stored one (`b4c8b92c12383026cc095bf5822fc80f2aefc9c9633b713063e11f48b2698a78`). The mark's is `05f9eb203fb1fa631298626c48ca14b285b8d3cd1cc031a5bdf6beb94bd04024`.

**Rule check:** 20 invented sentences (8 yes: plain yes; 3 no: outside prior work; 3 no: problem already solved; 3 no: neutral error, loss or noise term; 3 no: scope, step or praise without a defect). None shares five words in a row with a prompt. Both readers read them first in Step 2. They decide nothing.

## 3. The text

| | Documents | Sentences | Sections | Requests of ten or fewer |
| --- | --- | --- | --- | --- |
| **sample** | 40 | 3,360 | 278 | 515 |
| of these arXiv | 30 | 2,520 | 206 | |
| of these books | 10 | 840 | 72 | |

- **The rule, fixed before the fetch** (commit `2b693b40`): OOD-01's eight strata, five documents each. arXiv: the last 100 papers of October 2026 of each of OOD-01's categories. Books: sixteen fixed titles a stratum, none of the thirty of OOD-01 and MV-127. In each stratum the candidates are put in the order of their ids, shuffled by seed `136001`, and the first five that pass are taken.
- **A document passes** with an open licence by OOD-01's check, a page that exists, for a book the expected title, and, after the sections below are left out, OOD-01's three sections and 100 clean sentences.
- **A section is left out whole** if one of its sentences was read before (compared without case and punctuation) or if its role prompt could exceed MV-127's 48,000 bytes: 2 in the chosen documents (sentence_read_before 2).
- **Stretches:** OOD-01's, 84 sentences a document, seed `136002`. Licences: CC BY 4.0 30, Public Domain (Project Gutenberg) 10.

Documents that failed and were replaced by the next in order:

| Stratum | Left out |
| --- | --- |
| `arxiv_cs` | no_open_licence 15, page_missing 1, too_little_text 13 |
| `arxiv_physics` | no_open_licence 11, page_missing 1, too_little_text 9 |
| `arxiv_eess` | no_open_licence 49, page_missing 2, too_little_text 16 |
| `arxiv_qbio` | no_open_licence 15, page_missing 5, too_little_text 8 |
| `arxiv_stat` | no_open_licence 10 |
| `arxiv_econ_soc` | no_open_licence 10, page_missing 1, too_little_text 3 |
| `gutenberg_essays_humanities` | none |
| `gutenberg_social_treatises` | none |

**Not read before.** Compared: 120 papers and books by id, 105,269 sentences by hash. Overlap: **0 documents, 0 sentences**, over all 13,071 sentences of the chosen documents and not only the sampled ones. `verify-freeze` computes it again.

| Public text on this machine | Compared |
| --- | --- |
| OOD-01 (`public-ood-eval`), MV-127 (`public-mv127`) | ids and every sentence |
| OOD-05 (`public-ood-topup`) | ids and every sentence |
| RD-04 (`public-ood-rd04`) | ids; its other texts are paraphrases of OOD-01's sentences |
| CSAbstruct, SciFact (`public/`) | every sentence; they have no arXiv id |
| OOD-02 and OOD-06 (`public-ood-tiebreaker`, `public-ood`) | no text of their own: OOD-01's sentences by id, and cut-offs |
| `public-src` | a program and a model card; no row reads it as text |
| the seven labelled private slices (MV-61 to MV-78) | every labelled sentence |

Before the fetch, every document id in the JSON, Markdown, HTML and CSV files under `output/` was one of the 120 of OOD-01 and MV-127. After the fetch, none of the 40 chosen ids occurred in the 4,808 text files under `output/` outside this row’s own two folders (lease `53140ce101`).

**The fetch** (ended 2026-12-20T07:47:37 UTC): 318 replies (308 pages, 10 addresses with no page) from `arxiv.org`, `export.arxiv.org` and `www.gutenberg.org` (where `gutenberg.org` leads), at least three seconds before each, client name `Mozilla/5.0 (compatible; text-fetch/1.0)`. **It ran in two parts.** The first (lease `61d211728c`) stopped on a guard of this module: the category q-fin.EC has no paper in that month (arXiv’s reply states a total of 0), and the guard took that for a broken reply. The guard was changed after the fetch had begun (commit `3f927d2c`): an empty category is allowed, and a reply that holds fewer papers than it states stops the fetch. The categories, the month, the order, the seed and the tests a document must pass did not change, and nobody looked at a text. The second part (lease `d99217e070`) went on from the stored replies. Every reply is stored, so the choice can be run again without the network: run with every connection blocked, it gave the same 40 documents, the same counts and the same bytes of the sections (lease `53140ce101`).

## 4. The rules

All from whole numbers, without rounding.

| A reading (one reader, one label) | Least | Counted on |
| --- | --- | --- |
| Answered | 0.95 | all sentences; "unsure" is no answer |
| Answered twice (D-143) | 0.95 | the sentences read twice |
| Same answer | 0.90 | the sentences answered twice |

- **One repair:** the score names every invalid reading at once; that reader reads all requests of that label again into new files, and only these count. While a repair is due the score shows no figure of agreement. Still invalid after that: "not measured", which is **not added**.
- **My reading where two texts differ:** D-140 gives too few answers no second reading, but D-162 item 4 names all three causes and gives an invalid reading one repair. The later, explicit text is followed. It cannot add the mark without a valid reading.

| Added only if all hold | Least | Counted on |
| --- | --- | --- |
| Kappa of the two readers | 0.60 | the sentences both answered with yes or no |
| Agreed yes beside the role | 0.35 | the sentences on which both say yes |
| the same sentences | 1 % | all 3,360 sentences, answered or not (so at least 34) |
| documents they stand in | 10 | |

- **"Beside the role":** both readers gave a role and neither gave `state_limitation_or_caveat`. **If a reader gave no role** (an "unsure" or an unreadable role is none), the sentence stays in the agreed yes but does not count as beside the role, since nobody can say that this reader did not see the role. `other` is a role. This can only make "added" harder.
- **Undefined or missing figures do not hold.** Impossible counts are refused.
- **Beside, deciding nothing:** each reader's share of yes; the whole-document interval of the kappa (2,000 draws inside arXiv and books, seed `136003`), in words if its lower end is under 0.50; arXiv and books apart; the agreed yes over the agreed roles; the share of agreed yes with another agreed role; how many lack a role; the rule check.

## 5. Step 2

Waits for the D-034 review, the merge and the end of MV-134's readings. `read` and `repair` refuse unless this record stands byte for byte on `origin/main` and `docs/decisions.md` there holds the line `Scheme-Frozen: wording-M+states_own_conclusion`. Run from the root of a checkout of `main`; the two `read` commands run at the same time, one lease each (D-142).

```bash
# ready
git fetch -q origin main && PYTHONPATH=. /work/embed-write/.venv/bin/python -m experiments.d162_limitation_mark ready
# verify
/work/gpuqueue/bin/gq run -c cpu:1 -e 3m -n "embed-write MV-136 verify-freeze" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d162_limitation_mark verify-freeze
# read_gemma
/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 24m -n "embed-write MV-136 read gemma" -- bash -c 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d162_limitation_mark read --reader gemma --model "$GQ_MODEL"'
# read_qwen
/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 65m -n "embed-write MV-136 read qwen" -- bash -c 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d162_limitation_mark read --reader qwen --model "$GQ_MODEL"'
# score
/work/gpuqueue/bin/gq run -c cpu:1 -e 4m -n "embed-write MV-136 score" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d162_limitation_mark score
# repair_gemma
/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 24m -n "embed-write MV-136 repair gemma" -- bash -c 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d162_limitation_mark repair --reader gemma --model "$GQ_MODEL"'
# repair_qwen
/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 65m -n "embed-write MV-136 repair qwen" -- bash -c 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d162_limitation_mark repair --reader qwen --model "$GQ_MODEL"'
# score_after_repair
/work/gpuqueue/bin/gq run -c cpu:1 -e 4m -n "embed-write MV-136 score" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d162_limitation_mark score
```

- **Requests a reader:** 20 for the check, 515 and 52 again for the mark, the same for the role: **1,154**, for both 2,308. Requests that do not parse are asked in parts and add some; a full repair adds at most 2,268.
- **Estimates:** 11 minutes of model time for Gemma, 43 for Qwen, from MV-127's and MV-128's journals (the longer mean: `0.75` and `3.03` seconds a role request, `0.35` and `1.47` a mark request). The leases ask for 30 % more and ten minutes to load. The prompts are 31,438 bytes (role) and 5,964 (mark) on average against 30,789 and 4,589 there.
- **`repair` only if `score` says `"status": "repair"`** and names that reader; then `score` again.
- **`score`:** 4.5 seconds and 149 MB at its peak, with invented answers at full size.
- **If a command stops,** run the same one again: answered requests are kept, and `score` refuses until all are there.

## 6. Step 3, only if the mark is added

`label` and `label-table` refuse unless the score says "added" and `docs/decisions.md` on `origin/main` holds `Mark-Added: states_a_limitation` as a whole line, which only a later decision can carry.

The row ends with exactly one of two whole lines in `docs/decisions.md`: `Mark-Added: states_a_limitation` or `Mark-Dropped: states_a_limitation`. This module reads the first only; MV-135 needs one of them, once. After `label-table`, `docs/discovery/mv136-limitation-mark-labels-r313.md` holds the sha256 of `label-discovery.jsonl` and `label-public.jsonl`, one line each as `sha256sum` writes it.

Only the decision that adds the mark may show this line alone on a line, also not in a fenced block. Run `ready` directly before every `read`, `repair` and `label`; those do not fetch. The Step 2 record gives the sha256 of `results.json`; compare it before `label`.

```bash
# ready_label
git fetch -q origin main && PYTHONPATH=. /work/embed-write/.venv/bin/python -m experiments.d162_limitation_mark ready --label
# label_gemma
/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 20m -n "embed-write MV-136 label gemma" -- bash -c 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d162_limitation_mark label --reader gemma --model "$GQ_MODEL"'
# label_qwen
/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 54m -n "embed-write MV-136 label qwen" -- bash -c 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d162_limitation_mark label --reader qwen --model "$GQ_MODEL"'
# label_table
/work/gpuqueue/bin/gq run -c cpu:1 -e 4m -n "embed-write MV-136 label-table" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d162_limitation_mark label-table
# label_repair_gemma
/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 20m -n "embed-write MV-136 label --repair gemma" -- bash -c 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d162_limitation_mark label --reader gemma --repair --model "$GQ_MODEL"'
# label_repair_qwen
/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 54m -n "embed-write MV-136 label --repair qwen" -- bash -c 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d162_limitation_mark label --reader qwen --repair --model "$GQ_MODEL"'
# label_table_after_repair
/work/gpuqueue/bin/gq run -c cpu:1 -e 4m -n "embed-write MV-136 label-table" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d162_limitation_mark label-table
```

- **What is read:** the mark on MV-84's 6,037 sentences and OOD-01's 3,360, in the sections, chunks and repeats of MV-134: our two files are byte for byte the ones MV-134 froze.
- **Requests a reader:** 844 and 550, together **1,394**; about 8 minutes for Gemma and 34 for Qwen.
- **Output:** `label-discovery.jsonl` and `label-public.jsonl`, keyed by `doc`, `section`, `sentence` as MV-134's tables. MV-84's rule: both the same gives the label, a difference `0.5`, unsure or missing none. `A` is Gemma, `B` is Qwen. Public rows carry `"training": "never"`, `"counts": false`, no top-up and no fold, as MV-134 marks them.
- **An end for each part (my choice, D-162 names none):** the three bars of section 4 and one repair (`label --repair`); a part that stays invalid gets no file. For the public part MV-135 then takes `not-measured` in the place of the digest; without the private part it refuses to fit, and the planner decides.
- `label-table`: 5.7 seconds, 149 MB.

**After the last stage of each reader, also if a run failed** (`AGENTS.md`, D-089):

```bash
# unload_gemma
/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 1m -n "embed-write MV-136 gemma unload" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c2.gemma-26b
# unload_qwen
/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 1m -n "embed-write MV-136 qwen unload" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c0.qwen3.8-27b-hq
```

**Private files** in `output/moves/mv136-r313/`, the text in `output/public-mv136/` (both gitignored). Files of the freeze (sha256):

```text
262af980936ab88caa83104ad8b722d81ef80ad9cc73853424183e00d3fd0189  sample.jsonl
b2327a3bbbead53bf7818c04807875aaf644812475a04650615388b8972a3f4e  check.jsonl
573e7c183783a9ee7d9bad3e7bb527c924a523a1b00b6c024bba52f99dbf8aa3  discovery.jsonl
81f2d74e5b5c9d16e0c9815518b11faea723e1458a32e753e4a112f92d23d4e7  public.jsonl
1c991c8ce8695a6ffbd3ca5fc5ce6ba124e2fab0d71f5495b892a525bf9764fb  wording.json
```

## 7. What this cannot show

1. That a yes is right. Two models can agree and both be wrong; no person looks at a sentence.
2. Whether the three exclusions help. Nothing is read without them.
3. How the mark does on reports like the operator's. The text is arXiv papers of one month and older books.
4. A clear answer near the bar. 40 documents give a wide interval; D-162 lets the figure alone decide.
5. Limits that need several sentences. They belong to MV-131.
6. "Read before" is known only for text that stands in a file here. The models themselves may have seen any public page in training.

## 8. Evidence

| Check | Result | Lease |
| --- | --- | --- |
| Premise: `verify-freeze` of MV-127 and MV-128 at the base | both ok | `631a58f487` |
| Premises: base, `flags_limitation`, the exclusions in field 2, no folder of this row | as the packet says | none |
| Tests before the code (commit `d09d0916`) | 1 error at the import, as intended | id not kept |
| 148 deliberate faults, one at a time | 142 caught in the complete run; two new tests catch two more; four remain, each harmless | `282bab9c3e`, `d0ddf412e5` |
| Steps 2 and 3 at full size, invented answers, sockets blocked, scratch folder | 1,154 and 1,394 requests a reader to an invented client; every command ended as meant | `35c89dc724` |
| Freeze, second freeze, `verify-freeze` | both freezes the same bytes; ok | `29a00b7873`, `53140ce101` |
| At the final head: tests, gates, full gate | in the pull request | there |

**The deliberate faults:** two earlier runs were stopped by hand (leases `dd809ef188`, `e13fb3bd73`), the first for its slow order, the second because code and tests had moved on; the gaps they showed were closed with tests before the complete run. The four that remain: (1) the jobs taken from MV-127’s arm P in place of M: MV-127 gives every arm the same list; (2) the documents of one scope counted by their place inside the scope: each scope is an unbroken block of equally long documents, so the count is the same, and the rule uses the scope “all”; (3) all repaired readings in place of those of the part in Step 3: the first table names every invalid reading of both parts at once, so a part without a repair is valid already; (4) no separate check of the list of inputs: the comparison of the whole record further down refuses the same difference.

**No request left a test:** sockets are blocked, the gateway address and the key are dead in every test, one test switches every refusal off and reaches nobody, and the fault runs blocked all sockets a second time and logged each attempt: none.
