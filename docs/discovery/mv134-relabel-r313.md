# MV-134 Step 1: the relabelling of roles and of `states_own_conclusion`, frozen before any reading

- **Status:** frozen, waiting for its D-034 review. No sentence of this row was sent to a reader and no label was made, `$0.00`. **But by a fault of this lane, invented test sentences did reach the live readers (section 10).**
- **What it is:** everything Step 2 needs to read, score and write the new label table without a further choice. LLM-built and provisional: no expert and no operator judged a sentence.
- **Step 2 cannot start yet.** `read` and `repair` refuse until this record stands on `origin/main` **and** a decision there holds this exact line:

```text
Scheme-Frozen: wording-M+states_own_conclusion
```

Only the decision that freezes the scheme may show this line alone on a line, also not in a fenced block or a comment. Elsewhere quote it as inline code. A decision that overturns the freeze must remove the line.

- **Row, rulings:** MV-134; D-159 (the plan), D-132, D-133, D-135, D-140, D-142, D-143, D-151, D-152, D-034. **Code:** `experiments/d159_relabel.py` (caller: its own command line; unwired by design, MV-135 reads the table). **Tests:** `tests/test_d159_relabel.py`. **Record:** `experiments/preregistration/d159_relabel.json`, sha256 `7eb5d402ecfe87c5762384932754fa9ca30c2d261e7016cb9d9675901b5a60b5`.
- **Two marks are open with the operator,** `epistemic_certainty` and `scope_or_limitation`. Nothing here reads, asks about or assumes either. The new table leaves out both stored columns (`boosted`, which is the stored name of the first, and `scope_or_limitation`).
- `test_half` was not opened. The guard compares document ids before any text is read: 29 locked documents checked, 0 among our 64.

## 1. The question

What do the two local readers say about the eight roles in wording M and about `states_own_conclusion` on the sentences MV-84 was trained on and on OOD-01's public evaluation sentences? The stored roles were read under three wordings, and the mark has been read on MV-127's sample only. The result is a label table for MV-135. It decides nothing about a wording (D-159 item 3).

## 2. The text

| Part | Sentences | Documents | Sections | Stretches | Use |
| --- | --- | --- | --- | --- | --- |
| `discovery` (private, MV-84's table) | 6,037 | 24 | 327 | 417 | training and evaluation in MV-135 |
| `public` (OOD-01) | 3,360 | 40 | 259 | 259 | evaluation only, never training |
| of these arXiv | 2,520 | 30 | 188 | 188 | |
| of these Gutenberg | 840 | 10 | 71 | 71 | |

- **Every stored sentence can be read as MV-127 and MV-128 read theirs:** the role request shows the whole section, the mark request one sentence before and one after. None is left out.
- **Stretches:** the 417 discovery stretches are exactly those of MV-64, MV-67, MV-73 and MV-78. So a request is cut where the stored reading cut it, and a changed role does not come from moved limits (moving them changes 8 to 13 % of the answers, D-152).
- **Long sections:** MV-127 drew no section whose role prompt could exceed 48,000 bytes. Here 60 first-pass role requests with 573 discovery sentences exceed that; the longest has 58,735 bytes. They are read, not dropped: MV-73 read role prompts of up to 58,270 bytes (14,444 tokens) with both readers without a cut answer, and the smaller of the two contexts is 32,768 tokens. No public request is that long. They are 9.5 % of the part, more than the 5 % that may stay unanswered. So if a reader could not answer them, the role would end as not measured.
- **Stored targets (MV-84's rule):** role 4,102 agreed, 1,838 split, 97 none. All stored targets, of the role and of all nine marks, follow the label rule below; `freeze` refuses otherwise. For OOD-01 the same rule gives 2,171, 1,151 and 38.

## 3. What is asked

- **Wording:** arm M of MV-127 and the mark of MV-128, imported. Their prompt hashes on the invented section equal the stored ones: `b4c8b92c12383026cc095bf5822fc80f2aefc9c9633b713063e11f48b2698a78` and `55d4eb7a580999f1bee017e830770c69811a6af9584204dafe17df75d4c51c44`.
- **Reader:** MV-127's, run as a private copy of its module: temperature 0, at most 10 sentences a request, three attempts, then halves, then single sentences. No earlier module is changed.
- **Order, the same for both readers:** `discovery-role`, `discovery-mark`, `public-role`, `public-mark`. In each stage the first pass follows the stored table; then the tenth of the requests that MV-127's seed (`127006`) draws is asked once more. Role and mark repeat the same sentences.
- **No rule check is read again.** Both readers passed it for M and for the mark (MV-127, MV-128).

| For each reader | First pass | Again | Requests | Sentences read twice |
| --- | --- | --- | --- | --- |
| `discovery-role`, `discovery-mark`, each | 767 | 77 | 844 | 590 |
| `public-role`, `public-mark`, each | 500 | 50 | 550 | 353 |
| **all four** | 2,534 | 254 | **2,788** | |

Both readers together: 5,576 requests, more if some do not parse; the most that repairs can add is the same number again.

## 4. The label rule

| Answers | Training target (`soft`) | Evaluation and reported shares |
| --- | --- | --- |
| both readers the same | that label | that label |
| the readers differ | split `0.5`/`0.5` | no label |
| one is unsure or missing | none | no label |

- It is MV-84's rule, by its own functions, so MV-135 changes the labels and not the recipe.
- **Letters:** in the new columns `A` is Gemma and `B` is Qwen. In the kept columns the letters stay as stored, and there they are mixed: `A` is Gemma in MV-64, MV-67 and OOD-01 but Qwen in MV-73 and MV-78. No target depends on the letter; nobody should read a reader's own share from the kept columns.

**The output**, two files:

- `table-discovery.jsonl`: every field of MV-84's table, with the new `role`, the seven kept marks copied by key, and `states_own_conclusion`. MV-84's recipe reads it as it is (tested).
- `table-public.jsonl`: the same form, marked as never for training in three ways: `"training": "never"`; `"counts": false` with no top-up, which the recipe drops; and no fold, which makes the recipe refuse the file (tested). OOD-01's stored marks have no `soft`; it is added by the rule, the answers are unchanged.
- `score` reads the written rows back and refuses if one kept mark differs from the stored table, by key and digest.

## 5. Bars on the reading, and its ends

For each reader, each part and each of the two labels apart, so that a steady label cannot hide an unsteady one:

| Bar | Least | Counted on |
| --- | --- | --- |
| Answered | 0.95 | all sentences of the part; "unsure" is no answer |
| Answered twice (D-143) | 0.95 | the sentences read twice |
| Same answer | 0.90 | the sentences answered twice |

| What happens | End for this label in this part |
| --- | --- |
| Both readers meet all three | **measured** |
| A reader is below one of the first two | **not measured**, at once: a second reading would fail in the same way (D-140 item 2) |
| Enough answers, but a reader repeats less than 90 % | that reader reads this label of this part once more, both passes, into new files; only these count |
| Still below any bar after that | **not measured**; there is no second repair |

- A label that is not measured has no column in that part's table and no figure. Without a role column the recipe refuses the discovery table. The other labels stand.
- While a repair is due, `score` writes only `needs-repair.json` with the answered and repeated shares. It shows nothing about agreement or change, for any label.
- No bar on agreement, and no result reopens a wording (D-159 item 3).

**My choices where the row is open:** the bars hold for each label apart; D-143's bar is added; a repair covers one label of one part; a reader may use only its own named card. Each is the stricter or the plainer reading.

## 6. Figures beside, deciding nothing

Private, public, arXiv and Gutenberg apart, never pooled with each other:

- **Agreement:** kappa over all roles, for each role against the rest, and for the mark, each with a 95 % interval (2,000 draws of whole documents inside each source, seed `134001`). Draws without a kappa are counted and left out of the interval.
- **Change:** how many agreed roles differ from the stored agreed role, from which to which; labels gained and lost, in all and for each role; agreed, split and none before against after.
- **The mark:** each reader's share of yes among its own answers, yes from one reader only, the agreed yes over the agreed roles.
- **Targets:** the share of sentences with one label, a split target or none, for role and mark.

## 7. Step 2

Conditions: the D-034 review is passed (the planner checks that), this record is merged, and the scheme line is on `origin/main` (`ready` checks the last two and exits 1 otherwise). Run from the worktree root. The two `read` commands run **at the same time**, one lease each, Gemma on `c2` and Qwen on `c0` (D-142). Run `ready` directly before every `read` and `repair`; those two do not fetch.

```bash
# ready
git fetch -q origin main && PYTHONPATH=. /work/embed-write/.venv/bin/python -m experiments.d159_relabel ready
# verify
/work/gpuqueue/bin/gq run -c cpu:1 -e 3m -n "embed-write MV-134 verify" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d159_relabel verify-freeze
# read_gemma
/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 43m -n "embed-write MV-134 read gemma" -- bash -c 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d159_relabel read --reader gemma --model "$GQ_MODEL"'
# read_qwen
/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 146m -n "embed-write MV-134 read qwen" -- bash -c 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d159_relabel read --reader qwen --model "$GQ_MODEL"'
# score
/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-134 score" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.d159_relabel score
# repair_gemma
/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 43m -n "embed-write MV-134 repair gemma" -- bash -c 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d159_relabel repair --reader gemma --model "$GQ_MODEL"'
# repair_qwen
/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 146m -n "embed-write MV-134 repair qwen" -- bash -c 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d159_relabel repair --reader qwen --model "$GQ_MODEL"'
# score_after_repair
/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-134 score" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.d159_relabel score
# unload_gemma
/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 1m -n "embed-write MV-134 gemma unload" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c2.gemma-26b
# unload_qwen
/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 1m -n "embed-write MV-134 qwen unload" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c0.qwen3.8-27b-hq
```

- **`repair` only if `score` says `"status": "repair"`** and names that reader; then the same `score` again. If both are named, both can run at once.
- **Estimates:** 26 minutes of model time for Gemma and 105 for Qwen, from the longer of the measured rounds of MV-127 (`0.75` and `3.03` seconds a role request) and from MV-128 (`0.35` and `1.47` a mark request). The leases ask for 30 % more and ten minutes for loading. Role prompts here are longer than in MV-127, by about 11 % in discovery and 3 % in public (34,238 and 31,654 bytes against 30,789); the margin should cover that. A repair of everything takes as long as the reading.
- **`score`** needs 177 MB at its peak and about 3 seconds at full size (dry run with invented answers).
- **If a command stops,** run the same one again. Answered requests are kept, a line cut by a kill is asked again, and `score` refuses until every request has its record.
- **No end by itself (limit):** if the gateway stays silent or names another model, `read` stops. If that happens twice, stop and report; do not edit the check. The planner then rules, and the label counts as not measured.
- **Unload:** the command of `AGENTS.md`, after the last stage of each reader, also if a run failed.
- **Private files** in `output/moves/mv134-r313/` (gitignored). Files of the freeze (sha256):

```text
573e7c183783a9ee7d9bad3e7bb527c924a523a1b00b6c024bba52f99dbf8aa3  discovery.jsonl
81f2d74e5b5c9d16e0c9815518b11faea723e1458a32e753e4a112f92d23d4e7  public.jsonl
694834a299b1b4eedc41cbfa4c8736a5f7c96b3b6bbe3aa77cbe464b83cc814c  wording.json
```

## 8. What this cannot show

1. That a label is right. Two models can agree and both be wrong; no person has looked at one.
2. Why a role changed. The stored roles were read under three older wordings, partly on the other card; a change mixes wording, card and chance. The repeat share says how much is chance within one reader.
3. How well private text in general is read: the discovery part is 24 documents.
4. That the mark is firm on papers. In MV-128 its kappa on arXiv alone was 0.552, and Gemma said yes on 35 % of the sentences against Qwen's 22 %, so many split targets are to be expected.
5. A conclusion whose source is named further away than one sentence can look like the author's own.

## 9. Evidence

| Check | Result | Lease |
| --- | --- | --- |
| Premise: `verify-freeze` of MV-127 at the base | ok, record `c1a63c29…` | `177ec36c08` |
| Premise: `verify-freeze` of MV-128 at the base | ok, record `dae06608…` | `c9ecca0630` |
| Premises: both tables, counts, documents, places | as the packet says | none, counts only |
| Tests before the code (commit `bb3dd045`) | 1 error at the import, as intended | id not kept |
| Dry run of Step 2 at full size by its own commands, invented answers, sockets blocked, scratch folder | refused before the merge, without the scheme line and for a plain model name, 0 requests; a reader killed in the middle of a line resumed; a good reading; a reader that does not repeat, repaired once, a second repair refused; too few answers for the mark | `bf29eb481e` |
| 104 deliberate faults in the module, one at a time | 103 caught; the one left changes nothing (below) | `b6cc52e903` (stopped, section 10), `b6818e23e7`, `05d4bb008e` |
| Freeze, second freeze, `verify-freeze` | byte-identical; ok | `e78a116821` |
| At the final head: tests, gates, privacy scan, full gate | in the pull request | there |

**The deliberate faults:** the first tests let eleven through; ten were gaps in the tests and are now caught by new tests. The eleventh takes MV-127's request list from arm P instead of arm M. It is harmless: MV-127 gives all its arms the same requests and repeats, and the task name is set here, so the list is the same.

## 10. A fault of this lane: tests reached the live readers

- **What happened (2026-12-20, about 06:19 to 06:27 UTC):** the module was tested with deliberate faults. Some faults switch off the refusals in front of the reader, and a few tests then went on with the real client instead of a fake one. They sent requests to `c2.gemma-26b` and, by the code path, to `c0.qwen3.8-27b-hq`, under a CPU lease only (`b6cc52e903`). The packet forbids any request and any loaded model in Step 1, and D-069 asks for a lease.
- **What was sent:** invented test sentences ("Made up line ... about a pump") in the frozen prompts. No sentence of this row, no private text, no stored label. So the freeze is still blind.
- **How many requests is not known.** One journal was left, with one answered Gemma request; the other tests had removed their folders. Its answer was not looked at, only its status and time.
- **Harm:** both 3090s were leased to another project (`168c058e1d`). Its models were displaced and 32 of its requests had to wait. Its loop manager reported it at 06:21; the run was stopped at 06:27:12, when the message was read, and no connection of ours was left at 06:27:39. This lane unloaded nothing, because it held no lease on the cards.
- **Closed:** every test that could reach a reader now runs with blocked sockets, a dead address and a dead key, and one test shows that a broken gate reaches nobody. The remaining faults were run that way, under a watchdog that stops the run at the first gateway connection; there was none.
