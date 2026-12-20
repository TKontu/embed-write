# OOD-08 · Does asking a local model near the cut-off beat the fast repetition score alone: Step 1 freeze (D-164, D-034)

> **Status:** frozen before any model has answered. No model was asked and no public class was read beside a score or a stored judgment. LLM-built and provisional, public pairs and local models only, `$0.00` USD. No expert judgment, not a `G-04` pass, unwired in product code. `test_half` is untouched.

- **Row and lane:** OOD-08 of `docs/todo-01-experiments.md`, decided in D-164; lane `R313/A636`, base `a5c834c9`.
- **Module:** `experiments/d164_uncertain_band.py` with `freeze`, `verify-freeze`, `ready`, `read`, `repair`, `score`. Caller: its command line.
- **Run record:** `experiments/preregistration/d164_uncertain_band.json`, the freeze with its sha256. `read`, `repair` and `score` refuse until it stands byte for byte on `origin/main`.

## Question

RD-02's code asks a local model when the fast score is unsure, that is, when its probability lies between `0.25` and `0.75`. Is that better than the fast score alone? The answer decides which of the two is the candidate for G-04's slow step. No flag, gate or default changes on any reading.

## Mapping

The code takes a probability and the audited cut-off is a raw score. D-164 sets probability `0.5` at `5.5625`, with the slope of a logistic fit of "paraphrase" on the score over MV-117's `523` private pairs (`318` paraphrases; stored scores and classes only).

| Figure | Frozen value |
| --- | --- |
| slope | `0.8215712095010562` |
| band, raw score | `4.225291154359825` to `6.899708845640175` |
| convergence | largest gradient `4.1e-14` after `8` Newton steps |

The same fit with its own middle puts `5.5625` at probability `0.744`, as D-164 says. The fit is written in plain Python with exactly rounded sums, so it does not depend on a numerical library.

## Data

OOD-04's `828` stored public pairs. The section rule settles `108`, so `720` remain: `480` paraphrases by two Qwen models and `240` topical pairs, from `40` documents (`30` arXiv, `10` books). `55` of them, in `28` documents, lie in the band. Both counts were made from the score and the section types alone and agree with D-164.

## Arms and ends (D-164, unchanged)

- **F:** the fast score alone, flagged at `5.5625` or higher.
- **B:** the same outside the band, the model's verdict inside it. A band pair without an answer keeps F's.
- **How they run:** both go through the product's `classify_pair_two_layer`. F has no client. B has the stored answer as its client, so the product itself decides whether to use it.

The difference is B minus F in balanced accuracy on the `720` pairs. Balanced accuracy is the mean of two shares: paraphrases found, and topical pairs left alone.

| Order | End | Rule |
| --- | --- | --- |
| a | not measured | of the `55` band pairs fewer than `95 %` are answered, or fewer than `95 %` both times, or fewer than `90 %` keep their verdict the second time; after the one repair |
| b | the band harms | the upper end of the interval of the difference is under `0`, or B leaves alone less than `0.80` of the topical pairs, or more than `0.03` less than F |
| c | the band earns its place | the lower end of that interval is above `0` |
| d | no gain shown | otherwise |

- **In pairs:** (a) needs `53` answered, `53` answered twice and `50` kept.
- **"Both times"** is D-143's rule, which D-164 names. Without it a repeat share could rest on a few answers.
- **Intervals:** `2,000` draws of whole documents, all `40`, seed `606100`, 2.5th to 97.5th percentile. One set of draws serves both arms.
- A figure that is missing or not a finite number refuses; it gives no end.

## What D-164 left open, fixed here

| Point | Choice | Why |
| --- | --- | --- |
| Client and sampling | The product's `LLMClient` and its default sampling: one user message, temperature `0`, seed `0`, at most `256` tokens, no JSON schema | The product's path is what is tested |
| Wait for a reply | `600` s; the product waits `30` s | The first request may wait for the model to load |
| Section types, similarity | OOD-04's normalized types and its BGE-M3 cosine | The section rule that leaves `720` pairs reads the normalized types |
| Order | Band, band again, the rest, each in the stored order | What decides is complete first |
| Malformed reply | Final, counted as no answer | The product also asks once, but then raises an error and gives no verdict for any pair of the batch. Keeping F's answer is D-164's rule |
| No reply | Three attempts, then the run stops and writes no line for that request. A reply with HTTP 200 but no text in it, such as an error message, is a malformed reply | A silent gateway is not an answer of the model |
| Interrupted run | The same command goes on; a half-written last line is dropped | One line for each settled request, in the planned order |
| Repair | Once, only for Gemma, only if end (a) applies: all requests again into a new file. Only the new reading counts; the old file stays | D-140 item 3 |
| Too few answers | Also repaired once | D-164 puts the repair after both conditions. D-140 item 2 would end at once, because the same failure is likely; asking again costs minutes and can be chosen blind |
| Before a repair | `score` shows four counts of band pairs and writes nothing | Nothing about right or wrong is seen before the repair |
| Still not valid | The result holds those counts and "not measured", nothing else | D-140 item 6 |
| Answer used | The first pass; the second only checks it | |

**Only public text is sent.** Before any prompt is built, OOD-04's own guard checks licences, hashes and folders of the public pool. Then each pair is checked: its document is in the public manifest, and its sentences stand word for word in the named public sections. A paraphrase must be the accepted one in OOD-04's pinned journal. One pair that fails stops everything.

## Blindness

- No request was sent. The freeze reads the scores, section types and texts, not the classes: a test replaces every class and label with nonsense and gets the same freeze.
- The key of a stored pair tells who wrote its second text, and so its class. Step 1 uses it only to find the text.
- **One count is therefore left out:** how many band pairs Qwen will read. It would show how many band pairs Qwen wrote.
- Known from D-164 and OOD-06: F finds `459` of `480` and leaves `233` of `240` alone.

## What the design can detect

Computed before any answer, from the number of band pairs in each document. A right turn is a band pair where F is wrong and the model right. Turns of equal weight were laid on the `55` pairs at random, `400` times. The table gives the fewest right turns that put the lower end above `0` in at least `80 %` of these.

| Wrong turns | Right turns needed | Gain in balanced accuracy, if all are paraphrases to all topical |
| --- | --- | --- |
| `0` | `4` | `0.004` to `0.008` |
| `2` | `10` | `0.008` to `0.017` |
| `4` | `13` | `0.009` to `0.019` |
| `8` | `20` | `0.013` to `0.025` |

- F makes `28` errors in all, so B can gain at most `0.036`, and only if all of them lie in the band.
- With `8` wrong turns it takes `20` right ones, out of at most `28`. So only a model that is seldom wrong in the band can show a gain here.
- `8` more topical pairs flagged than F flags read "the band harms", whatever the interval says.
- In a real mix a topical turn weighs twice a paraphrase turn, so the figures are a guide and not a bound.

## Beside the reading, deciding nothing

- Paraphrases found and topical pairs left alone, for F and B apart.
- Band pairs the model turns, right and wrong, by class.
- All of this for arXiv and books apart, each drawn among its own documents.
- The model's verdict on all `720` pairs, by class.
- Qwen3.8 beside Gemma on the pairs both answered. Qwen does not read the `240` paraphrases it wrote. An unfinished Qwen reading is left out.
- Seconds a request, replies cut at `256` tokens, and the model names in the replies.

## Limits

- The paraphrases are models', the topical labels are assumed, and no person judged a pair.
- The prompt has no answer for a topical pair that is neither repetition nor recap (D-164).
- Repetition by real writers and recap outside recap sections stay unmeasured.
- The gateway switches off thinking for both models. The product's client does not ask for that itself.
- A reply slower than `30` s would fail in the product and counts here; the seconds are reported.
- Arm B has a fallback that the product lacks: a pair without an answer keeps F's. If the band earns its place, the product needs that fallback before it is the path measured here.
- RD-01 brings forward only pairs with a similarity of at least `0.9` by default: `345` of the `720` and `31` of the `55` band pairs. The rest are measured here but would not be asked about.
- The first passage is OOD-04's source sentence. In `274` of the `480` paraphrase pairs the product would send the two in the other order. Every section type reads `body`.
- If one request never gets a reply, the run cannot finish and the planner decides.

## Reuse and pins

Loading, draws and cells come from OOD-06's module; the journal's last-line rule, the merge check and the lease check follow OOD-07's; the public guard is OOD-04's. None was changed. OOD-04's own freeze is not used, because it refuses on `main`.

Pinned code, every repository file with a function that runs (a traced run shows none is missing):

- `analysis/redundancy_recap.py`
- `experiments/d112_rd02_redundancy_vs_recap_discovery.py`
- `experiments/d112_two_layer_slow_verifier.py`
- `experiments/d116_public_ood_eval.py`
- `experiments/d118_ood04_redundancy_generalization.py`
- `experiments/d118_ood06_cutoff_transfer.py`
- `experiments/d118_ood07_new_paraphraser.py`
- `experiments/d164_uncertain_band.py`
- `experiments/move_tagger_multi.py`
- `generation/llm_client.py`
- `generation/run_record.py`
- `service/network_guard.py`

Pinned inputs:

- `ood04/fast_scores.npz`: `bea4585fcd40e1a0f7d4147f03992aa445b4e8a0e1a04bb6e04e9a123158a8ef`
- `ood04/generated_qwen38_27b.jsonl`: `0bb9750ffb9c6ec9d591f72abb0615f92ae2ad48f2a7845fe8cafe86aa78c1fa`
- `ood04/generated_qwen4_35b.jsonl`: `aa1e5461fe02be01fe58b65c0f4b8745bce0852472bbe090240a62c9d7274796`
- `ood04/pairs_manifest.json`: `4bb081cee2dc739a74bc507229ea9b0bd4971f6b04e25f6dd3923a8142f5ed51`
- `mv117/fast_scores.npz`: `5431a5e2f533b67204c7f8d6879a52d1db28cbbd339ee096a2aeab9614436e79`
- `public/manifest.json`: `8ba3d8df5679f3a59114bfca875e1e2a3c04f0bc579879ce0fadec8d2378ca61`
- `public/sections.jsonl`: `9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc`

Freeze: `2dd50bc85311d22667c3a1ae349bcdb489d6868bd1b9eed454024ae7ce1dcfef`. If a pinned file changes on `main` before step 2, step 2 runs from a worktree at this PR's reviewed head (D-123).

## Step 2

After the independent review, the merge and MV-136's readings, from the root of a checkout that holds the merged freeze.

| Command | Claim | Lease | Basis |
| --- | --- | --- | --- |
| `verify-freeze`, `score` | `cpu:2` | 3 min | seconds of work |
| `read`, Gemma | `llm=c2.gemma-26b` | 25 min | load 364 s, at worst 462 s; `775` requests, about 9 min at 0.7 s |
| `read`, Qwen3.8 | `llm=c0.qwen3.8-27b-hq` | 35 min | load 168 s, at worst 222 s; `480` to `535` requests, at most 22 min at 2.4 s |
| `repair`, Gemma | `llm=c2.gemma-26b` | 25 min | as its first reading |

- **Where the seconds come from:** Qwen took `1,429` s for `588` verdicts in OOD-04. Gemma took `0.33` s for a paraphrase in OOD-07; a verdict with its reason is longer, and `0.7` s is an assumption.
- **Side by side:** the two readers are on two cards and may run at the same time.
- **Steps 7 and 8 run only if `score` says "repair needed"** (exit code `1`). Then Gemma stays loaded between them.
- **Unload** follows also when a reading fails (D-089).

```sh
# 1. ready
git fetch -q origin main && env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d164_uncertain_band ready
# 2. verify-freeze
/work/gpuqueue/bin/gq run -c cpu:2 -e 3m -n "embed-write OOD-08 step 2 verify-freeze" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.d164_uncertain_band verify-freeze
# 3. read gemma
/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 25m -n "embed-write OOD-08 step 2 read gemma" -- bash -c 'env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d164_uncertain_band read --model "$GQ_MODEL"'
# 4. read qwen
/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 35m -n "embed-write OOD-08 step 2 read qwen" -- bash -c 'env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d164_uncertain_band read --model "$GQ_MODEL"'
# 5. unload qwen
/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 1m -n "embed-write OOD-08 unload" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c0.qwen3.8-27b-hq
# 6. score
/work/gpuqueue/bin/gq run -c cpu:2 -e 3m -n "embed-write OOD-08 step 2 score" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.d164_uncertain_band score
# 7. repair gemma
/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 25m -n "embed-write OOD-08 step 2 repair gemma" -- bash -c 'env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d164_uncertain_band repair --model "$GQ_MODEL"'
# 8. score after the repair
/work/gpuqueue/bin/gq run -c cpu:2 -e 3m -n "embed-write OOD-08 step 2 score after the repair" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.d164_uncertain_band score
# 9. unload gemma
/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 1m -n "embed-write OOD-08 unload" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c2.gemma-26b
```

`--allow-step2-outputs` lets `verify-freeze` pass once step 2 has begun.

## Checks made in step 1

- **Tests first:** `3365803a` and the commit after it hold tests alone. The module did not exist, so the import failed and no test could run.
- **Nothing reached a model:** the test file blocks sockets and sets a dead gateway address and dead keys. In one test every refusal is switched off and the real client gets the live gateway's address; its three attempts all end at the blocked socket. The mutation runner blocks sockets a second time, proves it before each run, and recorded no attempt.
- **The whole path on invented data of full size:** from `read` to `score` over a fake gateway, against a reference written from D-164 with plain loops and exact fractions. All four ends occur.
- **Private text:** a planted private sentence, section or document, a licence that is not allowed and a paraphrase that was not accepted each refuse before any prompt is built.
- **Mutations:** `110` single changes to the module, each run in its own copy. `9` survived the first run. `7` of them showed a missing test, and the added tests catch them. `2` remain, and both are harmless: leaving out the bar on pairs answered once (a pair answered twice is also answered once, so the second bar implies it), and not catching a number overflow in the fit (it then stops with an error instead of a refusal). The two tests that compare the module with its record and this page were left out, because they fail at any change.
- **The freeze, on copies of the real files:** a second freeze is byte-identical. One changed byte refuses in each of the `7` pinned inputs, `freeze.json` and the run record, and so does a changed line in each of the `12` code files.
