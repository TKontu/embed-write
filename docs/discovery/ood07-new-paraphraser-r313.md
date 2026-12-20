# OOD-07 · The repetition cut-off on paraphrases by another model family: Step 1 freeze (D-161, D-034)

> **Status:** frozen before any new paraphrase exists and before any pair is scored. LLM-built and provisional, public text and local models only, `$0.00` USD. No expert judgment, not a `G-04` pass, unwired in product code. `test_half` is untouched.

- **Row and lane:** OOD-07 of `docs/todo-01-experiments.md` with its reading rule of 2026-12-20, lane `R313/A627`, base `83a7e120`.
- **Module:** `experiments/d118_ood07_new_paraphraser.py` with `freeze`, `verify-freeze`, `generate`, `score`, `evaluate`. Caller: its command line.
- **Run record:** `experiments/preregistration/d118_ood07_new_paraphraser.json`, the freeze with its sha256. The three commands of step 2 refuse until it stands byte for byte on `origin/main`.

## Question

OOD-06 applied one cut-off, `5.5625` on the zero-shot NLI score, to `480` public paraphrases and caught `459`. The two Qwen models that wrote them also wrote the private paraphrases the cut-off was set on. Does the cut-off hold for a family it never saw?

The answer decides only whether `5.5625` stays the candidate for the fast layer of G-04. Repetition that writers produce themselves stays open.

## Reading rule (the row's, unchanged)

Read in this order, unrounded, on the accepted paraphrases of `c2.gemma-26b`:

| Reading | Rule |
| --- | --- |
| not decided: too few paraphrases | fewer than `200` of the `240` pass OOD-04's checks |
| the cut-off holds | recall at least `0.80`, and the lower end of the interval of the difference above `-0.10` |
| the cut-off does not hold | recall under `0.80`, or the upper end of that interval under `-0.10` |
| not decided | otherwise |

- **Recall:** the share of accepted paraphrases whose score is `5.5625` or higher. The score is the lower of the two directions of entailment minus contradiction, as in OOD-04 and OOD-06.
- **Difference:** that recall minus the stored Qwen recall on the same sentences. The `480` stored pairs are two paraphrases of each of the `240` sentences, so a sentence counts with the mean of its two stored hits.
- **Known when this was written:** the stored Qwen recall is `459` of `480` (`0.956`).

## Data

`240` planted sentences of OOD-04, six from each of `40` documents (`30` arXiv, `10` books), with their `480` stored Qwen paraphrases, all accepted. The freeze holds one sha256 over the sentences with their headings. No text or identifier is in this repository.

## What the row left open, fixed here

| Point | Choice |
| --- | --- |
| Prompt, checks, attempts, temperature | OOD-04's, by import. Up to three attempts, the second and third only after no reply or a reply without a usable JSON object. A paraphrase that fails a check is final |
| Reply budget | `2,048` tokens, as in MV-120, where none of `918` rewrites by these two models was cut. OOD-04 gave its Qwen models `8,192` and `16,384` |
| Sentences without a usable reply | Counted apart from the rejected ones; neither passes |
| Interrupted run | One line for each settled sentence, never asked again. A half-written last line is dropped and its sentence asked. If all three attempts at a sentence get no reply, the run stops without a line. The same command goes on from there |
| Two smoke questions | Before the first sentence of every run, as in OOD-04. They are invented and not counted |
| Intervals | OOD-06's: `2,000` draws of whole documents, seed `606100`, 2.5th to 97.5th percentile. One set of draws serves recall, stored recall and difference, for both families |
| arXiv and books apart | Each drawn among its own documents, as in OOD-06 |
| Number format | JSON at full 64-bit precision. Hits stay whole numbers until the last division |
| Seeds sent to the model | None, as in OOD-04 |
| `score` and `evaluate` | Run once; they refuse if their output exists |

**The second family.** `gq claims` lists three models outside Qwen and Gemma today: Granite, Ministral and Inkling. `c2.granite-4.1-30b` is taken, because it is the largest of the three by its name that runs on Gemma's card, and MV-120 has used it for rewriting. It stands beside and decides nothing. If its journal is missing or unfinished, `score` leaves it out and the reading is unaffected.

## The check on the scorer

`score` first scores all `828` stored pairs again, in their stored order and so in the batches of OOD-04, on the same card type and precision. `evaluate` refuses, and writes nothing, if either direction of any of the `480` Qwen pairs is more than `0.25` from its stored value.

- **Why all of them:** it costs seconds, and only the full order gives the same batches and so the same padding.
- **Why `0.25`:** it is eight steps of the number format at the usual size of these logits, and it cannot matter for the reading. Only `2` stored Qwen scores lie up to `0.25` under the cut-off and `2` up to `0.25` above it. A shift of that size would move the stored recall by at most `2` of `480`, or `0.4` points, against a margin of `10`.
- The largest gap on the `348` other pairs is reported and refuses nothing.
- **If it refuses** (added before step 2, finding 5): `scores.json` then exists, so `score` refuses a second run and `evaluate` refuses each time. Then there is no reading. The file stays, nothing is scored again, and the planner decides.

## Beside the reading, deciding nothing

- Recall, stored recall and difference for arXiv and for books.
- Counts of rejected paraphrases for each check.
- The distribution of the score, new against Qwen, on the same sentences.
- Word overlap of each paraphrase with its source for each family: shared words over all words of the two sentences.
- The stored recap and topical pairs, copied from OOD-06's results.
- The same figures for Granite, without a reading.

## Reuse and pins

Prompt, checks and scorer come from `experiments/d112_rd02_redundancy_vs_recap_discovery.py`, where OOD-04 takes them from. The client comes from `experiments/d112_two_layer_slow_verifier.py`; draws and intervals come from OOD-06's module. None was changed. OOD-04's loop over the sentences could not be imported, because it knows only the two Qwen models; it is written again in its form.

OOD-04's own freeze does not verify on `main`. Of its `15` code files one has changed since, `analysis/redundancy_recap.py` (PR #1634). Nothing here uses that file.

Pinned code, every repository file with a function that runs (a traced run shows none is missing):

- `experiments/d112_g07_zeroshot_nli_support_rescue.py`
- `experiments/d112_rd02_redundancy_vs_recap_discovery.py`
- `experiments/d112_two_layer_slow_verifier.py`
- `experiments/d116_public_ood_eval.py`
- `experiments/d118_ood04_redundancy_generalization.py`
- `experiments/d118_ood06_cutoff_transfer.py`
- `experiments/d118_ood07_new_paraphraser.py`
- `service/network_guard.py`

Pinned inputs:

- `nli/config.json`: `7f9d420b616691c5b575bab8839719aefbddc656d8e1316519414b097ce43e3d`
- `nli/model.safetensors`: `c03cd208bf920b4fbbb182a0535859a566e8acc3477d2b536bf87b769978524b`
- `nli/spm.model`: `c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd`
- `nli/tokenizer.json`: `7aa118770f066a74530d161c7d0b994d0629cc0ff3a0df213f184192773f960a`
- `nli/tokenizer_config.json`: `556a192d83e3edb45a09a6207095dd9295c3b2279062e5cc430feac4cb7a0817`
- `ood04/fast_scores.npz`: `bea4585fcd40e1a0f7d4147f03992aa445b4e8a0e1a04bb6e04e9a123158a8ef`
- `ood04/generated_qwen38_27b.jsonl`: `0bb9750ffb9c6ec9d591f72abb0615f92ae2ad48f2a7845fe8cafe86aa78c1fa`
- `ood04/generated_qwen4_35b.jsonl`: `aa1e5461fe02be01fe58b65c0f4b8745bce0852472bbe090240a62c9d7274796`
- `ood04/pairs_manifest.json`: `4bb081cee2dc739a74bc507229ea9b0bd4971f6b04e25f6dd3923a8142f5ed51`
- `ood04/score_fast_summary.json`: `6de5bd43199dbcf48362d96a09831679becf870aca19c437aa80e22c6e9a2f1c`
- `ood06/results.json`: `8044bebce0e3795b3cb85e6708c376f57a93729fda562c7f59629feef533d40d`

Freeze: `bd086ddaa13c3f0a213e7ae22c8d7ae509a3e5139edafc095a9ce7ce5e0ba785`. A change to any pinned file, to the rule or to a constant it takes from elsewhere makes `verify-freeze` refuse. If a pinned file changes on `main` before step 2, step 2 runs from a worktree at this PR's reviewed head (D-123).

## Limits

- The checks look at length and identity only. No one checks that a paraphrase keeps the meaning, so a miss can be a bad paraphrase.
- One prompt and one paraphrase from each new model for each sentence.
- The sentences and the stored Qwen figures are known, so only the new paraphrases are blind.
- With stored recall at `0.956`, a recall only just over `0.80` will not read "holds"; the difference decides there.
- Nothing is measured on recap or topical pairs by a new model. Those pairs hold no paraphrase.
- The client does not keep the model name that a reply carries. That Gemma answered rests on the lease and the requested id.
- Added before step 2 (finding 4): a paraphraser that nearly copies its source passes the checks and scores high. If Gemma's word overlap is clearly above Qwen's, "holds" says little about real rewording, and the results record must say so beside the reading.
- Added before step 2 (finding 6): if the gateway refuses the JSON schema, the client goes on without it. OOD-04's journal recorded that; this one does not, so a run without the schema would not show.

## Step 2

After the independent review and the merge, and after `git fetch origin main`, from the root of a checkout that holds the merged freeze. The `unload` command follows its `generate` also when that fails (D-089).

| Command | Claim | Lease | Basis |
| --- | --- | --- | --- |
| `verify-freeze` | `cpu:2` | 2 min | hashes 0.9 GB |
| `generate`, Gemma | `llm=c2.gemma-26b` | 20 min | load 350 s, at worst 462 s; `242` requests at 0.3 s (MV-120) |
| `generate`, Granite | `llm=c2.granite-4.1-30b` | 15 min | load 30 s; `242` requests at 1.2 s (MV-120) |
| `score` | `gpu.3090:5GB`, `cpu:2` | 5 min | OOD-04 scored `828` pairs with two models in 51 s; here at most `1,308` pairs with one |
| `evaluate` | `cpu:2` | 2 min | 0.2 s and 76 MB on invented data of full size |

- **Requests:** `242` for each family if every first attempt is usable, at most `726` in an uninterrupted run.
- **Memory of the scorer:** OOD-04 stored a peak of `896` MB, but for one pair at a time. The queue's samples of its card show at most `3.8` GB in the minute that lease ran, with the larger FactCG model included. So `5` GB is enough.
- **Why a 3090 and not a smaller card:** the stored scores were made on one, and the check compares with them. `score` refuses another card. The claim is a share, so others can use the rest.
- **A card with room (added before step 2, review of PR #1705, finding 1):** a share is booked against other leases only, and the queue does not look at the memory an idle model still holds. Before `score`, `gq status` must show a 3090 with at least 5 GB free. Directly after step 5 that is GPU 0, if the unload did not say "left loaded"; then the claim is `gpu.3090#0:5GB`, and nothing else in the command changes. A start that runs out of memory writes nothing; the same command is run again once a card is free.

```sh
# 1. verify-freeze
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write OOD-07 step 2 verify-freeze" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.d118_ood07_new_paraphraser verify-freeze
# 2. generate gemma
/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 20m -n "embed-write OOD-07 step 2 generate gemma" -- bash -c 'env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d118_ood07_new_paraphraser generate --model "$GQ_MODEL"'
# 3. unload gemma
/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 1m -n "embed-write OOD-07 unload" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c2.gemma-26b
# 4. generate granite
/work/gpuqueue/bin/gq run -c llm=c2.granite-4.1-30b -e 15m -n "embed-write OOD-07 step 2 generate granite" -- bash -c 'env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d118_ood07_new_paraphraser generate --model "$GQ_MODEL"'
# 5. unload granite
/work/gpuqueue/bin/gq run -c llm=c2.granite-4.1-30b -e 1m -n "embed-write OOD-07 unload" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c2.granite-4.1-30b
# 6. score
/work/gpuqueue/bin/gq run -c gpu.3090:5GB -c cpu:2 -e 5m -n "embed-write OOD-07 step 2 score" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write-train/venv/bin/python -m experiments.d118_ood07_new_paraphraser score
# 7. evaluate
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write OOD-07 step 2 evaluate" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.d118_ood07_new_paraphraser evaluate
```

`--allow-step2-outputs` lets `verify-freeze` pass once step 2 has begun.

## Checks made in step 1

- **Tests first:** `ff3a06a8` and `8beea04f` hold tests alone. The module did not exist, so the import failed and none of the `44` tests could run (counted as `1` error each time).
- **Nothing reached a model:** the test file blocks sockets and sets a dead gateway address and a dead key. In one test every refusal is switched off and the real client gets the live gateway's address; its three attempts all end at the blocked socket.
- **The whole path on invented data of full size:** OOD-04's client and scorer run over a fake gateway and a fake torch. Every reading occurs, and figures and intervals equal a reference written from the row with plain loops.
- **Mutations:** `84` single changes to the module, each run against the test file in its own copy; none of this lane's own list survives. The review of PR #1705 made `80` of its own and `9` survived; the tests for its findings 2 and 3 were added before step 2. Of the six changes in those two findings one still survives: documents without an accepted paraphrase left out of the draws. In this lane's first run `8` did: six showed a missing test, two a redundant line that is now gone. The two tests that compare the module with its record and this page were left out, because they fail at any change.
- **The freeze:** a second freeze is byte-identical, and it verifies under both interpreters of step 2. A changed byte in any pinned file refuses.
