# MV-123 · D-119 one-shot evaluation on the locked `test_half`: Step 1 freeze and runbook

> **Disclaimer (D-034, D-110, D-112, D-119):** strictly **LLM-built / provisional**. The reference is the agreement of two local language models; no expert or operator judged a label. Not a gate pass; decides nothing for MV-33, MV-43, MV-44 or MV-46. **Step 2 has not run and is the operator's alone** (D-119, D-121 item 2).

- **Row and lane:** MV-123 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A582` (2026-12-19), Claude Code CLI, Claude Opus 5.5. It is the reissue of `R313/A578`, which stopped before any code.
- **This is freeze version 3.** It replaces version 2 (`b640c6c8…`, head `98bf826c`) and version 1 (`18367293…`, head `b131671f`); no run used either. The D-034 re-audit of PR #1655 closed the first audit's findings and named four minor ones. They are repaired here, together with the change of design that follows.
- **The design changed (D-129, which amends D-126 item 2):** the verdicts now read every planned sentence. The sentences MV-42 did not read stand beside them, with the same three rules and a contrast.
- **Files:** `experiments/d119_mv123_test_half_one_shot_eval.py` (caller: its command line; unwired by design, MV-123 Step 2 is the only user), its test file, `experiments/preregistration/d119_mv123_test_half_one_shot_eval.json`, this note, and the private `output/moves/mv123-r313/freeze.json`, the only file in that folder.
- **The rulings this follows** are D-126 items 1, 3 and 4 and D-129, both on `main`; the wording of D-129 (`3d91d835`) was checked against this freeze. D-126 describes the reference as the scheme behind `59.9 %` of the training labels. Its item 3 keeps OOD-01's rules unchanged and names two mark readings, at `0.50` and at the bundle's thresholds. OOD-01's rule text says `0.50`, so the verdict is read there and the other figures stand beside it.
- **No pinned file changed on `main`** between the base and `3d91d835`, so nothing was merged into the branch.

## What Step 2 measures

OOD-01's protocol on `test_half`, with MV-122's serve bundle in the place of MV-84. The planner, the labelling, the agreement rule, the completeness mask, the relabel subset, the statistics and the verdict rules are called from `experiments/d116_public_ood_eval.py`, not copied.

1. **Sentences:** `84` for each of the `29` documents, in non-overlapping stretches (seed `123000`), at most `2,436`.
2. **Predictions:** one pass of the bundle, each sentence read in its whole section. Their SHA-256 is printed before any reference label exists.
3. **Reference:** `gemma-26b` and `qwen3.8-27b-hq` under the D-112 v3 prompts; a label counts where both agree.
4. **Reading:** agreement (kappa), error, the role cutoff, NLL and ECE, with intervals from `2,000` whole-document bootstrap draws (seed `123100`).

## Limits a reader must know

- **`test_half` is not an unread half.** MV-42 had two cloud models label `2,502` of its sentences (`1,501` and `1,001`), and MV-63 diagnosed those readings when the D-112 schemes were written. It was never used to train or calibrate MV-122. Checked on rows MV-40, MV-42 and MV-63 and in `experiments/candidate_test.py`: the figures hold.
- **The reference is not "the prompts that built the training labels".** MV-122's table pools labels read under D-112 v2 (`1,220` of `6,037` sentences, `20.2 %`), v3 (`3,616`, `59.9 %`) and v4 rolled up to v3 (`1,201`, `19.9 %`); source: `docs/discovery/d112-pooled-5x-large-rehearsal-r313.md`.
- **The readers are known by alias only.** No earlier row recorded a weight hash. Step 2 stores what the gateway reports about the served files.
- **The three populations differ.** MV-84's figures are cross-validated on 24 private discovery documents, as means of three seeds; OOD-01's are from 40 public documents and a 15-model mean; these are from one checkpoint on the private test_half. A difference between them is not a measured gain or loss.
- **The verdict values are OOD-01's own words** ("ood", "generalization"), kept because the rules are unchanged. `test_half` is the same private corpus, not another domain.

## Populations

| Population | Sentences | Use |
| --- | --- | --- |
| `primary` | every planned sentence | the floor and the three verdicts |
| `unread_by_mv42` | planned, not labelled by MV-42 | `unread_verdicts`: the same three rules, without the floor |
| `read_by_mv42` | planned, labelled by MV-42 | reported in full |
| `primary_without_mv33_documents` | `primary` without the documents that are also MV-33's (`3` by the row) | reported in full |
| `unread_by_mv42_without_mv33_documents` | the same for `unread_by_mv42` | reported in full |

**No summary reads `unread_verdicts`.** They carry the conditions on isolation and coverage, but no floor, so they can rest on few sentences; their number stands beside them.

### Do sentences MV-42 read score higher?

MV-42's readings gave no training label, but they shaped the label schemes. They could therefore flatter the agreement of the readers, and through it the model's.

- **Contrast:** read minus unread, for the model's role kappa and for the reader-to-reader role kappa. Both sides come from the same `2,000` whole-document draws (seeds `123170` and `123171`). A draw that leaves one side without a sentence is undefined; such draws are skipped and counted.
- **Caution `read_sentences_score_higher`:** true if the lower end of either contrast's `95 %` interval is above `0`; null if it is not true and an interval could not be computed. It changes no verdict. `results.json` holds it inside both verdict blocks, and **every text that quotes a verdict quotes it too**.
- **What it cannot show:** differences under about `0.06` cannot be seen, so `false` does not mean that there is none.
- **"Unread" is not clean either:** MV-42's readers were shown whole sections, so an unread sentence may have stood before them as context. `open` counts those.

### Size

`underpowered` is read below `1,000` sentences with an agreed role. At OOD-01's role agreement (`65.35 %` of complete sentences) that takes about `1,530` planned sentences. Two estimates, both from counts in tracked records and invented documents; no data was read:

| Estimate | Planned sentences | 95 % of the sets | Agreed roles | Unread by MV-42 |
| --- | ---: | ---: | ---: | ---: |
| This lane (`800` sets) | about 2,065 | 1,860 to 2,280 | about 1,350 | about 1,035 |
| The re-audit (`200` sets) | 2,091 | 1,912 to 2,265 | 1,366 | 977 |

So `primary` should pass the floor with room to spare. Under version 2, where the unread sentences carried the verdicts, the run would very likely have read `underpowered`. The shape of the invented documents is assumed, so the figures are rough. The re-audit expects a half-width of about `0.034` for the role kappa on `primary`.

## Verdict rules

Three conditions come first; if one fails, all three verdicts carry its name: `isolation_violated`, `reference_incomplete` (both readers on fewer than `0.95` of the planned sentences), `underpowered` (fewer than `1,000` of all planned sentences have an agreed role). The figures are written in every case. Then, unchanged from `VERDICT_RULES` (`experiments/d116_public_ood_eval.py`, lines 225 to 246; code in `evaluate_verdicts`, lines 2415 to 2462):

- **Reader agreement:** `ood_teachers_reliable` if the lower end of kappa is at least `0.50` and the `other` rate at most `0.15`; `ood_teachers_moderate` if kappa is at least `0.45`; else `ood_teachers_unreliable_on_ood`.
- **Roles:** `strong_ood_generalization` at kappa `>= 0.65` with lower end `>= 0.60`; `moderate_ood_generalization` at `>= 0.55` with `>= 0.50`; else `weak_ood_generalization`.
- **Marks:** how many of the `7` passing marks reach kappa `0.60` **at threshold `0.50`**: all, at least `5`, or fewer. The same figures at the bundle's own thresholds stand beside it. No threshold is tuned on `test_half`.

`None`, `NaN`, infinity, a boolean or text in place of a number gives the lowest branch. OOD-01's fourth verdict (STEM against prose) has no counterpart here.

Reported beside them and read by no verdict:

- **MV-90's error bars:** roles `0.30`, marks `0.10`.
- **The role cutoff** (published as `0.7166`, read from the bundle at run time; a null cutoff is refused): coverage and accepted error with document intervals. Expected is the nested `10.14 %` (`7.6` to `14.1 %` by fold), not `10 %`.
- **NLL and ECE** with and without the bundle's temperatures, which were fitted on other models.
- **`epistemic_certainty`**, apart and in no verdict, against two references: D-112 v3 `boosted` and D-112 v4 `epistemic_certainty`. Only `5` of its `53` agreed training positives were read under the newer definition.

| Head | MV-84 kappa | MV-84 error | OOD-01 kappa at 0.50 |
| --- | ---: | ---: | ---: |
| `role` | 0.7257 | 0.2145 | 0.7337 |
| `hedged` | 0.8725 | 0.0170 | 0.8699 |
| `cites_source` | 0.7647 | 0.0340 | 0.8951 |
| `quantified` | 0.9328 | 0.0183 | 0.8629 |
| `evaluative` | 0.7984 | 0.0600 | 0.7838 |
| `comparative_or_contrastive` | 0.7891 | 0.0163 | 0.8078 |
| `causal_or_explanatory` | 0.8344 | 0.0502 | 0.7756 |
| `signposting_or_metadiscourse` | 0.7788 | 0.0200 | 0.8461 |
| `epistemic_certainty` | 0.4589 | 0.0086 | 0.2181 |

MV-84's and OOD-01's `epistemic_certainty` row is their `boosted` head. OOD-01's record gives no error rates for marks.

## Where this differs from OOD-01

- **`label` runs unchanged in a private instance of the module.** Two things are replaced there: its check of OOD-01's own freeze, by this freeze, lock and marker; and its request function, by one that calls it and asks a control question after a failure. It also asks `scope_or_limitation`, which nothing here reads.
- **Prompt length:** OOD-01's `45,000` bytes described its public pool. Private prompts reached `50,571` bytes in MV-67, so the bound is `90,000` (about `20,000` tokens; the smaller reader takes `32,768`).
- **OOD-01's second bound is dropped:** `20,000` bytes for a mark prompt. It described the public pool, where it left nothing out. Here it would remove sections for a prompt that holds `10` sentences with their neighbours, not the section. Effect: a longer mark prompt is sent, and if the reader cannot take it that chunk fails by the attempts rule. `open` stores the longest prompt of each kind.
- **Sections left out before the plan is drawn, and counted:**
  - those over the `90,000` bytes;
  - those the bundle refuses for length (a paragraph over `2,048` tokens);
  - those the tokenizer refuses for another reason, counted apart;
  - those with a unit equal to a training unit of MV-122, so that `predict` never meets one;
  - those the store lacks or gives with another number of sentences.
- **Sections left out by `predict`, and counted:** those for which the bundle gives a probability that is not finite. Their planned sentences leave every reading.
- **Failed chunks:** up to `3` counted attempts for each chunk, where OOD-01 made one retry. See "Labelling: passes and failed chunks".
- **Short documents stay in** with what they have and are counted; OOD-01 admitted only documents of `100` sentences or more.
- **Cards:** a reader may run on either 3090; alias, lease and served file are stored.

## The text, and how Step 2 finds it

MV-40's frozen test order names the documents and sections. Their text comes from the store of the tracked record `experiments/preregistration/moves_zones_2.json` (`frame.jsonl`, `membership.jsonl`, the converted sources), through the functions MV-40 and MV-42 used. The converted sources are a folder whose file names are document names, so Step 1 did not walk it: its manifest digest stands in the tracked record and is checked in Step 2 before the marker.

The packet says MV-42's sentences are identified from its stored sets. MV-42 stored counts and job numbers, no sentence ids. Step 2 rebuilds the sets with MV-42's own function (`candidate_test.sets_of`) from MV-40's pinned order, and checks that MV-42's freeze names that same order.

## The lock and the one shot

Every Step 2 stage refuses unless all of this holds:

- `experiments/preregistration/d119_mv123_operator_authorization.json` is committed at `HEAD` **and** stands at `origin/main` with the same bytes.
- It names this freeze's hash and a decision.
- That decision stands once in `docs/decisions.md` **at `origin/main`**, its heading holds the words `operator ruling via`, and the sentence below is a bullet of its own in it, at the left margin.
- The sentence does not stand in a code fence, an HTML comment or a block quote. In doubt it counts as inside: close every fence with the same signs, in the same column.

D-126, or any decision that only mentions MV-123, does not open it. Neither does a flag, an environment variable (`GIT_*` is cleared) or another clone. This lane did not create the file.

**What the planner writes once the operator has said yes.** The authorization file:

```json
{"row": "MV-123", "authorizes": "step2", "freeze_sha256": "59f99a4abb9af0cbe31a8c9e6af4c898e9a598f819cacde6f623dd42f05dfa6b", "decision": "D-nnn"}
```

The decision in `docs/decisions.md`, with the first bullet exactly as it stands here, and not inside a code block:

```text
## D-nnn — MV-123 Step 2 may run (YYYY-MM-DD, operator ruling via loop-manager)

- MV-123 Step 2 is authorized for freeze 59f99a4abb9af0cbe31a8c9e6af4c898e9a598f819cacde6f623dd42f05dfa6b.
- **Operator's words:** "..."
```

Merge both to `main`, then run `git fetch origin` in the checkout that will run Step 2: the lock reads the local `origin/main`.

**Withdrawing the authorization means deleting the authorization file on `origin/main`**, then `git fetch origin` in that checkout. A later decision that only says so in words does not close the lock.

**One shot**

- **Before the marker**, `open` makes every check that does not need the text: freeze, bundle and cutoff, free disk space, gateway key and both readers offered, the training venv loading the bundle and scoring an invented sentence, the training-unit digest in both interpreters, the number of documents, the overlap with training documents, the MV-42 pin and sets, and the bytes of the text store.
- **`preflight`** makes the same checks, writes nothing and can be run any number of times. Before the operator's word it checks what needs none, says what waits and ends with status 1.
- **Then** `open` writes `opened.json` and reads the text once. The reader itself checks the lock, the folder and the marker, and reads only in the process that wrote it. Only the output folder named in the freeze is accepted.
- **If `open` fails after the marker**, the shot is spent and nothing can be finished.
- **If a later stage fails**, it can be finished from the files in `run/`, without the corpus.
- **Same checkout throughout:** the marker holds the git tree, so no commit may be made between `open` and `evaluate`.

**What can still refuse after the marker, and why not earlier**

| Stage | Refusal | Why it cannot come earlier |
| --- | --- | --- |
| `open` | the store cannot be parsed or lacks a sentence's text | finding out means reading `test_half`; the bytes are pinned, and MV-40 read every section of this order through the same function |
| `open` | no section is left | depends on the text; there is then nothing to evaluate. The same tokenizer has just read every training section |
| `open` | machine, process or disk fails | free space is checked; the rest cannot be |
| `predict` | no section has finite probabilities | depends on the text; an invented sentence is scored before |
| `predict` | a unit equals a training unit | cannot happen, since `open` leaves such sections out; kept as the assertion the row asks for |
| `label`, `evaluate` | the gateway is away, so labelling is unfinished | can happen at any time; **nothing is lost**, run the stage again |
| all later stages | the authorization, the tree, a pinned file or a stored file has changed | happens afterwards; **nothing is lost** once it is undone |

**Counted, not refused:** more than `10 %` of the sections left out, for any reason, or a document that keeps no section. Both depend on the text, so neither can be known before the marker. They stand in `results.json` under `cautions`, and no verdict reads them.

# DO NOT RUN THIS BLOCK WITHOUT THE OPERATOR'S AUTHORIZATION FILE AT `HEAD` AND AT `origin/main`

Run from the root of a checkout that holds the authorization, one command at a time, each after the one before has ended well. If a file pinned below has changed on `main`, D-123 item 1 applies: use a worktree at this freeze's audited head and commit only the authorization there, with the same bytes as on `main`. The decision is read at `origin/main`.

```sh
# 1. verify_freeze
/work/gpuqueue/bin/gq run -c cpu:2 -e 3m -n "embed-write MV-123 Step 2 verify-freeze" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d119_mv123_test_half_one_shot_eval verify-freeze
# 2. preflight
/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-123 Step 2 preflight" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d119_mv123_test_half_one_shot_eval preflight
# 3. open
/work/gpuqueue/bin/gq run -c cpu:2 -e 15m -n "embed-write MV-123 Step 2 open" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d119_mv123_test_half_one_shot_eval open
# 4. predict
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:4 -e 10m -n "embed-write MV-123 Step 2 predict" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO /work/embed-write-train/venv/bin/python -m experiments.d119_mv123_test_half_one_shot_eval predict
# 5. label_A
/work/gpuqueue/bin/gq run -c llm=gemma-26b -c cpu:2 -e 50m -n "embed-write MV-123 Step 2 label A" -- bash -c 'rc=0; env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d119_mv123_test_half_one_shot_eval label --reader A --model "$GQ_MODEL" || rc=1; env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d119_mv123_test_half_one_shot_eval label --relabel --reader A --model "$GQ_MODEL" || rc=1; env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d119_mv123_test_half_one_shot_eval label-certainty --reader A --model "$GQ_MODEL" || rc=1; n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02][.])?gemma-26b( |$)"); if [ "$n" = 1 ]; then . /work/gpuqueue/.env; printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$GQ_MODEL" || echo "unload failed"; else echo "left loaded: $n leases name the model"; fi; exit $rc'
# 6. label_B
/work/gpuqueue/bin/gq run -c llm=qwen3.8-27b-hq -c cpu:2 -e 2h -n "embed-write MV-123 Step 2 label B" -- bash -c 'rc=0; env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d119_mv123_test_half_one_shot_eval label --reader B --model "$GQ_MODEL" || rc=1; env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d119_mv123_test_half_one_shot_eval label --relabel --reader B --model "$GQ_MODEL" || rc=1; env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d119_mv123_test_half_one_shot_eval label-certainty --reader B --model "$GQ_MODEL" || rc=1; n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02][.])?qwen3[.]8-27b-hq( |$)"); if [ "$n" = 1 ]; then . /work/gpuqueue/.env; printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$GQ_MODEL" || echo "unload failed"; else echo "left loaded: $n leases name the model"; fi; exit $rc'
# 7. evaluate
/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-123 Step 2 evaluate" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d119_mv123_test_half_one_shot_eval evaluate
```

### Labelling: passes and failed chunks

- **A command is one pass.** It asks every chunk that has no full answer and fewer than `3` counted failures. Run a reader's command again until `open_chunks` is `0` in all three of its stages. A stage with nothing left to ask says it is complete and is skipped, so a repeated command can end with status 1.
- **A failure** is an HTTP error, a timeout, a reply without a full answer, or any exception of the request or the parser. After the third counted one, the chunk is recorded as failed with its reason and stays out. `evaluate` then runs, and its verdicts follow the `0.95` coverage rule.
- **An outage uses up nothing, also one that ends inside a pass.** A request that brings no text is followed at once by an invented control question, and the failure counts only if that is answered. `failures_not_counted` in the output says how many were not. If a pass answers nothing at all, stop it and find out why; nothing is lost.
- **Two limits of that rule:** if the outage ends between a chunk's last failed request and the control question, that one chunk loses one of its three attempts. And a chunk that takes the gateway down with it, so that the control question fails as well, is never counted: it stays open, and `evaluate` waits until someone has looked at it.
- **Timeouts are slow:** one chunk that always times out can take `45` minutes a pass, and twice that if the control question hangs as well. Revise the lease.
- **Estimates** scale OOD-01's times (`43m` and `2h13m` for `3,360` sentences) to at most `2,436`, with the second certainty reading and a model load added.
- **Bounds:** one section at a time in `predict`, at most `10` sentences a request in labelling, one document's text at a time in `open`; the planned sections of `29` documents are held in memory.
- **The model is unloaded** at the end of each reader's command (D-089), also after a failure, unless another lease names it.
- **Then:** the results record, and the D-023 clean-room audit.

## Step 1 evidence, version 3

The checks at the final head, with their leases, stand in the PR and in `A582-3.json`.

| Step | `gq` lease | Outcome |
| --- | --- | --- |
| Version 1: failing tests first, commit `b35d0df6` | see the PR | `1` load error: the module did not exist |
| Version 1: tests | `b2ff524752`, then `6e8f91a66c` | `1` failure in `33`; then `33` passed, `0` skipped |
| Version 2: failing tests first, commit `f5275fad` | `980335416b` | `51` run, `29` of them failing |
| Version 2: `probe-bundle`, `open` and `predict` in the training venv, on the CPU | `c9c3592646` | a tiny random network on invented text; the real weights were not loaded |
| Version 2: estimate of the population sizes | `6f4200a010` | `800` sets of invented documents |
| Version 3: failing tests first, commit `fff51f5b` | `9e4ce71aed` | `66` run, `21` tests failing, some only because a name or a message changed |
| Version 3: tests with the code, before the freeze | `92b3b5b908` | `1` failed in `66`: the record test, which needs this freeze |
| `freeze` and `verify-freeze`, version 3 | `3e3577a3af` | `ok = true`, `files = ["freeze.json"]` |

**Blindness:** `freeze` and `verify-freeze` hash files as raw bytes and parse none of them. `0` LLM calls, `0` GPU runs, `$0.00`. `frame.jsonl` and `membership.jsonl` cover the whole corpus, `test_half` included; they were hashed as raw bytes and not read. The first use of the real text store, the real weights and the gateway is in Step 2.

## Pinned hashes (SHA-256)

- `freeze.json` (private): `59f99a4abb9af0cbe31a8c9e6af4c898e9a598f819cacde6f623dd42f05dfa6b`
- `experiments/preregistration/d119_mv123_test_half_one_shot_eval.json`: `23ffdd334cc7716c3ff579f29df53e232dd6176411a1c50e28b7e2fe854f3177`
- `bundle_sha256` (the manifest's own digest): `7a13a7f93dd7f521a163e0b1df681467817397575d4bb382607f842e3a81c93f`

| Upstream file | SHA-256 |
| --- | --- |
| `mv122_bundle/bundle_manifest.json` | `d9ea2b21b7c9f8baddb74f6fe9187b196536f29405bb7fbb6b62b7afc2a56dc8` |
| `mv122_bundle/calibration.json` | `b78976d6084585558837301b5eddb620ad590ee756802cba53a5bb190eb5f164` |
| `mv122_bundle/config.json` | `55dca68059e98f0debf8eb63ab355c451c65b1f5d90fdca4754113fdaadd2cca` |
| `mv122_bundle/model.safetensors` | `7f9705491e03e2b442f0ae899c4fda7906b2a601aee5218ada525c3feb1a7a03` |
| `mv122_bundle/special_tokens_map.json` | `ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049` |
| `mv122_bundle/tokenizer.json` | `9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1` |
| `mv122_bundle/tokenizer_config.json` | `3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2` |
| `mv122/results.json` | `6071118ee28747724ffd9f1bfa1b636158086fd353589f4fb6d435942c4462c1` |
| `mv122/checkpoint/train_summary.json` | `c81ffcfe641ec3cd7cd02e79133db90f098877cebe7f614dc02b7f026c441c73` |
| `mv122/inputs/table.jsonl` | `56935b75a645570ce91076eab217b0ed2800d95a59f1d57d10d230008d7667bb` |
| `mv84/sections_compat.jsonl` | `276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1` |
| `mv84/table_compat.jsonl` | `cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566` |
| `mv40/freeze.json` | `dcb842787fd07815689e31095e7984c8f64a74a64ef4621620661181f7bc2588` |
| `mv42/freeze.json` | `2648cf1ca7919e86d5b9011dbf86cfff70d62f6b75c227604262a59ed580dc92` |
| `mv33/freeze.json` | `a6baae5f0973c22e0b95c72c83221c1b58390742d4a271b08ed08107cea32e7b` |
| `corpus/epistemic-corpus-v3/frame.jsonl` | `cf6037973a91f4adf1f5ab1fbc6da49c93dc721cd9971fa1d5c9a60a84c9a9ab` |
| `corpus/moves/paragraphs-r313-v2/membership.jsonl` | `defcdbd94530f4bf121ae66277e4d2784cab92701143e16f51260c9de13b4b01` |
| `tracked/experiments/preregistration/moves_zones_2.json` | `dd7d5c1abbe716a2e8b579cff1b65e40718beed798b7c1dc974e7d11da239767` |

Every repository module the run loads is pinned, `78` in all; a test compares the list with a fresh process.

| Code file | SHA-256 |
| --- | --- |
| `analysis/__init__.py` | `3236a8067aae4c8d626a9fef0d6097d303bb2bd310a326f527d9aaa0fd246217` |
| `analysis/signal_gates.py` | `5d1d947303094c5ae74e010c46d57f10f37a5e3e53f25e72c3bff98fdff12aab` |
| `analysis/signals.py` | `1a07d7d5089e32c1ac609f63bafedfba165fe95b45f974438b3e78ce50f04d91` |
| `experiments/__init__.py` | `d4b1271070ed50649e17d0888e43afbe6a57942f252fbfc1ebd1ecf281f47892` |
| `experiments/annotate.py` | `eee140fe7f9798569532f5ecfbd94b5a453b91f260775242791a6bd163aac085` |
| `experiments/annotation_sample.py` | `623ffe876e4245fecf9be69619cf56d08b103fc190909d45f170a7cd178be882` |
| `experiments/candidate_test.py` | `9ca45cc9d206999c5c6f7ebc900e573bf77c70d760ea084cfffa7606d25c499e` |
| `experiments/card_rule.py` | `737bc7e3bfdbef22e860d725431f0936964752eaf4a762612420ebdbec9410df` |
| `experiments/closed_labelling.py` | `3bd0ead13a3733f9bc5eae93677cd843a5e4a3ff776d1bb63dbeec07b87698ca` |
| `experiments/corpus.py` | `254eb68a5d4cca48d57f7ba3c9245a86f3233e7e413eb3fffc8767c58e78523e` |
| `experiments/d112_confidence_triage_discovery.py` | `be46e04fbe48ed598bd40e128d92c72f1f9e39c3056f5d1df4337ebb82f6ef95` |
| `experiments/d112_mark_threshold_calibration.py` | `51b45637f76ac3e1026015a07541b25341a7e39b09e8f0ac1d1b091d7369e81d` |
| `experiments/d112_pooled_3x_rehearsal.py` | `a2283126b847c441730ef4431d9c924db1042f211dd9fa78199e5571ecff8140` |
| `experiments/d112_pooled_scaling_rehearsal.py` | `033a8c1e56844a36235d1af5de6988990bfe9aa3411538345e52729463205224` |
| `experiments/d112_v2_balanced_loss_rehearsal.py` | `f1894f40a744b4fb0c1c658e4eb711e9f2a9d99200fbbf3381f9d89a9bbaf03f` |
| `experiments/d112_v2_multihead_rehearsal.py` | `1987de7611ec41a19b5e71915a2249064cf22c2ad8dd7f899b7ec5df2d131919` |
| `experiments/d112_v3_multihead_rehearsal.py` | `ed2fa06fd83b63190967c7a3a9cac19c773b167323ad936efc913fde6d8dd33b` |
| `experiments/d112_v3_runner.py` | `a2d103b3ce90f03a1d4521881ab852386944effb076a2094139ecfa592a7aae8` |
| `experiments/d112_v3_scheme.py` | `e6c4453f85734c30d4fe565d7faaeb774a790ca68511bb2e66315c5910119019` |
| `experiments/d112_v4_hybrid_scheme.py` | `2fcfdf75e7aea54d8d6c5e343cc47b499ee9cfcf4872705539d52b986655528e` |
| `experiments/d114_atomic_scheme.py` | `fbcf37765be6ab132f71d6185570502ac1b46b0ede847edf5d69a05e72f570cb` |
| `experiments/d116_public_ood_eval.py` | `7e2e895a4bd49dd0be629414bd2b2874be389b2e765fb7a942e8db7f91406ae2` |
| `experiments/d119_mv122_production_checkpoint.py` | `73bbf9193e6c98fc33955fd7655b5f874762106a77327ae9c8e4c74a8d74891a` |
| `experiments/d119_mv123_test_half_one_shot_eval.py` | `7866b43cdca681effa343f2755ef4131f85eb4d50e94069c0bfa8cfc66862c27` |
| `experiments/epistemic_anchor.py` | `d37faec173856594081ad79c13ded12468b85ff1349be34d9a42221ebe0e5b0a` |
| `experiments/epistemic_corpus.py` | `033c336a01e7091f8e941f6603fa91e3f803424b7c73693be0815c4c7f621d91` |
| `experiments/epistemic_critic.py` | `c8aa024846b49e594319eddc3fe1586bf851e733edbaaaed1dd8dce34c19f3f1` |
| `experiments/epistemic_directions.py` | `31be59bf78d9a054efc07daacbfe1eb91a26fad4a9546bd0b347f63eb459c66c` |
| `experiments/epistemic_frame.py` | `ad8f6e2daed960f1ef5c5f86e466d189bd8abcb0b850de94e4e5fd384a16cc64` |
| `experiments/epistemic_markers.py` | `d4ec2ab449509d6151604541e2ffac3817cd0c950860ba481b515f54be31d4b8` |
| `experiments/epistemic_probe_vs_direction.py` | `847e1ef0da06f4d89999192d73c1b713da93862d112457b27e58077dba58d418` |
| `experiments/epistemic_stats.py` | `bdfaba64bbe23cefdaffb1723da3e7f8c3c036ef783bab687dc67ce3da34b32b` |
| `experiments/epistemic_support.py` | `8bb734ef705a11fc798d05495682d3d99416c31f531dae1f105827ba1463c359` |
| `experiments/epistemic_units.py` | `44d02214632e8caa8c4d8d171034022d6c6a34e75d8029e8e87b25391ff86054` |
| `experiments/membership.py` | `88dab100f22e0a4c70b106831ad9ca0734bebb6e17233d641d06cd5e6fb0a121` |
| `experiments/move_categories.py` | `64109c03d3375d83ceaae5be32441a835649aadf20c06c3092fb5260f4bbbdbc` |
| `experiments/move_discovery.py` | `5ec4b82dea8e0120d6b5e44018adfd2bd105663f333059c1daac04904ddad8e6` |
| `experiments/move_line.py` | `41b91c0ad36d2fde69d64b617f112e489ed7b385ddeb10cd085dd15d809ac9f3` |
| `experiments/move_order.py` | `9e3401817f851bee61dccc17b35b06163aa3fe8a9210399dd25f59931765b1c5` |
| `experiments/move_paragraphs.py` | `44fe035222c11130c26f2312db45bbe0669c050f1c4adbc0b33a9fe16345ccbb` |
| `experiments/move_reports.py` | `f27ef05bd156f2039d799ff866c1134494dde8e17d05897627b3bfb064486f85` |
| `experiments/move_segments.py` | `b58480a2a5a56324818b4ade4afb5757d9f1fc54fe004ebd8cbbe7a790f0b799` |
| `experiments/move_tagger_multi.py` | `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d` |
| `experiments/move_tagger_serve.py` | `8ae7acc228761eedfb4f0cbd088e8ff3d4994c605544d55cd2515a4e75dde994` |
| `experiments/move_windows.py` | `54470a61b345456adda7192494cb061db5c5d7f60e90fa8459a8090457c33550` |
| `experiments/moves_inventory.py` | `87613248b7e01d0d88870d045ae9f2c9b4668cc944b9beb987f20ebe3db23487` |
| `experiments/moves_paragraphs.py` | `8eb81c84c13884962408cc2f2257321de34cba7a374b3d7ca83a893792e3f376` |
| `experiments/moves_reader_budget.py` | `2a3afa876c30716c7a696e382b9680c8fa2677e21d616fd6287b1971dbe2f619` |
| `experiments/moves_reader_local.py` | `ee7df31133dfe1eebf6b745aaa4a0a06827805e9f93cb0d7c0f192dcd121a542` |
| `experiments/moves_targets.py` | `7cec8a46a2200417bfaf30fd824ff29fee052485e2223facf4f54f577ba402f7` |
| `experiments/moves_zones.py` | `de910ad70918724cdb92791742865908cee22eac4c64a63fe5f468037eafd96d` |
| `experiments/open_codebook.py` | `62e42cc04c67e0cffd08f581b28e24fe4217751683a54532d5aec1297b35b43e` |
| `experiments/open_labels.py` | `c55ca51207d909c49a8e14aea623efb47cad1fafa36998f2587e8fc12bc36a91` |
| `experiments/placement_recovery.py` | `bb389702521394720c8fe9f2e761cd112728062ae0e5206dabceb928a1b9fc52` |
| `experiments/prelabel.py` | `53daa3401c06ce239b15ce2196c82212c1cdb4259603905a15a2e0fc7138206f` |
| `experiments/preregistration.py` | `a3c518182a09062a9b7c558675ada24b8dba49eeff7f764623bbebec9c27bbe7` |
| `experiments/splits.py` | `525503daa772c7285624c5182887b4d7abf17fe8d9bdcd0d52fe2f1dcfa8eeea` |
| `experiments/trial_provider.py` | `01b8e6fdf5a3fce94ae7d8ada0ecba2244a11196c6255d405e78a957f879208a` |
| `experiments/zone_probe.py` | `add315647cbb08d1d817ec0f22ea204c679ca71bea8e8be9e252002741b10b45` |
| `experiments/zone_reader_local.py` | `6606273844913f45d02a04e02e610f2a8e741b4da63ce3e4cfce693846e7bae6` |
| `experiments/zone_sequences.py` | `820f2c1156930b87a5a8403168343a23e1016a1727090b980b3995beed49d969` |
| `service/__init__.py` | `2b439ffb8b076320b72e5e5548652e161df6484d4b2ab2769afbb4ca26e75014` |
| `service/annotation_store.py` | `0d1e33fe3105c2a5ce7b7094a4107a689259c0afd188a02ad0ed5f3da698df5e` |
| `service/candidates.py` | `35aabf8c696fbf07311278d64212256c1b00f9227856151237dcbb47e16b363b` |
| `service/embedder.py` | `6b68ef6e4a6f43928a0d6fde16bdf12c2467f553225b459190f0aac38cefc04a` |
| `service/genre.py` | `6f96d2a07eaf08e379fd53c58654c7eb7dfcd75772a0d99424cb6fc52cfdb79f` |
| `service/genre_scaffold.py` | `d34333c848ddb7918995e37c7e449449de324ccd0dbc6cf96d679e786ae47398` |
| `service/network_guard.py` | `f9e0031586e474adb009ec9b4641de92a7e09d9b0f8b77c336447f81331d14c3` |
| `service/normalize.py` | `74ed72c8077727e8b3967a0fa8cf38fe3bbbbba9dc001fa0c073b76fd24c0826` |
| `service/review_calibration.py` | `e5594cf0676153a219a8a8356ab8472b1770a4ce5582772da06f7a88560c43a2` |
| `service/review_import.py` | `8c10eee707a679a8587e4283de42acbdc0773d7c7f3c754dc111223a763ad1ec` |
| `service/review_moves.py` | `32ae5e9102e488b1a7ff95deddfc35ffd99713b52c255ec614b4fee3c7c083f4` |
| `service/review_moves_gold.py` | `e1bcba93c97a5485bf5d1c6736bc78879cd1d332b6c0df21dbbf520a43c18c60` |
| `service/review_pages.py` | `4cfbc426ab6e331989b452ded6811098f6c72cc6bfe12d3b23379de2128c0d95` |
| `service/review_placement.py` | `6689582a54b36314116cad47b7bbe27536b5790964decc5d328520d8940365db` |
| `service/segment.py` | `5f72f6201dcefc760fda11161b419e711f658b7b4d20d7511842fd10feb50383` |
| `service/sentence_keys.py` | `0b0fc564ad87e4f2a33b124b98c8987cd7c3cdf1468ee5042e4f3d8da2f4b712` |
| `service/vectors.py` | `7bfcc0e8439636d74a4375f216ea0000116b03fe36719ab79e49c084d923fab3` |
