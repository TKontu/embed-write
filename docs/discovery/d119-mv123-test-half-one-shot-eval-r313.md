# MV-123 · D-119 / D-172 one-shot evaluation on the locked `test_half`: Step 1 freeze (v4) and runbook

> **Disclaimer (D-034, D-110, D-112, D-119, D-159, D-161, D-172):** strictly **LLM-built / provisional**. The reference is the agreement of two local language models; no expert or operator judged a label. Not a gate pass; decides nothing for MV-33, MV-43, MV-44 or MV-46. **Step 2 has not run and is the operator's alone** (D-119, D-121 item 2, D-172).

- **Row and lane:** MV-123 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A691` (2026-12-22), Gemini Neon (Medium) on `agy`, pinned base `c9cc4737df501d8640cfc94372be3fb779721d10`. Clean relaunch of cancelled `R313/A657` per operator ruling `2026-12-22T19:35Z`.
- **This is freeze version 4.** It replaces version 3 (`59f99a4a…`, PR #1655, head `7870fd4c`, held by D-132 because it targeted the superseded MV-122 bundle and pre-D-161 D-112 v3/v4 prompts), version 2 (`b640c6c8…`), and version 1 (`18367293…`); no run used any earlier version.
- **Target bundle (D-172, MV-135, MV-141):** `output/moves/mv135p-r313/bundle/` (`bundle_sha256`: `0ac18493de0589100b3ffea8b30e9424ccc74eea4a8e65e337c671c47910454c`), `9/9` heads (`1` role + `8` trained marks, all `shown: true`), frozen `role_accept_tau = 0.7301686230853879`, `T = 1.7187544612595582`, nested `error_accepted = 0.1032` (`52.03 %` coverage). Cleared on `40` public OOD-01 documents by **MV-141** (`PR #1735`, independent D-023 clean-room audit `ready`, verdict `no_collapse_detected`, `role_kappa = 0.7233`, `states_own_conclusion` F1 `= 0.8817`, all `8` mark heads F1 `0.8077`–`0.9263`, `E = 0.0781`).
- **Frozen scheme (D-159, D-161):** exact frozen D-161 wording and dual-reader prompts from MV-134 (`experiments/d159_relabel.py`, `docs/discovery/mv134-relabel-r313.md`): `8` roles (wording M, MV-127) + `8` trained marks (`7` kept D-112 v3 marks + `states_own_conclusion`, MV-128). D-161 settled `epistemic_certainty` as the fixed word list (`certainty_hit`) and dropped `scope_or_limitation`, so v4 drops the old `label-certainty` trained-mark stage and evaluates all `9` heads of the MV-135 production bundle.
- **Preserved PR #1655 / D-129 guardrails:** D-129 primary population over every planned sentence with `unread_by_mv42`, `read_by_mv42`, and `read_minus_unread` contrast beside it; invented control question after every failed request; fail-closed section/probability skipping; strict operator-authorization lock requiring `experiments/preregistration/d119_mv123_operator_authorization.json` AND an `operator ruling via` bullet at the left margin of `docs/decisions.md` matching byte-for-byte on `HEAD` and `origin/main`; one-shot `opened.json` marker written before any corpus read.
- **Files:** `experiments/d119_mv123_test_half_one_shot_eval.py` (caller: its command line; unwired by design, MV-123 Step 2 is the only user), `tests/test_d119_mv123_test_half_one_shot_eval.py`, `experiments/preregistration/d119_mv123_test_half_one_shot_eval.json`, this note, and the private `output/moves/mv123b-r313/freeze.json`, the only file in that folder (`output/moves/mv123-r313/freeze.json` stays untouched as superseded v3).

## What Step 2 measures

OOD-01's protocol on `test_half`, with MV-135's MV-141-cleared production serve bundle in the place of MV-84 and the frozen D-161 scheme in the place of D-112 v3/v4. The sentence planner, agreement rule, completeness mask, relabel subset, statistics and verdict rules are called from `experiments/d116_public_ood_eval.py`, not copied.

1. **Sentences:** `84` for each of the `29` documents, in non-overlapping stretches (seed `123000`), at most `2,436`.
2. **Predictions:** one pass of the MV-135 production bundle (`9` heads), each sentence read in its whole section. Their SHA-256 is printed before any reference label exists.
3. **Reference:** `gemma-26b` and `qwen3.8-27b-hq` under the frozen D-161 prompts (MV-127 arm M roles, `7` kept D-112 v3 marks, and MV-128 `states_own_conclusion`), verified against MV-127 and MV-128 prompt hashes; a label counts where both agree.
4. **Reading:** agreement (kappa), error, the role cutoff (`role_accept_tau = 0.7301686230853879`, `T = 1.7187544612595582`), NLL and ECE across all `9` heads, with intervals from `2,000` whole-document bootstrap draws (seed `123100`).

## Limits a reader must know

- **`test_half` is not an unread half.** MV-42 had two cloud models label `2,502` of its sentences (`1,501` and `1,001`), and MV-63 diagnosed those readings when the D-112 schemes were written. It was never used to train or calibrate MV-135.
- **Training label provenance.** In MV-135's training table (`MV-134`, `table-discovery.jsonl`), `role` (wording M) and `states_own_conclusion` were read under the exact D-161 frozen prompts; the `7` kept marks were copied from MV-84 (D-112 v2/v3/v4).
- **The readers are known by alias only.** No earlier row recorded a weight hash. Step 2 stores what the gateway reports about the served files.
- **The three populations differ.** MV-135 step 2's figures are cross-validated on 24 private discovery documents, as means of three seeds; MV-141's are from this single production checkpoint on 40 public OOD-01 documents; these are from the same checkpoint on the private `test_half`. A difference between them is not a measured gain or loss.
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
| Lane A582 (`800` sets) | about 2,065 | 1,860 to 2,280 | about 1,350 | about 1,035 |
| The re-audit (`200` sets) | 2,091 | 1,912 to 2,265 | 1,366 | 977 |

## Verdict rules

Three conditions come first; if one fails, all three verdicts carry its name: `isolation_violated`, `reference_incomplete` (both readers on fewer than `0.95` of the planned sentences), `underpowered` (fewer than `1,000` of all planned sentences have an agreed role). The figures are written in every case. Then, unchanged from `VERDICT_RULES` (`experiments/d116_public_ood_eval.py`):

- **Reader agreement:** `ood_teachers_reliable` if the lower end of kappa is at least `0.50` and the `other` rate at most `0.15`; `ood_teachers_moderate` if kappa is at least `0.45`; else `ood_teachers_unreliable_on_ood`.
- **Roles:** `strong_ood_generalization` at kappa `>= 0.65` with lower end `>= 0.60`; `moderate_ood_generalization` at `>= 0.55` with `>= 0.50`; else `weak_ood_generalization`.
- **Marks:** how many of the `7` kept `PASSING_MARKS` reach kappa `0.60` **at threshold `0.50`**: all, at least `5`, or fewer. All `8` trained marks (including `states_own_conclusion`) are reported in full at `0.50` and at the bundle's own thresholds. No threshold is tuned on `test_half`.

`None`, `NaN`, infinity, a boolean or text in place of a number gives the lowest branch. OOD-01's fourth verdict (STEM against prose) has no counterpart here.

Reported beside them and read by no verdict:

- **MV-90's error bars:** roles `0.30`, marks `0.10`.
- **The role cutoff** (`role_accept_tau = 0.7301686230853879`, `T = 1.7187544612595582`, read from the bundle at run time; a null cutoff is refused): coverage and accepted error with document intervals. Expected nested `error_accepted` is `10.32 %` (`0.1032`) in MV-135 calibration; MV-141 measured `E = 0.0781` on 40 public OOD-01 documents (`PR #1735`).
- **NLL and ECE** with and without the bundle's temperatures, which were fitted on MV-135's out-of-fold models.
- **`states_own_conclusion`** (8th trained mark, `shown: true`), evaluated with the same metrics, bootstrap CIs, calibration, and thresholds as the 7 kept marks. `epistemic_certainty` (fixed word list under D-161) and `scope_or_limitation` (dropped under D-161) have no trained head and are not asked.

| Head | MV-135 private 3-seed kappa | MV-141 public kappa (PR #1735) | MV-141 public F1 |
| --- | ---: | ---: | ---: |
| `role` | — (nested `E = 0.1032`) | 0.7233 (`E = 0.0781`) | 0.7438 (macro) |
| `hedged` | 0.8769 | 0.9217 | 0.9263 |
| `cites_source` | 0.7691 | 0.9063 | 0.9182 |
| `quantified` | 0.9256 | 0.8559 | 0.8691 |
| `evaluative` | 0.8021 | 0.8114 | 0.8367 |
| `comparative_or_contrastive` | 0.7919 | 0.8080 | 0.8242 |
| `causal_or_explanatory` | 0.8394 | 0.7575 | 0.8077 |
| `signposting_or_metadiscourse` | 0.7696 | 0.8443 | 0.8669 |
| `states_own_conclusion` | 0.8162 | 0.8291 | 0.8817 |

## Where this differs from OOD-01

- **D-161 frozen scheme:** `label` asks the exact MV-134 prompts (MV-127 arm M roles, `7` kept D-112 v3 marks, and MV-128 `states_own_conclusion`), verified against MV-127/MV-128 prompt hashes via `d159_relabel.wording_hashes()`. It does not ask `boosted` / `epistemic_certainty` or `scope_or_limitation`.
- **Prompt length:** OOD-01's `45,000` bytes described its public pool. Private prompts reached `50,571` bytes in MV-67, so the bound is `90,000` (about `20,000` tokens; the smaller reader takes `32,768`). OOD-01's `20,000`-byte mark prompt bound is dropped; `open` stores the longest prompt of each kind.
- **Sections left out before the plan is drawn, and counted:** those over `90,000` bytes; those the bundle refuses for length (a paragraph over `2,048` tokens); those the tokenizer refuses for another reason (counted apart); those with a unit equal to a training unit of MV-135; and those the store lacks or gives with another number of sentences.
- **Sections left out by `predict`, and counted:** those for which the bundle gives a probability that is not finite. Their planned sentences leave every reading.
- **Failed chunks:** up to `3` counted attempts for each chunk, with the invented control question after every failed request.
- **Short documents stay in** with what they have and are counted; OOD-01 admitted only documents of `100` sentences or more.
- **Cards:** a reader may run on either 3090; alias, lease and served file are stored.

## The text, and how Step 2 finds it

MV-40's frozen test order names the documents and sections. Their text comes from the store of the tracked record `experiments/preregistration/moves_zones_2.json` (`frame.jsonl`, `membership.jsonl`, the converted sources), through the functions MV-40 and MV-42 used. The converted sources are a folder whose file names are document names, so Step 1 did not walk it: its manifest digest stands in the tracked record and is checked in Step 2 before the marker.

Step 2 rebuilds MV-42's sets with MV-42's own function (`candidate_test.sets_of`) from MV-40's pinned order, and checks that MV-42's freeze names that same order.

## The lock and the one shot

Every Step 2 stage refuses unless all of this holds:

- `experiments/preregistration/d119_mv123_operator_authorization.json` is committed at `HEAD` **and** stands at `origin/main` with the same bytes.
- It names this freeze's hash and a decision.
- That decision stands once in `docs/decisions.md` **at `origin/main`**, its heading holds the words `operator ruling via`, and the sentence below is a bullet of its own in it, at the left margin.
- The sentence does not stand in a code fence, an HTML comment or a block quote. In doubt it counts as inside: close every fence with the same signs, in the same column.

**What the planner writes once the operator has said yes.** The authorization file:

```json
{"row": "MV-123", "authorizes": "step2", "freeze_sha256": "61a22b2c3109825c6e3fd978831f3eb647ab3d14a58220bce5cf2c19a87098b6", "decision": "D-nnn"}
```

The decision in `docs/decisions.md`, with the first bullet exactly as it stands here, and not inside a code block:

```text
## D-nnn — MV-123 Step 2 may run (YYYY-MM-DD, operator ruling via loop-manager)

- MV-123 Step 2 is authorized for freeze 61a22b2c3109825c6e3fd978831f3eb647ab3d14a58220bce5cf2c19a87098b6.
- **Operator's words:** "..."
```

Merge both to `main`, then run `git fetch origin` in the checkout that will run Step 2: the lock reads the local `origin/main`.

**Withdrawing the authorization means deleting the authorization file on `origin/main`**, then `git fetch origin` in that checkout. A later decision that only says so in words does not close the lock.

**One shot**

- **Before the marker**, `open` makes every check that does not need the text: freeze, bundle (`9/9` heads shown and non-null cutoff), free disk space, gateway key and both readers offered, the training venv loading the bundle and scoring an invented sentence, the training-unit digest in both interpreters, the number of documents, the overlap with training documents, the MV-42 pin and sets, and the bytes of the text store.
- **`preflight`** makes the same checks, writes nothing and can be run any number of times. Before the operator's word it checks what needs none, says what waits and ends with status 1.
- **Then** `open` writes `opened.json` and reads the text once. The reader itself checks the lock, the folder and the marker, and reads only in the process that wrote it. Only the output folder named in the freeze (`output/moves/mv123b-r313`) is accepted.
- **If `open` fails after the marker**, the shot is spent and nothing can be finished.
- **If a later stage fails**, it can be finished from the files in `run/`, without the corpus.
- **Same checkout throughout:** the marker holds the git tree, so no commit may be made between `open` and `evaluate`.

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
/work/gpuqueue/bin/gq run -c llm=gemma-26b -c cpu:2 -e 50m -n "embed-write MV-123 Step 2 label A" -- bash -c 'rc=0; env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d119_mv123_test_half_one_shot_eval label --reader A --model "$GQ_MODEL" || rc=1; env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d119_mv123_test_half_one_shot_eval label --relabel --reader A --model "$GQ_MODEL" || rc=1; n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02][.])?gemma-26b( |$)"); if [ "$n" = 1 ]; then . /work/gpuqueue/.env; printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$GQ_MODEL" || echo "unload failed"; else echo "left loaded: $n leases name the model"; fi; exit $rc'
# 6. label_B
/work/gpuqueue/bin/gq run -c llm=qwen3.8-27b-hq -c cpu:2 -e 2h -n "embed-write MV-123 Step 2 label B" -- bash -c 'rc=0; env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d119_mv123_test_half_one_shot_eval label --reader B --model "$GQ_MODEL" || rc=1; env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d119_mv123_test_half_one_shot_eval label --relabel --reader B --model "$GQ_MODEL" || rc=1; n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[02][.])?qwen3[.]8-27b-hq( |$)"); if [ "$n" = 1 ]; then . /work/gpuqueue/.env; printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$GQ_MODEL" || echo "unload failed"; else echo "left loaded: $n leases name the model"; fi; exit $rc'
# 7. evaluate
/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-123 Step 2 evaluate" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d119_mv123_test_half_one_shot_eval evaluate
```

### Labelling: passes and failed chunks

- **A command is one pass.** It asks every chunk that has no full answer and fewer than `3` counted failures. Run a reader's command again until `open_chunks` is `0` in both of its stages (`label` and `relabel`). A stage with nothing left to ask says it is complete and is skipped, so a repeated command can end with status 1.
- **An outage uses up nothing, also one that ends inside a pass.** A request that brings no text is followed at once by an invented control question, and the failure counts only if that is answered.
- **The model is unloaded** at the end of each reader's command (D-089), also after a failure, unless another lease names it.
- **Then:** the results record, and the D-023 clean-room audit.

## Step 1 evidence, version 4

The checks at the final head, with their leases, stand in the PR and in `A691-1.json`.

| Step | `gq` lease | Outcome |
| --- | --- | --- |
| Version 4: failing tests first (TDD red) | `2556afed10` | `67` run, `4` failures, `68` errors (blocked `LLAMASWAP_URL`, 0 `rm -r`) |
| Version 4: pre-freeze tests with v4 harness | `419f8a915b` | `67` run, `65` passed, `2` failures (unfrozen record + prompt substring check) |
| `freeze` and `verify-freeze`, version 4 | `7ae7aa440a` | `ok = true`, `files = ["freeze.json"]` in `output/moves/mv123b-r313/` |

**Blindness:** `freeze` and `verify-freeze` hash files as raw bytes and parse none of them. `0` LLM calls, `0` GPU runs, `$0.00`. `frame.jsonl` and `membership.jsonl` cover the whole corpus, `test_half` included; they were hashed as raw bytes and not read. `output/moves/mv123-r313/freeze.json` was left untouched.

## Pinned hashes (SHA-256)

- `freeze.json` (private, `output/moves/mv123b-r313/freeze.json`): `61a22b2c3109825c6e3fd978831f3eb647ab3d14a58220bce5cf2c19a87098b6`
- `experiments/preregistration/d119_mv123_test_half_one_shot_eval.json`: `1ce8e893ffee10a4bf1814ad7ec397ad32366f25f87ed741afddac91908f034f`
- `bundle_sha256` (the MV-135 production manifest's own digest): `0ac18493de0589100b3ffea8b30e9424ccc74eea4a8e65e337c671c47910454c`

| Upstream file | SHA-256 |
| --- | --- |
| `mv135_bundle/bundle_manifest.json` | `c7718bf3a187082e15417c498b87af9fc15f96290b88b728f5179cb6430462c1` |
| `mv135_bundle/calibration.json` | `47d251a0aafb7cf2e52a636ba741aeff086e8c65fecb1c263b7697e763550f29` |
| `mv135_bundle/config.json` | `55dca68059e98f0debf8eb63ab355c451c65b1f5d90fdca4754113fdaadd2cca` |
| `mv135_bundle/model.safetensors` | `a1f8ed8bbac8c7df78dae467bf71709feecd909e5c40cd1a5f27556131845e4c` |
| `mv135_bundle/special_tokens_map.json` | `ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049` |
| `mv135_bundle/tokenizer.json` | `9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1` |
| `mv135_bundle/tokenizer_config.json` | `3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2` |
| `mv135p/results.json` | `536e684d67500b22d5ce9b06e3a717e366443d90d7d401134ee734d7f02b9531` |
| `mv135p/checkpoint/train_summary.json` | `0971ca1d480e2753358600ba3a7620506097ebc31e4a2e689ed78ae57fb95bb2` |
| `mv135p/inputs/table.jsonl` | `1c7eb69cb35ba4326d9809c795f2402a856661ad3163880ecc25afb64b1f3c9e` |
| `mv84/sections_compat.jsonl` | `276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1` |
| `mv84/table_compat.jsonl` | `cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566` |
| `mv40/freeze.json` | `dcb842787fd07815689e31095e7984c8f64a74a64ef4621620661181f7bc2588` |
| `mv42/freeze.json` | `2648cf1ca7919e86d5b9011dbf86cfff70d62f6b75c227604262a59ed580dc92` |
| `mv33/freeze.json` | `a6baae5f0973c22e0b95c72c83221c1b58390742d4a271b08ed08107cea32e7b` |
| `corpus/epistemic-corpus-v3/frame.jsonl` | `cf6037973a91f4adf1f5ab1fbc6da49c93dc721cd9971fa1d5c9a60a84c9a9ab` |
| `corpus/moves/paragraphs-r313-v2/membership.jsonl` | `defcdbd94530f4bf121ae66277e4d2784cab92701143e16f51260c9de13b4b01` |
| `tracked/experiments/preregistration/moves_zones_2.json` | `dd7d5c1abbe716a2e8b579cff1b65e40718beed798b7c1dc974e7d11da239767` |
| `tracked/experiments/preregistration/d132_definition_round.json` | `c1a63c2930742fe3afa0a8d969a8b8034071a212e56b80bd6e73548bb7e82f66` |
| `tracked/experiments/preregistration/d135_own_conclusion.json` | `dae06608d1fdef936c763ec7a4f8733993b9cd3cd9808912173996c9618061e6` |

Every repository module the run loads is pinned, `83` in all; a test compares the list with a fresh process.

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
| `experiments/d114_atomic_scheme.py` | `fbcf37765be6ab132f71d6185570502ac1b46b0ede847edf5d69a05e72f570cb` |
| `experiments/d116_public_ood_eval.py` | `7e2e895a4bd49dd0be629414bd2b2874be389b2e765fb7a942e8db7f91406ae2` |
| `experiments/d119_mv122_production_checkpoint.py` | `73bbf9193e6c98fc33955fd7655b5f874762106a77327ae9c8e4c74a8d74891a` |
| `experiments/d119_mv123_test_half_one_shot_eval.py` | `69b51252ca1cde95f21b418ba1f9cf8a09dc95e28c9dc31d627f146ca72f669c` |
| `experiments/d119_mv126_topup_effect.py` | `0c65ed47a0fad9756d7a95b8811d655d584d24d3e23da6e38550054690ae9fb0` |
| `experiments/d132_definition_round.py` | `a3381126cbf303403e9373e12ae3852cd32dd080ad8ae6659fdee6c72dec87be` |
| `experiments/d135_own_conclusion.py` | `d4b3cf267b4b9e8959b07e69d8811ee98232900aab749f7e7bffbd5ae5175b03` |
| `experiments/d159_mv135_production.py` | `5659fba4223740d29833178316613d630b63e82ae3c996398fb70a20123742a1` |
| `experiments/d159_mv135_retrain.py` | `e68c8db6c8076e7d2d3a87d914744f9d064c2cbb8037fc40809b1a2cba2875d6` |
| `experiments/d159_relabel.py` | `29e9989eef99af9a1c2f1fc45b225ed075b1ae36a54c27f16f088b6b076e88dc` |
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
