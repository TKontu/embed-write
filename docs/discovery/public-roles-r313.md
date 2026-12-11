# BM-04: the public-roles harness (R313/A207) and part P's run (R313/A208)

Row BM-04 of `docs/todo-08-evaluation.md`, re-scoped and frozen by D-067. Step 1, then part P of step 2 (the section
"Step 2: part P, the probe" below, the only figures here). The sections before it describe step 1 as it stood: then
no probe, label or read had run. Part L (`label`, `read`) then ran (R313/A213, see its section "Part L (the local
reader)"), and BM-05 (R313/A212) added the section "Converged fit (BM-05)". Still true for step 1 and part P: no
dataset sentence went to any model or endpoint and no chat request was sent.

## What was built

`experiments/public_roles.py` (its own command line, unwired by design; BM-04 is a component check):

- `fetch`: the three GETs of the row (https only, `raw.githubusercontent.com` only by `network_guard.check_url`, no
  redirect, no proxy), once, into the gitignored `/work/embed-write/output/public/csabstruct/`.
- `count`: refuses any sha256 or count that differs from the row.
- `freeze`: writes `freeze.json` (module, data, prompt and encoder sha256s, alias, base URL and settings, seeds), once.
- `probe` (part P), `label` and `read` (part L): each refuses unless `preregistration.require_confirmed('public_roles')`
  returns a record whose `freeze_sha256` equals `freeze.json`'s and the module, prompt and data are unchanged.
  `label` calls `zone_reader_local.loaded` once before every chat request and sends only on `SENDABLE`; it logs a
  `sent` line before each request, stops at the cap of 700 with no completion mark (D-064), sends the invented
  abstract first and never again, reports whether its reply parsed, and refuses a second run. It refuses before the
  lock and the log on the gateway without a key, on a log whose last line is unterminated, and on any frozen setting
  (timeout, max_tokens, temperature, presence_penalty, attempts, cap, jobs, alias, prompt sha256) that differs from
  the module. `read` refuses before all 226 (`JOBS`) jobs have an outcome, without `probe.json`, and when
  `probe.json`'s `freeze_sha256` differs from `freeze.json`'s or its prediction lists are not 1,349 long.
- Memory (an untested bound): `probe` encodes the train and test splits only, 12,682 sentences, in batches
  (`epistemic_corpus.vectors`), into float32 (about 52 MB); centring makes float64 copies (about 104 MB) and drops the
  float32 block; arm C (45 + 1,024 columns, float64, about 109 MB) and `fit_predict`'s standardised copies (about
  100 MB each for B and C) come on top. Rough peak some 400 to 500 MB of arrays, beside the BGE-M3 ONNX session (its
  weights about 2.3 GB on disk).
- Tests: `tests/test_public_roles.py`, invented abstracts and a loopback fake endpoint only.

## Dataset

CSAbstruct (Cohan, Beltagy, King, Dalvi, Weld 2019, "Pretrained Language Models for Sequential Sentence
Classification", EMNLP; arXiv 1909.04054), from `allenai/sequential_sentence_classification`, repository licence
Apache-2.0 (the data carries no separate licence statement).

| split | sha256 | abstracts | sentences | background | objective | method | result | other |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | `0d184597fc87640e0a51d439ed3e3ccff68a28125da6151a3e86005b202829b1` | 1,668 | 11,333 | 3,615 | 1,325 | 3,621 | 2,422 | 350 |
| dev | `37d8fc9a932516b290afacd4d294111141ce31c503260de8be145bd4b28d62f5` | 295 | 2,026 | 681 | 244 | 624 | 410 | 67 |
| test | `de6dfac6e8efed842b45764b1b1c551d72d14da849022544bba95a8a1dcc09cc` | 226 | 1,349 | 493 | 155 | 421 | 219 | 61 |

All three hashes and every count equal the row's (`count`, 2026-12-10). `dev` is used by nothing.

## Published annotator agreement (decides nothing)

From arXiv 1909.04054v2, section 3.3: "Each sentence is annotated by 5 workers on the Figure-eight platform";
annotators under 75 % accuracy on 8 test abstracts (51 sentences) were disqualified; labels are aggregated by
agreement weighted by annotator accuracy, with a confidence score per sentence (the `confs` field); the test split
has the highest confidence scores; "Agreement rate on a random subset of 200 sentences is 75%". No kappa is given,
nor how the 75 % is computed.

## Label definitions

None published: the paper lists "{Background, Objective, Method, Result, Other}" without definitions and the
repository README gives none. Per the row, the prompt names the labels alone.

## Freeze

- `freeze.json` sha256 `8a9d6b92321507cc9999b7cf8d5de050c4ce01d8ca4d7fb1104e52f644bbc3bc` (repair 1, 2026-12-10; the first freeze `f12c52b5…fe0a` of module `4a61e311…8194` is
  kept beside it as `freeze.json.superseded-575586f`; no call had been made)
- module sha256 `f56ec8fe669d428492e41fbc65d87d76b7b7c2c2b5a9c8f0c845c8507c55e06a`
- prompt sha256 `0aa8c9ac860d2da7897da7ca60c87b88008489936377f62cd3d23e8fc1ab4c1d` (unchanged by the repair)
- alias `c0.qwen4-35b-a3b-iq4`; seeds 91000101, 91000102, 91000103
- BGE-M3 (`~/.cache/embed-write/models/bge-m3`):
  - model.onnx `97142bef4a6909ffd37adb83c63caa47a8f71f8bf8800f01734f388b98034769`
  - model.onnx.data `303112e49a08e26e450d7cf90c3fecf2978983433432db4d1bdc5eb2ecd8e1f0`
  - tokenizer.json `21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08`

Run record: `experiments/preregistration/public_roles.json`, confirmed by PR #1178 (promoted from the draft
`public_roles.draft.json`); `opt_in` blank until the alias condition of D-067 item 2 holds.

## Gateway check

`zone_reader_local.preflight` unchanged, without `--alias`, once, 2026-12-10 09:22 UTC: GETs only, both answered
(200); `/v1/models` lists `c0.qwen4-35b-a3b-iq4`; `/running` showed `c0.muse-glimmer` and another project's card
c2 model ready; outcome "waiting: no alias named"; no chat request sent.

## Limits (from the row)

- abstracts, sentences centred by abstract and five coarse roles are not report paragraphs and the zone list;
- crowd labels carry their own disagreement;
- the dataset has been public since 2019, so the model may have seen it, which a good kappa cannot exclude;
- one dataset, one model, one pass;
- LLM-built on the reader's side, no expert and no operator judged anything.

## Residuals (accepted by the planner, not fixed here)

- `opt_in` is enforced only on the gateway host (ZP-13's pattern).
- A stale `reader/running.lock` after a kill is removed by hand (fails safe).
- A failed `fetch` needs manual cleanup.
- A crash between a parsed attempt and its outcome line loses that reply (as `zone_reader_local.label`).
- `read` requires `probe.json` (for kappa(L, B) and kappa(L, C)).

## Step 2: part P, the probe (A208)

**Audited (D-023, 2026-12-10, strong model, independent, read-only; PR #1180, issuecomment-7583890707): the reading
holds as recorded.** The audit recomputed the kappas of the three arms, C minus A and the intervals from the stored
predictions and the test labels and found them equal to `probe.json`; it did not refit, so the refit's kappas, the
cross-entropies and the curve were checked for consistency only. The reading says only that the vector arm's figure
depends on how the optimiser is run; the refit's kappa(B) is not a result; by the row nothing follows. LLM-built
audit; no expert and no operator judged anything. (Before the audit this line read "Unaudited (D-023 pending)".)
Part L (`label`) and `read` have not run.

- Run: `/work/embed-write/.venv/bin/python -m experiments.public_roles probe` (default `--out`, `--model-dir`), once,
  from the A208 worktree at `0eeac7c`; start 2026-12-10 10:43:01 UTC, end 10:59:40 UTC, exit 0; peak resident
  memory 3,384,692 kB (about 3.4 GB, sampled by `ps` every 2 s; includes the BGE-M3 session). An earlier launch at
  10:42:49 UTC never started Python (`/usr/bin/time` absent on the host, shell exit 127); nothing was written.
- Premises, checked before the run: `require_confirmed('public_roles')` loads, `freeze_sha256` equals
  `freeze.json`'s (`8a9d6b92…c3bc`); `module_sha256` equals `experiments/public_roles.py` (`f56ec8fe…e06a`); the
  output folder held train.jsonl (2,023,915 B), dev.jsonl (357,396), test.jsonl (242,501), freeze.json (1,462),
  freeze.json.superseded-575586f (1,462), no probe.json, results.json or reader folder; the three encoder files exist.
- `probe.json` sha256 `3be1e63011f44142335a5de2496595d125d7e8dffb0e0843d565730f361106db` (61,857 B; not committed).

### Reading (as probe.json gives it)

**"not decided: the probe's fit is unstable"**. By the row no other reading of part P is given.

### Basis of every figure

Population: CSAbstruct test split, 226 abstracts, 1,349 sentences (probe trained on the train split, 1,668
abstracts, 11,333 sentences). Metric: Cohen's kappa (`moves_inventory.kappa`) and per-label recall. Reference: the
dataset's crowd labels. Built by: no model call on the probe's side (BGE-M3 vectors, logistic regression); human
crowd labels on the reference side; no expert and no operator judged anything. Intervals: 95 %, 2,000 draws of whole
test abstracts (seed 91000101), predictions fixed. Figures unrounded as probe.json gives them.

### Kappa against the human label (unchanged fit, full training split)

| arm | kappa | 95 % interval | draws left out |
| --- | --- | --- | --- |
| A (position and length) | 0.49256980074915785 | [0.4516237414938458, 0.5310171817400006] | 0 |
| B (vectors) | 0.4322814975167964 | [0.391586071817314, 0.4707179969250951] | 0 |
| C (A then B) | 0.6065823888404533 | [0.5683437756125351, 0.6449803154319688] | 0 |
| C minus A | 0.1140125880912955 | [0.07406778736461818, 0.15284897221473043] | 0 |

### Recall per label and arm

| arm | background | objective | method | result | other |
| --- | --- | --- | --- | --- | --- |
| A | 0.8012170385395537 | 0.0 | 0.7387173396674585 | 0.7397260273972602 | 0.04918032786885246 |
| B | 0.5882352941176471 | 0.5032258064516129 | 0.5225653206650831 | 0.7671232876712328 | 0.4918032786885246 |
| C | 0.7991886409736308 | 0.3032258064516129 | 0.7529691211401425 | 0.8036529680365296 | 0.5737704918032787 |

### Fit check

- Training cross-entropy at step 400 of the unchanged fit: B 1.0107097400736038, C 0.787262902070309; ln 5 =
  1.6094379124341003.
- Refit (`_fit_softmax(lr=0.05, iters=4000)`, full training split): kappa A 0.49256980074915785, B
  0.5281918557705906, C 0.6125889852077524; C minus A 0.12001918445859455.
- Differences between the fits (tolerance 0.03): kappa(B) 0.0959 (0.5281918557705906 − 0.4322814975167964, rounded
  to 4 places here), C minus A 0.006 (rounded). kappa(B) exceeds the tolerance: `unstable` is **true**.

### Curve (deciding nothing; unchanged fit, nested prefixes, seed 91000102)

| sentences reached | abstracts | sentences | kappa(B) | C minus A |
| --- | --- | --- | --- | --- |
| 800 | 118 | 800 | 0.3799176105541154 | -0.011697035822943902 |
| 1,622 | 236 | 1,624 | 0.38131102800416306 | -0.0050466363884371646 |
| 3,200 | 465 | 3,203 | 0.45998520305540186 | 0.06337991983913915 |
| 6,400 | 947 | 6,400 | 0.5044648895228023 | 0.10219574782841712 |

### Limits (as probe.json gives them)

- abstracts, sentences centred by abstract and five coarse roles are not report paragraphs and the zone list
- crowd labels carry their own disagreement
- the dataset has been public since 2019, so the model may have seen it, which a good kappa cannot exclude
- one dataset, one model, one pass
- LLM-built on the reader's side, no expert and no operator judged anything

### What the row says this reading leads to (part P only)

From the row's "What each reading leads to": "The reader did not answer, or not decided in either part, or the fit
is unstable: stated as such, nothing follows; no rerun, no second model and no second dataset without a new row."
The consequences that pair P with L ("P does not recover, and L …") do not apply to this reading; part L has not
run, so every consequence that depends on L is open.

## Part L (the local reader)

R313/A213 ran the frozen reader on the public CSAbstruct test split at base
`a442940a310d7c6d28d29bcbd0e2ae795a604c8b`. D-068 authorized `c0.qwen4-35b-a3b-iq4` on card c0.
The prerequisite hashes matched, the opt-in was filled and the probe was present before the first label request.
There was no earlier label log.

**Unaudited.** The frozen rule applied to the unrounded figures reads **“the local reader gives the human label”**.
The D-023 audit is pending. The rule requires an unanswered share at most 0.100, kappa at least 0.600 and
a lower interval endpoint at least 0.500. The figures below are rounded to three decimal places.

Of 1,349 sentences in 226 test abstracts, the reader answered 1,343 and left 6 unanswered (share 0.004).
Cohen’s kappa between the LLM-built labels and the dataset’s human crowd labels on the answered sentences was
**0.637** (95% interval **0.596–0.677**). The interval resamples whole abstracts, holding predictions fixed
(2,000 draws over all 226 abstracts, seed 91000103, zero draws left out).

| Human label | Recall on answered sentences |
| --- | ---: |
| Background | 0.830 |
| Objective | 0.830 |
| Method | 0.567 |
| Result | 0.674 |
| Other | 0.869 |

On the 504 answered sentences with crowd confidence (`confs`) equal to 1.0, kappa against the crowd was 0.786.
Across all answered sentences, kappa was 0.408 against the vector probe (B) and 0.498 against the position,
length and vector probe (C), using the frozen part P predictions. These three comparisons do not decide the reading.

### Run and artifacts

On 2026-12-11 UTC, `label` ran once from 05:07:44 to 05:09:28 (PID 690647, waited by PID, exit 0).
It logged 229 chat requests against the cap of 700. The invented request parsed. The 226 test jobs
produced 228 attempts and 226 outcomes. One job failed after three unparsed attempts. Length cuts totaled zero.
`read` ran once from 05:09:45 to 05:09:46 UTC and exited 0.

SHA-256 digests under `output/public/csabstruct/` (the first three files are part L outputs and the last is
the part P input used by `read`):

```text
ff28f3e1ccf11d2348c4e30d70c4991b423303f81cb9f948d55ed6649b62c5ff  reader/label.jsonl
4189eb787f0ab8c528eb04e27a1f54377e89085f6001f733068d20b628eb9a75  reader/done.json
8779abebafa2510f6ebbc32fd59ca28957759d6864bff5a99f7b5ec767a4e0c5  results.json
3be1e63011f44142335a5de2496595d125d7e8dffb0e0843d565730f361106db  probe.json
```

### Scope of the reading

The row limits this reading to one dataset, one model and one pass. Abstracts, sentences centred by abstract
and five coarse roles differ from the project’s report paragraphs and zone list. The crowd labels carry their
own disagreement. CSAbstruct has been public since 2019, so the model may have seen it. Kappa cannot resolve
that question. The reader’s labels are LLM-built. No expert or operator judged them. As the run record states,
“how much of the model is on the card is not known”. The row confines the consequence to the reader method
on public human-labelled roles. Validation on the project’s own corpus remains open.

## Converged fit (BM-05)

**R313/A212. unaudited; D-023 audit before the reading is reported.**

Frozen reading from the unrounded primary dev figures: **"on abstracts the vectors add nothing to position and length"**.

CSAbstruct crowd annotators supplied the five reference labels. The probe trained on 11,333 sentences
in 1,668 abstracts. The primary read covers all 2,026 dev sentences in 295 abstracts. Test covers
1,349 sentences in 226 abstracts and serves only as a comparison. The only model called was the local
BGE-M3 CPU encoder. Vectors were centred within each abstract. BM-04 supplied the three arms and the
training-only word-count cuts. All fits used training-column means and standard deviations plus 1e-6.

Arm A uses position and length, B uses vectors, and C concatenates A and B. Values below are Cohen’s
kappa against crowd labels, computed by `moves_inventory.kappa`. C minus A is the paired difference.

| Split and fit | A | B | C | C minus A |
| --- | ---: | ---: | ---: | ---: |
| Dev, L2 0.01 (primary) | 0.443 | 0.385 | 0.490 | 0.047 |
| Test, same L2 0.01 weights | 0.493 | 0.528 | 0.615 | 0.122 |
| Dev, unchanged fit_predict | 0.443 | 0.333 | 0.481 | 0.038 |
| Dev, L2 0.001 | 0.443 | 0.370 | 0.465 | 0.022 |
| Dev, L2 0.1 | 0.447 | 0.391 | 0.517 | 0.070 |

Primary 95% intervals resample all 295 dev abstracts with replacement on each of 2,000 draws
(`default_rng(91000104)`). Predictions are fixed, and C and A use the same draws.

| Figure | 2.5% | 97.5% | Draws excluded |
| --- | ---: | ---: | ---: |
| A | 0.417 | 0.471 | 0 |
| B | 0.356 | 0.414 | 0 |
| C | 0.462 | 0.518 | 0 |
| C-A | 0.020 | 0.073 | 0 |

Recall is the share of each crowd-labelled role recovered by the specified arm.

| Split and fit | Arm | Background | Objective | Method | Result | Other |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Dev, L2 0.01 (primary) | A | 0.777 | 0.000 | 0.718 | 0.602 | 0.104 |
| Dev, L2 0.01 (primary) | B | 0.659 | 0.283 | 0.571 | 0.505 | 0.597 |
| Dev, L2 0.01 (primary) | C | 0.749 | 0.250 | 0.641 | 0.649 | 0.597 |
| Test, same L2 0.01 weights | A | 0.801 | 0.000 | 0.739 | 0.740 | 0.049 |
| Test, same L2 0.01 weights | B | 0.704 | 0.432 | 0.679 | 0.721 | 0.508 |
| Test, same L2 0.01 weights | C | 0.789 | 0.452 | 0.722 | 0.804 | 0.557 |
| Dev, unchanged fit_predict | A | 0.777 | 0.000 | 0.718 | 0.602 | 0.104 |
| Dev, unchanged fit_predict | B | 0.562 | 0.336 | 0.466 | 0.576 | 0.597 |
| Dev, unchanged fit_predict | C | 0.778 | 0.197 | 0.652 | 0.598 | 0.597 |
| Dev, L2 0.001 | A | 0.781 | 0.000 | 0.712 | 0.598 | 0.119 |
| Dev, L2 0.001 | B | 0.645 | 0.270 | 0.556 | 0.500 | 0.582 |
| Dev, L2 0.001 | C | 0.739 | 0.258 | 0.612 | 0.615 | 0.537 |
| Dev, L2 0.1 | A | 0.781 | 0.000 | 0.736 | 0.605 | 0.000 |
| Dev, L2 0.1 | B | 0.670 | 0.262 | 0.593 | 0.505 | 0.582 |
| Dev, L2 0.1 | C | 0.780 | 0.242 | 0.681 | 0.654 | 0.567 |

The objective is mean training cross-entropy plus (L2/2) times the squared weight norm. The bias is
unpenalised. NumPy L-BFGS used ten correction pairs and Armijo backtracking, stopping when the largest
absolute gradient entry across weights and bias reached 1e-5, with a 20,000-iteration cap. The
unchanged fit ran its fixed 400 steps at step size 0.5. Its deterministic replay supplied the objective
and gradient, and the code checked that replay predictions matched the unchanged function on dev.

| Training fit | Arm | Objective | Max. absolute gradient | Iterations | Reached 1e-5 |
| --- | --- | ---: | ---: | ---: | --- |
| 0.01 | A | 0.992 | 9.206e-06 | 35 | yes |
| 0.01 | B | 0.912 | 9.230e-06 | 110 | yes |
| 0.01 | C | 0.739 | 9.947e-06 | 116 | yes |
| fit_predict | A | 0.992 | 1.355e-03 | 400 | no |
| fit_predict | B | 1.043 | 7.402e-02 | 400 | no |
| fit_predict | C | 0.822 | 5.584e-02 | 400 | no |
| 0.001 | A | 0.976 | 8.980e-06 | 65 | yes |
| 0.001 | B | 0.853 | 9.893e-06 | 215 | yes |
| 0.001 | C | 0.675 | 9.833e-06 | 195 | yes |
| 0.1 | A | 1.069 | 5.812e-06 | 19 | yes |
| 0.1 | B | 0.993 | 9.593e-06 | 67 | yes |
| 0.1 | C | 0.849 | 9.801e-06 | 74 | yes |

The three data files match the hashes in the Dataset section, and the three encoder files match
the hashes in Freeze. The artifact includes all predictions, input hashes, fit diagnostics and
unrounded figures. The CLI is the only caller. The run used two OpenMP and BLAS threads, with
the CPU encoder called through the existing batched vector function.

- Run evidence: `/work/embed-write/output/public/csabstruct/fit.json`, SHA-256 `3203bd316b58a3fb92b05dadf3a37746b91490f80ee15a9e3ed5471c20c0eb26`.
- Fit module SHA-256 `e81deec6822f5158958024fab6be55dbeab6b0ff4d57686a0b5554c9f66bc307`.
- BM-04 module SHA-256 `f56ec8fe669d428492e41fbc65d87d76b7b7c2c2b5a9c8f0c845c8507c55e06a`.
- One invocation. The launching shell captured PID 576471, waited for it, and recorded exit 0.
  Its run log is `/work/embed-write/output/public/csabstruct/fit.log`.

Limits apply to all figures. The population consists of abstracts with five coarse roles. The project’s
own corpus uses report paragraphs and a different zone list. Crowd labels carry disagreement. Only one
dataset and one encoder were measured. The dataset has been public since 2019, so prior exposure is
possible. BM-04’s test figures were visible when BM-05 was frozen. L2 was untuned. No expert or
operator judged these figures.

On dev the paired improvement was positive, and its point estimate fell below the frozen 0.05 bar.
The interval extends above 0.05. The rule uses the point estimate for this reading. Nothing follows.
