# BM-04 step 1: the public-roles harness (R313/A207)

Row BM-04 of `docs/todo-08-evaluation.md`, re-scoped and frozen by D-067. Step 1 only. **No figure exists yet:**
no probe, label or read was run, no dataset sentence went to any model or endpoint, and no chat request was sent.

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
  abstract first and never again, and refuses a second run. `read` refuses before all 226 jobs have an outcome.
- Memory: `probe` holds about 14,700 vectors of 1,024 float32 (about 60 MB; arm C as float64 about 120 MB);
  `epistemic_corpus.vectors` encodes in batches.
- Tests: `tests/test_public_roles.py`, invented abstracts and a loopback fake endpoint only.

## Dataset

CSAbstruct (Cohan, Beltagy, King, Dalvi, Weld 2019, "Pretrained Language Models for Sequential Sentence
Classification", EMNLP; arXiv 1909.04054), from `allenai/sequential_sentence_classification`, repository licence
Apache-2.0 (the data carries no separate licence statement).

| split | sha256 | abstracts | sentences | background | objective | method | result | other |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | `0d184597…29b1` | 1,668 | 11,333 | 3,615 | 1,325 | 3,621 | 2,422 | 350 |
| dev | `37d8fc9a…62f5` | 295 | 2,026 | 681 | 244 | 624 | 410 | 67 |
| test | `de6dfac6…09cc` | 226 | 1,349 | 493 | 155 | 421 | 219 | 61 |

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

- `freeze.json` sha256 `f12c52b56a5ee4134a4ba23174e776622263e0084f00e765ce4f4d61d034fe0a`
- module sha256 `4a61e311e5779d996d021270994f4ed5c6f7d70d4ec5d23dafe7ae9e79178194`
- prompt sha256 `0aa8c9ac860d2da7897da7ca60c87b88008489936377f62cd3d23e8fc1ab4c1d`
- alias `c0.qwen4-35b-a3b-iq4`; seeds 91000101, 91000102, 91000103
- BGE-M3 (`~/.cache/embed-write/models/bge-m3`): model.onnx `97142bef…4769`, model.onnx.data `303112e4…e1f0`,
  tokenizer.json `21106b6d…dd08`

Draft run record: `experiments/preregistration/public_roles.draft.json` (promotion is the planner's).

## Gateway check

`zone_reader_local.preflight` unchanged, without `--alias`, once, 2026-12-10 09:22 UTC: GETs only, both answered
(200); `/v1/models` lists `c0.qwen4-35b-a3b-iq4`; `/running` showed `c0.muse-glimmer` and another project's card
c2 model ready; outcome "waiting: no alias named"; no chat request sent.

## Limits (from the row)

- abstracts, sentences centred by abstract and five coarse roles are not report paragraphs and the zone list;
- crowd labels carry their own disagreement;
- the dataset has been public since 2019, so the model may have seen it, which a good kappa cannot exclude;
- one dataset, one model, one pass;
- LLM-built on the reader's side; no expert and no operator judged anything.
