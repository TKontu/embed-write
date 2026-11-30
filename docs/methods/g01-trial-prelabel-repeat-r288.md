# G-01.4 trial pre-label repeat pass on the candidate-3 sample (R288/A1)

**TRIAL. LLM-built labels, not expert judgment. No gate verdict, no kappa.** Cloud provider
under D-019 (trial only, counts only). No corpus text, sentence, document id, per-sentence label
or model reply is recorded here; all of those stay private.

## Identity

- Assignment: R288/A1, item G-01.4-repeat, base `cf67587a5b3ac51b89e2e36ffd5a686052e13274`.
- Provider/model: `deepseek` / `deepseek-v4-flash` (minimax fallback not needed).
- Genre: `examples/candidate-3/genre.json` version 1 (draft, unconfirmed); prompt version 2.
- Code: this PR's `prelabel` now stores per item `finish_reason`, `prompt_tokens`,
  `completion_tokens`, `total_tokens` (null when the reply lacks them), and `summarize` reports
  `finish_reasons` and `tokens` totals.

## Inputs

- Manifest rebuilt with the R287 command from the private R287 candidate-3 folder; the rebuilt
  manifest is byte-identical to the R287 manifest.
- Repeat items selected with the existing `--pass repeat` option (10 items); compared with the
  R287 first-pass labels for the same ids. All 10 prompts hashed identically to R287.

## Counts (pass `repeat`)

| Measure | Value |
| --- | --- |
| items / records / labelled | 10 / 10 / 10 |
| exactly one label each | true |
| invalid_reply | 0 |
| attempts | 1 on all 10 items |
| items compared with R287 first pass | 10 |
| same label | 7 |
| changed label | 3 |
| finish reasons | stop 10 |
| tokens (prompt / completion / total) | 5903 / 13 / 5916 (usage present on 10 of 10) |
| wall time | 15 s |

Repeat-pass label counts: other 4, interpretation 2, claim 1, limitation 1, observation 1,
question 1. Temperature 0 with identical prompts still changed 3 of 10 labels.

## Commands

```sh
python3 -m experiments.annotation_sample --corpus "<PRIVATE:CANDIDATE_3_CONVERTED>" --genre "examples/candidate-3/genre.json" --split-seed 0 --test-fraction 0.5 --n 100 --max-per-document 20 --repeat-fraction 0.1 --seed 0 --out "<PRIVATE:R288>/sitting/manifest.json"
python3 -m experiments.prelabel --manifest "<PRIVATE:R288>/sitting/manifest.json" --documents "<PRIVATE:CANDIDATE_3_CONVERTED>" --genre examples/candidate-3/genre.json --pass repeat --out "<PRIVATE:R288>/prelabels-repeat.jsonl" --provider deepseek
```

Comparison: join `<PRIVATE:R288>/prelabels-repeat.jsonl` with `<PRIVATE:R287>/prelabels.jsonl`
on sentence id and count equal labels (private, ad hoc script; not committed).

## Residuals

- 10 items, one repeat: the 7/10 agreement is a small-sample count, not a stability estimate.
- R287 first-pass records predate the new fields, so finish reason/tokens exist only for the
  repeat pass.
- No expert labels exist; nothing here measures accuracy.
