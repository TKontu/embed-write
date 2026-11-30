# G-01.4 trial pre-label run on a candidate-3 sample (R287/A1)

**TRIAL. LLM-built labels, not expert judgment. No gate verdict, no kappa.** Cloud provider
under D-019 (trial only, counts only). No corpus text, sentence, document id, per-sentence label
or model reply is recorded here; all of those stay private.

## Identity

- Assignment: R287/A1, item G-01.4-trial, base `33a24015f16cd5d885226278599835c0852882de`.
- Provider/model: `deepseek` / `deepseek-v4-flash` (first choice; minimax fallback not needed).
- Genre: `examples/candidate-3/genre.json` version 1 (draft, 7 moves + `other`, unconfirmed);
  prompt version 2.

## Inputs

- Candidate 3 membership: k = 3, candidate number 3 (21 documents) from the existing private
  R276 `candidates.json`, the numbering used by `genre-name-suggestions-r283.md` and the
  candidate-3 genre draft. Documents copied from the R261 MinerU intake output (65 documents),
  which is the corpus that numbering was computed on. Packet premise (2) named the R233 intake
  folder, but it holds 14 Markdown files, not the 65 the candidate numbering refers to, so it
  was not used.
- Sample: 100 sentences, 10 repeat (settings of `docs/expert-first-sitting.md`).

## Counts (pass `first`)

| Measure | Value |
| --- | --- |
| items | 100 |
| records / labelled | 100 / 100 |
| exactly one label each (inventory or `other`) | true |
| missing / duplicates | 0 / 0 |
| invalid_reply | 0 |
| attempts | 1 on all 100 items (no retries) |
| token / finish issues | none surfaced (no errors, stderr empty; finish reason not stored per item) |
| wall time | 103 s |

Per-label counts: context 19, method 16, interpretation 16, observation 10, claim 8,
limitation 3, question 2, other 26. `other` share 26 %.

## Commands

```sh
python3 -m experiments.annotation_sample --corpus "<PRIVATE:CANDIDATE_3_CONVERTED>" --genre "examples/candidate-3/genre.json" --split-seed 0 --test-fraction 0.5 --n 100 --max-per-document 20 --repeat-fraction 0.1 --seed 0 --out "<PRIVATE:SITTING>/manifest.json"
python3 -m experiments.prelabel --manifest "<PRIVATE:SITTING>/manifest.json" --documents "<PRIVATE:CANDIDATE_3_CONVERTED>" --genre examples/candidate-3/genre.json --out "<PRIVATE:R287>/prelabels.jsonl" --provider deepseek
```

The candidate folder was built by copying the 21 member paths listed in `<PRIVATE:R276>/candidates.json`
(`per_k.3`, candidate 3) from `<PRIVATE:R261_CONVERTED>`.

## Residuals

- Not compared with any expert labels (none exist); the label distribution says nothing about
  accuracy. The genre inventory is an unconfirmed draft with placeholder examples.
- Repeat pass (10 items) not run; one run only, so run-to-run stability is unmeasured.
- Per-item token usage and finish reason are not kept by `prelabel`.
