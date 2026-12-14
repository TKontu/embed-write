# MV-57 · The tool for MV-44's closed labelling, tried on invented text

**A tool, not a labelling (R313/A337, and R313/A339 for the local reader and stretches, 2026-12-14; Claude lanes, D-008).** No request was sent to any model, no corpus text was read, and nothing is decided for MV-44. Row MV-57 of `docs/todo-09-corpus.md`; module `experiments/closed_labelling.py`; tests `tests/test_closed_labelling.py`.

## The commands

```bash
cd <checkout>
PY="env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python"
OUT=output/moves/<folder>   # private, and outside the tracked files
$PY -m experiments.closed_labelling plan --scheme scheme.json --config config.json --sections sections.jsonl --out $OUT
# sends nothing; prints the counts, the first requests a reader and the hash of plan.json
$PY -m experiments.closed_labelling label A --out $OUT   # then, or at the same time, label B
$PY -m experiments.closed_labelling report --out $OUT
```

- A lost request ends `label` with `waiting:`; the same command goes on there and sends no answered request again. Exit 2 is a cap. Every `stopped:` is the planner's.
- `plan` hashes the three files and the code. A later change of any of them is refused, so the gates' numbers are fixed before the first label.
- A cloud reader gets nothing before the hash of `plan.json` stands in a file under `docs/` on origin/main, as last fetched.
- A local reader's `label` runs under a lease on its model, taken by the lane (below); the rule on origin/main is not for it.
- `label` sends the first pass of every task (roles, then each mark), then the requests drawn for gate (6) a second time.

A local reader (R313/A339), behind the gateway on 9292:

```bash
# MODEL is the config's `model`; the gateway's key is LOCAL_LLM_API_KEY, in the environment or the checkout's .env
/work/gpuqueue/bin/gq run -c llm=$MODEL -e <estimate> -n "<row/lane>" -- $PY -m experiments.closed_labelling label A --out $OUT
```

- Before every request `gq status` must show the lane's own lease as granted and on that model; else `refused:`, with nothing sent. The client and the rules are MV-40's, unchanged: only card c0, and never over a leased model. D-103's reading of a card is added, so a model on `a2` does not hold the run up.
- An unreadable status or listing, a leased model on c0 and a lost request end with `waiting:`; the same command goes on there.
- Each line of its journal has the `lease_id`. The tool does not unload the model: the lane does (D-089).
- Two local readers run one after the other, since both need c0.

## The files that come in

`scheme.json`: no category stands in the code.

- `other`: the definition of the role *other*, always asked last. `examples_line`: whether MV-42's line on sentences given as examples stands. `roles` and `marks`: lists in asking order.
- Each category: `name`, `definition`, `test`, `examples` (2 or 3, each with `text`, `doc`, `section`). A mark also has `no`, its no line, and `yes_line`: whether its definition stands above the no line, as MV-42 does for list 2.
- Refused: a missing field, a doubled name (also between a role and a mark), an example whose section is in the list.

`sections.jsonl`: one section a line: `doc`, `section`, `area`, `use` (`main` or `top-up`), `heading`, `paragraphs` (each `text` and `frame`, its sentences in order: the view that MV-42 uses).

- `stretch`, optional: `[first, last]`, places in the section from 0, the last one not included. The prompts still show the whole section, and a mark's neighbours may lie outside the stretch; only the stretch is asked, counted, put in the table and drawn. `sentence` in the table stays the place in the section.
- Two stretches of one section are two lines. Refused: an overlap, or another area, heading or text in the second line. They stand in one fold, as every document does.
- Refused: a field given twice in a line.

`config.json`: `readers`, two, the first is A; and `gates`.

- A reader: `provider` (`minimax`, `deepseek`, `local`, or `loopback` with a `base_url`), `model`, `timeout`, `max_tokens`, `roles_a_request`, `marks_a_request`, `tokens_per_byte`, `price` and `cap_usd` (both or neither; DeepSeek needs them). A `local` one's `model` is an alias that begins with `c0.`.
- The gates, each number without a default:

| Gate of D-093 C | Fields | Holds if |
| --- | --- | --- |
| 3 kappa | `kappa`: `least` | every role and mark has at least this kappa, on the main sentences both readers answered (for marks yes or no) |
| 4 soft labels | `soft`: `most_without` | in every task at most this share of the main sentences has no soft label |
| 6 relabelled | `relabel`: `share`, `least`, `seed` | each reader gave at least this share of the relabelled sentences the same answer twice, in every task; a sentence with a missing answer counts as not the same, and the unanswered count stays in the report; with no sentence answered twice it does not hold, also at a bar of 0 |
| 7 examples | `examples`: `least`, `documents`, `areas`, `seed` | every category has that many sentences that both readers gave it, with top-ups |
| 8 folds | `folds`: `number`, `seed` | every document stands in one fold and every fold has main sentences; a document in two folds is refused |
| 9 audit sample | `audit`: `number`, `seed` | the sample could be drawn (the screen says only that); its reading is a strong model's work |

Gates (1) and (2) are the scheme file and the two journals. Gate (5) needs a person.

## What comes out

In the private folder: `plan.json`, `requests-A.jsonl`, `requests-B.jsonl`, `table.jsonl` (its shape stands in row MV-57), `audit.json` (text, neighbours and both answers) and `report.json`. The screen shows counts and category numbers only.

## The run on invented text

Nine invented sections, three roles and two marks with invented names, two small programs on loopback as readers, one request made to fail. The gates' numbers were invented too.

| | Count |
| --- | --- |
| Sentences | 57: 52 main in 8 sections of 6 documents, 5 top-up in 1 section |
| First requests a reader | 58, and 7 sent a second time for gate (6) |
| Requests sent | A 66 (one lost, then resumed), B 65 |
| Table | 57 lines |
| Gates | all six hold; in another test four of them fail and are named |

A second run (R313/A339), the same sections with a stretch of four sentences in the first one, reader A as `local` against a small program on loopback and an invented `gq status`, reader B as before:

| | Count |
| --- | --- |
| Sentences | 54: 49 main, 5 top-up |
| First requests a reader | 55, and 7 sent a second time for gate (6) |
| Requests sent | A 63 (one lost, then resumed), B 62 |
| Table | 54 lines; all six gates hold |

Both show that the path works. They say nothing about any reader, scheme or bar. No real gateway, lease or model has been used with the tool.

## What MV-44's freeze still has to decide

1. **The scheme:** names, definitions, tests, no lines, order, examples, and the two switches. Examples come from the discovery half (row MV-44). Only their section is checked, not whether another section of their document is labelled.
2. **The readers:** which two, their chunk sizes, reply lengths, prices and caps, and on what reading of D-019 a cloud reader may make training labels. A model behind the local gateway can be used since R313/A339; whether one is, and which, is open.
3. **Sections and size:** the list, and which sections are for top-ups. A line can name a stretch since R313/A339; whether long sections are cut, and how, is open, and the tool cuts nothing itself.
4. **Every number and seed in the table above,** and what happens when a gate is missed: the one revision, a merge, a drop. The tool only says which gate is missed.
5. **Gate (5):** its measure and its slice, and whether a person's mark joins the soft label (D-100).
6. **Whether these choices of the tool stand:**
   - an example of a category is a sentence that *both* readers gave it;
   - a top-up is drawn by seed from the top-up sections, which both readers label in full, and fills the number only, not a lack of documents or areas;
   - an *unsure* gives a mark no soft label, and neither does a missing answer;
   - the part labelled twice is whole requests, sent again word for word, so it shows how steady a reader is on the same request and nothing about other neighbours in it;
   - a request of marks stops at the end of its section, unlike in MV-42;
   - the examples stand after the inventory (roles) and before the line on the reply (marks);
   - the audit sample shows the reader of it both answers;
   - gate (6) divides by all relabelled sentences, so a missing answer counts against the reader: is that the share wanted?
7. **A smoke:** the tool has no stage for it; a list of one section in a folder of its own does it.
8. **Taken from MV-42 without a choice here:** three tries a request, whole answers or none, requests capped at 1.35 times the first ones.
9. **Still open, also for MV-44:**
   - a third reader as the other way to settle a disagreement (D-093 C 4);
   - gate (4)'s own measure: the tool counts only the main sentences without a soft label;
   - whether the two readers are truly different models: only the `model` names of the config tell them apart, the `model` fields of their replies are not compared.
