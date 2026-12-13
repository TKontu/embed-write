# MV-32 · The local reader on sections it had not read, and read twice

Rule: row MV-32 of `docs/todo-09-corpus.md`. Record: `experiments/preregistration/move_local.json`, reviewed before any request (PR #1316). Step 1 built the module and the freeze and sent no request; this note is step 2.

## The run (step 2)

R313/A277, 2026-12-13. **D-023 audit passed with notes, 0 material** (strong model, LLM-built; PR #1333, issuecomment-7676235818; the notes are under MV-32's `done` line).

**Reading (2), verbatim:** "the local reader holds on sections it had not read". Its qualifier: "on labels of three language models, 76 sections of 22 documents, no expert or operator judgment".

**Basis:** labels of three language models. L is the local reader `c0.qwen4-35b-a3b-iq4`, M is MiniMax-M3, D is deepseek-v4-flash; the labels of M and D are MV-27's stored arm O. 1,531 sentences in 76 sections of 22 documents. No expert or operator judged a label, so these figures are agreement between models, not correctness.

**Leads to** (the row's words for this reading): "one row that reads whole reports with L and shows, for one report, where its notes can be trusted: the sentences on which its two passes or a cloud reader differ".

### The main figures

From pass 1 only, on the sentences all three answered. Intervals are 95 %, from 2,000 resamples of whole documents. Figures are rounded to 3 places; the reading was taken from the unrounded ones.

| Figure | Value | 95 % interval | Sentences | Documents | Resamples left out |
| --- | ---: | ---: | ---: | ---: | ---: |
| kappa(L, M) | 0.635 | 0.583 to 0.693 | 1,525 | 22 | 0 |
| kappa(L, D) | 0.707 | 0.664 to 0.751 | 1,525 | 22 | 0 |
| kappa(M, D) | 0.671 | 0.627 to 0.717 | 1,525 | 22 | 0 |
| G, the mean of the first two minus the third | 0.000 | -0.030 to 0.026 | 1,525 | 22 | 0 |

Reading (1) needs an unanswered share above 0.10. L left 0.004 unanswered in pass 1 (6 of 1,531 sentences, in two requests that gave no full answer in three attempts). Reading (2) needs the lower ends of kappa(L, M) and kappa(L, D) above 0.40 and the lower end of G above -0.15; they are 0.583, 0.664 and -0.030, so it holds. Without the 0.55 point bar, reading (2) can hold at a lower point kappa than MV-20 asked. G's bar is what stops L falling behind the cloud pair.

### Beside, deciding nothing

L against its re-read, on the sentences of the 22 sections answered in both passes:

| Sections | Sentences | Documents | Kappa | 95 % interval | Same move twice | 95 % interval | Resamples left out |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all | 434 | 22 | 0.933 | 0.895 to 0.970 | 0.945 | 0.914 to 0.976 | 0 |
| same start | 434 | 22 | 0.933 | 0.895 to 0.970 | 0.945 | 0.914 to 0.976 | 0 |
| different starts | 0 | 0 | no sentence | | no sentence | | 2,000 |

Both passes ran in one start, so nothing here says what a later start does to the labels. On the 434 of these sentences that D answered too, L's kappa with its re-read is 0.933, beside 0.674 for kappa(L, D).

Per move, one against the rest, on the sentences of the main figures (no interval):

| Move | kappa(L, M) | kappa(L, D) | kappa(M, D) | L's share |
| --- | ---: | ---: | ---: | ---: |
| apparatus | 0.892 | 0.862 | 0.844 | 0.046 |
| orient | 0.605 | 0.681 | 0.684 | 0.100 |
| describe | 0.714 | 0.719 | 0.691 | 0.287 |
| explain | 0.546 | 0.672 | 0.651 | 0.068 |
| report | 0.632 | 0.715 | 0.660 | 0.210 |
| support | 0.490 | 0.657 | 0.544 | 0.092 |
| qualify | 0.516 | 0.713 | 0.551 | 0.049 |
| conclude | 0.628 | 0.689 | 0.744 | 0.145 |
| other | 0.418 | 0.285 | 0.142 | 0.004 |

What L said where M and D agree (1,121 sentences; L gave the same move on 960). Rows are the move of M and D, columns L's:

| M and D | apparatus | orient | describe | explain | report | support | qualify | conclude | other | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| apparatus | 57 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 60 |
| orient | 1 | 63 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 65 |
| describe | 0 | 20 | 326 | 1 | 9 | 8 | 1 | 6 | 0 | 371 |
| explain | 0 | 0 | 11 | 76 | 7 | 4 | 0 | 16 | 0 | 114 |
| report | 0 | 5 | 12 | 3 | 247 | 17 | 1 | 15 | 1 | 301 |
| support | 1 | 0 | 1 | 0 | 2 | 50 | 1 | 1 | 0 | 56 |
| qualify | 0 | 0 | 2 | 1 | 3 | 0 | 32 | 2 | 0 | 40 |
| conclude | 0 | 0 | 1 | 0 | 0 | 2 | 2 | 108 | 0 | 113 |
| other | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |

G with each document left out in turn (a point figure; documents are numbered in the figure's order):

| Document left out | Sentences kept | G |
| ---: | ---: | ---: |
| 1 | 1,495 | -0.002 |
| 2 | 1,493 | 0.001 |
| 3 | 1,435 | 0.000 |
| 4 | 1,496 | -0.001 |
| 5 | 1,459 | 0.007 |
| 6 | 1,506 | 0.000 |
| 7 | 1,514 | 0.002 |
| 8 | 1,459 | 0.000 |
| 9 | 1,419 | -0.004 |
| 10 | 1,383 | -0.002 |
| 11 | 1,439 | 0.001 |
| 12 | 1,462 | 0.005 |
| 13 | 1,409 | -0.004 |
| 14 | 1,428 | -0.001 |
| 15 | 1,472 | 0.003 |
| 16 | 1,510 | 0.003 |
| 17 | 1,410 | -0.005 |
| 18 | 1,408 | -0.003 |
| 19 | 1,378 | 0.007 |
| 20 | 1,503 | -0.001 |
| 21 | 1,429 | 0.002 |
| 22 | 1,518 | 0.000 |

Time, over the 440 replies of both passes: mean 0.688 s a request, median 0.579 s, longest 3.165 s. Pass 1 took 5.280 s per 1,000 words of section text (45,500 words). The smoke's one reply took 42.495 s with the loading of the model, and is not in these figures.

### Limits, verbatim from the record

"three language models can share a wrong move; 22 documents, nine of them with one or two eligible sections; the re-read repeats the same prompt at temperature 0, so it measures the gateway's own variation, reloads of the model included, and not a reader's care; the operator's view of the notes is D-084's and is not asked again here."

### Requests and provenance

| Arm | First requests | Requests | Replies | Failed jobs | Length cuts |
| --- | ---: | ---: | ---: | ---: | ---: |
| smoke | 1 | 1 | 1 | 0 | 0 |
| pass 1 | 337 | 341 | 341 | 2 | 0 |
| pass 2, the re-read | 97 | 99 | 99 | 1 | 0 |
| All | 435 | 441 | 441 | 3 | 0 |

A failed job is one whose three replies gave no full answer; all its sentences are unanswered. The six requests beyond the first ones are the second and third attempts of the three failed jobs. The journal keeps labels and not replies, so why those replies were no full answer cannot be told from it. No request was lost in transport. The cap is 560 attempts.

Every start, in UTC. Each `waiting:` line came before any request was sent and cost nothing:

| Stage | Start | End | Lease | Outcome |
| --- | --- | --- | --- | --- |
| `smoke` 1 | 10:50:58 | 10:51:02 | b24d60f101 | `waiting: card occupied or not loaded` |
| `smoke` 2 | 11:06:08 | 11:10:59 | 5be26deff3 | `waiting: card occupied or not loaded` |
| `smoke` 3 | 11:21:18 | 11:52:45 | b0d4ca0782 | `waiting: card occupied or not loaded` |
| `smoke` 4 | 11:52:45 | 12:01:40 | dafe346274 | cancelled by the executor in the queue, never granted |
| `smoke` 5 | 12:07:50 | 13:16:24 | ac1c8aa933 | `waiting: card occupied or not loaded` |
| `smoke` 6 | 13:31:29 | 15:46:04 | 630e8aa77d | `waiting: card occupied or not loaded` |
| `smoke` 7 | 16:01:09 | 16:01:16 | c2b6a0091e | `waiting: card occupied or not loaded` |
| `smoke` 8 | 16:16:21 | 16:17:08 | cc82db8872 | complete |
| `local` 1 | 16:17:21 | 16:23:05 | baea3debe2 | complete |
| `read` | 16:23:19 | by 16:29:31, queue included | be4b086837 (`cpu:2`) | complete, run once |

- The leases of `smoke` and `local` claim `llm=c0.qwen4-35b-a3b-iq4`. The seven starts that waited or were cancelled touched no model. The smoke that ran loaded L; the module sends only when L is loaded, the card is free or nothing but `c0.muse-glimmer` stands on it (D-083), and it does not record which of these it found.
- A slip of the executor: `smoke` 4 was started at once after a `waiting:` line, not 15 minutes later as the packet asks. It was cancelled while it was still queued, before the module ran, and the next start kept the 15 minutes.
- Commit: 56c68e88620e485859dca085cdb071e5e663fdd6, worktree clean; module sha256 as in the record.
- `read`: threads capped at 2 (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`), numpy 2.5.5. `smoke` and `local` set no cap; they compute no figure.
- Private output in `output/moves/mv32-r313/`, sha256:

```
freeze.json    313a8d9b05b1abc6d7dc42f07450b4c9d07547d318bfb7e4a0abacb494d18a92
requests.jsonl 48b2d97aa607630712a4f7e9d40a70d680dda9e627c2b906dd768ebd9771cf3b
results.json   c7d761ca1c4710edf477a035f1d40d96655331a6525485efa820c0b0951079c6
```
