# MV-35 · How much of the section the local reader needs

Rule: row MV-35 of `docs/todo-09-corpus.md`. Record: `experiments/preregistration/move_context.json`, reviewed by a strong model (LLM, D-034) before any request (PR #1335). Step 1 built the module and the freeze and sent no request; this note is step 2.

## The run (step 2)

R313/A286, 2026-12-13. **D-023 audit (strong model, LLM-built, one auditor, its own script; leases cd2da7480f and 7403920cff; PR #1337, issuecomment-7677270933): passes with notes, 0 material; 368 values recomputed, 0 differ.** Its three wording notes are taken in below.

**Reading (5), verbatim:** "cannot tell at this size". Its qualifier: "against two cloud language models that saw the whole section, 40 sections of 40 documents, no expert or operator judgment".

**Leads to** (the row's words for this reading): "the planner decides".

**Basis:** labels of three language models. L is the local reader `c0.qwen4-35b-a3b-iq4`, M is MiniMax-M3, D is deepseek-v4-flash. L read each sentence in three arms: S, with the whole section (MV-20's stored arm, not sent again); P, with the heading and the sentence's own paragraph; I, the sentence alone. M and D are MV-20's stored labels, read with the whole section. 926 sentences in 40 sections of 40 documents. No expert or operator judged a label, so these figures are agreement between models, not correctness.

### The main figures

D(X) is the mean of kappa(L in X, M) and kappa(L in X, D) minus the same mean for S, on the sentences answered in all three arms and by M and D. Intervals are 95 %, from 2,000 resamples of whole documents. Figures are rounded to 3 places; the reading was taken from the unrounded ones.

| Figure | Value | 95 % interval | Sentences | Documents | Resamples left out |
| --- | ---: | ---: | ---: | ---: | ---: |
| D(P) | -0.030 | -0.069 to 0.005 | 822 | 40 | 0 |
| D(I) | -0.125 | -0.167 to -0.082 | 822 | 40 | 0 |
| kappa(S, M) | 0.586 | 0.544 to 0.629 | 822 | 40 | 0 |
| kappa(S, D) | 0.656 | 0.615 to 0.695 | 822 | 40 | 0 |
| kappa(P, M) | 0.556 | 0.507 to 0.599 | 822 | 40 | 0 |
| kappa(P, D) | 0.625 | 0.583 to 0.666 | 822 | 40 | 0 |
| kappa(I, M) | 0.481 | 0.435 to 0.528 | 822 | 40 | 0 |
| kappa(I, D) | 0.510 | 0.466 to 0.557 | 822 | 40 | 0 |

Unanswered share, over all 926 sentences:

| Arm | Share | Sentences |
| --- | ---: | ---: |
| S, the section, stored | 0.001 | 1 |
| P, the paragraph | 0.012 | 11 |
| I, the sentence alone | 0.099 | 92 |

How the readings fall, in the row's order:

- (1) needs both arms above 0.10 unanswered; P is at 0.012 and I at 0.099.
- (2) needs the lower end of D(I) above -0.05; it is -0.167. Arm I is under the bar for unanswered sentences by one: 92 are unanswered and 93 would be above 0.10. The reading does not hang on that: with I above the bar, (1) still fails on P and (2) still fails.
- (3) needs the lower end of D(P) above -0.05; it is -0.069.
- (4) needs the upper end of D(P) under -0.05; it is 0.005.
- So (5) holds: the interval of D(P) has the bar inside it.

The whole interval of D(I) lies under -0.05, but the row has no reading for that, so none is taken from it. The main figures leave out the 104 sentences that some arm or cloud reader left unanswered, most of them arm I's.

### Beside, deciding nothing

Each arm against S, on the sentences answered in both, beside L's own changed moves between MV-32's two passes:

| Arm | Sentences | Documents | Kappa with S | 95 % interval | Moves that differ from S | 95 % interval | Resamples left out |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P | 914 | 40 | 0.693 | 0.643 to 0.739 | 0.256 | 0.217 to 0.297 | 0 |
| I | 833 | 40 | 0.533 | 0.488 to 0.579 | 0.393 | 0.349 to 0.432 | 0 |
| MV-32's re-read noise, on other sections | 434 | 22 | | | 0.055 | | |

MV-32's 0.055 is two passes with one prompt in one load of the model. S and the arms here are a day and a load apart, so 0.055 is a floor for the re-read noise inside 0.256 and 0.393, not its size; a re-read after a reload is not measured yet (MV-37).

By the sentence's place in its paragraph ("alone" is a paragraph of one sentence):

| Place | Sentences | Documents | D(P) | 95 % interval | D(I) | 95 % interval | Resamples left out |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| alone | 102 | 29 | -0.158 | -0.298 to -0.019 | -0.192 | -0.288 to -0.098 | 0 |
| first | 195 | 40 | -0.073 | -0.121 to -0.023 | -0.094 | -0.170 to -0.012 | 0 |
| inner | 352 | 39 | 0.030 | -0.013 to 0.068 | -0.125 | -0.185 to -0.068 | 0 |
| last | 173 | 40 | -0.035 | -0.099 to 0.029 | -0.126 | -0.204 to -0.049 | 0 |

The kappas those are made of, with their 95 % intervals:

| Place | kappa(S, M) | kappa(S, D) | kappa(P, M) | kappa(P, D) | kappa(I, M) | kappa(I, D) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| alone | 0.693 (0.537 to 0.807) | 0.663 (0.467 to 0.808) | 0.491 (0.311 to 0.645) | 0.549 (0.365 to 0.694) | 0.446 (0.263 to 0.595) | 0.527 (0.377 to 0.647) |
| first | 0.522 (0.435 to 0.608) | 0.628 (0.552 to 0.696) | 0.507 (0.427 to 0.582) | 0.498 (0.412 to 0.579) | 0.444 (0.364 to 0.524) | 0.517 (0.447 to 0.588) |
| inner | 0.580 (0.522 to 0.635) | 0.675 (0.623 to 0.729) | 0.600 (0.533 to 0.659) | 0.716 (0.657 to 0.771) | 0.506 (0.438 to 0.575) | 0.499 (0.438 to 0.565) |
| last | 0.570 (0.488 to 0.648) | 0.616 (0.541 to 0.690) | 0.517 (0.430 to 0.602) | 0.598 (0.520 to 0.677) | 0.452 (0.361 to 0.540) | 0.481 (0.396 to 0.570) |

Per move, one against the rest, on the 822 sentences of the main figures (no interval):

| Move | D(P) | D(I) | kappa(S, M) | kappa(S, D) | kappa(P, M) | kappa(P, D) | kappa(I, M) | kappa(I, D) | Share in S | Share in P | Share in I |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| apparatus | -0.080 | -0.159 | 0.855 | 0.747 | 0.704 | 0.739 | 0.616 | 0.667 | 0.041 | 0.049 | 0.061 |
| orient | -0.032 | -0.107 | 0.622 | 0.611 | 0.576 | 0.593 | 0.498 | 0.521 | 0.099 | 0.129 | 0.106 |
| describe | -0.022 | -0.124 | 0.609 | 0.643 | 0.591 | 0.617 | 0.498 | 0.506 | 0.268 | 0.288 | 0.219 |
| explain | -0.041 | -0.164 | 0.496 | 0.621 | 0.479 | 0.556 | 0.384 | 0.404 | 0.071 | 0.072 | 0.055 |
| report | -0.026 | -0.081 | 0.570 | 0.706 | 0.534 | 0.689 | 0.534 | 0.580 | 0.192 | 0.163 | 0.187 |
| support | 0.052 | -0.061 | 0.494 | 0.648 | 0.560 | 0.686 | 0.509 | 0.511 | 0.102 | 0.071 | 0.055 |
| qualify | -0.049 | -0.240 | 0.581 | 0.595 | 0.509 | 0.568 | 0.294 | 0.403 | 0.060 | 0.045 | 0.080 |
| conclude | -0.062 | -0.129 | 0.608 | 0.679 | 0.561 | 0.601 | 0.505 | 0.524 | 0.167 | 0.180 | 0.219 |
| other | -0.002 | -0.007 | -0.002 | -0.002 | -0.005 | -0.003 | -0.013 | -0.004 | 0.001 | 0.004 | 0.018 |

Seconds per request and per sentence. "Stamps" are differences of the journal's whole-second stamps; "clock" is the client's own clock, which MV-20 did not store. "First" is the first attempt of a section's first job in that arm; retries of that job count as later. Seconds per sentence are the seconds of all replies, failed attempts included, over the jobs' sentences:

| Arm | Requests | Replies | Sentences | Stamps, per request | Stamps, per sentence | Clock, per request | Clock, per sentence |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S | all | 202 | 926 | 0.693 | 0.151 | not stored | not stored |
| S | first | 40 | 200 | 1.375 | 0.275 | not stored | not stored |
| S | later | 162 | 726 | 0.525 | 0.117 | not stored | not stored |
| P | all | 382 | 926 | 0.380 | 0.157 | 0.296 | 0.122 |
| P | first | 40 | 108 | 0.500 | 0.185 | 0.313 | 0.116 |
| P | later | 342 | 818 | 0.365 | 0.153 | 0.294 | 0.123 |
| I | all | 1,110 | 926 | 0.296 | 0.355 | 0.241 | 0.289 |
| I | first | 40 | 40 | 0.300 | 0.300 | 0.198 | 0.198 |
| I | later | 1,070 | 886 | 0.296 | 0.358 | 0.243 | 0.293 |

Each arm against MV-33's marks: no figure. When this ran, MV-33's folder and the review server's answer store held no marks for its page.

### Limits

Verbatim from the record: "the reference readers saw the whole section, so a reader with less context that is equally right can still agree less: the bar is one-sided on purpose and MV-33's marks are the only cure; arm I differs from S in two things at once, the context and one sentence per request instead of five, and the row cannot part them; S was read once, a day earlier, and the gateway's own variation (MV-32's second pass) is inside every difference; 40 sections, one per document; seconds are whole-second stamps on a shared machine."

Notes of the review of step 1 (PR #1335), which also bear on the figures:

- The instructions are MV-20's in both arms, also their opening, which says that a heading and the full text of a section follow. That is untrue for P and I, and a loss may come from it.
- One of the 926 sentences runs over a paragraph break. It stands whole in arm P, as in S and I, so its end is text of the next paragraph.
- P and I use a stricter reply rule than arm S: a reply with a numbered line outside the items asked for is no answer. It can only add unanswered sentences to P and I.
- The whole prompt averages about 636 words in I and 758 in P, because the instructions and the inventory are the same in every request. The row's "a few dozen words" is the sentence's share alone.

### Requests and provenance

| Arm | First requests | Requests | Replies | Failed attempts | Failed jobs | Unanswered sentences | Length cuts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| smoke, P | 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| smoke, I | 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| P | 360 | 382 | 382 | 33 | 11 | 11 | 0 |
| I | 926 | 1,110 | 1,110 | 276 | 92 | 92 | 0 |
| All | 1,288 | 1,494 | 1,494 | 309 | 103 | 103 | 0 |

A failed attempt is a reply that gave no full answer; a failed job is one whose three replies all gave no full answer, and its sentences are unanswered. Every job was either answered in full by its first reply or failed all three times, so no retry repaired anything. The journal keeps labels and not replies, so why those replies were no full answer cannot be told from it. What the journal does show: all 103 failed jobs asked for one sentence. In P, 11 of the 129 one-sentence chunks failed and none of the 231 chunks of two to five; in I, 92 of 926. Of the 129 sentences asked alone in both arms, none is unanswered in both. In this run the unanswered share goes with the one-sentence request, which the row cannot part from the context. No request was lost in transport. The cap is 1,900 attempts.

Every start, in UTC; none waited for the card:

| Stage | Start | End | Lease | Outcome |
| --- | --- | --- | --- | --- |
| `smoke` | 17:23:31 | 17:23:52 | 588481b5dc | complete, one full answer per arm |
| `local` | 17:23:59 | 17:34:06 | 1092c77653 | complete |
| unload of the model (D-089) | 17:34:24 | 17:34:31 | e0b242e72d | `OK`; a few seconds later `gq status` no longer listed the model |
| `read` | 17:34:45 | 17:35:08 | 0230f496f8 (`cpu:2`) | complete, run once |

- The leases of `smoke`, `local` and the unload claim `llm=c0.qwen4-35b-a3b-iq4`. The smoke's first reply took 18.265 s with the loading of the model; the smoke is not in the figures of time.
- Commit: a00e03f91ed6eec963d9f59c6c6da3409aaf53c7, worktree clean; module sha256 as in the record.
- `read`: threads capped at 2 (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`), numpy 2.5.5. `smoke` and `local` set no cap; they compute no figure.
- Private output in `output/moves/mv35-r313/`, sha256:

```
freeze.json    271b01248985b2480fc1b865569b03ee5fe4cb46a26b97b7ebf7faf7d40a0ae9
requests.jsonl ed1d5941bcfc773c7c738c2508bae7772bc387ee3eda490979e826aa894351a0
results.json   3a61ae416a48039317a063fdfb895d3d6bbaa3468d0d3f062bda1bdc771fbb41
```
