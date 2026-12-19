# MV-132, beside: how steady the two local readers are when the chunk limits move

> **Standing (D-139, D-143):** LLM-built and provisional. Two local models read again; no expert or operator judged a label. It changes nothing in MV-127 and decides nothing.

- **Row and lane:** MV-132, local re-read, lane `R313/A604`, Claude Code CLI, Claude Opus 5.5, pinned base `c99be985b1789b3140a8961949c5073bd5b05145`.
- **Frozen by:** `docs/discovery/mv132-outside-judges-r313.md`, sections 9 to 11, and `experiments/preregistration/d138_outside_judges.json`. No frozen file was changed; `verify-freeze` was ok before the first request.
- **Stored result:** `output/moves/mv132-r313/local.json` (private folder), sha256 `e717103de983b8c2540894d0ab9b56333ec8ab4b123f149538245642d0a69b71`.

**Result: moving the limits by five sentences changes more roles than reading the same request again.** Gemma gives the same role to 206 of 237 sentences with moved limits and to 234 with the same limits. Qwen gives the same role to 218 of 237 with moved limits and to all 237 with the same limits.

## 1. Shares of equal answers

Each share compares a reader with its own first reading in MV-127's round 1, in the present wording (P). Both columns are about the same sentences. The shares are copied from the stored result.

| Reader | Sentences asked | Answered in all three readings | Equal, limits moved | Equal, same limits |
| --- | ---: | ---: | ---: | ---: |
| Gemma | 237 | 237 | 0.869198312236287 | 0.9873417721518988 |
| Qwen | 237 | 237 | 0.919831223628692 | 1.0 |

Every sentence has an answer in all three readings, so the shares may be given (bar 95 %, D-143).

By source, also from the stored result:

| Reader | Source | Sentences asked | Answered in all three readings | Equal, limits moved | Equal, same limits |
| --- | --- | ---: | ---: | ---: | ---: |
| Gemma | arxiv | 193 | 193 | 0.8963730569948186 | 0.9844559585492227 |
| Gemma | gutenberg | 35 | 35 | 0.7142857142857143 | 1.0 |
| Gemma | private | 9 | 9 | 0.8888888888888888 | 1.0 |
| Qwen | arxiv | 193 | 193 | 0.927461139896373 | 1.0 |
| Qwen | gutenberg | 35 | 35 | 0.8857142857142857 | 1.0 |
| Qwen | private | 9 | 9 | 0.8888888888888888 | 1.0 |

The gutenberg sentences come from 7 chunks and the private ones from 1, so these rows are too small to compare sources.

## 2. Which sentences

- MV-127 reads 42 of round 1's 419 chunks twice, 249 sentences. This reading covers 39 of them, 237 sentences.
- The other 3 chunks, 12 sentences, are whole sections of three to five sentences. Their limits cannot move, so the frozen code leaves them out.
- MV-127's own repeat shares (Gemma 0.983, Qwen 0.999) cover three wordings and all 249 sentences. They are not the figures of the last column above.

## 3. The reading

| | Gemma | Qwen |
| --- | ---: | ---: |
| Model and card | `c2.gemma-26b` | `c0.qwen3.8-27b-hq` |
| Requests planned and stored | 60 | 60 |
| Requests sent | 61 | 60 |
| Requests asked more than once | 1 | 0 |
| Asked in parts or unanswered | 0 | 0 |
| Seconds of replies, summed | 99 | 235 |
| Minutes from submission to the end of the command | 9.2 | 4.3 |

- **Cards:** the same as in MV-127's round 1, for both readers.
- **Gemma's one retry** is its first request. It timed out while the model was still being loaded, and the second attempt was answered. That is most of Gemma's time.
- **Qwen did not have to wait.** The queue let this reading share the model that lane A601 was using for MV-127's round 2, so both ran side by side for about 4 minutes. How much this slowed A601 was not measured.

## 4. What this does not show

- **Steadiness is not correctness.** An equal answer can be wrong twice, and a changed one can be better than the first.
- **The cause is not only the neighbours.** With moved limits a sentence also stands at another place in the request, and the request often has another length: 18 of the 39 chunks have two sentences, and each of these was now read in one longer request, with up to 5 sentences before and up to 3 after them.
- **Time is mixed in.** MV-127 read its repeat in the same run as its first reading; this reading came hours later. Qwen also shared its server with lane A601's round 2. No text passes between the two lanes, but the server can compute their requests together, which can change the rounding and so flip a near tie. Single Qwen answers may have changed for that reason, here and in A601's round 2; this was not measured. Gemma shared its model with no other job.
- It is a tenth of the chunks of one round and one wording. Nothing is said about M, C or C2.
- It does not say how far the two readers agree with each other when limits move.
- Sentences of one chunk are not independent, and no interval is given.
- Everything is LLM-built. Nobody judged a label.

## 5. Runs

| Step | Lease | Exit |
| --- | --- | --- |
| `verify-freeze` | `d06e7debf2` | 0 |
| `local --reader gemma` | `8e2c03edca` | 0 |
| `local --reader qwen` | `6d44a42dc3` | 0 |
| unload Gemma | `be571235ea` | 0, left loaded |
| unload Qwen | `4e939a64a7` | 0, left loaded |
| `score-local` | `a3f69029df` | 0 |

Each command was started once. The cost was 0.00 USD, and nothing left this machine.

- **Qwen was left loaded** because other leases name it, lane A601's among them.
- **Gemma was left loaded** by the frozen rule, which counts a lease on either card: a queued job of another project names `c0.gemma-26b`. A few minutes later the model was no longer loaded; this lane did not unload it.
