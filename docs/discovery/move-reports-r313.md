# MV-37 · Whole reports: the local reader's three passes

Step 2, the local half only (R313/A306 and R313/A312, 2026-12-14; Claude lanes, D-008), by row MV-37 of `docs/todo-09-corpus.md` and the record `experiments/preregistration/move_reports.json`. **No reading exists yet.** The cloud half (M and D, about 3.4 million words as sent) is held, so `read` was not run. No agreement was computed, between the passes or with any other reader.

What is stored are labels of one language model, under the old set of moves, with no expert or operator judgment. This page holds counts only; no single label was looked at.

## What ran

L is `c0.qwen4-35b-a3b-iq4` on card c0, one request at a time. It was asked for every mapped sentence of the 16 drawn documents: 4,014 sentences in 181 sections, 879 first requests a pass. Freeze sha256 `f888cc808ab1acbfbeee71c78509c550f5afafb42e029cb4d46798f99932f1c3`, unchanged.

| | Pass 1 | Pass 2 | Pass 3 |
| --- | ---: | ---: | ---: |
| Jobs with an outcome, of 879 | 879 | 879 | 879 |
| Jobs settled at the first reply / after three replies | 872 / 7 | 874 / 5 | 873 / 6 |
| Sentences asked | 4,014 | 4,014 | 4,014 |
| Sentences left unanswered | 11 | 9 | 14 |
| Requests sent | 894 | 889 | 891 |
| Requests lost in transport | 0 | 0 | 0 |
| Requests without a reply because the process was stopped | 1 | 0 | 0 |
| Answers cut off | 0 | 0 | 0 |
| Load numbers | 2, 3, 4 | 4 | 5 |
| Seconds per request, median | 0.485 | 0.468 | 0.480 |
| Seconds per request, 95th percentile | 0.965 | 0.822 | 0.989 |

The seconds leave out the replies that include loading the model: 8.3, 10.4 and 8.9 s in pass 1 and 10.1 s in pass 3. With the smoke, 2,675 requests were sent against the cap of 3,300. No job was sent again after it had an outcome.

## The smoke: was the longest prompt taken whole?

Yes, by the server's own count. The longest prompt has 16,360 words by the freeze. After the smoke the server reported 21,967 prompt tokens and a context of 65,536 tokens, so the count is not below the words and the prompt fits. The answer was full and uncut, in 31.3 s with the loading of the model.

The smoke ran in lane A306. Lane A312 checked its outcome, time and load in the journal. The journal has no field for tokens; the token count and the context size come from the server's status page, in that lane's log.

## Loads, leases and unloads

| Stage | Lease | Load | Outcome |
| --- | --- | ---: | --- |
| Smoke (A306) | `8a6cbfe4f8` | 1 | complete |
| Pass 1, jobs 1 to 227 (A306) | `432215e3fa` | 2 | stopped as waiting: another project's model stood on another card |
| Pass 1, five tries (A306) | `7cc79d1f0a`, `e810440a02`, `3768791b67`, `21cf85745a`, `fe4dcadea3` | none | waiting for the same reason, nothing sent |
| Pass 1, 313 jobs (A306) | `56a6abb3ed` | 3 | stopped by the planner for D-103 |
| Pass 1, the last 339 jobs, and pass 2 (A312) | `9e0928fbcb` | 4 | complete |
| Pass 3, first try (A312) | `192cfb5175` | none | waiting: MV-41's model was still on c0, nothing sent |
| Pass 3 (A312) | `ff3b76979d` | 5 | complete |

The unload command of D-089 ran after every stage that had loaded L, under leases `d5ab76e8ad`, `7c91cca78a`, `52d209eab9`, `1ec2c27cf9` and `c9296a99cf`. Each ended without an error. L is not loaded now.

Lane A312's stages were started through `experiments/card_rule.py` (D-103). Its line "card rule of D-103: move_reports waits only for what may stand on c0" stands in the log of each start. Lane A306's stages were started through the module itself.

## Limits

- **Pass 1 spans three loads, not one.** The two stops above cut it. Pass 2 ran wholly in load 4, so only the last 339 jobs of pass 1 (1,558 sentences) share a load with pass 2. The row's share of the same move in passes 1 and 2 will rest on those sentences alone, and they are the last in the drawn order, not a random part. They lie in 7 of the 16 documents, so S minus that share compares different sets of documents and cannot be put down to the reload. The frozen rule permits the resumption.
- Pass 3 ran wholly in load 5, so every sentence answered in passes 1 and 3 was read in two different loads, as part B asks. The module will still print "one reload"; pass 1 was read in three loads.
- **Sections also used by MV-40** (D-092, choice 5), counted from the two freezes: 14 of the 181 sections stand in its discovery half and were read there, 16 stand in its test half, and none in both.
- The labels are in the old set of moves, which D-092 has put up for replacement.
- One model, one card, one day.

## What is open

The cloud half and then one `read`, or a row that replaces this one; the planner decides. No label of these passes is opened before MV-42 is read.
