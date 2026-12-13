# Live move labelling at low compute: evaluation of seven ideas (R313, part 243)

2026-12-13. Written by a strong-model session (LLM-built) for the operator's request recorded in part 243 of `docs/todo.md`. **Audited and corrected (PR #1317): one auditor, LLM-built, who wrote none of it; about 213 values recomputed with the auditor's own script, 0 differ; verdict needs-fix, 7 material findings and 8 notes, all applied here and in the rows.** The decision and the rows it led to stand in `docs/decisions.md` (D-086) and `docs/todo-09-corpus.md` (MV-33 to MV-35); this document decides nothing itself. No request was sent to any model, local or cloud. Every label behind every figure is a language model's unless the line says "the operator". No expert judged anything.

## Summary for the operator

You asked how to make the sentence-move labels more precise with embeddings or a local model, without more compute than live editing allows. The short answer has three parts.

**1. Precision has never been measured, so no idea can be shown to raise it yet.** Every figure since MV-20 says how often language models agree with each other. Your one judgment (D-084) was an overall "good and right" on three sections with the notes in view. Six of the seven ideas optimise towards the models' labels. If those are wrong one time in three, a faster copy of them is not progress. One sitting of about 45 to 60 minutes (about 3,100 words to read and about 150 choices among nine options; an estimate, not measured), in which you pick the move for each highlighted sentence without seeing any model's answer, would put a real number on it (within about 8 points either way) and, if the difference is large (about 30 points), would probably say whether the labels are right where the models agree and less so where they differ. I recommend it first, and I know marks are scarce: this one prices the whole line of work.

**2. On this machine compute is not the problem; the reader is already close to live.** MV-20's journal shows the local model labelling 926 sentences in 149 seconds: about 0.16 s a sentence, 1.4 s for the first request of a section and 0.5 s for the next ones. A 600-sentence report would take under two minutes in the background, and an edited sentence about one to three seconds (both inferred from one run with whole-second stamps). What costs compute is (a) sending the whole section with every request, and (b) the 24 GB graphics card the model needs. So the useful compute question is how little context the reader needs (the sentence, its paragraph or the section). That decides what an edit invalidates, how long each prompt is, and whether a smaller machine has any chance. It is one cheap local run.

**3. The embedding probe cannot label, but it may be able to warn.** As a labeller it fails at every setting I tried on the stored data: it reaches 90 % agreement with the models' agreed labels on only 5 % of sentences, and mixing its labels in lowers agreement at every share. That stays closed (D-085). But where the probe's guess equals the local reader's label, the reader matches the two cloud models' agreed move 93 % of the time; where it differs, 68 %. That would give an "unsettled" mark for almost no compute and without any cloud model. I saw this after the fact on sections already used, so it needs one frozen check on fresh sections, and a short decision (D-086) that amends D-085 to allow this one test.

**Not recommended:** smoothing neighbouring labels (it lowers agreement in every variant: labels change between neighbours in six gaps of ten, so smoothing erases real changes); a probe on "contextual" vectors (the same kind of instrument D-085 closed, never tested with context and dropped by choice: even its pass bar would be far below what can be shown); a cascade where the probe's label stands. **Later, and only if needed:** training a small model on the reader's labels. It is the one route to instant labels on a machine without the graphics card, it costs a new training dependency, and it is unlikely to be better than its teacher, and cannot be shown to be without person-made labels, which is why the teacher's precision comes first.

**One thing only you can say:** which machine the product must run on. If a 24 GB card can be assumed, the local reader is live enough and the small model is not needed. If not, it becomes the main line. The documents leave this open (D-085).

Rows: **MV-33** (the gold page, `[A→H]`), **MV-34** (the warning flag, no request), **MV-35** (how much context the reader needs, local requests only). MV-32 goes on unchanged; MV-34 needs its labels and MV-35 its reading.

## Ranking

Gain is on precision unless said otherwise. "Measured" means a figure of this project, always language models against language models; "guessed" is my estimate.

| Rank | Idea | What it can improve | Expected gain | Compute | Evidence | Verdict |
| ---: | --- | --- | --- | --- | --- | --- |
| 1 | 7, a person-labelled gold set | Nothing by itself; makes precision measurable and sets what may be shown | The only source of a precision figure; overall within about ±0.08, per move not usable | None; about 45 to 60 min of the operator | No person-made label exists | **Row MV-33** |
| 2 | 4, incremental processing, with the paragraph request of idea 5 | Compute and steadiness, not precision | Per edit from a section (about 3.4 s here, inferred) to one request (0.5 to 1.4 s); shorter prompts | Negative (saves); one local run of about 1,300 requests to decide the cache key | Timing measured; context need not measured | **Row MV-35** |
| 3 | 2, abstention, with the probe as a warning on the reader's label, never as labeller | Precision of what is shown, at the price of coverage | Post hoc: agreement with the cloud readers' agreed move 0.793 to 0.930 on the 46 % unflagged | One embedding per sentence, which the fast layer needs anyway | Measured post hoc on MV-20's sections; needs a fresh check | **Row MV-34**, D-086 |
| 4 | 5, the model scores the label set in one pass | A confidence from the reader itself; a little time | Guessed: a second warning signal; time gain small, since a warm request already takes 0.5 s | Lower or equal; needs log-probabilities from the gateway | None in this project | Later, as a second flag if MV-34 reads against the probe |
| 5 | 1, distil into a small CPU classifier (fine-tuned small encoder, with context from idea 3) | Latency and hardware, not precision: it is bounded by its teacher | Guessed: kappa 0.50 to 0.60 against agreed labels, below the reader's 0.749 | Milliseconds per sentence on CPU; training on a GPU; a new dependency | Only the frozen-vector linear probe is measured (0.406) | After the operator's answer on the machine; MV-33 says whether the teacher is worth copying |
| 6 | 3, contextual embeddings as a linear head on the stored vectors | (labels) | Guessed: +0.02 to +0.06 kappa, still under 0.50 | Negligible | Not tested by MV-31; closed by D-086 item 1, a choice | Dropped as a labeller |
| 7 | 6, smoothing over neighbouring labels | (labels) | Negative: every variant lowers agreement by 0.02 to 0.08 kappa | Negligible | Measured post hoc | Dropped |
| – | 2 as written, the probe's label stands where it is confident | (compute) | Negative: lowers agreement at every share | Saves under a third of the requests | Measured post hoc | Dropped; closed by D-085 item (2) |

## 1. What "live" must mean

What the documents say:

| Quantity | Target | Source | Measured? |
| --- | --- | --- | --- |
| Fast layer | "Milliseconds, runs on every edit" | `docs/architecture.md` §5.5 | No |
| Fast-layer signals after a one-sentence edit, warm | Under 100 ms end to end | `docs/todo-02-embedding.md` (acceptance line), `docs/todo-04-analysis.md` LY-01 | No; LY-01 is open |
| A classifier head | Under 5 ms per sentence | `docs/todo-04-analysis.md` PT-05 | No; open |
| Slow layer | "Seconds, runs in parallel", cached by content hash and context hash; a result for changed text is discarded | architecture §5.5 | No |
| What may be shown | Disagreement of fast against slow at most 10 %: show provisional; above 30 %: hide until confirmed | architecture, gate G-04 | No; what disagreement means for moves is open |
| Where it runs | The user's own machine; remote models opt-in per session | I9 | – |
| Local language model | On a GPU, never CPU only | D-019, D-063 | The reader runs on a 24 GB card with part of the model in main memory |
| Which machine | Not decided | D-085, "What it does not say" | – |
| Typing | A keystroke within one frame (16.7 ms) with overlays on, 100,000 words | editor rows EP-01, IA-03 (synthetic text, stub analysis) | Yes, p95 13 to 18 ms |
| Opening | 5,000 ms for 100,000 words (editor only, no analysis) | FP-03's rule | Yes, 1,427 ms |

Measured compute of the instruments (this project's own figures):

- **Local reader L** (`c0.qwen4-35b-a3b-iq4`, hybrid CPU and one 24 GB card; MV-20's journal, 200 jobs of 5 sentences with the whole section in the prompt, whole-second stamps): mean 0.70 s per request, 149 s wall for 926 sentences, so about 0.16 s per sentence. The first request of a section takes 1.38 s on average (40 requests), later ones 0.50 to 0.57 s (160 requests). Inferred, not checked in the gateway's settings: the server reuses the section text it has already processed. Section length hardly matters: 0.67 s per request in sections of 30 or more sentences, 0.76 s in sections of 15 or fewer.
- **BGE-M3 on CPU**: 6.45 s per 100 short sentences in bulk, peak 1,862 MiB (`docs/todo-02-embedding.md`), so about 65 ms per sentence; one sentence alone is not measured. The embedder is fixed to the CPU provider today.
- **Linear head on a stored vector**: a product of 1,024 by 8 numbers; microseconds (inferred).

**My proposal where the documents are silent** (to be confirmed or changed; nothing above states these):

1. *Reference machine A*: as measured, one 24 GB card. *Machine B*: no usable GPU. Targets are stated for A; for B see point 6.
2. *After an edit*: within 100 ms the edited sentence's old note is withdrawn or shown as stale. This needs no model, only the hash. Within 3 s of a typing pause the reader's note for the edited sentence is back. Notes of unedited sentences do not change unless their cache key changed (MV-35 decides the key).
3. *On opening*: every sentence whose key is in the cache has its note at once. A cold 20-page report (about 600 sentences) has the visible section within 5 s and the whole within 2 minutes, in the background, with the editor usable throughout. At 0.16 s per sentence the whole takes about 100 s on machine A (inferred from MV-20's journal).
4. *Memory*: outside the language model, at most 2 GB (BGE-M3's measured peak is 1.86 GB). The model's own memory is machine A's as it is.
5. *What is shown*: until a person-made figure exists, G-04's bars are read against the gold set of MV-33 rather than against another model.
6. *Machine B*: no figure exists. A model of this size on CPU alone is, by my guess, tens of seconds per request with a section-long prompt, which is not live. On B the choices are cached notes only, a small distilled classifier (idea 1), or a smaller model; each needs its own measurement. This is why the machine is the operator's question.

## 2. The seven ideas against the measured results

Reference figures used throughout, all LLM-on-LLM:

- MV-20 (926 sentences, 40 sections, 40 documents; L local, M MiniMax-M3, D deepseek-v4-flash): kappa(L, M) 0.583, kappa(L, D) 0.653, kappa(M, D) 0.680; raw agreement 65 %, 71 %, 74 %. M against its own re-read 0.764 (257 sentences).
- MV-31 (3,063 sentences on which M and D agree, of 4,153 in 48 documents, documents held out): the linear probe on the sentence's stored vector reaches kappa 0.406 [0.378, 0.431] against the agreed label, 0.424 with place and length added; place and length alone 0.055. Against one reader on all sentences: 0.343 (M), 0.362 (D), where M and D reach 0.687.
- My recomputation on MV-20's sections (post hoc, this document): against the move M and D agree on (681 sentences), L gives the same move on 79.3 % (kappa 0.749). All three models give the same move on 58.3 % of the 926.

### Idea 7. A small person-labelled gold set

- **For:** there is no person-made label of a sentence move anywhere in the project. D-084 is one overall impression of three short sections, agreed sentences only, notes in view, no blind control. Every bar from MV-20 to MV-32 is agreement between models, and MV-31's own limits say "both readers are language models and can agree on a wrong move". Ideas 1, 2, 3, 5 and 6 are all trained on, tuned on or scored against those labels.
- **Against:** the operator's marks are scarce. Fifteen are owed on OP-01, and MV-22's three questions were answered with one overall comment. One marker, whose own steadiness is not known. A blind choice among eight moves is harder than judging a shown note, so the match rate understates how acceptable the notes are.
- **What 150 sentences can and cannot show** (95 % Wilson intervals; the second figure widens for sentences sharing a section, with a design effect of 1.4, which is what whole documents cost on MV-20's agreement figures: 1.35 to 1.59):

| Sentences | If the true rate is 0.70 | If 0.80 | With design effect 1.4, at 0.80 |
| ---: | --- | --- | --- |
| 60 | 0.58 to 0.80 | 0.68 to 0.88 | 0.65 to 0.89 |
| 100 | 0.60 to 0.78 | 0.71 to 0.87 | 0.70 to 0.88 |
| 150 | 0.62 to 0.77 | 0.73 to 0.86 | 0.72 to 0.87 |
| 300 | 0.65 to 0.75 | 0.75 to 0.84 | 0.74 to 0.85 |

  Per move at 150 sentences, with L's shares on MV-20 (describe 26 %, report 18 %, conclude 17 %, orient 11 %, support 10 %, explain 7 %, qualify 7 %, apparatus 4 %) and a true rate of 0.70: describe (39 sentences) 0.54 to 0.81; report or conclude (26, 27) 0.50 to 0.84; orient or support (16, 15) 0.42 to 0.86; explain or qualify (11, 10) 0.40 to 0.90; apparatus (6) 0.30 to 0.90. **Per-move precision cannot be read from 150 sentences.** Two halves of about 75 show a difference of 0.14 only half the time; a difference of 0.30 is found in 5 to 8 runs of 10 (simulated by the audit with the row's own rule and 7 to 10 sections).
- **So what it is good for:** one overall figure within about ±0.08; whether notes are right where the three models agree and clearly less right elsewhere, if that difference is large; a check that the labels every other idea is trained on are worth copying. It is not good for per-move figures, for tuning a threshold finely, or for telling two systems apart that differ by under 10 points.
- **Why 150 and not fewer or more:** at 60 the overall interval would span 0.20 and the two halves could hardly be separated at all; 300 buys three points overall for twice the time. The page takes whole sections, so the reading is done once per section. The first draft's rule (sections of at most 20 sentences) left only 5 sections and 78 sentences once MV-22's cleanliness conditions were applied; the audit found this, my recount agrees, and the row now takes 7 sections of any length, 152 sentences, two of them over 30 sentences.
- **Compute:** none. **Depends on:** nothing; MV-20's sections hold L's, M's and D's labels already. **Main way it fails:** it is not marked, or is answered again with an overall comment. The row therefore reads from 100 sentences on and can be marked in two sittings. The time, 45 to 60 minutes, is an estimate: each choice needs its bubble opened first.

### Idea 4. Incremental processing (cache by sentence hash, re-label the edited sentence and its neighbours)

- **What exists** (code reading in this round, nothing run): the parts are built and tested, and none is called by a running path. Sentence keys are `<block id>:<hash of the sentence text>`, in JavaScript and Python. The dirty set after an edit is the changed node and its ancestors, never its neighbours. There is a slow-layer cache keyed by (content hash, context hash) where the context is whatever the caller passes (`analysis/slow_cache.py`, `analysis/slow_path.py`), a staleness guard and a debouncer. Missing: a sentence-level diff, a neighbour window, a label cache for the fast layer, a service handler with a model behind it, and any wiring from results to the editor. The demo shows move notes from static files indexed by block number, with no hash check. Three splitters exist (two regex ones in JavaScript, PySBD in Python, the one the corpus labels were made with), and the JavaScript and Python hashes differ (blake3 of normalised text against sha256 of raw text). Open rows: LY-01, IR-03, IR-04.
- **For:** on this machine a whole section re-read costs about 3.4 s (inferred: 1.4 s plus four later requests at 0.5 s for a median section of 21.5 sentences), one request about 0.5 to 1.4 s. With a cache, opening a known document costs nothing.
- **Against, and the real question:** the reader's label is conditioned on the whole section. A cache keyed by the sentence's text alone serves a label made in an older context; a key that includes the section makes every edit invalidate the whole section. "The edited sentence and its neighbours" is a guess between the two that nothing measured supports. What is measured: cloud readers agreed about as much on isolated sentences (MV-09, kappa(M, D) 0.652 on 590 sentences) as with the section in view (MV-20, 0.680 on 926), on different sentences, not paired; MV-20's audit says the run "does not show that section context is used or helps". Re-reading also moves labels by itself: M against its own re-read is 0.764, and MV-27's two arms differ on 17 % to 23 % of sentences per reader with the cause unknown. So re-labelling unedited neighbours after every edit would make notes flicker for no reason a user can see. L's own re-read on the corrected display is not measured; MV-32's second pass will give it.
- **Expected gain:** compute per edit down by the ratio of section to window, and steadier notes. No precision gain. **Compute:** saves. **Depends on:** how much context L needs (row MV-35); one splitter and one hash on both sides (engineering); MV-32 not reading against L. **Main way it fails:** L needs the section, and then the choice is 3 to 4 s per edit on machine A or stale notes.

### Idea 2. A cascade with calibrated abstention

Two different things hide in this idea, and the figures separate them. All of the following is post hoc, from `experiments/live_labelling_look.py`, which refits MV-31's arms with its folds and reads their probabilities.

**(a) The probe's label stands where it is confident, the rest goes to the model.** Against.

| Share of the agreed sentences the probe keeps (most confident first) | Its agreement with the agreed move | Kappa |
| ---: | ---: | ---: |
| 5 % | 0.895 | 0.853 |
| 10 % | 0.824 | 0.761 |
| 20 % | 0.788 [0.749, 0.825] | 0.716 |
| 30 % | 0.743 [0.709, 0.780] | 0.662 |
| 50 % | 0.660 | 0.560 |
| 100 % | 0.528 | 0.406 |

  (Arm B; 3,063 sentences M and D agree on, 48 documents, documents held out; intervals from 2,000 document resamples.) The probe reaches 0.90 on 4.8 % of sentences, 0.80 on 17.5 %, 0.70 on 38 %. Arm C: 4.9 %, 19 %, 42 %. It is badly overconfident: mean stated confidence 0.755 against 0.528 right; among sentences it gives 0.9 or more (34 % of all) it is right on 72 %. Recalibration would correct the stated numbers and hardly the order, so the table would stand. These are the easier sentences; on all 4,105 with a move from both readers the most confident 30 % equal M on 66 % and D on 65 %. The probe's confidence does not find the sentences on which the readers differ (AUC 0.554). On MV-20's sections, replacing L's label by the probe's on the probe's most confident 10 %, 20 %, 30 %, 50 % lowers kappa with D from 0.652 to 0.644, 0.629, 0.602, 0.543 (with M from 0.582 to 0.570, 0.568, 0.544, 0.497). And the saving is small where the reader is fast: under a third of requests at best. By G-04's own bars the probe's notes would be hidden at every share above about 38 %.

**(b) The probe only warns: the reader's label is shown as settled or unsettled; the probe gives no label.** For, post hoc.

| MV-20's sections, L's label against | Where the probe's top move equals L's | Where it differs |
| --- | ---: | ---: |
| The move M and D agree on (681 sentences) | 0.930 (315 sentences) | 0.675 (366) |
| D, all 926 sentences | 0.848 | 0.612 |
| M, all 926 sentences | 0.801 | 0.542 |

  The probe equals L on 41.8 % of all sentences. Ranking L's labels by the probability the probe gives them: AUC 0.708 for "L equals D", 0.698 for "L equals M". Flagging the 30 % of L's labels the probe likes least catches half of the sentences where L and D differ. **Limits:** seen after the fact, one draw; the probe was fitted on M's and D's agreed labels, so it partly measures closeness to the cloud readers' taste, which is also the reference; part of the effect may be that L is less reliable on some moves (where L says support, orient, qualify or conclude, both cloud readers gave that move in 35 % to 50 % of cases, against 67 % to 71 % for describe, report, explain and apparatus), which a rule per move would capture without any probe; more than half of all sentences would carry the unsettled mark. Whether a person finds the unflagged notes more right is unknown.
- **Expected gain:** on the notes shown as settled, agreement with the cloud readers' agreed move from about 0.79 to about 0.93 at 46 % coverage (measured post hoc; I expect less on fresh sections). **Compute:** one BGE-M3 vector per sentence, about 65 ms on CPU in bulk, which the fast layer needs for its other signals, plus a running mean vector of the document. **Depends on:** D-086 (below); MV-32's labels for a fresh check; MV-33 to say whether it holds against a person. **Main way it fails:** the gain is only L's per-move differences, or it shrinks on fresh sections.

Other warning signals that need no cloud reader, none measured yet: L's two reads differing (MV-32's second pass will show how often, on 439 sentences), and L's own probability for its label (idea 5).

### Idea 5. The model scores the fixed label set in one pass, or classifies a paragraph at once

- **A paragraph at once, one label per sentence:** already measured as harmless for the cloud readers. MV-28's arm S sent one paragraph per request and M and D agreed at kappa 0.686 on the sentences' moves (1,696 sentences, 37 documents), beside 0.680 for longer lists (MV-20). L already labels five sentences per request. **The model marks groups itself:** measured and worse: MV-28's arm G, kappa 0.552 against 0.686 on the moves (difference -0.133 [-0.169, -0.098]) and 0.417 against 0.619 on where a move ends.
- **Scoring instead of generating:** nothing in the project measures it. A warm request takes about 0.5 s for five labels, so little time is left to win on machine A; scoring one sentence per pass would need five passes where one is sent now. What it would add is a probability from the reader itself, a natural warning signal. Not known: whether the gateway returns log-probabilities for this model, and whether the model spends tokens before its answer (its reply budget is 16,384 tokens; the journal does not record usage). Forcing a one-token answer on a model that reasons first would make it a different reader, which would then need its own agreement run.
- **Expected gain:** guessed, a second flag of similar strength to the probe's; time gain small. **Compute:** equal or lower. **Depends on:** the gateway; MV-34's outcome. **Main way it fails:** probabilities of a quantised model at temperature 0 are near 1 everywhere and say little.

### Idea 1. Distil agreement-filtered labels into a small CPU classifier

- **Measured:** only the weakest form, a linear head on frozen BGE-M3 sentence vectors: kappa 0.406, 53 % raw agreement with the agreed move; per move, precision 0.27 for support and 0.35 for qualify. D-085 closes that form. A fine-tuned small encoder and SetFit are not measured and are not what D-085 closed ("What it does not say: that no probe could work (one encoder, one linear model)").
- **For:** it is the only route to a label within milliseconds, and to any label on machine B. Labels are cheap: L could read the whole eligible pool (18,127 sentences) in under an hour on machine A (inferred from 0.16 s per sentence), six times MV-31's 3,063.
- **Against:** a student is unlikely to be better than its teacher, and cannot be shown to be without person-made labels; the teacher's precision is not known. L already differs from D on 29 % of sentences and from the agreed move on 21 %; a student will differ more, so under G-04's bars its notes would at best be shown as provisional and likely hidden. With about 3,000 labels, plain fine-tuning usually does as well as SetFit, whose strength is a few dozen examples per class (from memory, unchecked). It brings a training stack the repository does not have (requirements hold `onnxruntime`, `tokenizers`, `numpy`; no training library) and a GPU lease for training. It distils the models' habits, wrong ones included.
- **Expected gain:** guessed, kappa 0.50 to 0.60 against agreed labels for a fine-tuned encoder that sees the neighbouring sentences; no precision gain over L. **Compute:** 5 to 20 ms per sentence on CPU for a small encoder (guessed; PT-05 asks under 5 ms for a head). **Depends on:** the operator's answer on the machine; MV-33 (is the teacher worth copying); MV-35 (how much context to feed). **Main way it fails:** it lands between the probe and the reader, too weak to show and not needed where L runs.

### Idea 3. Contextual embeddings

- **What MV-31 did and did not test:** it tested the sentence's own vector less its document's mean (arm B), eight numbers of place and length (arm A), and both (arm C). It did not test any content of the neighbours: no neighbouring vector, no paragraph or section mean, no heading. The readers it was compared with saw the whole section. So MV-31 does not answer whether vectors with context would do. That is a real gap in the evidence, and it should be said.
- **What the stored labels say about context** (post hoc): the agreed move of the previous sentence predicts a sentence's agreed move at kappa 0.342 (490 pairs, MV-20), so context carries information of about the size the vector itself carries. But a head would see the neighbours' vectors, not their labels, and those give the labels only at 0.41. Place and length added 0.018. The neighbours' vectors do see where a move changes (MV-24, AUC 0.751 for adjacent sentences, wider windows worse).
- **Expected gain:** guessed +0.02 to +0.06 kappa for a linear head with the two neighbours' vectors, so 0.43 to 0.47, under MV-31's bar of 0.50. From memory and unchecked: in sequential sentence classification of abstracts, context adds several points, but abstracts have long, ordered runs, and here a move changes at six gaps of ten.
- **The decisive point:** even at 0.50 the head would agree with the agreed move on about 60 % of the easier sentences, which G-04 would hide. A pass of MV-31's bar would not make a label that can be shown. So the gap in the evidence is not worth a row for labelling. Context belongs in the fine-tuned encoder of idea 1 if that is ever built, and in the reader's prompt (MV-35).

### Idea 6. Light sequence smoothing

- **Measured, post hoc, MV-20's sections:** neighbouring sentences carry the same label in only 37 % to 38 % of pairs (L 0.367, M 0.376, D 0.384; 886 pairs). On the gaps M-and-D-style settled labels allow, MV-24 counted 164 changes in 317. A one-sentence run between two sentences of one other move occurs 90 (L), 102 (M) and 94 (D) times in 926 sentences.
- Flipping such one-sentence runs to their neighbours' move, inside a paragraph only: L's kappa with M falls from 0.582 to 0.556 and with D from 0.652 to 0.616; 42 flips, of which 4 to 6 move towards the other reader and 26 to 31 away. Anywhere in the section: 0.582 to 0.513 and 0.652 to 0.573; 90 flips, 8 to 10 towards, 62 to 68 away. The same holds for M and D smoothed. Against the agreed move, L falls from 0.793 to 0.759 (2 flips to the agreed move, 25 away from it) and to 0.715.
- L does differ more from the agreed move next to a change (0.757 on 404 sentences) than inside a run (0.910 on 133), so its misses do sit at boundaries. But most sentences are at a boundary, and a smoother cannot tell a wrong single from a real one. MV-26 and MV-28 found the same from the other side: cutting or marking groups did not raise agreement.
- **What only a person can show:** the operator remarked that boundaries looked imperfect (D-084). It is possible that a person prefers smoother labels than three models give. MV-33 scores the smoothed variants beside the others at no cost; with a handful of flips in 152 sentences it will not decide it. **Verdict:** dropped.

### What agreement between models cannot show, in one place

| Question | Agreement between models can answer | Only person-made labels can answer |
| --- | --- | --- |
| Is a label steady (same answer from another reader, or twice)? | Yes | – |
| Is a label right? | No | Yes |
| Are the sentences the models agree on the right ones? | No: they can share a wrong move | Yes |
| Does a flag separate better notes from worse ones? | Only "closer to the other models" | Yes |
| Does a distilled model keep the quality? | Only "copies its teacher" | Yes |
| Would smoother boundaries read better? | No (it lowers agreement) | Yes |

## 3. Zero-request analyses run for this document

One script, `experiments/live_labelling_look.py`, run as its two parts once each and then once whole to check that it reproduces under `cpu:4` leases e2cddf8c0f, 71f5ff2b83 and afdea39142 with OpenBLAS, OpenMP and MKL capped at 4 threads (D-081). It uses `move_probe`'s own loaders, which check the digests of MV-20's, MV-27's and MV-28's files, refits arms B and C with MV-31's folds and minimiser (it reproduces kappa 0.4063 and 0.4242), and prints aggregates only. It reads L's labels on MV-20's 40 sections from MV-20's journal. **It opened no file of MV-32 and no label by L on MV-27's sections; none was looked for.** From MV-27 it used the cloud labels as MV-31 did, and counts of sections, paragraphs and sentences.

Not run, on purpose: any fit of a head with neighbours' vectors, and any figure relating the probe to L outside MV-20's sections (MV-34 needs those unseen). To be plain about what was run: the cascade and the flag figures refit MV-31's probe and apply it to sentence moves, after D-085 said it "is not tried again" and before any decision allowed it. The brief for this evaluation named that look; D-086 records it. The contextual head was left alone because a new variant of the instrument is a further step than reading the probabilities of the one already run.

Kappa figures of L in my recomputation read 0.582 and 0.652 where MV-20's record has 0.583 and 0.653: I counted L's one unanswered sentence as a label of its own.

### Complete list of figures seen

Everything below counts as seen when a row is frozen. First, the figures of the records read: MV-20's record in full (pairs, positions, rivals, control, per move, requests, starts); MV-23's step-1 clusters; MV-24's read in full; MV-26's, MV-27's and MV-28's main figures and the tables quoted in section 2; MV-31's record in full; the rows MV-20 to MV-32 with the figures they quote; D-078, D-084 and D-085. Second, every figure the script printed:

- Arms B and C: kappa and raw agreement overall; accuracy per confidence band (eight bands); accuracy, kappa and threshold at coverage 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100 %; the largest coverage with accuracy at least 0.95, 0.90, 0.85, 0.80, 0.70 (B: 2.0, 4.8, 7.9, 17.5, 38.2 %; C: 2.3, 4.9, 8.0, 19.1, 41.5 %); document-bootstrap intervals at 20 % and 30 %; counts and precision per predicted move in the top 30 % (B: apparatus 38 at 0.947, orient 48 at 0.625, describe 361 at 0.784, explain 99 at 0.677, report 251 at 0.777, support 15 at 0.267, qualify 17 at 0.647, conclude 90 at 0.633; C similar); on the 4,105 sentences, AUC of confidence for "M and D agree" (0.554, 0.558) and, at coverage 10, 20, 30, 50, 100 %, the shares where the probe equals M, equals D, and M equals D (B at 10 %: 0.763, 0.746, 0.844; at 100 %: 0.466, 0.476, 0.746).
- MV-20's sections with L: raw agreement L-M 0.650, L-D 0.711, M-D 0.737; L against the agreed move 0.793 (681 sentences), kappa 0.749; all three the same 0.583; L equal to at least one cloud reader 0.778; per move L gave, how often both and at least one cloud reader gave it (apparatus 37: 0.676, 0.892; orient 98: 0.480, 0.643; describe 242: 0.669, 0.868; explain 66: 0.712, 0.894; report 168: 0.708, 0.893; support 91: 0.352, 0.593; qualify 62: 0.468, 0.629; conclude 159: 0.497, 0.698); L against the agreed move by place in the paragraph (alone 0.878 of 82, first 0.770 of 152, inner 0.795 of 293, last 0.766 of 154) with L-D and M-D on all sentences by the same places (L-D 0.750, 0.700, 0.726, 0.671; M-D 0.732, 0.729, 0.744, 0.733); by neighbourhood (inside a run 0.910 of 133, at a change 0.757 of 404, next to an unsettled sentence 0.785 of 144) with the probe's 0.609, 0.495, 0.500; M and D differ on 0.263; same label in neighbouring pairs and one-sentence runs per reader; copy-previous 0.471, kappa 0.342 on 490 pairs; the smoothing table of idea 6 for all three readers and both scopes; the probe-as-flag figures of idea 2 (b), with flagged shares 10, 20, 30, 50 % (L equals D among flagged 0.413, 0.459, 0.520, 0.592; among the rest 0.743, 0.773, 0.792, 0.829; caught 0.201, 0.373, 0.496, 0.705 of the differences); the cascade at probe shares 0, 10, 20, 30, 50, 100 % (kappa with M, with D, agreement with the agreed move 0.793, 0.783, 0.778, 0.758, 0.705, 0.518, and the probe's agreement with L on its share 0.710, 0.659, 0.579, 0.525, 0.418).
- Timing from MV-20's journal: L as in section 1 (counts of 0 s, 1 s, 2 s differences: 75, 110, 15); the control arm (mean 9.31 s, median 2 s, wall 1,871 s); M (mean 1.25 s, wall 256 s); D (mean 1.72 s for 10 sentences, wall 198 s).
- Sizes: MV-20's sections hold 10 to 40 sentences, quartiles 15.75, 21.5, 31; 17 sections hold at most 20, with 259 sentences (sizes 14, 17, 15, 17, 12, 18, 10, 15, 14, 15, 19, 14, 13, 13, 16, 18, 19 in drawn order); 322 paragraphs with a frame sentence, 112 of one sentence; 20,442 words. MV-27's sections: 541 such paragraphs, 176 of one sentence, 36,618 words; the first section of each of its 22 documents: 439 sentences, 155 paragraphs.
- Added by the audit (PR #1317), all on MV-20's sections or from text alone: MV-34's G' computed post hoc, 0.098, with the unflagged share 0.463 of the agreed sentences; the counts of sections that pass MV-22's conditions (b), (c), (d): of the 17 with at most 20 sentences, 2 are shown on `moves-r313`, 1 fails (b), 9 fail (c), 5 pass with 78 sentences and about 1,480 words; of all 40, 3 are shown, 3 fail (b), 26 fail (c), 8 pass with 170 sentences and about 3,530 words (sizes 15, 35, 15, 25, 14, 32, 16, 18), of which the first 7 hold 152 sentences and about 3,110 words; the three shown sections hold 21, 17 and 19 sentences; arm P of MV-35 is 360 requests; in MV-27's draw, 14 of 76 sections have at most 20 sentences and pass the same conditions (9 documents, 209 sentences; the auditor's count, not recounted here). The drafter recounted the MV-20 counts and the 360 with `service/review_moves.py`'s own functions under lease 76c6c5422b and got the same. The audit's simulations (synthetic draws, with MV-20's already seen labels as pilot) are quoted in the rows where they are used.
- Design effects of whole documents on MV-20: 1.35 (L equals D), 1.44 (L equals M), 1.59 (M equals D), 0.92 (L equals the agreed move); L's label shares; Wilson intervals as in idea 7.

## 4. Did D-085 item (2) and MV-31's rule already close a gate and a contextual head?

The texts. MV-31's row, for readings (3) and (4): "move notes offline need a language model as reader; this linear probe on these vectors is not tried again for sentence moves". D-085 item (2): "The linear probe on the stored BGE-M3 vectors gives no move label in the product, provisional ones included, and is not tried again for sentence moves." D-085, what it does not say: "that no probe could work (one encoder, one linear model)".

| Question | Closed? | Why | What follows |
| --- | --- | --- | --- |
| The probe's label stands for the sentences it is confident on (idea 2 as written) | **Yes.** The same question | The probe would give a move label in the product, which item (2) excludes in so many words, "provisional ones included". The post hoc figures agree with the rule: 0.90 only on 5 % of sentences | Dropped. No amendment |
| A linear head on the same stored vectors with the neighbours' vectors added (idea 3) | **Not answered by the evidence; closed by choice in D-086 item 1** | It is a linear probe on the stored BGE-M3 vectors, the kind of instrument item (2) names, though MV-31's rule says "this linear probe", and the exception D-085 leaves is another encoder or another kind of model. The audit is right that this is an extension, not coverage. MV-31 never gave the probe the neighbours' content, so its figure does not show that context fails. But the rule is a stop on trying variants of one instrument after seeing it miss, and a variant chosen now is chosen with 0.406 in view | Dropped as a labeller, on the ground in idea 3 (a pass at 0.50 would still not be showable). The gap is recorded in D-086 so that nobody reads MV-31 as having tested context |
| The probe only marks the reader's label as settled or unsettled (idea 2 (b)) | **A different question, inside the closed wording: needs this amendment** | The probe gives no move label, provisional or other; the label is the reader's. MV-31 asked whether the probe can stand in for a reader; this asks whether it can tell where the reader is less sure. But "is not tried again for sentence moves" can be read to cover any use, and the architecture's distillation line repeats it. So it needs a recorded decision before a row uses it | D-086, then row MV-34 |
| A fine-tuned small encoder, SetFit, or a model that reads context itself (idea 1) | **No. Never closed** | D-085 says so itself | D-086 item 3 states it to prevent the opposite reading |

### D-086

Recorded in `docs/decisions.md` as **D-086**, with the audit's wording: it amends D-085 item (2) and does not read it. Item 1 extends the closed wording to every linear head on the stored vectors, by choice; item 2 narrows it for the one test of row MV-34; item 3 says a fine-tuned encoder was never covered. The loop manager's concurrence is owed and has not been given; it is a start condition of MV-34's lane. The draft that stood here is removed so that there is one copy.

## 5. The rows

Rows **MV-33**, **MV-34** and **MV-35** stand in `docs/todo-09-corpus.md` after MV-32, frozen after the audit. The drafts that stood here are removed so that there is one copy of each.

- **MV-33** `[A→H]`: the gold page. Seven whole sections of MV-20's draw, 152 sentences, about 3,100 words; every sentence one blind choice among the eight moves and "none of these"; an optional second step with blind controls; readings on the reader's strict or lenient match rate, over all, on the settled and on the unsettled sentences.
- **MV-34** `[A]`: the probe as a warning on L's label, on MV-27's 76 sections with MV-32's first-pass labels; no request. Its text is frozen before any label of MV-32 is opened.
- **MV-35** `[A]`: L with the section, the paragraph or the sentence alone, on MV-20's 40 sections; 1,286 local requests, no cloud.

**Dependencies.** MV-33 depends on nothing and can be built at once. If MV-32 reads (3), MV-33's deciding rate is computed for D in place of L and its reading says so. MV-34 needs the loop manager's concurrence with D-086, MV-32's first pass complete and MV-32 not reading (1) or (3). MV-35 needs only that MV-32 does not read (1) or (3), and a GPU lease; it does not touch MV-32's sections. Neither MV-34 nor MV-35 changes anything MV-32 pinned. If MV-32 reads (3), D-085 item (1) is withdrawn, MV-34 and MV-35 are not run, and MV-33 alone goes on. Product use of the flag needs a later frozen row with person-made marks.

**What the audit changed in the rows** (PR #1317): MV-33's draw (the first rule left 78 sentences and would have stopped the row), its lenient rate (the controls no longer lower it), "none of these" counted as an answer and a miss, readings (3) and (4) swapped, the control's bar, the time; MV-34's G' as a formula, the unflagged share over all of L's notes, reading (5)'s name, and no door to the product through a figure that decides nothing; MV-35's count of requests, reading (3)'s name, its limits and its estimate.

## 6. Where the operator's external research goes

**Received on 2026-12-13** and committed as the operator placed it: `docs/research/Live Rhetorical-Move Labelling on One Local Box_ Methods, Costs and Measurement.md` (PR #1324). It is folded in below; the re-evaluation it led to is section 8, and the decision is D-088. The research's figures are other people's measurements on other data, quoted from the report with its finding numbers and not checked against the papers by this project. The earlier table's column "from memory, unchecked" is replaced by what the report says.

| Question for the research | What the report says (its finding or section) | Conclusion here it changes |
| --- | --- | --- |
| How well do fine-tuned small encoders or SetFit do on rhetorical-move or zone labels with noisy labels, and how far below a large model? | An encoder fine-tuned on all sentences of a text together: 83.1 F1 on CSAbstruct, 92.9 on PubMed-RCT (finding 1). Frozen sentence vectors with a sequence layer: 37 to 56 F1 on CSAbstruct (finding 2). Prompted 8 to 12 B models: 36 to 46 F1 there (finding 3). All on abstracts; on full papers the best models reach about 58 % accuracy (ART) and 84 F1 (DRI), and the report expects "~70-80% accuracy" on a report scheme. Students are reported at or above a noisy teacher (section 1a). SetFit reads one sentence and "inherits the context blindness" of the probe | **Idea 1's rank: from fifth to second, and its row is MV-36.** The guess of kappa 0.50 to 0.60 and "bounded by its teacher" are withdrawn as reasons (section 8) |
| How much does context add for sentence labels in full papers? | About 4 F1 from joint encoding on CSAbstruct against the same encoder reading sentences apart; full-paper models read the whole paper; the section is "the natural unit" (finding 1, section 1b) | Idea 3 stays closed as a linear head on stored vectors (finding 2 points the same way). Context goes into the encoder, as section 2 said it should if idea 1 is built |
| Are a model's own probabilities good abstention signals? | Scoring the label set gives better discrimination than free generation (AUROC 0.74 to 0.77 against 0.57 to 0.66) and no better accuracy; calibration depends on the scoring rule and needs labelled data (finding 5, section 1c) | Idea 5 stays "later"; its use is as the background reader's confidence and as soft labels for a student, both after MV-36 |
| What agreement do trained people reach on such schemes? | Kappa 0.71 (argumentative zoning, 7 categories), 0.65 and 0.71 (15 categories; 0.75 when collapsed), 0.55 to 0.57 (CoreSC, 11), 0.66 (DRI) (finding 4) | MV-33's bars are not moved; a strict rate of 0.80 may be out of reach for any reader, which its lenient rate allows for (section 8) |
| What speeds on CPU only or small cards? | For the encoder, a throughput-derived estimate of 16 to 45 ms of GPU compute for a section of 2,000 tokens, "not a measured latency"; CPU "much slower; benchmark it" (section 3) | The question of machine B is closed by D-087. MV-36 measures the encoder's time per section here |
| Does label smoothing help where labels change often? | A CRF "did not help" on CSAbstruct (78.5 against 78.8); hysteresis is advised for a steady display, not for accuracy (finding 1, section 3) | Idea 6 stays dropped as a labeller |
| Does training on labels two models agree on beat one model's labels? | Soft labels from both teachers, agreement as a weight, "do not throw away all disagreements" (section 1e) | MV-36 trains on the mean of the two readers' labels; an arm on agreed labels only stands beside |

## 7. What I am least sure of

- **MV-33's size and form.** About 150 blind choices among nine options is a real request, and 45 to 60 minutes is an estimate, not a measurement. Seven sections make the interval over sections too narrow (the audit: it holds the true rate in 84 to 92 of 100 runs). The alternative, judging shown notes, is quicker and biased; I kept the blind form because the brief requires it and because politeness was MV-22's own stated limit.
- **Whether the warning flag survives fresh sections and a person.** 0.930 against 0.675 is one post hoc split with a reference that shares the probe's training labels.
- **The timing inference.** 0.16 s per sentence comes from whole-second stamps of one run on a shared machine, and the reuse of the section prefix is inferred from first-against-later requests, not read from the gateway.
- **The guessed gains** of ideas 1, 3 and 5. None rests on a figure of this project.
- **Closing the contextual head.** The evidence does not answer it, and D-086 closes it by choice on a guessed gain. I drop it on usefulness, not on proof that it fails.

## 8. Re-evaluation after the operator's research (R313, part 248)

2026-12-13. Written by the planner of supervised round 16 on the strong model (LLM-built), on the operator's instruction, with D-087 in hand ("We can deploy any models needed"). Reviewed by one strong-model reviewer who wrote none of it, before merge (D-034): needs-fix, 6 material findings, all in the wording of row MV-36 and of the note on MV-33, all applied; every figure quoted from the research and from this project's records was checked and holds. No request was sent to any model and nothing was computed for it: every figure of this project quoted here was already in section 3 or in MV-27's and MV-31's records. Sections 1 to 5 and 7 are left as they were written; where this section differs, this section holds.

### For the operator, in short

1. **Your research changes the ranking: a model that reads the whole section and is trained on our stored labels is now the next thing to test, and its row is frozen (MV-36).** We had only tried the weakest form of a small model (a linear head on stored sentence vectors, kappa 0.406) and had ranked a trained encoder fifth on a guess. The published gap between those two kinds of model is large. The test needs no new labels and no request to a language model: 4,153 sentences already carry both cloud readers' labels.
2. **It does not change what comes first: the blind page (MV-33).** A small model trained on the language models' labels copies their mistakes, and the research says the same: only person-made labels show them. The page is live.
3. **We do not merge moves and do not enlarge the gold set yet.** On our own labels, merging report and describe moves agreement by one or two hundredths. A gold set of about 100 sentences per move is the right size for per-move precision and for calibrating a model, and costs 6 to 10 hours by the research's estimate; we ask for it, if at all, after the first sitting is read.

### Where part 243's evaluation was wrong or thin

- **"It is bounded by its teacher" (ranking, idea 1).** A guess stated as a reason. The report cites work in which students match or beat a noisy teacher, with a simple argument: a student that fits labels right more often than wrong recovers the majority answer. Whether that happens here cannot be told from the models' labels: a student that corrects its teachers and one that copies them look alike against those teachers. So the claim is withdrawn in both directions, and MV-36's readings say what they are scored against.
- **"Guessed: kappa 0.50 to 0.60" for a fine-tuned encoder.** It rested on no figure. The report gives 55.65 F1 for frozen vectors with a sequence layer against 83.1 for joint fine-tuning on one benchmark, and 37.43 for a smaller frozen encoder. Those are F1 against people's labels on abstracts, not kappa against two language models on report sections, so no number carries over; the direction does, and it is against the guess.
- **The machine as a start condition.** Idea 1 was parked "after the operator's answer on the machine". D-087 answers it, and the encoder in question (149 million parameters) would have fitted a small machine as well.
- **Not wrong, and kept:** precision has never been measured (the report: LLM-only conclusions "pointed the wrong way" at a kappa of 0.57 in one study); a linear head on stored vectors gives no label (finding 2); smoothing does not raise agreement (the CRF result); the sentence is the unit (finding 7, as MV-28 read).

### What the research cannot tell us

- **How good a tagger is on this corpus.** Its high figures are on abstracts with a fixed order of roles. Here the label changes at more than half of the gaps between sentences and order is not shown (SQ-03, SQ-04). The full-paper figures it cites are far lower, and it says so.
- **Whether prompted readers are as weak here as in its benchmarks.** The 36 to 46 F1 are zero- or few-shot models of 8 to 12 B parameters on abstracts, without definitions of the kind our inventory gives. Our local reader is larger, reads the section with a decision procedure, and agrees with two cloud readers nearly as they agree with each other (MV-20). So "a tagger beats a prompted model by 25 to 45 points" is not expected here; "a tagger comes near the reader at a small part of the time" is the claim worth testing.
- **Whether 4,153 sentences are enough.** It recommends 10,000 to 30,000 and cites one study that reached high accuracy from a few thousand sentences (person-made labels, a fine-tuned large model). MV-36 is run on what is stored; a reading under its bars may be the size, and its row says that.
- **Its latency figures** are derived from throughput, as it says. MV-36 measures them.

### The new ranking

| Rank | What | Was | Why it moved | Row |
| ---: | --- | --- | --- | --- |
| 1 | The blind gold page | 1 | Unchanged; the research agrees that only it shows shared errors | MV-33, live |
| 2 | A fine-tuned encoder that reads the section, trained on both readers' labels | 5 | The published gap to frozen vectors; D-087; testable now without a request | **MV-36**, frozen here |
| 3 | What an edit re-reads for the local reader | 2 | Still needed while the reader is the labeller, and as the background reader after; the research's own cache key is sentence and section | MV-35, unchanged |
| 4 | A warning on the reader's label | 3 | If MV-36 reads for the tagger, its own probability is the more natural warning; the probe's flag is still one cheap test | MV-34, unchanged, its conditions stand |
| 5 | The reader scores the label set | 4 | A source of soft labels and of the background reader's confidence; needs log-probabilities from the gateway | Later, after MV-36 |
| – | A larger gold set (about 100 per predicted move), calibration, a deferral threshold, more labels from the rest of the corpus, online learning | not ranked | Each is the research's and each needs MV-33's or MV-36's reading first | Rows frozen then (D-088 items 3 and 8) |
| – | Merging moves | not ranked | Our own figures: +0.009 to +0.019 for report with describe; MV-27 "cannot tell"; the operator's view was that categories are missing (D-084) | None; figures beside in MV-36 and MV-33 |
| – | A linear head with context; smoothing; the probe's label where it is confident | 6, 7, dropped | Unchanged | Closed |

### The choices made in MV-36, and why

- **MV-31's population and folds, unchanged,** so the tagger's kappa stands beside 0.406 and 0.424 without a second look at different data.
- **Soft targets from two hard labels.** The research asks for the readers' probabilities; none is stored, and getting them means reading the corpus again. The mean of two one-hot labels keeps a split as a split and uses all 4,153 sentences (4,105 with a move from both readers). An arm on agreed labels only stands beside.
- **No heading, no place, no neighbour's label in the input.** The report warns that place features learn document templates and that neighbours' gold labels inflate scores by 5 to 20 points; heading and document were the rivals the probe did not beat in MV-10. The encoder still sees where a sentence stands in its section, because it reads the section; that is the method, and the limits name it.
- **Rate and epochs chosen inside the training folds.** Part 243's rows tuned nothing. A fine-tuned model with one fixed, unlucky setting would read "does not work" for the wrong reason, so two rates and the number of epochs are chosen on a set-aside training fold, never on a test fold.
- **The comparison with the local reader is the weak part.** The tagger is trained on M's and D's labels and scored against them; L learnt from neither. Q can flatter the tagger. The bar on Q is therefore tighter than MV-32's, reading (2) leads to no product use, and MV-33's `read` scores both against the marker.

### What I am least sure of here

- **Whether the settings train the model at all.** About 160 sections per fold give few optimiser updates; the reviewer's points (updates of 2 sections, a third rate, no 16-bit floats, one schedule for the inner and the final models) are in the row, from knowledge of such models and not from a run here.
- **Whether the bars are in the right place.** 0.55 and -0.10 are set without any fit to look at, and the first could be too low to mean "usable" or the second too kind for the reason just given.
- **Whether training on 160-odd sections per fold is stable.** Three seeds and an averaged prediction are the guard; each seed is reported alone.
- **Not asking for a larger gold set now.** The research's size is right for what it wants to do. I hold it back because the first sitting has not happened and 15 older marks are still owed; if the operator would rather label for some hours at once, that is theirs to say, and the row for it can be frozen the same day.

