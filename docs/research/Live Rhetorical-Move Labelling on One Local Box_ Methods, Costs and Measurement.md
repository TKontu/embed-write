# Live Rhetorical-Move Labelling on One Local Box: What Works, What It Costs, and How to Measure It

The best approach is to fine-tune one long-context encoder (ModernBERT-base, 149M parameters) on LLM labels. It should read a whole section in a single pass and classify every sentence from its contextualised representation, trained on soft labels from your two LLMs plus a few hundred human-checked sentences. A local LLM should only handle the low-confidence cases, and only in the background. The published evidence supports this ranking. Fine-tuned sequential-sentence classifiers that encode all sentences together beat both frozen-embedding probes and prompted 8-12B LLMs by roughly 25-45 F1 points on rhetorical-role benchmarks. Your kappa of 0.6 is already close to the 0.55-0.71 agreement that trained human annotators reach on comparable schemes, so the ceiling you are chasing is lower than it looks.

## TL;DR

- **Build:** a ModernBERT-base (or -large) "section-in-one-pass" sentence tagger, distilled from soft labels from both LLMs and anchored by 300-700 human gold sentences. Frozen embeddings plus a probe, like yours, top out far below this. On CSAbstruct a frozen 7B-embedding BiLSTM-CRF reaches 55.65 F1, against 83.1 for a fine-tuned context-joint BERT. Prompted local LLMs score lower still: 35-45 F1 zero- and few-shot.
- **Run live:** re-encode only the edited section after a ~300-500 ms debounce, cache labels by a hash of (sentence, section). Defer only low-confidence sentences to a local LLM that scores the label set (not free generation), asynchronously. Per-section encoder compute is in the tens of milliseconds on a consumer GPU, which fits the 0.1-1 s "live" envelope.
- **Measure and fix the ceiling:** treat kappa ~0.6 as "human-like but noisy", not broken. Human kappa on Argumentative Zoning / CoreSC-style schemes is 0.55-0.71 and rises to ~0.75 when confusable categories are merged. Merge or redefine your confusable moves, calibrate with temperature scaling on a held-out gold set, and size the gold set at ~100 predicted examples per class for ±8-pp precision intervals.

## Key Findings

1. **Context-joint fine-tuning is the single biggest lever.** Cohan et al. (EMNLP 2019) fed all sentences of an abstract to BERT jointly and classified each sentence from its own [SEP] token. That reached 92.9 micro-F1 on PubMed-RCT, 83.1 on CSAbstruct and 84.8 on NICTA-PIBOSO.\[1\] The same encoder classifying sentences separately with a Transformer layer on top got 78.8 on CSAbstruct, so joint encoding is worth about 4 points on small, unstructured data.\[2\] Adding a CRF did not help on CSAbstruct (78.5 vs 78.8), which matches your observation that move order is not fixed.\[1\]

2. **Frozen embeddings plus a sequence layer only partly work, exactly as you found.** Fischer & Biemann (NAACL 2025 demo) used frozen sentence embeddings with a BiLSTM-CRF. With all-mpnet-base-v2 embeddings this scored 37.43 F1 / 61.23 accuracy on CSAbstruct and 72.89 / 85.78 on PubMed-200k. With NV-Embed (7B) it scored 55.65 / 71.98 on CSAbstruct and 81.72 / 90.20 on PubMed. The fine-tuned state of the art is 83.11 and 93.12.\[3\] The gap is fine-tuning the encoder in context, not a better classifier head.

3. **Prompted local LLMs are poor live labellers but useful teachers once fine-tuned or carefully prompted.** In the same benchmark, zero-shot Llama 3.1 8B, Gemma 2 9B and Mistral NeMo 12B scored 35.7-40.0 F1 on CSAbstruct and 33.9-52.9 F1 on PubMed-200k. The best few-shot result was 45.8 F1 (Gemma 2, 2-shot) on CSAbstruct, and few-shot examples sometimes hurt.\[3\] In contrast, Kim & Lu (2024, Journal of English for Academic Purposes vol. 71) fine-tuned GPT-3.5 on 100 annotated applied-linguistics introductions (split 80 train / 10 validation / 10 test) and reached 92.3% move and 80.2% step accuracy. Prompt refinement and few-shot gave only "relatively small" gains.

4. **Your kappa 0.6 sits inside the human range for this kind of scheme.** Reported human agreement:
   - Teufel's original Argumentative Zoning: κ = 0.71 (7 categories).\[4\]
   - AZ-II: κ = 0.65 for computational linguistics and 0.71 for chemistry (15 categories). Collapsing categories raised it to κ = 0.75.\[5\]
   - CoreSC on the ART corpus: κ ≈ 0.55-0.57 (11 categories).\[4\]\[6\]
   - The Dr Inventor (DRI) corpus: κ = 0.66.\[7\]
   
   Full-paper models are correspondingly weak. On ART the best multi-task model reaches only ~58-59% accuracy; on DRI it reaches 84.4 F1.\[8\]

5. **Label scoring beats free generation on reliability, not necessarily on accuracy.** A 2026 preprint testing 11 open-weight LLMs (1B-32B) on 5 datasets ("LLMs Are Already Confidence-Aware Zero-Shot Classifiers", arXiv 2611.25289) found that constrained decoding and the choice of scoring method "rarely statistically significantly impact the accuracy". Logit-based scoring gave much better discrimination (AUROC 0.74-0.77) than black-box methods (AUROC 0.57-0.66), constrained decoding "can harm model performance", and replacing labels with single-token identifiers "costs 3-6 accuracy points on average". For a cascade, discrimination and calibrated confidence are what you need, so score the label set.

6. **Cascades work,\[9\]\[10\]\[11\] and the small model can learn online from the deferrals.** Online cascade learning (Nie et al., ICML 2024) trains small models to imitate the LLM on a stream. It performed similarly to GPT-3.5 Turbo while saving ~90% of inference costs on HateSpeech and ~70% on IMDB. Agreement-Based Cascading (Kolawole et al., arXiv 2407.02348) reports that its threshold estimation "requires only ∼100 validation samples".

7. **Segmentation errors are a first-order risk.** In student-essay argument mining (Favero et al., 2025), fine-tuned small LLMs scored 79.74 F1 on argument-type classification with gold segmentation but only 51.45 F1 with inferred segmentation.\[12\]\[13\] This mirrors your finding that letting the LLM mark multi-sentence groups lowered agreement. Keep the sentence as the unit, and smooth or group afterwards.

## Details

### 1. Methods for LLM-quality labels at low inference cost

**a) Distilling LLM labels into a small encoder (recommended core).**
- *Model choice.* ModernBERT-base (149M parameters, 22 layers) or ModernBERT-large (395M, 28 layers) has a native 8,192-token context. It processes 8,192-token inputs 2.65× (base) and 3× (large) faster than the next-fastest encoder.\[14\] ModernBERT-large runs at 46,801 tokens/s at length 8,192, and base handles about twice the batch size of competitors.\[15\] An independent biomedical replication measured ModernBERT-base at 76.2 kTok/s at 512 tokens and 71.1 kTok/s at 8,192, so throughput barely degrades with length.\[16\]
  - That makes "whole section in one pass" practical: ~1-4k tokens per section, against a 512-token cap for BERT/DeBERTa-v3.
  - The 512-token cap is a real constraint. Brack et al. note that Cohan's BERT approach "can process only about 10 sentences at once", so long text must be chunked.\[17\]
  - DeBERTa-v3-base/large remain strong short-context classifiers, but you would need sliding windows of neighbouring sentences.
- *Architecture.* Insert a separator/marker token per sentence (the Cohan [SEP] trick), run the whole section, and classify each sentence from its marker token or from mean-pooled sentence tokens. Optionally prepend the section heading and the document title as context. Skip the CRF.
- *How many LLM labels.* There is no rhetorical-move-specific scaling curve in 2022-2026 work, so infer from adjacent evidence:
  - Kim & Lu reached 92.3% move accuracy after fine-tuning on only 100 annotated introductions (80 of them used for training), i.e. a few thousand sentences.
  - In the DATS benchmark, the frozen-embedding tagger needed roughly 500-770 documents before beating the best few-shot LLM.
  - In a 2026 teacher-student study (cybersecurity tweets), human labels beat size-matched LLM labels by 2.9-3.3 F1 points at n = 1,497. Using 7.6× more LLM labels (11,451) shrank the gap to 1.1-2.3 points, for under US$0.70 of API cost.\[18\]
  - Practical target: ~10-30k LLM-labelled sentences (a few hundred documents), plus 300-700 human-adjudicated sentences used both as a training anchor and as the evaluation set.
- *Student vs teacher.* Students frequently match or beat noisy teachers:
  - LLMaAA (2023) found student models trained on LLM labels outperform the prompting teacher. It gives a toy proof: a student fitting Bernoulli(p) noisy labels with p > 0.5 recovers the majority answer.\[19\]
  - Performance-Guided KD (2024) reports a distilled student beating zero-shot Claude-3 Sonnet in accuracy on every dataset tested.\[20\]
  - "Student as an Inherent Denoiser" (2023) shows students converge to the cleaner teacher labels first.\[21\]
  - Expect a student roughly at teacher-consensus quality on easy moves and below it on rare or confusable ones.
- *SetFit.* With 8 labelled examples per class, SetFit is competitive with RoBERTa-Large fine-tuned on 3k examples (Customer Reviews sentiment).\[22\] It is a fast bootstrap but encodes single sentences, so it inherits the context blindness of your linear probe. Use it only for the first days, or as a context-free fallback.

**b) Contextual sentence embeddings and hierarchical classifiers.**
- *Hierarchical BiLSTM/CRF over sentence vectors.* Brack et al.'s SciBERT-HSLN processes "all sentences of a paper at once" and holds the full-paper SOTA on DRI (84.4 F1) and ART (~58.8% accuracy).\[8\]\[17\]
- *Cheap incremental variant.* Cache frozen per-sentence embeddings and run a small 2-4-layer transformer over the sentence-embedding sequence of a section. This is cheap and incremental, but evidence (finding 2) puts it 15-45 F1 below joint fine-tuning. Use it only as a sub-10 ms provisional layer.
- *How much context.* For abstracts, the whole abstract (~7 sentences on CSAbstruct) is the unit.\[1\] For full papers, the section is the natural unit, and Brack's full-paper models use the whole paper. Your finding that labels "only hold in section context" agrees. Recommendation: section text in-window, plus heading and a short document-level summary vector or title.

**c) Label scoring vs free generation.** For the teacher and for deferrals, use one forward pass with the section in context and score each move label's log-likelihood. Normalise per token, or better, map each move to a single atomic token or letter. This gives a full distribution in one step and no parse failures.
- Calibration depends heavily on the scoring rule: switching from sum to mean log-likelihood reversed model calibration rankings in a 2026 biomedical study.\[23\]
- So fit temperature on gold data after fixing the rule.
- Fischer & Biemann used structured JSON generation and note it "may impact the performance slightly".\[3\]

**d) Cascades with calibrated abstention.**
- Run the encoder on everything; accept if max-probability (after temperature scaling) ≥ τ; otherwise queue the sentence for the local LLM scorer.
- Set τ on gold data using selective-classification or conformal risk control rather than by eye. Conformal Risk Control guarantees expected loss ≤ α in finite samples under exchangeability, and is tight to O(1/n).\[24\]
- "Trust or Escalate" (Jung, Brahman & Choi, ICLR 2025) reports over 80% human agreement on ChatArena while covering 79.1% of samples, with 88.1% of those evaluated by the cheaper Mistral-7B or GPT-3.5 instead of GPT-4.
- Feed LLM deferral answers back as training data (online cascade learning) so the deferral rate falls over time.\[25\]

**e) Handling noisy LLM labels (κ ≈ 0.6).**
- *Soft labels.* Train on KL-divergence to the averaged teacher distribution (two LLMs × label-score probabilities, optionally several prompt variants) rather than on hard argmax.\[26\]\[27\]\[28\] This preserves "explain vs report" ambiguity instead of forcing the student to memorise coin flips.
- *Agreement filtering.* Pangakis et al. (2023) labelled 27 tasks with GPT-4 seven times or more. Fully self-consistent items were 19.4 points more accurate than less consistent ones, and 85.1% of items were fully consistent.\[29\] Use agreement as a per-item weight; do not throw away all disagreements, or you will under-sample exactly the hard boundary cases.
- *Taxonomy refinement is the cheapest way to raise the ceiling.* AZ-II's collapse experiment raised κ from 0.65/0.71 to 0.75, and its binary distinctions ranged 0.65-0.78.\[5\] Build the LLM-vs-LLM confusion matrix and merge or redefine any pair carrying a large share of the disagreements (typical suspects: describe/report, explain/support, qualify/conclude). Alternatively, make one a modifier rather than a peer class.

### 2. Prior work and benchmarks

| Corpus / scheme | Unit / length | Human agreement | Best reported model numbers |
|---|---|---|---|
| PubMed 200k/20k RCT (5 roles) | abstracts, 2.3M sentences | n/a (author-structured) | 92.9-93.1 F1 (Cohan 2019; SOTA listed 93.12); NV-Embed+BiLSTM-CRF 81.72 F1 |
| CSAbstruct (5 roles) | 2,189 CS abstracts, avg 6.7 sentences | crowd, confidence-weighted | 83.1 micro-F1 (Cohan); macro 0.714 reproduced; zero-shot 8-12B LLMs 35.7-40.0 F1 |
| NICTA-PIBOSO | medical abstracts | — | 84.8 micro-F1 (Cohan); 86.3 multi-task (Brack) |
| ART / CoreSC (11 classes) | full chemistry/biochem papers | κ ≈ 0.55-0.57 | ~58-59% accuracy (Brack); Cohan's SSC 0.470 micro / 0.253 macro F1 |
| DRI | full CS papers | κ = 0.66 | 84.4 F1 (Brack multi-task) |
| Argumentative Zoning (Teufel) | full CL/chemistry papers | κ = 0.71 (AZ), 0.65-0.71 (AZ-II), 0.75 collapsed | — |
| Persuasive essays (AAE/PE) claim/premise | essay components | — | 0.863 macro-F1 fine-tuned GPT-3.5; 83.6 GPT-4 ICL with 5-NN demos |
| CARS moves (Swales) | RA introductions | — | fine-tuned GPT-3.5: 92.3% move / 80.2% step accuracy (Kim & Lu 2024) |

Additional 2022-2026 LLM move studies:
- GPT-4 prompted with 2-8 examples achieved sentence-level move accuracy above 90% on research-article abstracts (arXiv 2407.15612).\[30\]
- A 2026 CARS annotator framed as joint segmentation plus classification reached 92% of human labelling accuracy against a human-human ceiling.\[31\]

These abstract-level numbers do not transfer to full reports. Compare the 93 F1 on PubMed with ~58% accuracy on full-paper ART.

**Position and label leakage.** On full papers, simply feeding the *gold* label of the previous sentence to an SVM yields 77.7% accuracy on DRI and 55.5% on ART.\[32\] Models using gold previous labels look much better than realistic ones (84.15 / 65.75).\[33\] Any feature derived from neighbours' labels must use *predicted* labels at train and test time. Absolute position features will learn document templates (e.g., "conclude = last paragraph") that do not hold in reports with no fixed move order.

### 3. Incremental/streaming design for a live editor

- **Latency budgets.** Nielsen's limits are 0.1 s (feels instantaneous), 1 s (flow preserved) and 10 s (attention lost).\[34\]\[35\]\[36\] Grammarly targets under 100 ms for on-device suggestions, and sped its T5 GEC model from 70 to 297 tokens/s to get there.\[37\] It also moved suggestion updates to run asynchronously, waiting "for the user to stop typing" instead of recomputing on every keystroke.\[38\]
- **Budget for this feature:**
  - keystroke → no work;
  - pause of ~300-500 ms → re-segment the edited paragraph and re-label its section with the encoder;
  - labels visible within ~100-300 ms after the pause;
  - LLM deferrals arrive within ~1-3 s and repaint quietly.
  
  Throughput-derived estimate (not a measured latency): at ModernBERT's published ~47-124k tokens/s, a 2,000-token section costs roughly 16-45 ms of GPU compute.\[39\] CPU-only inference will be much slower; benchmark it with ONNX/int8 before committing.
- **Caching.**
  - Key labels by hash(sentence text, section-context hash).
  - Store per-sentence embeddings for the provisional layer.
  - Diff sentence boundaries, not characters: re-segment only the touched paragraph, map old to new sentences by hash, and invalidate the whole enclosing section, because labels depend on section context.
  - LanguageTool shows the trade-off: its sentence-level ResultCache (5-minute expiry) speeds re-checks, but caching per sentence "won't work correctly with rules that work on the text level".\[40\]
  - A production integration resends text after a 1 s debounce in ≤10k-character chunks and caches per chunk, so only changed chunks are re-checked.\[41\]
- **Stability.** Add hysteresis: only change a displayed label if the new label's probability exceeds the old one by a margin, or after two consecutive agreeing passes. This prevents flicker as the author types mid-sentence. Grammarly rebases existing suggestions' offsets on every edit rather than waiting for the backend; do the same for move highlights.\[42\]

### 4. Measuring precision cheaply

- **Gold set size (binomial/Wilson arithmetic).** At true precision 0.8, the 95% half-width is about ±11 pp with 50 predicted examples, ±8 pp with 100, ±5.5 pp with 200 and ±4 pp with 400. At precision 0.9 and n = 100 it is about ±6 pp. So stratify sampling by *predicted* class and aim for ~100 per class: about 700 sentences for 7 moves, ~6-10 hours of expert time. Pangakis et al. recommend 250-1,250 human-labelled texts for validating LLM annotation, more for rare classes.\[29\]
- **Calibration.** Temperature scaling on fine-tuned BERT/RoBERTa cut in-domain ECE from 1.8-2.7% to 0.8-1.1% (Desai & Durrett 2020), fitted on a held-out dev set.\[43\]\[44\] Out-of-domain it helped little; label smoothing (α = 0.1) cut RoBERTa ECE on HellaSWAG to 2.14 from 11.93.\[44\] Report genres you didn't train on are your "out-of-domain", so re-fit temperature per genre if needed.
- **Guarantees with few humans.** Confidence-Driven Inference (Gligorić et al., NAACL 2025) combines LLM labels with human labels sampled where the LLM is least confident.\[45\]\[46\] It matched an effective sample of 1,000 with only ~250-750 human labels while keeping ~90% coverage.\[46\] LLM-only conclusions had coverage as low as 0-2% on some tasks, and pointed the wrong way at an LLM-human κ of 0.57, close to your 0.6.\[46\]
- **LLM-vs-LLM agreement as a signal.** It predicts *which items* are right (Pangakis: +19.4 pp accuracy on consistent items) but is a weak *task-level* quality signal.\[29\] Gilardi et al. found ChatGPT's intercoder agreement correlated with its accuracy at only r = 0.36.\[47\] Use it for weighting and active-learning sampling, never as a substitute for the human gold set.
- **Active learning.** Send humans the sentences where the two LLMs disagree *and* the student is uncertain, plus a random slice for unbiased estimates. Keep the random evaluation slice separate from the actively chosen training slice, or your precision estimate will be biased.

## Recommendations (ranked)

| Rank | Approach | Expected quality | Compute (single consumer GPU / CPU) | Use |
|---|---|---|---|---|
| 1 | ModernBERT-base section-in-one-pass tagger, soft-label distilled + gold anchor | ≈ teacher-consensus; benchmark analogues 83-93 F1 on abstracts, far lower on full papers | 149M params, <1 GB VRAM fp16; ~tens of ms per section (estimate); CPU feasible but measure | Primary live labeller |
| 2 | Same with ModernBERT-large | +1-3 points typical for large vs base (assumption; verify) | 395M params; ~3× slower than base | If GPU headroom allows |
| 3 | Cascade: #1 + local 7-14B LLM label-scoring on low-confidence sentences, async | approaches LLM-consensus on hard cases; deferral rate falls with online learning | 7-14B at 4-bit, ~5-10 GB VRAM; 0.3-2 s per deferred section | Background refinement |
| 4 | Frozen sentence embeddings cached + small transformer/BiLSTM over the section | 15-45 F1 below #1 on benchmarks | <10 ms; trivial memory | Instant provisional layer only |
| 5 | SetFit single-sentence classifier | context-blind; good for bootstrap | ~110M; very fast | Day-1 bootstrap |
| 6 | Prompted LLM, free generation, live | 35-53 F1 zero-shot on benchmarks; parse failures | seconds per section | Teacher/offline only |

Concrete plan:
1. Refine the taxonomy from the LLM-LLM confusion matrix (merge or redefine the top confusable pairs).
2. Relabel with both LLMs using label scoring in section context, saving full distributions.
3. Adjudicate ~700 gold sentences (stratified, plus disagreement-targeted).
4. Fine-tune ModernBERT-base on soft labels + gold.
5. Temperature-scale and set the deferral threshold with conformal risk control on gold.
6. Ship with section-level invalidation, debounce and hysteresis.
7. Log deferrals and retrain weekly.

## Caveats

- **Abstract vs full document.** Most SOTA numbers are on abstracts with formulaic structure. Full-paper results (ART ~58% accuracy, κ ≈ 0.55) are much closer to your setting;\[4\] expect ~70-80% accuracy on a 7-move report scheme, not 90%+.
- **Student overfitting teacher noise.** Hard-label training on κ = 0.6 labels teaches the student both LLMs' shared biases.\[48\] Shared errors are invisible to LLM-LLM agreement, so only the human gold set reveals them.
- **Position leakage and gold-label leakage** (see the Brack numbers) can inflate offline scores by 5-20 points.
- **Context-window effects.** Labels change when a neighbouring sentence changes, so cache invalidation must be section-scoped. Truncating very long sections silently degrades labels at the edges; split at subsection boundaries with overlap.
- **Segmentation errors** (abbreviations, citations, lists, equations) propagate. The argument-mining drop from 79.74 to 51.45 F1 under inferred segmentation shows how badly.\[12\]\[13\]
- **Drift.** As authors edit, the document's genre mix shifts. Monitor the deferral rate and the label distribution per document, and re-fit temperature when the deferral rate climbs.
- **Class imbalance.** Rare moves (e.g. qualify) will have the widest precision intervals and the worst calibration. Over-sample them in gold, and report macro-F1, not just accuracy.
- Several sources here are 2025-2026 preprints (e.g., the LLM-classifier confidence and scoring-rule studies, the cybersecurity teacher-student study). Their findings are plausible and consistent with older peer-reviewed work but not yet independently replicated. The latency numbers for this feature are throughput-derived estimates, not measurements.

## Sources

1. [\[1909.04054\] Pretrained Language Models for Sequential Sentence Classification](https://ar5iv.labs.arxiv.org/html/1909.04054)
2. [Pretrained Language Models for Sequential Sentence Classification \[Quick Review\]](https://liner.com/review/pretrained-language-models-for-sequential-sentence-classification)
3. <https://www.inf.uni-hamburg.de/en/inst/ab/lt/publications/2025-fischerbiemann-naacl25demo-dats.pdf>
4. [Proceedings of the 2nd Workshop on Argumentation Mining, pages 1–11,](https://aclanthology.org/W15-0501.pdf)
5. [Towards Domain-Independent Argumentative Zoning: Evidence from Chemistry and Computational Linguistics](https://aclanthology.org/D09-1155.pdf)
6. [Corpora for conceptualisation and zoning of scientiﬁc papers](https://oro.open.ac.uk/58880/1/58880ORO.pdf)
7. [MuLMS-AZ: An Argumentative Zoning Dataset for the Materials Science Domain](https://arxiv.org/pdf/2307.02340)
8. [(PDF) Sequential sentence classification in research papers using cross-domain multi-task learning](https://www.researchgate.net/publication/377595864_Sequential_sentence_classification_in_research_papers_using_cross-domain_multi-task_learning)
9. [\[2310.15638\] CoAnnotating: Uncertainty-Guided Work Allocation between Human and Large Language Models for Data Annotation](https://arxiv.org/abs/2310.15638)
10. [CoAnnotating: Uncertainty-Guided Work Allocation ...](https://aclanthology.org/2023.emnlp-main.92.pdf)
11. [\[2310.15638\] CoAnnotating: Uncertainty-Guided Work Allocation between Human and Large Language Models for Data Annotation](https://ar5iv.labs.arxiv.org/html/2310.15638)
12. [Leveraging Small LLMs for Argument Mining in Education: Argument](https://openreview.net/pdf?id=jw6u4dWiLr)
13. [Leveraging Small LLMs for Argument Mining in Education: Argument Component Identification, Classification, and Assessment](https://arxiv.org/pdf/2502.14389)
14. [Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference](https://hyper.ai/en/papers/2412.13663)
15. [Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast,](https://arxiv.org/pdf/2412.13663)
16. [BioClinical ModernBERT: A State-of-the-Art Long-Context Encoder for Biomedical and Clinical NLP](https://arxiv.org/pdf/2506.10896)
17. [(PDF) Sequential Sentence Classification in Research Papers using Cross-Domain Multi-Task Learning](https://www.researchgate.net/publication/349234517_Sequential_Sentence_Classification_in_Research_Papers_using_Cross-Domain_Multi-Task_Learning)
18. [LLM-Based Weak Annotation for Cybersecurity Tweet Classification: A Teacher-Student Framework](https://arxiv.org/pdf/2610.21254)
19. [LLMaAA: Making Large Language Models as Active Annotators](https://arxiv.org/pdf/2310.19596)
20. [Performance-Guided LLM Knowledge Distillation for Efficient Text Classification at Scale](https://www.alphaxiv.org/abs/2411.05045)
21. [Student as an Inherent Denoiser of Noisy Teacher](https://arxiv.org/pdf/2312.10185)
22. [GitHub - huggingface/setfit: Efficient few-shot learning with Sentence Transformers · GitHub](https://github.com/huggingface/setfit)
23. [When Calibration Depends on the Scoring Rule: Quantized Biomedical LLM Classification](https://arxiv.org/pdf/2608.03854)
24. <https://arxiv.org/pdf/2208.02814v4>
25. [Online Cascade Learning for Efficient Inference over Streams — Lacuna](https://lacuna.tiptreesystems.com/work/online-cascade-learning-for-efficient-inference-over-streams/wrk_5596fde2139f91e540e4894d8afc0254)
26. [iLab at SemEval-2023 Task 11 Le-Wi-Di: Modelling Disagreement or Modelling Perspectives?](https://arxiv.org/pdf/2305.06074)
27. [Federated Learning for Exploiting Annotators’ Disagreements in Natural Language Processing](https://dx.doi.org/10.1162/tacl_a_00664)
28. [GitHub - Andreas-Hum/tinydistill: Distil an LLM classification prompt into a small, fast model that runs on a CPU · GitHub](https://github.com/Andreas-Hum/tinydistill)
29. <https://arxiv.org/html/2306.00176v1>
30. [Can GPT-4 learn to analyse moves in research article abstracts? A PREPRINT](https://arxiv.org/pdf/2407.15612)
31. [Does AI-Generated Scientific Text Follow Human Argumentation Patterns? A CARS-Based Comparison of Research Article Introductions](https://arxiv.org/html/2610.01353)
32. [Cross-Domain Multi-Task Learning for Sequential Sentence Classification in Research Papers](https://arxiv.org/html/2102.06008.pdf)
33. [Cross-Domain Multi-Task Learning for Sequential Sentence Classification in Research Papers](https://arxiv.org/pdf/2102.06008)
34. [Response Time Limits: Article by Jakob Nielsen - NN/G](https://www.nngroup.com/articles/response-times-3-important-limits/)
35. [Nielsen Norman Response Times: 0.1, 1, and 10 Seconds ...](https://www.facebook.com/fb-answers/nielsen-norman-response-times-0-1-1-10-seconds-user-experience/)
36. [The waiting problem in AI products](https://uxdesign.cc/the-waiting-problem-in-ai-products-e7c11fd5a825?gi=226235e5daa0)
37. [On-Device AI at Scale: Grammarly’s Journey to Faster, More Reliable Models](https://www.grammarly.com/blog/engineering/on-device-models-scale/)
38. [How We Reduced Text Input Lag to Improve Web Performance: A Grammarly Case Study](https://www.grammarly.com/blog/engineering/reducing-text-input-lag/)
39. [\[Paper Note\] Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference](https://en.papernotes.org/ACL2025/llm_efficiency/smarter_better_faster_longer_a_modern_bidirectional_encoder_for_fast_memory_effi/)
40. [A new cache in LT - Development - LanguageTool Forum](https://forum.languagetool.org/t/a-new-cache-in-lt/1418)
41. [fix(DS-669): chunk and cache LanguageTool checks by mussbach · Pull Request #7067 · demos-europe/demosplan-core · GitHub](https://github.com/demos-europe/demosplan-core/pull/7067)
42. [Grammarly: Production-Scale NLP Suggestion System with Real-Time Text Processing - ZenML LLMOps Database](https://www.zenml.io/llmops-database/production-scale-nlp-suggestion-system-with-real-time-text-processing)
43. [Calibration of Pre-trained Transformers](https://arxiv.org/abs/2003.07892)
44. <https://arxiv.org/pdf/2003.07892v3>
45. [Can Unconfident LLM Annotations Be Used for Confident Conclusions?](https://arxiv.org/abs/2408.15204)
46. <https://arxiv.org/pdf/2408.15204v2>
47. [ChatGPT outperforms crowd-workersfor text-annotation tasks](https://arxiv.org/html/2303.15056v2)
48. [3 Steps to Distill LLMs: Shrink Your Model and Save Money](https://medium.com/@nomannayeem/3-steps-to-distill-llms-shrink-your-model-and-save-money-08331d94d9df)
