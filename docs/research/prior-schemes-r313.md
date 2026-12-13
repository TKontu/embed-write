# Published roles and marks, public datasets and ready models (R313, MV-45)

2026-12-13. LLM-built desk study, unreviewed. Web reading only: no corpus text, no request to a model about our texts, no weights and no corpus archive downloaded. It is input for rows MV-41, MV-42 and MV-46 and chooses nothing for our scheme.

## 1. What you can take from this, and what is not verified

**What others have done.**

- **Roles.** Argumentative Zoning, CoreSC, PubMed-RCT, CSAbstruct and CARS give each sentence or stretch one main function. All were made for research papers or their abstracts. None was made for reports, guidance or other non-research text.
- **Marks.** Hyland's metadiscourse and the hedge corpora point at words inside a sentence. They say nothing about the sentence's main function, so several can hold at once.
- **Between the two.** Citation function labels a citation, not a sentence. Claim detection asks a yes/no question, but its "claim" means something different in every source (section 3.10).
- **How well people agree.** On full papers, whole schemes reach a kappa of 0.50 to 0.71 (AZ 0.71, AZ-II 0.71 and 0.65, CoreSC 0.50 to 0.57). Single categories spread much more widely: in AZ-II from 0.35 (neutral comparison) to 0.82 (use of other work). The authors of the schemes were themselves annotators in AZ and AZ-II.
- **Hedges against boosters.** In one study of 120 research articles two coders reached kappa 0.97 on hedges and 0.71 on boosters (checked on 9 of the articles).

**What we may use.** This is a reading of the licence texts, not legal advice.

- **Stated licence allows commercial use:** CSAbstruct (Apache 2.0), CaRS-50 and ClaimBuster (CC BY 4.0), the certainty data of Pei and Jurgens (MIT), the IBM claims (CC BY-SA), and the Szeged and CoNLL-2010 hedge data (CC BY-SA: changed versions that are shared must carry the same licence; the biology part of both is BioScope, see 'unclear' below).
- **Non-commercial only:** the AZ corpus, the ART (CoreSC) corpus and AbstRCT. They can serve a private test now. They would have to leave the training data before any commercial use.
- **Unclear, so ask or leave out:** PubMed-RCT (its authors found no licence), SciCite, BioScope and RAAMove (for each, two pages disagree), ACL-ARC citation data, Sci-Arg, the biomedical claim data and Multi-CoreSC (no licence found for the data).
- **Ready models:** none was found for AZ, CoreSC or English CARS. Those found cover hedges and certainty, abstract roles, citation intent and check-worthy claims. Several state no licence, and few were trained on full papers.

**What is not verified.**

- Swales' 1990 book was not opened, nor was Teufel's 2010 book. CARS is described from an annotation manual and papers that apply it.
- Hyland's categories come from his 2017 article, in the accepted manuscript. No agreement figure by Hyland himself was found; the figures are other authors'.
- PubMed-RCT and CSAbstruct do not define their categories in the pages opened. The wording here is ours and is marked so.
- A licence covers what its publisher can license. Whether it also covers the papers' own text was not checked for any dataset.
- Whether a model trained on non-commercial or share-alike data inherits those terms is a legal question that no page opened here answers.
- Section 6 lists the pages that could not be opened.

## 2. How to read the tables

- **Role or mark:** a *role* is the one main thing a sentence does. A *mark* is a yes or no that can hold beside any role (D-091). This column is the author's judgement about the published category. It does not say that we should have it.
- **Agreement** is between people. "k" is the number of annotators and "N" the number of units. A dash means that the source opened gives no figure for that category.
- **Not verified** means that it could not be read at its source.
- **Our use** means private now, possibly commercial later (D-087, D-093).
- Every row links the page that was opened.

## 3. The schemes

### 3.1 Argumentative Zoning (AZ)

**Unit:** sentence, exactly one category. **Text:** conference papers in computational linguistics. **Agreement, whole scheme:** kappa 0.71 (N = 4,261, k = 3; [Teufel and Moens 2002](https://aclanthology.org/J02-4002.pdf), first reported in [Teufel, Carletta and Moens 1999](https://aclanthology.org/E99-1015.pdf)). With only own, other and background: 0.78 (N = 4,031, k = 3). The figures per category set one category against all the rest (Krippendorff's diagnostic).

| Category | In our words | Agreement (kappa, k = 3) | Role or mark | Source |
| --- | --- | --- | --- | --- |
| Aim | States the specific goal of this paper | 0.79 | Role | [2002](https://aclanthology.org/J02-4002.pdf) |
| Textual | Says how the paper or section is laid out | 0.79 | Role | [2002](https://aclanthology.org/J02-4002.pdf) |
| Own | Neutral account of the authors' own work: method, results and discussion together | - | Role | [2002](https://aclanthology.org/J02-4002.pdf) |
| Background | Knowledge the field generally accepts | - | Role | [2002](https://aclanthology.org/J02-4002.pdf) |
| Contrast | Compares with other work, or names its weakness | 0.59 | Role; the comparison alone could be a mark | [2002](https://aclanthology.org/J02-4002.pdf) |
| Basis | Agrees with other work or builds on it | 0.49 | Role; close to a citation function | [2002](https://aclanthology.org/J02-4002.pdf) |
| Other | Neutral account of other researchers' work | - | Role; whose work it is could be a mark | [2002](https://aclanthology.org/J02-4002.pdf) |

The authors name two recurring confusions: own against other work where a paper does not say clearly which is new, and own against background.

### 3.2 AZ-II

**Unit:** sentence, exactly one of 15 categories. **Text:** 30 chemistry papers (3,745 sentences) and 9 computational linguistics papers (1,629 sentences). **Agreement, whole scheme:** Fleiss' kappa 0.71 in chemistry and 0.65 in computational linguistics, k = 3, the three authors ([Teufel, Siddharthan and Batchelor 2009](https://aclanthology.org/D09-1155.pdf)). The figures per category are for chemistry and come from [Liakata et al. 2010](https://aclanthology.org/L10-1440.pdf), table 4; the definitions are in both papers. The guidelines run to 111 pages.

| Category | In our words | Agreement (kappa, k = 3) | Role or mark | Source |
| --- | --- | --- | --- | --- |
| AIM | The specific goal or hypothesis of this paper | 0.80 ± 0.12 | Role | [2010](https://aclanthology.org/L10-1440.pdf) |
| NOV_ADV | What is new or better in the authors' approach | 0.64 ± 0.18 | Role; could be a mark | [2010](https://aclanthology.org/L10-1440.pdf) |
| CO_GRO | Common ground: nobody's particular knowledge claim | 0.69 ± 0.07 | Role | [2010](https://aclanthology.org/L10-1440.pdf) |
| OTHR | Neutral account of a claim that belongs to somebody else | 0.65 ± 0.06 | Role; whose claim it is could be a mark | [2010](https://aclanthology.org/L10-1440.pdf) |
| PREV_OWN | Neutral account of the authors' own earlier claim | 0.60 ± 0.10 | Role; as above | [2010](https://aclanthology.org/L10-1440.pdf) |
| OWN_MTHD | The method of this work | 0.76 ± 0.03 | Role | [2010](https://aclanthology.org/L10-1440.pdf) |
| OWN_FAIL | Something tried in this work that did not succeed | 0.52 ± 0.20 | Role; could be a mark | [2010](https://aclanthology.org/L10-1440.pdf) |
| OWN_RES | A measured or objective outcome of this work | 0.73 ± 0.03 | Role | [2010](https://aclanthology.org/L10-1440.pdf) |
| OWN_CONC | A finding or conclusion that needed reasoning, not just a reading | 0.63 ± 0.04 | Role | [2010](https://aclanthology.org/L10-1440.pdf) |
| CODI | Neutral comparison with another solution | 0.35 ± 0.19 | Role; could be a mark | [2010](https://aclanthology.org/L10-1440.pdf) |
| GAP_WEAK | A gap in the field, or a problem with others' solutions | 0.63 ± 0.17 | Role | [2010](https://aclanthology.org/L10-1440.pdf) |
| ANTISUPP | Clashes with others' results or theory, or claims to beat them | 0.36 ± 0.26 | Role; close to a citation function | [2010](https://aclanthology.org/L10-1440.pdf) |
| SUPPORT | Other work and this work back each other | 0.67 ± 0.15 | Role; close to a citation function | [2010](https://aclanthology.org/L10-1440.pdf) |
| USE | Other work is used in this work | 0.82 ± 0.06 | Role; close to a citation function | [2010](https://aclanthology.org/L10-1440.pdf) |
| FUT | Future work, the authors' own or in general | 0.72 ± 0.18 | Role | [2010](https://aclanthology.org/L10-1440.pdf) |

The seven rarest (SUPPORT, GAP_WEAK, FUT, NOV_ADV, CODI, OWN_FAIL, ANTISUPP) make up 6.7 % of the chemistry sentences together. The line between a result and a conclusion is drawn by whether reasoning was needed ([2009](https://aclanthology.org/D09-1155.pdf)).

### 3.3 CoreSC

**Unit:** sentence, one of 11 categories; two further layers hold properties and links. **Text:** full papers in physical chemistry and biochemistry. **Agreement, whole scheme ([Liakata et al. 2010](https://aclanthology.org/L10-1440.pdf)):** Cohen's kappa 0.57 on one shared paper (N = 255, k = 9, the nine best annotators) and 0.50 on the other papers of phase I (N = 5,022, k = 9, in groups of three). The [corpus page](https://www.aber.ac.uk/en/cs/research/cb/projects/art/art-corpus/) gives an average of 0.55 a group (41 papers, 16 experts). The figures per category are from phase I, one category against the rest.

| Category | In our words | Agreement (Cohen's kappa) | Role or mark | Source |
| --- | --- | --- | --- | --- |
| Hypothesis | A statement not yet confirmed | 0.46 | Role; also what a hedge mark catches | [2010](https://aclanthology.org/L10-1440.pdf) |
| Motivation | Why the investigation is done | 0.46 | Role | [2010](https://aclanthology.org/L10-1440.pdf) |
| Background | Accepted knowledge and earlier work | 0.87 | Role | [2010](https://aclanthology.org/L10-1440.pdf) |
| Goal | The state the investigation aims at | 0.60 | Role | [2010](https://aclanthology.org/L10-1440.pdf) |
| Object | The thing that is the product or main theme of the work | 0.81 | Role | [2010](https://aclanthology.org/L10-1440.pdf) |
| Method | The means used to reach the goal, or a method of earlier work | 0.74 | Role | [2010](https://aclanthology.org/L10-1440.pdf) |
| Experiment | An experimental method | 0.65 | Role | [2010](https://aclanthology.org/L10-1440.pdf) |
| Model | A theoretical model or framework | 0.43 | Role | [2010](https://aclanthology.org/L10-1440.pdf) |
| Observation | Data or phenomena as recorded | 0.79 | Role | [2010](https://aclanthology.org/L10-1440.pdf) |
| Result | A factual statement about what came out | 0.78 | Role | [2010](https://aclanthology.org/L10-1440.pdf) |
| Conclusion | What is inferred from observations and results | 0.89 | Role | [2010](https://aclanthology.org/L10-1440.pdf) |
| Second layer: new or old; advantage or disadvantage | Whether a method or object is new, and whether a good or bad side of it is named | - | Mark | [2010](https://aclanthology.org/L10-1440.pdf) |

**One label or several.** A later corpus lets a sentence carry up to three CoreSC labels ([Ravenscroft et al. 2016](https://aclanthology.org/L16-1650.pdf); 50 papers on cancer risk, 8,501 sentences, k = 3). Micro-averaged kappa between pairs was 0.57 to 0.63 with weights, 0.70 to 0.75 when one shared label is enough, and 0.50 to 0.59 for an exact match. The agreed version kept a single label on 96 % of the sentences.

### 3.4 PubMed-RCT

**Unit:** sentence, one category. **Text:** abstracts of randomised controlled trials in medicine. **Agreement:** none exists, because nobody annotated the sentences. The label is the heading the paper's authors gave the abstract's section, mapped by PubMed to a standard name ([Dernoncourt and Lee 2017](https://aclanthology.org/I17-2052.pdf)). The source gives names only, so the definitions are our reading of the names.

| Category | In our words (not in the source) | Agreement | Role or mark | Source |
| --- | --- | --- | --- | --- |
| Background | What was known before | None, author headings | Role | [2017](https://aclanthology.org/I17-2052.pdf) |
| Objective | What the trial set out to find | None, author headings | Role | [2017](https://aclanthology.org/I17-2052.pdf) |
| Methods | How the trial was done | None, author headings | Role | [2017](https://aclanthology.org/I17-2052.pdf) |
| Results | What was measured | None, author headings | Role | [2017](https://aclanthology.org/I17-2052.pdf) |
| Conclusions | What the authors conclude | None, author headings | Role | [2017](https://aclanthology.org/I17-2052.pdf) |

### 3.5 CSAbstruct

**Unit:** sentence, one category. **Text:** computer science abstracts without fixed headings. **Agreement, whole scheme:** "agreement rate" 75 % on 200 sentences, which is not corrected for chance; five crowd workers a sentence ([Cohan et al. 2019](https://aclanthology.org/D19-1383.pdf)). No figure per category was found. The paper and the dataset page give names only, so the definitions are our reading of the names.

| Category | In our words (not in the source) | Agreement | Role or mark | Source |
| --- | --- | --- | --- | --- |
| Background | The field, the problem, earlier work | - | Role | [dataset page](https://huggingface.co/datasets/allenai/csabstruct) |
| Objective | What the paper sets out to do | - | Role | [dataset page](https://huggingface.co/datasets/allenai/csabstruct) |
| Method | How it is done | - | Role | [dataset page](https://huggingface.co/datasets/allenai/csabstruct) |
| Result | What came out | - | Role | [dataset page](https://huggingface.co/datasets/allenai/csabstruct) |
| Other | None of the four | - | Role (a rest class) | [dataset page](https://huggingface.co/datasets/allenai/csabstruct) |

### 3.6 Swales' CARS

**Unit:** in the manual a segment of any length; in CaRS-50 a sentence. **Text:** introductions of research articles only. **Definitions:** from an [annotation manual for the 1990 model](https://susi.usi.ch/documents/330840/files/Narjes%20Sheikh%20Asadi_Swales%E2%80%99%20CARS%20Model_annotation%20manual.pdf) (University of Lugano, 2025), checked against the list in [Lam and Nnamoko 2024](https://aclanthology.org/2024.codi-1.7.pdf).

**Agreement, whole scheme, two studies:**

- [CaRS-50](https://data.mendeley.com/datasets/kwr9s5c4nk/1): kappa 0.426 on 38 sentences, k = 2, one of them outside the field. One person labelled the rest.
- [A 2026 preprint](https://arxiv.org/pdf/2610.01353): two graduate students were each scored against an expert on 32 introductions, 16 each. Accuracy was 0.752 for steps and 0.911 for moves. This is accuracy, not kappa.

No figure per step between people was taken from either.

| Move and step | In our words | Agreement | Role or mark | Source |
| --- | --- | --- | --- | --- |
| 1.1 Claiming centrality | Says the topic matters or draws much interest | - | Role; importance alone could be a mark | [manual](https://susi.usi.ch/documents/330840/files/Narjes%20Sheikh%20Asadi_Swales%E2%80%99%20CARS%20Model_annotation%20manual.pdf) |
| 1.2 Topic generalisations | Sets the context or defines a term, without a citation | - | Role | [manual](https://susi.usi.ch/documents/330840/files/Narjes%20Sheikh%20Asadi_Swales%E2%80%99%20CARS%20Model_annotation%20manual.pdf) |
| 1.3 Reviewing previous research | Says what was found and by whom; a citation decides | - | Role; the citation itself is a mark | [manual](https://susi.usi.ch/documents/330840/files/Narjes%20Sheikh%20Asadi_Swales%E2%80%99%20CARS%20Model_annotation%20manual.pdf) |
| 2.1A Counter-claiming | Says earlier work is wrong | - | Role | [manual](https://susi.usi.ch/documents/330840/files/Narjes%20Sheikh%20Asadi_Swales%E2%80%99%20CARS%20Model_annotation%20manual.pdf) |
| 2.1B Indicating a gap | Says something is missing | - | Role | [manual](https://susi.usi.ch/documents/330840/files/Narjes%20Sheikh%20Asadi_Swales%E2%80%99%20CARS%20Model_annotation%20manual.pdf) |
| 2.1C Raising a question | Says something is unclear | - | Role | [manual](https://susi.usi.ch/documents/330840/files/Narjes%20Sheikh%20Asadi_Swales%E2%80%99%20CARS%20Model_annotation%20manual.pdf) |
| 2.1D Continuing a tradition | Says earlier work needs extending | - | Role | [manual](https://susi.usi.ch/documents/330840/files/Narjes%20Sheikh%20Asadi_Swales%E2%80%99%20CARS%20Model_annotation%20manual.pdf) |
| 3.1A Outlining purposes | Gives the aim, question or hypothesis | - | Role | [manual](https://susi.usi.ch/documents/330840/files/Narjes%20Sheikh%20Asadi_Swales%E2%80%99%20CARS%20Model_annotation%20manual.pdf) |
| 3.1B Announcing present research | Describes this study and why its method was chosen | - | Role | [manual](https://susi.usi.ch/documents/330840/files/Narjes%20Sheikh%20Asadi_Swales%E2%80%99%20CARS%20Model_annotation%20manual.pdf) |
| 3.2 Announcing principal findings | Sums up the main findings or their implications | - | Role | [manual](https://susi.usi.ch/documents/330840/files/Narjes%20Sheikh%20Asadi_Swales%E2%80%99%20CARS%20Model_annotation%20manual.pdf) |
| 3.3 Indicating structure | Says how the rest of the article is laid out | - | Role | [manual](https://susi.usi.ch/documents/330840/files/Narjes%20Sheikh%20Asadi_Swales%E2%80%99%20CARS%20Model_annotation%20manual.pdf) |

**Two related schemes, met on the way:**

| Scheme | Categories in our words | Unit and text | Agreement | Role or mark | Source |
| --- | --- | --- | --- | --- | --- |
| RAAMove, a move scheme for abstracts | Background; gap; purpose; method; result; conclusion (sums up or goes beyond); implication (drawn, not stated); contribution (value in theory or practice) | Sentence; abstracts in AI and engineering | The repository says kappa 0.785, k = 6. The paper says the usual agreement test was **not** done. The two do not fit, so treat it as unsettled | Roles | [repository](https://github.com/ljk1228/RAAMove), [paper](https://arxiv.org/pdf/2403.15872) |
| Related-work labels | State of the field, with or without a citation; cited work described, compared, praised or criticised; own work described, built on, like or unlike others', or filling a gap; text layout | Sentence; related-work sections in computer science | Cohen's kappa 0.77 (N = 955, k = 2), raw 80.1 % | Roles; several fold a mark (cites, praises, criticises) into the role | [Casey et al. 2019](https://aclanthology.org/W19-4011.pdf) |

### 3.7 Hyland's metadiscourse

**Unit:** a word or phrase, judged in its context. **Text:** academic writing. **Definitions:** [Hyland 2017, accepted manuscript](https://ueaeprints.uea.ac.uk/id/eprint/71001/1/Accepted_manuscript.pdf), his table of the interpersonal model. All ten can stand in one sentence beside any role.

**Agreement, two studies by others:**

- **A**, [Hu and Cao 2015](https://repository.nie.edu.sg/server/api/core/bitstreams/98a31fe0-133e-49a8-a17e-80d10507659b/content): 120 research articles in three social sciences; Cohen's kappa by two coders on 9 of them. Only the five "interactional" categories.
- **B**, [Guan, Alta and Bloem 2025](https://aclanthology.org/2025.codi-1.3.pdf): learners' English, spoken and written, 575,541 tokens; Cohen's kappa per token, k = 2; macro average 0.79. It uses another list of 21 labels, so the figure is for the **nearest** label, not the same one.

| Category | In our words | Agreement | Role or mark | Source |
| --- | --- | --- | --- | --- |
| Transitions | Link main clauses by meaning (and, but, thus) | B 0.93 (organising statements) | Mark | [2017](https://ueaeprints.uea.ac.uk/id/eprint/71001/1/Accepted_manuscript.pdf) |
| Frame markers | Name a step, a sequence or a stage of the text | B 0.91 (managing topics), 0.95 (enumerating) | Mark; a role when the whole sentence does it | [2017](https://ueaeprints.uea.ac.uk/id/eprint/71001/1/Accepted_manuscript.pdf) |
| Endophoric markers | Point to another part of the same text | B 0.79 | Mark; a role when the whole sentence does it | [2017](https://ueaeprints.uea.ac.uk/id/eprint/71001/1/Accepted_manuscript.pdf) |
| Evidentials | Point to a source outside the text | B 0.88 (providing evidentials) | Mark | [2017](https://ueaeprints.uea.ac.uk/id/eprint/71001/1/Accepted_manuscript.pdf) |
| Code glosses | Explain or exemplify what was just said | B 0.78 (reformulating), 0.74 (exemplifying) | Mark; a role when the whole sentence does it | [2017](https://ueaeprints.uea.ac.uk/id/eprint/71001/1/Accepted_manuscript.pdf) |
| Hedges | Hold back full commitment to a statement | A 0.97; B 0.85 | Mark | [2017](https://ueaeprints.uea.ac.uk/id/eprint/71001/1/Accepted_manuscript.pdf) |
| Boosters | Stress force or certainty | A 0.71; B 0.78 | Mark | [2017](https://ueaeprints.uea.ac.uk/id/eprint/71001/1/Accepted_manuscript.pdf) |
| Attitude markers | Show the writer's feeling or judgement about a statement | A 0.91 | Mark | [2017](https://ueaeprints.uea.ac.uk/id/eprint/71001/1/Accepted_manuscript.pdf) |
| Engagement markers | Address the reader or draw them in | A 0.96 | Mark | [2017](https://ueaeprints.uea.ac.uk/id/eprint/71001/1/Accepted_manuscript.pdf) |
| Self mentions | Refer to the authors themselves | A 0.98 | Mark | [2017](https://ueaeprints.uea.ac.uk/id/eprint/71001/1/Accepted_manuscript.pdf) |

Hu and Cao warn that form does not decide: "should" can be a hedge, an attitude marker or an instruction to the reader, depending on the sentence. Hyland himself writes that there is little agreement on where metadiscourse ends.

### 3.8 Hedges and certainty

| Category | In our words | Unit and text | Agreement | Role or mark | Source |
| --- | --- | --- | --- | --- | --- |
| BioScope: speculation | A cue word says that something is uncertain or only possible; its reach in the sentence is marked too. A question counts only if it holds such a word | Cue word and its reach; clinical records, biology papers and abstracts | F-score of one annotator against the other (k = 2) for the cue: 84.01 clinical, 79.12 abstracts, 77.60 full papers. Full reach: 81.90, 76.72, 62.50. Not kappa | Mark | [corpus page](https://rgai.inf.u-szeged.hu/node/105), [paper](https://aclanthology.org/W08-0606.pdf) |
| BioScope: negation | A cue word says that something does not exist or did not happen | As above | Cue: 90.70 clinical, 91.46 abstracts, 79.42 full papers | Mark | [corpus page](https://rgai.inf.u-szeged.hu/node/105) |
| CoNLL-2010: uncertain sentence, biology | The sentence holds at least one hedge cue | Sentence; biology abstracts and papers | Two annotators, a third settled; no figure found | Mark | [overview](https://aclanthology.org/W10-3001.pdf) |
| CoNLL-2010: weasel, Wikipedia | The wording suggests something important but is vague, evasive or without a source. Also covers sweeping generalisation, superlatives and "clearly", which Hyland would call a booster | Sentence; Wikipedia paragraphs | As above | Mark | [overview](https://aclanthology.org/W10-3001.pdf) |
| Szeged: epistemic | Possible, but not known to be true or false | Cue word; biology, news, Wikipedia | No figure read (see section 6) | Mark | [Szarvas et al. 2012](https://aclanthology.org/J12-2004.pdf) |
| Szeged: doxastic | Somebody believes it | As above | As above | Mark | [2012](https://aclanthology.org/J12-2004.pdf) |
| Szeged: investigation | It is being examined, the answer is not in yet | As above | As above | Mark; "we examined" may also be a role | [2012](https://aclanthology.org/J12-2004.pdf) |
| Szeged: condition | True only if something else is | As above | As above | Mark | [2012](https://aclanthology.org/J12-2004.pdf) |
| Sentence-level certainty | How certain a finding sounds, on a six-point scale | Sentence that reports a finding; news and abstracts | Krippendorff's alpha 0.67; at least two annotators each on 1,000 findings | Mark (a scale, not a yes or no) | [Pei and Jurgens 2021](https://arxiv.org/pdf/2109.14776) |
| Aspect-level certainty | Whether number, extent, probability, condition, suggestion or framing is present, and stated as certain or uncertain | As above | Average alpha 0.57 over the six; three annotators | Mark | [2021](https://arxiv.org/pdf/2109.14776) |

Pei and Jurgens also find that counting hedge words explains only part of how certain a sentence sounds (r = 0.55).

### 3.9 Citation function

**Unit:** one citation with the text around it, not a sentence. A sentence with two citations can have two functions. In our sense these are therefore neither role nor mark as they stand. The nearest use is as kinds of a *cites a source* mark.

**Agreement, whole schemes:**

- [Teufel, Siddharthan and Tidhar 2006](https://aclanthology.org/W06-1613.pdf), computational linguistics papers: kappa 0.72 (12 categories, N = 548, k = 3, the authors).
- [Jurgens et al. 2018](https://aclanthology.org/Q18-1028.pdf), 52 papers of the ACL Anthology: two annotators on everything, then settled; no agreement figure found in the paper.
- [Cohan et al. 2019, SciCite](https://aclanthology.org/N19-1361.pdf), computer science and medicine: crowd workers, 3.74 labels a sentence on average; one expert agreed with them on 86 % of 100 samples, not corrected for chance.

No figure between people per category was found.

| Scheme and category | In our words | Agreement | Role or mark | Source |
| --- | --- | --- | --- | --- |
| Teufel: Weak | Names a weakness of the cited work | - | Kind of citation | [2006](https://aclanthology.org/W06-1613.pdf) |
| Teufel: CoCoGM | Neutral comparison of goals or methods | - | Kind of citation | [2006](https://aclanthology.org/W06-1613.pdf) |
| Teufel: CoCo- | Says own work is better than the cited work | - | Kind of citation | [2006](https://aclanthology.org/W06-1613.pdf) |
| Teufel: CoCoR0 | Neutral comparison of results | - | Kind of citation | [2006](https://aclanthology.org/W06-1613.pdf) |
| Teufel: CoCoXY | Compares two cited works with each other | - | Kind of citation | [2006](https://aclanthology.org/W06-1613.pdf) |
| Teufel: PBas | The cited work is the starting point | - | Kind of citation | [2006](https://aclanthology.org/W06-1613.pdf) |
| Teufel: PUse | Uses its tools, data or definitions as they are | - | Kind of citation | [2006](https://aclanthology.org/W06-1613.pdf) |
| Teufel: PModi | Uses them with changes | - | Kind of citation | [2006](https://aclanthology.org/W06-1613.pdf) |
| Teufel: PMot | Speaks well of it to motivate own work | - | Kind of citation | [2006](https://aclanthology.org/W06-1613.pdf) |
| Teufel: PSim | Says own and cited work are alike | - | Kind of citation | [2006](https://aclanthology.org/W06-1613.pdf) |
| Teufel: PSup | Own and cited work back each other | - | Kind of citation | [2006](https://aclanthology.org/W06-1613.pdf) |
| Teufel: Neut | Neutral mention, or too little to tell; 62.7 % of citations | - | Kind of citation (a rest class) | [2006](https://aclanthology.org/W06-1613.pdf) |
| Jurgens: Background | Gives information relevant to the field | - | Kind of citation | [2018](https://aclanthology.org/Q18-1028.pdf) |
| Jurgens: Motivation | Shows why data, goals or methods are needed | - | Kind of citation | [2018](https://aclanthology.org/Q18-1028.pdf) |
| Jurgens: Uses | Uses the cited data or methods | - | Kind of citation | [2018](https://aclanthology.org/Q18-1028.pdf) |
| Jurgens: Extension | Develops them further | - | Kind of citation | [2018](https://aclanthology.org/Q18-1028.pdf) |
| Jurgens: Comparison or contrast | States likeness or difference | - | Kind of citation | [2018](https://aclanthology.org/Q18-1028.pdf) |
| Jurgens: Future | Names the cited work as a path for later | - | Kind of citation | [2018](https://aclanthology.org/Q18-1028.pdf) |
| SciCite: Background | Gives context on a problem, concept or topic | - | Kind of citation | [2019](https://aclanthology.org/N19-1361.pdf) |
| SciCite: Method | Uses a method, tool, approach or dataset | - | Kind of citation | [2019](https://aclanthology.org/N19-1361.pdf) |
| SciCite: Result comparison | Compares own results with those of others | - | Kind of citation | [2019](https://aclanthology.org/N19-1361.pdf) |

### 3.10 Claim detection

"Claim" has no common meaning across these sources. Labels from one are no test of another.

| Source and category | In our words | Unit and text | Agreement | Role or mark | Source |
| --- | --- | --- | --- | --- | --- |
| Essays: major claim | The author's stand on the topic | Span; student essays | Fleiss' kappa 0.877 by sentence (N = 1,441, k = 3) | Role | [Stab and Gurevych 2017](https://aclanthology.org/J17-3005.pdf) |
| Essays: claim | The central statement of one argument, for or against the stand | As above | 0.635 | Role | [2017](https://aclanthology.org/J17-3005.pdf) |
| Essays: premise | A reason given for a claim or another premise | As above | 0.833 | Role | [2017](https://aclanthology.org/J17-3005.pdf) |
| Sci-Arg: own claim | An argued statement about the authors' own work | Span; computer graphics papers | F1 between four annotators, shown only as a chart; not read | Role | [Lauscher et al. 2018](https://aclanthology.org/W18-5206.pdf) |
| Sci-Arg: background claim | An argued statement about related work or common practice | As above | As above | Role; whose claim it is could be a mark | [2018](https://aclanthology.org/W18-5206.pdf) |
| Sci-Arg: data | A fact, reference or example given for or against a claim | As above | As above | Role | [2018](https://aclanthology.org/W18-5206.pdf) |
| AbstRCT: claim | The authors' concluding statement on the outcome of the trial; a major claim is the more general one | Span; abstracts of medical trials | Fleiss' kappa 0.68 for claim against evidence, 0.72 for argued or not (30 abstracts; the paper says both two and three annotators) | Role | [Mayer et al. 2020](https://ecai2020.eu/papers/1470_paper.pdf) |
| AbstRCT: evidence | An observation or measurement that backs or attacks a claim | As above | As above | Role | [2020](https://ecai2020.eu/papers/1470_paper.pdf) |
| Biomedical claim | Says something is better, proposes something new, or reports a new finding or cause | Sentence; biomedical abstracts | Fleiss' kappa 0.629; pairs 0.575 to 0.678 (k = 3) | Yes/no label, so a mark in form; a role in content | [Achakulvisut et al. 2019](https://arxiv.org/pdf/1907.00962) |
| Context-dependent claim | A short general statement for or against a **given** topic | Span; Wikipedia | Average kappa 0.39 between pairs (k = 5, at confirmation) | Neither: needs a topic | [Levy et al. 2014](https://aclanthology.org/C14-1141.pdf) |
| ClaimBuster: check-worthy factual | A factual claim the public would want checked | Sentence; US presidential debates | No chance-corrected figure found; the label is a majority of screened coders | Mark | [Arslan et al. 2020](https://arxiv.org/pdf/2004.14425) |
| ClaimBuster: unimportant factual | A factual claim not worth checking | As above | As above | Mark | [2020](https://arxiv.org/pdf/2004.14425) |
| ClaimBuster: non-factual | Opinion, belief, or most questions | As above | As above | Mark | [2020](https://arxiv.org/pdf/2004.14425) |

## 4. Public datasets

**What the licence clauses mean for us:**

- **CC BY:** [any purpose, even commercially](https://creativecommons.org/licenses/by/4.0/), if the source is named and changes are stated.
- **CC BY-SA:** [the same](https://creativecommons.org/licenses/by-sa/4.0/), but a changed version that is shared must carry the same licence.
- **CC BY-NC and CC BY-NC-SA:** [not for commercial purposes](https://creativecommons.org/licenses/by-nc/3.0/), meaning use primarily intended for commercial advantage or payment. Private testing fits the wording; a product does not.
- **No licence stated:** no permission was given, even if the file can be downloaded.

| Dataset | Size | Licence as stated there | Our use: private now / commercial later | Kind of text | Could be a baseline or extra data for | Publisher's page |
| --- | --- | --- | --- | --- | --- | --- |
| AZ corpus | 80 papers; 12,188 sentences by the [2002 paper](https://aclanthology.org/J02-4002.pdf). One annotator a sentence | CC BY-NC 2.0 UK. The author asks for a courtesy email on download | Yes / no (NC clause) | Computational linguistics papers, 1990s | Roles in full papers | [Cambridge](https://www.cl.cam.ac.uk/~sht25/AZ_corpus.html) |
| AZ corpus, converted copy | 12,818 English sentences (10,254 and 2,564), 630 more than the paper gives; cause not known | CC BY-NC 2.0 | As above | As above, plus a machine-translated German copy | As above | [Hugging Face](https://huggingface.co/datasets/samirmsallem/argumentative_zoning_multilingual) |
| AZ-II chemistry corpus | 61 papers, 30 by three annotators ([2010 paper](https://aclanthology.org/L10-1440.pdf)) | Not verified; no download page found | Not verified | Chemistry papers | Roles in full papers | No page found |
| ART corpus (CoreSC) | 225 papers, 35,040 sentences | CC BY-NC 3.0 | Yes / no (NC clause) | Physical chemistry and biochemistry papers | Roles in full papers | [Aberystwyth](https://www.aber.ac.uk/en/cs/research/cb/projects/art/art-corpus/) |
| Multi-CoreSC | 50 papers, 8,501 sentences | Not verified; none seen on the start page | Ask first | Papers on cancer risk | Roles; how often one label is too few | [project](http://www.sapientaproject.com/), [paper](https://aclanthology.org/L16-1650.pdf) |
| Dr. Inventor | 40 papers; 10,777 sentences by the [2016 paper](https://aclanthology.org/L16-1492.pdf), 10,789 by the [2015 paper](https://aclanthology.org/W15-1605.pdf). Kappa 0.67 (Cohen, micro, k = 3) | Not verified; its page did not open. The 2015 paper says most of the papers are under copyright | Ask first | Computer graphics papers | Roles: background, challenge, approach, outcome, future work. Marks: advantage, disadvantage, novelty, common practice, limitation | Not opened; [2016 paper](https://aclanthology.org/L16-1492.pdf) |
| Sci-Arg | The same 40 papers; 5,445 own claims, 2,751 background claims, 4,093 data | No licence on the download page. A [third-party card](https://huggingface.co/datasets/pie/sciarg) says MIT, but links the licence of a software tool | Ask first | Computer graphics papers | Claims in full papers | [Mannheim](http://data.dws.informatik.uni-mannheim.de/sci-arg/), [repository](https://github.com/anlausch/sciarg_resource_analysis) |
| PubMed 200k and 20k RCT | 195,654 abstracts, 2.3 million sentences; the small set has 20,000 abstracts | None. The authors write that they see no licence for the PubMed data, and quote the library: some abstracts may be under copyright and the user must find out | Unclear / unclear | Abstracts of medical trials | Abstract roles; large but with author headings as labels | [GitHub](https://github.com/Franck-Dernoncourt/pubmed-rct) |
| CSAbstruct | 2,189 abstracts, 6.7 sentences each on average | Apache 2.0, on the dataset page and in the [repository](https://github.com/allenai/sequential_sentence_classification) | Yes / yes (keep the licence notice) | Computer science abstracts | Abstract roles | [Hugging Face](https://huggingface.co/datasets/allenai/csabstruct) |
| CaRS-50 | 50 introductions. Sentence count not stated; 38 sentences are "approximately 3 %", so roughly 1,300 | CC BY 4.0 | Yes / yes (name the source) | Biology preprints, introductions | CARS steps; labels of one person | [Mendeley Data](https://data.mendeley.com/datasets/kwr9s5c4nk/1) |
| RAAMove, released part | 400 abstracts, 3,069 sentences; the paper's full set has 33,988 instances | CC BY 4.0 in the readme; the [paper](https://arxiv.org/pdf/2403.15872) says only "available for academic research purposes". The abstracts come partly from commercial journals; whether the licence can cover them is not stated | Yes / yes by the readme, with both doubts: ask first | AI and engineering abstracts | Abstract roles with gap, implication, contribution | [GitHub](https://github.com/ljk1228/RAAMove) |
| Metadiscourse in learners' English | 2,977 texts, 575,541 tokens | Not published; on request from the authors | Ask first | Learners' spoken and written English | Hedges, boosters, evidentials and 18 more | [GitHub](https://github.com/W-Guan/Automatic-MD-annotation-with-XLNet) |
| BioScope | 20,879 sentences: 6,383 clinical, 2,624 papers, 11,872 abstracts ([paper](https://aclanthology.org/W08-0606.pdf)) | The pages disagree. Corpus page: "for research purposes". Paper: free for research, "a modest price for business use". [Same group's later page](https://rgai.inf.u-szeged.hu/node/160): CC BY-SA. [Third-party card](https://huggingface.co/datasets/bigbio/bioscope): CC BY 2.0 | Yes / ask the publisher first | Clinical and biology text | Hedges, negation | [Szeged](https://rgai.inf.u-szeged.hu/node/105) |
| CoNLL-2010 | Biology: 14,541 training and 5,003 test sentences (790 uncertain). Wikipedia: 11,111 and 9,634 (2,484 and 2,234 uncertain) | CC BY-SA, stated in the [overview paper](https://aclanthology.org/W10-3001.pdf); version not given | Yes / yes, with share-alike. The biology part is BioScope, see above | Biology papers, Wikipedia | Hedged sentence, yes or no | [Szeged](https://rgai.inf.u-szeged.hu/node/118) |
| Szeged Uncertainty Corpus | 43,352 sentences, 9,546 cues ([2012 paper](https://aclanthology.org/J12-2004.pdf)) | CC BY-SA; version not given | Yes / yes, with share-alike | Biology, Wikipedia, news | Four kinds of hedge | [Szeged](https://rgai.inf.u-szeged.hu/node/160) |
| Certainty in science communication | 1,551 findings with sentence labels, 1,760 with aspect labels ([paper](https://arxiv.org/pdf/2109.14776)) | MIT on the repository; the source texts are news and abstracts, whose rights are not discussed there | Yes / yes by the licence, with that doubt | Findings in news and abstracts | How certain a sentence sounds | [GitHub](https://github.com/Jiaxin-Pei/Certainty-in-Science-Communication) |
| SciCite | 11,020 citations from 6,627 papers ([paper](https://aclanthology.org/N19-1361.pdf)) | Unclear. The repository, which links the data, carries Apache 2.0; the same publisher's [dataset card](https://huggingface.co/datasets/allenai/scicite) says "unknown" | Yes, with that doubt / ask first | Computer science and medicine | Kind of citation | [GitHub](https://github.com/allenai/scicite) |
| Citation function (ACL-ARC) | "Nearly 2,000" citations; 1,941 from 186 papers as counted in the [SciCite paper](https://aclanthology.org/N19-1361.pdf) | None stated on the project page or in the repository | Ask first | Computational linguistics papers | Kind of citation | [project page](http://jurgens.people.si.umich.edu/citation-function/), [GitHub](https://github.com/davidjurgens/citation-function) |
| Biomedical claims | 1,500 abstracts, 11,702 sentences, 2,276 of them claims | None stated | Ask first | Biomedical abstracts | New finding, yes or no | [GitHub](https://github.com/titipata/detecting-scientific-claim) |
| AbstRCT | 659 abstracts (159 and 500, [paper](https://ecai2020.eu/papers/1470_paper.pdf)); 2,808 evidence, 1,265 claims, 125 major claims | CC BY-NC-SA 4.0 | Yes / no (NC clause) | Abstracts of medical trials | Claim against evidence | [GitLab](https://gitlab.com/tomaye/abstrct/-/raw/master/README.md) |
| Argument Annotated Essays 2 | 402 essays ([paper](https://aclanthology.org/J17-3005.pdf)) | Not verified. The [catalogue entry](https://b2find.eudat.eu/dataset/299cea5f-f7d1-5349-a347-dd47d552687b) says only "open access" and "License description"; the publisher's page refuses automated readers | Read the licence by hand first | Student essays | Claim and reason | [TU Darmstadt, via the catalogue](https://b2find.eudat.eu/dataset/299cea5f-f7d1-5349-a347-dd47d552687b) |
| IBM claims and evidence 2014 | 1,392 claims for 33 topics | CC BY-SA 3.0; copyright Wikipedia and IBM | Yes / yes, with share-alike | Wikipedia | Claims on a given topic; needs a topic | [IBM](https://research.ibm.com/labs/israel/project-debater-datasets) |
| ClaimBuster | 23,533 sentences (22,501 and 1,032, [paper](https://arxiv.org/pdf/2004.14425)) | CC BY 4.0 | Yes / yes (name the source) | US presidential debates | Factual against opinion | [Zenodo](https://zenodo.org/records/3836810) |

## 5. Ready models

Only models whose page was opened. No model was run, so every score is the publisher's own, on its own test data. "File" is the size of the weights listed there. A model's licence does not settle the terms of the data it was trained on (section 4).

| Model | What it does | Trained on | File | Licence as stated there | Our use: private now / commercial later | Could be a baseline for | Page |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HEDGEhog | Labels each word as certain or as one of four kinds of hedge. Publisher's F1 on epistemic cues 0.88 | Szeged Uncertainty Corpus: biology, Wikipedia, news | 431 MB | MIT | Yes / yes by the model's licence; the data are CC BY-SA | *Hedged*: any hedge word in the sentence | [jeniakim/hedgehog](https://huggingface.co/jeniakim/hedgehog) |
| BERTweet-Hedge | Sentence hedged, yes or no. Publisher's F1 0.8765 | The Wikipedia part of the same corpus; made for social media | 540 MB | MIT | As above | *Hedged*, on far-off text | [ChrisLiewJY/BERTweet-Hedge](https://huggingface.co/ChrisLiewJY/BERTweet-Hedge) |
| Sentence-level certainty | Scores how certain a finding sounds. In the [paper](https://arxiv.org/pdf/2109.14776) a SciBERT reaches r = 0.63 with people | Findings in news and abstracts | 440 MB | None on the model page; the [authors' repository](https://github.com/Jiaxin-Pei/Certainty-in-Science-Communication) is MIT | Yes, with that doubt / ask first | *Hedged* at the low end; perhaps *boosted* at the high end, which its source does not test | [pedropei/sentence-level-certainty](https://huggingface.co/pedropei/sentence-level-certainty) |
| Aspect-level certainty | The same by aspect (number, extent, probability and so on) | As above | 440 MB | As above | As above | Uncertain numbers; suggestions | [pedropei/aspect-level-certainty](https://huggingface.co/pedropei/aspect-level-certainty) |
| PubMed-RCT SciBERT | One of five abstract roles, a sentence at a time. No score and no description | By its name PubMed-RCT; not stated | 440 MB | None stated | No permission stated; ask first | Abstract roles | [gubartz/cls_scibert_pubmed_rct](https://huggingface.co/gubartz/cls_scibert_pubmed_rct) |
| CSAbstruct DistilBERT | One of five abstract roles. No score given | CSAbstruct | 268 MB | None stated | No permission stated; ask first | Abstract roles | [typeof/distilbert_base_uncased_csabstruct](https://huggingface.co/typeof/distilbert_base_uncased_csabstruct) |
| ArguminSci | Five tools for computer graphics papers: argument parts, roles, citation purpose, aspects, summary relevance | Dr. Inventor with Sci-Arg | Not verified | The [code](https://github.com/anlausch/ArguminSci) is MIT; the models lie on another server, where no licence is stated | Yes, with that doubt / ask first | Roles and claims in full papers; the only full-paper models found. Software of 2018 | [Mannheim](http://data.dws.informatik.uni-mannheim.de/arguminsci/) |
| RhetoriBERT | Turns a sentence into a vector by its rhetorical function; gives no label | 35,934 training pairs by its card | 547 MB | Apache 2.0 | Yes / yes | None directly; it groups sentences by function | [KaiserML/RhetoriBERT](https://huggingface.co/KaiserML/RhetoriBERT) |
| Swales moves, Portuguese | One of six moves | 52 Portuguese abstracts, multiplied to 1,409 examples | 266 MB | MIT | Yes / yes | None for English; the only CARS-type model found | [Brunovncs/distilbert-swales-rhetorical-moves](https://huggingface.co/Brunovncs/distilbert-swales-rhetorical-moves) |
| SciCite models of the authors | Background, method or result comparison; also one for ACL-ARC | SciCite, ACL-ARC | Not verified | The repository is Apache 2.0 | Yes / ask first (data, section 4) | Kind of citation. Needs Python 3.6 and AllenNLP | [allenai/scicite](https://github.com/allenai/scicite) |
| SciCite SciBERT | The same three. Publisher's macro F1 0.8431 | SciCite | 440 MB | Apache 2.0 | As above | Kind of citation | [lostelf/…scicite_finetuned](https://huggingface.co/lostelf/scibert_scivocab_uncased_scicite_finetuned) |
| SciCite Qwen 2.5 14B | The same three, by prompt | SciCite | 14.8 billion weights, about 29.5 GB in six files | Apache 2.0 | As above | Kind of citation | [sknow-lab/Qwen2.5-14B-CIC-SciCite](https://huggingface.co/sknow-lab/Qwen2.5-14B-CIC-SciCite) |
| Biomedical claim model | Sentence is a claim, yes or no; also abstract roles | Biomedical claims, PubMed-RCT | Not verified | None stated | No permission stated; ask first | New finding, yes or no | [titipata/detecting-scientific-claim](https://github.com/titipata/detecting-scientific-claim) |
| ClaimBuster DeBERTa | Three classes; names not stated on the card. Publisher's macro F1 0.753 | ClaimBuster, by its name | 738 MB | None stated | No permission stated; ask first | Factual against opinion, on far-off text | [whispAI/ClaimBuster-DeBERTaV2](https://huggingface.co/whispAI/ClaimBuster-DeBERTaV2) |

**Looked at and left out:**

- [IDIRLab/claimbuster-distilbert](https://huggingface.co/IDIRLab/claimbuster-distilbert) and [nianlong/scibert-citation-intent-classifier](https://huggingface.co/nianlong/scibert-citation-intent-classifier): the first page lists no weights. The second lists one checkpoint file (`model_batch_515.pt`, 440 MB, Apache 2.0) with no description, label names or loading code.
- [Nithiwat/mdeberta-v3-base_claim-detection](https://huggingface.co/Nithiwat/mdeberta-v3-base_claim-detection): does not say what its labels mean.
- [arthurbra/sequential-sentence-classification](https://github.com/arthurbra/sequential-sentence-classification): code to train on PubMed, NICTA-PIBOSO, Dr. Inventor and ART together, with no trained model offered and no licence stated.

**Not found:** a ready model for AZ or AZ-II, for CoreSC outside the old SAPIENTA service, for English CARS, for Hyland's ten categories, or for boosters. The search covered Hugging Face names and a few web searches on 2026-12-13. It does not prove that none exists.

## 6. What could not be opened, and how this was made

- **Swales 1990; Teufel 2010 (books).** Not looked for in full text. Here: CARS from the manual; AZ from the papers.
- **Hyland and Tse 2004; Hyland 2005 (book).** No open publisher's copy found. A copy of the book on a course site was searched for agreement figures; none turned up. It is not used as a source, since its rights are unclear. Here: definitions from the 2017 manuscript.
- **Liakata et al. 2012, Bioinformatics.** The publisher refused the request. Here: CoreSC from the 2010 and 2016 papers.
- **CoreSC guidelines (core.ac.uk).** Refused. Here: the same.
- **BioScope 2008, journal version.** The page needs JavaScript. Here: the workshop paper and corpus page were used.
- **Dr. Inventor corpus page.** The address does not resolve. Here: licence not verified.
- **Argument Annotated Essays, publisher's page.** Guarded against automated readers; not worked around. Here: licence not verified.
- **NICTA-PIBOSO.** The article page needs JavaScript and no dataset page was opened. Here: left out of the tables.
- **Szarvas et al. 2012.** Opened; only the definitions and the corpus table were read closely. Here: no agreement figure given; it may have one.
- **Sci-Arg agreement.** Only a chart. Here: no figure.

**Method.** Papers were fetched from their publishers or arXiv and read as extracted text. Repositories, dataset cards and licence files were read at their own pages. Licences of GitHub repositories were read from the file or from GitHub's own licence field. Requests carried a generic client name and nothing about us. The operator's research report in this folder was used for leads only; no figure here rests on it.

**Where the sources and the operator's report differ.** The report gives CoreSC agreement as about 0.55 to 0.57. The 2010 paper also gives 0.50, on the larger part of the same phase (N = 5,022).
