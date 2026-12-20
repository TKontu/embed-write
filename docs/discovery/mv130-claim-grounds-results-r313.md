# MV-130 Step 2: two local readers do not share a definition of "grounds given"; MV-130 ends

- **The end, `no_shared_definition`, in D-163's words:** "Neither level under item 4: no shared definition; MV-130 ends and MV-131 does not use grounds."
- **The condition that gave it:** both levels were measured, and at both the agreement on given or not given is far under its bar. Kappa is 0.2261 on the section and 0.3763 on the paragraph (bar 0.60); the lower ends are 0.0839 and 0.2464 (bar 0.50). On the section both readers also say "given" too often: 0.9078 and 0.9063, and 0.90 is the most allowed.
- **No level goes to the window.** Item 5 would have stopped both levels too: it holds for neither reader at either level.
- **A missed bar is not "grounds are not stated".** Both readers say "given" for most claims. They do not agree on which claims lack grounds: on the paragraph at least one reader says "not given" for 92 claims, and both say it for 29 of them.
- **The design was strong enough to see a shared definition.** With 80 % of the claims given, a true kappa of 0.70 reaches both bars in 94 % of simulated runs; with 90 % given, in 76 % (both figures leave out the bar on the share "given"). Here even the upper ends of the intervals, 0.3818 and 0.5053, are under 0.60. See section 5.
- **How it may be read:** two local models agreeing is not correctness, and their not agreeing does not say which one is wrong. No person judged a claim or its grounds. All of it is LLM-built and provisional. It adds no label to the frozen scheme, changes no flag or default and is no gate pass.
- **Run:** lane R313/A639, 2026-12-20, base `d919825c30b74e8617eb61c5242db0f6d52b4266`, `$0.00`, public text only, `test_half` not opened. One attempt, one wording, no repair.
- **Frozen by:** `docs/discovery/mv130-claim-grounds-r313.md` and `experiments/preregistration/d163_claim_grounds.json`, sha256 `6476ea2211787a23d562e59654deb5af38d5cbeec33be89d536ecf24ff20f0c8`. No pinned file, command, wording or bar was changed. Two sentences of the freeze document were corrected before the first request, as its second review asked.

**Scopes in the tables:** `all` is every claim. `arxiv` (papers) and `gutenberg` (books) are its two parts. `claim_not_alone` is the paragraph level without the 8 claims whose paragraph holds nothing else. Only `all` decides.

## 1. The conditions of D-163

| Item | Condition | Bar | Section, Gemma | Section, Qwen | Paragraph, Gemma | Paragraph, Qwen |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | Claims answered | at least 0.95 | 0.9862 | 1.0000 | 0.9972 | 1.0000 |
| 4 | Answered twice | at least 0.95 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 4 | The same answer twice | at least 0.90 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 4 | Check passages right | at least 0.85 | 0.9375 | 1.0000 | the same | the same |
| 4 | Share "given" | 0.10 to 0.90 | 0.9078, **missed** | 0.9063, **missed** | 0.8508 | 0.8154 |
| 4 | Kappa of the two readers | at least 0.60 | 0.2261, **missed** | the same | 0.3763, **missed** | the same |
| 4 | Its lower end | at least 0.50 | 0.0839, **missed** | the same | 0.2464, **missed** | the same |
| 5 | Claims tested | at least 30 | 213 | 272 | 142 | 174 |
| 5 | Changed to "not given" | at least 0.60 | 0.2160, **missed** | 0.1949, **missed** | 0.3239, **missed** | 0.2989, **missed** |
| 5 | More than in the control | at least 0.30 | 0.1925, **missed** | 0.1728, **missed** | 0.2746, **missed** | 0.2414, **missed** |

- **Both readers are steady and can do the clear cases.** Each gave the same answer to all 37 claims read twice, at each level. What fails is agreement on real claims.
- **The section misses the share "given" by little:** each reader calls 3 claims more "given" than the bar allows. D-163 expected "nearly always given" there. This does not decide the end: kappa and its lower end miss on both levels.

## 2. Each reader: passages, answers, repeat

"Right": where grounds are stated, at least one right sentence named; elsewhere no sentence named. The last two figures are stricter and decide nothing.

### T1 Invented check passages

| Reader | Passages | Right | Share | Exactly the right sentences | Exactly the right kinds | Wrong, by case |
| --- | --- | --- | --- | --- | --- | --- |
| gemma | 48 | 45 | 0.9375 | 45 | 43 | repetition 3 |
| qwen | 48 | 48 | 1.0000 | 48 | 48 | - |

- **Gemma's 3 errors are all in one case, the repetition:** it named a sentence where none states grounds, in half of the six passages of that case.

"Same" compares given or not given at the two readings; "same sentences" asks for the same numbers too and decides nothing.

### T2 Answers and repeat

| Level | Reader | Claims | Answered | Answered share | Read twice | Answered twice | Share answered twice | Same | Same share | Same sentences |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| section | gemma | 363 | 358 | 0.9862 | 37 | 37 | 1.0000 | 37 | 1.0000 | 36 |
| section | qwen | 363 | 363 | 1.0000 | 37 | 37 | 1.0000 | 37 | 1.0000 | 36 |
| paragraph | gemma | 363 | 362 | 0.9972 | 37 | 37 | 1.0000 | 37 | 1.0000 | 36 |
| paragraph | qwen | 363 | 363 | 1.0000 | 37 | 37 | 1.0000 | 37 | 1.0000 | 37 |

- **No answer:** Gemma left 5 claims open on the section and 1 on the paragraph, each after three replies that broke the form. Qwen answered all. The replies themselves are not stored, so how they broke the form cannot be checked. Qwen called all six given; had Gemma done so too, kappa would be 0.2272 on the section and 0.3766 on the paragraph.

## 3. Agreement

Each share is of the claims that reader answered.

### T3 Share called given

| Level | Scope | Reader | Answered | Given | Share |
| --- | --- | --- | --- | --- | --- |
| section | all | gemma | 358 | 325 | 0.9078 |
| section | all | qwen | 363 | 329 | 0.9063 |
| section | arxiv | gemma | 210 | 190 | 0.9048 |
| section | arxiv | qwen | 215 | 191 | 0.8884 |
| section | gutenberg | gemma | 148 | 135 | 0.9122 |
| section | gutenberg | qwen | 148 | 138 | 0.9324 |
| paragraph | all | gemma | 362 | 308 | 0.8508 |
| paragraph | all | qwen | 363 | 296 | 0.8154 |
| paragraph | arxiv | gemma | 214 | 178 | 0.8318 |
| paragraph | arxiv | qwen | 215 | 167 | 0.7767 |
| paragraph | gutenberg | gemma | 148 | 130 | 0.8784 |
| paragraph | gutenberg | qwen | 148 | 129 | 0.8716 |
| paragraph | claim_not_alone | gemma | 354 | 303 | 0.8559 |
| paragraph | claim_not_alone | qwen | 355 | 291 | 0.8197 |

Kappa compares the two readers on given or not given, over the claims both answered. Intervals here and below: whole documents drawn again inside papers and inside books, 2,000 draws.

### T4 Agreement on given or not given

| Level | Scope | Claims | Documents | Answered by both | Both given | Only Gemma | Only Qwen | Neither | Kappa | 95 % interval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| section | all | 363 | 40 | 358 | 301 | 24 | 23 | 10 | 0.2261 | 0.0839 to 0.3818 |
| section | arxiv | 215 | 30 | 210 | 172 | 18 | 14 | 6 | 0.1884 | 0.0107 to 0.3871 |
| section | gutenberg | 148 | 10 | 148 | 129 | 6 | 9 | 4 | 0.2939 | 0.0757 to 0.5743 |
| paragraph | all | 363 | 40 | 362 | 270 | 38 | 25 | 29 | 0.3763 | 0.2464 to 0.5053 |
| paragraph | arxiv | 215 | 30 | 214 | 153 | 25 | 13 | 23 | 0.4399 | 0.2525 to 0.6225 |
| paragraph | gutenberg | 148 | 10 | 148 | 117 | 13 | 12 | 6 | 0.2279 | 0.0578 to 0.3343 |
| paragraph | claim_not_alone | 355 | 40 | 354 | 265 | 38 | 25 | 26 | 0.3476 | 0.2149 to 0.4780 |

- **The plain share of equal answers looks better than it is.** It is 0.8687 on the section and 0.8260 on the paragraph. Two readers who say "given" this often, and at random, would already reach 0.8304 and 0.7210.
- **Where one reader says "not given", the other mostly says "given".** On the section at least one reader says "not given" for 57 claims, both for 10.
- **No scope reaches the bar.** The highest kappa is 0.4399, papers on the paragraph. Without the claims that stand alone the paragraph has 0.3476.

Of the claims both readers call given, how many have at least one sentence named by both:

### T5 Common named sentences

| Level | Scope | Both given | One common | Share | One common besides the claim | Share besides the claim |
| --- | --- | --- | --- | --- | --- | --- |
| section | all | 301 | 206 | 0.6844 | 156 | 0.5183 |
| section | arxiv | 172 | 125 | 0.7267 | 90 | 0.5233 |
| section | gutenberg | 129 | 81 | 0.6279 | 66 | 0.5116 |
| paragraph | all | 270 | 206 | 0.7630 | 151 | 0.5593 |
| paragraph | arxiv | 153 | 118 | 0.7712 | 79 | 0.5163 |
| paragraph | gutenberg | 117 | 88 | 0.7521 | 72 | 0.6154 |
| paragraph | claim_not_alone | 265 | 201 | 0.7585 | 151 | 0.5698 |

- **No location is read,** because neither level holds item 4. The share with a common sentence is over its bar of 0.60 at both levels; without the claim's own sentence it is 0.5183 and 0.5593, under the bar. By Amendment 1, item 3, that would have read "here" and not "nearby" at both.

## 4. Do the named sentences carry the answer

For each reader and level: the named sentences other than the claim are left out; the control leaves out as many others of the same level.

### T6 Who was tested

| Level | Reader | Given | Names only the claim | Too few others | Planned | Unanswered | Tested | Documents |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| section | gemma | 325 | 109 | 3 | 213 | 0 | 213 | 39 |
| section | qwen | 329 | 48 | 9 | 272 | 0 | 272 | 40 |
| paragraph | gemma | 308 | 129 | 37 | 142 | 0 | 142 | 32 |
| paragraph | qwen | 296 | 47 | 75 | 174 | 0 | 174 | 34 |

- **Who drops out:** on the paragraph 37 of Gemma's claims and 75 of Qwen's have too few other sentences for a control. The paragraph's result therefore speaks for claims with few named sentences or a long paragraph.
- **Claims that name only themselves cannot be tested.** They are 129 of Gemma's 308 given claims on the paragraph and 47 of Qwen's 296.

"Without the named" and "control" count the tested claims whose answer changed to "not given".

### T7 Changed to not given

| Level | Reader | Tested | Without the named | Share | 95 % interval | Control | Control share | Control interval | Difference | Difference interval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| section | gemma | 213 | 46 | 0.2160 | 0.1590 to 0.2712 | 5 | 0.0235 | 0.0051 to 0.0439 | 0.1925 | 0.1399 to 0.2431 |
| section | qwen | 272 | 53 | 0.1949 | 0.1399 to 0.2521 | 6 | 0.0221 | 0.0045 to 0.0406 | 0.1728 | 0.1157 to 0.2343 |
| paragraph | gemma | 142 | 46 | 0.3239 | 0.2500 to 0.4030 | 7 | 0.0493 | 0.0214 to 0.0795 | 0.2746 | 0.2027 to 0.3577 |
| paragraph | qwen | 174 | 52 | 0.2989 | 0.2235 to 0.3750 | 10 | 0.0575 | 0.0234 to 0.0949 | 0.2414 | 0.1748 to 0.3081 |

- **The named sentences matter, but they mostly do not decide the answer.** Leaving them out changes more answers than leaving out others, at every level and for both readers: every interval of the difference lies above 0. Yet without them the reader still says "given" for 68 % to 81 % of the tested claims.
- **A guess, not measured:** the reader then finds other sentences to name.

Beside, the tested claims that did not name themselves:

### T8 Removal, claims that did not name themselves

| Level | Reader | Tested | Without the named | Share | Control | Control share |
| --- | --- | --- | --- | --- | --- | --- |
| section | gemma | 190 | 46 | 0.2421 | 5 | 0.0263 |
| section | qwen | 248 | 52 | 0.2097 | 6 | 0.0242 |
| paragraph | gemma | 122 | 46 | 0.3770 | 7 | 0.0574 |
| paragraph | qwen | 160 | 51 | 0.3187 | 10 | 0.0625 |

How far the sentences that were left out stood from the claim, in sentences:

### T9 Distance of the removed and the control sentences

| Level | Reader | Sentences | 1 | 2 | 3 | 4 to 10 | more than 10 | before | after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| section | gemma | removed | 153 | 74 | 49 | 108 | 26 | 202 | 208 |
| section | gemma | control | 28 | 26 | 22 | 164 | 170 | 222 | 188 |
| section | qwen | removed | 215 | 110 | 73 | 175 | 46 | 394 | 225 |
| section | qwen | control | 32 | 48 | 34 | 255 | 250 | 336 | 283 |
| paragraph | gemma | removed | 100 | 45 | 23 | 27 | 5 | 102 | 98 |
| paragraph | gemma | control | 47 | 48 | 36 | 61 | 8 | 111 | 89 |
| paragraph | qwen | removed | 139 | 60 | 32 | 41 | 4 | 187 | 89 |
| paragraph | qwen | control | 73 | 55 | 47 | 85 | 16 | 150 | 126 |

- **On the section the control is the milder one,** as the freeze said: 170 of Gemma's control sentences stand more than ten sentences from the claim, against 26 of the removed ones.

## 5. What the design could detect

| What is true | Share of simulated runs that reach the two kappa bars, or the two removal bars | Here |
| --- | --- | --- |
| Kappa 0.60, with 80 % given | 40 % | paragraph: 85 % and 82 % given |
| Kappa 0.70, with 80 % given | 94 % | the same |
| Kappa 0.60, with 90 % given | 30 % | section: 91 % and 91 % given |
| Kappa 0.70, with 90 % given | 76 % | the same |
| Changed 0.70 against 0.10 in the control, 120 tested | 99 %, one reader | 142 to 272 tested |
| Changed 0.60 against 0.10 in the control, 120 tested | 54 %, one reader | the same |

- **The weak spot of the design was a true kappa near the bar.** Such a definition would often have been missed. The data do not point there: both upper ends are under 0.60.
- **The same holds for the removal:** the highest upper end of a share changed is 0.4030, against a bar of 0.60.
- **What the simulation leaves out:** the bar on the share "given". With 90 % truly given, a reader often goes over 90 % by chance, so the section could have failed item 4 even with a shared definition. The spread of agreement between documents (standard deviation 0.10) is a guess of the freeze.
- **What the miss says:** these two readers, asked in this wording, do not share the answer. It does not say that the claims lack grounds, nor that no wording could work.

## 6. Beside, deciding nothing

### T10 Agreement for each kind alone

| Level | Scope | Kind | Both | Only Gemma | Only Qwen | Neither | Kappa |
| --- | --- | --- | --- | --- | --- | --- | --- |
| section | all | observation | 90 | 24 | 55 | 189 | 0.5260 |
| section | all | source | 21 | 5 | 28 | 304 | 0.5139 |
| section | all | reason | 213 | 53 | 35 | 57 | 0.3950 |
| section | arxiv | observation | 66 | 17 | 25 | 102 | 0.5885 |
| section | arxiv | source | 20 | 3 | 22 | 165 | 0.5520 |
| section | arxiv | reason | 112 | 34 | 23 | 41 | 0.3890 |
| section | gutenberg | observation | 24 | 7 | 30 | 87 | 0.4068 |
| section | gutenberg | source | 1 | 2 | 6 | 139 | 0.1766 |
| section | gutenberg | reason | 101 | 19 | 12 | 16 | 0.3770 |
| paragraph | all | observation | 76 | 27 | 43 | 216 | 0.5463 |
| paragraph | all | source | 31 | 6 | 22 | 303 | 0.6463 |
| paragraph | all | reason | 204 | 55 | 30 | 73 | 0.4626 |
| paragraph | arxiv | observation | 50 | 20 | 26 | 118 | 0.5222 |
| paragraph | arxiv | source | 28 | 5 | 16 | 165 | 0.6689 |
| paragraph | arxiv | reason | 106 | 36 | 17 | 55 | 0.4792 |
| paragraph | gutenberg | observation | 26 | 7 | 17 | 98 | 0.5776 |
| paragraph | gutenberg | source | 3 | 1 | 6 | 138 | 0.4406 |
| paragraph | gutenberg | reason | 98 | 19 | 13 | 18 | 0.3905 |
| paragraph | claim_not_alone | observation | 76 | 27 | 43 | 208 | 0.5417 |
| paragraph | claim_not_alone | source | 30 | 6 | 22 | 296 | 0.6384 |
| paragraph | claim_not_alone | reason | 199 | 55 | 30 | 70 | 0.4494 |

- No kind has a bar, and none is a result of its own. The highest kappa over all claims is 0.6463, for a source on the paragraph. Over all claims "reason" is named most and agreed on least, at both levels.

### T11 The claim itself named, or only others

| Level | Scope | Reader | Claim named | Only the claim named | Only others named |
| --- | --- | --- | --- | --- | --- |
| section | all | gemma | 132 | 109 | 193 |
| section | all | qwen | 72 | 48 | 257 |
| section | arxiv | gemma | 82 | 64 | 108 |
| section | arxiv | qwen | 53 | 35 | 138 |
| section | gutenberg | gemma | 50 | 45 | 85 |
| section | gutenberg | qwen | 19 | 13 | 119 |
| paragraph | all | gemma | 152 | 129 | 156 |
| paragraph | all | qwen | 62 | 47 | 234 |
| paragraph | arxiv | gemma | 95 | 80 | 83 |
| paragraph | arxiv | qwen | 45 | 34 | 122 |
| paragraph | gutenberg | gemma | 57 | 49 | 73 |
| paragraph | gutenberg | qwen | 17 | 13 | 112 |
| paragraph | claim_not_alone | gemma | 147 | 124 | 156 |
| paragraph | claim_not_alone | qwen | 57 | 42 | 234 |

- **The readers treat the claim's own sentence differently.** On the paragraph Gemma names only the claim itself for 129 claims, Qwen for 47.

Whether the claim itself is named, over the claims both call given:

### T12 Claim itself named, where both say given

| Level | Scope | Both | Only Gemma | Only Qwen | Neither | Kappa |
| --- | --- | --- | --- | --- | --- | --- |
| section | all | 56 | 65 | 9 | 171 | 0.4467 |
| section | arxiv | 41 | 33 | 5 | 93 | 0.5275 |
| section | gutenberg | 15 | 32 | 4 | 78 | 0.3098 |
| paragraph | all | 62 | 68 | 0 | 140 | 0.4860 |
| paragraph | arxiv | 45 | 37 | 0 | 71 | 0.5302 |
| paragraph | gutenberg | 17 | 31 | 0 | 69 | 0.3928 |
| paragraph | claim_not_alone | 57 | 68 | 0 | 140 | 0.4697 |

- On the paragraph there is no claim where Qwen alone names the claim itself, and 68 where Gemma alone does.

How far the named sentences stand from the claim, in sentences:

### T13 Distance of the named sentences

| Level | Scope | Reader | 1 | 2 | 3 | 4 to 10 | more than 10 | before | after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| section | all | gemma | 156 | 77 | 53 | 128 | 69 | 218 | 265 |
| section | all | qwen | 230 | 123 | 87 | 229 | 74 | 453 | 290 |
| section | arxiv | gemma | 87 | 52 | 31 | 59 | 14 | 128 | 115 |
| section | arxiv | qwen | 124 | 59 | 40 | 98 | 27 | 229 | 119 |
| section | gutenberg | gemma | 69 | 25 | 22 | 69 | 55 | 90 | 150 |
| section | gutenberg | qwen | 106 | 64 | 47 | 131 | 47 | 224 | 171 |
| paragraph | all | gemma | 139 | 74 | 42 | 51 | 7 | 136 | 177 |
| paragraph | all | qwen | 226 | 127 | 82 | 108 | 14 | 325 | 232 |
| paragraph | arxiv | gemma | 78 | 41 | 21 | 20 | 1 | 77 | 84 |
| paragraph | arxiv | qwen | 118 | 69 | 42 | 31 | 0 | 172 | 88 |
| paragraph | gutenberg | gemma | 61 | 33 | 21 | 31 | 6 | 59 | 93 |
| paragraph | gutenberg | qwen | 108 | 58 | 40 | 77 | 14 | 153 | 144 |
| paragraph | claim_not_alone | gemma | 139 | 74 | 42 | 51 | 7 | 136 | 177 |
| paragraph | claim_not_alone | qwen | 226 | 127 | 82 | 108 | 14 | 325 | 232 |

The same claims at both levels, over those the reader answered twice:

### T14 The same claims on the section and on the paragraph

| Reader | Given on both | Only on the section | Only on the paragraph | On neither |
| --- | --- | --- | --- | --- |
| gemma | 291 | 33 | 12 | 21 |
| qwen | 289 | 40 | 7 | 27 |

- **A surprise:** 12 claims of Gemma and 7 of Qwen are given on the paragraph and not on the section, although the section holds the whole paragraph. The figures do not say why.

## 7. What follows

D-163: MV-130 ends, and MV-131 does not use grounds. No widening window is built. Nothing more follows from this run.

## 8. What is shown and what is not

**Shown:** what two local readers answered under one frozen wording on 363 public claims in 40 documents, how steady each is, how far they agree, and how often an answer changes without the named sentences.

**Not shown:**

1. **That an answer is right.** Two local models agreeing is not correctness: both can share one wrong reading. No person judged a claim or its grounds.
2. **That a named sentence is a good ground.** The removal tests whether a reader's answer hangs on the sentences it named, not whether they are good grounds.
3. **Anything about other claims or private text.** The claims are public, and they are those on which these same two models had already agreed (MV-128).
4. **That the readers would pass on harder passages.** The same model family wrote the prompt and the 48 check passages. A good score shows that a reader follows the rule on clear cases.
5. **Who can be tested on the paragraph.** Claims with many named sentences have too few others there for a control and drop out. A result there holds for claims with few named sentences or a long paragraph.
6. **How hard the control is on the section.** Its control sentences mostly stand far from the claim and may be easier to lose without a change, so it is the milder control.
7. **Two chances.** Two levels were tried and one is enough for a window; D-163 sets no correction for that. In 18 claims the paragraph is the whole section, so the levels are not independent there.

## 9. The run

### T15 Requests

| Journal | Requests of the list | Requests sent | Asked more than once | Not answered | Model minutes | Starts |
| --- | --- | --- | --- | --- | --- | --- |
| `check-gemma` | 48 | 49 | 1 | 0 | 0.5 | 1 |
| `check-qwen` | 48 | 48 | 0 | 0 | 2.2 | 1 |
| `paragraph-gemma` | 400 | 402 | 1 | 1 | 1.4 | 1 |
| `paragraph-qwen` | 400 | 400 | 0 | 0 | 6.5 | 1 |
| `removal-paragraph-gemma` | 284 | 284 | 0 | 0 | 1.0 | 1 |
| `removal-paragraph-qwen` | 348 | 348 | 0 | 0 | 5.5 | 1 |
| `removal-section-gemma` | 426 | 426 | 0 | 0 | 2.3 | 1 |
| `removal-section-qwen` | 544 | 544 | 0 | 0 | 14.5 | 1 |
| `section-gemma` | 400 | 410 | 5 | 5 | 2.3 | 1 |
| `section-qwen` | 400 | 400 | 0 | 0 | 11.8 | 1 |

- **Order:** `ready` (exit code 0), `verify` (ok), both `read` commands submitted together, `score`, Qwen's unload; Gemma's did not run (below). Both `read` commands and `score` ended with exit code 0. No command was stopped or run again; each journal has one start, one model id and one lease id.
- **Before the readings:** the three minor findings of the second review, in a commit of their own (`b66727e6`). The new test fails on a copy with the fault the review describes, and the old test passes there.
- **Requests:** Gemma sent 1,571 for a list of 1,558, Qwen 1,740 for as many. Gemma's extra ones: one timeout on the first check passage, asked again and answered, and the second and third attempts at the 6 requests without an answer.

| Step | Lease | Model and card | Granted to ended, UTC |
| --- | --- | --- | --- |
| `verify` | `3293a6812b` | CPU | 13:08 to 13:08 |
| `read_gemma` | `599ee7e763` | `c2.gemma-26b`, GPU `0` | 15:59 to 16:15 |
| `read_qwen` | `3e8673fb33` | `c0.qwen3.8-27b-hq`, GPU `1` | 16:01 to 16:45 |
| `score` | `267647a705` | CPU | 16:46 to 16:46 |

- **The queue:** both readings were queued at 13:09 UTC and waited behind another project's job on both cards. Lane R313/A638's Qwen reading, which the packet puts first, got the same model at the same minute as this one, so the two shared card and model.
- **Unload (D-089):** Qwen's command (`0e91be557b`) ended with exit code 0 and printed "left loaded: 2 leases", because lane R313/A638 was still reading. Gemma's frozen command (`6d1a3ab3dc`) waited in the queue behind other projects, with a start predicted for the late evening. The model was by then no longer on any card, so the command was withdrawn and did not run. This changes no figure.

All private files of the run (sha256), in `output/moves/mv130-r313/`; the first four are the frozen ones:

```text
ffa4d9337dad0b9710f5c747365e131b93023acc9e62631c73062356191d048c  check.jsonl
badbbfe7ff19f8f09fdb97f4792b42eae1abdbe05cc3b4379342a40bef6c3b91  section.jsonl
577dc7d031310c4dff34b53b40a5d87e9aa327ef33a1e3a9f5e633e19f8e637d  paragraph.jsonl
d00133c919f214cd284f61e3b9f0068ef72c6cdafb4e841c731c40475a34a86b  wording.json
24126983c4998ca4b90d7ba5ae18a52fa5a156296e8881d7e923a583a0ee7d48  results.json
e5f2995e6ad7df4857bd8ece2b5cb0d0391f15a772d6fbc1ea35d7aa2bfb1b5b  removal-rows-paragraph-gemma.jsonl
6921014758b31f76f7b7c4ee741872c9329dc1e535b1d2a068278d139cbe824d  removal-rows-paragraph-qwen.jsonl
00bffbaf7ef48ba1a3fcf723eb7c41fe4f56d60442b0f923d20ff9714d267076  removal-rows-section-gemma.jsonl
e74dec2af777ecdf97638bff97b57fe7bccacf4661f7244b96ea387f503625a0  removal-rows-section-qwen.jsonl
fe9c86f2a1834909b5b840636f380cc7b8761ba3a212809c793b9da181cb1373  run/check-gemma.jsonl
fbae6c2d2708116c4ac9f5113f85dbc20439668aa6e61fef3f94f697f24477a4  run/check-qwen.jsonl
7ec4fcc4d488b135fda830f88b2bbd997ce88ffe2b8a0f615a2bd52b234b9966  run/paragraph-gemma.jsonl
bc7e02e552e48cc83dfd90e78f520f1fb80ce15c6b3359eab6ead9b8589df991  run/paragraph-qwen.jsonl
314c1e79749bf7f3eadb9dec65ffe7849777bd086bf77610db8727d170195bbb  run/removal-paragraph-gemma.jsonl
4342d4a47d1dc9f216c755ee299bc7f7d07f592764c8d1e61698b4de57eea68f  run/removal-paragraph-qwen.jsonl
4ca4343977d1ffbfb90762ee3a07d3e41a01326337a2b2e00014af81dd6b182a  run/removal-section-gemma.jsonl
e0ea8eba3e45e042607d75aff6807af4671dc68fa5204f2396dffa7e5b7efc66  run/removal-section-qwen.jsonl
06fd4b0d1140b6862131ea960dc7f4008296e3e4adbcad26d23d502a4f10fef0  run/section-gemma.jsonl
912f155b091503cd0aaca9cec97b3f0b2e0213ee268fefe465cec4a0a648ca9b  run/section-qwen.jsonl
```

## 10. Evidence

- **Numbers:** a script that shares no code with the module counts every value of `results.json` again from the journals and the frozen rows, intervals included, and compares every number of this record with that recount. It was first shown to agree on six invented runs and to catch six planted faults.
- **At the final head:** tests, comparing script, gates, scans and the full gate are in the pull request.
