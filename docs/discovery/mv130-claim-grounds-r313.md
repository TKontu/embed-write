# MV-130 Step 1 freeze: are the grounds of a claim stated? Asked by kind of ground, before any answer exists

- **Status:** frozen for the second time, reviewed and merged before any reader was asked (PR #1710). Step 2 has run since: `docs/discovery/mv130-claim-grounds-results-r313.md`. When this was written no GPU was used and no model was loaded, `$0.00`.
- **The question:** can two local readers agree whether a claim's grounds are stated, when three narrow questions replace the one broad question on which EP-43's critics differed?
- **Who judged what:** wording, check passages, rules and code are LLM-built and provisional. No expert and no operator judged a sentence.
- **Row, rulings:** MV-130; D-163 decides, with D-034, D-135 to D-137, D-140, D-142, D-143, D-161. **Code:** `experiments/d163_claim_grounds.py`, called by its own command line only; the row that follows D-163's ends reads its result. **Tests:** `tests/test_d163_claim_grounds.py`. **Record:** `experiments/preregistration/d163_claim_grounds.json`, sha256 `6476ea2211787a23d562e59654deb5af38d5cbeec33be89d536ecf24ff20f0c8`.
- **Why a second freeze:** the first one (record sha256 `75647bb174895db930f75376237620f5ebc056cd26bf250f3b376a7e434314c1`) ran the removal test on the section only. Its independent review showed that a good paragraph level could be lost that way, or pass without a test of its own. The planner then added Amendment 1 to D-163. **No reader had been asked when the first freeze was replaced.** Wording, claims, the seeds of the claims, check passages and bars are the same; the four private files have the same bytes.
- **For the reviewer first:** the removal pass by level (section 4), and the choices D-163 leaves open (section 5).

## 1. The claims

MV-128's stored readings, by hash: the public sentences to which both readers said yes for `states_own_conclusion`. At most 15 a document, drawn by seed `130001`.

| | Claims | Documents |
| --- | ---: | ---: |
| Both readers said yes, public | 507 | 40 |
| Drawn | 363 | 40 |
| of these in arXiv papers | 215 | 30 |
| of these in Gutenberg books | 148 | 10 |

- **The cap** touches 11 documents. A document gives 1 to 15 claims.
- **Public is proven, not assumed.** A claim is used only if the manifest of MV-127's public fetch names its document and the fetched section holds the same sentences. Anything else stops the run before a prompt is built. The prompt builder itself refuses any source but arXiv, Gutenberg and invented text.
- **`test_half`:** compared by document id only; 29 locked documents checked, 0 among the claims' documents.

## 2. What a reader sees

One claim a request, the same prompt at both levels, sentences numbered from 1. The heading is shown at neither level, so the levels differ only in the sentences.

| Level | Sentences, median | Most | Prompt bytes, median | Most |
| --- | ---: | ---: | ---: | ---: |
| section | 29 | 86 | 10,667 | 19,313 |
| paragraph | 5 | 29 | 6,053 | 11,531 |

- **The cut to the budget touches 0 claims.** The budget is MV-127's 48,000 bytes. A longer section would be cut to the nearest whole paragraphs around the claim.
- **In 8 claims the paragraph holds the claim alone.** There the reader can only name the claim itself, so the answer leans to "not given" and the two readers agree more easily. They are 2.2 % of the claims, so they can move the share of "given" by at most that much. They stay in, because D-163 excludes none; the paragraph figures without them stand beside.
- **In 18 claims the paragraph is the whole section.** Both levels then send the same prompt, so the two levels are not independent there.

The whole prompt, on three invented sentences:

```text
You read numbered sentences from a document. One of them, between ">>>" and "<<<", is a claim of the author. Which sentences state grounds for this claim? Answer for each of three kinds of grounds.

observation: An observation, a measured or counted value, or a result that the claim rests on.
Question: Does the sentence state something that was seen, measured, counted or found, and does the claim rest on it?
Do NOT name an observation or a value that is about something else or that only describes the setting.
Examples of yes:
- Claim: The mill stood still for want of water. Sentence: In nine of the twelve weeks the stream ran below the lip of the wheel.
- Claim: Visitors skip the long captions. Sentence: On 41 of the 50 plates their eyes left the caption after its first line.
- Claim with its own grounds: The new ink is the more lasting one, for it kept its colour through all eight washes.
Near-miss examples of no:
- Claim: The mill stood still for want of water. Sentence: The mill had two wheels and a staff of eleven. [Background: counted values, but the claim does not rest on them.]
- Claim: The mill stood still for want of water. Sentence: The bakery next door closed for want of flour. [A parallel claim about something else.]
- Claim: The mill stood still for want of water. Sentence: It was the lack of water, in short, that brought the mill to a halt. [A repetition: the claim once more, and nothing that was observed.]

source: A source that the claim rests on: a citation, a named work or person, or a pointer to a table or figure.
Question: Does the sentence cite, name or point to a source, and does the claim rest on that source?
Do NOT name a source that is given for another statement, a person or work that is only the subject of the sentence, or a pointer that only says where a topic is treated ("Section 4 describes the pump").
Examples of yes:
- Claim: The lower town suffers more from floods than the upper town. Sentence: Table 3 lists every flood by district.
- Claim: Apprentices of the dye works died young. Sentence: Hallberg (1998) followed the same guild over thirty years and reports this.
- Claim with its own grounds: The chapel is older than its tower, as Marchetti (1961) showed from the mortar.
Near-miss examples of no:
- Claim: The lower town suffers more from floods than the upper town. Sentence: Petrov (2004) tells the history of the town hall. [Background: the source is about something else.]
- Claim: The lower town suffers more from floods than the upper town. Sentence: The upper town suffers more from fires (Petrov, 2004). [The source belongs to a parallel claim.]
- Claim: The lower town suffers more from floods than the upper town. Sentence: As was said above, floods strike the lower town harder. [A repetition that points back to the claim and to no source.]

reason: A reason that the author gives for the claim: an argument, a principle or an explanation offered in its support.
Question: Does the sentence say why the claim holds, so that "because" could stand between the claim and this sentence?
Do NOT name what follows from the claim ("so the wheel was sold"), or a remark on the same topic that gives no reason.
Examples of yes:
- Claim: The night guard should be kept. Sentence: A house that stands empty after dark invites thieves.
- Claim: Long poems are hard to learn by heart. Sentence: Memory holds on to what it can survey at one glance.
- Claim with its own grounds: The bell cannot have come by road, since no cart of that time could bear its weight.
Near-miss examples of no:
- Claim: The night guard should be kept. Sentence: The night guard begins work at ten. [Background: it gives no reason for keeping the guard.]
- Claim: The night guard should be kept. Sentence: The day guard should be paid better. [A parallel claim, not a reason for this one.]
- Claim: The night guard should be kept. Sentence: We should not do without a guard at night. [A repetition: the claim once more, and no reason for it.]

What never counts, under any kind:
- Background: a sentence that introduces the topic, describes the setting or gives a fact without supporting the claim.
- A parallel claim: another claim that stands beside this one, also if it is about the same thing.
- A repetition: a sentence that says the claim again in other words or sums it up.

How to answer:
- The claim's own sentence may be named too, if it states grounds itself beside the claim.
- One sentence may stand under more than one kind.
- Judge only what is written here, not whether the claim is true and not whether its grounds are good.
- Use only the numbers at the start of the lines. A number in brackets inside a sentence is a reference mark.
- If no sentence states grounds of a kind, write none for that kind.

Sentences:
1. Alpha stands here.
2. >>> Beta stands here. <<<

3. Gamma stands here.

The claim is sentence 2. Reply with exactly these three lines and nothing else. After each colon write the numbers of the sentences with commas between them, or the word none:
observation: <numbers or none>
source: <numbers or none>
reason: <numbers or none>
```

**The reply is strict.** Three lines in this order, each with `none` or with different sentence numbers that exist. Case, spaces and empty lines do not matter. Any other reply is asked again, at most three times in all, and then counts as no answer. "Given" is derived by code: at least one sentence under any kind.

## 3. The invented check passages

48 passages, six for each of eight cases, half with grounds and half without. The claim is bold, `//` starts a new paragraph. A test compares six-word sequences: none stands in the prompt. The freeze also refuses if a sentence of a claim's section stands in the prompt or in a passage.

| Case | Passage | Right sentences | Kind |
| --- | --- | --- | --- |
| observation | (1) The ferry company replaced its ropes in May. (2) **The new ropes wear out sooner than the old ones.** (3) After ten weeks, fourteen of the twenty new ropes had broken strands. (4) The ferry runs between two islands. | 3 | observation |
| observation | (1) Of the 63 jars we opened, 58 had a seal burst by ice. (2) The jars belonged to a pharmacy. (3) **Frost had reached the cellar at least once.** (4) The pharmacy was sold in 1931. | 1 | observation |
| observation | (1) **Children find the north gate harder to use than adults do.** (2) The gate was put up by the parish. // (3) In the trial, children needed 19 seconds to open it and adults needed 6. (4) A second gate stands behind the school. | 3 | observation |
| observation | (1) The choir sings in two halls. (2) A clap was heard for 4.1 seconds in the old hall and for 1.3 seconds in the new one. (3) **The old hall has the longer echo.** (4) Both halls belong to the city. | 2 | observation |
| observation | (1) **The orchard is recovering from the blight.** (2) It covers four hectares by the river. (3) This spring 212 trees set fruit, against 90 the spring before. (4) The owner also keeps bees. | 3 | observation |
| observation | (1) A clerk copied the tax rolls each winter. (2) **The clerk of 1742 worked in haste.** // (3) His pages hold three times as many blots as those of any other year. (4) The rolls are kept in an oak chest. | 3 | observation |
| source | (1) **Salt glaze came to the valley from the coast.** (2) The valley has clay of two colours. (3) Dahlgren (1987) traces the recipe back to a harbour workshop. (4) Most kilns there burned pine. | 3 | source |
| source | (1) The bridge has six arches. (2) **The fourth arch carries the greatest load.** (3) See Table 5 for the load on each arch. (4) A footpath runs below it. | 3 | source |
| source | (1) The diary of the harbour master, Ines Falk, is our authority for this. (2) **The harbour was closed during the whole of that winter.** (3) The harbour has a stone pier. | 1 | source |
| source | (1) **Barley was sown earlier in the south.** // (2) Fields in the region are small. (3) On the sowing dates we rely on the estate survey edited by Moreau and Lind [14]. (4) Rye was grown as well. | 3 | source |
| source | (1) Two dialects are spoken on the island. (2) **The western dialect is losing its old plural.** (3) The island has one school. (4) Figure 2 gives the share of old plurals for each decade. | 4 | source |
| source | (1) Bianchi, who repaired the organ in 1962, is our source for the origin of the pipes. (2) **The pipes were recast from an older instrument.** (3) The organ stands in the west gallery. (4) Concerts are held there in June. | 1 | source |
| reason | (1) **The council should not have sold the well.** (2) A town that sells its only water puts itself into the hands of the buyer. (3) The sale took place on a market day. (4) The well lies behind the church. | 2 | reason |
| reason | (1) The letter was found in a drawer. (2) **It must have been written before the wedding.** (3) A husband would not address his own wife by her maiden name. (4) The paper is folded twice. | 3 | reason |
| reason | (1) Whoever is paid by one party will sooner or later favour that party. (2) **Judges should therefore be paid from the common purse.** (3) The court sits on Mondays. (4) Its hall was painted in spring. | 1 | reason |
| reason | (1) **A shorter test serves nervous pupils better.** (2) The test is taken in the gymnasium. // (3) Fear grows with every minute, and a short test leaves it little time to grow. (4) Pupils bring their own pens. | 3 | reason |
| reason | (1) The guild kept two account books. (2) **The second book was meant to deceive the tax office.** (3) An honest guild has no need to enter the same sums twice with different totals. (4) Both books are bound in calf. | 3 | reason |
| reason | (1) **A hedge protects the beds better than a wall.** (2) The beds lie on the east side. (3) A wall throws the wind down behind it, whereas a hedge lets part of it through and slows it. (4) The gardener lives next door. | 3 | reason |
| claim's own sentence | (1) The dam was built in four years. (2) **The dam leaks at its foot, since the gauge there fills with 30 litres a night.** (3) A road runs along its crest. (4) It is named after a saint. | 2 | observation |
| claim's own sentence | (1) **With 47 of 50 lamps still burning after a year, the new wick is clearly the sounder choice.** (2) Lamps are lit at dusk. (3) The old wick was made of cotton. | 1 | observation |
| claim's own sentence | (1) The chronicle has three parts. (2) **The third part is a later addition, as Weiss (1979) argued from its spelling.** (3) It was bound in leather. (4) The chronicle is shown on feast days. | 2 | source |
| claim's own sentence | (1) The road crosses two parishes. (2) **According to the land register of 1810, the road belonged to the abbey and not to the crown.** (3) It is paved with flint. | 2 | source |
| claim's own sentence | (1) **The festival ought to move to autumn, because the heat of July keeps old people at home.** (2) It lasts three days. (3) A brass band opens it. | 1 | reason |
| claim's own sentence | (1) The museum opens at ten. (2) **One guard cannot be enough, for nobody can watch two doors at once.** (3) Tickets are sold in the lobby. (4) The lobby was painted last year. | 2 | reason |
| none | (1) This chapter deals with the market square. (2) **The square was the true heart of the town.** (3) The next chapter turns to the harbour. (4) Readers in a hurry may skip the notes. | none | - |
| none | (1) We first sorted the letters by hand. (2) Then we numbered each envelope. (3) **The writer was a deeply lonely person.** (4) The envelopes were put back into their box. | none | - |
| none | (1) **Modern chairs are uglier than old ones.** (2) What should a visitor look for in a chair? (3) The next room shows tables. | none | - |
| none | (1) The survey form had two pages. (2) **People in the hills trust their neighbours more than people in the plain do.** (3) Forms were sent out in March and collected in April. (4) The office paid for the stamps. | none | - |
| none | (1) **The composer never forgave his teacher.** (2) Let us now look at the second symphony. // (3) It opens in a minor key. (4) The score is printed at the end of this book. | none | - |
| none | (1) The lock is sold in two colours. (2) Turn the key to the left. (3) **This lock will outlast the door.** (4) Oil it once a year. | none | - |
| background | (1) The lighthouse was built in 1884 and stands 31 metres high. (2) **The last keeper invented the ghost story to keep visitors away.** (3) Its lamp was changed to electric light in 1926. (4) A narrow stair leads to the top. | none | - |
| background | (1) The region has 14 villages and about 9,000 inhabitants. (2) **Its folk songs are wiser than they first sound.** (3) Families there have kept sheep for centuries. (4) Winters in the region are long. | none | - |
| background | (1) Glass has been made here since 1650 (Orsini, 1990). (2) **The present owner understands colour better than any of his forebears did.** (3) The works employ 40 people. (4) The furnace burns day and night. | none | - |
| background | (1) Chess came to Europe in the Middle Ages. (2) It is played on a board of 64 squares. // (3) **The club lost its spirit when it moved to the new building.** (4) The club meets on Thursdays. | none | - |
| background | (1) The river is 210 kilometres long. (2) It rises in the eastern hills. (3) **The poet feared the river more than he admired it.** (4) Three towns lie on its banks. | none | - |
| background | (1) The school was founded by nuns in 1902. (2) **Its pupils learn more from each other than from their teachers.** (3) It has 320 pupils and a large garden. (4) The roof was renewed two years ago. | none | - |
| parallel claim | (1) **The baker was the most respected man in the village.** (2) The smith was the most feared. (3) The priest was the loneliest. (4) Each of them lived by the green. | none | - |
| parallel claim | (1) Blue paint makes a room seem colder. (2) **Yellow paint makes a room seem larger.** (3) Dark floors make a room seem older. | none | - |
| parallel claim | (1) The first novel is too long. (2) **The second novel is too timid.** (3) The third novel is too clever for its own good. (4) All three are still in print. | none | - |
| parallel claim | (1) **The tax on salt was the cruellest of all.** (2) The tax on windows was the silliest. // (3) The tax on beer pleased nobody but the brewers. (4) All three were raised in the same year. | none | - |
| parallel claim | (1) Cats are the better hunters. (2) **Dogs are the better companions.** (3) Horses are the better workers. (4) The farm kept all three. | none | - |
| parallel claim | (1) The northern gate was built for show. (2) **The southern gate was built for war.** (3) The eastern gate was built for trade. (4) A wall joins all the gates. | none | - |
| repetition | (1) **The treaty weakened both kings.** (2) Neither king, in other words, came out of the treaty stronger. (3) It was signed in a tent. (4) To say it once more, both crowns lost by it. | none | - |
| repetition | (1) The painter worked at night. (2) **Her late pictures are her best.** (3) It is the late pictures, then, that deserve the highest praise. (4) They hang in the upper gallery. | none | - |
| repetition | (1) **Small shops give a street its life.** (2) A street owes its life, that is, to its small shops. (3) This street runs from the station to the park. | none | - |
| repetition | (1) In brief, the plan was bound to fail. (2) The plan had eleven pages. (3) **The plan had no chance of success from the first day.** (4) It was filed in a green folder. | none | - |
| repetition | (1) **Silence is the strongest part of the play.** (2) The play has four acts. // (3) Nothing in the play is as strong as its silences. (4) It was first staged in a barn. | none | - |
| repetition | (1) The old teacher was wiser than the new one. (2) Both taught geometry. (3) **Of the two teachers, the older had more wisdom.** (4) The school stood on a hill. | none | - |

With 48 passages the bar of 85 % allows 7 errors and fails at 8.

## 4. The rules

`decide` is one pure function over whole numbers, compared as exact fractions. The lower end of kappa is the only computed figure.

| Figure | Bar | Counted on |
| --- | --- | --- |
| Answered, each reader and level | at least 0.95 | all claims |
| Answered twice, each reader and level (D-143) | at least 0.95 | the 37 claims read twice |
| The same answer, each reader and level | at least 0.90 | those answered twice; given or not given |
| Kappa, each level | at least 0.60 | the claims both readers answered; given or not given |
| Its lower end | at least 0.50 | 2,000 draws of whole documents inside papers and inside books |
| Share given, each reader and level | 0.10 to 0.90 | the claims this reader answered |
| Invented passages, each reader | at least 0.85 | all 48; no answer is wrong |
| Removal: claims tested, each reader and level | at least 30 | claims with both conditions answered |
| Removal: changed to not given, each reader and level | at least 0.60 | the tested claims |
| Removal: more than in the control, each reader and level | at least 0.30 | the tested claims |
| One common sentence, each level | at least 0.60 | the claims both readers call given |
| One common sentence besides the claim, each level | at least 0.60 | the claims both readers call given |

| End | When |
| --- | --- |
| `window_at_the_levels_that_passed` | At one level or both, item 4 holds and item 5 holds there for both readers: a following row builds the widening window on MV-134's claims, at those levels only. |
| `agreed_but_not_shown_to_rest_on_the_named_sentences` | Item 4 at one level or both, and at none of them item 5 for both readers: the answer is agreed but not shown to rest on the named sentences; no window is built on it. |
| `no_shared_definition` | Neither level under item 4, and at least one level measured: MV-130 ends and MV-131 does not use grounds. |
| `not_measured` | No level has a valid reading after the one repair: no agreement figure exists; MV-130 ends and MV-131 does not use grounds. |

- **A level goes to the window only if it holds both items itself:** item 4, and item 5 for both readers, from their answers at that level.
- **The common sentence changes no end.** It says only what a level may report:
  - under 0.60: "present, not located"
  - at least 0.60, and also without the claim itself: "nearby, with the sentences named"
  - at least 0.60, but less without the claim itself: "here", because without the claim's own sentence the share is under the bar (Amendment 1)
- **It fails closed.** A figure that is missing, undefined or impossible does not hold. If one bootstrap draw has no kappa, there is no lower end.
- **An invalid reading** gets one repair: every request of that level once more, into new files, and only the new answers count. The first score then stores the answered and repeated shares and nothing about agreement. After the repair the level is "not measured". The result file may then still hold the other reader's removal figures at that level; they are not reported. At temperature 0 a habit of form fails in all three attempts and in the repair, because the same prompt is sent each time.

**The removal pass** runs at each level for each reader apart, from that reader's own answers at that level. One request leaves out the sentences it named, except the claim. The other leaves out as many sentences of the same level that it did not name, by a seed that takes in the claim, the reader and the level. What is left is numbered anew. A claim that names only itself, or has too few other sentences, is left out and counted. A level whose reading is invalid for a reader is skipped for that reader. Both levels are asked before any agreement figure is seen.

**Who can be tested.** The control needs as many unnamed sentences as named ones:

| Sentences named besides the claim | Claims with room, section | Claims with room, paragraph |
| --- | ---: | ---: |
| 1 | 363 | 337 |
| 2 | 362 | 232 |
| 3 | 359 | 137 |

- **On the paragraph, claims with many named sentences drop out.** A result there holds for claims with few named sentences or a long paragraph, and has to say so.
- **The claim is never left alone,** because at least as many unnamed sentences stay as were removed.

**The control is not EP-43's.** EP-43 took its control sentences from at most three neighbours to each side. On the section ours come from the whole section, so most stand further off: for a typical claim the other sentences stand 7.5 sentences away (median over claims of each claim's median), and on average 74 % of them are outside its paragraph. Sentences far off may be easier to lose without a change, so the section's control is the milder one. On the paragraph the same median is 2, so the control there is close to EP-43's. The distances of the removed and of the control sentences are reported beside.

## 5. Choices of mine that D-163 leaves open

1. **Every invalid reading gets the one repair,** whatever its cause. D-140 item 2 gives none for too few answers; D-163 item 7 says "an invalid reading has one repair", and D-162 read it the same way.
2. **"95 % answered" is asked of each reader apart.** The share both answered stands in the counts.
3. **"Repeats" means the same answer to given or not given,** the answer that is judged. Whether the same sentences were named again stands beside.
4. **Right on an invented passage** needs more than the right given or not given: where grounds are stated, at least one right sentence must be named, under any kind. The wrong kind is not an error.
5. **The common sentence may be the claim itself,** because D-163 lets it be named. If `common_besides_the_claim_share` is under 0.60, the following row reads the location as "here", not "nearby". Amendment 1 now decides this, and `decide` applies it.
6. **If one level is measured and fails and the other is not measured,** the end is `no_shared_definition`. What follows is the same as for `not_measured`.
7. **A removal request without an answer** leaves its claim untested. D-163 sets no bar for this; the number is reported.
8. **The second pass comes before any agreement figure.** `score` refuses until both readers have done it at each level where their reading is valid. In EP-43 a report was read between two passes. The price is a pass that may turn out not to matter.
9. **A share of common sentences under 0.60 stays "present, not located".** Amendment 1 sets "here" against "nearby", so it applies only where D-163 item 6 would have allowed "nearby".

The first freeze had one choice more, the removal on the section only. Amendment 1 has taken it away.

## 6. Limits

- **The paragraph's test covers fewer claims.** See the table of expected tested claims below.
- **The two levels are two chances.** A window needs one level that holds everything, and two are tried. D-163 sets no correction for that.
- **The same model family wrote the prompt and the check passages.** A good score shows that a reader follows the rule on clear cases, no more.
- **Agreement is not correctness.** No person checks whether a named sentence really is a ground.
- **The claims are those two models agreed on.** Nothing follows for other claims or for private text.
- **The removal shows dependence, not truth:** that the answer hangs on the named sentences, not that they are good grounds.

**What the design can detect,** simulated on invented answers with the real spread of claims over documents. The share of runs in which kappa and its lower end both reach their bars:

| Share of claims called given | true kappa 0.60 | true kappa 0.65 | true kappa 0.70 | true kappa 0.75 | true kappa 0.80 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.3 | 46 % | 86 % | 97 % | 100 % | 100 % |
| 0.5 | 50 % | 84 % | 99 % | 100 % | 100 % |
| 0.8 | 40 % | 74 % | 94 % | 99 % | 100 % |
| 0.9 | 30 % | 52 % | 76 % | 90 % | 98 % |

The spread of agreement between documents (standard deviation 0.10) is a guess. A true kappa of 0.60 passes about half the time or less, and 0.70 passes in most runs unless nearly all claims are called given.

The share of runs in which one reader meets item 5, by the true shares changed without the named and without the control sentences, with claims counted as independent:

| Claims tested | 0.50 against 0.10 | 0.60 against 0.10 | 0.65 against 0.10 | 0.70 against 0.10 | 0.65 against 0.30 | 0.70 against 0.30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | 18 % | 58 % | 78 % | 92 % | 65 % | 81 % |
| 45 | 12 % | 56 % | 80 % | 94 % | 65 % | 84 % |
| 70 | 6 % | 55 % | 84 % | 97 % | 72 % | 91 % |
| 120 | 2 % | 54 % | 89 % | 99 % | 78 % | 96 % |
| 240 | 0 % | 53 % | 95 % | 100 % | 88 % | 99 % |

How many claims each reader can be expected to have tested, if every claim it calls given names this many sentences besides itself and is answered:

| Level | Share called given | 1 named | 2 named | 3 named |
| --- | ---: | ---: | ---: | ---: |
| section | 0.3 | 108 | 108 | 107 |
| section | 0.5 | 181 | 181 | 179 |
| section | 0.8 | 290 | 289 | 287 |
| paragraph | 0.3 | 101 | 69 | 41 |
| paragraph | 0.5 | 168 | 116 | 68 |
| paragraph | 0.8 | 269 | 185 | 109 |

The paragraph falls under the bar of 30 only if few claims are given or most name four or more sentences. With 45 tested claims, one reader meets item 5 in 94 % of runs at true shares of 0.70 against 0.10, and in 84 % at 0.70 against 0.30. Both readers must meet it.

## 7. Beside, deciding nothing

Kappa for each kind alone. The claim itself named against only other sentences ("here" against "nearby"). The share given by each reader at each level. How far the named sentences stand, before or after the claim. Papers and books apart. Section against paragraph for the same claims. Intervals of the removal shares, the removal for claims that did not name themselves, and how far the removed and the control sentences stood from the claim.

## 8. Step 2

| Reader | Passages | Section | Paragraph | Removal on the section, at most | Removal on the paragraph, at most | All | Minutes, at most | Lease |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Gemma | 48 | 400 | 400 | 726 | 674 | 2,248 | 32 | `llm=c2.gemma-26b` |
| Qwen | 48 | 400 | 400 | 726 | 674 | 2,248 | 114 | `llm=c0.qwen3.8-27b-hq` |

- **Minutes** use the larger of two measured means for each reader: 0.83 seconds a request for Gemma and 3.03 for Qwen. MV-78 measured 0.75 and 3.03 seconds. MV-134 measured 0.83 and 2.17 seconds. This prompt has not been timed. The leases add 30 % and ten minutes for loading. A repair of both levels costs up to 2,200 requests more for that reader.
- **Before it starts:** this freeze is reviewed and merged, and the readings of MV-134 and MV-136 are done (D-163). `ready` checks only that the record stands on `origin/main`; the order on the cards is the planner's.
- **Order:** `ready`, `verify`, both `read` commands side by side, `score`. Each `read` command goes straight on to the second pass under the same lease.
- **A stopped command** is run again as it stands; nothing is asked twice, also when a repair stopped in its second pass.
- **If `remove` says "waits for the repair" for a level,** that is no failure: run `score`, which names the repair, then the `repair` command of each named reader, then `score_after_repair`.
- **Unload** both models at the end, also after a stop (D-089).

```bash
# ready
git fetch -q origin main && PYTHONPATH=. /work/embed-write/.venv/bin/python -m experiments.d163_claim_grounds ready
# verify
/work/gpuqueue/bin/gq run -c cpu:1 -e 2m -n "embed-write MV-130 verify-freeze" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d163_claim_grounds verify-freeze
# read_gemma
/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 52m -n "embed-write MV-130 read gemma" -- bash -c 'export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; /work/embed-write/.venv/bin/python -m experiments.d163_claim_grounds read --reader gemma --model "$GQ_MODEL" && /work/embed-write/.venv/bin/python -m experiments.d163_claim_grounds remove --reader gemma --model "$GQ_MODEL"'
# read_qwen
/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 159m -n "embed-write MV-130 read qwen" -- bash -c 'export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; /work/embed-write/.venv/bin/python -m experiments.d163_claim_grounds read --reader qwen --model "$GQ_MODEL" && /work/embed-write/.venv/bin/python -m experiments.d163_claim_grounds remove --reader qwen --model "$GQ_MODEL"'
# score
/work/gpuqueue/bin/gq run -c cpu:1 -e 4m -n "embed-write MV-130 score" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d163_claim_grounds score
# repair_gemma
/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 51m -n "embed-write MV-130 repair gemma" -- bash -c 'export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; /work/embed-write/.venv/bin/python -m experiments.d163_claim_grounds repair --reader gemma --model "$GQ_MODEL" && /work/embed-write/.venv/bin/python -m experiments.d163_claim_grounds remove --reader gemma --model "$GQ_MODEL"'
# repair_qwen
/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 156m -n "embed-write MV-130 repair qwen" -- bash -c 'export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; /work/embed-write/.venv/bin/python -m experiments.d163_claim_grounds repair --reader qwen --model "$GQ_MODEL" && /work/embed-write/.venv/bin/python -m experiments.d163_claim_grounds remove --reader qwen --model "$GQ_MODEL"'
# score_after_repair
/work/gpuqueue/bin/gq run -c cpu:1 -e 4m -n "embed-write MV-130 score" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d163_claim_grounds score
# unload_gemma
/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 1m -n "embed-write MV-130 gemma unload" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c2.gemma-26b
# unload_qwen
/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 1m -n "embed-write MV-130 qwen unload" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c0.qwen3.8-27b-hq
```

## 9. Verification of the freeze

- **Premises, all true at the pinned base:** `verify-freeze` of MV-128 was ok; its stored readings hold 507 public sentences with yes from both readers, in 40 documents; MV-127's rows hold the paragraphs of the section around each. `origin/main` with Amendment 1 (`515c590b`) was then merged in, before the second freeze.
- **Nothing had been read:** the private folder held the four frozen files and no `run` folder when it was frozen again. `freeze` refuses if one exists.
- **Freeze:** running it again gives the same bytes, in the record and in the four private files. These four also have the bytes of the first freeze. One changed byte was refused in each of the 25 pinned files: 4 private files, 5 inputs, 16 code files.
- **The whole of Step 2 was run on the real frozen rows with two invented readers,** in a temporary folder with sockets blocked. `score` gave the same end, window levels, kappas, lower ends and removal counts as a small reference written from the amended D-163. One invented reader names only the first ground it meets. On the section 0.15 of its answers changed without it, on the paragraph 0.62, and the window opened for the paragraph alone. The first freeze would have ended without a window there.
- **Deliberate faults:** 148 changes to the rules, the reply, the claims, the removal, the levels and the refusals, each on a copy with sockets blocked for the whole interpreter and a dead gateway address and key. The tests caught 146, among them the three that the review found uncaught. One of the 146 was an endless loop, stopped by hand and counted as caught.
- **Two survive, both harmless:** leaving out the test that the lower end is finite, because its range of 0.50 to 1 already excludes such values; and leaving out the test that the number of tested claims is a whole number, because the shares over it are then undefined and do not hold.
- **No request was sent** to any model, by the freeze, a test or a fault.

The private files are in `output/moves/mv130-r313/`; their hashes are in the record.
