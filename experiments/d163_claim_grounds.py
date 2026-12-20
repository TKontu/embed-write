"""MV-130 (D-163): do two local readers agree whether the grounds of a claim are stated, asked by kind of ground?

Caller: its own command line (unwired in product code by design; the row that follows D-163's ends reads its result)::

    python -m experiments.d163_claim_grounds freeze | verify-freeze                          (Step 1, no request)
    python -m experiments.d163_claim_grounds ready                                           (Step 2, first)
    python -m experiments.d163_claim_grounds read --reader gemma|qwen --model "$GQ_MODEL"    (Step 2)
    python -m experiments.d163_claim_grounds remove --reader gemma|qwen --model "$GQ_MODEL"  (Step 2, the second pass)
    python -m experiments.d163_claim_grounds score                                           (Step 2)
    python -m experiments.d163_claim_grounds repair --reader gemma|qwen --model "$GQ_MODEL"  (only if the score names it)

The claims are MV-128's public sentences with yes from both readers, by hash. One prompt, one claim a request, asked on the
claim's section and apart from that on its paragraph alone; the second pass is asked at each of the two levels (Amendment 1).
``decide`` is the one rule of D-163, pure, from whole numbers.
The reader, its journal, the kappa and the bootstrap are MV-127's and MV-128's, imported and not changed. LLM-built and
provisional: no expert or operator judgment is in it. ``test_half`` is refused by document id.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from experiments import d132_definition_round as d132
from experiments import d135_own_conclusion as d135
from experiments import moves_reader_budget as budget

REPO = d132.REPO


class At(NamedTuple):
    """Where everything lies. The tests put invented stores in its place."""
    output: Path
    out: Path
    record: Path


PRODUCTION = At(output=d132.MAIN_OUTPUT, out=d132.MOVES / 'mv130-r313',
                record=REPO / 'experiments' / 'preregistration' / 'd163_claim_grounds.json')
ROUND_1, MV128 = 'moves/mv127-r313/round-1.jsonl', 'moves/mv128-r313'
MANIFEST, SECTIONS = 'public-mv127/manifest.json', 'public-mv127/sections.jsonl'
INPUTS = {
    ROUND_1: d132.HELD_SHA256['round-1.jsonl'],
    f'{MV128}/run/main-gemma.jsonl': '83f75e1dacb26c8f4e9b7f48128a8ab8e503112fcde785dc7f1b2cc9dbc335bb',
    f'{MV128}/run/main-qwen.jsonl': '86baab0bccf802dcaeb358f43905cdb55633c7aefa57d339e72ca711a72c6b3f',
    MANIFEST: '6f7b9b43cc35cacc61f431e9481eacb254426433d7a48f66c391c0d8fd33a7af',
    SECTIONS: '5964ea1f8cedc596fe09f47ac0bd610e39979a32f813c22f91749eeb329450a3'}
MODELS = {who: f'{d135.CARD[who]}.{name}' for who, name in d132.READERS.items()}  # D-142: a reader stays on its card
PUBLIC, INVENTED = ('arxiv', 'gutenberg'), 'invented'
PER_DOC = 15
SEED = dict(claims=130001, again=130002, control=130003, bootstrap=130004, design=130005)
DESIGN = dict(repeats=400, draws=500)
SECONDS = dict(gemma=0.83, qwen=3.03)  # the larger mean of MV-78 (0.75, 3.03) and MV-134 (0.83, 2.17) for a request
LEVELS, TASK = ('section', 'paragraph'), 'grounds'
FREEZE = ('The second freeze. The first (record sha256 75647bb174895db930f75376237620f5ebc056cd26bf250f3b376a7e434314c1) was replaced after '
          'its independent review and before any reader was asked, because Amendment 1 of D-163 asks the removal at each level. Wording, '
          'claims, seeds of the claims, passages and bars are the same.')


def _refuse(text: str) -> SystemExit:
    return SystemExit(f'refused: {text}')


# --- the wording --------------------------------------------------------------------------------------------------

def _example(claim, text):
    return {'claim': claim, 'text': text}


def _near(claim, *its):
    return [{'case': case, 'claim': claim, 'text': text, 'why_not': why}
            for case, (text, why) in zip(('background', 'parallel claim', 'repetition'), its, strict=True)]


_MILL, _TOWN, _GUARD = ('The mill stood still for want of water.', 'The lower town suffers more from floods than the upper town.',
                        'The night guard should be kept.')
_INK = 'The new ink is the more lasting one, for it kept its colour through all eight washes.'
_TOWER = 'The chapel is older than its tower, as Marchetti (1961) showed from the mortar.'
_BELL = 'The bell cannot have come by road, since no cart of that time could bear its weight.'
KINDS = [
    {'name': 'observation',
     'definition': 'An observation, a measured or counted value, or a result that the claim rests on.',
     'test': 'Does the sentence state something that was seen, measured, counted or found, and does the claim rest on it?',
     'no': 'Do NOT name an observation or a value that is about something else or that only describes the setting.',
     'examples': [
         _example(_MILL, 'In nine of the twelve weeks the stream ran below the lip of the wheel.'),
         _example('Visitors skip the long captions.', 'On 41 of the 50 plates their eyes left the caption after its first line.'),
         _example(_INK, _INK)],
     'near_misses': _near(
         _MILL, ('The mill had two wheels and a staff of eleven.', 'Background: counted values, but the claim does not rest on them.'),
         ('The bakery next door closed for want of flour.', 'A parallel claim about something else.'),
         ('It was the lack of water, in short, that brought the mill to a halt.', 'A repetition: the claim once more, and nothing that was observed.'))},
    {'name': 'source',
     'definition': 'A source that the claim rests on: a citation, a named work or person, or a pointer to a table or figure.',
     'test': 'Does the sentence cite, name or point to a source, and does the claim rest on that source?',
     'no': 'Do NOT name a source that is given for another statement, a person or work that is only the subject of the sentence, or a '
           'pointer that only says where a topic is treated ("Section 4 describes the pump").',
     'examples': [
         _example(_TOWN, 'Table 3 lists every flood by district.'),
         _example('Apprentices of the dye works died young.', 'Hallberg (1998) followed the same guild over thirty years and reports this.'),
         _example(_TOWER, _TOWER)],
     'near_misses': _near(
         _TOWN, ('Petrov (2004) tells the history of the town hall.', 'Background: the source is about something else.'),
         ('The upper town suffers more from fires (Petrov, 2004).', 'The source belongs to a parallel claim.'),
         ('As was said above, floods strike the lower town harder.', 'A repetition that points back to the claim and to no source.'))},
    {'name': 'reason',
     'definition': 'A reason that the author gives for the claim: an argument, a principle or an explanation offered in its support.',
     'test': 'Does the sentence say why the claim holds, so that "because" could stand between the claim and this sentence?',
     'no': 'Do NOT name what follows from the claim ("so the wheel was sold"), or a remark on the same topic that gives no reason.',
     'examples': [
         _example(_GUARD, 'A house that stands empty after dark invites thieves.'),
         _example('Long poems are hard to learn by heart.', 'Memory holds on to what it can survey at one glance.'),
         _example(_BELL, _BELL)],
     'near_misses': _near(
         _GUARD, ('The night guard begins work at ten.', 'Background: it gives no reason for keeping the guard.'),
         ('The day guard should be paid better.', 'A parallel claim, not a reason for this one.'),
         ('We should not do without a guard at night.', 'A repetition: the claim once more, and no reason for it.'))},
]
KIND_NAMES = tuple(k['name'] for k in KINDS)
INTRO = ('You read numbered sentences from a document. One of them, between ">>>" and "<<<", is a claim of the author. Which sentences '
         'state grounds for this claim? Answer for each of three kinds of grounds.')
RULES = (
    'What never counts, under any kind:\n'
    '- Background: a sentence that introduces the topic, describes the setting or gives a fact without supporting the claim.\n'
    '- A parallel claim: another claim that stands beside this one, also if it is about the same thing.\n'
    '- A repetition: a sentence that says the claim again in other words or sums it up.\n\n'
    'How to answer:\n'
    "- The claim's own sentence may be named too, if it states grounds itself beside the claim.\n"
    '- One sentence may stand under more than one kind.\n'
    '- Judge only what is written here, not whether the claim is true and not whether its grounds are good.\n'
    '- Use only the numbers at the start of the lines. A number in brackets inside a sentence is a reference mark.\n'
    '- If no sentence states grounds of a kind, write none for that kind.')
REPLY = ('Reply with exactly these three lines and nothing else. After each colon write the numbers of the sentences with commas '
         'between them, or the word none:\n' + '\n'.join(f'{k}: <numbers or none>' for k in KIND_NAMES))


def _kind_text(k: dict) -> str:
    def shown(x):
        return f"- Claim with its own grounds: {x['text']}" if x['claim'] == x['text'] else f"- Claim: {x['claim']} Sentence: {x['text']}"
    return '\n'.join([f"{k['name']}: {k['definition']}", f"Question: {k['test']}", k['no'], 'Examples of yes:', *map(shown, k['examples']),
                      'Near-miss examples of no:', *(f"{shown(x)} [{x['why_not']}]" for x in k['near_misses'])])


def _flat(view: dict) -> list[str]:
    return [s for p in view['paragraphs'] for s in p]


def build_prompt(view: dict) -> str:
    """The one prompt of both levels: the sentences numbered from 1 over the paragraphs shown, the claim marked. Anything that
    is not public or invented is refused here too."""
    if view['source'] not in (*PUBLIC, INVENTED):
        raise _refuse('only public or invented text may stand in a prompt')
    lines, k = [], 0
    for p in view['paragraphs']:
        for text in p:
            if '>>>' in text or '<<<' in text:
                raise _refuse('a sentence holds the marker of the claim')
            text = ' '.join(text.split())
            lines.append(f'{k + 1}. >>> {text} <<<' if k == view['at'] else f'{k + 1}. {text}')
            k += 1
        lines.append('')
    return '\n\n'.join([INTRO, *map(_kind_text, KINDS), RULES, 'Sentences:\n' + '\n'.join(lines[:-1]),
                        f"The claim is sentence {view['at'] + 1}. {REPLY}"])


_LINE = re.compile(r'\s*([A-Za-z]+)\s*:\s*(\S.*?)\s*')


def parse_reply(text: str, n: int) -> dict[str, list[int]] | None:
    """The sentence numbers by kind, or None: three lines in the given order, each with ``none`` or with different numbers from 1
    to ``n`` and commas between them. Case, space and empty lines do not matter; anything else is no answer."""
    lines, out = [x for x in (text or '').split('\n') if x.strip()], {}
    if len(lines) != len(KIND_NAMES):
        return None
    for name, line in zip(KIND_NAMES, lines):
        m = _LINE.fullmatch(line)
        if not m or m[1].lower() != name:
            return None
        parts = [] if m[2].lower() == 'none' else [x.strip() for x in m[2].split(',')]
        if not all(re.fullmatch('[1-9][0-9]{0,5}', x) and int(x) <= n for x in parts) or len(set(parts)) != len(parts):
            return None
        out[name] = sorted(map(int, parts))
    return out


def named(answer: dict) -> list[int]:
    return sorted({k for its in answer.values() for k in its})


def given(answer: dict) -> bool:
    """D-163 item 2: derived, at least one sentence under any kind."""
    return bool(named(answer))


# --- the invented check passages ----------------------------------------------------------------------------------

def _passage(case: str, kind: str | None, *sentences: str) -> dict:
    """``*`` marks the claim, ``+`` a sentence that states its grounds, ``/`` a new paragraph."""
    pars, at, right, k = [[]], None, [], 0
    for s in sentences:
        if s == '/':
            pars.append([])
            continue
        k += 1
        head = re.match(r'[*+]*', s)[0]
        at = k - 1 if '*' in head else at
        right += [k] if '+' in head else []
        pars[-1].append(s[len(head):])
    return {'case': case, 'paragraphs': pars, 'at': at, 'grounds': {name: right if name == kind else [] for name in KIND_NAMES}}


_OWN, _NONE, _BACK, _PARALLEL, _AGAIN = "claim's own sentence", 'none', 'background', 'parallel claim', 'repetition'
CHECK = [  # LLM-built; no expert or operator looked at them
    _passage('observation', 'observation', 'The ferry company replaced its ropes in May.', '*The new ropes wear out sooner than the old ones.',
             '+After ten weeks, fourteen of the twenty new ropes had broken strands.', 'The ferry runs between two islands.'),
    _passage('observation', 'observation', '+Of the 63 jars we opened, 58 had a seal burst by ice.', 'The jars belonged to a pharmacy.',
             '*Frost had reached the cellar at least once.', 'The pharmacy was sold in 1931.'),
    _passage('observation', 'observation', '*Children find the north gate harder to use than adults do.', 'The gate was put up by the parish.', '/',
             '+In the trial, children needed 19 seconds to open it and adults needed 6.', 'A second gate stands behind the school.'),
    _passage('observation', 'observation', 'The choir sings in two halls.',
             '+A clap was heard for 4.1 seconds in the old hall and for 1.3 seconds in the new one.', '*The old hall has the longer echo.',
             'Both halls belong to the city.'),
    _passage('observation', 'observation', '*The orchard is recovering from the blight.', 'It covers four hectares by the river.',
             '+This spring 212 trees set fruit, against 90 the spring before.', 'The owner also keeps bees.'),
    _passage('observation', 'observation', 'A clerk copied the tax rolls each winter.', '*The clerk of 1742 worked in haste.', '/',
             '+His pages hold three times as many blots as those of any other year.', 'The rolls are kept in an oak chest.'),
    _passage('source', 'source', '*Salt glaze came to the valley from the coast.', 'The valley has clay of two colours.',
             '+Dahlgren (1987) traces the recipe back to a harbour workshop.', 'Most kilns there burned pine.'),
    _passage('source', 'source', 'The bridge has six arches.', '*The fourth arch carries the greatest load.',
             '+See Table 5 for the load on each arch.', 'A footpath runs below it.'),
    _passage('source', 'source', '+The diary of the harbour master, Ines Falk, is our authority for this.',
             '*The harbour was closed during the whole of that winter.', 'The harbour has a stone pier.'),
    _passage('source', 'source', '*Barley was sown earlier in the south.', '/', 'Fields in the region are small.',
             '+On the sowing dates we rely on the estate survey edited by Moreau and Lind [14].', 'Rye was grown as well.'),
    _passage('source', 'source', 'Two dialects are spoken on the island.', '*The western dialect is losing its old plural.',
             'The island has one school.', '+Figure 2 gives the share of old plurals for each decade.'),
    _passage('source', 'source', '+Bianchi, who repaired the organ in 1962, is our source for the origin of the pipes.',
             '*The pipes were recast from an older instrument.', 'The organ stands in the west gallery.', 'Concerts are held there in June.'),
    _passage('reason', 'reason', '*The council should not have sold the well.',
             '+A town that sells its only water puts itself into the hands of the buyer.', 'The sale took place on a market day.',
             'The well lies behind the church.'),
    _passage('reason', 'reason', 'The letter was found in a drawer.', '*It must have been written before the wedding.',
             '+A husband would not address his own wife by her maiden name.', 'The paper is folded twice.'),
    _passage('reason', 'reason', '+Whoever is paid by one party will sooner or later favour that party.',
             '*Judges should therefore be paid from the common purse.', 'The court sits on Mondays.', 'Its hall was painted in spring.'),
    _passage('reason', 'reason', '*A shorter test serves nervous pupils better.', 'The test is taken in the gymnasium.', '/',
             '+Fear grows with every minute, and a short test leaves it little time to grow.', 'Pupils bring their own pens.'),
    _passage('reason', 'reason', 'The guild kept two account books.', '*The second book was meant to deceive the tax office.',
             '+An honest guild has no need to enter the same sums twice with different totals.', 'Both books are bound in calf.'),
    _passage('reason', 'reason', '*A hedge protects the beds better than a wall.', 'The beds lie on the east side.',
             '+A wall throws the wind down behind it, whereas a hedge lets part of it through and slows it.', 'The gardener lives next door.'),
    _passage(_OWN, 'observation', 'The dam was built in four years.', '*+The dam leaks at its foot, since the gauge there fills with 30 litres a night.',
             'A road runs along its crest.', 'It is named after a saint.'),
    _passage(_OWN, 'observation', '*+With 47 of 50 lamps still burning after a year, the new wick is clearly the sounder choice.',
             'Lamps are lit at dusk.', 'The old wick was made of cotton.'),
    _passage(_OWN, 'source', 'The chronicle has three parts.', '*+The third part is a later addition, as Weiss (1979) argued from its spelling.',
             'It was bound in leather.', 'The chronicle is shown on feast days.'),
    _passage(_OWN, 'source', 'The road crosses two parishes.',
             '*+According to the land register of 1810, the road belonged to the abbey and not to the crown.', 'It is paved with flint.'),
    _passage(_OWN, 'reason', '*+The festival ought to move to autumn, because the heat of July keeps old people at home.', 'It lasts three days.',
             'A brass band opens it.'),
    _passage(_OWN, 'reason', 'The museum opens at ten.', '*+One guard cannot be enough, for nobody can watch two doors at once.',
             'Tickets are sold in the lobby.', 'The lobby was painted last year.'),
    _passage(_NONE, None, 'This chapter deals with the market square.', '*The square was the true heart of the town.',
             'The next chapter turns to the harbour.', 'Readers in a hurry may skip the notes.'),
    _passage(_NONE, None, 'We first sorted the letters by hand.', 'Then we numbered each envelope.', '*The writer was a deeply lonely person.',
             'The envelopes were put back into their box.'),
    _passage(_NONE, None, '*Modern chairs are uglier than old ones.', 'What should a visitor look for in a chair?', 'The next room shows tables.'),
    _passage(_NONE, None, 'The survey form had two pages.', '*People in the hills trust their neighbours more than people in the plain do.',
             'Forms were sent out in March and collected in April.', 'The office paid for the stamps.'),
    _passage(_NONE, None, '*The composer never forgave his teacher.', 'Let us now look at the second symphony.', '/', 'It opens in a minor key.',
             'The score is printed at the end of this book.'),
    _passage(_NONE, None, 'The lock is sold in two colours.', 'Turn the key to the left.', '*This lock will outlast the door.', 'Oil it once a year.'),
    _passage(_BACK, None, 'The lighthouse was built in 1884 and stands 31 metres high.',
             '*The last keeper invented the ghost story to keep visitors away.', 'Its lamp was changed to electric light in 1926.',
             'A narrow stair leads to the top.'),
    _passage(_BACK, None, 'The region has 14 villages and about 9,000 inhabitants.', '*Its folk songs are wiser than they first sound.',
             'Families there have kept sheep for centuries.', 'Winters in the region are long.'),
    _passage(_BACK, None, 'Glass has been made here since 1650 (Orsini, 1990).',
             '*The present owner understands colour better than any of his forebears did.', 'The works employ 40 people.',
             'The furnace burns day and night.'),
    _passage(_BACK, None, 'Chess came to Europe in the Middle Ages.', 'It is played on a board of 64 squares.', '/',
             '*The club lost its spirit when it moved to the new building.', 'The club meets on Thursdays.'),
    _passage(_BACK, None, 'The river is 210 kilometres long.', 'It rises in the eastern hills.', '*The poet feared the river more than he admired it.',
             'Three towns lie on its banks.'),
    _passage(_BACK, None, 'The school was founded by nuns in 1902.', '*Its pupils learn more from each other than from their teachers.',
             'It has 320 pupils and a large garden.', 'The roof was renewed two years ago.'),
    _passage(_PARALLEL, None, '*The baker was the most respected man in the village.', 'The smith was the most feared.', 'The priest was the loneliest.',
             'Each of them lived by the green.'),
    _passage(_PARALLEL, None, 'Blue paint makes a room seem colder.', '*Yellow paint makes a room seem larger.', 'Dark floors make a room seem older.'),
    _passage(_PARALLEL, None, 'The first novel is too long.', '*The second novel is too timid.', 'The third novel is too clever for its own good.',
             'All three are still in print.'),
    _passage(_PARALLEL, None, '*The tax on salt was the cruellest of all.', 'The tax on windows was the silliest.', '/',
             'The tax on beer pleased nobody but the brewers.', 'All three were raised in the same year.'),
    _passage(_PARALLEL, None, 'Cats are the better hunters.', '*Dogs are the better companions.', 'Horses are the better workers.', 'The farm kept all three.'),
    _passage(_PARALLEL, None, 'The northern gate was built for show.', '*The southern gate was built for war.', 'The eastern gate was built for trade.',
             'A wall joins all the gates.'),
    _passage(_AGAIN, None, '*The treaty weakened both kings.', 'Neither king, in other words, came out of the treaty stronger.', 'It was signed in a tent.',
             'To say it once more, both crowns lost by it.'),
    _passage(_AGAIN, None, 'The painter worked at night.', '*Her late pictures are her best.',
             'It is the late pictures, then, that deserve the highest praise.', 'They hang in the upper gallery.'),
    _passage(_AGAIN, None, '*Small shops give a street its life.', 'A street owes its life, that is, to its small shops.',
             'This street runs from the station to the park.'),
    _passage(_AGAIN, None, 'In brief, the plan was bound to fail.', 'The plan had eleven pages.', '*The plan had no chance of success from the first day.',
             'It was filed in a green folder.'),
    _passage(_AGAIN, None, '*Silence is the strongest part of the play.', 'The play has four acts.', '/', 'Nothing in the play is as strong as its silences.',
             'It was first staged in a barn.'),
    _passage(_AGAIN, None, 'The old teacher was wiser than the new one.', 'Both taught geometry.', '*Of the two teachers, the older had more wisdom.',
             'The school stood on a hill.'),
]


def check_rows() -> list[dict]:
    return [{'claim': k, 'doc': f'invented-{k:02d}', 'section': 'passage', 'source': INVENTED, 'paragraphs': x['paragraphs'], 'at': x['at'],
             'cut': False} for k, x in enumerate(CHECK)]


def check_right(answers: list) -> dict:
    """One reader on the invented passages. Right: "none" under all kinds where nothing is stated; otherwise at least one of the
    sentences that state grounds, under any kind. No answer is wrong. The last two figures stand beside and decide nothing."""
    wrong, sentences, kinds = Counter(), 0, 0
    for x, a in zip(CHECK, answers, strict=True):
        want = named(x['grounds'])
        good = a is not None and (bool(set(want) & set(named(a))) if want else not given(a))
        wrong[x['case']] += not good
        sentences += a is not None and named(a) == want
        kinds += a is not None and [k for k in KIND_NAMES if a[k]] == [k for k in KIND_NAMES if x['grounds'][k]]
    right = len(CHECK) - sum(wrong.values())
    return dict(right=right, of=len(CHECK), share=right / len(CHECK), wrong_by_case={k: n for k, n in sorted(wrong.items()) if n},
                exactly_the_right_sentences=sentences, exactly_the_right_kinds=kinds)


# --- the claims and what is shown ---------------------------------------------------------------------------------

def _check_inputs(at: At) -> None:
    for name, want in INPUTS.items():
        path = at.output / name
        if not path.is_file() or d132._sha(path.read_bytes()) != want:
            raise _refuse(f'{path.name} is missing or differs from its pinned hash')


def _public_sections(at: At) -> dict:
    """(document, section) -> its source and paragraphs, as fetched; only documents that the manifest names with a public source."""
    source = {d['doc_id']: d['source'] for d in d132._load(at.output / MANIFEST)['documents']}
    return {(s['doc'], s['section']): (s['source'], [p['frame'] for p in s['paragraphs']]) for s in d132.load_rows(at.output / SECTIONS)
            if source.get(s['doc']) == s['source'] and s['source'] in PUBLIC}


def agreed_claims(at: At) -> list[dict]:
    """Every sentence of MV-128 marked public with yes from both readers. Each is proven public before anything is made of it: its
    document stands in the manifest of the public fetch, and its section there has the same sentences."""
    _check_inputs(at)
    rows, public = d132.load_rows(at.output / ROUND_1), _public_sections(at)
    m, jobs = d135._reader(at.output / ROUND_1), d135.build_jobs('main', rows)
    said = {who: m.load_answers(at.output / MV128, ('main',), who, rows)[0] for who in MODELS}
    out = []
    for j in jobs:
        row = rows[j['row']]
        if j['stage'] != 'first' or j['task'] != d135.CANDIDATE or row['source'] == 'private':
            continue
        for k, i in enumerate(range(*j['chunk'])):
            if all(said[who][j['unit']][d135.CANDIDATE][k] == 1 for who in MODELS):
                pars = [p['frame'] for p in row['paragraphs']]
                if public.get((row['doc'], row['section'])) != (row['source'], pars):
                    raise _refuse('a claim is not proven public')
                home, place = next((h, i - sum(map(len, pars[:h]))) for h in range(len(pars)) if i < sum(map(len, pars[:h + 1])))
                out.append(dict(doc=row['doc'], section=row['section'], source=row['source'], paragraphs=pars, home=home, place=place))
    return out


def draw_claims(claims: list[dict]) -> list[dict]:
    """At most ``PER_DOC`` claims a document by seed, in the order they stand in."""
    by = {}
    for k, c in enumerate(claims):
        by.setdefault(c['doc'], []).append(k)
    rng = np.random.default_rng(SEED['claims'])
    kept = sorted(by[d][int(i)] for d in sorted(by) for i in rng.permutation(len(by[d]))[:PER_DOC])
    return [dict(claims[k], claim=n) for n, k in enumerate(kept)]


def fit(paragraphs: list, home: int, fits) -> tuple[int, int]:
    """The run of whole paragraphs around ``home`` that is shown: always the nearest next one, the one before first; a side whose
    next paragraph does not fit is closed."""
    a, b = home, home + 1
    if not fits(a, b):
        raise _refuse("the claim's paragraph alone exceeds the request budget")
    before, after = True, True
    while (before := before and a > 0) | (after := after and b < len(paragraphs)):
        if before and (not after or home - (a - 1) <= b - home):
            a, before = (a - 1, True) if fits(a - 1, b) else (a, False)
        else:
            b, after = (b + 1, True) if fits(a, b + 1) else (b, False)
    return a, b


def level_row(claim: dict, level: str) -> dict:
    """What a reader sees of one claim: its section, cut to the budget if need be, or its paragraph alone."""
    pars, home = claim['paragraphs'], claim['home']

    def shown(a, b):
        return {**{k: claim[k] for k in ('claim', 'doc', 'section', 'source')}, 'paragraphs': pars[a:b],
                'at': sum(map(len, pars[a:home])) + claim['place'], 'cut': level == 'section' and (a, b) != (0, len(pars))}

    def fits(a, b):
        return len(build_prompt(shown(a, b)).encode('utf-8')) <= d132.MAX_PROMPT_BYTES
    return shown(*fit(pars, home, fits)) if level == 'section' else shown(home, home + 1)


def without(view: dict, drop) -> dict:
    """The view without the sentences of these numbers (from 1); the rest is numbered anew and an empty paragraph is gone."""
    drop, k, pars = set(drop), 0, []
    if view['at'] + 1 in drop:
        raise _refuse('the claim itself is never removed')
    for p in view['paragraphs']:
        pars.append([s for i, s in enumerate(p, k + 1) if i not in drop])
        k += len(p)
    return dict(view, paragraphs=[p for p in pars if p], at=view['at'] - sum(i <= view['at'] for i in drop))


def removal_rows(rows: list[dict], answers: list, who: str, level: str) -> tuple[list[dict], dict]:
    """D-163 item 5 at one level, from one reader's own answers there: without the sentences it named, and as a control without as
    many others of the same level. The claim stays. A claim that names only itself, or has too few others, is left out and counted."""
    out, n = [], dict(given=0, names_only_the_claim=0, too_few_others=0, planned=0)
    for place, (row, a) in enumerate(zip(rows, answers, strict=True)):
        if a is None or not given(a):
            continue
        n['given'] += 1
        mine = [k for k in named(a) if k != row['at'] + 1]
        others = [k for k in range(1, len(_flat(row)) + 1) if k != row['at'] + 1 and k not in mine]
        if not mine or len(others) < len(mine):
            n['too_few_others' if mine else 'names_only_the_claim'] += 1
            continue
        n['planned'] += 1
        rng = np.random.default_rng([SEED['control'], row['claim'], list(MODELS).index(who), LEVELS.index(level)])
        control = sorted(int(k) for k in rng.choice(others, size=len(mine), replace=False))
        out += [dict(without(row, drop), condition=what, removed=drop, place=place) for what, drop in (('named', mine), ('control', control))]
    return out, n


# --- the one rule (D-163) -----------------------------------------------------------------------------------------

BARS = dict(answered='0.95', twice='0.95', same='0.90', kappa='0.60', low='0.50', given_least='0.10', given_most='0.90', check='0.85',
            tested=30, changed='0.60', more_than_control='0.30', common='0.60')
WINDOW, NOT_RESTING, NO_DEFINITION, NOT_MEASURED = (
    'window_at_the_levels_that_passed', 'agreed_but_not_shown_to_rest_on_the_named_sentences', 'no_shared_definition', 'not_measured')
OUTCOMES = {
    WINDOW: 'At one level or both, item 4 holds and item 5 holds there for both readers: a following row builds the widening window on '
            'MV-134\'s claims, at those levels only.',
    NOT_RESTING: 'Item 4 at one level or both, and at none of them item 5 for both readers: the answer is agreed but not shown to rest on '
                 'the named sentences; no window is built on it.',
    NO_DEFINITION: 'Neither level under item 4, and at least one level measured: MV-130 ends and MV-131 does not use grounds.',
    NOT_MEASURED: 'No level has a valid reading after the one repair: no agreement figure exists; MV-130 ends and MV-131 does not use '
                  'grounds.'}


def _share(a, b) -> Fraction | None:
    """Exact, and None for anything that is not a share of whole numbers."""
    return Fraction(a, b) if type(a) is int and type(b) is int and 0 <= a <= b and b else None


def _least(x, bar: str) -> bool:
    return x is not None and x >= Fraction(BARS[bar])


def kappa_of(t: dict) -> Fraction | None:
    """Cohen's kappa of the two-by-two table, exact; None if it is not defined."""
    cells = [(t or {}).get(k) for k in ('both', 'only_gemma', 'only_qwen', 'neither')]
    if any(type(x) is not int or x < 0 for x in cells):
        return None
    a, b, c, d = cells
    n = a + b + c + d
    chance = (a + b) * (a + c) + (c + d) * (b + d)
    return Fraction((a + d) * n - chance, n * n - chance) if n * n != chance else None


def reading_counts(first: list, again: list) -> dict[str, int]:
    """One reader at one level. ``again``: (place in ``first``, second answer). The same: given both times or not given both times."""
    twice = [(given(first[k]), given(a)) for k, a in again if first[k] is not None and a is not None]
    return dict(claims=len(first), answered=sum(a is not None for a in first), given=sum(a is not None and given(a) for a in first),
                repeated=len(again), twice=len(twice), same=sum(x == y for x, y in twice))


def causes(c: dict | None) -> list[str]:
    """Why a reading is invalid: too few answers, too few second answers (D-143), or another answer too often."""
    c = c or {}
    x = dict(answered=_share(c.get('answered'), c.get('claims')), twice=_share(c.get('twice'), c.get('repeated')),
             same=_share(c.get('same'), c.get('twice')))
    return [k for k in x if not _least(x[k], k)]


def invalid(levels: dict) -> dict[str, list[str]]:
    """reading -> its causes, for the four readings of D-163 item 3 by the two readers."""
    got = {f'{level}-{who}': causes(((levels.get(level) or {}).get('readings') or {}).get(who)) for level in LEVELS for who in MODELS}
    return {k: v for k, v in got.items() if v}


def _location(f: dict, both) -> str:
    """D-163 item 6 with Amendment 1: common sentences that are mostly the claim itself are "here" and not "nearby"."""
    common, beside = _share(f.get('common'), both), _share(f.get('common_besides_the_claim'), both)
    if not _least(common, 'common') or beside is None or beside > common:
        return 'present, not located'
    return 'nearby, with the sentences named' if _least(beside, 'common') else 'here, in the claim itself, with the sentence named'


def _level(f: dict, check: dict, bad: list[str]) -> dict:
    """D-163 items 4 and 6 at one level."""
    if bad:
        return dict(state='not_measured', failed=bad, location=None)
    t, low = f.get('table') or {}, f.get('low')
    share = {who: _share(f['readings'][who].get('given'), f['readings'][who].get('answered')) for who in MODELS}
    holds = {'kappa': _least(kappa_of(t), 'kappa'),
             'low': type(low) is float and math.isfinite(low) and float(BARS['low']) <= low <= 1,
             **{f'given_{who}': _least(x, 'given_least') and x <= Fraction(BARS['given_most']) for who, x in share.items()},
             **{f'check_{who}': _least(_share(*((check.get(who) or {}).get(k) for k in ('right', 'of'))), 'check') for who in MODELS}}
    failed = [k for k, ok in holds.items() if not ok]
    return dict(state='failed' if failed else 'passed', failed=failed, location=None if failed else _location(f, t.get('both')))


def _rests(x: dict | None) -> dict:
    """D-163 item 5 for one reader at one level."""
    x = x or {}
    tested, mine, control = x.get('tested'), _share(x.get('named'), x.get('tested')), _share(x.get('control'), x.get('tested'))
    holds = dict(tested=type(tested) is int and tested >= BARS['tested'], changed=_least(mine, 'changed'),
                 more_than_control=None not in (mine, control) and _least(mine - control, 'more_than_control'))
    failed = [k for k, ok in holds.items() if not ok]
    return dict(holds=not failed, failed=failed)


def decide(facts: dict, repaired=()) -> dict:
    """D-163 items 4 to 7, pure, from whole numbers and without rounding; ``low`` is the one computed figure. What is missing,
    undefined or impossible does not hold. A level goes to the window only if items 4 and 5 both hold there. An invalid reading has
    one repair, asked for once and for all invalid readings together; after it the level is not measured."""
    levels = facts.get('levels') or {}
    bad = invalid(levels)
    if bad and not repaired:
        return dict(status='repair', outcome=None, repair=list(bad), causes=bad)
    state = {level: _level(levels.get(level) or {}, facts.get('check') or {},
                           [f'{k} of {who}' for who in MODELS for k in bad.get(f'{level}-{who}', ())]) for level in LEVELS}
    removal = facts.get('removal') or {}
    rests = {level: {who: _rests((removal.get(level) or {}).get(who)) for who in MODELS} for level in LEVELS}
    passed = [level for level in LEVELS if state[level]['state'] == 'passed']
    window = [level for level in passed if all(x['holds'] for x in rests[level].values())]
    if passed:
        outcome = WINDOW if window else NOT_RESTING
    else:
        outcome = NOT_MEASURED if all(x['state'] == 'not_measured' for x in state.values()) else NO_DEFINITION
    return dict(status='end', outcome=outcome, repair=[], levels=state, rests_on_the_named=rests, window_levels=window)


# --- the jobs and the readers -------------------------------------------------------------------------------------

def build_jobs(stage: str, rows: list[dict]) -> list[dict]:
    """One claim a request, the same list for both readers. At each level the same tenth of the claims, by seed, is read again
    after the first pass; a repair reading asks the whole list of its level once more."""
    def job(pas, k):
        return dict(job_key=f'{pas}:{k}:{TASK}', stage=pas, unit=k, task=TASK, row=k, chunk=[0, len(_flat(rows[k]))])
    again = (sorted(int(k) for k in np.random.default_rng(SEED['again']).permutation(len(rows))[:-(-len(rows) // 10)])
             if stage.removesuffix('-repair') in LEVELS else [])
    return [job('first', k) for k in range(len(rows))] + [job('again', k) for k in again]


def _reader(who: str):
    """A private copy of MV-127's module that reads our stages with its own journal, attempts and checks. A request holds one
    claim, so one that does not parse after its three attempts cannot be asked in parts: it has no answer."""
    def ask(request, chunk):
        answer = request(chunk)[0]
        return [answer], 'unanswered' if answer is None else 'ok'
    m = budget._private_module(d132)
    m.STAGE_FILE = {'check': 'check.jsonl', **{f'removal-{level}': f'removal-rows-{level}-{who}.jsonl' for level in LEVELS},
                    **{f'{level}{end}': f'{level}.jsonl' for level in LEVELS for end in ('', '-repair')}}
    m.MARK_TASKS, m.mark_texts, m._ask = (TASK,), lambda: {TASK: None}, ask
    m.v3 = SimpleNamespace(build_mark_prompt=lambda view, chunk, mark: build_prompt(view), parse_marks=lambda text, n: [parse_reply(text, n)])
    m.build_jobs = lambda stage, rows, best=None: build_jobs(stage, rows)
    return m


def _main_bytes(path: Path) -> bytes | None:
    """The file as it stands on ``origin/main``, as last fetched."""
    got = subprocess.run(['git', 'show', f'origin/main:./{Path(path).name}'], cwd=Path(path).parent, capture_output=True)
    return got.stdout if got.returncode == 0 else None


def gate(at: At = PRODUCTION) -> dict[str, bool]:
    held = _main_bytes(at.record)
    return dict(record_on_main=held is not None and held == Path(at.record).read_bytes())


def _open(at: At, who: str, model: str) -> None:
    """What must hold before a request."""
    if not gate(at)['record_on_main']:
        raise _refuse('the run record does not stand on origin/main as it stands here (fetch first, if it was just merged)')
    if model != MODELS[who]:
        raise _refuse(f'{model!r} is not {MODELS[who]} (D-142)')
    verify_freeze(at)
    _check_journals(at, who)


def _check_journals(at: At, who: str) -> None:
    for p in sorted((at.out / 'run').glob(f'*-{who}.jsonl')):
        jobs, heads = d132.load_journal(p)
        if {r['model'] for r in (*jobs.values(), *heads)} - {MODELS[who]}:
            raise _refuse(f'{p.name} names another model than {MODELS[who]} (D-142)')


def _ask(at: At, stages, who: str, model: str, client, pause: float) -> list[dict]:
    m = _reader(who)
    return [m.read_stage(at.out, s, who, model, {}, client=client, pause=pause) for s in stages]


def _repaired(at: At) -> list[str]:
    """The readings that a score has sent to their one repair."""
    path = at.out / 'needs-repair.json'
    return d132._load(path)['repair'] if path.is_file() else []


def load_answers(at: At, stage: str, who: str, rows: list[dict]) -> tuple[list, list]:
    """(the first answers in the order of the rows, the second ones with their place). Refused unless the journal is whole, fits the
    job list and holds only what ``parse_reply`` can give."""
    first, again = [], []
    for job, rec in _reader(who)._read_jobs(at.out, stage, who, rows):
        a = rec['labels'][0] if len(rec['labels']) == 1 else {}
        good = a is None or (list(a) == list(KIND_NAMES) and parse_reply('\n'.join(
            f"{k}: {', '.join(map(str, its)) or 'none'}" for k, its in a.items()), job['chunk'][1]) == a)
        if not good or any(rec.get(k) != x for k, x in job.items()):
            raise _refuse(f'a record of {stage}-{who}.jsonl does not fit the job list')
        if job['stage'] == 'first':
            first.append(a)
        else:
            again.append((job['row'], a))
    return first, again


def _level_answers(at: At, level: str, who: str, rows: list[dict], repaired) -> tuple[list, list]:
    """Of a repaired reading only the new answers count (D-140)."""
    return load_answers(at, f'{level}-repair' if f'{level}-{who}' in repaired else level, who, rows)


def read(at: At, who: str, model: str, *, client=None, pause: float = 2.0) -> list[dict]:
    """The invented passages, the section and the paragraph of one reader. The same command resumes a reading that was stopped."""
    _open(at, who, model)
    return _ask(at, ('check', *LEVELS), who, model, client, pause)


def remove(at: At, who: str, model: str, *, client=None, pause: float = 2.0) -> dict:
    """The second pass of one reader, at both levels. A level waits while its reading still has a repair, and is not asked if that
    reading stays invalid."""
    _open(at, who, model)
    repaired, out, plan = _repaired(at), {}, {}
    for level in LEVELS:
        rows = d132.load_rows(at.out / f'{level}.jsonl')
        first, again = _level_answers(at, level, who, rows, repaired)
        if causes(reading_counts(first, again)):
            out[level] = dict(state='not measured' if repaired else 'waits for the repair')
        else:
            plan[level] = removal_rows(rows, first, who, level)
    for level, (asked, n) in plan.items():
        d132.put(at.out / f'removal-rows-{level}-{who}.jsonl', d132.row_bytes(asked))
        out[level] = dict(state='read', **n, run=_ask(at, (f'removal-{level}',), who, model, client, pause)[0])
    return dict(reader=who, levels={level: out[level] for level in LEVELS})


def repair(at: At, who: str, model: str, *, client=None, pause: float = 2.0) -> list[dict]:
    """The one repair: every request of the levels the score named for this reader, into new files. If it is done, nothing is asked
    again, so that the same command can go on to a second pass that was stopped."""
    _open(at, who, model)
    its = [x.split('-')[0] for x in _repaired(at) if x.endswith(f'-{who}')]
    if not its:
        raise _refuse(f'no score names {who} for a repair')
    if all(len(d132.load_journal(d132._journal_path(at.out, f'{level}-repair', who))[0])
           == len(build_jobs(level, d132.load_rows(at.out / f'{level}.jsonl'))) for level in its):
        return []
    return _ask(at, [f'{level}-repair' for level in its], who, model, client, pause)


# --- the score ----------------------------------------------------------------------------------------------------

def _float(x: Fraction | None) -> float | None:
    return None if x is None else float(x)


def _table(g: list[bool | None], q: list[bool | None]) -> dict[str, int]:
    n = Counter(zip(g, q, strict=True))
    return dict(both=n[True, True], only_gemma=n[True, False], only_qwen=n[False, True], neither=n[False, False])


def _agreement(g, q) -> dict:
    t = _table(g, q)
    return dict(**t, kappa=_float(kappa_of(t)))


def _reading_shown(c: dict, first: list, again: list, with_given: bool) -> dict:
    """The answered and repeated counts and shares; what was answered only for a level that is measured (D-140 item 6)."""
    out = {**{k: v for k, v in c.items() if k != 'given'}, 'answered_share': _float(_share(c['answered'], c['claims'])),
           'twice_share': _float(_share(c['twice'], c['repeated'])), 'same_share': _float(_share(c['same'], c['twice']))}
    if with_given:
        pairs = [(first[k], a) for k, a in again if first[k] is not None and a is not None]
        out |= dict(given=c['given'], same_sentences_both_times=sum(named(x) == named(y) for x, y in pairs))
    return out


def _distances(far: list[int]) -> dict[str, int]:
    """How many sentences stand how far from the claim, and on which side."""
    return {**{str(d): sum(abs(x) == d for x in far) for d in (1, 2, 3)}, '4 to 10': sum(4 <= abs(x) <= 10 for x in far),
            'more than 10': sum(abs(x) > 10 for x in far), 'before': sum(x < 0 for x in far), 'after': sum(x > 0 for x in far)}


def figures(rows: list[dict], said: dict[str, list], keep: list[bool], draws: int) -> dict:
    """Every figure of one scope of one level. Counts and shares; no text and no document."""
    code = {None: -1, False: 0, True: 1}
    yes = {who: [None if a is None else given(a) for a in its] for who, its in said.items()}
    sample = d132.Sample([r['doc'] for r in rows], [r['source'] for r in rows],
                         {'x': tuple(np.array([code[x] for x in yes[who]], dtype=int) for who in MODELS)})
    k = d135._kappa(sample, 'x', sample.weights(draws, SEED['bootstrap']), np.array(keep, dtype=bool))
    use = [i for i, x in enumerate(keep) if x]
    g, q = ([yes[who][i] for i in use] for who in MODELS)
    t = _table(g, q)
    both = [i for i in use if all(yes[who][i] for who in MODELS)]
    shared = {i: set(named(said['gemma'][i])) & set(named(said['qwen'][i])) for i in both}
    common, beside = sum(bool(x) for x in shared.values()), sum(bool(x - {rows[i]['at'] + 1}) for i, x in shared.items())
    out = dict(claims=len(use), documents=len({rows[i]['doc'] for i in use}), answered_by_both=sum(t.values()), table=t,
               kappa=_float(kappa_of(t)), low=k['low'], ci95=k['ci95'], common=common, common_share=_float(_share(common, len(both))),
               common_besides_the_claim=beside, common_besides_the_claim_share=_float(_share(beside, len(both))), given={}, place={}, distance={})
    for who in MODELS:
        its = [(rows[i], said[who][i]) for i in use if said[who][i] is not None]
        some = [(r, named(a)) for r, a in its if given(a)]
        here, far = [r['at'] + 1 in n for r, n in some], [n - r['at'] - 1 for r, ns in some for n in ns if n != r['at'] + 1]
        out['given'][who] = dict(answered=len(its), given=len(some), share=_float(_share(len(some), len(its))))
        out['place'][who] = dict(here=sum(here), here_only=sum(len(n) == 1 and h for (_, n), h in zip(some, here)), nearby_only=len(some) - sum(here))
        out['distance'][who] = _distances(far)
    out['here_where_both_say_given'] = _agreement(*([rows[i]['at'] + 1 in named(said[who][i]) for i in both] for who in MODELS))
    out['by_kind'] = {kind: _agreement(*([None if said[who][i] is None else bool(said[who][i][kind]) for i in use] for who in MODELS))
                      for kind in KIND_NAMES}
    return out


def removal_result(at: At, level: str, who: str, rows: list[dict], first: list, draws: int) -> dict:
    """The second pass of one reader at one level. Tested: both conditions answered. The last figures stand beside and decide nothing."""
    path, (asked, n) = at.out / f'removal-rows-{level}-{who}.jsonl', removal_rows(rows, first, who, level)
    if not path.is_file():
        raise _refuse(f'run remove for {who} first')
    if path.read_bytes() != d132.row_bytes(asked):
        raise _refuse(f'{path.name} does not fit the answers on the {level}')
    answers, pairs = load_answers(at, f'removal-{level}', who, asked)[0], []
    for k in range(0, len(asked), 2):
        a, b = answers[k:k + 2]
        if a is not None and b is not None:
            row, said = rows[asked[k]['place']], first[asked[k]['place']]
            pairs.append((row, not given(a), not given(b), row['at'] + 1 in named(said)))

    def count(its):
        return dict(tested=len(its), named=sum(x[1] for x in its), control=sum(x[2] for x in its))
    c = count(pairs)
    out = dict(**n, unanswered=n['planned'] - len(pairs), **c, named_share=_float(_share(c['named'], c['tested'])),
               control_share=_float(_share(c['control'], c['tested'])), documents=len({x[0]['doc'] for x in pairs}),
               claims_that_did_not_name_themselves=count([x for x in pairs if not x[3]]),
               distance={what: _distances([k - rows[r['place']]['at'] - 1 for r in asked if r['condition'] == what for k in r['removed']])
                         for what in ('named', 'control')})
    if pairs:
        s = d132.Sample([x[0]['doc'] for x in pairs], [x[0]['source'] for x in pairs],
                        {'x': (np.zeros(len(pairs), dtype=int),) * 2})
        w, per = s.weights(draws, SEED['bootstrap']), np.zeros((len(s.doc_names), 3))
        np.add.at(per, s.doc, np.array([(1, x[1], x[2]) for x in pairs], dtype=float))
        total, mine, control = (w @ per).T
        out |= dict(named_ci95=d132._ci(mine / total), control_ci95=d132._ci(control / total), difference_ci95=d132._ci((mine - control) / total))
    return out


def score(at: At = PRODUCTION, *, draws: int = d132.DRAWS) -> dict:
    """The validity first: if a repair is due, only the answered and repeated shares are stored and nothing about agreement. Then
    the second pass must be there at each level for each reader with a valid reading, so that no agreement is seen before it. Then
    the figures and the one rule, once."""
    verify_freeze(at)
    for who in MODELS:
        _check_journals(at, who)
    repaired, rows = _repaired(at), {level: d132.load_rows(at.out / f'{level}.jsonl') for level in LEVELS}
    checked = {who: check_right(load_answers(at, 'check', who, check_rows())[0]) for who in MODELS}
    said = {level: {who: _level_answers(at, level, who, rows[level], repaired) for who in MODELS} for level in LEVELS}
    facts = {'levels': {level: {'readings': {who: reading_counts(*x) for who, x in its.items()}} for level, its in said.items()}}
    bad = invalid(facts['levels'])
    head = dict(row='MV-130', decided_by='D-163', basis='Two local language models; no expert or operator judgment.', models=MODELS, repaired=repaired)

    def shown(level, with_given):
        return {who: _reading_shown(facts['levels'][level]['readings'][who], *said[level][who], with_given) for who in MODELS}
    if bad and not repaired:
        result = dict(head, readings={level: shown(level, False) for level in LEVELS}, repair=list(bad), decision=decide(facts))
        d132.put(at.out / 'needs-repair.json', d132._json_bytes(result))
        return json.loads(json.dumps(result))
    removal = {level: {who: None if f'{level}-{who}' in bad else removal_result(at, level, who, rows[level], said[level][who][0], draws)
                       for who in MODELS} for level in LEVELS}
    facts |= dict(check=checked, removal=removal)
    result = dict(head, check=checked, levels={}, removal=removal)
    for level in LEVELS:
        measured = not any(f'{level}-{who}' in bad for who in MODELS)
        result['levels'][level] = dict(readings=shown(level, measured))
        if not measured:
            continue
        first, its = {who: said[level][who][0] for who in MODELS}, rows[level]
        scopes = {'all': [True] * len(its), **{s: [r['source'] == s for r in its] for s in PUBLIC}}
        if level == 'paragraph':
            scopes['claim_not_alone'] = [len(_flat(r)) > 1 for r in its]
        shown_figures = result['levels'][level]['figures'] = {s: figures(its, first, keep, draws) for s, keep in scopes.items()}
        facts['levels'][level] |= {k: shown_figures['all'][k] for k in ('table', 'low', 'common', 'common_besides_the_claim')}
    if not bad:
        result['given_on_section_and_paragraph'] = {who: dict(zip(('both', 'only_section', 'only_paragraph', 'neither'), _table(*(
            [None if a is None else given(a) for a in said[level][who][0]] for level in LEVELS)).values())) for who in MODELS}
    result['decision'] = decide(facts, repaired)
    d132.put(at.out / 'results.json', d132._json_bytes(result))
    return json.loads(json.dumps(result))


# --- Step 1: what the design can detect, and the freeze -----------------------------------------------------------

def design(rows: list[dict], room: dict) -> dict:
    """Invented answers on the real spread of claims over documents: how often kappa and its lower end both reach their bars. Both
    readers say "given" on ``given`` of the claims; with the chance ``kappa``, drawn for each document around its mean, they
    share one answer, and otherwise they answer independently. Beside it, the same for item 5, and how many claims item 5 can
    test at each level: of those with ``room`` for a control, the part that is called given."""
    sample = d132.Sample([r['doc'] for r in rows], [r['source'] for r in rows], {'x': (np.zeros(len(rows), dtype=int),) * 2})
    rng, w, n = np.random.default_rng(SEED['design']), sample.weights(DESIGN['draws'], SEED['design']), len(rows)
    agreement, sd = {}, 0.10
    for share in (0.3, 0.5, 0.8, 0.9):
        for mean in (0.60, 0.65, 0.70, 0.75, 0.80):
            good, size = 0, mean * (1 - mean) / sd ** 2 - 1
            for _ in range(DESIGN['repeats']):
                same = rng.random(n) < rng.beta(mean * size, (1 - mean) * size, len(sample.doc_names))[sample.doc]
                a, b = (rng.random((2, n)) < share).astype(int)
                sample.roles['x'] = (a, np.where(same, a, b))
                per_doc = sample.confusion('x')
                low = np.percentile(d132.kappas((w @ per_doc.reshape(-1, 81)).reshape(-1, 9, 9))[0], 2.5)
                good += bool(d132.kappas(per_doc.sum(0))[0] >= 0.6 and low >= 0.5)
            agreement.setdefault(f'given {share:.1f}', {})[f'true kappa {mean:.2f}'] = good / DESIGN['repeats']
    removal = {}
    for tested in (30, 45, 70, 120, 240):
        for mine, control in ((0.50, 0.10), (0.60, 0.10), (0.65, 0.10), (0.70, 0.10), (0.65, 0.30), (0.70, 0.30)):
            a, b = rng.binomial(tested, mine, 20000), rng.binomial(tested, control, 20000)
            removal.setdefault(f'{tested} tested', {})[f'true {mine:.2f} against {control:.2f}'] = round(float(np.mean(
                (10 * a >= 6 * tested) & (10 * (a - b) >= 3 * tested))), 3)
    return dict(note='Simulated on invented answers. Agreement: the share of runs in which kappa and its lower end both reach their bars; '
                     'the true agreement of a document varies with a standard deviation of 0.10, which is a guess. Removal: the share of '
                     'runs in which one reader meets item 5; claims counted as independent. Tested: expected claims if every claim called given '
                     'names this many sentences besides itself and is answered, whatever the length of its text.', claims=n, documents=len(sample.doc_names),
                **DESIGN, agreement=agreement, removal=removal,
                tested={level: {f'given {g}': {f'{k} named': math.floor(Fraction(g) * n) for k, n in its.items()} for g in ('0.3', '0.5', '0.8')}
                        for level, its in room.items()})


def code_hashes() -> dict[str, str]:
    """Everything MV-127 and MV-128 pin, the file that reads the gateway's key, and this file."""
    files = [REPO / 'experiments' / f'{n}.py' for n in ('zone_reader_local', 'd163_claim_grounds')]
    return {**d135.code_hashes(), **{str(p.relative_to(REPO)): d132._sha(p.read_bytes()) for p in files}}


def wording_hashes() -> dict[str, str]:
    view = {'source': INVENTED, 'paragraphs': [['Alpha stands here.', 'Beta stands here.'], ['Gamma stands here.']], 'at': 1}
    return {'prompt': d132._sha(build_prompt(view).encode()), 'check passages': d132._sha(d132._json_bytes(CHECK))}


def _files(at: At) -> tuple[dict[str, bytes], dict, dict]:
    """(the private files, the population, the isolation). Nothing is written here."""
    every = agreed_claims(at)
    claims = draw_claims(every)
    isolation = d132.check_isolation(at.output / 'moves', {c['doc'] for c in every})
    rows = {level: [level_row(c, level) for c in claims] for level in LEVELS}
    invented = d132.text_key('\n'.join([build_prompt(dict(check_rows()[0], paragraphs=[['x']], at=0)), *(s for x in CHECK for s in _flat(x))]))
    shown = {d132.text_key(s) for c in claims for p in c['paragraphs'] for s in p}
    if any(len(s.split()) >= 4 and f' {s} ' in f' {invented} ' for s in shown):
        raise _refuse('a sentence of a document stands in the prompt or in a check passage')
    have, kept = (Counter(c['doc'] for c in x) for x in (every, claims))

    def by(source):
        its = [c for c in claims if c['source'] == source]
        return dict(claims=len(its), documents=len({c['doc'] for c in its}))
    sizes = {level: [len(_flat(r)) for r in its] for level, its in rows.items()}
    population = dict(
        public_claims_both_readers_agree_on=len(every), documents=len(have), documents_over_the_cap=sum(n > PER_DOC for n in have.values()),
        claims=len(claims), by_source={s: by(s) for s in PUBLIC}, fewest_and_most_claims_a_document=[min(kept.values()), max(kept.values())],
        section_cut_to_the_budget=sum(r['cut'] for r in rows['section']), paragraph_holds_the_claim_alone=sum(n == 1 for n in sizes['paragraph']),
        claims_with_room_for_a_control={level: {str(k): sum(n > 2 * k for n in x) for k in (1, 2, 3)} for level, x in sizes.items()},
        paragraph_is_the_whole_section=sum(a == b for a, b in zip(*sizes.values())),
        sentences_shown_median_and_most={level: [float(np.median(x)), max(x)] for level, x in sizes.items()},
        prompt_bytes_median_and_most={level: [float(np.median(x)), max(x)] for level, x in (
            (level, [len(build_prompt(r).encode('utf-8')) for r in its]) for level, its in rows.items())})
    return {'check.jsonl': d132.row_bytes(check_rows()), **{f'{level}.jsonl': d132.row_bytes(its) for level, its in rows.items()},
            'wording.json': d132._json_bytes(dict(intro=INTRO, kinds=KINDS, rules=RULES, reply=REPLY))}, population, isolation


def _frozen(files: dict[str, bytes], population: dict) -> dict:
    """What ``verify-freeze`` computes again."""
    jobs = {s: build_jobs(s, [json.loads(x) for x in files[f'{s}.jsonl'].decode('utf-8').splitlines()]) for s in ('check', *LEVELS)}
    return {'bars': BARS, 'seeds': SEED, 'bootstrap_draws': d132.DRAWS, 'readers': MODELS, 'claims_a_document': PER_DOC,
            'decoding': dict(temperature=0, max_tokens=d132.MAX_TOKENS, attempts=d132.ATTEMPTS, claims_a_request=1,
                             most_prompt_bytes=d132.MAX_PROMPT_BYTES), 'population': population,
            'requests_a_reader': {**{s: len(its) for s, its in jobs.items()}, **{
                f'removal_{level}_at_most': 2 * population['claims_with_room_for_a_control'][level]['1'] for level in LEVELS}},
            'jobs_sha256': {s: d132._sha(d132._json_bytes(its)) for s, its in jobs.items()},
            'sha256': {name: d132._sha(data) for name, data in files.items()}, 'inputs_sha256': INPUTS,
            'wording_sha256': wording_hashes(), 'code_sha256': code_hashes()}


def freeze(at: At = PRODUCTION) -> dict:
    """Write the private files once and the tracked record. No request, no answer, no text in the record."""
    if (at.out / 'run').exists():
        raise _refuse('a run exists; the freeze comes before it')
    files, population, isolation = _files(at)
    for name, data in files.items():
        d132.put(at.out / name, data)
    frozen = _frozen(files, population)
    n = frozen['requests_a_reader']
    asked = dict(read=sum(n.values()), repair=sum(n.values()) - n['check'])
    minutes = {f'{what}_{who}': math.ceil(k * SECONDS[who] / 60) for what, k in asked.items() for who in MODELS}
    obj = {
        'status': 'frozen', 'freeze': FREEZE, 'row': 'MV-130', 'decision': 'D-163', 'amendment': 1, 'gate': 'd163_claim_grounds',
        'provisional': True, 'not_a_gate_pass': True,
        'basis': 'LLM-built wording, check passages and rules; no expert or operator judgment.', 'requests_sent': 0, 'gpu_used': False,
        'cloud_spend_usd': 0.0, 'step2_run': False,
        'step2_precondition': 'An independent D-034 review of this freeze is recorded as passed and this record stands on origin/main; the '
                              'code checks the last. The readings come after those of MV-134 and MV-136, which the planner sees to.',
        'outcomes': OUTCOMES, 'attempts': 'One wording, one reading, one score. One repair, for all invalid readings at once.',
        'counted_on': {
            'answered': 'Each reader and level apart: all claims.',
            'twice, same': 'Each reader and level apart: the claims of the tenth read twice, answered both times; of these, given both times or '
                           'not given both times.',
            'kappa, low': 'Each level: the claims both readers answered; given against not given. The lower end is the 2.5 % point over whole '
                          'documents drawn again inside papers and inside books; none if one draw has no kappa.',
            'given': 'Each reader and level: the claims this reader answered.',
            'check': 'Each reader: all invented passages, read once, for both levels. Right: none under all kinds where nothing is stated; '
                     'otherwise at least one sentence that states grounds, under any kind.',
            'tested': 'Each reader and level: the claims it called given there while naming another sentence than the claim, with enough others '
                      'at that level for a control, and answered without the named and without the control sentences.',
            'changed, more_than_control': 'Of the tested claims: not given without the named sentences; that share less the share not given in the control.',
            'common': 'Each level: the claims both readers call given; at least one same sentence named, under any kind, the claim itself included. '
                      'If the share without the claim is under the same bar, the location is here and not nearby (Amendment 1).'},
        'reported_beside': 'They decide nothing: kappa for each kind; the claim itself named or only others; the share given; how far the named '
                           'sentences stand; papers and books apart; the paragraph level without the claims that stand alone; the same '
                           'sentences named at both readings; section against paragraph; the removal for claims that did not name themselves; how '
                           'far the removed and the control sentences stood.',
        'isolation': isolation, 'design': design([json.loads(x) for x in files['section.jsonl'].decode('utf-8').splitlines()],
                                                 population['claims_with_room_for_a_control']),
        'seconds_a_request': SECONDS, 'requests_at_most': asked, 'estimated_minutes': minutes, 'step2_commands': step2_commands(minutes), **frozen}
    data = d132._json_bytes(obj)
    at.record.parent.mkdir(parents=True, exist_ok=True)
    at.record.write_bytes(data)
    return dict(record_sha256=d132._sha(data), **{k: obj[k] for k in ('sha256', 'population', 'requests_a_reader', 'estimated_minutes', 'isolation')})


def verify_freeze(at: At = PRODUCTION) -> dict:
    """Hashes first, then the claims, the rows, the jobs, the rules, the wording and the isolation again; refuse on any difference."""
    held = d132._load(at.record)
    for name, want in held['sha256'].items():
        if not (at.out / name).is_file() or d132._sha((at.out / name).read_bytes()) != want:
            raise _refuse(f'{name} is missing or differs from the record')
    files, population, isolation = _files(at)
    now = json.loads(json.dumps(_frozen(files, population)))
    changed = [k for k in now if now[k] != held.get(k)]
    if changed:
        raise _refuse(f'{changed} differ from the record')
    return dict(ok=True, record_sha256=d132._sha(at.record.read_bytes()), files=len(files), inputs=len(INPUTS), code_files=len(now['code_sha256']),
                claims=population['claims'], isolation=isolation)


# --- the commands -------------------------------------------------------------------------------------------------

# The unload command of AGENTS.md (D-089), word for word.
_UNLOAD = r"""/work/gpuqueue/bin/gq run -c llm=<model id> -e 1m -n "<row/lane> unload" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ <model id>"""


def step2_commands(minutes: dict | None = None) -> dict[str, str]:
    """Every command of Step 2 in its order. Each reader holds one lease on its own card, for its reading and its second pass; the
    two run side by side. The repair commands run only if the score names that reader."""
    minutes = minutes or {f'{what}_{who}': 60 for what in ('read', 'repair') for who in MODELS}
    gq, run = '/work/gpuqueue/bin/gq run', '/work/embed-write/.venv/bin/python -m experiments.d163_claim_grounds'

    def env(n):
        return f'PYTHONPATH=. OPENBLAS_NUM_THREADS={n} OMP_NUM_THREADS={n} MKL_NUM_THREADS={n}'

    def ask(what, who):  # the measured seconds, 30 % more, and ten minutes for the load
        tail = f'--reader {who} --model "$GQ_MODEL"'
        return (f'{gq} -c llm={MODELS[who]} -e {math.ceil(minutes[f"{what}_{who}"] * 1.3) + 10}m -n "embed-write MV-130 {what} {who}" -- '
                f"bash -c 'export {env(1)}; {run} {what} {tail} && {run} remove {tail}'")

    def cpu(what, t):
        return f'{gq} -c cpu:1 -e {t}m -n "embed-write MV-130 {what}" -- env {env(1)} {run} {what}'
    return {'ready': f'git fetch -q origin main && PYTHONPATH=. {run} ready', 'verify': cpu('verify-freeze', 2),
            **{f'read_{who}': ask('read', who) for who in MODELS}, 'score': cpu('score', 4),
            **{f'repair_{who}': ask('repair', who) for who in MODELS}, 'score_after_repair': cpu('score', 4),
            **{f'unload_{who}': _UNLOAD.replace('<row/lane>', f'embed-write MV-130 {who}').replace('<model id>', model) for who, model in MODELS.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='command', required=True)
    for name in ('freeze', 'verify-freeze', 'ready', 'read', 'remove', 'repair', 'score'):
        p = sub.add_parser(name)
        for field, default in PRODUCTION._asdict().items():
            p.add_argument(f'--{field}', type=Path, default=default)
        if name in ('read', 'remove', 'repair'):
            p.add_argument('--reader', choices=list(MODELS), required=True)
            p.add_argument('--model', required=True)
    a = ap.parse_args(argv)
    at = At(*(getattr(a, f) for f in At._fields))
    if a.command in ('read', 'remove', 'repair'):
        got = {'read': read, 'remove': remove, 'repair': repair}[a.command](at, a.reader, a.model)
    else:
        got = {'freeze': freeze, 'verify-freeze': verify_freeze, 'ready': gate, 'score': score}[a.command](at)
    print(json.dumps(got, indent=2, ensure_ascii=False))
    return 0 if a.command != 'ready' or got['record_on_main'] else 1


if __name__ == '__main__':
    sys.exit(main())
