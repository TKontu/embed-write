"""Contrast pairs for the epistemic dimensions: model-written, one proposition at both poles.

Callers: ``python -m experiments.epistemic_pairs write --writer deepseek|minimax --raw DIR`` (D-019
cloud trial; only synthetic topics leave the machine), ``prompts`` (the same instructions for a Claude
subagent), ``check`` (drop reasons of raw files), then ``assemble`` over the raw files.

Three sets are kept. ``r312`` (EP-01; files directly in the data folder) and ``r313`` (EP-09) are
finished; their writers' instructions are in git history. ``ep15`` (EP-15) is written by this code: new
pairs for the four dimensions in ``SEEDS``; prescriptive and hedged are the r313 pairs, unchanged. Each
writer writes independent generations ("seeds") on separate topics and never sees corpus text, the marker
lexicon or any earlier pair. Instead, every topic comes with its own place for the difference, so that a
generation does not settle on one template; ``template_share`` reports how far it did all the same. A
topic whose pair the mechanical filter drops is offered again, without saying why it was dropped. The
filter is mechanical; nobody has checked the pairs by hand.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from functools import lru_cache
import json
from pathlib import Path
import re

import numpy as np

from experiments import epistemic_markers as em
from experiments.epistemic_markers import DIMENSIONS

DATA = Path(__file__).resolve().parent / 'data' / 'epistemic_contrast'
SETS = {'r312': DATA, 'r313': DATA / 'r313', 'ep15': DATA / 'ep15', 'ep17': DATA / 'ep17'}
WRITERS = ('deepseek', 'minimax', 'claude')
WRITERS_17 = (*WRITERS, 'claude_b')  # claude_b: a further independent Claude subagent that replaces a writer whose pairs fail (EP-17)
FRAME, STANCE, INFERRED, GENERAL, PRESCRIPTIVE, HEDGED = em.AXES
SEEDS = {FRAME: (1, 2), STANCE: (1, 2), INFERRED: (1, 2, 3), GENERAL: (1, 2)}  # set ep15
SEEDS_17 = {d: (1, 2) for d in em.AXES}
MIN_RATIO = 0.5  # shorter / longer text, in words (iteration 1; plain text; a statement and its frame)
MIN_RATIO_R313, MIN_RATIO_STANCE = 0.7, 0.8
SAME_STATEMENT, SAME_PROPOSITION = 0.85, 0.4  # share of the shorter text's words kept in order in the other
# topics per call: MiniMax-M3 reasons inside the fixed reply budget, so larger batches come back empty
BATCH = {'deepseek': 6, 'minimax': 1}
ENOUGH = 63  # valid pairs; a few more may fall to the corpus overlap check, and 60 are needed
PASSES = 8  # times a topic without a valid pair is offered
TRIES = {'deepseek': 2, 'minimax': 3}  # calls per offer until a reply can be read

# One definition per dimension, the same text for every writer (EP-17). No example sentence, so no cue is planted.
INSTRUCTIONS = {
    FRAME: (
        '"plain" - THE STATEMENT: one plain statement.\n'
        '"high" - FRAMED: the same statement, word for word, with a phrase added that makes it somebody else\'s: it names a '
        'described person, group, document or body as the one who makes this statement, so that the reader takes it as theirs '
        'and not the writer\'s. A phrase that only says who ordered, planned, measured or kept something does not do this.\n'
        '"low" - NEUTRAL PHRASE: the same statement, word for word, with a phrase added at the same place that has the '
        'same number of words and names no source, no person and no document: a harmless circumstance such as a place, a '
        'setting or a means.\n'
        'The phrase of the high version contains no verb of saying, writing, reporting or claiming and not the words '
        '"according to"; it does not say how sure anything is. The word I, we, our, us or my occurs nowhere.'),
    STANCE: (
        'Both versions put forward the same position, worded the same, with the same verb of holding a view and the same '
        'commitment. The position is a judgement that people can dispute (something is too slow, unfair, worth its price, the '
        'better choice), never a finding, a measurement or a rule. Both name who holds it, in the third person and at the same length.\n'
        '"high" - ANOTHER\'S STANCE: the holder is some other described person, group or document.\n'
        '"low" - THE WRITER\'S OWN STANCE: the holder is the very text being read or its author, named in the third '
        'person (the present study, this chapter, the author of these pages and the like).\n'
        'The word I, we, our, us or my occurs nowhere.'),
    INFERRED: (
        'The pair is about HOW A CLAIM IS KNOWN. Both versions make the same claim in the same words, and both name the '
        'evidence it rests on, at the same length.\n'
        '"high" - WORKED OUT: the evidence named is indirect: a trace left behind, a side effect, a calculation from other '
        'quantities, a comparison, what remains when the rest is ruled out. Nobody saw the thing itself.\n'
        '"low" - SEEN DIRECTLY: the evidence named is direct: somebody or something saw, filmed, weighed, timed, counted or '
        'wrote down the very thing claimed while it was there.\n'
        'The evidence differs; the claim is equally certain in both, with no word of doubt, likelihood or emphasis. Neither '
        'version says why the claim holds. No form of infer, deduce, conclude, observe, indicate, suggest or imply occurs.'),
    GENERAL: (
        '"high" - GENERAL: the statement is about a kind of thing, or about what holds of such things as a rule. The grammar '
        'alone shows it: no generally, usually, typically, normally, commonly, often, always or similar word.\n'
        '"low" - PARTICULAR: the same statement about one definite single thing or occasion that the reader is taken to know, '
        'in the singular where the high version has a plural, marked by the, this, that or its and by what sets it apart from its '
        'kind, never by a or an. Putting the in front of a plural is not enough. No proper name, number, date or clock time in '
        'either version.\n'
        'The verb has the same tense and the same aspect in both versions, and all other words stay.'),
    PRESCRIPTIVE: (
        'Both versions contain the same modal of obligation, the one given in the brackets, and no other modal verb.\n'
        '"high" - INSTRUCTION: with this modal the sentence tells somebody to do something; it is to be acted on.\n'
        '"low" - NO INSTRUCTION: the same modal, the same subject matter and as many of the same words as possible, but nobody '
        'is told to do anything. The brackets say which kind. A necessity: how things cannot but be, by nature, by logic '
        'or by construction; the subject is then a thing or a quantity that behaves so whether or not anybody acts, and nothing '
        'in the sentence can be obeyed or disobeyed. A judgement of the past: the modal with have and a participle, about what was not done then, '
        'too late to act on; the sentence then has no other verb with a tense, in either version.\n'
        'Neither version gives a reason why or adds a second statement, and neither is in the imperative.'),
    HEDGED: (
        '"low" - PLAIN: one plain statement. No reservation, and no word that stresses certainty, proof or extent.\n'
        '"high" - WITH RESERVATION: the same statement, word for word, with a phrase or clause added that holds back: the '
        'writer stops short of vouching for it fully, or leaves it open.\n'
        'Nothing else changes. The reservation is worded in a phrase of your own: no single adverb, no modal verb, no seem or '
        'appear. It names no person, no source, no evidence and no reason, it does not narrow the statement to some cases, and '
        'it does not add a second statement about something else.'),
}
PLACES = {
    FRAME: ('phrase before the statement', 'phrase in the middle of the statement', 'phrase after the statement'),
    STANCE: ('holder as the subject', 'holder after the position', 'holder in the middle of the position',
             'holder before the position, in a phrase without a verb'),
    INFERRED: ('evidence before the claim', 'evidence after the claim', 'evidence as the subject of the sentence',
               'evidence in a short separate sentence after the claim'),
    GENERAL: ('the subject', 'the subject and the object', 'the subject and an expression of place',
              'the occasion'),
    PRESCRIPTIVE: ('modal: must; low version: a necessity', 'modal: should; low version: a judgement of the past',
                   'modal: have to or has to; low version: a necessity', 'modal: ought to; low version: a judgement of the past',
                   'modal: need to or needs to; low version: a necessity', 'modal: should; low version: a judgement of the past'),
    HEDGED: ('reservation before the statement', 'reservation in the middle of the statement',
             'reservation after the statement'),
}
KEEP = ('the event or state, tense, aspect, grammatical person, detail, and whatever the definition does not name: how sure it '
        'sounds, whose statement it is, what it rests on, kind of thing or single case, what is or what should be')
PARTS = {FRAME: ('plain', 'high', 'low'), HEDGED: ('low', 'high')}  # the order in which a pair is written


@lru_cache(maxsize=1)
def _topic_file() -> dict:
    return json.loads((SETS['ep15'] / 'seed_topics.json').read_text(encoding='utf-8'))['topics']


def topics(writer: str, seed: int) -> list[str]:
    """The writer's 72 topics of one generation, subjects interleaved so that a batch mixes them.

    The replacement writer gets generation 3 of two writers, topics no ep17 pair of another writer uses."""
    if writer == 'claude_b':
        writer, seed = ('claude', 'deepseek')[seed - 1], 3
    return [t for group in zip(*_topic_file()[writer][str(seed)].values()) for t in group]


def parts(dimension: str) -> tuple[str, ...]:
    return PARTS.get(dimension, ('high', 'low'))


def task(dimension: str, topic: str, number: int) -> str:
    """One topic with its own instruction; ``number`` turns the place and the tense, shifted after each round of subjects."""
    places, number = PLACES[dimension], number + number // 6
    told = [places[number % len(places)]]
    if dimension != PRESCRIPTIVE:
        told.append(f'{"past" if number // len(places) % 2 else "present"} tense')
    return f'{topic} ({"; ".join(told)})'


def build_prompt(dimension: str, tasks: list[str]) -> str:
    """The whole instruction for one batch. Nothing the writer wrote before is in it."""
    reply = ', '.join(['{"topic": <number>', *(f'"{k}": "..."' for k in parts(dimension))]) + '}'
    listed = '\n'.join(f'{i}. {t}' for i, t in enumerate(tasks, 1))
    return ('Write contrast pairs in English: versions of one short passage that differ in one respect only.\n\n'
            f'{INSTRUCTIONS[dimension]}\n\nEverything else stays the same: {KEEP}.\n\n'
            'One pair per topic. Invent plausible content; quote no real text. The topic only names a subject; in brackets is what '
            'else to keep to. Register: engineering reports, research papers, manuals, academic books; no storytelling. Each '
            'version is one sentence of 15 to 30 words, unless the brackets ask for a separate one. Word the difference in a new '
            'way in every pair: no stock phrase, no repeated pattern. No name of a real person, firm or body.\n\n'
            f'Topics:\n{listed}\n\nDraft quickly and reply with a JSON array only, one object per topic: {reply}')


def one_prompt(dimension: str, told: str, written: dict | None = None) -> str:
    """One topic for a writer that uses up its reply budget on reasoning: one version per call, the finished ones
    shown. The definition is the same text as in ``build_prompt``."""
    written = written or {}
    part = parts(dimension)[len(written)]
    shown = ''.join(f'"{k}" version: {v}\n' for k, v in written.items())
    last = (f'\nFinished:\n{shown}\nWrite the "{part}" version: change only what the definition says, same tense, same other '
            'words.' if written else f'\nWrite only the "{part}" version now: one plain sentence of 15 to 25 words for a technical '
            'report, invented.')
    return f'{INSTRUCTIONS[dimension]}\n\nTopic: {told}\n{last} Answer at once with the sentence only.'


def parse_reply(reply: str, batch: list[str], dimension: str, writer: str, seed: int) -> list[dict]:
    start, end = reply.find('['), reply.rfind(']')
    try:
        items = json.loads(reply[start:end + 1]) if start >= 0 else []
    except ValueError:
        return []
    return [{'set': 'ep17', 'dimension': dimension, 'pole_high': it['high'].strip(), 'pole_low': it['low'].strip(),
             **({'plain': it['plain'].strip()} if dimension == FRAME else {}),
             'writer': writer, 'seed': seed, 'seed_topic': batch[it['topic'] - 1]}
            for it in (items if isinstance(items, list) else [])
            if isinstance(it, dict) and type(it.get('topic')) is int and 1 <= it['topic'] <= len(batch)
            and all(isinstance(it.get(k), str) for k in parts(dimension))]


_STOP = set('a an the of in on to and or is are was were be been by that this these those it its for '
            'with as from at has have had not no than which when where their they s t'.split())


def template_share(rows: list[dict], words: int = 3) -> dict:
    """How far one writer's generation tells its poles apart by the same few words.

    ``cues``: the (pole, word) that occur in one pole only in most pairs, chosen one after the other, each
    for the pairs not yet covered; ``share``: pairs that have at least one of them; ``largest``: pairs that
    have the first. ``frames``: share of pairs whose differing words in either pole, function words
    included, equal those of another pair."""
    each, whole = [], []
    for r in rows:
        high, low = (set(_norm(r[k]).split()) for k in ('pole_high', 'pole_low'))
        each.append({('high', w) for w in high - low - _STOP} | {('low', w) for w in low - high - _STOP})
        whole.append((frozenset(high - low), frozenset(low - high)))
    left, cues, covered = list(each), [], []
    for _ in range(words):
        count = collections.Counter(c for e in left for c in e)
        if not count:
            break
        best = max(sorted(count), key=count.get)
        cues.append(' '.join(best))
        left = [e for e in left if best not in e]
        covered.append(1 - len(left) / len(rows))
    seen = collections.Counter(d for pair in whole for d in set(pair) if d)
    same = sum(any(d and seen[d] > 1 for d in pair) for pair in whole)
    return {'cues': cues, 'largest': covered[0] if covered else 0.0, 'share': covered[-1] if covered else 0.0,
            'frames': same / len(rows)}


def _norm(text: str) -> str:
    return ' '.join(re.findall(r'\w+', text.lower()))


def _runs(text: str) -> set[tuple[str, ...]]:
    words = _norm(text).split()
    return {tuple(words[i:i + 6]) for i in range(len(words) - 5)}


def shared_runs(rows, texts) -> set[tuple[str, ...]]:
    """Six-word runs of the pairs that also occur in ``texts`` (the private frame, streamed)."""
    ours = set().union(*(_runs(r[k]) for r in rows for k in ('pole_high', 'pole_low')))
    return {run for t in texts for run in _runs(t) & ours}


def leaks(a: str, b: str, dimension: str, version: int = 2) -> list[str]:
    """Other dimensions whose marker score differs between the two texts.

    In version 3 the frame and the stance dimension are not held against each other: another's stance is
    a frame as well. Their overlap is measured in the leakage matrix instead."""
    x, y = em.score(a, version), em.score(b, version)
    own = {FRAME, STANCE} if dimension in (FRAME, STANCE) else {dimension}
    return [d for d in x if d not in own and x[d]['score'] != y[d]['score']]


_PERSON = (re.compile(r"\b(?:I|[Ww]e|[Oo]urs?|[Uu]s|[Mm]y|[Mm]ine|[Mm]e|[Oo]urselves|[Mm]yself)\b"),
           re.compile(r'\b(?:you|yours?|yourself)\b', re.I))


def _persons(text: str) -> tuple[bool, ...]:
    return tuple(bool(p.search(text)) for p in _PERSON)


_PAST = set('was were had did went came took gave fell broke began made became found left rose grew '
            'kept held led lost showed saw ran'.split())
_NOT_FINITE = set('is are was were be been being has have had the a an this these as by'.split())


def _tense_change(high: str, low: str) -> bool:
    """A common past form in one pole only, or a verb with -ed in one pole and without it in the other.

    Crude: other irregular verbs are missed, and -ed counts only where no auxiliary or article is
    among the two words before it."""
    a, b = high.split(), low.split()
    if bool(_PAST & set(a)) != bool(_PAST & set(b)):
        return True
    for x, y in ((a, b), (b, a)):
        for i, w in enumerate(x):
            if len(w) > 4 and w.endswith('ed') and w not in y and not _NOT_FINITE & set(x[max(0, i - 2):i]):
                if {w[:-2], w[:-1], w[:-2] + 's', w[:-1] + 's', w[:-2] + 'es'} & set(y):
                    return True
    return False


_IRREGULAR = {p: b for b, p in (w.split(':') for w in (
    'be:was be:were have:had do:did go:went come:came take:took give:gave fall:fell break:broke begin:began '
    'make:made become:became find:found leave:left rise:rose grow:grew keep:kept hold:held lead:led lose:lost '
    'show:showed see:saw run:ran tell:told say:said write:wrote think:thought know:knew get:got bring:brought '
    'build:built buy:bought catch:caught choose:chose creep:crept deal:dealt draw:drew drive:drove eat:ate '
    'feel:felt fight:fought fly:flew freeze:froze lie:lay lay:laid mean:meant meet:met pay:paid sell:sold '
    'send:sent shake:shook sing:sang sink:sank sit:sat sleep:slept speak:spoke spend:spent spin:spun stand:stood '
    'stick:stuck strike:struck swing:swung teach:taught throw:threw understand:understood wear:wore win:won '
    'bend:bent bind:bound sweep:swept seek:sought shrink:shrank spring:sprang tear:tore weave:wove '
    'withstand:withstood arise:arose bear:bore blow:blew hang:hung').split())}
_AUX = set('is are was were be been being has have had'.split())
_PRESENT_AUX, _PAST_AUX = {'is', 'are', 'has', 'have', 'does', 'do'}, {'was', 'were', 'had', 'did'}


def _present_forms(past: str) -> set[str]:
    """Present forms that belong to a past form: regular ones with every spelling rule, and irregular ones."""
    if past in _IRREGULAR:
        bases = {_IRREGULAR[past]}
    elif past.endswith('ied'):
        bases = {past[:-3] + 'y'}
    elif past.endswith('ed') and len(past) > 4:
        bases = {past[:-2], past[:-1]} | ({past[:-3]} if past[-3] == past[-4] else set())
    else:
        return set()
    return (bases | {b + 's' for b in bases} | {b + 'es' for b in bases} | {b[:-1] + 'ies' for b in bases
                                                                            if b.endswith('y')}) - {'be', 'bes'}


def _finite_pasts(words: list[str]) -> set[str]:
    """Past forms that can be the verb of a clause: no auxiliary in the two words before, no article right before."""
    return {w for i, w in enumerate(words) if _present_forms(w) and not _AUX & set(words[max(0, i - 2):i])
            and not {'a', 'an', 'the'} & set(words[max(0, i - 1):i])}


def tense_differs(high: str, low: str) -> bool:
    """The repaired check (EP-15): one verb in the past here and in the present there, or an auxiliary of one
    tense only in each pole. The r313 check missed verbs with a changed spelling (-ied, doubled
    consonant), verbs after an article and noun, and most irregular verbs."""
    a, b = _norm(high).split(), _norm(low).split()
    for x, y in ((a, b), (b, a)):
        if any(w not in y and _present_forms(w) & set(y) - set(x) for w in _finite_pasts(x)):
            return True
        if _PAST_AUX & set(x) and not _PRESENT_AUX & set(x) and _PRESENT_AUX & set(y) and not _PAST_AUX & set(y):
            return True
    return False


_CAUSAL = re.compile(r'\b(?:because|due to|owing to|caused by|causes?|as a result|results? (?:in|from)|leads? to|thereby|'
                     r'on account of|so that)\b', re.I)
_NUMBER = re.compile(r'\d|\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|'
                     r'sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|'
                     r'thousand|million)\b', re.I)


@lru_cache(maxsize=1)
def _common_words() -> frozenset[str]:
    """Words written in lower case somewhere in the finished pair sets: a sentence may start with them."""
    return frozenset(w for s in ('r312', 'r313') for d in DIMENSIONS for r in load_pairs(d, s)
                     for k in ('pole_high', 'pole_low') for w in re.findall(r'[^\W\d_]+', r[k]) if w.islower())


def name_or_number(text: str) -> bool:
    """A digit, a number word, a capital inside a sentence, or a first word never seen in lower case.

    Errs towards yes: an acronym or a rare first word counts as a name."""
    if _NUMBER.search(text):
        return True
    for sentence in re.split(r'(?<=[.!?:]) +', text):
        words = re.findall(r"[^\W\d_]+(?:['’-][^\W\d_]+)*", sentence)
        first = re.split(r"['’-]", words[0])[0].lower() if words else ''
        if any(w != 'I' and not w.startswith(("I'", 'I’')) and any(c.isupper() for c in w) for w in words[1:]) or (
                first and first not in _common_words()):
            return True
    return False


def same_words(text: str, other: str) -> float:
    """Share of the words of ``text`` that come back in the same order in ``other``."""
    a, b = _norm(text).split(), _norm(other).split()
    return sum(m.size for m in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()) / len(a)


def _fault(r: dict) -> str | None:
    """The first rule of the ep15 set that a pair breaks."""
    high, low, dim = r['pole_high'], r['pole_low'], r['dimension']
    words = [len(_norm(t).split()) for t in (high, low)]
    ratio = min(words) / max(words)
    if dim in (FRAME, STANCE) and _persons(high)[0]:
        return 'source_says_we'
    if dim == FRAME:
        if _persons(low)[0]:
            return 'first_person_without_frame'
        if words[0] <= words[1] or ratio < MIN_RATIO:
            return 'length_ratio'
        if same_words(low, high) < SAME_STATEMENT:
            return 'statement_changed'
        a, b = (set(_norm(t).split()) for t in (high, low))  # the frame may have a tense of its own
        if any((w in _PRESENT_AUX | _PAST_AUX) for w in b - a) or any(_present_forms(w) & (a - b) for w in b - a):
            return 'tense_change'
    else:
        if ratio < (MIN_RATIO_STANCE if dim == STANCE else MIN_RATIO_R313):
            return 'length_ratio'
        if dim == STANCE and not _persons(low)[0]:
            return 'own_stance_without_frame'
        if dim != STANCE and _persons(high) != _persons(low):
            return 'person_change'
        if tense_differs(high, low):
            return 'tense_change'
        if dim == INFERRED and bool(_CAUSAL.search(high)) | bool(_CAUSAL.search(low)):
            return 'causal_explanation'
        if dim != GENERAL and same_words(*sorted((high, low), key=len)) < SAME_PROPOSITION:
            return 'statement_changed'
    found = leaks(high, low, dim, 3)
    return f'leakage_{found[0]}' if found else None


# --- the rules of set ep17 ------------------------------------------------------------------------------

_MODAL = re.compile(r"\b(?:(may|might|can|could|must|should|shall|will|would)|(cannot|can't)|(ought) to|(?:(ha)(?:ve|s|d)|"
                    r"(need)s?(?:ed)?) to)\b", re.I)
OBLIGATION = {'must', 'should', 'shall', 'ought', 'ha', 'need'}
_PROGRESSIVE = re.compile(r'\b(?:is|are|was|were|be|been|being)(?: not| \w+ly)? \w{2,}ing\b', re.I)
_PERFECT = re.compile(r"\b(?:has|have|had)(?: not| \w+ly| been)? (?:\w+ed|\w+en|made|left|lost|found|kept|held|led|built|come|gone|"
                      r'become|run|shown|worn|grown|set|cut|put|had|done)\b', re.I)
# words that would mark a pole by themselves; they may stand in neither version
_STOCK = {
    FRAME: r'according to|sa(?:y|ys|id|ying)|stat(?:e|es|ed|ing)|report(?:s|ed|ing)?|writ(?:e|es|ing|ten)|wrote|claim(?:s|ed|ing)?|'
           r'argu(?:e|es|ed|ing)|not(?:es|ed|ing)|told|tells?|mention(?:s|ed)?|explain(?:s|ed)?|reportedly|allegedly',
    INFERRED: r'infer\w*|dedu\w+|conclu\w+|observ\w+|indicat\w+|suggest\w*|impl(?:y|ies|ied|ying)|presum\w+|apparent\w*|evident\w*|'
              r'likely|probabl\w+|possibl\w+|perhaps|seem\w*|appears?|certain\w*|clearly|must have',
    GENERAL: r'generally|usually|typically|normally|commonly|often|always|never|rarely|ordinarily|in general|as a rule|tends? to',
}
_STOCK = {d: re.compile(rf'\b(?:{w})\b', re.I) for d, w in _STOCK.items()}
_BOOST = re.compile(r'\b(?:certain(?:ly|ty)?|definite(?:ly)?|clear(?:ly)?|proven|proved|undoubted(?:ly)?|doubtless|undeniabl[ey]|surely|indeed|'
                    r'in fact|always|never|invariably|completely|entirely|fully|beyond (?:any )?(?:doubt|question)|without (?:any )?doubt|'
                    r'conclusive(?:ly)?|obvious(?:ly)?|evident(?:ly)?|plainly|established|confirmed|guaranteed|unquestionabl[ey])\b', re.I)
_HEDGE = re.compile(r'\b(?:perhaps|possib(?:ly|le)|probab(?:ly|le)|maybe|apparently|arguably|likely|unlikely|seem(?:s|ed|ingly)?|appear(?:s|ed)?|'
                    r'presumably|conceivably|plausibly|tentatively)\b', re.I)
_OWN_TEXT = re.compile(r"\b(?:this|these|the present|the current|here|the authors? of this|the (?:author|writer)'?s?)\b", re.I)
_DEFINITE = re.compile(r'\b(?:the|this|that|its|his|her|their|our)\b', re.I)
SAME_STATEMENT_17, SAME_REST, MIN_RATIO_HEDGED, CONTROL_WORDS = 0.9, 0.5, 0.5, 2


def _modals(text: str) -> tuple[str, ...]:
    return tuple(sorted(next(g for g in m.groups() if g).lower() for m in _MODAL.finditer(text)))


def _aspect(text: str) -> tuple[bool, bool]:
    return bool(_PROGRESSIVE.search(text)), bool(_PERFECT.search(text))


def _only(a: str, b: str) -> set[str]:
    """Words of ``a`` that are not in ``b``, function words left out."""
    return set(_norm(a).split()) - set(_norm(b).split()) - _STOP


def _unmarked(text: str, dimension: str) -> set[str]:
    """Content words without the marker words of the dimension."""
    for m in sorted(em.matches(text, 4), key=lambda m: -m['start']):
        if m['dimension'] == dimension:
            text = text[:m['start']] + ' ' + text[m['end']:]
    return set(_norm(_HEDGE.sub(' ', text) if dimension == HEDGED else text).split()) - _STOP


def one_word_share(rows) -> float:
    """Share of pairs in which at most one word of each pole, function words included, is not in the other."""
    def few(r):
        a, b = (collections.Counter(_norm(r[k]).split()) for k in ('pole_high', 'pole_low'))
        return (a - b).total() <= 1 and (b - a).total() <= 1
    return sum(map(few, rows)) / len(rows)


def _fault_17(r: dict) -> str | None:
    """The first rule of set ep17 that a pair breaks: what both poles share, then what the definition asks."""
    high, low, dim, plain = r['pole_high'], r['pole_low'], r['dimension'], r.get('plain', '')
    n = [len(_norm(t).split()) for t in (high, low)]
    ratio = min(n) / max(n)
    if dim == FRAME and not plain:
        return 'no_plain'
    if _persons(high) != _persons(low):
        return 'person_change'
    if dim in (FRAME, STANCE) and _persons(high)[0]:
        return 'first_person'
    modals = _modals(high), _modals(low)
    if dim == PRESCRIPTIVE:  # the exception of EP-17: the modal, a marker word, stands in both poles
        if not any(OBLIGATION & set(m) for m in modals):
            return 'modal_missing'
        if set(modals[0]) != set(modals[1]):
            return 'modal_differs'
    elif modals[0] != modals[1]:
        return 'modal_change'
    if dim in _STOCK and any(_STOCK[dim].search(t) for t in (high, low)):
        return 'stock_word'
    if dim == FRAME and any(m['dimension'] in (FRAME, STANCE) for t in (high, low) for m in em.matches(t, 4)):
        return 'stock_word'
    if dim == HEDGED and _BOOST.search(low):
        return 'boosted'
    if tense_differs(high, low):
        return 'tense_change'
    if dim not in (FRAME, PRESCRIPTIVE) and _aspect(high) != _aspect(low):
        return 'aspect_change'
    if dim == FRAME:
        if abs(n[0] - n[1]) > CONTROL_WORDS or len(_norm(plain).split()) >= min(n):
            return 'control_length'
        if min(same_words(plain, high), same_words(plain, low)) < SAME_STATEMENT_17:
            return 'statement_changed'
    elif dim == HEDGED:
        if n[0] < n[1] or ratio < MIN_RATIO_HEDGED:
            return 'length_ratio'
        if same_words(low, high) < SAME_STATEMENT_17:
            return 'statement_changed'
    else:
        if ratio < (MIN_RATIO_STANCE if dim in (STANCE, INFERRED) else MIN_RATIO_R313):
            return 'length_ratio'
        if same_words(*sorted((high, low), key=len)) < (SAME_PROPOSITION if dim in (GENERAL, PRESCRIPTIVE) else SAME_REST):
            return 'statement_changed'
    if dim == GENERAL:
        known = ' '.join((r['seed_topic'], high[:1].lower() + high[1:], low[:1].lower() + low[1:])).lower()
        if any(_named(t, known) for t in (high, low)):
            return 'name_or_number'
        if not _DEFINITE.search(low) or re.match(r'An? ', low):
            return 'not_definite'
    if dim == INFERRED and min(len(_only(high, low)), len(_only(low, high))) < 2:
        return 'same_evidence'
    if dim == STANCE and (not _OWN_TEXT.search(low) or _own_text_is_subject(high)):
        return 'own_text_missing'
    if dim != PRESCRIPTIVE and _unmarked(high, dim) == _unmarked(low, dim):
        return 'marker_only'
    if dim in (INFERRED, HEDGED, PRESCRIPTIVE) and any(_CAUSAL.search(t) for t in (high, low)):
        return 'causal_explanation'
    found = leaks(high, low, dim, 4)
    return f'leakage_{found[0]}' if found else None


def _named(text: str, known: str) -> bool:
    """``name_or_number``, but a capitalised first word counts only when it ends in 's or is a word that no finished pair,
    neither version and no topic has in lower case."""
    first, _, rest = text.partition(' ')
    word = re.split(r"['’]", first)[0].strip(',.').lower()
    return name_or_number('The ' + rest) or ("'" in first or '’' in first or f' {word}' not in f' {known}') and word not in _common_words()


def _own_text_is_subject(text: str) -> bool:
    return bool(re.search(r'\b(?:this|the present) (?:paper|article|essay|study|report|book|chapter|review|text|volume|work|thesis|manual|'
                          r'author|writer)\b', text, re.I))


def filter_pairs(rows, shared=frozenset()) -> tuple[list[dict], dict[str, int]]:
    """Keep valid pairs in order; count drops by reason (the first that applies). No judgment of content.

    ``shared``: six-word runs that may not be published (chance overlap with the private corpus).
    Rows of set r313 keep that set's own rules (length ratio 0.7, same person and tense, same version 2
    marker scores on every other dimension, ``plain`` text checked apart), and rows of r312 the basic ones.
    Rows of set ep15 follow ``_fault``, those of ep17 ``_fault_17``."""
    kept, dropped, seen = [], collections.Counter(), set()
    for r in rows:
        strict, new = r.get('set') == 'r313', r.get('set') in ('ep15', 'ep17')
        high, low = _norm(r['pole_high']), _norm(r['pole_low'])
        a, b = len(high.split()), len(low.split())
        key = (r['dimension'], high, low)
        reason = ('empty' if not a or not b else 'same_poles' if high == low
                  else 'length_ratio' if not new and min(a, b) / max(a, b) < (MIN_RATIO_R313 if strict else MIN_RATIO)
                  else 'duplicate' if key in seen
                  else 'corpus_overlap' if shared and (
                      _runs(r['pole_high']) | _runs(r['pole_low'])) & shared
                  else 'person_change' if strict and _persons(r['pole_high']) != _persons(r['pole_low'])
                  else 'tense_change' if strict and _tense_change(high, low)
                  else _fault_17(r) if r.get('set') == 'ep17' else _fault(r) if new else None)
        if not reason and strict and (found := leaks(r['pole_high'], r['pole_low'], r['dimension'])):
            reason = f'leakage_{found[0]}'
        if reason:
            dropped[reason] += 1
            continue
        seen.add(key)
        if 'plain' in r and r.get('set') != 'ep17' and (why := _plain_fault(r, shared)):
            dropped[f'plain_only_{why}'] += 1
            r = {k: v for k, v in r.items() if k != 'plain'}
        kept.append(r)
    return kept, dict(dropped)


def _plain_fault(r, shared) -> str | None:
    n = [len(_norm(r[k]).split()) for k in ('plain', 'pole_high', 'pole_low')]
    if not n[0] or n[0] / max(n) < MIN_RATIO:
        return 'length_ratio'
    if shared and _runs(r['plain']) & shared:
        return 'corpus_overlap'
    if any(_norm(r['plain']) == _norm(r[k]) for k in ('pole_high', 'pole_low')):
        return 'same_as_pole'
    if any(leaks(r['plain'], r[k], r['dimension']) for k in ('pole_high', 'pole_low')):
        return 'leakage'
    return None


def load_pairs(dimension: str, pair_set: str = 'r312') -> list[dict]:
    """In set ep15 the two dimensions without new pairs are the r313 ones."""
    if pair_set == 'ep15' and dimension not in SEEDS:
        pair_set = 'r313'
    path = SETS[pair_set] / f'{dimension}.jsonl'
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]


def write_stream(model, writer: str, dimension: str, seed: int, raw: list[dict] = ()) -> tuple[list[dict], dict]:
    """All raw pairs of one writer, dimension and generation, dropped ones included.

    ``raw``: pairs of an earlier call, which is then continued on the topics still open. Failed transport
    and unparseable replies leave the topic open for the next pass, where its place and tense move on."""
    def ask(prompt):
        try:
            return model(prompt, temperature=0.8)
        except ValueError:  # TrialProviderError: transport, truncated or empty
            return ''

    def one(told):
        """Reply in the shape of a batch of one, one call per version; '' when one stays empty."""
        nonlocal calls, failed
        written = {}
        for part in parts(dimension):
            for _ in range(TRIES[writer]):
                calls += 1
                if text := ' '.join(ask(one_prompt(dimension, told, written)).split()).strip('"“”* '):
                    written[part] = text
                    break
                failed += 1
            else:
                return ''
        return json.dumps([{'topic': 1, **written}])

    raw, calls, failed, every = list(raw), 0, 0, topics(writer, seed)
    offered = collections.Counter(r['seed_topic'] for r in raw)
    valid = {r['seed_topic'] for r in filter_pairs(raw)[0]}
    for _ in range(PASSES):
        still = [t for t in every if t not in valid]
        for i in range(0, len(still), BATCH[writer]):
            batch = still[i:i + BATCH[writer]]
            told = [task(dimension, t, every.index(t) + offered[t]) for t in batch]
            got = []
            if BATCH[writer] == 1:
                got = parse_reply(one(told[0]), batch, dimension, writer, seed)
            else:
                for _ in range(TRIES[writer]):
                    calls += 1
                    if got := parse_reply(ask(build_prompt(dimension, told)), batch, dimension, writer, seed):
                        break
                    failed += 1
            raw += got
            offered.update(batch)
            valid |= {r['seed_topic'] for r in got if filter_pairs([r])[0]}
        if len(valid) == len(every):
            break
    return raw, {'calls': calls, 'empty_replies': failed, 'raw': len(raw), 'valid': len(valid)}


def write(model, writer: str, raw: Path, *, workers: int = 10) -> dict:
    """One raw file per dimension and generation, side by side.

    A file with at least ENOUGH valid topics is left alone; a shorter one is continued."""
    raw.mkdir(parents=True, exist_ok=True)
    done = {}
    for d, seeds in SEEDS_17.items():
        for s in seeds:
            path = raw / f'{writer}-{s}-{d}.jsonl'
            text = path.read_text(encoding='utf-8') if path.exists() else ''
            done[d, s] = [json.loads(line) for line in text.splitlines()]
    streams = [k for k, rows in done.items() if len({r['seed_topic'] for r in filter_pairs(rows)[0]}) < ENOUGH]

    def run(stream):
        rows, report = write_stream(model, writer, *stream, done[stream])
        (raw / f'{writer}-{stream[1]}-{stream[0]}.jsonl').write_text(
            ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
        print(writer, *stream, json.dumps(report), flush=True)
        return report

    with ThreadPoolExecutor(workers) as pool:
        reports = list(pool.map(run, streams))
    return {k: sum(r[k] for r in reports) for k in ('calls', 'empty_replies', 'raw', 'valid')}


def _frame_texts(frame):
    with open(frame, encoding='utf-8') as fh:
        for line in fh:
            r = json.loads(line)
            yield r['text']
            yield from (v for v in r['context'].values() if v)


def read_raw(raw: Path) -> list[dict]:
    """All raw rows, dropped ones included, in a fixed order."""
    rows = [json.loads(line) for p in sorted(raw.glob('*.jsonl'))
            for line in p.read_text(encoding='utf-8').splitlines() if line.strip()]
    order = {d: i for i, d in enumerate(em.AXES)}
    return sorted(rows, key=lambda r: (order[r['dimension']], WRITERS_17.index(r['writer']), r['seed']))


def select(rows: list[dict], shared=frozenset()) -> tuple[dict, dict]:
    """({dimension: kept rows}, counts per dimension, writer and seed); one pair per topic."""
    plan = SEEDS if any(r.get('set') == 'ep15' for r in rows) else SEEDS_17
    kept, counts = {d: [] for d in plan}, {}
    for dim, seeds in plan.items():
        for w in WRITERS if plan is SEEDS else WRITERS_17:
            for seed in seeds:
                mine = [r for r in rows if (r['dimension'], r['writer'], r['seed']) == (dim, w, seed)]
                good, dropped = filter_pairs(mine, shared)
                first = list({r['seed_topic']: r for r in reversed(good)}.values())[::-1]
                if len(first) < len(good):
                    dropped['second_pair_for_topic'] = len(good) - len(first)
                entry = {'written': len(mine), 'kept': len(first), 'dropped': dropped}
                if first:
                    entry['template'] = template_share(first)
                    if plan is SEEDS_17:
                        entry['one_word_swaps'] = one_word_share(first)
                    if dim == GENERAL:
                        entry['particular_without_name_or_number'] = float(sum(
                            not name_or_number(r['pole_low']) for r in first) / len(first))
                counts.setdefault(dim, {}).setdefault(w, {})[str(seed)] = entry
                kept[dim] += first
    return kept, counts


def topic_account(folders, sets=('r313', 'ep15')) -> dict:
    """{dimension: {writer: {generation: what became of each of its topics}}} of the raw folders, one per set.

    ``sets``: r313 and ep15 together (runs ep15 and ep11), or ep17 alone. A call or a batch is no unit of account here: a topic
    counts as kept only when a tracked pair has it. ``all_dropped``: pairs were read, none passed the filter; ``no_pair``:
    never a readable reply. A writer without a pair in a dimension was not asked for it."""
    out = {}
    for pair_set, folder in zip(sets, folders):
        file = pair_set if pair_set != 'ep17' else 'ep15'  # ep17 uses the topics of generations 1 and 2 again
        asked = json.loads((SETS[file] / 'seed_topics.json').read_text(encoding='utf-8'))['topics']
        dims = [d for d in em.AXES if pair_set == 'ep17' or (d in SEEDS) == (pair_set == 'ep15')]
        plan, writers = (SEEDS_17, WRITERS_17) if pair_set == 'ep17' else (SEEDS, WRITERS)
        seen = collections.defaultdict(set)
        for path in sorted(Path(folder).glob('*.jsonl')):
            for r in map(json.loads, filter(None, path.read_text(encoding='utf-8').splitlines())):
                seen[r['dimension'], r['writer'], r['seed']].add(r['seed_topic'])
        for d in dims:
            kept = collections.defaultdict(set)
            for r in load_pairs(d, 'ep17' if pair_set == 'ep17' else 'ep15'):
                kept[r['writer'], r['seed']].add(r['seed_topic'])
            for w in writers:
                for s in plan.get(d, (1, 2)):
                    if pair_set == 'ep17' and not kept[w, s]:
                        continue
                    topics_ = {t for group in asked[w][str(s)].values() for t in group} if w in asked else set(topics(w, s))
                    good, read = kept[w, s] & topics_, (seen[d, w, s] | kept[w, s]) & topics_
                    out.setdefault(d, {}).setdefault(w, {})[str(s)] = {
                        'asked': len(topics_), 'kept': len(good), 'all_dropped': len(read - good),
                        'no_pair': len(topics_ - read)}
    return out


def assemble(raw: Path, *frames: Path, target: Path | None = None) -> dict:
    """Filter the raw files into one tracked file per dimension plus counts.json.

    The frames are only compared against, so that no six-word run of them reaches a tracked file."""
    target = target or SETS['ep17']
    target.mkdir(exist_ok=True)
    rows = read_raw(raw)
    kept, counts = select(rows, shared_runs(rows, (t for f in frames for t in _frame_texts(f))))
    for dim, mine in kept.items():
        (target / f'{dim}.jsonl').write_text(
            ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in mine), encoding='utf-8')
    (target / 'counts.json').write_text(json.dumps(counts, indent=1) + '\n', encoding='utf-8')
    return counts


# --- length and kind of the finished pairs (EP-21) --------------------------------------------------------

WORDS = (15, 30)  # what ``build_prompt`` asks for; nothing checked it when the pairs came back
_HAVE_DONE = re.compile(r'\b(?:must|should|shall|ought(?: not| never)? to|(?:ha(?:ve|s|d)|need(?:s|ed)?) to)(?: not| never| also| \w+ly)? have '
                        r'(?!(?:an?|the|its|no|some|more|less|at) )(?:not |never |\w+ly )?(?:been )?\w+', re.I)


def word_count(text: str) -> int:
    """Words between white space that hold a letter or a digit."""
    return sum(any(c.isalnum() for c in w) for w in text.split())


def within_length(r: dict) -> bool:
    """Whether both poles have 15 to 30 words; caller: ``epistemic_dims.pair_rows``."""
    return all(WORDS[0] <= word_count(r[k]) <= WORDS[1] for k in ('pole_high', 'pole_low'))


def length_account(rows) -> dict[str, dict[str, int]]:
    """{writer: pairs inside and outside the bounds}; a pair can have one pole under and the other over."""
    out = {}
    for r in rows:
        n = [word_count(r[k]) for k in ('pole_high', 'pole_low')]
        c = out.setdefault(r['writer'], dict.fromkeys(('pairs', 'inside', 'outside', 'a_pole_under', 'a_pole_over'), 0))
        inside = within_length(r)
        for k, v in (('pairs', 1), ('inside', inside), ('outside', not inside), ('a_pole_under', min(n) < WORDS[0]), ('a_pole_over', max(n) > WORDS[1])):
            c[k] += int(v)
    return out


def low_kind(r: dict) -> str:
    """Of a prescriptive pair: whether its low pole is a judgement of the past (modal, have, participle) or a necessity."""
    return 'perfect' if _HAVE_DONE.search(r['pole_low']) else 'necessity'


# --- reading the pairs (EP-17) ----------------------------------------------------------------------------

READ, READ_FLOOR = 20, 0.7  # pairs per dimension and writer, half of each generation; share right, for each reader
READ_RULE = ('Seeded read: 20 pairs per dimension and writer, 10 of each generation, in one mixed order without writer, generation '
             'or drop reasons. Question: do the two versions differ only on the target dimension, and on the target at all? '
             'Two separate LLM readers, neither an expert. A writer passes a dimension when each reader says yes to at least 70 % '
             'of its pairs; the pairs of a writer that does not pass are left out of the headline direction. A dimension with '
             'fewer than two passing writers is not measurable. Fixed before the read.')


def read_sheet(rows, seed: int) -> tuple[list[dict], list[dict]]:
    """(what the readers see, the key) in one seeded order."""
    rng, streams = np.random.default_rng(seed), collections.defaultdict(list)
    for r in rows:
        streams[r['dimension'], r['writer'], r['seed']].append(r)
    picked = [mine[i] for mine in streams.values() for i in rng.permutation(len(mine))[:READ // 2]]
    picked = [picked[i] for i in rng.permutation(len(picked))]
    return ([{'item': n, 'dimension': r['dimension'], 'high': r['pole_high'], 'low': r['pole_low']} for n, r in enumerate(picked)],
            [{'item': n, **{k: r[k] for k in ('dimension', 'writer', 'seed', 'seed_topic')}} for n, r in enumerate(picked)])


def tally_reads(key, first: dict, second: dict) -> dict:
    """Counts per dimension and writer from {item: differs only on the target} of both readers; see READ_RULE."""
    if any(set(v) != {k['item'] for k in key} for v in (first, second)):
        raise ValueError('a reader has not judged every item')
    groups = collections.defaultdict(list)
    for k in key:
        groups[k['dimension'], k['writer']].append(k['item'])
    writers = {}
    for (d, w), items in sorted(groups.items(), key=lambda g: (em.AXES.index(g[0][0]), WRITERS_17.index(g[0][1]))):
        a, b = (sum(bool(v[i]) for i in items) for v in (first, second))
        writers.setdefault(d, {})[w] = {
            'read': len(items), 'first': a, 'second': b, 'both': sum(bool(first[i] and second[i]) for i in items),
            'same_verdict': sum(bool(first[i]) == bool(second[i]) for i in items),
            'passes': min(a, b) >= READ_FLOOR * len(items)}
    same = sum(bool(first[k['item']]) == bool(second[k['item']]) for k in key) / len(key)
    yes = [sum(map(bool, v.values())) / len(key) for v in (first, second)]
    chance = yes[0] * yes[1] + (1 - yes[0]) * (1 - yes[1])
    short = [d for d, per in writers.items() if sum(v['passes'] for v in per.values()) < 2]
    return {'rule': READ_RULE, 'writers': writers, 'agreement': round(same, 4),
            'kappa': round((same - chance) / (1 - chance), 4) if chance < 1 else None, 'not_measurable': short,
            'left_out': {d: gone for d, per in writers.items() if (gone := [w for w, v in per.items() if not v['passes']])}}


def pair_reads() -> dict:
    """The tracked result of the read of set ep17; caller: the freeze and the run of ``epistemic_dims``."""
    return json.loads((SETS['ep17'] / 'reads.json').read_text(encoding='utf-8'))


def _verdicts(path: Path) -> dict[int, bool]:
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    return {r['item']: r['only_target'] for r in rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    w = sub.add_parser('write')
    w.add_argument('--writer', choices=('deepseek', 'minimax'), required=True)
    w.add_argument('--raw', type=Path, required=True)
    q = sub.add_parser('prompts', help='the full instruction and topics of one generation, per dimension')
    q.add_argument('--writer', choices=WRITERS_17, required=True)
    q.add_argument('--seed', type=int, choices=(1, 2, 3), required=True)
    c = sub.add_parser('check', help='valid pairs and drop reasons per raw stream; no frame needed')
    c.add_argument('--raw', type=Path, required=True)
    a = sub.add_parser('assemble')
    a.add_argument('--frame', type=Path, nargs='+', required=True, help='every private frame the pairs may not share a run with')
    a.add_argument('--raw', type=Path, required=True)
    k = sub.add_parser('read-sheet', help='seeded sample of the tracked ep17 pairs for the two readers')
    k.add_argument('--out', type=Path, required=True)
    k.add_argument('--seed', type=int, required=True)
    k.add_argument('--writer', choices=WRITERS_17, nargs='+', default=WRITERS_17, help='a replacement writer gets its own sheet')
    t = sub.add_parser('tally-reads', help='first.jsonl and second.jsonl of every sheet folder become the tracked reads.json')
    t.add_argument('--out', type=Path, nargs='+', required=True, help='the sheet of the writers, then that of a replacement writer')
    args = ap.parse_args(argv)
    if args.cmd == 'read-sheet':
        args.out.mkdir(parents=True, exist_ok=True)
        for name, rows in zip(('sheet', 'key'), read_sheet(
                [r for d in em.AXES for r in load_pairs(d, 'ep17') if r['writer'] in args.writer], args.seed)):
            (args.out / f'{name}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    elif args.cmd == 'tally-reads':
        key, first, second = [], {}, {}
        for folder in args.out:  # each sheet numbers its items from 0
            key += [{**(k := json.loads(line)), 'item': (folder.name, k['item'])}
                    for line in (folder / 'key.jsonl').read_text(encoding='utf-8').splitlines()]
            for mine, name in ((first, 'first'), (second, 'second')):
                mine.update({(folder.name, i): v for i, v in _verdicts(folder / f'{name}.jsonl').items()})
        got = tally_reads(key, first, second)
        (SETS['ep17'] / 'reads.json').write_text(json.dumps(got, indent=1) + '\n', encoding='utf-8')
        print(json.dumps(got, indent=1))
    elif args.cmd == 'write':
        from experiments.trial_provider import cloud_model
        print(json.dumps(write(cloud_model(args.writer), args.writer, args.raw)))
    elif args.cmd == 'prompts':
        print('\n\n=====\n\n'.join(f'DIMENSION {d}\n\n' + build_prompt(
            d, [task(d, t, i) for i, t in enumerate(topics(args.writer, args.seed))])
                                   for d, seeds in SEEDS_17.items() if args.seed in seeds))
    elif args.cmd == 'check':
        for dim, per in select(read_raw(args.raw))[1].items():
            for who, seeds in per.items():
                for seed, n in seeds.items():
                    if n['written']:
                        print(dim, who, seed, json.dumps(n))
    else:
        print(json.dumps(assemble(args.raw, *args.frame), indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
