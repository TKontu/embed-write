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

from experiments import epistemic_markers as em
from experiments.epistemic_markers import DIMENSIONS

DATA = Path(__file__).resolve().parent / 'data' / 'epistemic_contrast'
SETS = {'r312': DATA, 'r313': DATA / 'r313', 'ep15': DATA / 'ep15'}
WRITERS = ('deepseek', 'minimax', 'claude')
FRAME, STANCE, INFERRED, GENERAL = em.AXES[:4]
SEEDS = {FRAME: (1, 2), STANCE: (1, 2), INFERRED: (1, 2, 3), GENERAL: (1, 2)}  # the new pair sets
MIN_RATIO = 0.5  # shorter / longer text, in words (iteration 1; plain text; a statement and its frame)
MIN_RATIO_R313, MIN_RATIO_STANCE = 0.7, 0.8
SAME_STATEMENT, SAME_PROPOSITION = 0.85, 0.4  # share of the shorter text's words kept in order in the other
# topics per call: MiniMax-M3 reasons inside the fixed reply budget, so larger batches come back empty
BATCH = {'deepseek': 6, 'minimax': 1}
ENOUGH = 63  # valid pairs; a few more may fall to the corpus overlap check, and 60 are needed
PASSES = 8  # times a topic without a valid pair is offered
TRIES = {'deepseek': 2, 'minimax': 3}  # calls per offer until a reply can be read

# what the two texts must do; no example wording, so no cue list is planted
INSTRUCTIONS = {
    FRAME: (
        '"high" - FRAMED: the statement is presented as somebody else\'s: some described person, group, '
        'document or body is named as the one whose statement it is, and the writer only passes it on.\n'
        '"low" - UNFRAMED: exactly the same statement, word for word, with no sign of whose it is.\n'
        'The two differ by the frame and by nothing else. Neither version contains I, we, our, us or my. '
        'Use many kinds of source, and many ways of crediting them.'),
    STANCE: (
        '"high" - ANOTHER\'S STANCE: some other described person, group or document holds this position and '
        'is committed to it; the writer does not say whether they share it.\n'
        '"low" - THE WRITER\'S OWN STANCE: the writer holds the same position, with the same commitment, '
        'and says so in the first person (sometimes I, sometimes we).\n'
        'Both versions say who holds the position, in a frame of the same length; the position itself is '
        'worded the same. It is a matter of judgement, not a measured fact. The high version never contains '
        'I, we, our, us or my: the other source does not say "we" either.'),
    INFERRED: (
        'The pair is about HOW THE CLAIM IS KNOWN, not about why it holds.\n'
        '"high" - INFERRED: the claim is known by working it out from other things (signs, traces, '
        'calculation, comparison, elimination); nobody saw, measured or recorded the thing itself.\n'
        '"low" - OBSERVED: the very thing claimed was directly seen, measured or taken down in a record.\n'
        'Both versions make the same claim in the same words and both say how it is known, at the same '
        'length. Neither explains or causes anything: no reason why the claim holds, no mechanism.'),
    GENERAL: (
        '"high" - GENERAL: the statement is about a kind of thing, or about what happens as a rule.\n'
        '"low" - PARTICULAR: the same statement is about one specific thing, case or occasion of that '
        'kind.\n'
        'Verb tense is the same in both versions: present in both, or past in both.'),
}
PLACES = {
    FRAME: ('a clause before the statement', 'in the middle of the statement', 'after the statement',
            'a phrase without a verb', 'a short separate sentence'),
    STANCE: ('before the position', 'in the middle of the position', 'after the position',
             'a phrase without a verb', 'a noun as the subject, not a person'),
    INFERRED: ('before the claim', 'after the claim', 'in the middle of the claim',
               'a short separate sentence after it', 'in the main verb of the sentence',
               'a short separate sentence before it'),
    GENERAL: ('the subject', 'the object or complement', 'an expression of time or occasion',
              'an expression of place', 'subject and time together'),
}
KEEP = {
    FRAME: 'how sure it sounds, whether it says what is or what should be',
    STANCE: 'how sure it sounds, whether it says what is or what should be, kind of thing or single case',
    INFERRED: 'how sure it sounds, whose statement it is, kind of thing or single case, whether it says what '
              'is or what should be',
    GENERAL: 'what the statement rests on, how sure it sounds, whose statement it is, whether it says what is '
             'or what should be',
}


@lru_cache(maxsize=1)
def _topic_file() -> dict:
    return json.loads((SETS['ep15'] / 'seed_topics.json').read_text(encoding='utf-8'))['topics']


def topics(writer: str, seed: int) -> list[str]:
    """The writer's 72 topics of one generation, subjects interleaved so that a batch mixes them."""
    return [t for group in zip(*_topic_file()[writer][str(seed)].values()) for t in group]


def task(dimension: str, topic: str, number: int) -> str:
    """One topic with its own instruction; ``number`` turns the place, the tense and the names rule."""
    places = PLACES[dimension]
    told = [f'difference: {places[number % len(places)]}', f'{"past" if number % 3 == 2 else "present"} tense']
    if dimension == GENERAL and number % 4 != 3:
        told.append('no proper name and no number, in digits or words, in either version')
    if dimension == STANCE:
        told.append(f'low version with {"I" if number % 2 else "we"}')
    return f'{topic} ({"; ".join(told)})'


def build_prompt(dimension: str, tasks: list[str]) -> str:
    """The whole instruction for one batch. Nothing the writer wrote before is in it."""
    reply = '{"topic": <number>, "high": "...", "low": "..."}'
    rules = (f'{INSTRUCTIONS[dimension]}\n\nEverything else stays the same: the event or state, tense, detail, '
             f'{KEEP[dimension]}.\n')
    listed = '\n'.join(f'{i}. {t}' for i, t in enumerate(tasks, 1))
    return ('Write contrast pairs in English: two versions of one short passage that differ in one respect '
            f'only.\n\n{rules}\nOne pair per topic. Invent plausible content; quote no real text. The topic only '
            'names a subject; in brackets is where the difference sits and what else to keep to. Register: '
            'engineering reports, research papers, manuals, academic books; no storytelling. Each version is one sentence '
            'of 15 to 30 words, unless the brackets ask for a separate one. Word the difference in a new way in every pair: other verbs, nouns and '
            f'constructions, no stock phrase.\n\nTopics:\n{listed}\n\n'
            f'Draft quickly and reply with a JSON array only, one object per topic: {reply}')


def one_prompt(dimension: str, told: str, high: str | None = None) -> str:
    """One topic for a writer that uses up its reply budget on reasoning: first the high version, then, in a
    second call that shows it, the low one. The definition is the same text as in ``build_prompt``."""
    if high is None:
        return (f'{INSTRUCTIONS[dimension]}\n\nTopic: {told}\n\nWrite only the high version now: one plain sentence '
                'of 15 to 30 words for a technical report, invented. Answer at once with the sentence only.')
    return (f'{INSTRUCTIONS[dimension]}\n\nHigh version: {high}\n\nWrite the low version: change only what the '
            'definition says, same length, same tense, same other words. Answer at once with the sentence only.')


def parse_reply(reply: str, batch: list[str], dimension: str, writer: str, seed: int) -> list[dict]:
    start, end = reply.find('['), reply.rfind(']')
    try:
        items = json.loads(reply[start:end + 1]) if start >= 0 else []
    except ValueError:
        return []
    return [{'set': 'ep15', 'dimension': dimension, 'pole_high': it['high'].strip(), 'pole_low': it['low'].strip(),
             'writer': writer, 'seed': seed, 'seed_topic': batch[it['topic'] - 1]}
            for it in (items if isinstance(items, list) else [])
            if isinstance(it, dict) and type(it.get('topic')) is int and 1 <= it['topic'] <= len(batch)
            and all(isinstance(it.get(k), str) for k in ('high', 'low'))]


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


def filter_pairs(rows, shared=frozenset()) -> tuple[list[dict], dict[str, int]]:
    """Keep valid pairs in order; count drops by reason (the first that applies). No judgment of content.

    ``shared``: six-word runs that may not be published (chance overlap with the private corpus).
    Rows of set r313 keep that set's own rules (length ratio 0.7, same person and tense, same version 2
    marker scores on every other dimension, ``plain`` text checked apart), and rows of r312 the basic ones.
    Rows of set ep15 follow ``_fault``."""
    kept, dropped, seen = [], collections.Counter(), set()
    for r in rows:
        strict, new = r.get('set') == 'r313', r.get('set') == 'ep15'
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
                  else _fault(r) if new else None)
        if not reason and strict and (found := leaks(r['pole_high'], r['pole_low'], r['dimension'])):
            reason = f'leakage_{found[0]}'
        if reason:
            dropped[reason] += 1
            continue
        seen.add(key)
        if 'plain' in r and (why := _plain_fault(r, shared)):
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
        """Reply in the shape of a batch of one, from two calls; '' when either stays empty."""
        nonlocal calls, failed
        texts = []
        for _ in ('high', 'low'):
            for _ in range(TRIES[writer]):
                calls += 1
                if text := ' '.join(ask(one_prompt(dimension, told, *texts)).split()).strip('"“”* '):
                    texts.append(text)
                    break
                failed += 1
            else:
                return ''
        return json.dumps([{'topic': 1, 'high': texts[0], 'low': texts[1]}])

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
    for d, seeds in SEEDS.items():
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
    order = {d: i for i, d in enumerate(SEEDS)}
    return sorted(rows, key=lambda r: (order[r['dimension']], WRITERS.index(r['writer']), r['seed']))


def select(rows: list[dict], shared=frozenset()) -> tuple[dict, dict]:
    """({dimension: kept rows}, counts per dimension, writer and seed); one pair per topic."""
    kept, counts = {d: [] for d in SEEDS}, {}
    for dim, seeds in SEEDS.items():
        for w in WRITERS:
            for seed in seeds:
                mine = [r for r in rows if (r['dimension'], r['writer'], r['seed']) == (dim, w, seed)]
                good, dropped = filter_pairs(mine, shared)
                first = list({r['seed_topic']: r for r in reversed(good)}.values())[::-1]
                if len(first) < len(good):
                    dropped['second_pair_for_topic'] = len(good) - len(first)
                entry = {'written': len(mine), 'kept': len(first), 'dropped': dropped}
                if first:
                    entry['template'] = template_share(first)
                    if dim == GENERAL:
                        entry['particular_without_name_or_number'] = float(sum(
                            not name_or_number(r['pole_low']) for r in first) / len(first))
                counts.setdefault(dim, {}).setdefault(w, {})[str(seed)] = entry
                kept[dim] += first
    return kept, counts


def topic_account(folders) -> dict:
    """{dimension: {writer: {generation: what became of each of its topics}}} of the raw folders r313 and ep15.

    A call or a batch is no unit of account here: a topic counts as kept only when a tracked pair has it.
    ``all_dropped``: pairs were read, none passed the filter; ``no_pair``: never a readable reply."""
    out = {}
    for pair_set, folder in zip(('r313', 'ep15'), folders):
        asked = json.loads((SETS[pair_set] / 'seed_topics.json').read_text(encoding='utf-8'))['topics']
        dims = [d for d in em.AXES if (d in SEEDS) == (pair_set == 'ep15')]
        seen = collections.defaultdict(set)
        for path in sorted(Path(folder).glob('*.jsonl')):
            for r in map(json.loads, filter(None, path.read_text(encoding='utf-8').splitlines())):
                seen[r['dimension'], r['writer'], r['seed']].add(r['seed_topic'])
        for d in dims:
            kept = collections.defaultdict(set)
            for r in load_pairs(d, 'ep15'):
                kept[r['writer'], r['seed']].add(r['seed_topic'])
            for w in WRITERS:
                for s in SEEDS.get(d, (1, 2)):
                    topics_ = {t for group in asked[w][str(s)].values() for t in group}
                    good, read = kept[w, s] & topics_, (seen[d, w, s] | kept[w, s]) & topics_
                    out.setdefault(d, {}).setdefault(w, {})[str(s)] = {
                        'asked': len(topics_), 'kept': len(good), 'all_dropped': len(read - good),
                        'no_pair': len(topics_ - read)}
    return out


def assemble(raw: Path, frame: Path, target: Path | None = None) -> dict:
    """Filter the raw files into one tracked file per dimension plus counts.json.

    ``frame`` is only compared against, so that no six-word run of it reaches a tracked file."""
    target = target or SETS['ep15']
    rows = read_raw(raw)
    kept, counts = select(rows, shared_runs(rows, _frame_texts(frame)))
    for dim, mine in kept.items():
        (target / f'{dim}.jsonl').write_text(
            ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in mine), encoding='utf-8')
    (target / 'counts.json').write_text(json.dumps(counts, indent=1) + '\n', encoding='utf-8')
    return counts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    w = sub.add_parser('write')
    w.add_argument('--writer', choices=('deepseek', 'minimax'), required=True)
    w.add_argument('--raw', type=Path, required=True)
    q = sub.add_parser('prompts', help='the full instruction and topics of one generation, per dimension')
    q.add_argument('--writer', choices=WRITERS, required=True)
    q.add_argument('--seed', type=int, choices=(1, 2, 3), required=True)
    c = sub.add_parser('check', help='valid pairs and drop reasons per raw stream; no frame needed')
    c.add_argument('--raw', type=Path, required=True)
    a = sub.add_parser('assemble')
    a.add_argument('--frame', type=Path, required=True)
    a.add_argument('--raw', type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == 'write':
        from experiments.trial_provider import cloud_model
        print(json.dumps(write(cloud_model(args.writer), args.writer, args.raw)))
    elif args.cmd == 'prompts':
        print('\n\n=====\n\n'.join(f'DIMENSION {d}\n\n' + build_prompt(
            d, [task(d, t, i) for i, t in enumerate(topics(args.writer, args.seed))])
                                   for d, seeds in SEEDS.items() if args.seed in seeds))
    elif args.cmd == 'check':
        for dim, per in select(read_raw(args.raw))[1].items():
            for who, seeds in per.items():
                for seed, n in seeds.items():
                    if n['written']:
                        print(dim, who, seed, json.dumps(n))
    else:
        print(json.dumps(assemble(args.raw, args.frame), indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
