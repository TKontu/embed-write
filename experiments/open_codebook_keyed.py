"""MV-41, the second attempt at MERGE: the same question, with a reply keyed by group (D-104).

The rule is frozen in row MV-41 of ``docs/todo-09-corpus.md``, "The second attempt at MERGE"; where that passage is
silent the old row stands, and with it ``open_codebook``, which is run here from a private instance so that the module,
its record and its folder stay as they are. Caller: this command line, unwired by design (a discovery run) until lane
R313/A315 runs it::

    python -m experiments.open_codebook_keyed freeze
    python -m experiments.open_codebook_keyed smoke {G1,G2,G3}    # G1 and G2 each under its own lease, G3 under none
    python -m experiments.open_codebook_keyed merge {G1,G2,G3}
    python -m experiments.open_codebook_keyed place [--operator]  # G1's
    python -m experiments.open_codebook_keyed seal
    python -m experiments.open_codebook_keyed compare {judges,third,pass}
    python -m experiments.open_codebook_keyed read

Groups and SORT are the first attempt's: ``groups.json`` and the vectors are linked into the new folder, SORT's outcome
is read from the first journal, and the freeze pins every file of that folder. ``then`` in the output of ``smoke`` and
``merge`` says what follows; a command that is not due is refused and sends nothing. No stage prints a phrase or a name.

**For MV-42:** the sealed file is ``codebook.json`` in ``OUT``, and ``book`` has the names that ``candidate_test`` takes
from ``open_codebook`` (``OUT``, ``LIST_1``, ``LIST_2``, ``prior_list``, ``brief``, ``parse_verdicts``,
``recorded_on_main``). Its ``_mv41`` has to give ``book``, and its ``_reused`` to pin this module too.

Points the passage leaves open, settled before any request:

- A group number or a kind number in quotes counts as the number, as a group number did before. A list does not.
- The kinds a group is asked again with are all sound ones of the reply, also one that no group names yet. The rules on
  names and tests are tried on those that hold a group, the limit of 20 on those the reply lists.
- Where asking again would pass 40,000 characters, the groups show fewer phrases, as in MERGE itself.
- A maker's MERGE prompts in the smoke were taken whole if every one of them for a was, those that ask again included.
  For G3 the bound is the same 16,384 tokens, and nothing is read from its server before.
- G3's phrases are looked up before its smoke already, in the corpus journals that ``groups.json`` names by hash.
- The estimate for G3 takes every request it could send at full length: two smokes and two merges of three tries and
  four passes beside; two tokens a word in, 20 tokens a group and 100 a kind out, the planner's kind of rough figure.

Memory: as in ``open_codebook``, and in addition the two corpus journals of MV-40, under 2 MB, for G3's check.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re

from experiments import move_reports as mr
from experiments import moves_reader_budget as budget
from experiments import moves_zones as mz
from experiments import open_codebook as oc
from experiments import open_labels as ol
from experiments import preregistration

GATE = 'open_codebook_keyed'
ROOT, FIRST, OUT = oc.ROOT, oc.OUT, oc.OUT.with_name('mv41b-r313')
FIRST_MODULE = '62e42cc04c67e0cffd08f581b28e24fe4217751683a54532d5aec1297b35b43e'  # as the first freeze pins it
PAID = 'G3'
MAKERS = oc.MAKERS | {PAID: ol.READERS[ol.PAID]}  # of MERGE, in their order
PLACER = 'G1'  # SORT's maker, PLACE's and step F's
HALVES, NAME, PLANNER = oc.HALVES, oc.NAME, oc.PLANNER
PRICE = dict(input_per_million=.30, output_per_million=1.20, read_on='2026-12-14',
             page='https://api-docs.deepseek.com/quick_start/pricing', basis='peak hours, no cache hit')
SPENT, MOST_USD = .58, 18.  # the running total of docs/todo.md after MV-40; D-094
CAP_FACTOR, TOKENS_A_WORD, TOKENS_A_GROUP, TOKENS_A_KIND = 1.5, 2, 20, 100
REASONS = ('not given', 'doubled', 'no such kind', 'no JSON')
LINKED = ('groups.json', 'vectors-a.npy', 'vectors-b.npy')
FILES = (*LINKED, 'freeze.json', 'requests-codebook.jsonl', 'results.json')

_MADE = ('%s from the phrases of {readers} on 33 documents; no expert or operator judgment; a candidate is not '
         'a finding; the second attempt at MERGE, whose reply was given another form after counts of the first attempt '
         'were seen')
QUALIFIERS = {maker: _MADE % text for maker, text in {
    'G1': 'made by a local language model',
    'G2': 'made by two local language models, one for the merge and one for the rest,',
    'G3': 'made by a local language model and, for the merge, a cloud language model, which also wrote part of the '
          'phrases and judges in MV-42, so that the codebook, its phrases and its test are not independent,',
    None: 'sorted by a local language model and merged by none of the makers asked,'}.items()}


def _keyed(prompt, thing):
    """A MERGE prompt of the first attempt with the two passages on the reply's form replaced."""
    head, rules, reply, groups = prompt.split('\n\n')
    test = re.search(r'"test": "(<[^>]*>)"', reply)[1]
    return '\n\n'.join((head, rules.replace('goes in the list "none"', 'gets the number 0'), f'''\
Reply with one JSON object and nothing else. It lists the {thing}s, numbered from 1, and then has one entry per group: \
"id" is the group's number, "kind" the number of its {thing}, or 0.
{{"kinds": [{{"number": <{thing} number>, "name": "<one to three words>", "definition": "<one sentence>", "test": \
"{test}"}}], "groups": [{{"id": <group number>, "kind": <{thing} number or 0>}}]}}''', groups))


def _again(prompt, things, thing, by):
    """The request for the groups that a reply left without a kind; it opens as the MERGE prompt does."""
    return prompt.split('\n\n')[0] + f'''

The groups were then put together into the {things} under KINDS. The groups under GROUPS still have none. Give each \
the number of the {thing} it belongs to, {by} and not by topic. A group that fits no {thing} gets the number 0.

Reply with one JSON object and nothing else. It has one entry per group under GROUPS: "id" is the group's number, \
"kind" the number of its {thing}, or 0.
{{"groups": [{{"id": <group number>, "kind": <{thing} number or 0>}}]}}

KINDS
{{kinds}}

GROUPS
{{groups}}'''


PROMPTS = oc.PROMPTS | dict(
    merge_a=_keyed(oc.PROMPTS['merge_a'], 'kind'), merge_b=_keyed(oc.PROMPTS['merge_b'], 'feature'),
    merge_a_again=_again(oc.PROMPTS['merge_a'], 'kinds of sentence', 'kind',
                         'by what the sentence does for the reader'),
    merge_b_again=_again(oc.PROMPTS['merge_b'], 'features of writing', 'feature', 'by how the sentence is written'))


# --- prompts and replies ------------------------------------------------------------------------------------------

def _fitting(half, prompt_of):
    """(a prompt, how many phrases its groups show): 12, or the most with which it fits."""
    for most in range(oc.SHOWN, 0, -1):
        if len(text := prompt_of(most)) <= oc.LENGTH:
            return text, most
    raise oc._TooLong(f'stopped: a merge of {half} passes {oc.LENGTH} characters with one phrase a group; {PLANNER}')


def whole_prompt(half, groups):
    return _fitting(half, lambda most: book.merge_prompt(half, groups, most))


def again_prompt(half, groups, kinds):
    shown = '\n'.join(f"{n}. {k['name']}: {k['definition']}" for n, k in kinds.items())
    return _fitting(half, lambda most: oc._filled(PROMPTS[f'merge_{half}_again'], kinds=shown,
                                                  groups=oc._group_lines(groups, most)))


@dataclass
class Keyed:
    """What a MERGE request asks for: the groups shown and, where they are asked again, the kinds that stand."""
    ids: list
    kinds: list = None

    def __len__(self):
        return len(self.ids)

    def schema(self):
        text = dict(type='string')
        shut = lambda **fields: dict(type='object', properties=fields, required=list(fields),
                                     additionalProperties=False)
        numbers = list(range(1, oc.MAX_CATEGORIES + 1))
        of = dict(enum=[0, *(numbers if self.kinds is None else self.kinds)])
        groups = dict(type='array', prefixItems=[shut(id=dict(type='integer', const=i), kind=of) for i in self.ids],
                      minItems=len(self), maxItems=len(self))
        kinds = {} if self.kinds is not None else dict(kinds=dict(
            type='array', items=shut(number=dict(enum=numbers), name=text, definition=text, test=text), minItems=1,
            maxItems=oc.MAX_CATEGORIES))
        return dict(type='json_schema', json_schema=dict(name='answers', strict=True,
                                                         schema=shut(**kinds, groups=groups)))


@dataclass
class Reply:
    """What the replies to one MERGE come to so far."""
    kinds: dict = field(default_factory=dict)  # number -> name, definition and test, the sound ones
    listed: int = 0  # kinds in the reply, sound or not
    unsound: int = 0
    said: dict = field(default_factory=dict)  # group -> the number of its kind, or 0
    why: dict = field(default_factory=dict)  # group -> why it has no counting entry
    invented: int = 0  # entries that name no group asked


def _whole_number(x):
    return int(x) if type(x) is int or isinstance(x, str) and re.fullmatch(r'[0-9]{1,4}', x) else None


def parse(text, numbers, kinds=None):
    """The reply about the groups ``numbers``; ``kinds``: those that stand, where the groups are asked again."""
    held, got = oc._json(text), Reply()
    of = lambda name: held[name] if isinstance(held, dict) and isinstance(held.get(name), list) else []
    if kinds is None:
        words = lambda x: ' '.join(x.split()) if isinstance(x, str) else ''
        each, got.listed = defaultdict(list), len(of('kinds'))
        for x in of('kinds'):
            if isinstance(x, dict):
                each[_whole_number(x.get('number'))].append(
                    {k: words(x.get(k)) for k in ('name', 'definition', 'test')})
        got.kinds = {n: its[0] for n, its in sorted(each.items(), key=lambda x: x[0] or 0)
                     if n and n <= oc.MAX_CATEGORIES and len(its) == 1 and its[0]['name'] and its[0]['definition']}
        got.unsound = got.listed - len(got.kinds)
    else:
        got.kinds = kinds
    entries = defaultdict(list)
    for x in of('groups'):
        n = _whole_number(x.get('id')) if isinstance(x, dict) else None
        if n in numbers:
            entries[n].append(_whole_number(x.get('kind')))
        else:
            got.invented += 1
    for n in numbers:
        its = entries[n]
        why = 'no JSON' if not isinstance(held, dict) else 'not given' if not its else 'doubled' if len(its) > 1 else \
            'no such kind' if its[0] != 0 and its[0] not in got.kinds else None
        if why:
            got.why[n] = why
        else:
            got.said[n] = its[0]
    return got


def settled(reply, numbers):
    """What stands: the categories with their groups, the repairs, whether it is readable, the groups ``left`` to ask
    again, and whether only asking for the ``whole`` again can help."""
    groups = {n: [g for g in sorted(numbers) if reply.said.get(g) == n] for n in reply.kinds}
    categories = [k | dict(groups=groups[n]) for n, k in reply.kinds.items() if groups[n]]
    names = [c['name'].casefold() for c in categories]
    broken = (not reply.kinds or reply.listed > oc.MAX_CATEGORIES or len(set(names)) < len(names)
              or any(not c['test'].startswith('Does it') for c in categories))
    left = [n for n in numbers if n not in reply.said]
    zero = sum(k == 0 for k in reply.said.values())
    share = (len(left) + zero) / len(numbers)
    return dict(categories=categories, none=sorted(n for n in numbers if not reply.said.get(n)), left=left,
                whole=broken or zero / len(numbers) > oc.REPAIRS_BAR,
                readable=not broken and bool(categories) and share <= oc.REPAIRS_BAR,
                repairs=dict(missing=len(left), fits_none=zero, emptied=len(reply.kinds) - len(categories),
                             unsound=reply.unsound))


# --- the private instance of the first attempt's module -----------------------------------------------------------

book = budget._private_module(oc)
_own = book._own


def card_of(model):
    """The card an alias names, by D-103: ``c`` or ``a`` and a number before the first dot."""
    m = re.match(r'([ac]\d+)\.', model) if isinstance(model, str) else None
    return m and m[1]


for _client in _own.CLIENTS.values():
    _client.card_of = card_of


class _Cloud(ol._Cloud):
    """MV-40's reader D, as it stands there; the journal gets a word for a lease, since it sorts them."""
    lease = 'none, cloud'


_Local = _own._Reader
_own._Reader = lambda maker, env_file: (_Cloud(env_file) if maker == PAID else _Local(maker, env_file))


class Run(book._Run):
    """The journal of this attempt; SORT's replies come from the first attempt's."""
    merger = None  # the maker whose MERGE for a stands, once ``merge`` has looked

    def __init__(self, out, digest, asks=(), maker=None):
        super().__init__(out, digest, asks, maker)
        self.held |= {(e['arm'], e['attempt'], e['job']): e for e in _first_events() if e['event'] == 'outcome'
                      and e['arm'] == 'sort'}

    def halves(self):
        """{half: its groups after the first attempt's SORT}."""
        s = book.State()
        book._sorted(self, _groups(), s)
        if s.halves is None:
            raise SystemExit('refused: the first attempt has no readable SORT')
        return s.halves

    # MERGE

    def answered(self, arm, attempt, half, groups, kinds=None):
        """One request and what its reply says; ``kinds``: those that stand, where ``groups`` are asked again."""
        numbers = [g['number'] for g in groups]
        text, most = whole_prompt(half, groups) if kinds is None else again_prompt(half, groups, kinds)

        def counts(words):
            got = parse(words, numbers, kinds)
            return dict(asks='all groups' if kinds is None else 'groups left', asked=len(numbers), shown=most,
                        listed=got.listed, unsound=got.unsound, invented=got.invented,
                        fits_none=sum(k == 0 for k in got.said.values()),
                        reasons=dict.fromkeys(REASONS, 0) | Counter(got.why.values()),
                        completion_tokens=self.reader.completion) | self.charge(NAME)
        return parse(self.reply(arm, attempt, 0, text, Keyed(numbers, None if kinds is None else list(kinds)), counts),
                     numbers, kinds)

    def merged(self, arm, attempt, half, groups):
        """One reply for all groups; a pass beside is the maker's whose MERGE stands."""
        if arm.startswith('beside'):
            arm = f'{arm}_{self.merger}'
        return settled(self.answered(arm, attempt, half, groups), [g['number'] for g in groups])

    def tried(self, arm, half, groups):
        """A readable MERGE in up to three tries, or None: groups without a counting entry are asked again by number;
        where the kinds themselves do not stand, or 0 alone passes the bar, all groups are."""
        reply, got = None, None
        for attempt, seed in enumerate((None, *oc.TRY_SEEDS), 1):
            some = groups if reply is None else [g for g in groups if g['number'] in got['left']]
            more = self.answered(arm, attempt, half, some if seed is None else oc._drawn(seed, some),
                                reply and reply.kinds)
            if reply is None:
                reply = more
            else:
                reply.said |= more.said
            got = settled(reply, [g['number'] for g in groups])
            if got['whole']:
                reply = None
            elif not got['left']:
                return got
        return got if got['readable'] else None

    def merge(self, arm, half, groups):
        """For a, the MERGE of the first maker that is in and whose reply can be read; for b, the same maker's."""
        if half == 'b':
            return self.tried(f'merge_b_{self.merger}', half, groups)
        for maker in MAKERS:
            done = self.smoked(maker)
            if done is None:
                raise book._Unasked(f'smoke {maker}')
            got = self.tried(f'merge_a_{maker}', half, groups) if done['is_in'] else None
            if got or self.asks == ASKS['merge', maker]:
                break
        self.merger = maker if got else None
        book.QUALIFIER = QUALIFIERS[self.merger]  # the instance's words name the makers that this journal gives
        return got

    # who is asked

    def readable(self, maker):
        """Whether the maker's MERGE for a can be read, None while it has not ended; asks nothing."""
        asks, self.asks = self.asks, ()
        try:
            return self.tried(f'merge_a_{maker}', 'a', self.halves()['a']) is not None
        except book._Unasked:
            return None
        finally:
            self.asks = asks

    def then(self):
        """What follows from the journal so far."""
        for maker in MAKERS:
            done = self.smoked(maker)
            if done is None:
                return f'{maker} is smoked'
            if done['is_in'] and (said := self.readable(maker)) is not False:
                return f'{PLACER} places' if said else f'{maker} merges'
        return PLANNER

    def allowed(self, _):
        stage, maker = next(key for key, arms in ASKS.items() if arms == self.asks)
        then, again = self.then(), False
        if stage == 'smoke':
            due, again = f'{maker} is smoked', self.smoked(maker)  # a finished one is shown again
        elif stage == 'merge':
            due, again = f'{maker} merges', self.begun(f'merge_a_{maker}')  # the one for b may still be open
        else:
            due, maker = f'{PLACER} places', PLACER
        if then != due and not again:
            raise SystemExit(f'refused: what follows from the journal so far is: {then}')
        if maker == PAID:
            self.only_corpus()
            self.cap_usd = self.cap()
        return maker

    def cap(self):
        return json.loads((self.out/'freeze.json').read_bytes())['estimate']['cap_usd']

    def only_corpus(self):
        """Refuse unless every phrase MERGE shows is an answer in MV-40's corpus journals as they were grouped."""
        inputs, known = _groups()['inputs_sha256'], set()
        for arm, digest in inputs['journals'].items():
            if mz.ec.sha256(book.SOURCE/arm/'requests-corpus.jsonl') != digest:
                raise SystemExit("refused: MV-40's journals are not the ones that were grouped")
            for e in mr._events(book.SOURCE/arm, 'corpus', inputs['freeze']):
                if e['event'] == 'outcome' and e['arm'] == arm:
                    known |= {' '.join(x.split()) for half in HALVES for x in e[half] if x}
        if strange := sum(p not in known for its in self.halves().values() for g in its for p in g['shown']):
            raise SystemExit(f'refused: {strange} phrases do not come from corpus text, and {PAID} sees no other')

    def smoke(self):
        """MERGE for a and for b on the first attempt's invented phrases; the one for a must pass."""
        maker, arm = self.arm, f'smoke_{self.arm}_merge_'
        if not self.smoked(maker):
            at = next((e for e in self.of(NAME, 'context') if e['maker'] == maker), None)
            if at is None:
                self.write(NAME, 'context', maker=maker, tokens=oc.CONTEXT if maker == PAID else self.context())
                at = self.events[NAME][-1]
            passed, whole = {}, False
            if at['tokens'] >= oc.CONTEXT:
                its, most = book.smoke_inputs(), at['tokens'] - ol.MAX_TOKENS
                passed = {f'merge_{h}': self.tried(arm + h, h, its[f'merge_{h}']) is not None for h in HALVES}
                whole = all(e['prompt_tokens'] is not None and e['words'] <= e['prompt_tokens'] <= most
                            for e in self.of(NAME, 'outcome') if e['arm'] == arm + 'a')
            self.write(NAME, 'smoked', maker=maker, context=at['tokens'], passed=passed, merge_a_taken_whole=whole,
                       is_in=whole and passed['merge_a'])
        done = self.smoked(maker)
        return {k: done[k] for k in ('maker', 'is_in', 'context', 'passed', 'merge_a_taken_whole')} | dict(
            complete=True, then=self.then(), requests=self.used(), without_schema=self.without_schema(),
            replies=tally(self, arm)) | self.money()

    def money(self):
        return dict(cost_usd=self.cost(), cap_usd=self.cap_usd) if self.arm == PAID else {}


def tally(work, prefix=''):
    """The first attempt's counts of PLACE, and those of every MERGE reply, try by try."""
    out = oc.tally(work, prefix)
    for e in work.of(NAME, 'outcome'):
        if 'asks' in e and e['arm'].startswith(prefix):
            out.setdefault(e['arm'], []).append({k: e[k] for k in (
                'attempt', 'asks', 'asked', 'shown', 'listed', 'unsound', 'invented', 'fits_none', 'reasons', 'cut',
                'words', 'characters', 'prompt_tokens', 'completion_tokens', 'seconds')})
    return out


def phrases_shown(work, prefix='merge_'):
    """{half and maker: the fewest phrases of a group that a request of its MERGE showed}."""
    out = {}
    for e in work.of(NAME, 'outcome'):
        if 'asks' in e and e['arm'].startswith(prefix):
            at = e['arm'].removeprefix(prefix)
            out[at] = min(out.get(at, oc.SHOWN), e['shown'])
    return out


def _merge(work, held):
    return oc_merge(work, held) | dict(then=work.then(), replies=tally(work)) | work.money()


def outcomes():
    """What follows each outcome of each maker, for the freeze."""
    makers, out = list(MAKERS), {}
    for maker, after in zip(makers, [*makers[1:], None]):
        further = f'{after} is smoked' if after else PLANNER
        out[maker] = {'not in': further, 'in': f'{maker} merges', 'its merge for a unreadable': further,
                      'its merge for a readable': f'{maker} merges b, {PLACER} places'}
    return out


ASKS = {**{('smoke', m): tuple(f'smoke_{m}_merge_{h}' for h in HALVES) for m in MAKERS},
        **{('merge', m): (*(f'merge_{h}_{m}' for h in HALVES),
                          *(f'beside_{h}_{seed}_{m}' for h in HALVES for seed in oc.BESIDE_SEEDS)) for m in MAKERS},
        **{key: arms for key, arms in oc.ASKS.items() if key[0] in ('place', 'compare')}}


# --- the first attempt and the freeze -----------------------------------------------------------------------------

def _groups():
    return json.loads((FIRST/'groups.json').read_bytes())


def _first_events():
    return mr._events(FIRST, NAME, mz.ec.sha256(FIRST/'freeze.json'))


def _first_attempt():
    """What this attempt takes from the first, by hash; refused unless that one ended as the row says."""
    frozen, read = (json.loads((FIRST/name).read_bytes()) for name in ('freeze.json', 'results.json'))
    smoke = next((e['passed'] for e in _first_events() if e['event'] == 'smoked' and e['maker'] == PLACER), {})
    if not (frozen['module_sha256'] == FIRST_MODULE == mz.ec.sha256(oc.__file__) and read['number'] == 1
            and read['freeze_sha256'] == mz.ec.sha256(FIRST/'freeze.json')
            and all(smoke.get(name) for name in ('place_a', 'place_b', 'again'))):
        raise SystemExit("refused: the first attempt is another than the row's, or its smoke of PLACE did not pass")
    return dict(files_sha256={name: mz.ec.sha256(FIRST/name) for name in FILES}, module_sha256=FIRST_MODULE,
                number=read['number'], smoke_of_the_placer=smoke)


def estimate(requests):
    """G3's tokens and cost, and its cap (D-094); ``requests``: (words of the prompt, groups asked) of each."""
    tokens = (sum(words for words, _ in requests) * TOKENS_A_WORD,
              sum(n * TOKENS_A_GROUP + oc.MAX_CATEGORIES * TOKENS_A_KIND for _, n in requests))
    cost = _own.usd(*tokens)
    if SPENT + CAP_FACTOR * cost > MOST_USD:
        raise SystemExit(f'refused: the cap would bring the total over {MOST_USD:.0f} USD (D-094)')
    return dict(requests=len(requests), tokens_in=tokens[0], tokens_out=tokens[1], usd=cost,
                cap_usd=CAP_FACTOR * cost, spent_before_usd=SPENT)


def _build(root):
    """The first attempt's snapshot with what is changed; it opens no phrase but to measure the prompts."""
    snapshot = oc_build(root).snapshot
    first = _first_attempt()
    halves = Run(OUT.with_name('none'), None).halves()
    its = book.smoke_inputs()
    smokes = {h: whole_prompt(h, its[f'merge_{h}'])[0] for h in HALVES}
    real = {h: whole_prompt(h, halves[h])[0] for h in HALVES if halves[h]}
    paid = [(len(smokes[h].split()), len(its[f'merge_{h}'])) for h in HALVES] * oc.ATTEMPTS + [
        (len(text.split()), len(halves[h])) for h, text in real.items()] * (oc.ATTEMPTS + len(oc.BESIDE_SEEDS))
    local = snapshot['makers']
    say = lambda text: dict(sha256=hashlib.sha256(text.encode()).hexdigest(), words=len(text.split()),
                            characters=len(text))
    return ol.Plan(json.loads(json.dumps(snapshot | dict(
        attempt=2, first_attempt=first, makers={m: dict(local['G1'], alias=MAKERS[m]) for m in oc.MAKERS} | {
            PAID: ol._cloud_settings() | dict(alias=MAKERS[PAID])}, placer=PLACER, must_pass=['merge_a'],
        smokes={f'merge_{h}': say(text) for h, text in smokes.items()},
        merges={h: say(text) | dict(groups=len(halves[h])) for h, text in real.items()},
        what_follows=outcomes(), reasons_of_merge=REASONS, qualifier={str(k): x for k, x in QUALIFIERS.items()},
        price=PRICE, estimate=estimate(paid)))), None, None, None)


oc_build, oc_merge = book._build, book._merge
book.GATE, book.OUT, book.PROMPTS, book._Run, book.ASKS = GATE, OUT, PROMPTS, Run, ASKS
book.tally, book.phrases_shown, book._merge, book._build = tally, phrases_shown, _merge, _build
book.maker_of = lambda work: work.merger
book.MAKERS = {m: dict(SORT=MAKERS[PLACER], MERGE=MAKERS.get(m), PLACE=MAKERS[PLACER]) for m in (*MAKERS, None)}
_reused = book._reused
book._reused = lambda: _reused() | {'open_codebook.py': mz.ec.sha256(oc.__file__)}
_own.GATE, _own.ALIASES, _own.PAID, _own.PRICE = GATE, MAKERS, PAID, PRICE
_own._build, _own._module_hash = _build, lambda: mz.ec.sha256(__file__)


def freeze(root=ROOT, out=OUT):
    snapshot = _own.freeze(root, out)
    for name in LINKED:
        (out/name).symlink_to(FIRST/name)
    return snapshot


def run(stage, step=None, root=ROOT, out=OUT, record_root=preregistration.DEFAULT_ROOT, env_file=None):
    return book.run(stage, step, root, out, record_root, env_file)


def main(argv=None):
    parser = argparse.ArgumentParser(description='MV-41, the second attempt at MERGE; see the docstring.')
    stages = parser.add_subparsers(dest='stage', required=True)
    for name in ('freeze', 'smoke', 'merge', 'place', 'seal', 'compare', 'read'):
        sub = stages.add_parser(name)
        if name in ('smoke', 'merge'):
            sub.add_argument('step', choices=tuple(MAKERS))
        if name == 'compare':
            sub.add_argument('step', choices=('judges', 'third', 'pass'))
        if name == 'place':
            sub.add_argument('--operator', dest='step', action='store_const', const='operator',
                             help="the operator's phrases, after step F")
        if name in ('smoke', 'merge', 'place', 'compare'):
            sub.add_argument('--env-file', type=Path, help="the file with the gateway's key, for G3 the provider's")
    args = parser.parse_args(argv)
    if args.stage == 'freeze':
        snapshot = freeze()
        result = {k: snapshot[k] for k in ('smokes', 'merges', 'estimate', 'first_attempt', 'cap')} | {
            'freeze_sha256': mz.ec.sha256(OUT/'freeze.json')}
    else:
        result = run(args.stage, getattr(args, 'step', None), env_file=getattr(args, 'env_file', None))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 2 if result.get('complete') is False else 0


if __name__ == '__main__':
    raise SystemExit(main())
