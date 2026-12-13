"""MV-28: do readers agree better on where a move ends when they mark the groups of sentences themselves (D-084)?

The rule is frozen in row MV-28 of ``docs/todo-09-corpus.md``. Caller: its own command line, unwired by design until
step 2 runs it::

    python -m experiments.move_groups {freeze,smoke,cloud,read}

``freeze`` makes no request and runs before the record is reviewed. The other stages refuse until the confirmed
record stands on ``origin/main`` as it stands here. Labels are those of language models.

MV-26's checks, sender, journal and reader of the journal run here from a private instance of ``move_segments`` with
this row's plan, arms, seeds and caps, so the pinned modules and their callers stay as they are. An answer of arm G is
kept in the journal as one ``[move, number of its group]`` per sentence.

Memory: section texts are read one document at a time; the drawn sections' text and prompts are held.

Points the row leaves open, settled here before any request:

- In G a line of a right shape whose name is not known, such as an echoed step of the procedure, is a group without a
  known name, so the reply is no answer, as S refuses it (the review of PR #1298, n1).
- In G a line of another shape is passed over, but not when S would read it as numbered and its number stands outside 1
  to n (``9 - report``): such a reply is no answer in either arm. A range, its mark and its name stand on one line, and
  square brackets come in pairs: ``[1-3]`` or ``[1]-[3]``.
- The attempts of a job are its replies. A request lost in transport counts toward the cap and not toward the three,
  and three losses in a row stop the pass to be resumed, as in MV-20 and MV-26.
- "A job without an outcome" is one whose three attempts gave no full answer: its whole paragraph is unanswered. While
  a job has not been tried to its end (a stop, a reached cap), ``read`` refuses.
- The smoke's ceiling of four requests is for both readers together. A smoke that reaches it stops for the planner.
- A reader that cuts no gap in S cannot fall below half of that in G.
- Beside: the cut shares, the raw agreement, the moves of the sentences and the one-sentence runs rest on the
  paragraphs of the main figure. A run counts as in MV-24, inside a paragraph and among the eight moves. The figures by
  paragraph length and by the ends of groups have the main figure's interval; the figure without one document, the
  documents numbered from 1 in the main figure's order, and a reader's S against its S in MV-26 are point figures. The
  latter needs no answer of the other reader or of G.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np

from experiments import annotation_sample
from experiments import epistemic_frame
from experiments import membership
from experiments import move_order as mo
from experiments import move_paragraphs as mp
from experiments import move_segments as ms
from experiments import move_windows as mw
from experiments import moves_inventory as mi
from experiments import moves_reader_budget as budget
from experiments import moves_reader_local as mv18
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import placement_recovery
from experiments import preregistration
from experiments import trial_provider as tp

GATE = 'move_groups'
ROOT, OUT = ms.ROOT, ms.OUT.with_name('mv28-r313')
READERS = ms.READERS
ARMS = ('S', 'G')  # single sentences, groups the reader marks
SEEDS = dict(order=28002, interval=28003)
DRAWS = 2000
MV26_SHA256 = {'freeze.json': '31eefb172e713087787a2ed12fb9d066bb228a9b7dedb611d73e0e0649b63355',
               'requests.jsonl': '0aae85c1b6e43344aad5648c7d38f6e033377c969864ed8cbb017568f419ecef'}
# What the row states; a freeze of anything else would not be the row's.
MV26_ASKED = dict(drawn=89, sentences=986, gaps=800)
POPULATION = dict(paragraphs=431, sentences=1696, gaps=1265, sections=88, documents=37, longest=14)
FIRST_REQUESTS, STOP_REQUESTS = 1724, 1800
CAPS, SMOKE_CAPS = {'cloud': 2200}, {'cloud': 4}
UNANSWERED_BAR, GAIN_BAR, CUT_SHARE_FLOOR, RULED_OUT_BAR = .10, .05, .5, .10
LENGTHS = {'2 to 3': range(2, 4), '4 to 6': range(4, 7), '7 or more': range(7, 1000)}
# The row's replacements in G, word for word, each for the paragraph of the prompt that begins with the key.
REPLACEMENTS = {
    'Assign each numbered sentence':
        'Divide the numbered sentences, which follow one another in one paragraph, into groups of neighbouring '
        'sentences, so that each group makes exactly one move from the inventory below: the role the group plays for '
        'the reader at that point of the text. A group may be a single sentence. Start a new group only where the '
        'move changes. Follow the decision procedure when more than one move seems to fit.',
    'Reply with one line per sentence':
        'Reply with one line per group, in order, in the form "<first number>-<last number>: <move name>", or '
        '"<number>: <move name>" for a single sentence, using only the move names above, and nothing else. Every '
        'numbered sentence belongs to exactly one group.'}
QUALIFIER = ('on labels of two language models, 431 paragraphs in 88 sections of 37 documents, no expert or operator '
             'judgment')
READINGS = ('the readers do not answer steadily',
            'readers who mark the groups themselves agree better on where a move ends',
            'marking the groups does not help by 0.10 or more; a smaller gain is not excluded',
            'cannot tell at this size')
PLANNER = 'the planner decides'
PAGE = "one row that shows the operator's page with such groups beside the present highlights, after the D-023 audit"
NOT_USED = ('the highlights stay built from sentence labels, no further way to cut is tried on these readers, and '
            'where the readers differ on a boundary the page is to show it as unsettled')


# --- what the readers see -----------------------------------------------------------------------------------------

def _swaps():
    """(paragraph of the prompt, its replacement in G) for the row's two replacements."""
    paragraphs = mz.PROMPT_MOVE.split('\n\n')
    out = []
    for start, new in REPLACEMENTS.items():
        old = [p for p in paragraphs if p.startswith(start)]
        if len(old) != 1:
            raise SystemExit('refused: the prompt has not the paragraphs the row replaces')
        out.append((old[0], new))
    return out


SWAPS = _swaps()


def _grouped(text):
    for old, new in SWAPS:
        text = text.replace(old, new, 1)  # the first stands in the prompt's own words, before any text of a section
    return text


TEMPLATES = dict(S=mz.PROMPT_MOVE, G=_grouped(mz.PROMPT_MOVE))


def prompt(view, chunk, inventory, arm):
    """MV-20's prompt and display; its numbered targets are the frame sentences ``chunk`` of the section."""
    text = mt._prompt(view, chunk, inventory, 'M')
    return _grouped(text) if arm == 'G' else text


# --- what the readers answer --------------------------------------------------------------------------------------

_DASH = r'\s*[-–]\s*'
_GROUP = re.compile(rf'\s*(?:\[\s*(\d+)(?:{_DASH}(\d+))?\s*\]|\[\s*(\d+)\s*\]{_DASH}\[\s*(\d+)\s*\]'
                    rf'|(\d+)(?:{_DASH}(\d+))?)\s*[:.)]\s*(\S.*)')


def parse_groups(reply, n, names):
    """``[move, number of its group]`` for sentences 1 to n, or n times None unless the groups cover them in order."""
    none, out = [None] * n, []
    if not all(1 <= int(bracketed or bare) <= n for bracketed, bare, _ in mi._LINE.findall(reply)):
        return none
    group = 0
    for line in reply.split('\n'):
        found = _GROUP.fullmatch(line.rstrip())
        if not found:
            continue
        *numbers, name = found.groups()
        numbers = [int(x) for x in numbers if x is not None]
        first, last = numbers[0], numbers[-1]
        move = mz.parse_labels(f'1: {name}', 1, names)[0]
        if move is None or first != len(out) + 1 or not first <= last <= n:
            return none
        group += 1
        out += [[move, group] for _ in range(first, last + 1)]
    return out if len(out) == n else none


class GroupReply(str):
    """A reply to a prompt of arm G; the sender hands the parser the reply and not the arm."""


class _Reader:
    """A trial model whose replies to arm G are marked as such."""
    def __init__(self, model):
        self._model = model

    def __getattr__(self, name):
        return getattr(self._model, name)

    def __call__(self, text, temperature=None):
        reply = self._model(text, temperature=temperature)
        return GroupReply(reply) if SWAPS[0][1] in text else reply


class _Providers:
    """``trial_provider`` for this row's sender."""
    def __getattr__(self, name):
        return getattr(tp, name)

    @staticmethod
    def cloud_model(provider, **settings):
        return _Reader(tp.cloud_model(provider, **settings))


# --- plan ---------------------------------------------------------------------------------------------------------

def _module_hash():
    return mz.ec.sha256(__file__)


def asked_paragraphs(view, sentences):
    """The paragraphs with two or more frame sentences; ``start`` is the first one's position in the section."""
    sizes, out, at = [len(p['frame']) for p in view['paragraphs']], [], 0
    if sum(sizes) != sentences:
        raise SystemExit('refused: a section has another number of sentences than its paragraphs')
    for n in sizes:
        if n > 1:
            out.append(dict(start=at, sentences=n))
        at += n
    return out


def singles_of(freeze, events):
    """MV-26's stored labels of single sentences: per (section, start of its paragraph) and reader."""
    outcomes = {(e['arm'], e['job']): e['labels'] for e in events if e['event'] == 'outcome'}
    out = {}
    for r, width in freeze['chunks'].items():
        job = 0
        for s in freeze['sections']:
            for arm in s['order']:
                lengths = ms.lengths_of(s['paragraphs'], arm)
                n = len(mz.chunks(sum(map(len, lengths)), width))
                if arm == 'S':
                    labels, at = [x for i in range(job, job + n) for x in outcomes[r, i]], 0
                    for p, ones in zip(s['paragraphs'], lengths, strict=True):
                        out.setdefault((tuple(s['section']), p['start']), {})[r] = labels[at:at + len(ones)]
                        at += len(ones)
                job += n
        if job != freeze['jobs'][r]:
            raise SystemExit('refused: the MV-26 journal has another number of jobs')
    return out


def _build(root):
    source, folder = root/'moves/zones2-r313', root/'moves/mv26-r313'
    for name, digest in MV26_SHA256.items():
        if mz.ec.sha256(folder/name) != digest:
            raise SystemExit(f'refused: the MV-26 {name} differs from its record')
    mv26 = json.loads((folder/'freeze.json').read_bytes())
    singles = singles_of(mv26, engine._events(folder, MV26_SHA256['freeze.json']))
    drawn = [tuple(key) for key in mv26['drawn']]
    ms._same('MV-26', dict(drawn=len(drawn), sentences=sum(len(x['M']) for x in singles.values()),
                           gaps=sum(len(x['M']) - 1 for x in singles.values())), MV26_ASKED)

    record, f, sections, paths = mz._stage_setup(root, source, None, mz.GATE_2)
    smoke = tuple(f['development'][0])
    views = mz.section_views(root, record, sections, [*drawn, smoke])
    paragraphs_in = lambda key: asked_paragraphs(views[key], len(sections[key]['sentences']))
    rng, asked = np.random.default_rng(SEEDS['order']), []
    for key in drawn:
        if paragraphs := paragraphs_in(key):
            asked.append(dict(section=list(key), paragraphs=paragraphs,
                              order=[ARMS[i] for i in rng.permutation(len(ARMS))]))
    sizes = {(tuple(s['section']), p['start']): p['sentences'] for s in asked for p in s['paragraphs']}
    ms._same('population', dict(paragraphs=len(sizes), sentences=sum(sizes.values()),
                                gaps=sum(n - 1 for n in sizes.values()), sections=len(asked),
                                documents=len({s['section'][0] for s in asked}), longest=max(sizes.values())),
             POPULATION)
    if any(len(labels) != sizes.get(at) for at, by in singles.items() for labels in by.values()):
        raise SystemExit('refused: a paragraph of MV-26 is not one of these')
    practice = paragraphs_in(smoke)[:1]
    if not practice:
        raise SystemExit('refused: the smoke section has no paragraph to ask')

    inventory = json.loads(paths['inventory'].read_bytes())
    names, rendered = [m['name'] for m in inventory['moves']], mi.render_inventory(inventory)
    if tuple(names) != mw.MOVES:
        raise SystemExit('refused: the inventory differs')

    def jobs_of(key, paragraphs, arm):
        """One job per paragraph; its chunk counts the section's asked sentences, its prompt numbers from 1."""
        out, at = [], 0
        for p in paragraphs:
            n = p['sentences']
            out.append(base.Job(key, (at, at + n), prompt(views[key], (p['start'], p['start'] + n), rendered, arm),
                                arm))
            at += n
        return out

    queue = [job for s in asked for arm in s['order'] for job in jobs_of(tuple(s['section']), s['paragraphs'], arm)]
    jobs = {f'smoke_{r}': jobs_of(smoke, practice, 'G') for r in READERS} | {r: list(queue) for r in READERS}
    planned = len(queue) * len(READERS)
    if planned > STOP_REQUESTS:
        raise SystemExit(f'stopped: {planned} first requests pass {STOP_REQUESTS}')
    ms._same('first request', planned, FIRST_REQUESTS)

    modules = (ms, mw, mt, mo, mp, mz, mi, mv18, budget, mt.LOCAL, tp, membership, annotation_sample,
               epistemic_frame, placement_recovery)
    inputs = {k: mz.record_input(record, k, root)[1] for k in paths}
    inputs |= {'mv16_freeze': mz.ec.sha256(source/'freeze.json'),
               **{f'mv26_{name}': digest for name, digest in MV26_SHA256.items()}}
    sha = lambda text: hashlib.sha256(text.encode()).hexdigest()
    snapshot = dict(
        row='MV-28', module_sha256=_module_hash(),
        reused_sha256={Path(m.__file__).name: mz.ec.sha256(m.__file__) for m in modules}, inputs_sha256=inputs,
        mv16_record_sha256=f['record_sha256'], population=dict(POPULATION), mv26_asked=dict(MV26_ASKED),
        sections=asked, smoke=dict(section=list(smoke), paragraphs=practice), first_requests=planned,
        first_requests_stop=STOP_REQUESTS, templates_sha256={arm: sha(text) for arm, text in TEMPLATES.items()},
        inventory_sha256=sha(rendered), jobs={a: len(js) for a, js in jobs.items()},
        prompts_sha256={a: mt._digest(js) for a, js in jobs.items()},
        cloud={p: dict(model=tp.PROVIDERS[p][2], temperature=0, max_tokens=tp.MAX_TOKENS, timeout=120,
                       reasoning=tp._REASONING_OFF[p]) | mz.SETTINGS_2[p] for p in READERS.values()},
        attempts=mz.ATTEMPTS, caps=dict(CAPS), smoke_caps=dict(SMOKE_CAPS), draws=DRAWS, seeds=dict(SEEDS),
        bars=dict(unanswered=UNANSWERED_BAR, gain=GAIN_BAR, cut_share_floor=CUT_SHARE_FLOOR,
                  ruled_out=RULED_OUT_BAR))
    rows = [dict(s, before=[singles.get((tuple(s['section']), p['start'])) for p in s['paragraphs']]) for s in asked]
    return mt.Plan(snapshot, jobs, rows, names, record)


# --- reading ------------------------------------------------------------------------------------------------------

def paragraphs_of(rows, labels):
    """One dict per asked paragraph: raw document id, number of sentences, MV-26's single labels if it has any and,
    per arm and reader, the sentences' moves; ``ends`` holds the numbers of their groups in G.
    ``labels[arm][reader]`` holds one list per section."""
    out = []
    for i, s in enumerate(rows):
        at = 0
        for p, before in zip(s['paragraphs'], s['before'], strict=True):
            n = p['sentences']
            mine = {arm: {r: labels[arm][r][i][at:at + n] for r in READERS} for arm in ARMS}
            groups = {r: [x and x[1] for x in mine['G'][r]] for r in READERS}
            mine['G'] = {r: [x and x[0] for x in mine['G'][r]] for r in READERS}
            out.append(dict(doc=s['section'][0], sentences=n, before=before, ends=groups, **mine))
            at += n
    return out


def cuts(values):
    """Per gap whether the values on its two sides differ; None where one is missing."""
    return [None if None in pair else pair[0] != pair[1] for pair in zip(values, values[1:])]


def gaps_of(paragraphs, ends=False):
    """One row per gap: raw document id and, per arm, whether M and D cut it. With ``ends`` the end of a group is the
    cut in G, also between two groups of one move."""
    out = []
    for p in paragraphs:
        by = {arm: zip(*(cuts((p['ends'] if ends and arm == 'G' else p[arm])[r]) for r in READERS), strict=True)
              for arm in ARMS}
        out += [dict(doc=p['doc'], S=single, G=grouped) for single, grouped in zip(by['S'], by['G'], strict=True)]
    return out


def figure(gaps):
    """kappa(G) minus kappa(S) on the gaps both readers answered in both arms, with its document bootstrap."""
    got = base.difference(gaps, 'G', 'S')
    return dict(gaps=got.pop('sentences'), **got)


def cut_table(gaps):
    """Per arm, on the main figure's gaps: each reader's share of cut gaps and the raw agreement on cut or not."""
    kept, out = base._answered(gaps, ARMS), {}
    share = lambda hits: sum(hits) / len(kept) if kept else None
    for arm in ARMS:
        out[arm] = dict(gaps=len(kept), share={r: share([g[arm][i] for g in kept]) for i, r in enumerate(READERS)},
                        agreement=share([g[arm][0] == g[arm][1] for g in kept]))
    return out


def cut_floor(shares):
    """Per reader, its share of cut gaps in both arms and whether G keeps at least half of S's."""
    out = {}
    for r in READERS:
        single, grouped = shares['S'][r], shares['G'][r]
        out[r] = dict(S=single, G=grouped,
                      held=mt._finite(single) and mt._finite(grouped) and grouped >= CUT_SHARE_FLOOR * single)
    return out


def decide(unanswered, main, shares):
    """The number of the first reading whose condition holds; a figure that is not a number meets no bar."""
    gain, (low, high) = main['difference'], main['interval']
    if any(unanswered[arm][r] > UNANSWERED_BAR for arm in ARMS for r in READERS):
        return 1
    if (mt._finite(gain) and gain >= GAIN_BAR and mt._finite(low) and low > 0
            and all(x['held'] for x in cut_floor(shares).values())):
        return 2
    return 3 if mt._finite(high) and high < RULED_OUT_BAR else 4


def leads_to(number, kappas):
    """``kappas``: those of the sentences' moves in G and S on the main figure's paragraphs."""
    if number == 3:
        return NOT_USED
    g, s = kappas['G'], kappas['S']
    return PAGE if number == 2 and mt._finite(g) and mt._finite(s) and g >= s else PLANNER


def unanswered_of(paragraphs):
    total = sum(p['sentences'] for p in paragraphs)
    return {arm: {r: sum(p[arm][r].count(None) for p in paragraphs) / total if total else None for r in READERS}
            for arm in ARMS}


def single_runs(paragraphs):
    """One-sentence runs between two runs of one other move, per arm and reader (MV-24's count)."""
    sizes = [[p['sentences']] for p in paragraphs]
    return {arm: {r: mw.single_runs([p[arm][r] for p in paragraphs], sizes)['inside_one_paragraph'] for r in READERS}
            for arm in ARMS}


def against_mv26(paragraphs):
    """Per reader, kappa on cut or not between its S here and its S in MV-26, on the gaps answered in both."""
    out = {}
    for r in READERS:
        pairs = [(p['doc'], here, there) for p in paragraphs if p['before']
                 for here, there in zip(cuts(p['S'][r]), cuts(p['before'][r]), strict=True)
                 if None not in (here, there)]
        out[r] = dict(gaps=len(pairs), documents=len({doc for doc, _, _ in pairs}),
                      kappa=base._number(mi.kappa([x for _, x, _ in pairs], [x for _, _, x in pairs])))
    return out


def without_document(gaps):
    kept, out = base._answered(gaps, ARMS), []
    for number, doc in enumerate(sorted({g['doc'] for g in kept}), 1):
        rest = [g for g in kept if g['doc'] != doc]
        of = lambda arm: mi.kappa(*([g[arm][i] for g in rest] for i in range(2)))
        out.append(dict(document=number, gaps=len(rest), difference=base._number(of('G') - of('S'))))
    return out


def summarize(rows, labels):
    paragraphs = paragraphs_of(rows, labels)
    answered = [p for p in paragraphs if not any(None in p[arm][r] for arm in ARMS for r in READERS)]
    gaps = gaps_of(paragraphs)
    main, table, unanswered = figure(gaps), cut_table(gaps), unanswered_of(paragraphs)
    shares = {arm: table[arm]['share'] for arm in ARMS}
    moves = base.difference([dict(doc=p['doc'], **{arm: (p[arm]['M'][k], p[arm]['D'][k]) for arm in ARMS})
                             for p in paragraphs for k in range(p['sentences'])], 'G', 'S')
    by_length = {name: [p for p in paragraphs if p['sentences'] in sizes] for name, sizes in LENGTHS.items()}
    number = decide(unanswered, main, shares)
    return dict(number=number, reading=READINGS[number - 1], qualifier=QUALIFIER,
                leads_to=leads_to(number, moves['kappa']),
                order='the D-023 audit comes before this reading is reported', unanswered_share=unanswered,
                figure=main, cut_share_floor=cut_floor(shares),
                beside=dict(moves=moves, cuts=table, group_ends=figure(gaps_of(paragraphs, ends=True)),
                            one_sentence_runs=single_runs(answered), against_mv26=against_mv26(paragraphs),
                            by_length={name: figure(gaps_of(ps)) for name, ps in by_length.items()},
                            without_document=without_document(gaps),
                            unanswered_by_length={name: unanswered_of(ps) for name, ps in by_length.items()}))


# --- MV-26's machinery with this row's plan -----------------------------------------------------------------------

def _publish(path, value):
    value['row'] = 'MV-28'  # the shared read names its own row; set before the one write, as MV-27 does
    mt._publish(path, value)


base = budget._private_module(ms)
engine = base.engine  # private to ``base``, with its rule that in S a line outside the items asked for is no answer


class _Zones(base._Zones):
    """The sender's ``moves_zones``, which reads a reply of arm G as groups."""
    @staticmethod
    def parse_labels(reply, n, names):
        return (parse_groups if isinstance(reply, GroupReply) else base._Zones.parse_labels)(reply, n, names)


base.GATE, base.ARMS, base.SEEDS, base.DRAWS = GATE, ARMS, SEEDS, DRAWS
base._build, base._module_hash, base.summarize = _build, _module_hash, summarize
engine.GATE, engine.CAPS, engine.SMOKE_CAPS = GATE, CAPS, SMOKE_CAPS
engine._build, engine._module_hash, engine._publish = _build, _module_hash, _publish
engine.mz, engine.tp = _Zones(), _Providers()


def freeze(root=ROOT, out=OUT):
    return engine.freeze(root, out)


def run(stage, root=ROOT, out=OUT, record_root=preregistration.DEFAULT_ROOT, *, sleep=time.sleep):
    return base.run(stage, root, out, record_root, sleep=sleep)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    stages = parser.add_subparsers(dest='stage', required=True)
    for name in ('freeze', *engine.STAGES, 'read'):
        stages.add_parser(name)
    stage = parser.parse_args(argv).stage
    if stage == 'freeze':
        snapshot = freeze()
        result = {k: snapshot[k] for k in ('population', 'mv26_asked', 'first_requests', 'jobs', 'caps')} | {
            'freeze_sha256': mz.ec.sha256(OUT/'freeze.json')}
    else:
        result = run(stage)
        if result.get('stop', '').startswith('waiting:'):
            raise SystemExit(result['stop'])
        if stage == 'read':
            result = {k: result[k] for k in ('number', 'reading', 'qualifier', 'figure', 'cut_share_floor',
                                             'leads_to', 'order')}
    print(json.dumps(result, indent=2, allow_nan=False))
    return 2 if result.get('complete') is False else 0


if __name__ == '__main__':
    raise SystemExit(main())
