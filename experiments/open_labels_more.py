"""MV-56: do the open labels of further sections say anything the first 3,007 sentences did not (D-107, D-098)?

The rule is frozen in row MV-56 of ``docs/todo-09-corpus.md``. Caller: its own command line, unwired by design (a
discovery run) until lane R313/A334 runs it::

    python -m experiments.open_labels_more freeze
    python -m experiments.open_labels_more smoke {L,D}       # L under its own lease, D under none
    python -m experiments.open_labels_more annotate {L,D}
    python -m experiments.open_labels_more read              # part 1
    python -m experiments.open_labels_more place             # part 2, under a lease on MV-41's G1, after its seal

**Part 1** is MV-40's module run from a private instance, so that its file, record and folder stay as they are: the
same prompt, readers L and D, request shape, reply rules, caps, figures and readings, on the stretches that follow
MV-40's stop in its frozen order of the discovery half. E is never asked: a reader that is not in is not replaced, and
then there are counts and no reading. The card rule is D-103's.

**Part 2** places the new answers in MV-41's sealed codebook with ``open_codebook_keyed``'s own maker G1, PLACE prompts,
drawn order, tries and bars, in a journal of its own (``<out>/place``). It refuses until the seal's hashes stand under
docs/ of origin/main. Nothing of MV-41 is written or changed. ``stability.json`` is private: it lists the answers that
fit no entry, by their phrase, for whoever the planner names after MV-42 is frozen. No stage prints a phrase or a name.

Points the row leaves open, settled here before any request:

- A stretch is left out if its section is in the draw of a row frozen since MV-40 (``FREEZES``). The rest keep their
  order.
- D's estimate and cap are MV-40's rule on this sample. ``LINE_USD`` holds what the other rows of the line have spent or
  may need; the freeze, and with it every later stage, refuses if their sum with this row's cap passes 18 USD.
- The difference of part 2 is taken over the new sample's documents alone, on both sides, since the new stretches come
  from fewer documents than MV-41's. MV-41's share over all its documents stands beside it.
- The b half is compared only if MV-41 sealed marks, and nothing is compared if the readers or the parts that stand
  differ.

Memory: as ``open_labels`` (one document's text at a time, then the text of the drawn sections); part 2 holds both
samples' answers, under 5 MB, and no vector.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np

from experiments import move_segments as ms
from experiments import moves_reader_budget as budget
from experiments import moves_reader_local as mv18
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import open_codebook_keyed as keyed
from experiments import open_labels as ol
from experiments import preregistration

GATE, ROW = 'open_labels_more', 'MV-56'
ROOT, OUT, STABILITY = ol.ROOT, ol.OUT.with_name('mv56-r313'), 'stability.json'
ALIASES = {'L': ol.ALIASES['L']}
READERS = {x: ol.READERS[x] for x in ('L', ol.PAID)}
FREEZES = {  # MV-40's, then those of the rows frozen since that drew sections of their own
    'mv40-r313': 'dcb842787fd07815689e31095e7984c8f64a74a64ef4621620661181f7bc2588',
    'mv37-r313': 'f888cc808ab1acbfbeee71c78509c550f5afafb42e029cb4d46798f99932f1c3',
    'mv51-r313': 'ddfb82c7a765c1d73c200b820a0658df1f0eb492f41f20233eb0a4feb714bddd'}
MV40_RESULTS = ol.OUT/'results.json'
MV40_RESULTS_SHA256 = '11732f95f9db635a7f72b374e9da7bc61dae775a511595ba78087c2fb16d449b'
TARGET = 2000
# What the row states; a freeze of anything else would not be the row's.
POPULATION = {k: ol.POPULATION[k] for k in ('mapped', 'earlier_sections', 'pool', 'too_long', 'longest_kept')} | dict(
    discovery=dict(stretches=124, sentences=2006, sections=95, documents=15, areas=5, smallest_area=360,
                   largest_area=535, largest_document=.133, sentences_of_sections_over_40=1388, sections_of_5_to_9=34))
JOBS = 245
BEYOND = dict(
    beyond_its_stop=dict(stretches=998, sentences=12735, sections=859),
    drawn_since_by_another_row={'mv37-r313': dict(stretches=4, sentences=81, sections=2),
                                'mv51-r313': dict(stretches=0, sentences=0, sections=0)},
    documents_with_a_stretch_left=15, from_sections_mv40_read=dict(stretches=50, sentences=1007, sections=28),
    from_documents_mv40_read=dict(stretches=124, sentences=2006, sections=95),
    left_after_this_row=dict(stretches=870, sentences=10648, sections=783))
QUALIFIER = ("15 documents of five of the seven areas, all of them among MV-40's 33, 69 % of the sentences from sections "
             'of over 40 sentences, no expert or operator judgment')
LEADS_TO = ('the planner decides', 'the planner decides', 'part 2 of this row, once MV-41 has sealed its codebook')
MOST_USD = 18.
LINE_USD = {'MV-40, spent': .59, 'MV-41, the cap of G3': .15, 'MV-42, the cap its review reckoned': 5.20,
            'MV-44, a rough figure': 7.10}

MARGIN, SEED_2, DRAWS = .05, 56001, 2000
READINGS_2 = ('not decided: the new answers could not be placed',
              'the codebook leaves more of the new answers without a place than of its own',
              'the codebook has a place for the new answers about as often as for its own',
              'cannot tell at this size')
LEADS_TO_2 = ('the planner decides',
              "the planner is told before MV-43's page is made, and decides on a row that looks at the answers without "
              'a place; no sealed entry and no candidate of MV-42 changes',
              'MV-43 and MV-44 go on with no further open reading of this half for this reason',
              'the planner decides; this sample is not read again for it')
QUALIFIER_2 = ("placed by one local language model, the one that placed MV-41's answers; 15 documents, all of them read "
               'for the codebook too; no expert or operator judgment')


# --- part 1: a private instance of MV-40's module -----------------------------------------------------------------

own = budget._private_module(ol)
own.GATE, own.OUT, own.ALIASES, own.READERS = GATE, OUT, ALIASES, READERS
own.TARGETS, own.POPULATION, own.JOBS, own.SPENT_BEFORE = dict(discovery=TARGET), POPULATION, JOBS, 0
own.QUALIFIER, own.LEADS_TO = QUALIFIER, LEADS_TO
own.calls_e = lambda parts: False
own.CLIENTS['L'].card_of = keyed.card_of
own._module_hash = lambda: mz.ec.sha256(__file__)
_parent_build, _parent_reused, _parent_summarize = own._build, own._reused, own.summarize
own._reused = lambda: _parent_reused() | {
    Path(m.__file__).name: mz.ec.sha256(m.__file__) for m in (ol, keyed.oc, keyed)}


def _freeze_of(root, name):
    path = root/'moves'/name/'freeze.json'
    if mz.ec.sha256(path) != FREEZES[name]:
        raise SystemExit(f'refused: the freeze of {name} is another than the one this row rests on')
    return json.loads(path.read_bytes())


def _size(its):
    return dict(stretches=len(its), sentences=sum(end - start for _, start, end in its),
                sections=len({key for key, _, _ in its}))


def _further(root, orders):
    """(what of MV-40's discovery order this row may draw, in that order; the counts of what it left out or shares)."""
    held = _freeze_of(root, 'mv40-r313')
    if {key[0] for key, _, _ in orders['discovery']} & {key[0] for key, _, _ in orders['test']}:
        raise SystemExit('refused: a document is in both halves')
    for half, order in orders.items():
        if order != [(tuple(x['section']), x['start'], x['end']) for x in held[half]['order']]:
            raise SystemExit(f"refused: the order of {half} is not MV-40's")
    stop = held['discovery']['drawn']
    read, rest, since = orders['discovery'][:stop], orders['discovery'][stop:], {}
    beyond = dict(beyond_its_stop=_size(rest))
    for name in FREEZES:
        if name != 'mv40-r313':
            its = {tuple(x['section']) for x in _freeze_of(root, name)['sections']}
            since[name] = _size([x for x in rest if x[0] in its])
            rest = [x for x in rest if x[0] not in its]
    now = own.drawn(rest, own.TARGETS['discovery'])
    sections, documents = {key for key, _, _ in read}, {key[0] for key, _, _ in read}
    return rest, beyond | dict(
        drawn_since_by_another_row=since, documents_with_a_stretch_left=len({key[0] for key, _, _ in rest}),
        from_sections_mv40_read=_size([x for x in now if x[0] in sections]),
        from_documents_mv40_read=_size([x for x in now if x[0][0] in documents]),
        left_after_this_row=_size(rest[len(now):]))


def line_usd(cap):
    """What the line may come to with this row's cap (D-094)."""
    total = sum(LINE_USD.values()) + cap
    if total > MOST_USD:
        raise SystemExit(f'refused: the line could come to {total:.2f} USD, over {MOST_USD:.0f} (D-094)')
    return LINE_USD | dict(this_row=cap, sum=total, most=MOST_USD)


def _build(root):
    beyond = {}

    def orders(*given):
        rest, counts = _further(root, ol.orders(*given))
        beyond.update(counts)
        return dict(discovery=rest)
    own.orders = orders
    plan = _parent_build(root)
    ms._same('beyond the stop', beyond, BEYOND)
    record = preregistration.DEFAULT_ROOT/f'{keyed.GATE}.json'
    plan.snapshot = json.loads(json.dumps(plan.snapshot | dict(
        row=ROW, freezes_sha256=FREEZES, mv40_results_sha256=MV40_RESULTS_SHA256, beyond_mv40=beyond,
        mv41=dict(record_sha256=mz.ec.sha256(record), freeze_sha256=json.loads(record.read_bytes())['freeze_sha256']),
        line_usd=line_usd(plan.snapshot['estimate']['cap_usd']), qualifier=QUALIFIER, leads_to=LEADS_TO,
        part_2=dict(placer=keyed.MAKERS[keyed.PLACER], margin=MARGIN, unplaced=keyed.oc.UNPLACED_BAR, seed=SEED_2,
                    draws=DRAWS, readings=READINGS_2, leads_to=LEADS_TO_2, qualifier=QUALIFIER_2))))
    return plan


def _summarize(rows, answers):
    """MV-40's figures and readings on this sample, with those of its own sample beside them."""
    if mz.ec.sha256(MV40_RESULTS) != MV40_RESULTS_SHA256:
        raise SystemExit("refused: MV-40's results are not the audited ones")
    held = json.loads(MV40_RESULTS.read_bytes())
    return _parent_summarize(rows, answers) | dict(row=ROW, beside_mv40=dict(
        number=held['number'], reading=held['reading'],
        annotators={x: its['all'] for x, its in held['annotators'].items()}))


own._build, own.summarize = _build, _summarize


def freeze(root=ROOT, out=OUT):
    return own.freeze(root, out)


# --- part 2: the new answers in MV-41's sealed codebook -----------------------------------------------------------

def _held(sections, answers, readers, b_from):
    """The answers in the form of MV-41's ``groups.json``, as far as placing needs it."""
    listed = keyed.book.answers_of(answers, b_from)
    return dict(sentences=[dict(section=list(s)) for s in sections], answers=listed, readers=readers, b_from=b_from,
                b_lines={x: [i for i, b in enumerate(answers[x][1]) if b is not None] for x in b_from},
                wordings={h: keyed.book.wordings(x['raw'] for x in its) for h, its in listed.items()})


def sample(plan, digest, out):
    """Part 1's answers, from its journals."""
    result = json.loads((out/'results.json').read_bytes())
    answers = {x['reader']: own._collected(own._Labels(out, digest, x['reader']), 'corpus', x['reader'], plan.jobs)
               for x in result['readers']}
    return _held([job.section for job in plan.jobs for _ in range(*job.chunk)], answers, result['readers'],
                 [] if 'for a only' in result['reading'] else [x['reader'] for x in result['readers']
                                                               if 'b' in x['parts']])


def _tallies(held, outcome, half):
    """{document: [answers that fit no entry, answers placed or fitting none]}, unplaced ones left out as in MV-41."""
    out = defaultdict(lambda: [0, 0])
    for x in held['answers'][half]:
        kinds = keyed.book._stands(outcome, held['b_from'], half, x)[1]
        if kinds is not None:
            its = out[held['sentences'][x['sentence']]['section'][0]]
            its[0] += kinds == ()
            its[1] += 1
    return dict(out)


def difference(new, old):
    """The share that fits none, new less MV-41's on the new sample's documents; whole documents resampled."""
    docs = sorted(new)
    n, o = (np.array([its.get(d, [0, 0]) for d in docs], float) for its in (new, old))

    def shares(at):
        with np.errstate(invalid='ignore', divide='ignore'):
            a, b = (x[at].sum(-2) for x in (n, o))
            return a[..., 0] / a[..., 1], b[..., 0] / b[..., 1]
    a, b = shares(np.arange(len(docs)))
    x, y = shares(np.random.default_rng(SEED_2).integers(0, len(docs), size=(DRAWS, len(docs))))
    each = (x - y)[np.isfinite(x - y)]
    low, high = np.percentile(each, [2.5, 97.5]) if len(each) else (math.nan, math.nan)
    return dict(new=float(a), mv41_same_documents=float(b), difference=float(a - b), interval=[float(low), float(high)],
                documents=len(docs), resamples_left_out=DRAWS - len(each))


def stability_reading(unplaced, d, low, high):
    """The number of the first reading of part 2 that holds."""
    if unplaced is None or unplaced > keyed.oc.UNPLACED_BAR or not all(map(math.isfinite, (d, low, high))):
        return 1
    return 2 if d >= MARGIN and low > 0 else 3 if high < MARGIN else 4


def _mv41(root, record_root, plan):
    """(the sealed codebook, its seal, MV-41's answers, their places), from its journal; nothing is asked."""
    book = keyed.book
    _, digest = book._own._confirmed(root, keyed.OUT, record_root)
    if digest != plan.snapshot['mv41']['freeze_sha256']:
        raise SystemExit('refused: MV-41 stands under another freeze than the one this row pins')
    sealed, seal = book._sealed(keyed.OUT, digest)
    if not all(book.recorded_on_main(seal[k]) for k in ('codebook_sha256', 'list_2_sha256')):
        raise SystemExit("refused: the seal's two hashes do not stand in a record on main")
    held = book._held(keyed.OUT)
    s = book.state_of(keyed.Run(keyed.OUT, digest), held)
    if json.loads(json.dumps(s.figures)) != seal['figures']:
        raise SystemExit("refused: MV-41's journal gives other figures than its seal")
    return sealed, seal, held, s.outcome


def place(root, out, record_root, env_file):
    plan, digest = own._confirmed(root, out, record_root)
    if (out/STABILITY).exists():
        raise SystemExit(f'refused: {STABILITY} exists')
    path = out/'results.json'
    first = json.loads(path.read_bytes()) if path.is_file() else {}
    if (first.get('number'), first.get('freeze_sha256')) != (3, digest):
        raise SystemExit('refused: part 1 has not given its third reading; the planner decides')
    book = keyed.book
    sealed, seal, old, old_outcome = _mv41(root, record_root, plan)
    new = sample(plan, digest, out)
    if any(new[k] != old[k] for k in ('readers', 'b_from')):
        raise SystemExit("refused: the readers or their parts are not MV-41's; the planner decides")
    halves = book.HALVES if sealed['marks_sealed'] else ('a',)
    categories = {h: [e for e in sealed['entries'] if e['kind'] == book.KIND[h]] for h in book.HALVES}
    phrases = {h: its if h in halves else [] for h, its in book._in_order(new['wordings']).items()}
    (out/'place').mkdir(mode=0o700, exist_ok=True)
    with mv18._exclusive(out/'place'):
        work = keyed.Run(out/'place', digest, book._PLACING, keyed.PLACER)
        work.reader = book._own._Reader(keyed.PLACER, env_file)
        try:
            outcome = book.placed(work, '', phrases, categories)
        except book._own._Capped as e:
            return dict(complete=False, requests=work.used(), stop=f'cap of {e}; no reading, the planner decides')
    if 'b' not in halves:
        new = new | dict(answers=new['answers'] | dict(b=[]))
    figures = book._figures(new['answers'], outcome, new['b_from'])
    result = dict(
        row=ROW, part=2, freeze_sha256=digest, codebook_sha256=seal['codebook_sha256'], qualifier=QUALIFIER_2,
        order='the D-023 audit comes before this reading is reported', marks_sealed=sealed['marks_sealed'],
        halves={h: _compared(figures[h], seal['figures'][h], _tallies(new, outcome, h), _tallies(old, old_outcome, h))
                for h in halves},
        entries=_entries(sealed, new, outcome), requests=work.used(), longest=book._longest(work, book._PLACING),
        replies={arm: x for arm, x in book.tally(work).items() if arm in book._PLACING},
        lease_ids=sorted({e['lease_id'] for e in work.events[book.NAME]}))
    none = [dict(half=h, reader=x['arm'], section=new['sentences'][x['sentence']]['section'], sentence=x['sentence'],
                 phrase=x['raw']) for h in halves for x in new['answers'][h]
            if book._stands(outcome, new['b_from'], h, x)[1] == ()]
    mt._publish(out/STABILITY, result | dict(fits_none=none))
    return dict(complete=True) | result


def _compared(now, then, new, old):
    got = difference(new, old)
    number = stability_reading(now['unplaced_share'], got['difference'], *got['interval'])
    return dict(number=number, reading=READINGS_2[number - 1], leads_to=LEADS_TO_2[number - 1],
                over_mv41s_bar=(now['fits_none_share'] or 0) > keyed.oc.NONE_BAR) | {
        k: None if isinstance(x, float) and not math.isfinite(x) else x for k, x in got.items()
        if k != 'interval'} | dict(interval=[x if math.isfinite(x) else None for x in got['interval']],
                                   mv41_whole=then['fits_none_share'], counts=now)


def _entries(sealed, new, outcome):
    """Each entry by its number: its mean share when sealed and here; it decides nothing."""
    role, marks = keyed.book.assign(new['answers'], outcome, new['b_from'])
    out = []
    for e in sealed['entries']:
        its = {k for k, r in role.items() if r == e['place']} if e['kind'] == 'role' else \
            {k for k, m in marks.items() if e['place'] in m}
        out.append(dict(number=e['number'], kind=e['kind'], sealed=e['mean_share'],
                        here=keyed.book._mean(keyed.book.shares(new, e['kind'], its))))
    return out


# --- stages -------------------------------------------------------------------------------------------------------

def run(stage, arm=None, root=ROOT, out=OUT, record_root=preregistration.DEFAULT_ROOT, env_file=None):
    if stage == 'place':
        return place(root, out, record_root, env_file)
    return own.run(stage, arm, root, out, record_root, env_file)


def main(argv=None):
    parser = argparse.ArgumentParser(description='MV-56: open labels of further sections; see the module docstring.')
    stages = parser.add_subparsers(dest='stage', required=True)
    for name in ('freeze', 'smoke', 'annotate', 'read', 'place'):
        sub = stages.add_parser(name)
        if name in ('smoke', 'annotate'):
            sub.add_argument('arm', choices=tuple(READERS))
        if name in ('smoke', 'annotate', 'place'):
            sub.add_argument('--env-file', type=Path, help="the file with the reader's key")
    args = parser.parse_args(argv)
    if args.stage == 'freeze':
        snapshot = freeze()
        result = {k: snapshot[k] for k in ('population', 'beyond_mv40', 'words', 'first_requests', 'estimate',
                                           'line_usd', 'beginnings', 'cap')} | {
            'freeze_sha256': mz.ec.sha256(OUT/'freeze.json')}
    else:
        result = run(args.stage, getattr(args, 'arm', None), env_file=getattr(args, 'env_file', None))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 2 if result.get('complete') is False else 0


if __name__ == '__main__':
    raise SystemExit(main())
