"""MV-27: do readers agree more when the line between report, describe and conclude is redrawn (D-084)?

The rule is frozen in row MV-27 of ``docs/todo-09-corpus.md``. Caller: its own command line, unwired by design until
step 2 runs it::

    python -m experiments.move_line {freeze,smoke,cloud,read}

``freeze`` makes no request and runs before the record is reviewed. The other stages refuse until the confirmed
record stands on ``origin/main`` as it stands here. Labels are those of language models.

MV-26's checks, sender, journal and reader of the journal run here from a private instance of ``move_segments`` with
this row's plan, arms, seeds and caps, so the pinned modules and their callers stay as they are.

Memory: section texts are read one document at a time; the drawn sections' text and prompts are held.

Points the row leaves open, settled here before any request:

- The attempts of a job are its replies. A request lost in transport counts toward the cap and not toward the three,
  and three losses in a row stop the pass to be resumed, as in MV-20 and MV-26.
- "A job without an outcome" is one whose three attempts gave no full answer: all its sentences are unanswered. While a
  job has not been tried to its end (a stop, a reached cap), ``read`` refuses.
- The smoke's ceiling of four requests is for both readers together. A smoke that reaches it stops for the planner.
- The share floor of reading (2) is taken over the sentences that reader answered in that arm, whatever the other reader
  or arm did. A move the reader never used in O cannot fall below half of that.
- Beside: the splits, the kappas and the agreement per move rest on the main figure's sentences, the shares on those of
  the share floor, and a reader's changed sentences on those it answered in both arms. The figure without one document
  is a point figure, the documents numbered from 1 in the main figure's order.
"""
import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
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

GATE = 'move_line'
ROOT, OUT = ms.ROOT, ms.OUT.with_name('mv27-r313')
READERS = ms.READERS
ARMS = ('O', 'N')  # the inventory as it is, the redrawn line
SEEDS = dict(draw=27001, order=27002, interval=27003)
PER_DOCUMENT, DRAWS = 5, 2000
SQ06_SHA256 = ms.SQ06_SHA256
MV26_SHA256 = '31eefb172e713087787a2ed12fb9d066bb228a9b7dedb611d73e0e0649b63355'
# What the row states; a freeze of anything else would not be the row's.
MV26_POPULATION = dict(sections=776, documents=37)
POPULATION = dict(sections=687, documents=22, drawn=76, sentences=1531)
JOBS, STOP_REQUESTS = dict(M=674, D=378), 1100
CAPS, SMOKE_CAPS = {'cloud': 1400}, {'cloud': 4}
UNANSWERED_BAR, GAIN_BAR, SHARE_FLOOR, RULED_OUT_BAR = .10, .03, .5, .05
# The row's replacements in N, word for word: (definition, "Not:" clause) and the steps of the decision procedure.
DEFINITIONS = {
    'report': (
        'States something that happened, was done, or was observed or measured at a particular time or in a particular '
        'case: an event, an action, a measurement or a result.',
        'What holds in general or as a standing state, even when it carries a number (describe), or a claim that '
        "carries the writer's own assessment (conclude)."),
    'describe': (
        'Says what something is, how it is made up, how it is done, or what holds in general or as a standing state: '
        'definitions, set-ups, procedures, settings, standing facts and figures.',
        'Saying why or how something comes about (explain), or one particular event, action, measurement or result '
        '(report).'),
    'conclude': (
        "States the writer's own assessment, which a reader could dispute: a judgment, evaluation, interpretation, "
        'emphasis, summary or recommendation of what should be done.',
        'A reason given for it (explain), evidence for it (support), or an event, result or standing fact given '
        'without an assessment, however striking (report or describe).')}
STEPS = {
    5: "Does it state the writer's own assessment, which a reader could dispute: a judgment, an interpretation, a "
       'summary or a recommendation? Then conclude.',
    7: 'Does it state something that happened, was done, or was observed or measured at a particular time or in a '
       'particular case, and not what holds in general or as a standing state? Then report.',
    8: 'Does it say what something is, how it is made up or done, or what holds in general or as a standing state, '
       'with or without figures? Then describe.'}
PAIRS = (('describe', 'report'), ('conclude', 'report'))
QUALIFIER = 'on labels of two language models, 76 sections of 22 documents, no expert or operator judgment'
READINGS = ('the readers do not answer steadily',
            'the redrawn line makes the readers agree more',
            'the redrawn line does not help by 0.05 or more; a smaller gain is not excluded',
            'cannot tell at this size')
LEADS_TO = ('the planner decides',
            "the redrawn wording is proposed as the inventory's, with one row that rebuilds the operator's page with "
            'it after a D-023 audit; nothing changes before that row',
            'the wording stays and this line is not redrawn again; the next row shows a split between two moves as a '
            'split instead of hiding it',
            'the planner decides')


# --- draw and inventories -----------------------------------------------------------------------------------------

def population(left, drawn):
    """MV-26's eligible sections per document less the ones it drew."""
    drawn = set(map(tuple, drawn))
    if not drawn <= {key for keys in left.values() for key in keys}:
        raise SystemExit('refused: the MV-26 draw is not from this population')
    rest = {doc: [key for key in keys if key not in drawn] for doc, keys in left.items()}
    return {doc: keys for doc, keys in rest.items() if keys}


def draw(left):
    rng = np.random.default_rng(SEEDS['draw'])
    return [left[doc][i] for doc in sorted(left) for i in rng.permutation(len(left[doc]))[:PER_DOCUMENT]]


def redrawn(inventory):
    """The inventory of arm N: a copy with the row's three definitions and three steps."""
    out = copy.deepcopy(inventory)
    moves = {m['name']: m for m in out['moves']}
    ends = {5: 'conclude', 7: 'report', 8: 'describe'}
    if not set(DEFINITIONS) <= set(moves) or any(
            not out['procedure'][step - 1].endswith(f'Then {name}.') for step, name in ends.items()):
        raise SystemExit('refused: the inventory has not the moves and steps the row replaces')
    for name, (definition, is_not) in DEFINITIONS.items():
        moves[name].update(definition=definition, **{'not': is_not})
    for step, text in STEPS.items():
        out['procedure'][step - 1] = text
    return out


# --- plan ---------------------------------------------------------------------------------------------------------

def _module_hash():
    return mz.ec.sha256(__file__)


def _pinned(path, digest, name):
    if mz.ec.sha256(path) != digest:
        raise SystemExit(f'refused: the {name} freeze differs from its record')
    return json.loads(path.read_bytes())


def _build(root):
    source = root/'moves/zones2-r313'
    sq06 = _pinned(root/'moves/sq06-r313/freeze.json', SQ06_SHA256, 'SQ-06')
    mv26 = _pinned(root/'moves/mv26-r313/freeze.json', MV26_SHA256, 'MV-26')
    record, f, sections, paths = mz._stage_setup(root, source, None, mz.GATE_2)
    first = json.loads(paths['mv10_freeze'].read_bytes())
    spent = {tuple(k) for old in (first, f) for part in ('development', 'main', 'reread') for k in old[part]}
    _, mv20 = mt._draw(sections, (first, f))  # stops unless the eligible sections are MV-20's 918
    before = ms.pool(sections, spent, mv20, sq06['draw'])
    ms._same('MV-26 population', dict(sections=sum(map(len, before.values())), documents=len(before)),
             MV26_POPULATION)
    left = population(before, mv26['drawn'])
    drawn = draw(left)
    ms._same('population', dict(sections=sum(map(len, left.values())), documents=len(left), drawn=len(drawn),
                                sentences=sum(len(sections[k]['sentences']) for k in drawn)), POPULATION)

    smoke = tuple(f['development'][0])
    views = mz.section_views(root, record, sections, [*drawn, smoke])
    for key, view in views.items():
        if sum(len(p['frame']) for p in view['paragraphs']) != len(sections[key]['sentences']):
            raise SystemExit('refused: a section has another number of sentences than its paragraphs')
    rng = np.random.default_rng(SEEDS['order'])
    asked = [dict(section=list(key), sentences=len(sections[key]['sentences']),
                  order=[ARMS[i] for i in rng.permutation(len(ARMS))]) for key in drawn]

    inventory = json.loads(paths['inventory'].read_bytes())
    names = [m['name'] for m in inventory['moves']]
    if tuple(names) != mw.MOVES:
        raise SystemExit('refused: the inventory differs')
    rendered = dict(O=mi.render_inventory(inventory), N=mi.render_inventory(redrawn(inventory)))

    def jobs_of(key, arm, reader):
        return [base.Job(key, chunk, mt._prompt(views[key], chunk, rendered[arm], reader), arm)
                for chunk in mz.chunks(len(sections[key]['sentences']), mz.LIMITS[READERS[reader]][0])]

    jobs = {f'smoke_{r}': jobs_of(smoke, 'N', r)[:1] for r in READERS} | {
        r: [job for s in asked for arm in s['order'] for job in jobs_of(tuple(s['section']), arm, r)]
        for r in READERS}
    planned = {r: len(jobs[r]) for r in READERS}
    if sum(planned.values()) > STOP_REQUESTS:
        raise SystemExit(f'stopped: {sum(planned.values())} first requests pass {STOP_REQUESTS}')
    ms._same('first request', planned, JOBS)

    modules = (ms, mw, mt, mo, mp, mz, mi, mv18, budget, mt.LOCAL, tp, membership, annotation_sample,
               epistemic_frame, placement_recovery)
    inputs = {k: mz.record_input(record, k, root)[1] for k in paths}
    inputs |= dict(mv16_freeze=mz.ec.sha256(source/'freeze.json'), sq06_freeze=SQ06_SHA256, mv26_freeze=MV26_SHA256)
    snapshot = dict(
        row='MV-27', module_sha256=_module_hash(),
        reused_sha256={Path(m.__file__).name: mz.ec.sha256(m.__file__) for m in modules}, inputs_sha256=inputs,
        mv16_record_sha256=f['record_sha256'], population=dict(POPULATION), sections=asked, smoke=list(smoke),
        inventories_sha256={arm: hashlib.sha256(text.encode()).hexdigest() for arm, text in rendered.items()},
        first_requests=sum(planned.values()), first_requests_stop=STOP_REQUESTS,
        jobs={a: len(js) for a, js in jobs.items()}, prompts_sha256={a: mt._digest(js) for a, js in jobs.items()},
        cloud={p: dict(model=tp.PROVIDERS[p][2], temperature=0, max_tokens=tp.MAX_TOKENS, timeout=120,
                       reasoning=tp._REASONING_OFF[p]) | mz.SETTINGS_2[p] for p in READERS.values()},
        chunks={r: mz.LIMITS[p][0] for r, p in READERS.items()}, attempts=mz.ATTEMPTS, caps=dict(CAPS),
        smoke_caps=dict(SMOKE_CAPS), draws=DRAWS, seeds=dict(SEEDS),
        bars=dict(unanswered=UNANSWERED_BAR, gain=GAIN_BAR, share_floor=SHARE_FLOOR, ruled_out=RULED_OUT_BAR))
    return mt.Plan(snapshot, jobs, asked, names, record)


# --- reading ------------------------------------------------------------------------------------------------------

def rows_of(sections, labels):
    """One row per sentence: raw document id and, per arm, the labels of M and D. ``labels[arm][reader]`` holds one
    list per section."""
    rows = []
    for i, s in enumerate(sections):
        pairs = {arm: list(zip(*(labels[arm][r][i] for r in READERS), strict=True)) for arm in ARMS}
        rows += [dict(doc=s['section'][0], **{arm: pairs[arm][k] for arm in ARMS}) for k in range(s['sentences'])]
    return rows


def figure(rows):
    """kappa(N) minus kappa(O) on the sentences both readers answered in both arms, with its document bootstrap."""
    return base.difference(rows, 'N', 'O')


def shares_of(rows):
    """Per arm and reader, each move's share of the sentences that reader answered in that arm."""
    out = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for i, r in enumerate(READERS):
            votes = Counter(row[arm][i] for row in rows if row[arm][i] is not None)
            out[arm][r] = {m: votes[m] / votes.total() if votes else None for m in (*mw.MOVES, mi.OTHER)}
    return out


def share_floor(shares):
    """Per reader and redrawn move: its shares and whether N keeps at least half of O's."""
    out = {r: {} for r in READERS}
    for r in READERS:
        for move in DEFINITIONS:
            old, new = (shares[arm][r][move] for arm in ARMS)
            out[r][move] = dict(O=old, N=new, held=mt._finite(old) and mt._finite(new) and new >= SHARE_FLOOR * old)
    return out


def decide(unanswered, main, shares):
    """The number of the first reading whose condition holds; a figure that is not a number meets no bar."""
    gain, (low, high) = main['difference'], main['interval']
    if any(unanswered[arm][r] > UNANSWERED_BAR for arm in ARMS for r in READERS):
        return 1
    if (mt._finite(gain) and gain >= GAIN_BAR and mt._finite(low) and low > 0
            and all(x['held'] for of in share_floor(shares).values() for x in of.values())):
        return 2
    return 3 if mt._finite(high) and high < RULED_OUT_BAR else 4


def changed(rows, i):
    """Which moves reader ``i``'s sentences leave and enter from O to N."""
    both = [(r['O'][i], r['N'][i]) for r in rows if None not in (r['O'][i], r['N'][i])]
    moved = [(old, new) for old, new in both if old != new]
    count = lambda values: dict(sorted(Counter(values).items()))
    return dict(sentences=len(both), changed=len(moved), leave=count(old for old, _ in moved),
                enter=count(new for _, new in moved), moves=count(f'{old} to {new}' for old, new in moved))


def beside(rows, main):
    kept = base._answered(rows, ARMS)
    split = lambda arm, pair: sum(set(r[arm]) == set(pair) for r in kept)
    merged = lambda i: ['report' if r['O'][i] == 'describe' else r['O'][i] for r in kept]
    without = []
    for number, doc in enumerate(sorted({r['doc'] for r in kept}), 1):
        rest = [r for r in kept if r['doc'] != doc]
        of = lambda arm: mi.kappa(*([r[arm][i] for r in rest] for i in range(2)))
        without.append(dict(document=number, sentences=len(rest), difference=base._number(of('N') - of('O'))))
    return dict(
        splits={arm: {', '.join(pair): dict(sentences=split(arm, pair),
                                            share=split(arm, pair) / len(kept) if kept else None)
                      for pair in PAIRS} for arm in ARMS},
        kappa=main['kappa'] | {'O, report and describe as one move': base._number(mi.kappa(merged(0), merged(1)))},
        per_move=base.per_move(rows), changed={r: changed(rows, i) for i, r in enumerate(READERS)},
        without_document=without)


def summarize(sections, labels):
    rows = rows_of(sections, labels)
    unanswered = {arm: {r: sum(row[arm][i] is None for row in rows) / len(rows) for i, r in enumerate(READERS)}
                  for arm in ARMS}
    main, shares = figure(rows), shares_of(rows)
    number = decide(unanswered, main, shares)
    return dict(number=number, reading=READINGS[number - 1], qualifier=QUALIFIER, leads_to=LEADS_TO[number - 1],
                order='the D-023 audit comes before this reading is reported', unanswered_share=unanswered,
                figure=main, share_floor=share_floor(shares), shares=shares, beside=beside(rows, main))


# --- MV-26's machinery with this row's plan -----------------------------------------------------------------------

def _publish(path, value):
    value['row'] = 'MV-27'  # the shared read names its own row; set before the one write, as MV-19 does
    mt._publish(path, value)


base = budget._private_module(ms)
engine = base.engine  # private to ``base``, with its rule that a line outside the items asked for is no answer
base.GATE, base.ARMS, base.SEEDS, base.DRAWS = GATE, ARMS, SEEDS, DRAWS
base._build, base._module_hash, base.summarize = _build, _module_hash, summarize
engine.GATE, engine.CAPS, engine.SMOKE_CAPS = GATE, CAPS, SMOKE_CAPS
engine._build, engine._module_hash, engine._publish = _build, _module_hash, _publish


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
        result = {k: snapshot[k] for k in ('population', 'first_requests', 'jobs', 'caps')} | {
            'freeze_sha256': mz.ec.sha256(OUT/'freeze.json')}
    else:
        result = run(stage)
        if result.get('stop', '').startswith('waiting:'):
            raise SystemExit(result['stop'])
        if stage == 'read':
            result = {k: result[k] for k in ('number', 'reading', 'qualifier', 'figure', 'share_floor', 'leads_to',
                                             'order')}
    print(json.dumps(result, indent=2, allow_nan=False))
    return 2 if result.get('complete') is False else 0


if __name__ == '__main__':
    raise SystemExit(main())
