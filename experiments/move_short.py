"""MV-51: does the local reader answer steadily in very short sections, and do its labels there survive a reload?

The rule is frozen in row MV-51 of ``docs/todo-09-corpus.md``. Caller: its own command line, unwired by design until
step 2 runs it::

    python -m experiments.move_short freeze
    python -m experiments.move_short smoke
    python -m experiments.move_short local {1,3}      (1: passes 1 and 2 at once; 3: pass 3, its own lease)
    python -m experiments.move_short read

A private instance of MV-37's module (``move_reports``) does the sending: its journal, lease check, load numbers,
caps and smoke, on another population and without its cloud readers. The module on disk is unchanged. ``freeze`` makes
no request; every other stage refuses until the confirmed record stands on ``origin/main``. ``read`` also refuses
until row MV-42 is ticked there (D-101 item 1): no label of this row is opened before. The card rule is D-103's, in
this module's own client.

Memory: the text of the drawn sections (about 83,000 words) is held, a prompt is built when it is sent or hashed. The
journal is appended and flushed per request.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from experiments import move_reports as mr
from experiments import moves_reader_budget as budget
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import open_labels as ol
from experiments import preregistration

GATE = 'move_short'
ROOT, OUT = mt.ROOT, mt.OUT.with_name('mv51-r313')
# The freezes that say which sections are taken: MV-37's, and MV-40's with the order MV-42's test sets come from.
SOURCES = {'mv37-r313': 'f888cc808ab1acbfbeee71c78509c550f5afafb42e029cb4d46798f99932f1c3',
           'mv40-r313': 'dcb842787fd07815689e31095e7984c8f64a74a64ef4621620661181f7bc2588'}
MOST = ol.MIN_SENTENCES - 1  # MV-40's pool begins at five mapped sentences
POPULATION = dict(unread=dict(sections=812, sentences=1812, documents=17), largest=dict(sections=593, sentences=1253),
                  by_size={'1': 293, '2': 191, '3': 175, '4': 153})
PASSES, CAP, SEED = mr.PASSES, 3000, 51001
UNANSWERED_BAR, ENTERING_BAR, SAME_BAR = .10, .90, .90
QUALIFIER = ('on labels of one language model under the old moves, sections of one to four sentences in 17 documents, '
             'one of which holds 69 % of the sentences, one reload, no expert or operator judgment')
READINGS = ('the local reader does not answer steadily in very short sections',
            'in very short sections a second read after a reload gives the same labels',
            'in very short sections a second read after a reload changes more than one label in ten',
            'cannot tell at this size')
LEADS_TO = ('the planner decides whether very short sections get a label at all',
            'the rule for storing labels needs no exception for very short sections',
            'a label in a very short section is stored once and not asked again while its text stands, and the planner '
            'writes that into the cache rule MV-35 leads to',
            'the planner decides, and this row is not run again for it')


def card_of(model):
    """D-103: ``c`` or ``a`` and a number before the first dot name a card, nothing else does."""
    m = re.match(r'([ac]\d+)\.', model) if isinstance(model, str) else None
    return m and m[1]


_own = budget._private_module(mr)
_own.GATE, _own.CLOUD, _own.JOBS = GATE, {}, dict.fromkeys(PASSES, POPULATION['unread']['sections'])
_own.CAPS, _own.SEEDS = dict(local=CAP), dict(interval=SEED)
_own.LENGTHS = tuple((n, n) for n in range(1, MOST + 1))
_own.mt = budget._private_module(mt)
_own.mt.LOCAL = budget._private_module(mt.LOCAL)
_own.mt.LOCAL.MAX_TOKENS, _own.mt.LOCAL.TIMEOUT = mt.LOCAL.MAX_TOKENS, mt.LOCAL.TIMEOUT
_own.mt.LOCAL.card_of = card_of
_own._build, _own._module_hash = lambda root: _build(root), lambda: mz.ec.sha256(__file__)


# --- population and plan ------------------------------------------------------------------------------------------

def unread(sections, spent, reports, orders):
    """The very short sections that no section draw holds and no document of the test half contains, in order."""
    tested = {doc for doc, _ in orders['test']}
    taken = set(spent) | set(reports) | orders['discovery'] | orders['test']
    return sorted((k for k, s in sections.items()
                   if len(s['sentences']) <= MOST and k not in taken and k[0] not in tested),
                  key=lambda k: (k[0], sections[k]['index'], k[1]))


def _source(root, name):
    path = root/'moves'/name/'freeze.json'
    if mz.ec.sha256(path) != SOURCES[name]:
        raise SystemExit(f'refused: the freeze of {name} differs from its record')
    return json.loads(path.read_bytes())


def _build(root):
    source = root/'moves/zones2-r313'
    record, f, sections, paths = mz._stage_setup(root, source, None, mz.GATE_2)
    spent, digests = ol.earlier(root)
    reports = {tuple(s['section']) for s in _source(root, 'mv37-r313')['sections']}
    halves = _source(root, 'mv40-r313')
    orders = {half: {tuple(s['section']) for s in halves[half]['order']} for half in ('discovery', 'test')}
    keys = unread(sections, spent, reports, orders)
    sizes = {k: len(sections[k]['sentences']) for k in keys}
    per_doc, held = Counter(), Counter(k[0] for k in keys)
    for k, n in sizes.items():
        per_doc[k[0]] += n
    largest = max(sorted(per_doc), key=per_doc.__getitem__)
    of_size = Counter(sizes.values())
    _own.ml.ms._same('population', dict(
        unread=dict(sections=len(keys), sentences=per_doc.total(), documents=len(per_doc)),
        largest=dict(sections=held[largest], sentences=per_doc[largest]),
        by_size={str(n): of_size[n] for n in range(1, MOST + 1)}), POPULATION)
    views = ol._checked_views(root, record, sections, keys)
    inventory = json.loads(paths['inventory'].read_bytes())
    if tuple(m['name'] for m in inventory['moves']) != _own.mw.MOVES:
        raise SystemExit('refused: the inventory differs')
    rendered = _own.mi.render_inventory(inventory)

    asked = [mt.Job(key, (0, sizes[key]), None) for key in keys]  # a section is one request: under the chunk of 5
    _own.ml.ms._same('first request', dict.fromkeys(PASSES, len(asked)), _own.JOBS)
    text = lambda job: mt._prompt(views[job.section], job.chunk, rendered, 'L')
    words = [len(text(job).split()) for job in asked]
    jobs = dict.fromkeys(PASSES, asked) | dict(smoke_L=[asked[int(np.argmax(words))]])

    rows = [dict(section=key, doc=key[0], kind='short', pos=k, size=sizes[key]) for key in keys
            for k in range(sizes[key])]
    modules = (mr, ol, mt, mt.LOCAL, mz, budget, _own.ml, _own.ml.ms, _own.mw, _own.mi, _own.mv18)
    local = _own.mt.LOCAL
    snapshot = dict(
        row='MV-51', module_sha256=_own._module_hash(),
        reused_sha256={Path(m.__file__).name: mz.ec.sha256(m.__file__) for m in modules},
        inputs_sha256={k: mz.record_input(record, k, root)[1] for k in paths}, mv16_record_sha256=f['record_sha256'],
        earlier_sha256=digests | SOURCES, population=POPULATION,
        sections=[dict(section=list(k), sentences=sizes[k]) for k in keys],
        words=dict(as_sent_a_pass=sum(words), longest=max(words)),
        jobs={arm: len(js) for arm, js in jobs.items()},
        prompts_sha256={arm: mt._digest(mt.Job(None, None, text(job)) for job in js) for arm, js in jobs.items()},
        local=dict(base=_own.mt.BASE, alias=mt.ALIAS, timeout=local.TIMEOUT, max_tokens=local.MAX_TOKENS,
                   temperature=0, presence_penalty=local.PRESENCE_PENALTY),
        attempts=mz.ATTEMPTS, cap=CAP, draws=_own.DRAWS, seed=SEED,
        bars=dict(unanswered=UNANSWERED_BAR, entering=ENTERING_BAR, same=SAME_BAR))
    return mr.Plan(snapshot, jobs, lambda arm, i: text(jobs[arm][i]), rows, list(_own.mw.MOVES))


def freeze(root=ROOT, out=OUT):
    return _own.freeze(root, out)


# --- figures ------------------------------------------------------------------------------------------------------

def decide(sets):
    """The number of the first reading whose condition holds, on all sentences and on those outside the largest
    document; a figure that is not a number meets no bar."""
    if any(s['unanswered']['L1'] > UNANSWERED_BAR for s in sets.values()):
        return 1
    ends = [s['S']['interval'] for s in sets.values()]
    if any(s['S']['of all sentences'] < ENTERING_BAR for s in sets.values()) or any(
            not mt._finite(x) for end in ends for x in end):
        return 4
    return 2 if all(low > SAME_BAR for low, _ in ends) else 3 if all(high < SAME_BAR for _, high in ends) else 4


def summarize(rows):
    """``rows``: one per sentence with its document, section size, the labels of the three passes and their loads."""
    t = _own.Sentences(rows)
    apart, once = _own._reloaded(t), t.answered('L1', 'L2') & (t.load['L1'] == t.load['L2'])
    same3, same2 = t.same('L1', 'L3'), t.same('L1', 'L2')

    def figures(mask):
        s, one = t.share(same3, mask & apart), t.share(same2, mask & once)
        got = t.sampled(lambda w: dict(s=s(w), one=one(w), less=s(w) - one(w)))
        of_all = lambda chosen: t.basis(mask & chosen) | {'of all sentences': float(chosen[mask].mean())}
        return {'sentences': int(mask.sum()), 'unanswered': {p: _own._mean(~t.answered(p), mask) for p in PASSES},
                'S': of_all(apart) | got['s'], 'the same label in one load': of_all(once) | got['one'],
                'S minus that share': got['less']}
    sets = dict(all=figures(t.every), rest=figures(t.doc != np.bincount(t.doc).argmax()))
    number = decide(sets)
    first = Counter(x for x in t.said['L1'] if x is not None)
    return dict(order='the D-023 audit comes before this reading is reported', number=number,
                reading=READINGS[number - 1], qualifier=QUALIFIER, leads_to=LEADS_TO[number - 1], sets=sets,
                beside={'by sentences in the section': {
                            str(n): t.basis((t.size == n) & apart) | {
                                'S': _own._mean(same3, (t.size == n) & apart),
                                'unanswered in pass 1': _own._mean(~t.answered('L1'), t.size == n)}
                            for n in range(1, MOST + 1)},
                        'share of the commonest label in pass 1':
                            max(first.values()) / first.total() if first else None})


def mv42_is_read():
    """Whether row MV-42 is ticked on ``origin/main``, as last fetched."""
    got = subprocess.run(['git', 'show', 'origin/main:docs/todo-09-corpus.md'], cwd=Path(__file__).parent,
                         capture_output=True, text=True)
    return got.returncode == 0 and bool(re.search(r'^- \[x\] \*\*MV-42\*\*', got.stdout, re.M))


def _read(plan, out, digest, events):
    if (out/'results.json').exists():
        raise SystemExit('refused: results.json exists')
    outcomes = {(e['arm'], e['job']): e for e in events if e['event'] == 'outcome'}
    if any((arm, i) not in outcomes for arm, jobs in plan.jobs.items() for i in range(len(jobs))):
        raise SystemExit('refused: a job has no outcome')
    if not mv42_is_read():
        raise SystemExit('refused: MV-42 is not read yet (its row is not ticked on main), so no label is opened')
    at, rows = {job.section: i for i, job in enumerate(plan.jobs['L1'])}, []
    for r in plan.rows:
        its = {p: outcomes[p, at[r['section']]] for p in PASSES}
        rows.append(r | {p: e['labels'][r['pos']] for p, e in its.items()} |
                    dict(loads={p: e['load'] for p, e in its.items()}))
    logs = {arm: [e for e in events if e['arm'] == arm] for arm in plan.jobs}
    result = dict(row='MV-51', freeze_sha256=digest, **summarize(rows),
                  counts={arm: dict(Counter(e['event'] for e in log)) for arm, log in logs.items()},
                  loads={arm: sorted({e['load'] for e in log}) for arm, log in logs.items()},
                  seconds=_own.seconds(events, {p: plan.jobs[p] for p in PASSES},
                                       {r['section']: r['size'] for r in plan.rows}),
                  lease_ids=sorted({e['lease_id'] for e in events}), numpy=np.__version__)
    mt._publish(out/'results.json', result)
    return result


def run(stage, root=ROOT, out=OUT, record_root=preregistration.DEFAULT_ROOT, env_file=None):
    plan, digest = _own._confirmed(root, out, record_root)
    lease = os.environ.get('GQ_LEASE', '').strip()
    if stage != 'read' and not lease:
        raise SystemExit('refused: the local reader requires a gq lease')
    with _own._locked(out, 'local'):
        events = _own._events(out, 'local', digest)
        if stage == 'read':
            return _read(plan, out, digest, events)
        return _own._send(stage, plan, out, 'local', digest, events, _own._Local(events, lease, env_file))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    stages = parser.add_subparsers(dest='stage', required=True)
    for name in ('freeze', 'smoke', 'local', 'read'):
        sub = stages.add_parser(name)
        if name == 'local':
            sub.add_argument('part', choices=('1', '3'), help='1: passes 1 and 2 at once; 3: pass 3')
        if name in ('smoke', 'local'):
            sub.add_argument('--env-file', type=Path, help="the local gateway's key")
    args = parser.parse_args(argv)
    if args.stage == 'freeze':
        snapshot = freeze()
        result = {k: snapshot[k] for k in ('population', 'words', 'jobs', 'cap')} | {
            'freeze_sha256': mz.ec.sha256(OUT/'freeze.json')}
    else:
        stage = dict(smoke='smoke local', read='read').get(args.stage) or f'local {args.part}'
        result = run(stage, env_file=getattr(args, 'env_file', None))
        if stage == 'read':
            result = {k: result[k] for k in ('order', 'number', 'reading', 'qualifier', 'leads_to', 'sets')}
    print(json.dumps(result, indent=2, allow_nan=False))
    return 2 if result.get('complete') is False else 0


if __name__ == '__main__':
    raise SystemExit(main())
