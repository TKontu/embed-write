"""MV-35: how much of the section does the local reader need to give the same move (D-085)?

The rule is frozen in row MV-35 of ``docs/todo-09-corpus.md``. Caller: its own command line, unwired by design until
step 2 runs it::

    python -m experiments.move_context {freeze,smoke,local,read}

``freeze`` makes no request and runs before the record is reviewed. The other stages refuse until the confirmed record
stands on ``origin/main`` as it stands here. Labels are those of language models. Arm S, the whole section, is
replayed from MV-20's journal and never sent. The one transport is MV-20's local client at MV-20's address.

Memory: section texts are read one document at a time; the 40 sections' text and prompts are held. The journal is
appended and flushed per request.

Points the row leaves open, settled here before any request. The planner's:

- A start is one run of the ``local`` command. Its number is one more than the highest in the journal and stands on
  every line it writes; the smoke is no start, and its lines carry 0.
- Sections go in MV-20's drawn order; within a section the arm drawn first is sent whole, then the other.
- The card rule is ``move_local._card``'s. Another unleased model on card c0 is removed outside this module (D-089),
  and this module never unloads one.
- A reply with a numbered line outside the items asked for is no answer. MV-20's own parser let such a line pass, so
  arm S was read a little more leniently.

The executor's:

- "The same prompt" is taken at its word: the instructions stay MV-20's in both arms, also their opening, which says
  that a heading and the full text of a section follow. That is not so for P and I, and a loss may come from it.
- A sentence that runs over a paragraph break (one of the 926) stays whole among the items of arm P, as in arms S and
  I, so its end is text of the next paragraph. What stands above the list is its own paragraph only.
- The smoke is the first chunk of the first paragraph with a frame sentence for P, then the first sentence for I. Each
  is one request whatever comes of it. Without a full answer, or without a reply, it is not sent again and the arms do
  not start: the planner decides, through a new reviewed freeze.
- The three attempts of a job are its replies. A request lost in transport counts toward the cap and not toward the
  three, and stops the start at once as waiting. A job whose three replies gave no full answer has an outcome: its
  sentences are unanswered. While a job has none (a stop, a reached cap), ``read`` refuses.
- ``freeze`` also stops if the replayed labels do not give MV-20's three stored kappas, or if MV-32 read (1) or (3).
- The module sees that it runs under a lease, not what the lease claims: step 2's packet names the claim.
- Beside: kappa and the changed sentences of P and I against S rest on the sentences answered in both. The losses by
  place (``alone`` in its paragraph, else ``first``, ``inner``, ``last``) and the figures per move rest on the main
  figures' sentences. Every interval has a matrix drawn the same way for its own number of documents.
- Seconds are differences of the journal's whole-second stamps, from a request to its reply, in all three arms; the
  client's own clock stands beside them for P and I, MV-20 having stored none. A first request is the first attempt of
  a section's first job in that arm; seconds per sentence are the seconds of all replies over the jobs' sentences.
- MV-33's marks did not exist at the freeze, so nothing here reads them. If they exist when step 2 runs, the figure is
  made from the two journals outside this module, or by MV-33's own ``read``, whose row names it too.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import json
import math
import os
from pathlib import Path

import numpy as np

from experiments import move_local as tl
from experiments import move_windows as mw
from experiments import moves_inventory as mi
from experiments import moves_reader_local as mv18
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import preregistration

GATE = 'move_context'
ROOT, OUT = mt.ROOT, mt.OUT.with_name('mv35-r313')
MV20_SHA256 = {  # as docs/discovery/moves-targets-r313.md gives them
    'freeze.json': '5337840e007c52b1db9287726f12a4eb3d7b3363d87ac2df03be8ae714098b83',
    'requests.jsonl': '42fa5df01ae0d324daaaa38e047abc658c3fb182362b6d9490a0291210df6550',
    'results.json': '4fa49d881bf389af5e950d92ed1fdb2add3e70c82740c7095e8c8b97c11c2e5d'}
MV32_SHA256 = {  # as docs/discovery/move-local-r313.md gives it
    'results.json': 'c7d761ca1c4710edf477a035f1d40d96655331a6525485efa820c0b0951079c6'}
# What the row states; a freeze of anything else would not be the row's.
POPULATION = dict(sections=40, documents=40, sentences=926, paragraphs=322, of_one_sentence=112)
ARMS = ('P', 'I')  # the paragraph, the sentence alone; S, the section, is MV-20's stored arm L
JOBS = dict(P=360, I=926)
SMOKE = tuple(f'smoke_{arm}' for arm in ARMS)
CAP, SMOKE_CAP = 1900, len(SMOKE)
SEEDS, DRAWS = dict(order=35001, interval=35002), 2000
UNANSWERED_BAR, LOSS_BAR = .10, -.05
PLACES = ('alone', 'first', 'inner', 'last')
LABELS = (*mw.MOVES, mi.OTHER)
QUALIFIER = ('against two cloud language models that saw the whole section, 40 sections of 40 documents, no expert or '
             'operator judgment')
READINGS = ('the local reader does not answer steadily with less context',
            'the sentence alone is enough',
            'the paragraph is enough; the sentence alone is not shown to be',
            'the reader needs the section',
            'cannot tell at this size')
LEADS_TO = ('the planner decides',
            "a note is cached by the sentence's own hash, an edit re-reads the edited sentence only, a document is "
            "read in any order and batch, and the prompt is a few dozen words: the architecture's cache line for moves "
            'is proposed so',
            "the key is the sentence's hash with its paragraph's, and an edit re-reads one paragraph",
            'the key holds the section, an edit re-reads it (about 3 to 4 s on this machine), and the product does not '
            're-show a changed note for an unedited sentence without a reason: the planner proposes the rule',
            'the planner decides')


@dataclass
class Plan:
    snapshot: dict
    jobs: dict
    rows: list
    names: list
    sequence: list  # (arm, job) in sending order
    stored: tuple  # MV-20's journal and its jobs of arm L


# --- plan ---------------------------------------------------------------------------------------------------------

def _module_hash():
    return mz.ec.sha256(__file__)


def paragraph_prompt(view, paragraph, chunk, inventory):
    """Arm P: MV-20's prompt for a section that holds this one source paragraph."""
    return mt._prompt(dict(heading=view.get('heading'), paragraphs=[view['paragraphs'][paragraph]]), chunk, inventory,
                      'P')


def sentence_prompt(text, inventory):
    """Arm I: MV-20's prompt with no heading and no text above the list, one sentence."""
    return mz.PROMPT_MOVE.replace('{inventory}', inventory).replace(
        '{items}', f'Sentences to label:\n1. SENTENCE: {mz.norm(text)}\n')


def over_a_break(view):
    """How many of a section's frame sentences do not stand whole in their own source paragraph."""
    return sum(mz.norm(text) not in mz.norm(p['text']) for p in view['paragraphs'] for text in p['frame'])


def _places(n):
    return ['alone'] if n == 1 else ['first', *['inner'] * (n - 2), 'last']


def _section_jobs(key, view, width, inventory):
    """Both arms' jobs of one section; ``chunk`` holds places in the section, the prompt is cut by the paragraph."""
    paragraph, alone, at = [], [], 0
    for i, p in enumerate(view['paragraphs']):
        paragraph += [mt.Job(key, (at + a, at + b), paragraph_prompt(view, i, (a, b), inventory))
                      for a, b in mz.chunks(len(p['frame']), width)]
        alone += [mt.Job(key, (at + k, at + k + 1), sentence_prompt(text, inventory))
                  for k, text in enumerate(p['frame'])]
        at += len(p['frame'])
    return dict(P=paragraph, I=alone)


def _pinned(folder, row, digests):
    for name, digest in digests.items():
        if mz.ec.sha256(folder/name) != digest:
            raise SystemExit(f'refused: {row} {name} differs from its record')


def _replay(old, events, results):
    """One row per sentence with the raw document id and MV-20's labels: S (its arm L), M and D."""
    rows = {(tuple(r['section']), r['pos']): dict(section=tuple(r['section']), doc=r['section'][0], pos=r['pos'])
            for r in old.rows}
    outcomes = {(e['arm'], e['job']): e['labels'] for e in events if e['event'] == 'outcome'}
    for arm, reader in (('L', 'S'), ('M', 'M'), ('D', 'D')):
        for i, job in enumerate(old.jobs[arm]):
            for pos, label in zip(range(*job.chunk), outcomes[arm, i], strict=True):
                rows[job.section, pos][reader] = label
    rows = list(rows.values())
    for a, b in ('SM', 'SD', 'MD'):
        both = [r for r in rows if r[a] is not None and r[b] is not None]
        stored = results['pairs'][(a + b).replace('S', 'L')]['all']['kappa']
        if not math.isclose(mi.kappa([r[a] for r in both], [r[b] for r in both]), stored, abs_tol=1e-9):
            raise SystemExit("refused: the replayed labels do not give MV-20's stored kappa")
    return rows


def _build(root):
    mv20, mv32 = root/'moves/mv20-r313', root/'moves/mv32-r313'
    _pinned(mv20, 'MV-20', MV20_SHA256)
    _pinned(mv32, 'MV-32', MV32_SHA256)
    last = json.loads((mv32/'results.json').read_bytes())
    if last['number'] in (1, 3):
        raise SystemExit('refused: MV-32 read that the local reader does not answer steadily or does not hold')
    twice = last['beside']['reread']['all']
    noise = dict(changed=1 - twice['same_move']['figure'], sentences=twice['sentences'], of='other sections')
    old = mt._build(root)
    if old.snapshot != json.loads((mv20/'freeze.json').read_bytes()):
        raise SystemExit('refused: the rebuilt plan differs from the MV-20 freeze')
    events = mt._events(mv20, MV20_SHA256['freeze.json'])
    rows = _replay(old, events, json.loads((mv20/'results.json').read_bytes()))

    drawn = [tuple(key) for key in old.snapshot['main']]
    source, f, sections, paths = mz._stage_setup(root, root/'moves/zones2-r313', None, mz.GATE_2)
    smoke = tuple(f['development'][0])
    views = mz.section_views(root, source, sections, [*drawn, smoke])
    inventory = json.loads(paths['inventory'].read_bytes())
    if tuple(m['name'] for m in inventory['moves']) != mw.MOVES:
        raise SystemExit('refused: the inventory differs')
    rendered, width = mi.render_inventory(inventory), mz.LIMITS['minimax'][0]  # MV-20's chunk for the local reader
    framed = {key: [len(p['frame']) for p in views[key]['paragraphs'] if p['frame']] for key in drawn}
    sizes = [n for key in drawn for n in framed[key]]
    tl.ml.ms._same('population', dict(sections=len(drawn), documents=len({key[0] for key in drawn}),
                                      sentences=sum(sizes), paragraphs=len(sizes), of_one_sentence=sizes.count(1)),
                   POPULATION)
    for r, place in zip(rows, [p for n in sizes for p in _places(n)], strict=True):
        r['place'] = place

    rng = np.random.default_rng(SEEDS['order'])
    order = {key: [ARMS[i] for i in rng.permutation(len(ARMS))] for key in drawn}
    first = _section_jobs(smoke, views[smoke], width, rendered)
    jobs, sequence = {f'smoke_{arm}': first[arm][:1] for arm in ARMS} | {arm: [] for arm in ARMS}, []
    for key in drawn:
        mine = _section_jobs(key, views[key], width, rendered)
        for arm in order[key]:
            sequence += [(arm, len(jobs[arm]) + i) for i in range(len(mine[arm]))]
            jobs[arm] += mine[arm]
    tl.ml.ms._same('first request', {arm: len(jobs[arm]) for arm in ARMS}, JOBS)

    local, modules = mt.LOCAL, (mt, tl, tl.ml, tl.ml.ms, mw)
    snapshot = dict(
        row='MV-35', module_sha256=_module_hash(),
        reused_sha256=old.snapshot['reused_sha256'] | {Path(m.__file__).name: mz.ec.sha256(m.__file__)
                                                       for m in modules},
        inputs_sha256=old.snapshot['inputs_sha256'], mv20_sha256=dict(MV20_SHA256), mv32_sha256=dict(MV32_SHA256),
        population=dict(POPULATION), over_a_break=sum(over_a_break(views[key]) for key in drawn),
        sections=[dict(section=list(key), sentences=sum(framed[key]), order=order[key]) for key in drawn],
        smoke=list(smoke), jobs={arm: len(js) for arm, js in jobs.items()}, first_requests=sum(JOBS.values()),
        prompts_sha256={arm: mt._digest(js) for arm, js in jobs.items()}, reread_noise=noise,
        local=dict(base=mt.BASE, alias=mt.ALIAS, timeout=local.TIMEOUT, max_tokens=local.MAX_TOKENS, temperature=0,
                   presence_penalty=local.PRESENCE_PENALTY),
        chunk=width, attempts=mz.ATTEMPTS, cap=CAP, smoke_cap=SMOKE_CAP, seeds=dict(SEEDS), draws=DRAWS,
        bars=dict(unanswered=UNANSWERED_BAR, loss=LOSS_BAR))
    return Plan(snapshot, jobs, rows, list(mw.MOVES), sequence, (events, old.jobs['L']))


def freeze(root=ROOT, out=OUT):
    if (out/'freeze.json').exists():
        raise SystemExit('refused: freeze.json exists')
    plan = _build(root)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    mt._publish(out/'freeze.json', plan.snapshot)
    return plan.snapshot


def _confirmed(root, out, record_root):
    try:
        record = preregistration.require_confirmed(GATE, root=record_root)
    except preregistration.PreregistrationError as e:
        raise SystemExit(f'refused: {e}') from None
    if record.get('alias') != mt.ALIAS or 'D-085' not in str(record.get('opt_in', '')):
        raise SystemExit('refused: alias or D-085 opt_in differs')
    if not tl.ml.ms.on_main(Path(record_root)/f'{GATE}.json'):
        raise SystemExit('refused: the confirmed record is not merged to main')
    path = out/'freeze.json'
    if not path.is_file() or mz.ec.sha256(path) != record.get('freeze_sha256'):
        raise SystemExit('refused: freeze differs from confirmed record')
    if record.get('module_sha256') != _module_hash():
        raise SystemExit('refused: module differs from confirmed record')
    plan = _build(root)
    if plan.snapshot != json.loads(path.read_bytes()):
        raise SystemExit('refused: rebuilt plan differs from freeze')
    return plan, record['freeze_sha256']


# --- sending ------------------------------------------------------------------------------------------------------

def _send(stage, plan, out, digest, events, lease, env_file):
    outcomes = {(e['arm'], e['job']): e['labels'] for e in events if e['event'] == 'outcome'}
    sent = Counter((e['arm'], e['job']) for e in events if e['event'] == 'sent')
    replies = Counter((e['arm'], e['job']) for e in events if e['event'] == 'attempt')
    smoke, used = stage == 'smoke', sent.total()
    failed = [arm for arm in SMOKE if None in outcomes.get((arm, 0), [None])]
    if smoke and any(sent[arm, 0] for arm in failed):
        raise SystemExit('stopped: a smoke gave no full answer; a new reviewed freeze or the planner decides')
    if not smoke and failed:
        raise SystemExit('refused: successful smoke required')
    start = 0 if smoke else 1 + max((e['start'] for e in events), default=0)
    client = mt.LOCAL.Client(mt.BASE, env_file)
    if client.ep['gateway'] and not client.key:
        raise SystemExit('refused: no gateway credential')
    with (out/'requests.jsonl').open('a', encoding='utf-8') as log:
        def write(event, arm, i, attempt, **fields):
            log.write(json.dumps(dict(event=event, arm=arm, job=i, attempt=attempt, freeze_sha256=digest,
                                      at=mz._now(), lease_id=lease, start=start, **fields), allow_nan=False) + '\n')
            log.flush()
            os.fsync(log.fileno())

        for arm, i in [(arm, 0) for arm in SMOKE] if smoke else plan.sequence:
            job = plan.jobs[arm][i]
            for attempt in range(replies[arm, i] + 1, mz.ATTEMPTS + 1):
                if (arm, i) in outcomes:
                    break
                if used >= CAP:
                    return dict(complete=False, stop='cap; planner decision', requests=used)
                tl._card(client)
                write('sent', arm, i, attempt)  # reserves capacity even if the process dies before the reply
                used += 1
                try:
                    reply = client.chat(mt.ALIAS, job.prompt)
                except mt.LOCAL.EndpointDown as e:
                    raise SystemExit(f"{'stopped: the smoke was lost' if smoke else 'waiting'}: {e}") from None
                n = job.chunk[1] - job.chunk[0]
                labels = [None] * n if reply['cut'] else tl.ml.engine.mz.parse_labels(reply['text'] or '', n,
                                                                                      plan.names)
                full, about = None not in labels, dict(cut=reply['cut'], seconds=reply['seconds'])
                if full or smoke or attempt == mz.ATTEMPTS:
                    outcomes[arm, i] = labels if full else [None] * n
                    write('outcome', arm, i, attempt, labels=outcomes[arm, i], **about)
                    if smoke and not full:
                        raise SystemExit('stopped: smoke fault requires review')
                else:
                    write('attempt', arm, i, attempt, **about)
    return dict(complete=True, stage=stage, requests=used)


def run(stage, root=ROOT, out=OUT, record_root=preregistration.DEFAULT_ROOT, env_file=None):
    plan, digest = _confirmed(root, out, record_root)
    lease = os.environ.get('GQ_LEASE', '').strip()
    if stage != 'read' and not lease:
        raise SystemExit('refused: the local reader requires a gq lease')
    with mv18._exclusive(out):
        events = mt._events(out, digest)
        if stage == 'read':
            return _read(plan, out, digest, events)
        return _send(stage, plan, out, digest, events, lease, env_file)


# --- reading ------------------------------------------------------------------------------------------------------

def _number(x):
    return float(x) if mt._finite(x) else None


def resampled(rows, of):
    """Each named figure of ``of(weights)`` with its interval, whole documents resampled by one matrix for all."""
    docs = {doc: i for i, doc in enumerate(sorted({r['doc'] for r in rows}))}
    at = np.array([docs[r['doc']] for r in rows], dtype=int)
    point = of(np.ones(len(rows)))
    samples = {name: np.full(DRAWS, np.nan) for name in point}
    if rows:
        n = len(docs)
        for i, one in enumerate(np.random.default_rng(SEEDS['interval']).integers(0, n, size=(DRAWS, n))):
            for name, value in of(np.bincount(one, minlength=n)[at]).items():
                samples[name][i] = value
    return dict(sentences=len(rows), documents=len(docs)) | {
        name: dict(figure=_number(value), **mt._interval(samples[name])) for name, value in point.items()}


def _votes(rows, readers):
    return {r: np.array([row[r] for row in rows], dtype=object) for r in readers}


def answered(rows, readers='SPIMD'):
    return [r for r in rows if all(r[reader] is not None for reader in readers)]


def _losses(votes, kappa):
    """Per arm kappa with M and with D, and for P and I their mean less the same mean for S."""
    k = {(arm, r): kappa(votes[arm], votes[r]) for arm in 'SPI' for r in 'MD'}
    mean = {arm: (k[arm, 'M'] + k[arm, 'D']) / 2 for arm in 'SPI'}
    return {f'D({arm})': mean[arm] - mean['S'] for arm in ARMS} | {
        f'kappa({arm}, {r})': value for (arm, r), value in k.items()}


def figures(rows):
    """D(P), D(I) and the kappas they are made of, on the sentences answered in all three arms and by M and D."""
    rows = answered(rows)
    votes = _votes(rows, 'SPIMD')
    return resampled(rows, lambda weights: _losses(votes, lambda a, b: mi.kappa(a, b, weights)))


def decide(unanswered, figs):
    """The number of the first reading whose condition holds; a figure that is not a number meets no bar."""
    def end(arm, which):
        got = figs[f'D({arm})']
        return got['interval'][which] if mt._finite(got['figure']) and mt._finite(got['interval'][which]) else None

    def enough(arm):
        low = end(arm, 0)
        return unanswered[arm] <= UNANSWERED_BAR and low is not None and low > LOSS_BAR
    if all(unanswered[arm] > UNANSWERED_BAR for arm in ARMS):
        return 1
    if enough('I'):
        return 2
    if enough('P'):
        return 3
    high = end('P', 1)
    return 4 if high is not None and high < LOSS_BAR else 5


def against_section(rows, arm):
    rows = answered(rows, ('S', arm))
    votes = _votes(rows, ('S', arm))
    other = votes['S'] != votes[arm]
    return resampled(rows, lambda w: {f'kappa({arm}, S)': mi.kappa(votes[arm], votes['S'], w),
                                      'changed': float(w[other].sum() / w.sum()) if len(rows) else float('nan')})


def timing(events, arm, jobs):
    """Seconds from request to reply, the first attempt of each section's first job apart from the rest."""
    opening, seen = set(), set()
    for i, job in enumerate(jobs):
        if job.section not in seen:
            seen.add(job.section)
            opening.add(i)
    stamp, parts, at = lambda e: datetime.strptime(e['at'], '%Y-%m-%dT%H:%M:%S%z'), dict(first=[], later=[]), {}
    for e in events:
        if e['arm'] == arm:
            if e['event'] == 'sent':
                at[e['job']] = stamp(e)
            else:
                part = 'first' if e['job'] in opening and e['attempt'] == 1 else 'later'
                parts[part].append(((stamp(e) - at[e['job']]).total_seconds(), e.get('seconds')))
    size = lambda chosen: sum(jobs[i].chunk[1] - jobs[i].chunk[0] for i in chosen)
    sentences = dict(first=size(opening), later=size(set(range(len(jobs))) - opening))
    sentences['all'], parts['all'] = sum(sentences.values()), parts['first'] + parts['later']

    def of(part):
        got, clock = [s for s, _ in parts[part]], [c for _, c in parts[part]]
        timed = bool(clock) and None not in clock
        return dict(replies=len(got), sentences=sentences[part],
                    per_request=float(np.mean(got)) if got else None,
                    per_sentence=sum(got) / sentences[part] if got and sentences[part] else None,
                    clock_per_request=float(np.mean(clock)) if timed else None,
                    clock_per_sentence=sum(clock) / sentences[part] if timed and sentences[part] else None)
    return {part: of(part) for part in ('all', 'first', 'later')}


def beside(rows, seconds, noise):
    kept, per_move = answered(rows), {}
    votes = _votes(kept, 'SPIMD')
    for move in LABELS:
        got = _losses(votes, lambda a, b: mi.move_kappa(a, b, move))
        per_move[move] = {name: _number(value) for name, value in got.items()} | {
            f'share {arm}': float((votes[arm] == move).mean()) if kept else None for arm in 'SPI'}
    return {'against the section': {arm: against_section(rows, arm) for arm in ARMS} | {
                "the reader's own changed moves between MV-32's two passes": noise},
            'by place': {place: figures([r for r in rows if r['place'] == place]) for place in PLACES},
            'per move': per_move, 'seconds': seconds}


def summarize(rows, seconds, noise):
    """``rows``: one per sentence with its place and the labels of S, P, I, M and D. ``seconds`` per arm and
    ``noise``, MV-32's re-read, are passed through to the figures beside."""
    unanswered = {arm: sum(r[arm] is None for r in rows) / len(rows) for arm in 'SPI'}
    figs = figures(rows)
    number = decide(unanswered, figs)
    return dict(number=number, reading=READINGS[number - 1], qualifier=QUALIFIER, leads_to=LEADS_TO[number - 1],
                order='the D-023 audit comes before this reading is reported', unanswered_share=unanswered,
                figures=figs, beside=beside(rows, seconds, noise))


def _read(plan, out, digest, events):
    if (out/'results.json').exists():
        raise SystemExit('refused: results.json exists')
    outcomes = {(e['arm'], e['job']): e['labels'] for e in events if e['event'] == 'outcome'}
    rows, counts = {(r['section'], r['pos']): dict(r) for r in plan.rows}, {}
    for arm, jobs in plan.jobs.items():
        for i, job in enumerate(jobs):
            if (arm, i) not in outcomes:
                raise SystemExit('refused: a job has no outcome')
            if arm in ARMS:
                for pos, label in zip(range(*job.chunk), outcomes[arm, i], strict=True):
                    rows[job.section, pos][arm] = label
        log = [e for e in events if e['arm'] == arm]
        counts[arm] = dict(requests=sum(e['event'] == 'sent' for e in log),
                           replies=sum(e['event'] in ('attempt', 'outcome') for e in log),
                           failed_jobs=sum(e['event'] == 'outcome' and None in e['labels'] for e in log),
                           length_cuts=sum(bool(e.get('cut')) for e in log))
    stored, section_jobs = plan.stored
    seconds = dict(S=timing(stored, 'L', section_jobs)) | {arm: timing(events, arm, plan.jobs[arm]) for arm in ARMS}
    result = dict(row='MV-35', freeze_sha256=digest,
                  **summarize(list(rows.values()), seconds, plan.snapshot['reread_noise']), counts=counts,
                  starts=max(e['start'] for e in events), lease_ids=sorted({e['lease_id'] for e in events}),
                  lease_id=os.environ.get('GQ_LEASE'), numpy=np.__version__,
                  thread_caps={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                                                              'MKL_NUM_THREADS')})
    mt._publish(out/'results.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    stages = parser.add_subparsers(dest='stage', required=True)
    for name in ('freeze', 'smoke', 'local', 'read'):
        sub = stages.add_parser(name)
        if name in ('smoke', 'local'):
            sub.add_argument('--env-file', type=Path)
    args = parser.parse_args(argv)
    if args.stage == 'freeze':
        snapshot = freeze()
        result = {k: snapshot[k] for k in ('population', 'over_a_break', 'first_requests', 'jobs', 'cap')} | {
            'freeze_sha256': mz.ec.sha256(OUT/'freeze.json')}
    else:
        result = run(args.stage, env_file=getattr(args, 'env_file', None))
        if args.stage == 'read':
            result = {k: result[k] for k in ('number', 'reading', 'qualifier', 'figures', 'leads_to', 'order')}
    print(json.dumps(result, indent=2, allow_nan=False))
    return 2 if result.get('complete') is False else 0


if __name__ == '__main__':
    raise SystemExit(main())
