"""MV-32: does the local reader hold on sections it has never read, and does it answer the same twice (D-085)?

The rule is frozen in row MV-32 of ``docs/todo-09-corpus.md``. Caller: its own command line, unwired by design until
step 2 runs it::

    python -m experiments.move_local {freeze,smoke,local,read}

``freeze`` makes no request and runs before the record is reviewed. The other stages refuse until the confirmed record
stands on ``origin/main`` as it stands here. Labels are those of language models. The one transport is MV-20's local
client at MV-20's address; the cloud labels are MV-27's stored ones.

Memory: section texts are read one document at a time; the 76 sections' text and prompts are held. The journal is
appended and flushed per request.

Points the row leaves open, settled here before any request (the first three are the planner's, from the row's review):

- A start is one run of the ``local`` command. Its number is one more than the highest in the journal and stands on
  every line it writes; the smoke is no start, and its lines carry 0. A section counts as same-start when all requests
  of its pass 1 and its pass 2 carry one start number, otherwise as different-start. The split figures are on those
  sections' sentences; a group with no sentence or a kappa that is not a number is reported as such.
- Pass 1's prompts are compared with MV-27's by section and chunk, against the jobs of ``move_line._build`` for MiniMax
  whose arm is ``O``, not by place in the list.
- Without the 0.55 point bar reading (2) can hold at a lower point kappa than MV-20 asked; G's bar is what stops L
  falling behind the cloud pair.
- The three attempts of a job are its replies. A request lost in transport counts toward the cap and not toward the
  three, and stops the start at once as waiting, as MV-20's local pass did.
- A job whose three replies gave no full answer has an outcome: its sentences are unanswered. While a job has none (a
  stop, a reached cap), ``read`` refuses.
- The smoke is one request whatever comes of it. Without a full answer, or without a reply, it is not sent again and
  the pass does not start: the planner decides, through a new reviewed freeze.
- The card rule is ``moves_targets._ready``. D-083's exception is taken only when every model on card c0, or on no
  named card, is ``c0.muse-glimmer`` in state ready; the request then loads L over it. The module sees that it runs
  under a lease, as MV-20's does, not what the lease claims: step 2's packet names the claim.
- Beside: the figures per move, the confusion and G without one document rest on the main figures' sentences, L's share
  too. Its kappa with its re-read stands beside kappa(L, D) on the sentences D answered too. Seconds are those of the
  replies of both passes, the first one's loading of the model included, so the median stands beside the mean; seconds
  per 1,000 words are pass 1's, over the whitespace words of the sections' paragraphs.
"""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path

import numpy as np

from experiments import move_line as ml
from experiments import move_windows as mw
from experiments import moves_inventory as mi
from experiments import moves_reader_local as mv18
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import preregistration

GATE = 'move_local'
ROOT, OUT = mt.ROOT, mt.OUT.with_name('mv32-r313')
MV27_SHA256 = {  # as docs/discovery/move-line-r313.md gives them
    'freeze.json': 'c5a6d8b7c23d1c84166d63ef3b3f6167d498dec1448ab7d3ec2bdeffbc2c1510',
    'requests.jsonl': '4346f369a2210f4faf0be01b09ebdb216a3e1ccdfa09e9b2453a22b2082c35df',
    'results.json': '487295ad40cad20de5d8f6b2dba52c50585df154a512540dfee03652399b791a'}
# What the row states; a freeze of anything else would not be the row's.
POPULATION = dict(sections=76, documents=22, sentences=1531)
REREAD = dict(sections=22, documents=22, sentences=439)
JOBS = dict(L=337, R=97)  # pass 1 and the re-read
CAP, SMOKE_CAP = 560, 1
SEED, DRAWS = 32001, 2000
UNANSWERED_BAR, KAPPA_BAR, GAP_BAR = .10, .40, -.15
PAIRS = ('LM', 'LD', 'MD')
GLIMMER = 'c0.muse-glimmer'
LABELS = (*mw.MOVES, mi.OTHER)
QUALIFIER = 'on labels of three language models, 76 sections of 22 documents, no expert or operator judgment'
READINGS = ('the local reader does not answer steadily',
            'the local reader holds on sections it had not read',
            'the local reader does not hold on sections it had not read',
            'cannot tell at this size')
LEADS_TO = ('the planner decides',
            'one row that reads whole reports with L and shows, for one report, where its notes can be trusted: the '
            'sentences on which its two passes or a cloud reader differ',
            "D-085's item (1) is withdrawn and offline move notes wait for another model; its item (2) stands",
            'the planner decides')


# --- plan ---------------------------------------------------------------------------------------------------------

def _module_hash():
    return mz.ec.sha256(__file__)


def first_sections(drawn):
    """The first drawn section of each document, in drawn order."""
    first = {}
    for key in drawn:
        first.setdefault(key[0], key)
    return list(first.values())


def cloud_labels(plan, events):
    """Per section the labels M and D gave its sentences in MV-27's arm O."""
    outcomes = {(e['arm'], e['job']): e['labels'] for e in events if e['event'] == 'outcome'}
    out = {tuple(s['section']): {r: {} for r in ml.READERS} for s in plan.rows}
    for r in ml.READERS:
        for i, job in enumerate(plan.jobs[r]):
            if job.arm == 'O':
                out[job.section][r].update(zip(range(*job.chunk), outcomes[r, i], strict=True))
    for s in plan.rows:
        for r, at in out[tuple(s['section'])].items():
            if sorted(at) != list(range(s['sentences'])):
                raise SystemExit('refused: a section lacks cloud labels')
            out[tuple(s['section'])][r] = [at[k] for k in range(s['sentences'])]
    return out


def _same_prompts(mine, theirs):
    """Stop unless both hold the same sections and chunks, each once, with the same prompt."""
    keyed = [{(j.section, tuple(j.chunk)): j.prompt for j in jobs} for jobs in (mine, theirs)]
    if not len(mine) == len(theirs) == len(keyed[0]) or keyed[0] != keyed[1]:
        raise SystemExit("refused: a prompt of pass 1 differs from the one MiniMax got in MV-27's arm O")


def _build(root):
    stored = root/'moves/mv27-r313'
    for name, digest in MV27_SHA256.items():
        if mz.ec.sha256(stored/name) != digest:
            raise SystemExit(f'refused: MV-27 {name} differs from its record')
    old = ml._build(root)
    if old.snapshot != json.loads((stored/'freeze.json').read_bytes()):
        raise SystemExit('refused: the rebuilt plan differs from the MV-27 freeze')
    labels = cloud_labels(old, mt._events(stored, MV27_SHA256['freeze.json']))
    sizes = {tuple(s['section']): s['sentences'] for s in old.rows}
    drawn = list(sizes)
    again = first_sections(drawn)
    counts = lambda keys: dict(sections=len(keys), documents=len({k[0] for k in keys}),
                               sentences=sum(sizes[k] for k in keys))
    ml.ms._same('population', counts(drawn), POPULATION)
    ml.ms._same('re-read', counts(again), REREAD)

    record, f, sections, paths = mz._stage_setup(root, root/'moves/zones2-r313', None, mz.GATE_2)
    smoke = tuple(f['development'][0])
    views = mz.section_views(root, record, sections, [*drawn, smoke])
    inventory = json.loads(paths['inventory'].read_bytes())
    if tuple(m['name'] for m in inventory['moves']) != mw.MOVES:
        raise SystemExit('refused: the inventory differs')
    rendered, width = mi.render_inventory(inventory), mz.LIMITS['minimax'][0]

    def jobs_of(keys):
        return [mt.Job(key, chunk, mt._prompt(views[key], chunk, rendered, 'L'))
                for key in keys for chunk in mz.chunks(sizes[key], width)]

    jobs = dict(smoke=[mt.Job(smoke, (0, width), mt._prompt(views[smoke], (0, width), rendered, 'L'))],
                L=jobs_of(drawn), R=jobs_of(again))
    ml.ms._same('first request', {arm: len(jobs[arm]) for arm in JOBS}, JOBS)
    _same_prompts(jobs['L'], [j for j in old.jobs['M'] if j.arm == 'O'])

    rows = [dict(section=key, doc=key[0], pos=k, **{r: labels[key][r][k] for r in ml.READERS})
            for key in drawn for k in range(sizes[key])]
    words = sum(len(p['text'].split()) for key in drawn for p in views[key]['paragraphs'])
    local = mt.LOCAL
    snapshot = dict(
        row='MV-32', module_sha256=_module_hash(),
        reused_sha256=old.snapshot['reused_sha256'] | {Path(ml.__file__).name: mz.ec.sha256(ml.__file__)},
        inputs_sha256=old.snapshot['inputs_sha256'], mv27_sha256=dict(MV27_SHA256), population=dict(POPULATION),
        sections=[dict(section=list(k), sentences=sizes[k]) for k in drawn], reread=list(map(list, again)),
        reread_counts=dict(REREAD), words=words, smoke=list(smoke), jobs={arm: len(js) for arm, js in jobs.items()},
        first_requests=sum(JOBS.values()), prompts_sha256={arm: mt._digest(js) for arm, js in jobs.items()},
        local=dict(base=mt.BASE, alias=mt.ALIAS, timeout=local.TIMEOUT, max_tokens=local.MAX_TOKENS, temperature=0,
                   presence_penalty=local.PRESENCE_PENALTY),
        chunk=width, attempts=mz.ATTEMPTS, cap=CAP, smoke_cap=SMOKE_CAP, seed=SEED, draws=DRAWS,
        bars=dict(unanswered=UNANSWERED_BAR, kappa=KAPPA_BAR, gap=GAP_BAR))
    return mt.Plan(snapshot, jobs, rows, list(mw.MOVES), record)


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
    if not ml.ms.on_main(Path(record_root)/f'{GATE}.json'):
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

def _card(client):
    """MV-20's card rule, with D-083's exception for an idle ``c0.muse-glimmer``."""
    try:
        mt._ready(client)
    except SystemExit:
        _, seen = mt.LOCAL.loaded(client, mt.ALIAS)
        card = [(x['model'], x['state']) for x in seen['running'].get('running', [])
                if mt.LOCAL.card_of(x['model']) in (None, mt.LOCAL.CARD)]
        if mt.ALIAS not in (seen['models'].get('ids') or []) or set(card) != {(GLIMMER, 'ready')}:
            raise


def _pass_one_complete(sizes, outcomes):
    if any(('L', i) not in outcomes for i in range(sizes['L'])):
        raise SystemExit('refused: a job of pass 1 has no outcome, so pass 2 is not sent')


def _send(stage, plan, out, digest, events, lease, env_file):
    outcomes = {(e['arm'], e['job']): e['labels'] for e in events if e['event'] == 'outcome'}
    sent = Counter((e['arm'], e['job']) for e in events if e['event'] == 'sent')
    replies = Counter((e['arm'], e['job']) for e in events if e['event'] == 'attempt')
    smoke, used = stage == 'smoke', sent.total()
    if smoke and sent['smoke', 0] >= SMOKE_CAP and None in outcomes.get(('smoke', 0), [None]):
        raise SystemExit('stopped: the smoke gave no full answer; a new reviewed freeze or the planner decides')
    if not smoke and None in outcomes.get(('smoke', 0), [None]):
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

        for arm in ('smoke',) if smoke else ('L', 'R'):
            if arm == 'R':
                _pass_one_complete(plan.snapshot['jobs'], outcomes)
            for i, job in enumerate(plan.jobs[arm]):
                for attempt in range(replies[arm, i] + 1, mz.ATTEMPTS + 1):
                    if (arm, i) in outcomes:
                        break
                    if used >= CAP:
                        return dict(complete=False, stop='cap; planner decision', requests=used)
                    _card(client)
                    write('sent', arm, i, attempt)  # reserves capacity even if the process dies before the reply
                    used += 1
                    try:
                        reply = client.chat(mt.ALIAS, job.prompt)
                    except mt.LOCAL.EndpointDown as e:
                        raise SystemExit(f"{'stopped: the smoke was lost' if smoke else 'waiting'}: {e}") from None
                    n = job.chunk[1] - job.chunk[0]
                    labels = [None] * n if reply['cut'] else ml.engine.mz.parse_labels(reply['text'] or '', n,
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
        for i, one in enumerate(np.random.default_rng(SEED).integers(0, n, size=(DRAWS, n))):
            for name, value in of(np.bincount(one, minlength=n)[at]).items():
                samples[name][i] = value
    return dict(sentences=len(rows), documents=len(docs)) | {
        name: dict(figure=_number(value), **mt._interval(samples[name])) for name, value in point.items()}


def _votes(rows, readers):
    return {r: np.array([row[r] for row in rows], dtype=object) for r in readers}


def answered(rows, readers='LMD'):
    return [r for r in rows if all(r.get(reader) is not None for reader in readers)]


def _four(rows):
    votes = _votes(rows, 'LMD')

    def of(weights):
        k = {p: mi.kappa(votes[p[0]], votes[p[1]], weights) for p in PAIRS}
        return k | dict(G=(k['LM'] + k['LD']) / 2 - k['MD'])
    return of


def figures(rows):
    """kappa(L, M), kappa(L, D), kappa(M, D) and G on the sentences all three answered."""
    rows = answered(rows)
    return resampled(rows, _four(rows))


def decide(unanswered, figs):
    """The number of the first reading whose condition holds; a figure that is not a number meets no bar."""
    def ends(name):
        low, high = figs[name]['interval']
        held = mt._finite(figs[name]['figure'])
        return low if held and mt._finite(low) else None, high if held and mt._finite(high) else None
    bars = dict(LM=KAPPA_BAR, LD=KAPPA_BAR, G=GAP_BAR)
    if unanswered > UNANSWERED_BAR:
        return 1
    if all(ends(name)[0] is not None and ends(name)[0] > bar for name, bar in bars.items()):
        return 2
    return 3 if any(ends(name)[1] is not None and ends(name)[1] < bar for name, bar in bars.items()) else 4


def reread(rows):
    """L against its re-read, on the sentences answered in both passes."""
    rows = answered(rows, 'LR')
    votes = _votes(rows, 'LR')
    same = votes['L'] == votes['R']
    got = resampled(rows, lambda w: dict(kappa=mi.kappa(votes['L'], votes['R'], w),
                                         same_move=float(w[same].sum() / w.sum()) if len(rows) else float('nan')))
    if got['kappa']['figure'] is None:
        got['note'] = 'kappa is not a number' if rows else 'no sentence'
    return got


def _reread_figures(rows, starts):
    one = {key for key, numbers in starts.items() if len(numbers) == 1}
    both = answered(rows, 'LRD')
    votes = _votes(both, 'LRD')
    return {'all': reread(rows), 'same start': reread([r for r in rows if r['section'] in one]),
            'different starts': reread([r for r in rows if r['section'] not in one]),
            'beside the cloud reader D': dict(sentences=len(both), kappa_LR=_number(mi.kappa(votes['L'], votes['R'])),
                                              kappa_LD=_number(mi.kappa(votes['L'], votes['D'])))}


def _seconds(events, words):
    of = lambda arms: [e['seconds'] for e in events if e['arm'] in arms and 'seconds' in e]
    both, first = of('LR'), of('L')
    return dict(replies=len(both), mean_per_request=float(np.mean(both)) if both else None,
                median_per_request=float(np.median(both)) if both else None,
                longest=max(both) if both else None, words=words,
                pass_1_per_1000_words=1000 * sum(first) / words)


def beside(rows, starts, events, words):
    kept = answered(rows)
    votes, per_move, confusion = _votes(kept, 'LMD'), {}, defaultdict(Counter)
    for move in LABELS:
        per_move[move] = {p: _number(mi.move_kappa(votes[p[0]], votes[p[1]], move)) for p in PAIRS} | dict(
            share_L=float((votes['L'] == move).sum() / len(kept)) if kept else None)
    for r in kept:
        if r['M'] == r['D']:
            confusion[r['M']][r['L']] += 1
    without = []
    for number, doc in enumerate(sorted({r['doc'] for r in kept}), 1):
        rest = [r for r in kept if r['doc'] != doc]
        without.append(dict(document=number, sentences=len(rest), G=_number(_four(rest)(np.ones(len(rest)))['G'])))
    return dict(reread=_reread_figures(rows, starts), per_move=per_move,
                confusion={m: dict(confusion[m]) for m in LABELS if m in confusion}, without_document=without,
                seconds=_seconds(events, words))


def summarize(rows, starts, events, words):
    """``rows``: one per sentence of pass 1, with ``R`` where its section was read again. ``starts``: per section read
    twice, the numbers of the starts its requests went out in."""
    unanswered = sum(r['L'] is None for r in rows) / len(rows)
    figs = figures(rows)
    number = decide(unanswered, figs)
    return dict(number=number, reading=READINGS[number - 1], qualifier=QUALIFIER, leads_to=LEADS_TO[number - 1],
                order='the D-023 audit comes before this reading is reported', unanswered_share=unanswered,
                figures=figs, beside=beside(rows, starts, events, words))


def _read(plan, out, digest, events):
    if (out/'results.json').exists():
        raise SystemExit('refused: results.json exists')
    outcomes = {(e['arm'], e['job']): e['labels'] for e in events if e['event'] == 'outcome'}
    rows = {(r['section'], r['pos']): dict(r) for r in plan.rows}
    twice, starts, counts = {job.section for job in plan.jobs['R']}, defaultdict(set), {}
    for arm, jobs in plan.jobs.items():
        for i, job in enumerate(jobs):
            if (arm, i) not in outcomes:
                raise SystemExit('refused: a job has no outcome')
            if arm != 'smoke':
                for pos, label in zip(range(*job.chunk), outcomes[arm, i], strict=True):
                    rows[job.section, pos][arm] = label
        log = [e for e in events if e['arm'] == arm]
        for e in log:
            if jobs[e['job']].section in twice:
                starts[jobs[e['job']].section].add(e['start'])
        counts[arm] = dict(requests=sum(e['event'] == 'sent' for e in log),
                           replies=sum(e['event'] in ('attempt', 'outcome') for e in log),
                           failed_jobs=sum(e['event'] == 'outcome' and None in e['labels'] for e in log),
                           length_cuts=sum(bool(e.get('cut')) for e in log))
    result = dict(row='MV-32', freeze_sha256=digest,
                  **summarize(list(rows.values()), dict(starts), events, plan.snapshot['words']), counts=counts,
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
        result = {k: snapshot[k] for k in ('population', 'reread_counts', 'first_requests', 'jobs', 'cap')} | {
            'freeze_sha256': mz.ec.sha256(OUT/'freeze.json')}
    else:
        result = run(args.stage, env_file=getattr(args, 'env_file', None))
        if args.stage == 'read':
            result = {k: result[k] for k in ('number', 'reading', 'qualifier', 'figures', 'leads_to', 'order')}
    print(json.dumps(result, indent=2, allow_nan=False))
    return 2 if result.get('complete') is False else 0


if __name__ == '__main__':
    raise SystemExit(main())
