"""MV-18, one local reader on MV-16's main-draw moves. Only this analysis CLI calls the harness.

freeze reads MV-16's pinned inputs and writes hashes and counts. After record promotion,
label runs under gq with the operator-named alias. read uses only stored outcomes.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from experiments import moves_inventory as mi
from experiments import moves_zones as mz
from experiments import preregistration
from experiments import zone_reader_local as zrl

GATE = 'moves_reader_local'
ROOT = Path('/work/embed-write/output')
OUT = ROOT / 'moves/mv18-r313'
BASE = 'http://192.168.0.94:9292/v1'
CAP, DRAWS, SEED = 450, 2000, 91000118
INPUTS = {
    'freeze.json': 'c5ce5e66532ef360b8b46b2ae727d9a126440bd3cebf44ae9d72b3c5d0309b1d',
    'main.jsonl': 'a6c1d310a3a5f603b8a9884693e93558fc94ff19b7f0df43348a53487ec2120e',
    'results.json': '1d098c123445cf1261442ecebda6c85b1a558689bc9db8202f4757920e9adf6c',
}
EXPECTED = {'sections': 40, 'documents': 25, 'items': 733, 'both_answered': 654, 'agreed': 284}
PAIRS = ('LM', 'LD', 'MD')
UNDEFINED = 'not computable'


@dataclass
class Job:
    doc_key: str
    prompt: str
    minimax: list
    deepseek: list


def module_sha256():
    return mz.ec.sha256(__file__)


def _rebuild(root):
    source = root / 'moves/zones2-r313'
    for name, digest in INPUTS.items():
        path = source / name
        if not path.is_file() or mz.ec.sha256(path) != digest:
            raise SystemExit(f'refused: MV-16 {name} sha256 differs')
    rec, f, secs, paths = mz._stage_setup(root, source, None, mz.GATE_2)
    main = [tuple(k) for k in f['main']]
    views = mz.section_views(root, rec, secs, main)
    inventory = json.loads(paths['inventory'].read_text())
    rendered = mi.render_inventory(inventory)
    outcomes = mz.outcomes(source, 'main.jsonl')
    jobs = []
    for key in main:
        size = len(secs[key]['sentences'])
        m, d = (mz.section_labels(outcomes['main', 'moves', p, key], size) for p in mz.MODELS)
        for _, _, _, _, chunk in mz.jobs_for(views[key], key, 'minimax', 'moves', size, 'main'):
            start, end = chunk
            prompt = mz.section_prompt(mz.PROMPT_MOVE, views[key], 'moves', chunk, rendered, dot=True)
            jobs.append(Job(mz.doc_key(key[0]), prompt, m[start:end], d[start:end]))
    both = [(m, d) for job in jobs for m, d in zip(job.minimax, job.deepseek) if None not in (m, d)]
    counts = {'sections': len(set(main)), 'documents': len({k[0] for k in main}),
              'items': sum(len(j.minimax) for j in jobs), 'both_answered': len(both),
              'agreed': sum(m == d for m, d in both)}
    if counts != EXPECTED:
        raise SystemExit(f'refused: rebuilt MV-16 counts differ: {counts}')
    # Hash in frozen section and chunk order, with an unambiguous boundary after every prompt.
    digest = hashlib.sha256()
    for j in jobs:
        raw = j.prompt.encode('utf-8')
        digest.update(len(raw).to_bytes(8, 'big'))
        digest.update(raw)
    snapshot = {'row': 'MV-18', 'module_sha256': module_sha256(), 'inputs_sha256': INPUTS,
                'client_sha256': mz.ec.sha256(zrl.__file__), 'counts': counts, 'jobs': len(jobs),
                'prompts_sha256': digest.hexdigest(), 'base': BASE, 'alias': '',
                'temperature': 0, 'presence_penalty': zrl.PRESENCE_PENALTY, 'max_tokens': zrl.MAX_TOKENS,
                'timeout': zrl.TIMEOUT, 'attempts': mz.ATTEMPTS, 'cap': CAP, 'chunk': mz.LIMITS['minimax'][0],
                'draws': DRAWS, 'seed': SEED}
    return snapshot, jobs, [move['name'] for move in inventory['moves']]


def _write_once(path, obj):
    with path.open('x', encoding='utf-8') as fh:
        fh.write(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def freeze(root=ROOT, out=OUT):
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: freeze.json exists')
    snapshot, _, _ = _rebuild(root)
    out.mkdir(parents=True, exist_ok=True)
    _write_once(out / 'freeze.json', snapshot)
    return snapshot


def _confirmed(root, out, record_root):
    try:
        rec = preregistration.require_confirmed(GATE, root=record_root)
    except preregistration.PreregistrationError as exc:
        raise SystemExit(f'refused: {exc}') from None
    path = out / 'freeze.json'
    if not path.is_file() or rec.get('freeze_sha256') != mz.ec.sha256(path):
        raise SystemExit('refused: freeze.json differs from the confirmed record')
    if not isinstance(rec.get('opt_in'), str) or not rec['opt_in'].strip():
        raise SystemExit('refused: blank operator opt_in')
    alias = zrl.check_alias(rec.get('alias'))
    frozen = json.loads(path.read_text())
    if frozen.get('module_sha256') != module_sha256():
        raise SystemExit('refused: module sha256 differs from freeze.json')
    snapshot, jobs, names = _rebuild(root)
    if snapshot != frozen:
        raise SystemExit('refused: rebuilt prompts, client, settings or population differ from freeze.json')
    return alias, jobs, names, rec['freeze_sha256']


@contextmanager
def _exclusive(out):
    """Lock the output directory through label/read, released by the OS even on interruption."""
    fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('refused: another run is using the output directory') from None
        yield
    finally:
        os.close(fd)


def _events(out, alias, digest):
    path = out / 'label.jsonl'
    if not path.exists():
        return []
    events = []
    with path.open(encoding='utf-8') as fh:
        for line in fh:
            if not line.endswith('\n'):
                raise SystemExit('refused: incomplete label log')
            row = json.loads(line)
            if row.get('alias') != alias or row.get('freeze_sha256') != digest:
                raise SystemExit('refused: label log belongs to another reader or freeze')
            events.append(row)
    return events


def label(root=ROOT, out=OUT, record_root=preregistration.DEFAULT_ROOT, env_file=None):
    alias, jobs, names, digest = _confirmed(root, out, record_root)
    lease = os.environ.get('GQ_LEASE', '').strip()
    if not lease:
        raise SystemExit('refused: label requires the gq run lease')
    client = zrl.Client(BASE, env_file)
    if client.ep['gateway'] and not client.key:
        raise SystemExit('refused: no gateway key')
    with _exclusive(out):
        if (out / 'done.json').exists():
            raise SystemExit('refused: label has run')
        events = _events(out, alias, digest)
        used = sum(e['event'] == 'sent' for e in events)
        outcomes = {e['job'] for e in events if e['event'] == 'outcome'}
        attempts = Counter(e['job'] for e in events if e['event'] == 'attempt')
        with (out / 'label.jsonl').open('a', encoding='utf-8') as fh:
            def write(event, job, attempt, **fields):
                row = dict(event=event, job=job, attempt=attempt, alias=alias, lease_id=lease,
                           freeze_sha256=digest, at=mz._now(), **fields)
                fh.write(json.dumps(row, allow_nan=False) + '\n')
                fh.flush()

            for i, job in enumerate(jobs):
                if i in outcomes:
                    continue
                for a in range(attempts[i] + 1, mz.ATTEMPTS + 1):
                    if used >= CAP:
                        return {'capped': True, 'requests': used}
                    state, seen = zrl.loaded(client, alias)
                    occupied = any(r['model'] != alias and zrl.card_of(r['model']) in (None, zrl.CARD)
                                   for r in seen['running'].get('running', []))
                    if state not in zrl.SENDABLE or occupied:
                        raise SystemExit(f'stopped: card occupied or {state}; waiting')
                    write('sent', i, a)
                    used += 1
                    try:
                        reply = client.chat(alias, job.prompt)
                    except zrl.EndpointDown as exc:
                        raise SystemExit(f'stopped: {exc}; waiting') from None
                    n = len(job.minimax)
                    labels = mz.parse_labels(reply['text'] or '', n, names) if not reply['cut'] else [None] * n
                    ok = None not in labels
                    # Terminal reply and outcome are a single line, also on the last failed attempt.
                    if ok or a == mz.ATTEMPTS:
                        write('outcome', i, a, labels=labels if ok else [None] * n, cut=reply['cut'])
                        break
                    write('attempt', i, a, cut=reply['cut'])
        marker = {'requests': used, 'jobs': len(jobs), 'lease_id': lease, 'freeze_sha256': digest}
        _write_once(out / 'done.json', marker)
        return marker


def reading(unanswered, lm, ld):
    """The MV-18 row, applied in order to the unrounded (kappa, lower end) pairs."""
    if unanswered > 0.10:
        return 'the local reader does not answer steadily on sentence moves'
    if any(k is not None and k >= 0.55 and lo is not None and lo >= 0.40 for k, lo in (lm, ld)):
        return 'sentence moves hold between the local reader and a cloud reader'
    if all(k is not None and k < 0.40 for k, _ in (lm, ld)):
        return 'sentence moves do not hold with the local reader either'
    return 'cannot tell at this size'


def _number(k, missing=None):
    return k if math.isfinite(k) else missing


def pair_figures(docs, votes):
    ordered = sorted(set(docs))
    pos = {k: i for i, k in enumerate(ordered)}
    dense = [pos[k] for k in docs]
    kept = {p: [] for p in PAIRS}
    if ordered:
        n = len(ordered)
        indices = np.random.default_rng(SEED).integers(0, n, size=(DRAWS, n))
        for row in indices:
            w = np.bincount(row, minlength=n)[dense]
            for p in PAIRS:
                k = mi.kappa(votes[p[0]], votes[p[1]], w)
                if math.isfinite(k):
                    kept[p].append(k)
    return {p: {'kappa': _number(mi.kappa(votes[p[0]], votes[p[1]])),
                'interval': list(np.quantile(kept[p], [.025, .975])) if kept[p] else [None, None],
                'left_out': DRAWS - len(kept[p])} for p in PAIRS}


def read(root=ROOT, out=OUT, record_root=preregistration.DEFAULT_ROOT):
    alias, jobs, names, digest = _confirmed(root, out, record_root)
    with _exclusive(out):
        if (out / 'results.json').exists():
            raise SystemExit('refused: results.json exists')
        events = _events(out, alias, digest)
        outcomes = {e['job']: e['labels'] for e in events if e['event'] == 'outcome'}
        if set(outcomes) != set(range(len(jobs))):
            raise SystemExit(f'refused: {len(outcomes)} of {len(jobs)} jobs have an outcome')
        rows = []
        for i, job in enumerate(jobs):
            for l, m, d in zip(outcomes[i], job.minimax, job.deepseek, strict=True):
                rows.append((job.doc_key, l, m, d))
        common = [r for r in rows if None not in r]
        docs = [r[0] for r in common]
        votes = {name: [r[i] for r in common] for i, name in enumerate('LMD', 1)}
        pairs = pair_figures(docs, votes)
        unanswered = sum(l is None for _, l, _, _ in rows) / len(rows)
        verdict = reading(unanswered, *((pairs[p]['kappa'], pairs[p]['interval'][0]) for p in ('LM', 'LD')))
        labels = [*names, mi.OTHER]
        per_move = {p: {s: _number(mi.move_kappa(votes[p[0]], votes[p[1]], s), UNDEFINED) for s in labels} for p in PAIRS}
        agreed = [r for r in common if r[2] == r[3]]
        res = {'row': 'MV-18', 'freeze_sha256': digest, 'alias': alias, 'reading': verdict,
               'lease_ids': sorted({e['lease_id'] for e in events}), 'items': len(rows),
               'three_answered': len(common), 'three_answered_docs': len(set(docs)), 'unanswered_share': unanswered,
               'pairs': pairs, 'per_move': per_move, 'agreed_answered': len(agreed),
               'kappa_L_agreed': _number(mi.kappa([r[1] for r in agreed], [r[2] for r in agreed]), UNDEFINED),
               'share_on_three_answered': {p: {s: a.count(s) / len(a) if a else None for s in labels}
                                           for p, a in votes.items()},
               'requests': sum(e['event'] == 'sent' for e in events),
               'attempts': sum(e['event'] in ('attempt', 'outcome') for e in events),
               'failed_jobs': sum(None in labs for labs in outcomes.values()),
               'length_cuts': sum(bool(e.get('cut')) for e in events)}
        for fig in pairs.values():
            if fig['kappa'] is None:
                fig['kappa'] = UNDEFINED
        _write_once(out / 'results.json', res)
        return res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)
    sub.add_parser('freeze')
    sub.add_parser('label').add_argument('--env-file', type=Path)
    sub.add_parser('read')
    args = parser.parse_args()
    if args.stage == 'label':
        result = label(env_file=args.env_file)
    elif args.stage == 'read':
        result = read()
    else:
        result = freeze()
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
