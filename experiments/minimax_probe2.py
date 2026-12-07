"""MV-14 part 2: a second counted MiniMax probe with failure diagnostics (transport and reply shape only). Unwired.

Criterion (D-045, fixed before the first call): a call shape "answers reliably" only if at least 15 of 16 attempts
at that shape end in a parsed reply. Anything else is "not shown".

Calls MiniMax only, through ``experiments.trial_provider.cloud_model``, on sections of the MV-10 development draw
(already spent). Its own file-backed counter in its own folder refuses attempt 41 (``CAP``); the MV-13 folder and its
arms cannot be used here. One attempt per job, no retry, 1 worker. Each attempt's log line carries the client's
``last_failure_meta`` (failure) or ``last_reply_meta`` (success). No label is read for agreement.

Plan: F (run settings, 8 calls) first; G (8 calls) at the cure F's diagnostics point to, its reason logged before
its first call; a reserve of 24 used as D-045/MV-14 states: extend a 7- or 8-of-8 shape to 16 on the second chunk
(sentences 6-10) of the same 8 development sections (only 10 development sections exist), else one more arm of 8.

    python -m experiments.minimax_probe2 --root /work/embed-write/output \
        --run /work/embed-write/output/moves/zones-r313 \
        --out /work/embed-write/output/moves/minimax-probe2-r313 --arm F --shape base --reason '...'
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from experiments import minimax_probe as mp
from experiments import moves_inventory as mi
from experiments import moves_zones as mz

CAP = 40
CRITERION = 'answers reliably only if >= 15 of 16 attempts at the shape end in a parsed reply (D-045)'
MV13_FOLDER = 'minimax-probe-r313'
BASE = dict(mz.SETTINGS['minimax'])
# shape: cloud_model settings and pause between calls (s). think_off: MiniMax documents thinking.type "disabled"
# for MiniMax-M3 on the chat-completions endpoint; passed per call through the default-off ``extra_body``.
SHAPES = {
    'base': ({**BASE}, 0.0),
    'think_off': ({**BASE, 'extra_body': {'thinking': {'type': 'disabled'}}}, 0.0),
    'tokens16k': ({**BASE, 'max_tokens': 16384}, 0.0),
    'pause': ({**BASE}, 10.0),
}
ARMS = ('F', 'G', 'G2', 'H', 'H2')   # *2: the extension of the same shape on the second chunk
SIZE, CALLS = 5, 8


def plan(arm: str, sizes: list) -> list:
    """(section index, chunk): first chunk (or second chunk for an extension arm) of the first 8 sections that fit."""
    lo = SIZE if arm.endswith('2') else 0
    out = [(i, (lo, lo + SIZE)) for i, n in enumerate(sizes) if n >= lo + SIZE]
    if len(out) < CALLS:
        raise SystemExit(f'refused: only {len(out)} development sections fit arm {arm}')
    return out[:CALLS]


def check_out(out) -> Path:
    out = Path(out)
    if MV13_FOLDER in out.resolve().parts:
        raise SystemExit('refused: the MV-13 probe folder is closed')
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: the folder holds a freeze.json (a run folder, not a probe folder)')
    return out


def run(arm, shape, items, make_prompt, model, counter, log, parse, pause=0.0, clock=time.monotonic,
        sleep=time.sleep, now=mz._now) -> list:
    from experiments.trial_provider import TrialProviderError
    recs = []
    for k, (i, chunk) in enumerate(items):
        if k and pause:
            sleep(pause)
        rec = {'arm': arm, 'shape': shape, 'section_index': i, 'chunk': list(chunk)}
        if not counter.take():
            rec['outcome'] = 'refused at cap'
        else:
            prompt = make_prompt(i, chunk)
            rec.update(at=now(), prompt_chars=len(prompt), attempt=counter.used())
            t = clock()
            try:
                reply = model(prompt, temperature=0)
                labels = parse(reply, chunk[1] - chunk[0])
                ok = all(x is not None for x in labels)
                rec.update(outcome='answered' if ok else 'unparsed', reply=reply, reply_chars=len(reply),
                           parsed=sum(x is not None for x in labels), meta=getattr(model, 'last_reply_meta', None))
            except TrialProviderError as exc:
                msg = str(exc)
                rec.update(outcome='truncated or empty' if 'truncated or empty' in msg else 'request failed',
                           error=msg, retryable=exc.retryable,
                           failure_meta=getattr(model, 'last_failure_meta', None))
            rec['elapsed'] = round(clock() - t, 2)
        log(rec)
        recs.append(rec)
    return recs


def summarise(recs) -> dict:
    out = {}
    for r in recs:
        out[r['outcome']] = out.get(r['outcome'], 0) + 1
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--root', required=True)
    p.add_argument('--run', required=True, help='the MV-10 run folder (freeze.json, read only)')
    p.add_argument('--out', required=True)
    p.add_argument('--arm', required=True, choices=ARMS)
    p.add_argument('--shape', required=True, choices=tuple(SHAPES))
    p.add_argument('--reason', required=True, help='why this arm/shape, logged before its first call')
    a = p.parse_args(argv)
    from experiments import trial_provider as tp
    out = check_out(a.out)
    # Read the MV-10 freeze directly (read only): its run guard refuses any changed client file, and this probe
    # is not the run. Same record, pinned inputs and development keys as the run.
    record = mz.load_record(None)
    mz.record_spec(record, a.root)
    f = json.loads((Path(a.run) / 'freeze.json').read_text(encoding='utf-8'))
    paths = mz.check_pinned(record, a.root)['inputs']
    secs = mz.population(paths)[0]
    dev = [tuple(k) for k in f['development']]
    views = mz.section_views(a.root, record, secs, dev)
    inv = json.loads(paths['inventory'].read_text(encoding='utf-8'))
    names, inv_text = [m['name'] for m in inv['moves']], mi.render_inventory(inv)
    items = plan(a.arm, [len(secs[k]['sentences']) for k in dev])
    out.mkdir(parents=True, exist_ok=True)
    counter = mp.FileCounter(out / 'counter.json', cap=CAP)
    settings, pause = SHAPES[a.shape]
    model = tp.cloud_model('minimax', **settings)
    with (out / 'attempts.jsonl').open('a', encoding='utf-8') as fh:
        def log(rec):
            fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fh.flush()
        log({'header': True, 'arm': a.arm, 'shape': a.shape, 'settings': settings, 'pause': pause,
             'reason': a.reason, 'criterion': CRITERION, 'used_before': counter.used(), 'at': mz._now()})
        recs = run(a.arm, a.shape, items,
                   lambda i, c: mz.PROMPT_MOVE.replace('{inventory}', inv_text).replace(
                       '{items}', mp.render_dot(views[dev[i]], c)),
                   model, counter, log, lambda r, n: mz.parse_labels(r, n, names), pause=pause)
    print(json.dumps({'arm': a.arm, 'shape': a.shape, 'outcomes': summarise(recs), 'used': counter.used(),
                      'failure_meta': [r.get('failure_meta') for r in recs if 'failure_meta' in r],
                      'reply_meta': [r.get('meta') for r in recs if r.get('meta')],
                      'elapsed': [r.get('elapsed') for r in recs]}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
