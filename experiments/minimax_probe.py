"""MV-13 part 2: a counted MiniMax probe of call shapes (transport and reply shape only). Unwired by design.

Calls MiniMax through ``experiments.trial_provider.cloud_model`` only, on sections of the MV-10 development draw
(already spent). Every attempt is taken from a file-backed counter that refuses attempt 41 (``CAP``), then logged to
``attempts.jsonl`` in the private output folder (replies stored there). One attempt per job, no retry. No label is
read for agreement; a reply is only checked to parse.

    python -m experiments.minimax_probe --root /work/embed-write/output \
        --run /work/embed-write/output/moves/zones-r313 \
        --out /work/embed-write/output/moves/minimax-probe-r313 --arm A
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import threading
import time

from experiments import moves_inventory as mi
from experiments import moves_zones as mz

CAP = 40
CALLS_PER_ARM = 8
# arm: sentences per call, workers, cloud_model settings. A is the MV-10 run's MiniMax settings.
BASE = dict(mz.SETTINGS['minimax'])
ARMS = {
    'A': {'size': 5, 'workers': 1, 'settings': BASE},
    'B': {'size': 2, 'workers': 1, 'settings': BASE},
    'C': {'size': 1, 'workers': 1, 'settings': BASE},
    # D: the truncated/empty share points at the reply budget (reasoning counted in max_tokens): double it.
    'D': {'size': 5, 'workers': 1, 'settings': {**BASE, 'max_tokens': 8192}},
    # E (reserve): the run's settings at the run's concurrency, to test whether 4 workers cause the failures.
    'E': {'size': 5, 'workers': 4, 'settings': BASE},
}


class FileCounter:
    """Attempts used, kept in a file and written before each call; refuses once ``cap`` are used. Thread-safe."""

    def __init__(self, path, cap=CAP):
        self.path, self.cap, self._lock = Path(path), cap, threading.Lock()

    def used(self) -> int:
        return json.loads(self.path.read_text())['used'] if self.path.exists() else 0

    def take(self) -> bool:
        with self._lock:
            n = self.used()
            if n >= self.cap:
                return False
            tmp = self.path.with_suffix('.tmp')
            tmp.write_text(json.dumps({'used': n + 1, 'cap': self.cap}))
            os.replace(tmp, self.path)
            return True


def render_dot(view: dict, chunk: tuple) -> str:
    """``mz.render_section`` for moves with items shown as ``n.`` (the MV-09 display) instead of ``[n]``."""
    lines = [f'Heading: {" ".join(str(view.get("heading") or "(none)").split())}', '']
    s_pos = 0
    for para in view['paragraphs']:
        texts, bits = para['frame'], []
        for kind, x in mz.paragraph_pieces(para['text'], texts):
            if kind == 'context':
                bits.append(x)
                continue
            pos = s_pos + x
            label = chunk[0] <= pos < chunk[1]
            bits.append(f'{pos - chunk[0] + 1}. {mz.norm(texts[x])}' if label else mz.norm(texts[x]))
        s_pos += len(texts)
        lines += [' '.join(bits), '']
    return '\n'.join(lines).rstrip() + '\n'


def arm_plan(arm: str, sizes: list) -> list:
    """(section index, chunk) per call: the first chunk of each development section that has room for the arm's size,
    in freeze order, ``CALLS_PER_ARM`` calls. ``sizes``: sentences per development section."""
    size = ARMS[arm]['size']
    plan = [(i, (0, size)) for i, n in enumerate(sizes) if n >= size]
    if len(plan) < CALLS_PER_ARM:
        raise SystemExit(f'refused: only {len(plan)} development sections fit arm {arm}')
    return plan[:CALLS_PER_ARM]


def run_arm(arm, plan, make_prompt, model, counter, log, parse, clock=time.monotonic, now=mz._now) -> list:
    """One attempt per planned call; each taken from ``counter`` first. Returns the logged records."""
    from experiments.trial_provider import TrialProviderError
    lock, out = threading.Lock(), []

    def one(item):
        i, chunk = item
        n = chunk[1] - chunk[0]
        if not counter.take():
            rec = {'arm': arm, 'section_index': i, 'chunk': list(chunk), 'outcome': 'refused at cap'}
        else:
            rec = {'arm': arm, 'section_index': i, 'chunk': list(chunk), 'at': now()}
            prompt = make_prompt(i, chunk)
            rec['prompt_chars'] = len(prompt)
            t = clock()
            try:
                reply = model(prompt, temperature=0)
                rec['elapsed'] = round(clock() - t, 2)
                labels = parse(reply, n)
                ok = all(x is not None for x in labels)
                rec.update(outcome='answered' if ok else 'unparsed', reply=reply, reply_chars=len(reply),
                           parsed=sum(x is not None for x in labels), meta=getattr(model, 'last_reply_meta', None))
            except TrialProviderError as exc:
                rec['elapsed'] = round(clock() - t, 2)
                msg = str(exc)
                rec.update(outcome='truncated or empty' if 'truncated or empty' in msg else 'request failed',
                           error_class=type(exc).__name__, error=msg, retryable=exc.retryable, reply_chars=0)
        with lock:
            log(rec)
            out.append(rec)

    with ThreadPoolExecutor(ARMS[arm]['workers']) as pool:
        list(pool.map(one, plan))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--root', required=True)
    p.add_argument('--run', required=True, help='the MV-10 run folder (freeze.json, read only)')
    p.add_argument('--out', required=True)
    p.add_argument('--arm', required=True, choices=tuple(ARMS))
    a = p.parse_args(argv)
    from experiments import trial_provider as tp
    record, f, secs, paths = mz._stage_setup(a.root, a.run, None)
    dev = [tuple(k) for k in f['development']]
    views = mz.section_views(a.root, record, secs, dev)
    inv = json.loads(paths['inventory'].read_text(encoding='utf-8'))
    names, inv_text = [m['name'] for m in inv['moves']], mi.render_inventory(inv)
    plan = arm_plan(a.arm, [len(secs[k]['sentences']) for k in dev])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    counter = FileCounter(out / 'counter.json')
    model = tp.cloud_model('minimax', **ARMS[a.arm]['settings'])
    fh = (out / 'attempts.jsonl').open('a', encoding='utf-8')

    def log(rec):
        rec = {**rec, 'workers': ARMS[a.arm]['workers'], 'settings': ARMS[a.arm]['settings'],
               'size': ARMS[a.arm]['size']}
        fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
        fh.flush()

    recs = run_arm(a.arm, plan,
                   lambda i, c: mz.PROMPT_MOVE.replace('{inventory}', inv_text).replace('{items}',
                                                                                        render_dot(views[dev[i]], c)),
                   model, counter, log, lambda r, n: mz.parse_labels(r, n, names))
    fh.close()
    summary = {}
    for r in recs:
        summary[r['outcome']] = summary.get(r['outcome'], 0) + 1
    print(json.dumps({'arm': a.arm, 'outcomes': summary, 'used': counter.used(),
                      'elapsed': [r.get('elapsed') for r in recs]}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
