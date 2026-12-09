"""ZP-13 part C: EP-43's rule B re-run with the local model as the only critic (row ZP-13, its "widened" bullet in
docs/todo-09-corpus.md, frozen criteria, D-062, D-034, D-019).

LLM-built throughout: the critic is an LLM; no expert reads any label. Rule B shows whether a verdict depends on the
named units, not whether it is correct.

EP-43's frozen version-2 rubric and its fresh seeded 400 items (``output/epistemic-critic/r313-2/``, hashes checked
by ``epistemic_critic2.check_frozen``) go to the local model (the ZP-13 endpoint and card rule of
``zone_reader_local``), temperature 0, then EP-43's part B intervention exactly as there. Reused unchanged from
``experiments.epistemic_critic2``: ``check_frozen``, ``render``, ``parse`` (through ``run_calls``), ``run_calls``,
``replies``, ``b_plan``, ``part_b``, ``reading_b``, ``PROMPT``, ``ATTEMPTS``; from ``epistemic_critic``:
``agreement``. Callers, its own command line (unwired by design otherwise)::

    python -m experiments.critic_dependence_local freeze --root ROOT --base URL --alias A --size S --quantisation Q --card C
    python -m experiments.critic_dependence_local run    --root ROOT --base URL [--env-file F]
    python -m experiments.critic_dependence_local read   --root ROOT

``ROOT`` is the private output folder: input ``ROOT/epistemic-critic/r313-2``, output
``ROOT/epistemic-critic/zp13c-r313`` (private; reply text is logged there, as EP-43 logs it, never committed).

Points the row leaves open, fixed here (deciding nothing beyond the row):

1. ``b_plan`` and ``part_b`` iterate over EP-43's two critics; the local critic's labels are passed in the first
   critic's place (``SLOT``), so the seeded control choice is EP-43's for critic index 0 and the 150-item cap and
   ``B_MIN`` are EP-43's. The second slot is empty and its output is dropped.
2. Attempts: a reply that is empty or cut by length is a failed attempt (as ``trial_provider`` raises a retryable
   error for it), up to EP-43's ``ATTEMPTS``; a reply that does not parse is a reply (EP-43 logs it unparsed and the
   item is unanswered). A connection error, timeout, HTTP error status or redirect is no attempt: the run stops at
   once and sends nothing more; ``run`` again continues from the logs and never re-sends a job with a reply.
3. One request at a time (``workers`` 1); caps are ``ATTEMPTS`` times the jobs (400 label jobs, at most 2 x 150
   intervention jobs), counted over the whole log across restarts. A cap never decides: when it is reached while a
   job has no outcome, ``run`` writes no ``done.json``, sends nothing more and returns ``cap_reached`` with the
   decision left to the planner; ``read`` keeps refusing (D-064).
4. ``run`` does the labels, then the intervention; it writes ``done.json`` when both have finished without a stop,
   and refuses afterwards (one pass). ``read`` refuses before ``done.json`` and once ``results.json`` exists.
5. The run record is ``zone_reader_local``'s (one record for both parts); part C needs ``part_c.freeze_sha256``
   equal to this freeze's sha256 and, on the gateway, the cited opt-in.
6. κ(local, deepseek-v4-flash) beside: ``epistemic_critic.agreement`` (three labels, document bootstrap as in EP-43)
   on the items both answered, deepseek's labels from EP-43's ``labels.jsonl`` under the frozen prompt.
7. D-063: ``/running`` is read (one ``zrl.loaded()`` call) before every chat request; the first request uses the
   check ``run`` makes before starting. A state that is neither "loaded" nor "card free" stops the run as waiting:
   nothing more is sent and no reply is logged for the job in flight (EP-43's ``run_calls`` has already written its
   ``sent`` line, as for a connection error).
8. D-064: ``run_calls`` is driven one job at a time (``_drive``), so a ``sent`` line is written only for a request
   about to be made; after any stop no further job writes one. ``read``'s ``sent`` count equals the requests the
   endpoint received plus at most one per stop. The body carries ``presence_penalty`` 0 (``zrl.Client.chat``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

from experiments import epistemic_critic as ec
from experiments import epistemic_critic2 as ec2
from experiments import moves_zones as mz
from experiments import trial_provider as tp
from experiments import zone_reader_local as zrl

GATE = zrl.GATE
ROW = 'ZP-13 part C'
PROVIDER, SLOT = 'local', ec2.MODELS[0]
CLOUD = 'deepseek'
EP43 = Path('epistemic-critic') / 'r313-2'
OUT = Path('epistemic-critic') / 'zp13c-r313'
MAX_TOKENS = zrl.MAX_TOKENS
WORKERS = 1
KILL = 'the local critic fails rule B'
KILL_RULE = ('dependence change (share of tested items whose verdict turns to "grounds not given" with the named '
             'units removed) under 0.40, or fewer than 30 items tested, reads "the local critic fails rule B"; '
             'otherwise EP-43\'s rule B words, its control clause unchanged')
LIMITS_TEXT = ['LLM-on-LLM: the critic is an LLM; no expert judged any item',
               'rule B shows dependence on the named units, not correctness',
               'one model, EP-43\'s prompt written for cloud critics, one pass, one sample of 400',
               zrl.HYBRID_LIMIT,
               'calls.sent counts the requests the endpoint received plus at most one per stop (the job in flight '
               'at a waiting state, connection error, timeout or error status; D-064)']


class Stop(Exception):
    """No reply received: the run stops (point 2)."""


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reading(tested: int, named: float, control: float) -> str:
    """The kill first, then EP-43's rule B words unchanged."""
    if tested < ec2.B_MIN or named < 0.40:
        return KILL
    return ec2.reading_b(tested, named, control)


class LocalCritic:
    """EP-43's model interface (``model(prompt, temperature=0)``, ``model_id``, ``last_reply_meta``) over the ZP-13
    client. Reads ``/running`` before every request (point 7). After one stop it sends nothing more."""

    def __init__(self, client, alias, checked=False):
        self.client, self.model_id, self.last_reply_meta, self.stopped = client, alias, None, None
        self.checked = checked  # True when the caller has just made the check that covers the next request

    def __call__(self, prompt, temperature=0):
        if self.stopped:
            raise Stop(self.stopped)
        if temperature != 0:
            raise SystemExit('refused: temperature must be 0')
        if self.checked:
            self.checked = False
        else:
            state, _ = zrl.loaded(self.client, self.model_id)
            if state not in zrl.SENDABLE:
                self.stopped = f'alias {state}'
                raise Stop(self.stopped)
        try:
            r = self.client.chat(self.model_id, prompt)
        except zrl.EndpointDown as exc:
            self.stopped = str(exc)
            raise Stop(self.stopped) from None
        self.last_reply_meta = {'cut': r['cut'], 'model': r['model'], 'seconds': r['seconds']}
        if r['cut'] or not r['text']:
            raise tp.TrialProviderError('length' if r['cut'] else 'empty', retryable=True)
        return r['text']


def _inputs(ep43) -> dict:
    ep43 = Path(ep43)
    frozen = ec2.check_frozen(ep43)
    return {'ep43_freeze_sha256': sha256(ep43 / 'freeze.json'), 'sample_sha256': frozen['sample_sha256'],
            'ep43_labels_sha256': sha256(ep43 / 'labels.jsonl'), 'prompt_sha256': frozen['prompt_sha256']}


def _settings(base) -> dict:
    ep = zrl.endpoint(base)
    return {'module_sha256': sha256(Path(__file__).resolve()), 'epistemic_critic2_sha256': sha256(ec2.__file__),
            'zone_reader_local_sha256': sha256(zrl.__file__), 'base': ep['base'], 'host': ep['host'],
            'port': ep['port'], 'timeout': zrl.TIMEOUT, 'max_tokens': MAX_TOKENS, 'temperature': 0,
            'presence_penalty': zrl.PRESENCE_PENALTY, 'attempts': ec2.ATTEMPTS, 'workers': WORKERS, 'slot': SLOT, 'b_items': ec2.B_ITEMS, 'b_min': ec2.B_MIN}


def freeze(out, ep43, base, alias, size, quantisation, card) -> dict:
    """Once: settings, model, EP-43's input hashes and the rules. No request is made."""
    out = Path(out)
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: freeze.json exists; once only')
    if not all(isinstance(x, str) and x.strip() for x in (alias, size, quantisation, card)):
        raise SystemExit('refused: alias, size, quantisation and card must be named')
    zrl.check_alias(alias)
    f = {'row': ROW, **_settings(base), **_inputs(ep43),
         'model': {'alias': alias, 'size': size, 'quantisation': quantisation, 'card': card,
                   'gpu_basis': zrl.GPU_BASIS},
         'kill': KILL_RULE, 'rule_b': ec2.RULE_B, 'part_b': ec2.PART_B, 'at': mz._now()}
    mz._write(out, 'freeze.json', f)
    return f


def _frozen(out, ep43, base=None, record_root=None) -> dict:
    from experiments import preregistration
    out = Path(out)
    if not (out / 'freeze.json').exists():
        raise SystemExit('refused: no freeze.json')
    f = mz._load(out, 'freeze.json')
    want = {**_settings(base if base is not None else f.get('base')), **_inputs(ep43)}
    if bad := [k for k, v in want.items() if f.get(k) != v]:
        raise SystemExit(f'refused: frozen settings differ: {bad}')
    try:
        rec = preregistration.require_confirmed(GATE, root=Path(record_root or zrl.HERE / 'preregistration'))
    except preregistration.PreregistrationError as exc:
        raise SystemExit(f'refused: {exc}') from None
    if (rec.get('part_c') or {}).get('freeze_sha256') != sha256(out / 'freeze.json'):
        raise SystemExit('refused: the run record does not carry part C\'s freeze.json sha256')
    if f['host'] == zrl.HOST and not (isinstance(rec.get('opt_in'), str) and rec['opt_in'].strip()):
        raise SystemExit('refused: the run record cites no operator opt-in (local-reader-access)')
    return f


def _items(ep43):
    return ec2._items(ep43)


def _as_slot(got: dict) -> dict:
    return {(i, SLOT, c): v for (i, p, c), v in got.items() if p == PROVIDER}


def _drive(jobs, models, log, sha) -> dict:
    """D-064: EP-43's ``run_calls`` once per job, in the frozen job order, so that no queued job writes a ``sent``
    line after a stop: ``Stop`` leaves at most the one job in flight with a ``sent`` line and no request. The cap is
    ``ATTEMPTS`` times all jobs, counted over the whole log (``run_calls`` counts its ``sent`` lines); at the cap the
    remaining jobs are not driven."""
    cap = max(1, len(jobs)) * ec2.ATTEMPTS
    total = {'calls': ec2.sent_calls(log), 'new_calls': 0, 'failed': 0, 'stopped_at_cap': False, 'answered': 0}
    done = ec2.replies(log, sha)
    for job in jobs:
        if (job['item'], job['provider'], job['condition']) in done:
            continue
        got = ec2.run_calls([job], models, log, sha, cap, 0, ec2.ATTEMPTS, WORKERS)
        total.update(calls=got['calls'], new_calls=total['new_calls'] + got['new_calls'],
                     failed=total['failed'] + got['failed'])
        if got['stopped_at_cap']:
            total['stopped_at_cap'] = True
            break
    total['answered'] = len(ec2.replies(log, sha))
    return total


def _capped(phase, got, lab=None) -> dict:
    """D-064 point 2: the cap was reached with a job still without an outcome; no ``done.json``, nothing more sent."""
    return {'done': False, 'cap_reached': True, 'phase': phase, phase: got, **({'labels': lab} if lab else {}),
            'decision': "the planner's: the call cap was reached while a job has no outcome; a cap never decides "
                        "a reading, and read refuses without done.json"}


def run(out, ep43, base, record_root=None, env_file=None) -> dict:
    """Labels, then the intervention; one request at a time; continues from its logs; one pass.

    ``/running`` is read before every chat request (point 7). Limit: a race remains between that GET and the
    request; another model taking c0 in that gap is not seen before the request is sent."""
    out = Path(out)
    f = _frozen(out, ep43, base, record_root)
    if (out / 'done.json').exists():
        raise SystemExit('refused: done.json exists; one pass only')
    alias = zrl.check_alias(f['model']['alias'])
    c = zrl.Client(base, env_file)
    state, _ = zrl.loaded(c, alias)
    if state not in zrl.SENDABLE:
        raise SystemExit(f'stopped: alias {state}; waiting')
    critic = LocalCritic(c, alias, checked=True)
    models = {PROVIDER: critic}
    its = _items(ep43)
    sha = f['prompt_sha256']
    jobs = [{'item': it['item'], 'provider': PROVIDER, 'condition': 'full', 'units': it['units'], 'at': it['at']}
            for it in its]
    try:
        lab = _drive(jobs, models, out / 'labels.jsonl', sha)
        if lab['stopped_at_cap']:
            return _capped('labels', lab)
        plan = ec2.b_plan(its, _as_slot(ec2.replies(out / 'labels.jsonl', sha)))[SLOT]
        bjobs = [dict(j, provider=PROVIDER) for j in plan['jobs']]
        inter = _drive(bjobs, models, out / 'intervene.jsonl', sha)
        if inter['stopped_at_cap']:
            return _capped('intervene', inter, lab)
    except Stop as exc:
        raise SystemExit(f'stopped: {exc}; no reply logged for the job in flight; waiting') from None
    if critic.stopped:
        raise SystemExit(f'stopped: {critic.stopped}; waiting')
    done = {'labels': lab, 'intervene': inter, 'at': mz._now()}
    mz._write(out, 'done.json', done)
    return {**done, 'done': True}


def read(out, ep43, record_root=None) -> dict:
    """Once, after ``done.json``. No request is made."""
    out = Path(out)
    if (out / 'results.json').exists():
        raise SystemExit('refused: results.json exists; once only')
    f = _frozen(out, ep43, None, record_root)
    if not (out / 'done.json').exists():
        raise SystemExit('refused: the run has not finished (no done.json)')
    its = _items(ep43)
    sha = f['prompt_sha256']
    labels = _as_slot(ec2.replies(out / 'labels.jsonl', sha))
    b_rep = _as_slot(ec2.replies(out / 'intervene.jsonl', sha))
    pb = ec2.part_b(its, labels, b_rep)[SLOT]
    tested = pb['tested']
    named, control = pb.get('named', 0.0), pb.get('control', 0.0)
    cloud = ec2.replies(Path(ep43) / 'labels.jsonl', sha)
    lab = lambda d, p, it: (d.get((it['item'], p, 'full')) or {}).get('label')
    both = [it for it in its if lab(labels, SLOT, it) in ec2.LABELS and lab(cloud, CLOUD, it) in ec2.LABELS]
    kap = ec.agreement([lab(labels, SLOT, it) for it in both], [lab(cloud, CLOUD, it) for it in both],
                       [it['doc'] for it in both]) if both else {'items': 0}
    calls = {}
    for name in ('labels', 'intervene'):
        log = list(ec2._log(out / f'{name}.jsonl'))
        calls[name] = {e: sum(r.get('event') == e for r in log) for e in ('sent', 'error', 'reply')}
    secs = [float(r['seconds']) for name in ('labels', 'intervene') for r in ec2._log(out / f'{name}.jsonl')
            if r.get('event') == 'reply']
    res = {'row': ROW, 'reading': reading(tested, named, control), 'kill': KILL_RULE, 'rule_b': pb,
           'labels': {x: sum(lab(labels, SLOT, it) == x for it in its) for x in ec2.LABELS}
           | {'unparsed_or_missing': sum(lab(labels, SLOT, it) not in ec2.LABELS for it in its)},
           'beside': {'kappa_local_deepseek': kap, 'decides_nothing': True},
           'calls': calls, 'seconds_per_call': sum(secs) / len(secs) if secs else None,
           'model': f['model'], 'freeze_sha256': sha256(out / 'freeze.json'), 'limits': LIMITS_TEXT,
           'built_by': 'LLM-built labels; no expert judgment'}
    res = json.loads(json.dumps(res, default=float))
    mz._write(out, 'results.json', res)
    return {'results': json.loads((out / 'results.json').read_text(encoding='utf-8')),
            'sha256': sha256(out / 'results.json')}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='python -m experiments.critic_dependence_local')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('freeze')
    for a in ('--root', '--base', '--alias', '--size', '--quantisation', '--card'):
        p.add_argument(a, required=True)
    p = sub.add_parser('run')
    p.add_argument('--root', required=True)
    p.add_argument('--base', required=True)
    p.add_argument('--env-file')
    sub.add_parser('read').add_argument('--root', required=True)
    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.cmd == 'freeze':
        got = freeze(root / OUT, root / EP43, a.base, a.alias, a.size, a.quantisation, a.card)
    elif a.cmd == 'run':
        got = run(root / OUT, root / EP43, a.base, env_file=a.env_file)
    else:
        r = read(root / OUT, root / EP43)
        got = {'reading': r['results']['reading'], 'results_sha256': r['sha256']}
    print(json.dumps(got, indent=1, default=str))
    return 0


if __name__ == '__main__':
    sys.exit(main())
